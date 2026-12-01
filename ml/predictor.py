"""Inference, token-level XAI attribution, and batch prediction for VeritasNLP."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.nlp_features import (
    LINGUISTIC_FEATURE_NAMES,
    clean_text,
    combine_title_and_text,
    compute_linguistic_profile,
)
from ml.train_model import METADATA_PATH, PIPELINE_PATH, train_and_evaluate

_TOKEN_SPLIT_RE = re.compile(r"(\s+)")
_WORD_STRIP_RE = re.compile(r"^[^A-Za-z0-9']+|[^A-Za-z0-9']+$")


@lru_cache(maxsize=1)
def get_pipeline():
    """Load and cache the trained NLP pipeline, training if missing."""
    if not PIPELINE_PATH.exists():
        train_and_evaluate()
    return joblib.load(PIPELINE_PATH)


@lru_cache(maxsize=1)
def get_model_metadata() -> dict[str, Any]:
    """Load and cache training benchmark metadata."""
    if not METADATA_PATH.exists():
        train_and_evaluate()
    return json.loads(Path(METADATA_PATH).read_text(encoding="utf-8"))


def _get_linear_coefficients(pipeline) -> np.ndarray | None:
    clf = pipeline.named_steps["classifier"]
    if hasattr(clf, "coef_"):
        return clf.coef_[0]
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = [
            cc.estimator.coef_[0]
            for cc in clf.calibrated_classifiers_
            if hasattr(cc.estimator, "coef_")
        ]
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def _explain_tokens_and_spans(
    pipeline,
    document: str,
    raw_display_text: str,
    top_k: int = 8,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Compute local word n-gram attributions and per-token heatmap highlights."""
    coefs = _get_linear_coefficients(pipeline)
    features = pipeline.named_steps["features"]
    word_pipe = features.named_transformers["word_tfidf"]
    vectorizer = word_pipe.named_steps["tfidf"]

    cleaned = clean_text(document)
    tfidf_vec = vectorizer.transform([cleaned])
    feature_names = vectorizer.get_feature_names_out()
    n_word = len(feature_names)

    if coefs is None or len(coefs) < n_word:
        return [], [], [{"text": raw_display_text, "signal": "neutral", "score": 0.0}]

    word_coefs = coefs[:n_word]
    indices = tfidf_vec.indices
    values = tfidf_vec.data

    token_scores: dict[str, float] = {}
    contributions: list[tuple[str, float]] = []
    for idx, tfidf_val in zip(indices, values):
        term = str(feature_names[idx])
        contrib = float(tfidf_val * word_coefs[idx])
        contributions.append((term, contrib))
        # Aggregate unigram and bigram evidence onto constituent words for text highlighting
        for part in term.split():
            token_scores[part] = token_scores.get(part, 0.0) + contrib

    fake_contribs = sorted(
        [(t, c) for t, c in contributions if c > 0.01],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]
    real_contribs = sorted(
        [(t, abs(c)) for t, c in contributions if c < -0.01],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    top_fake_tokens = [
        {"token": t, "impact": round(c, 4)} for t, c in fake_contribs
    ]
    top_real_tokens = [
        {"token": t, "impact": round(c, 4)} for t, c in real_contribs
    ]

    # Map token attributions back to raw display chunks
    highlighted_spans: list[dict] = []
    for chunk in _TOKEN_SPLIT_RE.split(raw_display_text):
        if not chunk:
            continue
        if chunk.isspace():
            highlighted_spans.append({"text": chunk, "signal": "space", "score": 0.0})
            continue

        normalized = _WORD_STRIP_RE.sub("", chunk).lower()
        score = token_scores.get(normalized, 0.0)
        if score >= 0.08:
            signal = "fake"
        elif score <= -0.08:
            signal = "real"
        else:
            signal = "neutral"
        highlighted_spans.append(
            {"text": chunk, "signal": signal, "score": round(score, 4)}
        )

    return top_fake_tokens, top_real_tokens, highlighted_spans


def _verdict_tier(fake_prob: float) -> str:
    if fake_prob >= 0.85:
        return "High-Confidence Fake"
    if fake_prob >= 0.60:
        return "Likely Fake"
    if fake_prob > 0.40:
        return "Uncertain / Mixed Signals"
    if fake_prob > 0.15:
        return "Likely Real"
    return "High-Confidence Real"


def _build_verification_notes(
    label: str,
    fake_prob: float,
    profile: dict[str, float | int],
    top_fake: list[dict],
    top_real: list[dict],
) -> list[str]:
    notes: list[str] = []

    if profile["sensational_hits"] > 0 or profile["sensationalism_score"] >= 35:
        notes.append(
            f"Detected sensationalist or clickbait phrasing (sensationalism index {profile['sensationalism_score']}/100, {profile['sensational_hits']} trigger match(es))."
        )
    if profile["exclamation_count"] >= 2 or profile["caps_word_ratio"] >= 0.08:
        notes.append(
            f"Elevated emotional punctuation or ALL-CAPS emphasis ({profile['exclamation_count']} exclamation mark(s), {profile['caps_word_ratio'] * 100:.1f}% uppercase words)."
        )
    if profile["credibility_hits"] >= 2 or profile["attribution_score"] >= 30:
        notes.append(
            f"Contains verifiable attribution & reporting cues (attribution index {profile['attribution_score']}/100, {profile['credibility_hits']} citation marker(s))."
        )
    elif label == "FAKE" and profile["credibility_hits"] == 0:
        notes.append(
            "Lacks named institutional sources, peer-reviewed citations, or verifiable numerical attribution."
        )

    if top_fake and label == "FAKE":
        terms = ", ".join(f"'{t['token']}'" for t in top_fake[:3])
        notes.append(f"Primary misinformation vocabulary drivers: {terms}.")
    elif top_real and label == "REAL":
        terms = ", ".join(f"'{t['token']}'" for t in top_real[:3])
        notes.append(f"Primary journalistic credibility drivers: {terms}.")

    if 0.40 < fake_prob < 0.60:
        notes.append(
            "Model probabilities are near the decision boundary; cross-check primary sources before sharing."
        )

    if not notes:
        notes.append(
            "Balanced syntactic structure detected; review original publisher and primary citations for full verification."
        )
    return notes


def predict_article(title: str = "", text: str = "") -> dict[str, Any]:
    """Run NLP fake-news classification and return rich forensic explanations."""
    clean_title = (title or "").strip()
    clean_body = (text or "").strip()
    document = combine_title_and_text(clean_title, clean_body)

    if len(document) < 12 or len(document.split()) < 3:
        raise ValueError(
            "Please provide at least a short headline or paragraph (minimum 3 words / 12 characters)."
        )

    pipeline = get_pipeline()
    probs = pipeline.predict_proba([document])[0]
    real_prob = float(probs[0])
    fake_prob = float(probs[1])

    label = "FAKE" if fake_prob >= 0.5 else "REAL"
    confidence = max(fake_prob, real_prob)
    tier = _verdict_tier(fake_prob)

    profile = compute_linguistic_profile(document)
    top_fake_tokens, top_real_tokens, highlighted_spans = _explain_tokens_and_spans(
        pipeline=pipeline,
        document=document,
        raw_display_text=document,
    )
    notes = _build_verification_notes(
        label=label,
        fake_prob=fake_prob,
        profile=profile,
        top_fake=top_fake_tokens,
        top_real=top_real_tokens,
    )

    return {
        "title": clean_title,
        "text": clean_body,
        "label": label,
        "verdict_tier": tier,
        "fake_probability": round(fake_prob * 100.0, 2),
        "real_probability": round(real_prob * 100.0, 2),
        "confidence": round(confidence * 100.0, 2),
        "linguistic_profile": profile,
        "top_fake_tokens": top_fake_tokens,
        "top_real_tokens": top_real_tokens,
        "highlighted_spans": highlighted_spans,
        "verification_notes": notes,
        "linguistic_features_tracked": LINGUISTIC_FEATURE_NAMES,
    }


def batch_predict_df(df: pd.DataFrame) -> dict[str, Any]:
    """Classify a DataFrame of news articles containing 'text' and optional 'title'."""
    if "text" not in df.columns and "title" not in df.columns:
        raise ValueError("CSV must contain a 'text' column (and optional 'title' column).")

    titles = df["title"].fillna("").astype(str).tolist() if "title" in df.columns else [""] * len(df)
    texts = df["text"].fillna("").astype(str).tolist() if "text" in df.columns else [""] * len(df)

    pipeline = get_pipeline()
    documents = [combine_title_and_text(t, b) for t, b in zip(titles, texts)]
    valid_rows = [
        (idx, t, b, doc)
        for idx, (t, b, doc) in enumerate(zip(titles, texts, documents), start=1)
        if len(doc.strip()) >= 12 and len(doc.split()) >= 3
    ]

    if not valid_rows:
        raise ValueError("No valid rows with readable article text found in CSV.")

    probs = pipeline.predict_proba([row[3] for row in valid_rows])
    results: list[dict[str, Any]] = []
    for (row_num, title, body, doc), prob in zip(valid_rows, probs):
        real_p = float(prob[0])
        fake_p = float(prob[1])
        label = "FAKE" if fake_p >= 0.5 else "REAL"
        profile = compute_linguistic_profile(doc)
        results.append(
            {
                "row": row_num,
                "title": title[:110] if title else body[:80] + ("..." if len(body) > 80 else ""),
                "label": label,
                "verdict_tier": _verdict_tier(fake_p),
                "fake_probability": round(fake_p * 100.0, 2),
                "real_probability": round(real_p * 100.0, 2),
                "word_count": profile["word_count"],
                "sensationalism_score": profile["sensationalism_score"],
                "attribution_score": profile["attribution_score"],
            }
        )

    fake_count = sum(1 for r in results if r["label"] == "FAKE")
    real_count = len(results) - fake_count
    avg_fake_prob = round(
        sum(r["fake_probability"] for r in results) / max(len(results), 1), 2
    )

    return {
        "summary": {
            "total": len(results),
            "fake_count": fake_count,
            "real_count": real_count,
            "fake_rate": round((fake_count / max(len(results), 1)) * 100.0, 1),
            "avg_fake_probability": avg_fake_prob,
        },
        "results": results,
    }
