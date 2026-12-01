"""NLP text preprocessing and linguistic forensics feature engineering."""

from __future__ import annotations

import html
import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SENSATIONAL_TERMS = {
    "shocking",
    "bombshell",
    "miracle",
    "exposed",
    "coverup",
    "cover-up",
    "secret",
    "banned",
    "suppressed",
    "hoax",
    "unbelievable",
    "mind-blowing",
    "guaranteed",
    "100%",
    "urgent",
    "wake up",
    "mainstream media",
    "they don't want you",
    "share before deleted",
    "hidden truth",
    "big pharma",
    "deep state",
    "conspiracy",
    "leaked",
    "explosive",
    "terrifying",
    "destroy",
    "scam",
    "fraudulent",
    "cure all",
    "overnight",
    "rigged",
    "plandemic",
    "microchip",
    "mind control",
    "insider reveals",
    "breaking alert",
}

CREDIBILITY_TERMS = {
    "according to",
    "researchers",
    "published in",
    "peer-reviewed",
    "spokesperson",
    "officials said",
    "data shows",
    "university",
    "institute",
    "clinical trial",
    "department",
    "ministry",
    "report released",
    "analysis found",
    "quarterly",
    "statistical",
    "federal",
    "regulatory",
    "methodology",
    "evidence",
    "survey",
    "percent",
    "journal",
    "study found",
    "independent review",
    "spokeswoman",
    "spokesman",
    "committee",
    "audit",
    "verified",
}

HEDGING_TERMS = {
    "suggests",
    "indicates",
    "approximately",
    "estimated",
    "preliminary",
    "however",
    "although",
    "meanwhile",
    "furthermore",
    "limitations",
    "further research",
    "unclear",
    "potentially",
}

LINGUISTIC_FEATURE_NAMES = [
    "log_word_count",
    "avg_word_length",
    "exclamation_density",
    "question_density",
    "caps_word_ratio",
    "digit_ratio",
    "quote_density",
    "sensational_density",
    "credibility_density",
    "hedging_density",
    "lexical_diversity",
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s']")
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def combine_title_and_text(title: str | None, text: str | None) -> str:
    """Combine article headline and body into a unified document string."""
    clean_title = (title or "").strip()
    clean_body = (text or "").strip()
    if clean_title and clean_body:
        return f"{clean_title}. {clean_body}"
    return clean_title or clean_body


def clean_text(text: str | None) -> str:
    """Normalize text for bag-of-words / TF-IDF vectorization."""
    if not text:
        return ""
    value = html.unescape(str(text))
    value = _HTML_TAG_RE.sub(" ", value)
    value = _URL_RE.sub(" urltoken ", value)
    value = _EMAIL_RE.sub(" emailtoken ", value)
    value = value.lower()
    value = _NON_ALPHA_RE.sub(" ", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def _count_lexicon_hits(lower_text: str, terms: set[str]) -> int:
    hits = 0
    for term in terms:
        if " " in term or "-" in term or "%" in term:
            hits += lower_text.count(term)
        else:
            hits += len(re.findall(rf"\b{re.escape(term)}\b", lower_text))
    return hits


def compute_linguistic_profile(raw_text: str | None) -> dict[str, float | int]:
    """Extract interpretable forensic linguistic signals from raw article text."""
    text = (raw_text or "").strip()
    if not text:
        return {
            "word_count": 0,
            "char_count": 0,
            "avg_word_length": 0.0,
            "exclamation_count": 0,
            "question_count": 0,
            "caps_word_ratio": 0.0,
            "digit_ratio": 0.0,
            "quote_count": 0,
            "sensational_hits": 0,
            "credibility_hits": 0,
            "hedging_hits": 0,
            "lexical_diversity": 0.0,
            "sensationalism_score": 0.0,
            "attribution_score": 0.0,
            "reading_time_min": 0.0,
        }

    words = _WORD_RE.findall(text)
    word_count = max(len(words), 1)
    char_count = len(text)
    avg_word_length = sum(len(w) for w in words) / word_count

    exclamation_count = text.count("!")
    question_count = text.count("?")
    quote_count = text.count('"') + text.count("“") + text.count("”")

    alpha_words = [w for w in words if any(c.isalpha() for c in w)]
    caps_words = [w for w in alpha_words if len(w) >= 3 and w.isupper()]
    caps_word_ratio = len(caps_words) / max(len(alpha_words), 1)

    digit_chars = sum(c.isdigit() for c in text)
    digit_ratio = digit_chars / max(char_count, 1)

    lower_text = text.lower()
    sensational_hits = _count_lexicon_hits(lower_text, SENSATIONAL_TERMS)
    credibility_hits = _count_lexicon_hits(lower_text, CREDIBILITY_TERMS)
    hedging_hits = _count_lexicon_hits(lower_text, HEDGING_TERMS)

    unique_words = {w.lower() for w in words}
    lexical_diversity = len(unique_words) / word_count

    # Normalized 0..100 human-readable scores for UI visualization
    sensationalism_raw = (
        (sensational_hits / word_count) * 1800.0
        + (exclamation_count / word_count) * 500.0
        + caps_word_ratio * 160.0
    )
    sensationalism_score = round(float(min(100.0, max(0.0, sensationalism_raw))), 1)

    attribution_raw = (
        (credibility_hits / word_count) * 1600.0
        + (hedging_hits / word_count) * 900.0
        + min(quote_count, 8) * 4.5
        + min(digit_ratio * 400.0, 20.0)
    )
    attribution_score = round(float(min(100.0, max(0.0, attribution_raw))), 1)

    return {
        "word_count": len(words),
        "char_count": char_count,
        "avg_word_length": round(avg_word_length, 2),
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "caps_word_ratio": round(caps_word_ratio, 4),
        "digit_ratio": round(digit_ratio, 4),
        "quote_count": quote_count,
        "sensational_hits": sensational_hits,
        "credibility_hits": credibility_hits,
        "hedging_hits": hedging_hits,
        "lexical_diversity": round(lexical_diversity, 4),
        "sensationalism_score": sensationalism_score,
        "attribution_score": attribution_score,
        "reading_time_min": round(len(words) / 200.0, 2),
    }


def _profile_to_vector(profile: dict[str, float | int]) -> list[float]:
    wc = max(float(profile["word_count"]), 1.0)
    return [
        float(np.log1p(wc)),
        float(profile["avg_word_length"]),
        float(profile["exclamation_count"]) / wc,
        float(profile["question_count"]) / wc,
        float(profile["caps_word_ratio"]),
        float(profile["digit_ratio"]),
        float(profile["quote_count"]) / wc,
        float(profile["sensational_hits"]) / wc,
        float(profile["credibility_hits"]) / wc,
        float(profile["hedging_hits"]) / wc,
        float(profile["lexical_diversity"]),
    ]


class TextCleaner(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying clean_text to an iterable of documents."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        return [clean_text(doc) for doc in X]


class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer converting raw texts into linguistic feature arrays."""

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows = [_profile_to_vector(compute_linguistic_profile(doc)) for doc in X]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(LINGUISTIC_FEATURE_NAMES, dtype=object)
