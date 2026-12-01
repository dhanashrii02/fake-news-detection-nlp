"""Train, benchmark, and export NLP pipelines for Fake News Detection."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.dataset_builder import build_fake_news_dataset
from ml.nlp_features import (
    LinguisticFeatureExtractor,
    TextCleaner,
    combine_title_and_text,
)

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "fake_news_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "fake_news_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def build_feature_union() -> FeatureUnion:
    """Construct the hybrid Word TF-IDF + Char N-gram + Linguistic FeatureUnion."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                Pipeline(
                    [
                        ("clean", TextCleaner()),
                        (
                            "tfidf",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                sublinear_tf=True,
                                max_features=6000,
                                min_df=2,
                                stop_words="english",
                            ),
                        ),
                    ]
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    max_features=4000,
                    min_df=3,
                ),
            ),
            (
                "linguistics",
                Pipeline(
                    [
                        ("extract", LinguisticFeatureExtractor()),
                        ("scale", StandardScaler()),
                    ]
                ),
            ),
        ]
    )


def build_candidate_models(seed: int = 42) -> dict[str, object]:
    """Return candidate NLP classifiers supporting calibrated probabilities."""
    return {
        "Logistic Regression": LogisticRegression(
            C=2.0,
            max_iter=1500,
            class_weight="balanced",
            random_state=seed,
        ),
        "Calibrated LinearSVC": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=seed),
            cv=3,
            method="sigmoid",
        ),
        "SGD Classifier (Log-Loss)": SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            max_iter=1500,
            tol=1e-4,
            class_weight="balanced",
            random_state=seed,
        ),
        "Calibrated Passive-Aggressive": CalibratedClassifierCV(
            estimator=SGDClassifier(
                loss="hinge",
                penalty=None,
                learning_rate="pa1",
                eta0=1.0,
                max_iter=1500,
                random_state=seed,
            ),
            cv=3,
            method="sigmoid",
        ),
    }


def _normalize_label(value: object) -> int:
    text = str(value).strip().upper()
    if text in {"FAKE", "1", "FALSE", "MISLEADING", "HOAX"}:
        return 1
    if text in {"REAL", "0", "TRUE", "RELIABLE", "CREDIBLE"}:
        return 0
    raise ValueError(f"Unsupported label value: {value!r}")


def load_training_dataframe(dataset_path: Path | None) -> pd.DataFrame:
    """Load an external dataset CSV or synthesize the default multi-domain corpus."""
    if dataset_path is not None and dataset_path.exists():
        df = pd.read_csv(dataset_path)
    elif DEFAULT_DATASET_PATH.exists():
        df = pd.read_csv(DEFAULT_DATASET_PATH)
    else:
        df = build_fake_news_dataset(output_path=DEFAULT_DATASET_PATH)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset CSV must contain at least 'text' and 'label' columns.")

    if "title" not in df.columns:
        df["title"] = ""
    if "domain" not in df.columns:
        df["domain"] = "General"

    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["document"] = [combine_title_and_text(t, b) for t, b in zip(df["title"], df["text"])]
    df["target"] = df["label"].map(_normalize_label)
    df = df[df["document"].str.strip().str.len() > 0].reset_index(drop=True)
    return df


def _extract_top_word_indicators(
    pipeline: Pipeline,
    top_k: int = 15,
) -> dict[str, list[dict[str, float | str]]]:
    """Extract top positive (FAKE) and negative (REAL) word n-gram weights."""
    features: FeatureUnion = pipeline.named_steps["features"]
    clf = pipeline.named_steps["classifier"]

    word_pipe: Pipeline = features.named_transformers["word_tfidf"]
    vectorizer: TfidfVectorizer = word_pipe.named_steps["tfidf"]
    vocab_names = vectorizer.get_feature_names_out()
    n_word_features = len(vocab_names)

    coefs = None
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
    elif hasattr(clf, "calibrated_classifiers_"):
        cal_coefs = [
            cc.estimator.coef_[0]
            for cc in clf.calibrated_classifiers_
            if hasattr(cc.estimator, "coef_")
        ]
        if cal_coefs:
            coefs = np.mean(cal_coefs, axis=0)

    if coefs is None or len(coefs) < n_word_features:
        return {"fake_indicators": [], "real_indicators": []}

    word_coefs = coefs[:n_word_features]
    top_fake_idx = np.argsort(word_coefs)[-top_k:][::-1]
    top_real_idx = np.argsort(word_coefs)[:top_k]

    return {
        "fake_indicators": [
            {"term": str(vocab_names[i]), "weight": round(float(word_coefs[i]), 4)}
            for i in top_fake_idx
            if word_coefs[i] > 0
        ],
        "real_indicators": [
            {"term": str(vocab_names[i]), "weight": round(float(abs(word_coefs[i])), 4)}
            for i in top_real_idx
            if word_coefs[i] < 0
        ],
    }


def train_and_evaluate(
    dataset_path: Path | None = None,
    seed: int = 42,
) -> dict:
    """Benchmark candidate NLP pipelines, persist the winner, and return metadata."""
    start_time = time.perf_counter()
    df = load_training_dataframe(dataset_path)

    X = df["document"].tolist()
    y = df["target"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=seed,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    candidates = build_candidate_models(seed=seed)

    leaderboard: list[dict] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            [
                ("features", build_feature_union()),
                ("classifier", estimator),
            ]
        )
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)

        metrics = {
            "model_name": name,
            "cv_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_f1_std": round(float(cv_f1.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": {
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            },
        }
        leaderboard.append(metrics)
        trained_pipelines[name] = pipe

    leaderboard.sort(
        key=lambda row: (row["test_f1"], row["test_roc_auc"], row["cv_f1_mean"]),
        reverse=True,
    )
    best_entry = leaderboard[0]
    best_name = best_entry["model_name"]

    # Refit winning pipeline on full corpus for production deployment
    final_pipeline = Pipeline(
        [
            ("features", build_feature_union()),
            ("classifier", build_candidate_models(seed=seed)[best_name]),
        ]
    )
    final_pipeline.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, PIPELINE_PATH)

    word_indicators = _extract_top_word_indicators(final_pipeline, top_k=15)
    domain_counts = df["domain"].value_counts().to_dict()

    metadata = {
        "project": "VeritasNLP — Fake News Detection System",
        "best_model": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_duration_sec": round(time.perf_counter() - start_time, 2),
        "dataset": {
            "total_articles": int(len(df)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "fake_count": int((y == 1).sum()),
            "real_count": int((y == 0).sum()),
            "domains": {str(k): int(v) for k, v in domain_counts.items()},
        },
        "best_metrics": best_entry,
        "leaderboard": leaderboard,
        "top_indicators": word_indicators,
    }

    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Fake News Detection NLP models.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional path to custom CSV dataset with 'text' and 'label' columns.",
    )
    parser.add_argument(
        "--rebuild-dataset",
        action="store_true",
        help="Regenerate the built-in multi-domain dataset before training.",
    )
    args = parser.parse_args()

    if args.rebuild_dataset:
        build_fake_news_dataset(output_path=DEFAULT_DATASET_PATH)

    metadata = train_and_evaluate(dataset_path=args.dataset)
    print(f"Trained & exported best model: {metadata['best_model']}")
    print(
        f"Test Accuracy={metadata['best_metrics']['test_accuracy']:.4f} | "
        f"F1={metadata['best_metrics']['test_f1']:.4f} | "
        f"ROC-AUC={metadata['best_metrics']['test_roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
