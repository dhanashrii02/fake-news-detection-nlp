"""Flask web server and REST API for VeritasNLP Fake News Detection."""

from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from ml.predictor import batch_predict_df, get_model_metadata, get_pipeline, predict_article

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "predictions.db"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB CSV upload limit

SAMPLE_PRESETS = [
    {
        "id": "fake-health",
        "name": "Clickbait Health Miracle (Fake)",
        "category": "Health Misinformation",
        "title": "SHOCKING: Big Pharma hides 3-ingredient kitchen tonic that melts arterial plaque overnight!",
        "text": (
            "Whistleblowers inside a major medical cartel have finally leaked the suppressed formula they "
            "don't want you to know about—mixing lemon peel, baking soda, and crushed cloves supposedly "
            "clears blocked arteries in 48 hours 100% guaranteed! Insiders say executives earn trillions "
            "keeping patients sick and paid off regulatory boards to ban this miracle remedy. Wake up and "
            "share before deleted!"
        ),
    },
    {
        "id": "fake-subtle",
        "name": "Pseudo-Formal Policy Hoax (Subtle Fake)",
        "category": "Civic Rumor",
        "title": "Unpublished policy memo reportedly recommends mandatory curfew for urban commuters",
        "text": (
            "According to an unverified document shared by anonymous commentators, municipal planners have "
            "quietly drafted an emergency curfew restricting private vehicle travel after 8 p.m. starting "
            "next month. Commentators circulating the screenshot claim officials intentionally omitted the "
            "proposal from public council agendas to prevent commuter protests."
        ),
    },
    {
        "id": "real-science",
        "name": "Peer-Reviewed Energy Report (Real)",
        "category": "Science & Tech",
        "title": "Materials scientists demonstrate solid-state electrolyte stability at room temperature",
        "text": (
            "Researchers at two collaborating universities reported a ceramic-polymer composite separator "
            "that maintained 89 percent capacity retention after 900 charge-discharge cycles in laboratory "
            "cells, according to a study published in a peer-reviewed materials journal. While the prototype "
            "metrics are promising, battery manufacturing specialists noted that scaling thin ceramic layers "
            "to automotive production speeds remains an engineering challenge."
        ),
    },
    {
        "id": "real-finance",
        "name": "Central Bank Policy Brief (Real)",
        "category": "Finance & Markets",
        "title": "Central bank holds benchmark rate steady amid cooling services inflation",
        "text": (
            "Monetary policymakers voted unanimously on Wednesday to keep the overnight policy rate "
            "unchanged at 4.75 percent, citing gradual moderation in core services prices and softer "
            "hiring momentum. Bond yields dipped three basis points following the statement, as economists "
            "noted the central bank avoided committing to a fixed timeline for future rate reductions."
        ),
    },
]


def _get_db_connection() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create local SQLite prediction history table if absent."""
    with _get_db_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                title TEXT NOT NULL,
                text_snippet TEXT NOT NULL,
                full_text TEXT NOT NULL,
                label TEXT NOT NULL,
                verdict_tier TEXT NOT NULL,
                fake_probability REAL NOT NULL,
                real_probability REAL NOT NULL,
                sensationalism_score REAL NOT NULL,
                attribution_score REAL NOT NULL,
                word_count INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _save_history_entry(result: dict) -> int:
    title = result.get("title") or "(Untitled Article)"
    body = result.get("text") or ""
    snippet_source = body or title
    snippet = snippet_source[:180] + ("..." if len(snippet_source) > 180 else "")
    profile = result["linguistic_profile"]
    now = datetime.now(timezone.utc).isoformat()

    with _get_db_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO prediction_history (
                created_at, title, text_snippet, full_text, label, verdict_tier,
                fake_probability, real_probability, sensationalism_score,
                attribution_score, word_count, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                title,
                snippet,
                body,
                result["label"],
                result["verdict_tier"],
                result["fake_probability"],
                result["real_probability"],
                profile["sensationalism_score"],
                profile["attribution_score"],
                profile["word_count"],
                json.dumps(result),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    metadata = get_model_metadata()
    get_pipeline()
    return jsonify(
        {
            "status": "ok",
            "service": "VeritasNLP Fake News Detection",
            "active_model": metadata["best_model"],
            "test_f1": metadata["best_metrics"]["test_f1"],
            "test_accuracy": metadata["best_metrics"]["test_accuracy"],
        }
    )


@app.route("/api/model-info", methods=["GET"])
def api_model_info():
    return jsonify(get_model_metadata())


@app.route("/api/presets", methods=["GET"])
def api_presets():
    return jsonify({"presets": SAMPLE_PRESETS})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    title = str(data.get("title", "") or "")
    text = str(data.get("text", "") or "")
    save_flag = bool(data.get("save", True))

    try:
        result = predict_article(title=title, text=text)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    history_id = _save_history_entry(result) if save_flag else None
    result["history_id"] = history_id
    return jsonify(result)


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded under form key 'file'."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Selected file is empty."}), 400

    try:
        raw_bytes = uploaded.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
        batch_result = batch_predict_df(df)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV file: {exc}"}), 400

    return jsonify(batch_result)


@app.route("/api/sample-csv", methods=["GET"])
def api_sample_csv():
    sample_rows = [
        {
            "title": "Energy regulators publish quarterly grid reliability assessment",
            "text": "In a 68-page report released Wednesday, federal energy analysts noted that reserve power margins improved in three regional grids while transmission bottlenecks persist.",
        },
        {
            "title": "SHOCKING: Miracle root eliminates diabetes in 48 hours, doctors furious!",
            "text": "Big Pharma suppressed this ancient kitchen cure for decades! Forward this urgent alert before it gets deleted from the internet forever!!",
        },
        {
            "title": "Phase III clinical trial reports modest benefit for targeted asthma therapy",
            "text": "A randomized controlled trial involving 1,420 patients across 28 clinics found that the biologic treatment reduced severe exacerbations by 31 percent compared with placebo.",
        },
        {
            "title": "LEAKED MEMO: Secret satellites altered every election vote nationwide!",
            "text": "Anonymous cyber insiders claim classified orbital satellites flipped ballots in real time while mainstream media hides the explosive scandal!",
        },
        {
            "title": "Central bank holds benchmark rate steady amid cooling inflation",
            "text": "Monetary policymakers voted unanimously to keep the overnight policy rate unchanged at 4.75 percent, citing gradual moderation in core services prices.",
        },
        {
            "title": "100% GUARANTEED: Secret government portal pays $9,800 cash rebates tonight!",
            "text": "Click the exclusive claim link within 15 minutes and enter your bank routing details before remaining bonus slots expire at midnight!",
        },
    ]
    csv_text = pd.DataFrame(sample_rows).to_csv(index=False)
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_news_articles.csv"},
    )


@app.route("/api/history", methods=["GET"])
def api_history():
    with _get_db_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, title, text_snippet, full_text, label, verdict_tier,
                   fake_probability, real_probability, sensationalism_score,
                   attribution_score, word_count, payload_json
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 50
            """
        ).fetchall()

    items = []
    for row in rows:
        items.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "title": row["title"],
                "text_snippet": row["text_snippet"],
                "full_text": row["full_text"],
                "label": row["label"],
                "verdict_tier": row["verdict_tier"],
                "fake_probability": row["fake_probability"],
                "real_probability": row["real_probability"],
                "sensationalism_score": row["sensationalism_score"],
                "attribution_score": row["attribution_score"],
                "word_count": row["word_count"],
                "payload": json.loads(row["payload_json"]),
            }
        )
    return jsonify({"history": items})


@app.route("/api/history/<int:item_id>", methods=["DELETE"])
def api_delete_history(item_id: int):
    with _get_db_connection() as conn:
        cursor = conn.execute("DELETE FROM prediction_history WHERE id = ?", (item_id,))
        conn.commit()
    if cursor.rowcount == 0:
        return jsonify({"error": "History entry not found."}), 404
    return jsonify({"deleted": item_id})


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    with _get_db_connection() as conn:
        conn.execute("DELETE FROM prediction_history")
        conn.commit()
    return jsonify({"cleared": True})


init_db()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
