# VeritasNLP — Fake News Detection System (NLP)

An end-to-end **Fake News Detection & Forensic Linguistics** web application powered by **Python**, **scikit-learn**, **Flask**, and an interactive glassmorphic dashboard (Dark & Light modes).

## Key Features

- **Hybrid NLP Feature Pipeline (`FeatureUnion`)**:
  - **Word N-grams (1–2 grams)** with sublinear TF-IDF scaling and HTML/URL/email normalization.
  - **Character N-grams (3–5 `char_wb`)** capturing morphological cues, clickbait punctuation, and stylistic patterns.
  - **11 Forensic Linguistic Signals** (`Sensationalism Index`, `Attribution Index`, `ALL-CAPS Ratio`, exclamation/question density, lexical diversity, quote density, hedging markers, and document length).
- **Multi-Model Benchmark & Auto-Selection**: Trains and evaluates **Logistic Regression**, **Calibrated LinearSVC**, **SGD Classifier (Log-Loss)**, and **Calibrated Passive-Aggressive Classifier** via 5-fold Stratified Cross-Validation and holdout evaluation, automatically deploying the top model.
- **Token-Level Explainable AI (XAI)**: Highlights exact words and phrases in the analyzed text driving a `FAKE` (red) vs. `REAL` (emerald) prediction, paired with top n-gram contribution bars and tailored verification notes.
- **Batch CSV Scanner**: Drag-and-drop CSV upload (`title`, `text` columns) with downloadable sample CSV, summary KPIs, and CSV export.
- **SQLite Verification History**: Persists saved article scans locally (`data/predictions.db`) for quick reload and comparison.

## Project Structure

```text
fake_news_detection_nlp/
├── app.py                     # Flask server & REST APIs
├── ml/
│   ├── nlp_features.py        # Text cleaner & 11-feature linguistic forensics extractor
│   ├── dataset_builder.py     # Multi-domain REAL/FAKE news corpus generator
│   ├── train_model.py         # Multi-model CV benchmark & model/metadata export
│   └── predictor.py           # Inference, token-level XAI heatmap & batch scoring
├── data/
│   └── fake_news_dataset.csv  # Generated topic-matched news corpus (900 unique articles)
├── models/
│   ├── fake_news_pipeline.joblib
│   └── model_metadata.json
├── templates/
│   └── index.html             # Multi-view NLP dashboard
├── static/
│   ├── css/style.css          # Dark & Light glassmorphic theme
│   └── js/app.js              # Interactive UI & API controller
├── tests/
│   └── test_app.py            # Automated ML & Flask integration tests
├── Dockerfile
├── Procfile
├── render.yaml
└── requirements.txt
```

## Quick Start (Local)

```bash
pip install -r requirements.txt
python ml/train_model.py
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Train on a Custom Dataset (Optional)

You can retrain the entire NLP pipeline on any external dataset CSV (e.g., Kaggle WELFake/ISOT) containing `text` and `label` (`FAKE`/`REAL` or `1`/`0`) columns:

```bash
python ml/train_model.py --dataset path/to/your_news_dataset.csv
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## API Endpoints

- `GET /api/health` — Service & active model status
- `GET /api/model-info` — Benchmark leaderboard & global top n-gram indicators
- `GET /api/presets` — Built-in sample articles for quick testing
- `POST /api/predict` — Single-article classification, token heatmap & verification notes
- `POST /api/batch-predict` — Batch CSV upload prediction
- `GET /api/sample-csv` — Download sample CSV for batch testing
- `GET /api/history` / `DELETE /api/history/<id>` / `POST /api/history/clear` — Manage saved predictions
