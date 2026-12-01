"""Streamlit Cloud entrypoint for VeritasNLP — Fake News Detection System."""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.predictor import batch_predict_df, get_model_metadata, predict_article
from ml.presets import SAMPLE_PRESETS

st.set_page_config(
    page_title="VeritasNLP — Fake News Detection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .verdict-card {
        padding: 1.1rem 1.3rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .verdict-fake {
        background: rgba(239, 68, 68, 0.14);
        border-color: rgba(239, 68, 68, 0.45);
    }
    .verdict-real {
        background: rgba(16, 185, 129, 0.14);
        border-color: rgba(16, 185, 129, 0.45);
    }
    .heatmap-wrap {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1rem;
        line-height: 1.75;
        font-size: 0.96rem;
    }
    .tok-fake {
        background: rgba(239, 68, 68, 0.28);
        border-bottom: 2px solid #ef4444;
        padding: 1px 4px;
        border-radius: 4px;
    }
    .tok-real {
        background: rgba(16, 185, 129, 0.25);
        border-bottom: 2px solid #10b981;
        padding: 1px 4px;
        border-radius: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_heatmap(spans: list[dict]) -> str:
    parts: list[str] = []
    for span in spans:
        text = html.escape(span["text"])
        sig = span["signal"]
        if sig == "fake":
            parts.append(f'<span class="tok-fake" title="Fake cue ({span["score"]})">{text}</span>')
        elif sig == "real":
            parts.append(f'<span class="tok-real" title="Credible cue ({span["score"]})">{text}</span>')
        else:
            parts.append(text)
    return f'<div class="heatmap-wrap">{"".join(parts)}</div>'


def main() -> None:
    metadata = get_model_metadata()
    best_metrics = metadata["best_metrics"]

    with st.sidebar:
        st.title("VeritasNLP")
        st.caption("Fake News Detection & Forensic Linguistics")
        st.success(
            f"Active Model: **{metadata['best_model']}**\n\n"
            f"Test F1: **{best_metrics['test_f1'] * 100:.1f}%** | "
            f"ROC-AUC: **{best_metrics['test_roc_auc']:.3f}**"
        )
        st.markdown("---")
        st.markdown(
            "**Pipeline Architecture**\n"
            "- Word TF-IDF (1–2 grams)\n"
            "- Char N-grams (3–5 `char_wb`)\n"
            "- 11 Forensic Linguistic Signals"
        )
        if "history" not in st.session_state:
            st.session_state.history = []
        if st.session_state.history:
            st.markdown("---")
            st.caption(f"Session Scans: {len(st.session_state.history)}")

    st.title("VeritasNLP — Fake News Detection")
    st.caption(
        "Hybrid NLP classifier with token-level Explainable AI (XAI) heatmaps, forensic linguistic scoring, and batch CSV verification."
    )

    tab_analyze, tab_batch, tab_insights, tab_history = st.tabs(
        ["Article Analyzer", "Batch CSV", "Model Insights", "Session History"]
    )

    # ---------------- TAB 1: ARTICLE ANALYZER ----------------
    with tab_analyze:
        if "input_title" not in st.session_state:
            st.session_state.input_title = SAMPLE_PRESETS[0]["title"]
        if "input_text" not in st.session_state:
            st.session_state.input_text = SAMPLE_PRESETS[0]["text"]

        st.markdown("**Load a sample article:**")
        preset_cols = st.columns(len(SAMPLE_PRESETS))
        for col, preset in zip(preset_cols, SAMPLE_PRESETS):
            if col.button(preset["name"], width="stretch"):
                st.session_state.input_title = preset["title"]
                st.session_state.input_text = preset["text"]

        col_left, col_right = st.columns([1.05, 1], gap="large")

        with col_left:
            title_val = st.text_input(
                "Headline / Title (optional)",
                key="input_title",
                placeholder="Enter news headline...",
            )
            text_val = st.text_area(
                "Article Body / Claim Text",
                key="input_text",
                height=240,
                placeholder="Paste the news article or viral claim to verify...",
            )
            analyze_clicked = st.button("Analyze Article", type="primary", width="stretch")

        with col_right:
            if analyze_clicked or (title_val.strip() or text_val.strip()):
                try:
                    res = predict_article(title=title_val, text=text_val)
                    if analyze_clicked:
                        st.session_state.history.insert(0, res)

                    is_fake = res["label"] == "FAKE"
                    card_cls = "verdict-fake" if is_fake else "verdict-real"
                    st.markdown(
                        f"""
                        <div class="verdict-card {card_cls}">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                                <div>
                                    <span style="font-weight:800;letter-spacing:0.08em;">{res['label']}</span>
                                    <h3 style="margin:0.2rem 0 0;">{html.escape(res['verdict_tier'])}</h3>
                                </div>
                                <div style="text-align:right;">
                                    <div style="font-size:1.75rem;font-weight:800;">{res['confidence']:.1f}%</div>
                                    <div style="font-size:0.8rem;opacity:0.8;">Confidence</div>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    p1, p2 = st.columns(2)
                    p1.metric("Real Probability", f"{res['real_probability']:.1f}%")
                    p2.metric("Fake Probability", f"{res['fake_probability']:.1f}%")
                    st.progress(min(max(res["fake_probability"] / 100.0, 0.0), 1.0), text="Misinformation Risk Meter")

                    prof = res["linguistic_profile"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Sensationalism", f"{prof['sensationalism_score']}/100")
                    m2.metric("Attribution", f"{prof['attribution_score']}/100")
                    m3.metric("ALL-CAPS", f"{prof['caps_word_ratio'] * 100:.1f}%")
                    m4.metric("Words", str(prof["word_count"]))

                    st.subheader("Token-Level Forensic Heatmap")
                    st.caption("Red = pushes toward FAKE • Green = pushes toward REAL")
                    st.markdown(_render_heatmap(res["highlighted_spans"]), unsafe_allow_html=True)

                    d1, d2 = st.columns(2)
                    with d1:
                        st.markdown("**Top Fake-Signal N-grams**")
                        if res["top_fake_tokens"]:
                            st.dataframe(
                                pd.DataFrame(res["top_fake_tokens"]).rename(
                                    columns={"token": "N-gram", "impact": "Weight"}
                                ),
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.info("No strong fake-signal tokens detected.")
                    with d2:
                        st.markdown("**Top Credibility N-grams**")
                        if res["top_real_tokens"]:
                            st.dataframe(
                                pd.DataFrame(res["top_real_tokens"]).rename(
                                    columns={"token": "N-gram", "impact": "Weight"}
                                ),
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.info("No strong credibility tokens detected.")

                    st.markdown("**Forensic Verification Notes**")
                    for note in res["verification_notes"]:
                        st.markdown(f"- {note}")

                except ValueError as exc:
                    st.warning(str(exc))

    # ---------------- TAB 2: BATCH CSV ----------------
    with tab_batch:
        st.subheader("Batch CSV Verification")
        st.caption("Upload a CSV with a `text` column (and optional `title` column).")

        sample_df = pd.DataFrame(
            [
                {"title": p["title"], "text": p["text"]}
                for p in SAMPLE_PRESETS
            ]
        )
        st.download_button(
            "Download Sample CSV",
            data=sample_df.to_csv(index=False),
            file_name="sample_news_articles.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            try:
                df = pd.read_csv(uploaded)
                batch_res = batch_predict_df(df)
                summary = batch_res["summary"]
                results_df = pd.DataFrame(batch_res["results"])

                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Articles Scanned", summary["total"])
                k2.metric("Flagged Fake", summary["fake_count"])
                k3.metric("Verified Real", summary["real_count"])
                k4.metric("Misinformation Rate", f"{summary['fake_rate']}%")

                st.dataframe(results_df, hide_index=True, width="stretch")
                st.download_button(
                    "Export Results CSV",
                    data=results_df.to_csv(index=False),
                    file_name="veritas_batch_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Could not process CSV: {exc}")

    # ---------------- TAB 3: MODEL INSIGHTS ----------------
    with tab_insights:
        st.subheader("NLP Benchmark Leaderboard")
        ds = metadata["dataset"]
        st.caption(
            f"Corpus: {ds['total_articles']} articles ({ds['real_count']} Real / {ds['fake_count']} Fake) • "
            f"Train: {ds['train_size']} / Holdout Test: {ds['test_size']}"
        )
        lb_df = pd.DataFrame(metadata["leaderboard"])[
            [
                "model_name",
                "cv_f1_mean",
                "test_accuracy",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_roc_auc",
            ]
        ]
        st.dataframe(lb_df, hide_index=True, width="stretch")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Global Misinformation Indicators**")
            st.dataframe(
                pd.DataFrame(metadata["top_indicators"]["fake_indicators"]),
                hide_index=True,
                width="stretch",
            )
        with g2:
            st.markdown("**Global Credibility Indicators**")
            st.dataframe(
                pd.DataFrame(metadata["top_indicators"]["real_indicators"]),
                hide_index=True,
                width="stretch",
            )

    # ---------------- TAB 4: SESSION HISTORY ----------------
    with tab_history:
        st.subheader("Session Verification History")
        if not st.session_state.history:
            st.info("Click 'Analyze Article' in the first tab to save scans to this session.")
        else:
            if st.button("Clear Session History"):
                st.session_state.history = []
                st.rerun()
            for idx, item in enumerate(st.session_state.history, start=1):
                st.markdown(
                    f"**#{idx} [{item['label']} — {item['confidence']:.1f}%]** "
                    f"{item['title'] or '(Untitled)'}"
                )
                st.caption(item["text"][:180] + ("..." if len(item["text"]) > 180 else ""))


if __name__ == "__main__":
    main()
