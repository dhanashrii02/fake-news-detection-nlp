"""Automated tests for VeritasNLP Fake News Detection ML pipeline and Flask API."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as flask_module
from ml.nlp_features import clean_text, compute_linguistic_profile
from ml.predictor import predict_article


class VeritasNLPTestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = flask_module.app.test_client()

    def test_clean_text_and_linguistics(self) -> None:
        cleaned = clean_text("<b>SHOCKING!!</b> Check https://example.com NOW!")
        self.assertNotIn("<b>", cleaned)
        self.assertIn("urltoken", cleaned)

        profile = compute_linguistic_profile(
            "SHOCKING!! Big Pharma hides MIRACLE cure 100% guaranteed!"
        )
        self.assertGreater(profile["sensationalism_score"], 30.0)
        self.assertEqual(profile["exclamation_count"], 3)

    def test_predict_article_fake_vs_real(self) -> None:
        fake_res = predict_article(
            title="BOMBSHELL LEAK: Secret tonic cures diabetes overnight 100% guaranteed!",
            text=(
                "Whistleblowers say Big Pharma suppressed this miracle kitchen remedy for decades! "
                "Share before deleted and click the private checkout link immediately!!"
            ),
        )
        self.assertEqual(fake_res["label"], "FAKE")
        self.assertGreater(fake_res["fake_probability"], 60.0)
        self.assertTrue(len(fake_res["highlighted_spans"]) > 0)

        real_res = predict_article(
            title="Central bank holds benchmark interest rate steady",
            text=(
                "Monetary policymakers voted unanimously on Wednesday to keep the overnight policy "
                "rate unchanged at 4.75 percent, according to a quarterly economic assessment "
                "published by the central bank research department."
            ),
        )
        self.assertEqual(real_res["label"], "REAL")
        self.assertGreater(real_res["real_probability"], 60.0)

    def test_predict_validation_error(self) -> None:
        with self.assertRaises(ValueError):
            predict_article(title="", text="too short")

    def test_flask_routes_end_to_end(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")

        model_info = self.client.get("/api/model-info")
        self.assertEqual(model_info.status_code, 200)
        info_data = model_info.get_json()
        self.assertIn("leaderboard", info_data)
        self.assertGreaterEqual(len(info_data["leaderboard"]), 4)

        pred_res = self.client.post(
            "/api/predict",
            data=json.dumps(
                {
                    "title": "Researchers publish peer-reviewed battery electrolyte findings",
                    "text": (
                        "Scientists at two universities reported improved thermal stability across "
                        "900 laboratory charge cycles in a peer-reviewed engineering journal."
                    ),
                    "save": True,
                }
            ),
            content_type="application/json",
        )
        self.assertEqual(pred_res.status_code, 200)
        pred_payload = pred_res.get_json()
        self.assertIn(pred_payload["label"], {"REAL", "FAKE"})
        history_id = pred_payload.get("history_id")
        self.assertIsNotNone(history_id)

        hist_res = self.client.get("/api/history")
        self.assertEqual(hist_res.status_code, 200)
        self.assertTrue(any(item["id"] == history_id for item in hist_res.get_json()["history"]))

        del_res = self.client.delete(f"/api/history/{history_id}")
        self.assertEqual(del_res.status_code, 200)

    def test_batch_csv_and_sample_download(self) -> None:
        sample_resp = self.client.get("/api/sample-csv")
        self.assertEqual(sample_resp.status_code, 200)

        csv_bytes = io.BytesIO(sample_resp.data)
        batch_resp = self.client.post(
            "/api/batch-predict",
            data={"file": (csv_bytes, "sample_news_articles.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(batch_resp.status_code, 200)
        batch_json = batch_resp.get_json()
        self.assertEqual(batch_json["summary"]["total"], 6)
        self.assertEqual(len(batch_json["results"]), 6)

    def test_streamlit_app_renders(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py")).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertTrue(len(at.title) >= 1)


if __name__ == "__main__":
    unittest.main()
