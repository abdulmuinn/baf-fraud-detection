"""Unit test sanitasi dan integrasi trace tanpa server MLflow eksternal."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from prediction_tracking import sanitize_request


ROOT = Path(__file__).resolve().parent.parent


class PredictionTracingTests(unittest.TestCase):
    def test_sensitive_fields_redacted(self):
        payload = {
            "income": 0.9,
            "name_email_similarity": 0.9865,
            "source": "INTERNET",
            "device_os": "linux",
        }
        sanitized = sanitize_request(payload)
        self.assertEqual(sanitized["features"]["income"], "[REDACTED]")
        self.assertEqual(sanitized["features"]["name_email_similarity"], "[REDACTED]")
        self.assertEqual(sanitized["features"]["source"], "INTERNET")
        self.assertNotIn("x-api-key", str(sanitized))

    def test_valid_prediction_records_trace_without_changing_response(self):
        payload = json.loads((ROOT / "contoh_request.json").read_text(encoding="utf-8"))
        with patch.dict(os.environ, {"BAF_API_KEY": "test-key", "BAF_MLFLOW_ENABLED": "0"}):
            with patch("main.record_prediction_trace") as trace:
                with TestClient(app) as client:
                    response = client.post("/predict", headers={"x-api-key": "test-key"}, json=payload)
                    self.assertEqual(response.status_code, 200)
                    self.assertIn("fraud_score", response.json())
                    trace.assert_called_once()
                    args = trace.call_args.args
                    self.assertEqual(args[0], payload["features"])
                    self.assertEqual(args[1], response.json())
                    self.assertGreaterEqual(args[2], 0)

    def test_invalid_key_does_not_record_trace(self):
        payload = json.loads((ROOT / "contoh_request.json").read_text(encoding="utf-8"))
        with patch.dict(os.environ, {"BAF_API_KEY": "test-key", "BAF_MLFLOW_ENABLED": "0"}):
            with patch("main.record_prediction_trace") as trace:
                with TestClient(app) as client:
                    response = client.post("/predict", headers={"x-api-key": "invalid"}, json=payload)
                    self.assertEqual(response.status_code, 403)
                    trace.assert_not_called()

    def test_missing_feature_does_not_record_trace(self):
        payload = json.loads((ROOT / "contoh_request.json").read_text(encoding="utf-8"))
        payload["features"].pop("income")
        with patch.dict(os.environ, {"BAF_API_KEY": "test-key", "BAF_MLFLOW_ENABLED": "0"}):
            with patch("main.record_prediction_trace") as trace:
                with TestClient(app) as client:
                    response = client.post("/predict", headers={"x-api-key": "test-key"}, json=payload)
                    self.assertEqual(response.status_code, 422)
                    trace.assert_not_called()

    def test_disabled_tracking_returns_false(self):
        from prediction_tracking import setup_prediction_tracking, record_prediction_trace
        with patch.dict(os.environ, {"BAF_MLFLOW_ENABLED": "0"}):
            self.assertFalse(setup_prediction_tracking())
            self.assertFalse(record_prediction_trace({"income": 1}, {"is_fraud": False}, 1.0))


if __name__ == "__main__":
    unittest.main()
