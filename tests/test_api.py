
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from main import app


ROOT = Path(__file__).resolve().parent.parent
TEST_KEY = "local-only-test-key"


class APITests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.env_patch = patch.dict(
            os.environ,
            {"BAF_API_KEY": TEST_KEY}
        )
        cls.env_patch.start()

        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

        cls.payload = json.loads(
            (ROOT / "contoh_request.json").read_text(
                encoding="utf-8"
            )
        )

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        cls.env_patch.stop()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

    def test_valid_key(self):
        response = self.client.post(
            "/predict",
            headers={"x-api-key": TEST_KEY},
            json=self.payload
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("fraud_score", response.json())

    def test_invalid_key(self):
        response = self.client.post(
            "/predict",
            headers={"x-api-key": "wrong-key"},
            json=self.payload
        )
        self.assertEqual(response.status_code, 403)

    def test_no_key(self):
        response = self.client.post(
            "/predict",
            json=self.payload
        )
        self.assertEqual(response.status_code, 403)

    def test_missing_feature(self):
        payload = {
            "features": dict(self.payload["features"])
        }
        payload["features"].pop("income")

        response = self.client.post(
            "/predict",
            headers={"x-api-key": TEST_KEY},
            json=payload
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
