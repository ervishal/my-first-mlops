import unittest
from unittest.mock import patch

from app import app, model


class PredictionAPITest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok"})

    def test_known_iris_prediction(self):
        response = self.client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"prediction": 0})

    def test_non_json_content_type_returns_json_error(self):
        response = self.client.post("/predict", data="plain text", content_type="text/plain")
        self.assertEqual(response.status_code, 415)
        self.assertIn("error", response.get_json())

    def test_malformed_json_returns_json_error(self):
        response = self.client.post("/predict", data="{", content_type="application/json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_missing_features_or_non_object(self):
        for payload in ({}, ["features"], 1):
            with self.subTest(payload=payload):
                response = self.client.post("/predict", json=payload)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_invalid_features(self):
        for features in (
            None, "5.1,3.5,1.4,0.2", [5.1, 3.5, 1.4],
            [5.1, 3.5, 1.4, 0.2, 1], [True, 3.5, 1.4, 0.2], ["5.1", 3.5, 1.4, 0.2],
            [float("nan"), 3.5, 1.4, 0.2], [float("inf"), 3.5, 1.4, 0.2],
        ):
            with self.subTest(features=features):
                response = self.client.post("/predict", json={"features": features})
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.get_json())

    def test_unexpected_model_error_is_not_exposed(self):
        with patch.object(model, "predict", side_effect=RuntimeError("internal detail")):
            with self.assertLogs(app.logger, level="ERROR"):
                response = self.client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.get_json(), {"error": "Prediction failed"})


if __name__ == "__main__":
    unittest.main()
