import unittest

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from .api import app
from .classifier import probabilities
from .encoder import Encoder


class InferenceTests(unittest.TestCase):
    def test_portable_weights_match_sklearn(self):
        x = np.random.default_rng(27).normal(size=(24, 5))
        for n in (2, 4):
            fitted = LogisticRegression().fit(x, np.arange(len(x)) % n)
            head = dict(coef=fitted.coef_.tolist(), intercept=fitted.intercept_.tolist(),
                        use_length=False)
            np.testing.assert_allclose(probabilities(head, x, []), fitted.predict_proba(x))

    def test_padding_does_not_change_embedding(self):
        encoder = Encoder()
        prompt = "What is a queue?"
        vector = encoder.encode([prompt])
        batch = encoder.encode([prompt, "another word " * 300])
        self.assertEqual(vector.shape, (1, 384))
        np.testing.assert_allclose(np.linalg.norm(vector), 1, atol=1e-6)
        np.testing.assert_allclose(vector[0], batch[0], atol=1e-5)

    def test_http_inference(self):
        with TestClient(app) as client:
            response = client.post("/classify", json={
                "prompt": "Implement a binary search tree in C++ with insert and delete."
            })
            self.assertEqual(response.status_code, 200)
            prediction = response.json()
            self.assertEqual(prediction["task"], "coding")
            self.assertEqual(prediction["complexity"], "advanced")
            for key in ("taskScore", "complexityScore"):
                self.assertTrue(0 <= prediction[key] <= 1)
            for bad in (" ", "x"*4001, None, 123):
                self.assertEqual(client.post("/classify", json={"prompt": bad}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
