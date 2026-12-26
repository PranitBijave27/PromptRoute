import json
import unittest

import numpy as np
from fastapi.testclient import TestClient

from .api import app
from .selection.router import ROOT, NAMES
from .selection.train import paired, fit, preference


class SelectionTests(unittest.TestCase):
    def setUp(self):
        def read(file):
            return [json.loads(line) for line in (ROOT / file).read_text().splitlines()]
        self.rows = read("questions.jsonl")
        self.responses = read("responses.jsonl")

    def test_pair_integrity(self):
        self.assertEqual(len(paired(self.rows, self.responses)), 192)
        with self.assertRaises(ValueError):
            paired(self.rows, self.responses[:-1])
        with self.assertRaises(ValueError):
            paired(self.rows, self.responses + self.responses[:1])

    def test_held_out_answers_cannot_change_fit(self):
        paired(self.rows, self.responses)
        vectors = np.random.default_rng(27).normal(size=(len(self.rows), 12))
        before = fit(self.rows, vectors)
        for row in self.rows:
            if row["split"] == "test":
                row["scores"].clear()
        self.assertEqual(before, fit(self.rows, vectors))

    def test_correctness_precedes_latency(self):
        row = {"scores": {"smol": 0, "qwen": 1}, "ms": {"smol": 10, "qwen": 100}}
        self.assertEqual(preference(row), 1)
        row["scores"]["smol"] = 1
        self.assertEqual(preference(row), -1)
        row["scores"] = {"smol": 0, "qwen": 0}
        self.assertEqual(preference(row), 0)

    def test_local_preview(self):
        with TestClient(app) as client:
            response = client.post("/select", json={"prompt": "What planet is closest to Earth?"})
            self.assertIn(response.json()["model"], NAMES.values())
            self.assertEqual(client.post("/select", json={"prompt": ""}).status_code, 422)
