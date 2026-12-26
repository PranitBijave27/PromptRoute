"""Select hyperparameters on validation. Only --evaluate reads the held-out test set."""
import argparse
import json
from hashlib import sha256
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .classifier import TARGETS, WEIGHTS, features, probabilities
from .encoder import Encoder, REVISION, ROOT


def load(part, encoder):
    raw = (ROOT / "data" / "splits" / f"{part}.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    prompts = [r["prompt"] for r in rows]
    vectors = np.vstack([encoder.encode(prompts[i:i+16]) for i in range(0, len(rows), 16)])
    return dict(prompts=prompts, vectors=vectors, digest=sha256(raw).hexdigest(),
                **{key: [r[key] for r in rows] for key in TARGETS})


def train_head(train, val, key):
    candidates = []
    for use_length, c in product([False, True], [0.5, 2, 8, 32]):
        model = LogisticRegression(C=c, max_iter=1000)
        model.fit(features(train["vectors"], train["prompts"], use_length), train[key])
        predictions = model.predict(features(val["vectors"], val["prompts"], use_length))
        score = f1_score(val[key], predictions, average="macro")
        candidates.append((score, {
            "labels": model.classes_.tolist(), "use_length": use_length, "C": c,
            "coef": model.coef_.tolist(), "intercept": model.intercept_.tolist(),
        }))
    return max(candidates, key=lambda candidate: candidate[0])[1]


def evaluate(heads, data):
    results = {"samples": len(data["prompts"]), "sha256": data["digest"]}
    correct = np.ones(results["samples"], dtype=bool)
    for key in TARGETS:
        head = heads[key]
        labels = head["labels"]
        pred = np.array(labels)[probabilities(head, data["vectors"], data["prompts"]).argmax(axis=1)]
        truth = data[key]
        correct &= pred == truth
        results[key] = {
            "labels": labels, "accuracy": accuracy_score(truth, pred),
            "macro_f1": f1_score(truth, pred, average="macro"),
            "confusion_matrix": confusion_matrix(truth, pred, labels=labels).tolist(),
            "report": classification_report(truth, pred, output_dict=True, zero_division=0),
        }
    results["both_correct"] = int(correct.sum())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    encoder = Encoder()
    train, val = load("train", encoder), load("validation", encoder)
    heads = {"encoder": REVISION, "train_sha256": train["digest"]}
    for key in TARGETS:
        heads[key] = train_head(train, val, key)
    WEIGHTS.write_text(json.dumps(heads, indent=2) + "\n", encoding="utf-8")
    results = {"validation": evaluate(heads, val)}
    if args.evaluate:
        results["test"] = evaluate(heads, load("test", encoder))
    for part, metrics in results.items():
        print(part, "both correct", metrics["both_correct"], "/", metrics["samples"])
        for key in TARGETS:
            print(key, "C", heads[key]["C"], "length", heads[key]["use_length"],
                  "accuracy", round(metrics[key]["accuracy"], 4),
                  "macro F1", round(metrics[key]["macro_f1"], 4))
    (ROOT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
