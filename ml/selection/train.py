"""Fit on paired training outcomes and replay held-out choices against both models."""
import json
import math
from statistics import median

import numpy as np
from sklearn.linear_model import Ridge

from ..encoder import Encoder, REVISION
from .router import NAMES, ROOT, choose


def normalize(text):
    return " ".join(text.casefold().split()).strip(" .!'\"`")


def paired(questions, responses):
    lookup = {}
    for r in responses:
        pair = (r["id"], r["model"])
        if pair in lookup or not math.isfinite(r["latencyMs"]) or r["latencyMs"] < 0:
            raise ValueError(f"Invalid observation {pair}")
        lookup[pair] = r
    if len({normalize(q["prompt"]) for q in questions}) != len(questions):
        raise ValueError("Repeated prompt")
    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Repeated id")
    if {q["split"] for q in questions} != {"train", "test"}:
        raise ValueError("Expected train and test")
    if set(lookup) != {(q["id"], name) for q in questions for name in NAMES}:
        raise ValueError("Incomplete or unexpected model pairs")
    for q in questions:
        valid = {normalize(a) for a in q["answers"]}
        if not valid or "" in valid:
            raise ValueError("Missing reference")
        q["exact"] = {name: int(normalize(lookup[q["id"], name]["answer"]) in valid)
                       for name in NAMES}
        q["scores"] = {name: lookup[q["id"], name].get("correct") for name in NAMES}
        if any(v not in (0, 1) for v in q["scores"].values()):
            raise ValueError("Review each answer and supply a binary correct field")
        if any(q["exact"][k] > q["scores"][k] for k in NAMES):
            raise ValueError(f"Recheck rejected reference answer for {q['id']}")
        q["ms"] = {name: lookup[q["id"], name]["latencyMs"] for name in NAMES}
    return lookup


def preference(row):
    # Correctness wins. Only break successful ties when one run is at least 10% faster.
    a, b = row["scores"]["smol"], row["scores"]["qwen"]
    if a != b or not a:
        return b - a
    x, y = row["ms"]["smol"], row["ms"]["qwen"]
    return int(y < 0.9*x) - int(x < 0.9*y)


def fit(rows, vectors):
    train = [i for i, row in enumerate(rows) if row["split"] == "train"]
    delta = [preference(rows[i]) for i in train]
    reg = Ridge(alpha=1.0).fit(vectors[train], delta)
    return {"encoder": REVISION, "coef": reg.coef_.tolist(), "intercept": float(reg.intercept_)}


def main():
    def read(name):
        return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
    questions = read("questions.jsonl")
    lookup = paired(questions, read("responses.jsonl"))
    encoder = Encoder()
    vectors = np.vstack([encoder.encode([q["prompt"] for q in questions[i:i+16]])
                         for i in range(0, len(questions), 16)])
    weights = fit(questions, vectors)
    test = [(q, choose(weights, vec)) for q, vec in zip(questions, vectors) if q["split"] == "test"]
    report = {"train": len(questions) - len(test), "test": len(test),
              "eitherCorrect": sum(max(q["scores"].values()) for q, _ in test)}
    for policy in [*NAMES, "learned"]:
        choices = [(q, selected if policy == "learned" else policy) for q, selected in test]
        report[policy] = {
            "exact": sum(q["exact"][name] for q, name in choices),
            "correct": sum(q["scores"][name] for q, name in choices),
            "medianGenerationMs": median(lookup[q["id"], name]["latencyMs"] for q, name in choices),
            "selections": {k: sum(name == k for _, name in choices) for k in NAMES},
        }
    print(json.dumps(report, indent=2))
    for name, content in [("selector", weights), ("evaluation", report)]:
        (ROOT / (name + ".json")).write_text(json.dumps(content, indent=2) + "\n")


if __name__ == "__main__":
    main()
