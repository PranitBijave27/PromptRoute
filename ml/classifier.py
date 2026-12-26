"""Portable logistic heads over MiniLM vectors. No pickle or training data at runtime."""
import json
import numpy as np

from .encoder import Encoder, REVISION, ROOT

WEIGHTS = ROOT / "weights.json"
TARGETS = ("task", "complexity")


def features(vectors, prompts, use_length):
    if not use_length:
        return vectors
    # A fixed scale keeps the extra feature comparable with unit-normalized vectors.
    length = np.log1p([len(p.split()) for p in prompts]) / 3
    return np.column_stack((vectors, length))


def probabilities(head, vectors, prompts):
    x = features(vectors, prompts, head["use_length"])
    scores = x @ np.asarray(head["coef"]).T + head["intercept"]
    if scores.shape[1] == 1:  # sklearn stores just the positive logit for two classes.
        scores = np.column_stack((np.zeros(len(x)), scores[:, 0]))
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class Classifier:
    def __init__(self):
        self.heads = json.loads(WEIGHTS.read_text(encoding="utf-8"))
        if self.heads["encoder"] != REVISION:
            raise ValueError("Encoder revision differs from training")
        self.encoder = Encoder()

    def predict(self, prompt):
        prompt = prompt.strip()
        if not 1 <= len(prompt) <= 4000:
            raise ValueError("Expected 1 to 4000 characters")
        vector = self.encoder.encode([prompt])
        result = {}
        for key in TARGETS:
            head = self.heads[key]
            scores = probabilities(head, vector, [prompt])[0]
            result[key] = head["labels"][int(scores.argmax())]
            result[key + "Score"] = round(float(scores.max()), 4)
        return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict the task and difficulty of one prompt")
    parser.add_argument("prompt")
    args = parser.parse_args()
    print(json.dumps(Classifier().predict(args.prompt)))
