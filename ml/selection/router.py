"""A local model selector independent of task labels, rules and provider prices."""
import json
from contextlib import closing
from pathlib import Path

import numpy as np

from ..encoder import REVISION

ROOT = Path(__file__).parent
NAMES = {"smol": "SmolLM2-135M-Instruct", "qwen": "Qwen2.5-0.5B-Instruct"}


def choose(weights, vector):
    if weights["encoder"] != REVISION:
        raise ValueError("Encoder version mismatch")
    margin = float(np.dot(vector, weights["coef"]) + weights["intercept"])
    return "qwen" if margin > 0 else "smol"


class LocalRouter:
    def __init__(self, encoder):
        self.encoder = encoder
        self.weights = json.loads((ROOT / "selector.json").read_text())

    def select(self, prompt):
        key = choose(self.weights, self.encoder.encode([prompt])[0])
        return {"model": NAMES[key], "source": "learned", "preview": True}


if __name__ == "__main__":
    import argparse
    from ..encoder import Encoder
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--answer", action="store_true", help="Run the selected GGUF locally")
    args = parser.parse_args()
    if not 1 <= len(args.prompt.strip()) <= 500:
        parser.error("Supply a short question of 1 to 500 characters")
    result = LocalRouter(Encoder()).select(args.prompt.strip())
    if args.answer:
        from llama_cpp import Llama
        from .collect import generate, weights
        name = next(k for k, v in NAMES.items() if v == result["model"])
        with closing(Llama(model_path=weights(name), n_ctx=2048, seed=27, chat_format="chatml",
                   n_threads=4, n_threads_batch=4, verbose=False)) as model:
            result.update(preview=False, answer=generate(model, args.prompt.strip()))
    print(json.dumps(result))
