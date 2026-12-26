"""Pinned local MiniLM embeddings. Only the setup command downloads files."""
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "artifacts"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BASE = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REVISION}"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def prepare(download=False):
    for name, digest in FILES.items():
        path = CACHE / Path(name).name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        if not download:
            raise RuntimeError(f"Missing or damaged {path.name}. Run python -m ml.encoder")
        CACHE.mkdir(exist_ok=True)
        temporary = path.with_suffix(".part")
        with urlopen(f"{BASE}/{name}", timeout=180) as response, temporary.open("wb") as out:
            copyfileobj(response, out)
        if sha256(temporary.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Checksum mismatch for {name}")
        temporary.replace(path)


class Encoder:
    def __init__(self):
        prepare()
        self.tokens = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        self.tokens.enable_truncation(max_length=256)
        self.tokens.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(CACHE / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, prompts):
        tokens = self.tokens.encode_batch(prompts)
        inputs = {
            "input_ids": np.array([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": np.array([t.attention_mask for t in tokens], dtype=np.int64),
            "token_type_ids": np.array([t.type_ids for t in tokens], dtype=np.int64),
        }
        hidden = self.session.run(None, inputs)[0]
        mask = inputs["attention_mask"][..., None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    prepare(download=True)
    print("MiniLM encoder files verified")
