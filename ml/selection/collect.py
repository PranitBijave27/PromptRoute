"""Optional CPU-only collection. Downloads public weights, never transmits prompts."""
import json
from contextlib import closing
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from time import perf_counter
from urllib.request import urlopen

from ..encoder import CACHE

ROOT = Path(__file__).parent
MODELS = {
    "smol": ("bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf",
             "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"),
    "qwen": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf",
             "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
}


def weights(name):
    url, digest = MODELS[name]
    CACHE.mkdir(exist_ok=True)
    path = CACHE / (name + ".gguf")
    if not path.exists():
        temp = path.with_suffix(".part")
        with urlopen("https://huggingface.co/" + url, timeout=300) as response, temp.open("wb") as out:
            copyfileobj(response, out)
        temp.replace(path)
    with path.open("rb") as data:
        if file_digest(data, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid model file {path}. Remove it and retry.")
    return str(path)


def generate(model, prompt):
    result = model.create_chat_completion(
        messages=[{"role": "system", "content": "Give only the shortest correct answer. No explanation or units."},
                  {"role": "user", "content": prompt}],
        temperature=0, max_tokens=16, stop=["\n"])
    return result["choices"][0]["message"]["content"].strip()


def collect():
    from llama_cpp import Llama
    rows = [json.loads(line) for line in (ROOT / "questions.jsonl").read_text().splitlines()]
    records = []
    for name in MODELS:
        with closing(Llama(model_path=weights(name), n_ctx=512, n_threads=4, n_threads_batch=4,
                   seed=27, chat_format="chatml", verbose=False)) as model:
            generate(model, "What is 1 + 1?")
            for row in rows:
                start = perf_counter()
                answer = generate(model, row["prompt"])
                records.append({"id": row["id"], "model": name, "answer": answer,
                                "latencyMs": round(1000 * (perf_counter() - start), 3)})
        print(name, len(rows), "responses", flush=True)
    (CACHE / "unreviewed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


if __name__ == "__main__":
    collect()
