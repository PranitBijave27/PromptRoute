# PromptRoute

PromptRoute is an experimental gateway for choosing an LLM based on what a user asks. A short definition, a C++ implementation and a proof can all mention binary search, yet require different capabilities. This project starts by predicting the **task** and **difficulty** of a prompt.

**Current release — Step 3.** Run the classifier locally from Python or call it through an Express API. The trained classification weights are included. After a one-time encoder download, inference runs on CPU without an API key, database or external model request. Model selection and answer generation are future work.

## Try a prompt

From the repository root, use Python 3.12 and Node.js 24. The following commands work in Windows PowerShell. On macOS or Linux, use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`.

```powershell
git clone https://github.com/PranitBijave27/PromptRoute.git
cd PromptRoute
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.\.venv\Scripts\python.exe -m ml.encoder
.\.venv\Scripts\python.exe -m ml.classifier "What is binary search?"
```

The encoder setup downloads about 91 MB from Hugging Face into `ml/artifacts/` and verifies both files. The CLI should print a result similar to this one.

```json
{
  "task": "knowledge",
  "taskScore": 0.6366,
  "complexity": "basic",
  "complexityScore": 0.6644
}
```

Each score is the winning class's probability estimate from its own classifier. These estimates are uncalibrated. A score of 0.64 does not establish a 64% chance of a correct route.

## Run the HTTP API

Start the inference service in one terminal. Keep it running.

```powershell
.\.venv\Scripts\python.exe -m uvicorn ml.api:app --host 127.0.0.1 --port 8000
```

Start the gateway in a second terminal at the repository root.

```powershell
npm ci
npm run dev
```

Send a request from PowerShell or Postman. The body must contain only a string called `prompt`.

```powershell
$body = @{ prompt = "Implement a binary search tree in C++ with insert and delete." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:3000/api/v1/classify -ContentType "application/json" -Body $body
```

| Example prompt | Predicted task | Predicted difficulty |
| --- | --- | --- |
| What is binary search? | knowledge | basic |
| Implement a binary search tree in C++ with insert and delete. | coding | advanced |
| Write a short thank you email to a recruiter. | writing | basic |
| Find a counterexample to the greedy strategy and prove it is minimal. | reasoning | advanced |

These examples were run through both services. See the held-out results below for performance across the evaluation set.

## Request flow

```mermaid
flowchart TD
    A[Client] --> B[Express gateway on port 3000]
    B --> C{Valid prompt?}
    C -->|No| D[JSON error]
    C -->|Yes| E[FastAPI on port 8000]
    E --> F[MiniLM sentence embedding]
    F --> G[Task classifier]
    F --> H[Difficulty classifier]
    I[Word count] --> H
    G --> J[Two labels and two scores]
    H --> J
    J --> B2[Express validates and returns JSON]
```

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Reports that Express is alive. It does not check Python readiness. |
| `POST /api/v1/classify` | Accepts one prompt, trims it, calls the local inference service and returns the labels and scores. |
| `POST /classify` on port 8000 | Internal Python endpoint. Interactive docs are available at [localhost:8000/docs](http://127.0.0.1:8000/docs). |

The gateway accepts 1–4,000 characters after trimming and a maximum JSON body size of 16 KiB. Invalid input returns 400, oversized bodies 413, upstream errors or malformed predictions 502, an unavailable classifier 503 and a five-second upstream timeout 504. Errors contain an `error` code, for example `{"error":"INVALID_PROMPT"}`.

Both services are intended for local use. Keep them bound to loopback while authentication and rate limiting are unfinished. To change the gateway port, copy `.env.example` to `.env` and set `PORT`. Keep Python on port 8000. If the encoder is missing or damaged, rerun `python -m ml.encoder` using the project environment.

## Training data

[The corpus](ml/data/prompts.jsonl) contains 192 synthetic English prompts covering 96 paired intents. Each pair has two phrasings, a shared group ID and the same labels. The [split script](scripts/split.ts) assigns whole groups to partitions using a stable ordering within each combination of task and difficulty.

| Partition | Prompts | Groups | Role |
| --- | ---: | ---: | --- |
| Train | 128 | 64 | Fit the two classifiers |
| Validation | 32 | 16 | Choose regularization strength and whether to include length |
| Test | 32 | 16 | Evaluate the selected configuration |

Label the requested output. **Knowledge** covers factual explanations, **coding** covers implementations or executable commands, **reasoning** covers deductions, proofs and design decisions, and **writing** covers prose, editing and translation. A basic task has a direct answer or operation. An advanced one involves several constraints or substantial work. A proof about code can be reasoning even when it mentions C++.

Only the prompt text supplies prediction features. IDs, groups and labels are excluded from the input. IDs can reveal information about how the corpus was assembled.

## How the classifier learns

1. A frozen [all-MiniLM-L6-v2 encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) runs with ONNX Runtime. The tokenizer truncates at 256 tokens, including special tokens. The encoder averages non-padding token vectors and normalizes the result to a 384-dimensional vector.
2. Two scikit-learn logistic regression models learn from the training split. Each tries four values of C with and without a scaled log word count. Selection maximizes validation macro F1 independently for each target.
3. The task model selected C = 2 and embeddings alone. Difficulty selected C = 0.5 with word count. The [saved weights](ml/weights.json) contain labels, coefficients, intercepts, feature settings, encoder revision and training data digest.
4. Inference loads the two classifiers from JSON. The [Python tests](ml/test_classifier.py) check the scoring math against scikit-learn for both binary and multiclass predictions.

## Results and limitations

| Split | Task accuracy | Task macro F1 | Difficulty accuracy | Difficulty macro F1 | Both correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 81.25% | 0.807 | 87.50% | 0.875 | 24/32 |
| Test | 68.75% | 0.660 | 87.50% | 0.873 | 20/32 |

**Coding is the main weakness.** Of eight held-out coding prompts, two were classified correctly, three went to reasoning, two to writing and one to knowledge. Difficulty missed four basic prompts, labeling them advanced. The [full report](ml/metrics.json) includes precision, recall, F1 and confusion matrices with true classes in rows and predictions in columns.

The test set contains only 16 distinct intents. Synthetic language, paired phrasings, prompt length and truncation can distort the results. The next evaluation should include independently labeled developer requests, especially short code questions and long simple prompts. No production accuracy, cost savings or model-quality claim follows from this experiment.

## Reproduce and test

Run these commands from the repository root after setup. The checked-in splits and weights are enough for inference.

```powershell
npm run data
npm run split
npm run check
.\.venv\Scripts\python.exe -m unittest ml.test_classifier -v
```

To retrain, run the following commands separately. Each training run overwrites `ml/weights.json` and `ml/metrics.json`. The default run writes validation results only. Reserve the second command for reporting after freezing the configuration.

```powershell
.\.venv\Scripts\python.exe -m ml.train
.\.venv\Scripts\python.exe -m ml.train --evaluate
```

When expanding the data, add two phrasings per new intent with unique prompt IDs and a shared group ID. Review labels, regenerate splits and update the expected counts in [the split tests](tests/split.test.ts). Adding groups can change assignments. Keep a fixed test version when comparing experiments.

## Repository map

| Path | Responsibility |
| --- | --- |
| [src/app.ts](src/app.ts) and [src/server.ts](src/server.ts) | HTTP middleware, routing and startup |
| [src/classifier.ts](src/classifier.ts) | Input checks, deadline and response validation |
| [scripts](scripts) and [tests](tests) | Corpus checks, deterministic splitting and gateway tests |
| [ml/encoder.py](ml/encoder.py) | Encoder download, verification, tokenization and pooling |
| [ml/train.py](ml/train.py) | Training, model selection and evaluation |
| [ml/classifier.py](ml/classifier.py) and [ml/api.py](ml/api.py) | CLI prediction and local HTTP inference |

## Roadmap

- **Step 4 — Route preview.** Compare a rule-based baseline with classifier-assisted choices across a registry of available models. Measure provider quality, cost and latency on the same prompts. Define a safe default for uncertain predictions before enabling automatic selection.
- **Generation.** Add a mock adapter first, then live model adapters and a chat endpoint with bounded retries, fallback and usage accounting.
- **Gateway controls.** Add project keys, PostgreSQL request records, Redis rate limits, exact caching and duplicate request coalescing. Restrict semantic reuse to approved public FAQs.
- **Evaluation and deployment.** Build a dashboard for routing decisions and cost, benchmark cold and warm requests, then package and deploy a limited demo.
