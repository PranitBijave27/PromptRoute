# PromptRoute

PromptRoute is an experimental gateway for choosing an LLM based on what a user asks. A short definition, a C++ implementation and a proof can all mention binary search, yet require different capabilities. This project starts by predicting the **task** and **difficulty** of a prompt.

**Step 5 — Experimental learned selector.** [Try local selection and generation](#learned-local-model-selection) with two small language models. The earlier preview works independently. Send a prompt to Express to see which Gemini model the gateway would choose, why, and how much the request might cost. The trained classifier runs locally on CPU after a one-time encoder download. No provider key is required. The HTTP endpoints only preview choices. The optional CLI can generate a short answer locally.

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

## Learned local model selection

The experimental selector chooses between **SmolLM2-135M-Instruct** and **Qwen2.5-0.5B-Instruct** directly from a MiniLM prompt embedding. It has no keyword overrides or task-to-tier table. The original Gemini tier preview stays available separately.

With both services running, try a preview in PowerShell.

```powershell
$body = @{ prompt = "What is the capital of France?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:3000/api/v1/route/learned -ContentType "application/json" -Body $body
```

The response contains `model`, `source` and `preview`. The gateway accepts a single short question of up to 500 characters. It reports selector errors explicitly. No Gemini credentials or local generative model downloads are needed for this endpoint.

### Generate an answer locally

These optional commands use the Python environment from setup. The llama.cpp package may require CMake and a C++ compiler. On Windows the compiler can be installed through Visual Studio Build Tools.

```powershell
.\.venv\Scripts\python.exe -m pip install -r ml/selection/requirements-local.txt
.\.venv\Scripts\python.exe -m ml.selection.router "What is the capital of France?" --answer
```

Omit `--answer` for a CLI preview. With this flag the CLI downloads only the selected GGUF on first use, verifies its SHA-256 digest and runs it on CPU. The question stays local. Both files together total about 597 MB. See the [pinned sources and checksums](ml/selection/collect.py) for [SmolLM2](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF) and [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF). Generation stops after 16 tokens or a newline. This setup is for short answers and can truncate explanations.

### What the experiment found

Both models answered the same [96 questions](ml/selection/questions.jsonl) on CPU, covering facts, math, technical knowledge and language. Six questions per category were set aside before collection. The [192 responses](ml/selection/responses.jsonl) include single-run generation times and AI-reviewed correctness labels. No human review has been performed.

| Policy | Reviewed correct out of 24 | Normalized exact matches | SmolLM / Qwen selections |
| --- | ---: | ---: | ---: |
| Always SmolLM | 8 | 0 | 24 / 0 |
| Always Qwen | 18 | 18 | 0 / 24 |
| Learned selector | 16 | 16 | 2 / 22 |

**Always choosing Qwen won this comparison.** On these questions, every answer that SmolLM got right was also answered correctly by Qwen. Even a perfect selector could score only 18. This leaves no room for a quality improvement on this set. The learned selector remains opt-in.

Exact matching penalized correct sentences that included extra words. After inspecting that failure, I added a second scoring pass that accepted a clearly stated correct answer inside a sentence, including harmless units and wording variations. Wrong, contradictory or missing answers failed. The rubric was revised after viewing outputs, so these results are exploratory. A fresh blind evaluation should use a fixed rubric and more varied prompts, including coding tasks with executable checks.

### Reproduce the experiment

Run from the repository root with the project Python environment active.

```bash
python -m ml.selection.train
python -m unittest ml.test_classifier ml.test_selection
```

The trainer uses the saved responses and encoder, so retraining needs no LLM calls. Ridge regression fits a preference from 72 training prompts. Correctness wins first. When both models are correct, a time below 90% of the other's time wins. Otherwise the training target is neutral. Positive predictions choose Qwen, all others choose SmolLM. Only the prompt embedding is available at inference. The [evaluation report](ml/selection/evaluation.json) replays recorded answers and generation times. Timings exclude model loading and selector overhead and vary by machine.

To collect new answers with both GGUF models, install the optional runtime and run `python -m ml.selection.collect`. It writes `ml/artifacts/unreviewed.jsonl`. Review each answer against its question, add a binary `correct` field, and retain a separate copy of the original observations before replacing the training input. Do not transfer old grades to regenerated answers.

## Preview a model choice

With both services running, try this in a third PowerShell terminal.

```powershell
$body = @{ prompt = "How many books can fit?" } | ConvertTo-Json
$route = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:3000/api/v1/route -ContentType "application/json" -Body $body
$route | ConvertTo-Json -Depth 5
```

The rules alone selected Flash-Lite for this short question. The classifier labeled it basic reasoning, so the assisted policy selected Flash. No prompt was sent to Gemini. The important fields from this run are shown below.

```json
{
  "preview": true,
  "source": "classifier",
  "reason": "basic_reasoning",
  "minimumTier": "standard",
  "selected": {
    "model": "gemini-3.6-flash",
    "tier": "standard",
    "estimatedUsd": 0.0019245
  }
}
```

The full response includes the prediction, thresholds, rules-only decision, policy version and token assumptions. Try the following cases to see the policy change.

| Input or condition | Selected tier | Reason |
| --- | --- | --- |
| What is binary search? | Economy | Basic knowledge |
| Implement a binary search tree in C++ with insert and delete. | Advanced | Advanced coding |
| How should I organize data for this project? | Standard | Low task score |
| Stop Python and ask a simple question | Standard | Classifier unavailable |

### How the policy works

[The router](src/router/policy.ts) starts with a table of minimum capability tiers. These assignments are design assumptions to evaluate with future provider runs.

| Predicted task | Basic | Advanced |
| --- | --- | --- |
| Knowledge or writing | Economy | Standard |
| Coding or reasoning | Standard | Advanced |

- The assisted policy accepts a task score of at least 0.50 and a difficulty score of at least 0.55. These are provisional cutoffs. A low score, timeout, malformed response or classifier outage triggers a standard minimum, raised to advanced for strong rule signals.
- Independent rules protect against missed technical prompts. Terms such as “implement”, “debug” and “prove”, fenced code or more than 1,000 characters require advanced. Other technical keywords or at least 16 words require standard. Rules can raise the minimum for confident predictions too. They can also overestimate easy prompts.
- The router picks the lowest estimated price among enabled models meeting the minimum. Set `DISABLED_MODELS` in `.env` to comma-separated model IDs and restart Express to simulate outages. Unknown IDs fail startup. If no eligible model remains the API returns 503 with `NO_ELIGIBLE_MODEL`. Preview availability reflects configuration only.

### Cost assumptions

The [registry](src/router/registry.ts) uses a fixed December 26, 2026 snapshot of [Google's standard paid text prices](https://ai.google.dev/gemini-api/docs/pricing) in USD per million tokens. All three entries are simulation candidates. Confirm pricing, availability and account access before connecting a provider.

| Tier | Candidate model | Input | Output |
| --- | --- | ---: | ---: |
| Economy | `gemini-3.1-flash-lite` | $0.25 | $1.50 |
| Standard | `gemini-3.6-flash` | $0.75 | $3.75 |
| Advanced | `gemini-3.1-pro-preview` | $2.00 | $12.00 |

Each estimate assumes the UTF-8 byte length divided by four, rounded up, for input tokens and 512 total billable output tokens. The formula is `(inputTokens × inputRate + outputTokens × outputRate) / 1,000,000`. Actual tokenization, thinking tokens and discounts can change the bill. In particular, the Flash rates above reflect the December window. Keep this snapshot for reproducing the benchmark.

## Compare the policies

Start FastAPI and run the following from the project root. This benchmark calls the local classifier and uses the full model registry regardless of the gateway's disabled list.

```powershell
npm run benchmark -- validation
npm run benchmark -- test
```

The benchmark uses the dataset's annotated task and difficulty to look up the target tier in the same policy table. Exact matches measure agreement with that table. They say nothing about which provider would actually give the best answer.

| 32 test prompts, policy preview-v1 | Exact tier | Below target | Above target | Estimated total | Local decision p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules only | 12 | 18 | 2 | $0.05260 | 0.017 ms |
| Predictions only | 26 | 1 | 5 | $0.09744 | 16.50 ms |
| Classifier + rules | 23 | 3 | 6 | $0.08389 | 16.51 ms |

Predictions alone applied the original task-to-tier table to the two predicted labels, skipping score thresholds and keyword overrides. This is separate from the local answer-based selector above. Both ML policies reuse one inference per prompt for this comparison.

The assisted policy chose a lower tier than intended 15 fewer times. Its estimated total was about 59% higher. It used the classifier directly on 17 prompts and fell back on 15. The sample covers only 16 paired intents. Timing is from one local run after warm-up. The assisted time includes the HTTP call to Python. Neither time includes text generation.

Provider quality, latency and charges are reported as `null` until measurements exist. To compare recorded provider responses, run `npm run benchmark -- test path/to/observations.jsonl`. Supply one JSON object per prompt ID and selected model with fields `id`, `model`, `quality` (0–1 under a consistent rubric), `latencyMs` and `billedUsd`. Include every model selected by any of the three policies. The script rejects duplicates and missing pairs. Keep private evaluation files outside the repository.


## Classifier and hybrid preview flow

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
    J --> K{Endpoint}
    K -->|Classify| L[Return prediction]
    K -->|Route| M[Apply thresholds and rules]
    E -->|Route on failure| M
    M --> N[Choose lowest estimated cost among eligible models]
    N --> O[Return preview or no eligible model]
```

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Reports that Express is alive. It does not check Python readiness. |
| `GET /api/v1/models` | Lists the enabled preview candidates and their pricing snapshot. |
| `POST /api/v1/route` | Returns the selected model, reason, pricing assumptions and rules-only comparison. |
| `POST /api/v1/classify` | Accepts one prompt, trims it, calls the local inference service and returns the labels and scores. |
| `POST /classify` on port 8000 | Internal Python endpoint. Interactive docs are available at [localhost:8000/docs](http://127.0.0.1:8000/docs). |

The gateway accepts 1–4,000 characters after trimming and a maximum JSON body size of 16 KiB. Invalid input returns 400 and oversized bodies return 413. On the classification endpoint, upstream errors return or malformed predictions 502, an unavailable classifier 503 and a five-second upstream timeout 504. Errors contain an `error` code, for example `{"error":"INVALID_PROMPT"}`.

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
| [src/router](src/router) and [benchmark.ts](scripts/benchmark.ts) | Model registry, policy, route preview and offline comparison |
| [scripts](scripts) and [tests](tests) | Corpus checks, deterministic splitting and gateway tests |
| [ml/encoder.py](ml/encoder.py) | Encoder download, verification, tokenization and pooling |
| [ml/train.py](ml/train.py) | Training, model selection and evaluation |
| [ml/classifier.py](ml/classifier.py) and [ml/api.py](ml/api.py) | CLI prediction and local HTTP inference |

## Roadmap

- **Next — Evaluate and integrate.** Expand independent coding and reasoning evaluations with complementary local models. Add a mock adapter first, then live model adapters and a chat endpoint with bounded retries, fallback and usage accounting.
- **Gateway controls.** Add project keys, PostgreSQL request records, Redis rate limits, exact caching and duplicate request coalescing. Restrict semantic reuse to approved public FAQs.
- **Evaluation and deployment.** Build a dashboard for routing decisions and cost, benchmark cold and warm requests, then package and deploy a limited demo.
