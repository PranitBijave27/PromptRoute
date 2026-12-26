# PromptRoute • Step 2

Run the API locally and inspect the first labeled examples for the future routing classifier. No API keys or database required. Use Node.js 24 with npm. This project uses native TypeScript execution and the Node test runner.

## Start on Windows

Extract the ZIP and open PowerShell in the promptroute folder containing package.json.

```powershell
npm ci
npm run check
npm run data
npm run dev
```

Open http://127.0.0.1:3000/health and expect {"ok":true}. Stop with Ctrl+C. If the port is occupied, copy .env.example to .env and change PORT. Only the health route exists. A POST to /api/v1/chat still returns 404.

## Read the code in this order

1. src/app.ts creates the Express application. It parses JSON, answers GET /health and returns JSON errors.
2. src/server.ts binds the app to a local port. Keeping startup separate lets tests create the app without launching the development server.
3. tests/health.test.ts checks success, missing routes, invalid JSON and oversized bodies.
4. ml/data/prompts.jsonl has one JSON object per line. scripts/check-data.ts validates the data. tests/data.test.ts checks coverage and rejection of bad rows.

## Labeling guide

These 192 synthetic English examples were authored for this exercise. Treat the labels as provisional. Each task has 24 basic and 24 advanced samples. The dataset is intentionally balanced and too small to establish real-world performance.

Label the primary requested output. If the user asks for an implementation, choose coding. For a finished piece of prose or a rewrite, choose writing. For a deduction, calculation, proof or design decision, choose reasoning. For an explanation of established concepts, choose knowledge.

Use basic for one direct operation or fact. Use advanced for multiple interacting constraints, a proof, a multi-stage explanation or a substantial implementation. Length alone is a weak signal.

For example, explaining linked lists is knowledge/basic. Proving why cycle entry detection works is reasoning/advanced. Coding an LRU cache is coding/advanced. They may all mention linked lists.

## Step 2 • Grouped data preparation

The corpus contains 64 original intents plus 32 new ones, each paired with a second wording. The group field identifies an intent. For example, asking for an explanation of a queue and asking who leaves a particular queue first are different tasks. A request for runnable SQL is coding even when it involves reasoning. A request for a tutorial is writing when the main deliverable is a structured lesson.

Run `npm run split` to regenerate ml/data/splits from ml/data/prompts.jsonl. The script ranks group IDs deterministically within each task and difficulty combination. For each of the eight combinations it reserves two groups for test, two for validation and eight for training.

| Partition | Prompts | Independent groups | Purpose |
| --- | ---: | ---: | --- |
| train.jsonl | 128 | 64 | Fit preprocessing and classifiers |
| validation.jsonl | 32 | 16 | Choose models and confidence thresholds |
| test.jsonl | 32 | 16 | Final evaluation only |

Use only prompt text as model input. IDs and group numbers encode label information. Use task and complexity as separate targets. Labels describe the request, not which provider produces the best answer. That requires a later model comparison.

Run `npm run check` after changes. Tests verify coverage, consistency, the initial counts and saved files. Add new intents as pairs with new IDs and a shared group. Update counts in tests/split.test.ts when intentionally changing the corpus. Adding groups can change assignments, so freeze this Git revision before comparing training runs. Never mix results from different split versions.

The labels are provisional. The checks catch duplicate text and conflicting labels within assigned pairs. They cannot detect all semantic overlap between groups. The small synthetic test set is suitable for a pipeline check and cannot establish production accuracy. No classifier is trained yet.
