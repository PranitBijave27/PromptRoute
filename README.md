# PromptRoute • Step 1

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

These 64 synthetic English examples were authored for this exercise. Treat the labels as provisional. Each task has eight basic and eight advanced samples. The dataset is intentionally balanced and too small to establish real-world performance.

Label the primary requested output. If the user asks for an implementation, choose coding. For a finished piece of prose or a rewrite, choose writing. For a deduction, calculation, proof or design decision, choose reasoning. For an explanation of established concepts, choose knowledge.

Use basic for one direct operation or fact. Use advanced for multiple interacting constraints, a proof, a multi-stage explanation or a substantial implementation. Length alone is a weak signal.

For example, explaining linked lists is knowledge/basic. Proving why cycle entry detection works is reasoning/advanced. Coding an LRU cache is coding/advanced. They may all mention linked lists.

## Extend the data

Add a new line with a fresh ID, then run npm run data and npm run check.

```json
{"id":"pr-065","prompt":"Write a SQL query to list distinct cities.","task":"coding","complexity":"basic"}
```

Review ambiguous examples with another person. Add short hard questions, long easy ones and informal phrasing. Group closely related paraphrases together before splitting into train, validation and test sets. Reserve independent examples for evaluation. Feed only prompt text to the classifier. IDs and labels would leak information.

The next ML step is to review the labels and prepare grouped splits. A later routing policy will combine predicted task and difficulty with quality, cost and availability measurements for actual models. This starter does not train a model or send prompts to providers.
