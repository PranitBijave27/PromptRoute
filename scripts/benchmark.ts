import { readFileSync } from 'node:fs'
import { infer, type Prediction } from '../src/classifier.ts'
import { policyVersion, preview, ruleTier, targetTier } from '../src/router/policy.ts'
import { chooseModel, models, pricingDate, tiers, type Tier } from '../src/router/registry.ts'

type Sample = Pick<Prediction, 'task' | 'complexity'> & { id: string, prompt: string }
type Decision = {
  id: string
  tier: Tier
  target: Tier
  model: string
  estimatedUsd: number
  ms: number
}
type Observation = { quality: number, latencyMs: number, billedUsd: number }

// Only compare measured outcomes if a complete paired replay is available.
export function observations(raw: string) {
  const records = new Map<string, Observation>()
  for (const line of raw.trim().split(/\r?\n/)) {
    const { id, model, quality, latencyMs, billedUsd } = JSON.parse(line)
    const key = id + '/' + model
    if (typeof id !== 'string' || !id || !models.some(m => m.id === model) ||
        ![quality, latencyMs, billedUsd].every(v => Number.isFinite(v) && v >= 0) ||
        quality > 1 || records.has(key)) throw new Error('Invalid or duplicate observation: ' + key)
    records.set(key, { quality, latencyMs, billedUsd })
  }
  return records
}

function p95(values: number[]) {
  return [...values].sort((a,b) => a-b)[Math.ceil(0.95 * values.length) - 1]
}

export function summarize(rows: Decision[], records?: Map<string, Observation>) {
  const outcomes = records && rows.map(row => {
    const key = row.id + '/' + row.model
    const record = records.get(key)
    if (!record) throw new Error('Missing observation: ' + key)
    return record
  })
  return {
    exactTier: rows.filter(r => r.tier === r.target).length,
    belowTarget: rows.filter(r => tiers.indexOf(r.tier) < tiers.indexOf(r.target)).length,
    aboveTarget: rows.filter(r => tiers.indexOf(r.tier) > tiers.indexOf(r.target)).length,
    estimatedTotalUsd: Number(rows.reduce((sum,r) => sum + r.estimatedUsd, 0).toFixed(8)),
    localDecisionP95Ms: Number(p95(rows.map(r => r.ms)).toFixed(4)),
    measuredProvider: outcomes ? {
      meanQuality: outcomes.reduce((sum,r) => sum + r.quality, 0) / outcomes.length,
      latencyP95Ms: p95(outcomes.map(r => r.latencyMs)),
      billedUsd: outcomes.reduce((sum,r) => sum + r.billedUsd, 0)
    } : null
  }
}

async function benchmark() {
  const part = process.argv[2] ?? 'validation'
  if (part !== 'validation' && part !== 'test') throw new Error('Use validation or test')
  const file = new URL('../ml/data/splits/' + part + '.jsonl', import.meta.url)
  const rows: Sample[] = readFileSync(file, 'utf8').trim().split(/\r?\n/).map(line => JSON.parse(line))
  const records = process.argv[3] ? observations(readFileSync(process.argv[3], 'utf8')) : undefined
  const rules: Decision[] = []
  const predicted: Decision[] = []
  const assisted: Decision[] = []
  const sources: Record<string, number> = { classifier: 0, fallback: 0, rule_override: 0 }
  const warmup = await infer('Warm up', fetch)
  if (!warmup.ok) throw new Error('Start the local classifier on port 8000 before benchmarking')
  for (const row of rows) {
    const { id, prompt } = row
    const target = targetTier(row)
    const start = performance.now()
    const baseline = chooseModel(models, ruleTier(prompt), Math.ceil(Buffer.byteLength(prompt) / 4), 512)
    const baseMs = performance.now() - start
    const before = performance.now()
    const inference = await infer(prompt, fetch)
    if (!inference.ok) throw new Error(id + ': ' + inference.error)
    const inferenceMs = performance.now() - before
    const predictionStart = performance.now()
    const raw = chooseModel(models, targetTier(inference.prediction), Math.ceil(Buffer.byteLength(prompt) / 4), 512)
    const predictedMs = inferenceMs + (performance.now() - predictionStart)
    const hybridStart = performance.now()
    const result = preview(prompt, inference, models)
    const elapsed = inferenceMs + (performance.now() - hybridStart)
    if (!raw || !baseline || !result.selected) throw new Error('Missing candidate for ' + id)
    rules.push({ id, target, ...baseline, ms: baseMs })
    predicted.push({ id, target, ...raw, ms: predictedMs })
    assisted.push({ id, target, ...result.selected, ms: elapsed })
    sources[result.source] = (sources[result.source] ?? 0) + 1
  }
  return { part, policyVersion, pricingDate, prompts: rows.length, sources,
    rulesOnly: summarize(rules, records), predictionsOnly: summarize(predicted, records), assisted: summarize(assisted, records) }
}

if (import.meta.main) console.log(JSON.stringify(await benchmark(), null, 2))
