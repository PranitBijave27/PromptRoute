import type { Inference, Prediction } from '../classifier.ts'
import { chooseModel, pricingDate, type Model, type Tier } from './registry.ts'

export const thresholds = { task: 0.50, complexity: 0.55 }
export const policyVersion = 'preview-v1'

export function targetTier(labels: Pick<Prediction, 'task' | 'complexity'>): Tier {
  const technical = labels.task === 'coding' || labels.task === 'reasoning'
  if (labels.complexity === 'advanced') return technical ? 'advanced' : 'standard'
  return technical ? 'standard' : 'economy'
}

// Rules are independent of the trained model so they also work during an outage.
export function ruleTier(prompt: string): Tier {
  if (/\b(prove|proof|derive|counterexample|debug|implement|architecture|concurrency)\b/i.test(prompt)
      || prompt.includes('```') || [...prompt].length > 1000) return 'advanced'
  if (/\b(code|function|python|java|sql|typescript|javascript|algorithm|calculate|solve|design)\b|c\+\+/i.test(prompt)
      || prompt.split(/\s+/).length >= 16) return 'standard'
  return 'economy'
}

export function preview(prompt: string, inference: Inference, pool: readonly Model[]) {
  const prediction = inference.ok ? inference.prediction : null
  const baseline = ruleTier(prompt)
  const fallbackReason = !inference.ok ? inference.error
    : inference.prediction.taskScore < thresholds.task ? 'LOW_TASK_SCORE'
    : inference.prediction.complexityScore < thresholds.complexity ? 'LOW_COMPLEXITY_SCORE'
    : null
  let minimum: Tier
  let reason: string
  let source = 'classifier'
  if (!prediction || fallbackReason) {
    source = 'fallback'
    minimum = baseline === 'advanced' ? 'advanced' : 'standard'
    reason = fallbackReason ?? 'NO_PREDICTION'
  } else {
    minimum = targetTier(prediction)
    reason = prediction.complexity + '_' + prediction.task
    // The classifier missed coding prompts in evaluation. Protect explicit technical requests.
    if (baseline === 'advanced' && minimum !== 'advanced') {
      minimum = 'advanced'
      source = 'rule_override'
      reason = 'ADVANCED_RULE_OVERRIDE'
    } else if (baseline === 'standard' && minimum === 'economy') {
      minimum = 'standard'
      source = 'rule_override'
      reason = 'STANDARD_RULE_OVERRIDE'
    }
  }
  const inputTokens = Math.ceil(Buffer.byteLength(prompt, 'utf8') / 4)
  const outputTokens = 512
  const pick = (tier: Tier) => chooseModel(pool, tier, inputTokens, outputTokens)
  return {
    preview: true, policyVersion, prediction, thresholds,
    source,
    reason, minimumTier: minimum, selected: pick(minimum),
    rulesOnly: { minimumTier: baseline, selected: pick(baseline) },
    estimate: { inputTokens, outputTokens, pricingDate }
  }
}
