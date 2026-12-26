// Frozen standard text pricing for reproducible simulations. See README for source and scope.
export const pricingDate = '2026-12-26'
export const tiers = ['economy', 'standard', 'advanced'] as const
export type Tier = typeof tiers[number]

export type Model = {
  id: string
  tier: Tier
  inputUsdPerMillion: number
  outputUsdPerMillion: number
}

export const models: readonly Model[] = [
  { id: 'gemini-3.1-flash-lite', tier: 'economy', inputUsdPerMillion: 0.25, outputUsdPerMillion: 1.50 },
  { id: 'gemini-3.6-flash', tier: 'standard', inputUsdPerMillion: 0.75, outputUsdPerMillion: 3.75 },
  { id: 'gemini-3.1-pro-preview', tier: 'advanced', inputUsdPerMillion: 2, outputUsdPerMillion: 12 }
]

export function enabledModels(disabled = '') {
  const ids = new Set(disabled.split(',').map(id => id.trim()).filter(Boolean))
  for (const id of ids) {
    if (!models.some(model => model.id === id)) throw new Error('Unknown disabled model: ' + id)
  }
  return models.filter(model => !ids.has(model.id))
}

export function estimateUsd(model: Model, inputTokens: number, outputTokens: number) {
  return (model.inputUsdPerMillion * inputTokens + model.outputUsdPerMillion * outputTokens) / 1e6
}

export function chooseModel(pool: readonly Model[], minimum: Tier, inputTokens: number, outputTokens: number) {
  return pool.filter(model => tiers.indexOf(model.tier) >= tiers.indexOf(minimum))
    .map(model => ({ model: model.id, tier: model.tier, estimatedUsd: estimateUsd(model, inputTokens, outputTokens) }))
    .sort((a, b) => a.estimatedUsd - b.estimatedUsd || a.model.localeCompare(b.model))[0] ?? null
}
