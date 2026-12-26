import { Router } from 'express'
import { infer, parsePrompt } from '../classifier.ts'
import { preview } from './policy.ts'
import { pricingDate, type Model } from './registry.ts'

export function routingApi(send: typeof fetch, pool: readonly Model[]) {
  const router = Router()
  router.get('/models', (_req, res) => res.json({ preview: true, pricingDate, models: pool }))
  router.post('/route', async (req, res) => {
    const prompt = parsePrompt(req.body)
    if (!prompt) return res.status(400).json({ error: 'INVALID_PROMPT' })
    const result = preview(prompt, await infer(prompt, send), pool)
    if (!result.selected) return res.status(503).json({ error: 'NO_ELIGIBLE_MODEL', ...result })
    return res.json(result)
  })
  return router
}
