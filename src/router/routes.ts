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
  router.post('/route/learned', async (req, res) => {
    const prompt = parsePrompt(req.body)
    if (!prompt || [...prompt].length > 500) return res.status(400).json({ error: 'INVALID_PROMPT' })
    const signal = AbortSignal.timeout(5000)
    try {
      const response = await send('http://127.0.0.1:8000/select', {
        method: 'POST', redirect: 'error', signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt })
      })
      const result = response.ok ? await response.json() : null
      if (!['SmolLM2-135M-Instruct', 'Qwen2.5-0.5B-Instruct'].includes(result?.model)) {
        return res.status(502).json({ error: 'INVALID_SELECTION' })
      }
      return res.json({ preview: true, source: 'learned', model: result.model })
    } catch (error) {
      if (signal.aborted) return res.status(504).json({ error: 'SELECTOR_TIMEOUT' })
      if (error instanceof SyntaxError) return res.status(502).json({ error: 'INVALID_SELECTION' })
      return res.status(503).json({ error: 'SELECTOR_UNAVAILABLE' })
    }
  })
  return router
}
