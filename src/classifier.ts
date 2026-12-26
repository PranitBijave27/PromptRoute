import type { RequestHandler } from 'express'

const tasks = ['knowledge', 'reasoning', 'writing', 'coding']
const difficulties = ['basic', 'advanced']

function isScore(value: unknown) {
  return typeof value === 'number' && value >= 0 && value <= 1
}

export function classify(send: typeof fetch): RequestHandler {
  return async (req, res) => {
    const prompt = req.body?.prompt
    if (typeof prompt !== 'string' || !prompt.trim() || [...prompt.trim()].length > 4000 ||
        Object.keys(req.body).length !== 1) {
      res.status(400).json({ error: 'INVALID_PROMPT' })
      return
    }

    const signal = AbortSignal.timeout(5000)
    try {
      const response = await send('http://127.0.0.1:8000/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: prompt.trim() }),
        redirect: 'error',
        signal
      })
      if (!response.ok) {
        res.status(502).json({ error: 'CLASSIFIER_ERROR' })
        return
      }
      const body = await response.json().catch((error) => {
        if (signal.aborted) throw error
        return null
      })
      const { task, taskScore, complexity, complexityScore } = body ?? {}
      if (!tasks.includes(task) || !difficulties.includes(complexity) ||
          !isScore(taskScore) || !isScore(complexityScore)) {
        res.status(502).json({ error: 'INVALID_PREDICTION' })
        return
      }
      res.json({ task, taskScore, complexity, complexityScore })
    } catch {
      if (signal.aborted) {
        res.status(504).json({ error: 'CLASSIFIER_TIMEOUT' })
      } else {
        res.status(503).json({ error: 'CLASSIFIER_UNAVAILABLE' })
      }
    }
  }
}
