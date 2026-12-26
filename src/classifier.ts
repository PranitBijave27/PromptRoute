import type { RequestHandler } from 'express'

const tasks = ['knowledge', 'reasoning', 'writing', 'coding'] as const
const difficulties = ['basic', 'advanced'] as const
export type Prediction = {
  task: typeof tasks[number]
  complexity: typeof difficulties[number]
  taskScore: number
  complexityScore: number
}
export type Inference =
  | { ok: true, prediction: Prediction }
  | { ok: false, status: 502 | 503 | 504, error: string }

function isScore(value: unknown) {
  return typeof value === 'number' && value >= 0 && value <= 1
}

export function parsePrompt(body: unknown): string | null {
  if (!body || typeof body !== 'object' || !('prompt' in body) ||
      Object.keys(body).length !== 1 || typeof body.prompt !== 'string') return null
  const prompt = body.prompt.trim()
  return prompt && [...prompt].length <= 4000 ? prompt : null
}

export async function infer(prompt: string, send: typeof fetch, timeoutMs = 5000): Promise<Inference> {
  const signal = AbortSignal.timeout(timeoutMs)
  try {
    const response = await send('http://127.0.0.1:8000/classify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
      redirect: 'error',
      signal
    })
    if (!response.ok) return { ok: false, status: 502, error: 'CLASSIFIER_ERROR' }
    const { task, taskScore, complexity, complexityScore } = await response.json() ?? {}
    if (!tasks.includes(task) || !difficulties.includes(complexity) ||
        !isScore(taskScore) || !isScore(complexityScore)) {
      return { ok: false, status: 502, error: 'INVALID_PREDICTION' }
    }
    return { ok: true, prediction: { task, taskScore, complexity, complexityScore } }
  } catch (error) {
    if (signal.aborted) return { ok: false, status: 504, error: 'CLASSIFIER_TIMEOUT' }
    if (error instanceof SyntaxError) return { ok: false, status: 502, error: 'INVALID_PREDICTION' }
    return { ok: false, status: 503, error: 'CLASSIFIER_UNAVAILABLE' }
  }
}

export function classify(send: typeof fetch): RequestHandler {
  return async (req, res) => {
    const prompt = parsePrompt(req.body)
    if (!prompt) return res.status(400).json({ error: 'INVALID_PROMPT' })
    const result = await infer(prompt, send)
    if (!result.ok) return res.status(result.status).json({ error: result.error })
    res.json(result.prediction)
  }
}
