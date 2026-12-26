import express, { type ErrorRequestHandler } from 'express'
import { classify } from './classifier.ts'
import { routingApi } from './router/routes.ts'
import { enabledModels } from './router/registry.ts'

export function createApp(send: typeof fetch = fetch, pool = enabledModels(process.env.DISABLED_MODELS)) {
  const app = express()
  app.disable('x-powered-by')
  app.use(express.json({ limit: '16kb' }))

  app.get('/health', (_req, res) => {
    res.json({ ok: true })
  })

  app.post('/api/v1/classify', classify(send))
  app.use('/api/v1', routingApi(send, pool))

  app.use((_req, res) => {
    res.status(404).json({ error: 'NOT_FOUND' })
  })

  const handleError: ErrorRequestHandler = (err, _req, res, next) => {
    if (res.headersSent) return next(err)
    if (err.type === 'entity.parse.failed') {
      res.status(400).json({ error: 'INVALID_JSON' })
    } else if (err.status === 413) {
      res.status(413).json({ error: 'BODY_TOO_LARGE' })
    } else {
      res.status(500).json({ error: 'INTERNAL_ERROR' })
    }
  }
  app.use(handleError)
  return app
}
