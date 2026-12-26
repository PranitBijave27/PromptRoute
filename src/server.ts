import { createApp } from './app.ts'

const port = Number(process.env.PORT ?? 3000)
if (!Number.isInteger(port) || port < 1 || port > 65535) {
  throw new Error('PORT must be an integer from 1 to 65535')
}

createApp().listen(port, '127.0.0.1', () => {
  console.log(`PromptRoute running at http://127.0.0.1:${port}/health`)
})
