import { test } from 'node:test'
import request from 'supertest'
import { createApp } from '../src/app.ts'

const app = createApp()

test('health check works without provider keys', async () => {
  await request(app).get('/health').expect(200, { ok: true })
})
test('unknown routes have a JSON error', async () => {
  await request(app).get('/missing').expect(404, { error: 'NOT_FOUND' })
})
test('malformed JSON is rejected before route matching', async () => {
  await request(app).post('/missing').type('json').send('{"broken":')
    .expect(400, { error: 'INVALID_JSON' })
})
test('body size is bounded', async () => {
  await request(app).post('/missing').send({ text: 'a'.repeat(17000) })
    .expect(413, { error: 'BODY_TOO_LARGE' })
})
