import { test } from 'node:test'
import assert from 'node:assert/strict'
import request from 'supertest'
import { createApp } from '../src/app.ts'

const path = '/api/v1/classify'
const prediction = { task: 'coding', complexity: 'basic', taskScore: 0.75, complexityScore: 0.7 }

test('only trimmed prompt goes to the classifier and only predictions return', async () => {
  const app = createApp(async (url, options) => {
    assert.equal(url, 'http://127.0.0.1:8000/classify')
    assert.deepEqual(JSON.parse(String(options?.body)), { prompt: 'Write SQL' })
    return Response.json({ ...prediction, internal: 'private' })
  })
  await request(app).post(path).send({ prompt: '  Write SQL ' }).expect(200, prediction)
})

test('empty, oversized, mislabeled and non-string inputs never reach inference', async () => {
  let calls = 0
  const app = createApp(async () => { calls++; return Response.json(prediction) })
  for (const body of [{}, { prompt: '  ' }, { prompt: 2 }, { prompt: 'x'.repeat(4001) },
                      { prompt: 'hello', task: 'coding' }]) {
    await request(app).post(path).send(body).expect(400, { error: 'INVALID_PROMPT' })
  }
  assert.equal(calls, 0)
})

test('upstream failure, invalid predictions and unavailable service have safe errors', async () => {
  const post = (send: typeof fetch) => request(createApp(send)).post(path).send({ prompt: 'Hi' })
  await post(async () => new Response('details', { status: 500 }))
    .expect(502, { error: 'CLASSIFIER_ERROR' })
  await post(async () => new Response('bad json'))
    .expect(502, { error: 'INVALID_PREDICTION' })
  await post(async () => Response.json({ ...prediction, taskScore: 2 }))
    .expect(502, { error: 'INVALID_PREDICTION' })
  await post(async () => { throw new Error('details') })
    .expect(503, { error: 'CLASSIFIER_UNAVAILABLE' })
})
