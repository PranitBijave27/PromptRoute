import assert from 'node:assert/strict'
import { test } from 'node:test'
import request from 'supertest'
import { createApp } from '../src/app.ts'
import { infer, type Prediction } from '../src/classifier.ts'
import { preview, ruleTier, targetTier, thresholds } from '../src/router/policy.ts'
import { chooseModel, enabledModels, estimateUsd, models } from '../src/router/registry.ts'

const base: Prediction = { task: 'knowledge', complexity: 'basic', taskScore: 0.8, complexityScore: 0.7 }
const decide = (patch: Partial<Prediction>, prompt = 'A short prompt') =>
  preview(prompt, { ok: true, prediction: { ...base, ...patch } }, models)

test('all eight task and difficulty combinations have a tier', () => {
  for (const task of ['knowledge', 'writing', 'coding', 'reasoning'] as const) {
    const technical = ['coding', 'reasoning'].includes(task)
    assert.equal(targetTier({ task, complexity: 'basic' }), technical ? 'standard' : 'economy')
    assert.equal(targetTier({ task, complexity: 'advanced' }), technical ? 'advanced' : 'standard')
  }
})

test('weak scores fall back independently, while equality passes', () => {
  const { task, complexity } = thresholds
  assert.equal(decide({ taskScore: task, complexityScore: complexity }).source, 'classifier')
  assert.equal(decide({ taskScore: task - 0.01 }).reason, 'LOW_TASK_SCORE')
  assert.equal(decide({ complexityScore: complexity - 0.01 }).reason, 'LOW_COMPLEXITY_SCORE')
  assert.equal(decide({ taskScore: 0.3 }).selected?.tier, 'standard')
  assert.equal(decide({ taskScore: 0.3 }, 'Prove this').selected?.tier, 'advanced')
})

test('explicit technical signals protect against an economy misclassification', () => {
  assert.equal(decide({}, 'Debug this').source, 'rule_override')
  assert.equal(decide({}, 'Debug this').selected?.tier, 'advanced')
  assert.equal(decide({}, 'Write SQL').selected?.tier, 'standard')
  assert.equal(ruleTier('x'.repeat(1000)), 'economy')
  assert.equal(ruleTier('x'.repeat(1001)), 'advanced')
})

test('cost ranking considers both token prices, enabled models and minimum tier', () => {
  assert.equal(estimateUsd(models[0], 1000, 500), 0.001)
  const alt = { ...models[0], id: 'alt', inputUsdPerMillion: 1, outputUsdPerMillion: 0.1 }
  const pool = [alt, models[0]]
  assert.equal(chooseModel(pool, 'economy', 10, 1000)?.model, 'alt')
  assert.equal(chooseModel(pool, 'economy', 1000, 10)?.model, models[0].id)
  assert.equal(chooseModel(pool, 'standard', 10, 10), null)
  assert.equal(chooseModel(enabledModels(models[0].id), 'economy', 10, 10)?.tier, 'standard')
  assert.throws(() => enabledModels('misspelled'), /Unknown disabled model/)
})

test('one classifier call, no generation, no client-supplied model and no prompt echo', async () => {
  let calls = 0
  const app = createApp(async (url) => {
    calls++
    assert.equal(url, 'http://127.0.0.1:8000/classify')
    return Response.json({ ...base, task: 'reasoning', complexity: 'advanced' })
  }, enabledModels())
  const post = (body: object) => request(app).post('/api/v1/route').send(body)
  for (const body of [{ prompt: ' ' }, { prompt: 'x'.repeat(4001) }, { prompt: 'hello', model: 'x' }]) {
    await post(body).expect(400, { error: 'INVALID_PROMPT' })
  }
  const response = await post({ prompt: 'private input' }).expect(200)
  assert.equal(calls, 1)
  assert.equal(response.body.preview, true)
  assert.equal(response.body.selected.tier, 'advanced')
  assert.equal(response.body.rulesOnly.selected.tier, 'economy')
  assert(!response.text.includes('private input'))
})

test('unavailable, malformed and timed-out predictions return explicit fallbacks', async () => {
  const app = createApp(async () => { throw new Error('private details') })
  const { body } = await request(app).post('/api/v1/route').send({ prompt: 'hello' }).expect(200)
  assert.equal(body.reason, 'CLASSIFIER_UNAVAILABLE')
  assert.equal(body.prediction, null)
  assert.equal(body.selected.tier, 'standard')
  const bad = await infer('hello', async () => Response.json({ ...base, complexity: 'fake' }))
  assert.equal(preview('hello', bad, models).reason, 'INVALID_PREDICTION')
  const slow = await infer('hello', async (_url, opts) => {
    await new Promise(resolve => setTimeout(resolve, 10))
    opts?.signal?.throwIfAborted()
    return Response.json(base)
  }, 1)
  assert.equal(preview('hello', slow, models).reason, 'CLASSIFIER_TIMEOUT')
})

test('disabled candidates disappear from the API and cannot silently downgrade a request', async () => {
  const app = createApp(async () => Response.json(base), enabledModels(models[2].id))
  const catalog = await request(app).get('/api/v1/models').expect(200)
  assert.equal(catalog.body.models.length, 2)
  const { body } = await request(app).post('/api/v1/route').send({ prompt: 'Prove it' }).expect(503)
  assert.equal(body.error, 'NO_ELIGIBLE_MODEL')
  assert.equal(body.selected, null)
})

test('learned routing bypasses keyword overrides and never echoes raw upstream text', async () => {
  const app = createApp(async (url) => {
    assert.equal(url, 'http://127.0.0.1:8000/select')
    return Response.json({ model: 'SmolLM2-135M-Instruct', prompt: 'private' })
  })
  await request(app).post('/api/v1/route/learned').send({ prompt: 'Prove this' })
    .expect(200, { model: 'SmolLM2-135M-Instruct', source: 'learned', preview: true })
})

test('learned preview rejects invalid inputs and fails visibly without a selector', async () => {
  const post = (send: typeof fetch, prompt = 'Hello') =>
    request(createApp(send)).post('/api/v1/route/learned').send({ prompt })
  await post(async () => Response.json({ model: 'unknown' })).expect(502)
  await post(async () => { throw new Error('offline') }).expect(503)
  await post(fetch, 'x'.repeat(501)).expect(400)
})
