import assert from 'node:assert/strict'
import { test } from 'node:test'
import { observations, summarize } from '../scripts/benchmark.ts'
import { models } from '../src/router/registry.ts'

const model = models[0].id
const decisions = [{ id: 'demo', model, target: 'standard', tier: 'economy', estimatedUsd: 0.002, ms: 1 }] as const
const record = JSON.stringify({ id: 'demo', model, quality: 0.75, latencyMs: 100, billedUsd: 0.001 })

test('provider measurements require actual observations and stay separate from estimates', () => {
  assert.equal(summarize([...decisions]).measuredProvider, null)
  const report = summarize([...decisions], observations(record))
  assert.equal(report.belowTarget, 1)
  assert.equal(report.estimatedTotalUsd, 0.002)
  assert.deepEqual(report.measuredProvider, { meanQuality: 0.75, latencyP95Ms: 100, billedUsd: 0.001 })
})

test('replay rejects duplicate, invalid and missing measurements', () => {
  assert.throws(() => observations(record + '\n' + record), /duplicate/)
  assert.throws(() => observations(record.replace('0.75', '2')), /Invalid/)
  assert.throws(() => summarize([...decisions], new Map()), /Missing/)
})
