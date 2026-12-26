import { test } from 'node:test'
import assert from 'node:assert/strict'
import { data, validate } from '../scripts/check-data.ts'

test('all eight labels have at least eight samples', () => {
  assert(Object.values(validate(data)).every(n => n >= 8))
})
test('duplicate examples with new IDs are rejected', () => {
  const first = JSON.parse(data.split('\n')[0])
  assert.throws(() => validate(data.trim() + '\n' + JSON.stringify({...first, id:'new'})), /duplicate prompt/)
})
test('unknown labels are rejected', () => {
  assert.throws(() => validate(data.replace(/"task":\s*"\w+"/, '"task":"other"')), /invalid task/)
})
