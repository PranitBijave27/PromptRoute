import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {data, validate} from '../scripts/check-data.ts'
import {split, names, encode, folder} from '../scripts/split.ts'

const sets = split(data)
test('each original appears exactly once and paired variants stay together', () => {
  const ids: string[] = []
  const groups = new Set<string>()
  for (const name of names) {
    ids.push(...sets[name].map(row => row.id))
    for (const group of new Set(sets[name].map(row => row.group))) {
      assert(!groups.has(group), group + ' leaked across splits')
      groups.add(group)
    }
  }
  assert.deepEqual(ids.sort(), data.trim().split('\n').map(s => JSON.parse(s).id).sort())
})
test('saved partitions are current and balanced for the seed corpus', () => {
  for (const name of names) {
    const raw = readFileSync(new URL(name + '.jsonl',folder),'utf8')
    assert.equal(raw, encode(sets[name]))
    assert(Object.values(validate(raw)).every(n => n === (name === 'train' ? 16 : 4)))
  }
})
test('source order does not affect assignment', () => {
  assert.deepEqual(split(data.trim().split('\n').reverse().join('\n')), sets)
})
test('a conflicting paraphrase label is rejected', () => {
  const lines = data.trim().split('\n')
  const row = JSON.parse(lines[0])
  row.complexity = row.complexity === 'basic' ? 'advanced' : 'basic'
  lines[0] = JSON.stringify(row)
  assert.throws(() => split(lines.join('\n')), /Conflicting labels/)
})
