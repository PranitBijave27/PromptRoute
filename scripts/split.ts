import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, writeFileSync } from 'node:fs'
import { data, validate } from './check-data.ts'

type Row = { id: string, prompt: string, task: string, complexity: string, group: string }
export const names = ['train', 'validation', 'test'] as const
export const folder = new URL('../ml/data/splits/', import.meta.url)
export const encode = (rows: Row[]) => rows.map(r => JSON.stringify(r)).join('\n') + '\n'

// Stable ordering independent of the order of lines in the source file.
function order(key: string) {
  return createHash('sha256').update('promptroute-v1/' + key).digest('hex')
}

export function split(raw: string) {
  validate(raw)
  const groups = new Map<string, Row[]>()
  for (const line of raw.trim().split(/\r?\n/)) {
    const row: Row = JSON.parse(line)
    assert(typeof row.group === 'string' && /^g-\d+$/.test(row.group), 'Missing or invalid group')
    const pair = groups.get(row.group) ?? []
    if (pair.length) {
      assert(pair[0].task === row.task && pair[0].complexity === row.complexity,
        'Conflicting labels in ' + row.group)
    }
    pair.push(row)
    groups.set(row.group, pair)
  }
  const buckets = new Map<string, string[]>()
  for (const [id, pair] of groups) {
    assert.equal(pair.length, 2, 'Expected two variants in ' + id)
    const label = pair[0].task + '/' + pair[0].complexity
    const ids = buckets.get(label) ?? []
    ids.push(id)
    buckets.set(label, ids)
  }
  const sets: Record<typeof names[number], Row[]> = {train: [], validation: [], test: []}
  for (const ids of buckets.values()) {
    assert(ids.length >= 3, 'Each label needs at least three groups')
    ids.sort((a,b) => order(a).localeCompare(order(b)))
    const n = Math.max(1, Math.round(ids.length / 6))
    ids.forEach((id,i) => {
      const name = i < n ? 'test' : i < 2*n ? 'validation' : 'train'
      sets[name].push(...groups.get(id)!)
    })
  }
  for (const name of names) sets[name].sort((a,b) => order(a.id).localeCompare(order(b.id)))
  return sets
}

if (import.meta.main) {
  const sets = split(data)
  mkdirSync(folder, { recursive: true })
  for (const name of names) {
    writeFileSync(new URL(name + '.jsonl', folder), encode(sets[name]))
    console.log(name, sets[name].length, 'prompts')
  }
}
