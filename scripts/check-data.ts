import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'

export function validate(raw: string) {
  const ids = new Set<string>()
  const prompts = new Set<string>()
  const counts = new Map<string, number>()
  for (const [i, line] of raw.trim().split(/\r?\n/).entries()) {
    const row = JSON.parse(line)
    const where = 'Line ' + (i + 1)
    assert(typeof row.id === 'string' && row.id.trim() && !ids.has(row.id), where + ' invalid or repeated ID')
    assert(typeof row.prompt === 'string' && row.prompt.trim(), where + ' empty prompt')
    const key = row.prompt.trim().toLowerCase().replace(/\s+/g, ' ')
    assert(!prompts.has(key), where + ' duplicate prompt')
    assert(['knowledge','reasoning','writing','coding'].includes(row.task), where + ' invalid task')
    assert(['basic','advanced'].includes(row.complexity), where + ' invalid complexity')
    prompts.add(key)
    ids.add(row.id)
    const label = row.task + '/' + row.complexity
    counts.set(label, (counts.get(label) ?? 0) + 1)
  }
  assert.equal(counts.size, 8, 'Include all task and complexity combinations')
  return Object.fromEntries(counts)
}

export const data = readFileSync(new URL('../ml/data/prompts.jsonl', import.meta.url), 'utf8')
if (import.meta.main) console.table(validate(data))
