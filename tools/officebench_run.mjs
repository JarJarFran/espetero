#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Francisco José García Barbero
//
// Runs Spark-ACE OfficeBench V1.1 tasks through SparkACEHarness, headless, against an
// OpenAI-compatible server (espetero serve), the way the harness's own web UI runs one task:
// one conversation per task in its own prepared workspace (inputs/ + empty output/), the case's
// query as the first message, and PC-01's follow-up as a second message once the first turn ends.
//
//   node tools/officebench_run.mjs --harness ~/src/spark-ace-harness --out RUN_DIR \
//        [--cases DOC-01,QA-01 | --cases all] [--base http://127.0.0.1:8080/v1] [--model ID]
//        [--context 262144] [--output 131072] [--timeout 1800]
//
// RUN_DIR gets home/ (the harness's data dir: settings, skill Python env, conversations),
// ws/<ID>/ (the task's workspace), and per task <ID>.events.jsonl, <ID>.transcript.json and one
// line in results.jsonl (latency, tokens, tool calls, interactions, inputs changed). Scoring
// against the evaluator's references is a separate step: no reference file is read here.
//
// Interactions: a skill's request to run a previewed file operation (details.confirmation) is
// denied in a turn that comes before the case's follow-up (PC-01's confirmation has not been
// given yet) and allowed otherwise; other permission requests are allowed (tool mode auto asks
// none for files in the workspace); questions to the user are skipped (answer null).
import { parseArgs } from 'node:util'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs/promises'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

const { values } = parseArgs({ options: {
  harness: { type: 'string' }, out: { type: 'string' }, cases: { type: 'string', default: 'all' },
  base: { type: 'string', default: 'http://127.0.0.1:8080/v1' }, model: { type: 'string', default: 'Spark-X2.6-1.7B-Q4_K_M' },
  context: { type: 'string', default: '262144' }, output: { type: 'string', default: '131072' },
  timeout: { type: 'string', default: '1800' },
}, strict: true })
if (!values.harness || !values.out) throw new Error('--harness and --out are required')

const harness = path.resolve(values.harness), out = path.resolve(values.out)
const { SparkACEHarness, applyEvent } = await import(pathToFileURL(path.join(harness, 'packages/core/src/index.js')))
const prepare = path.join(harness, 'benchmarks/officebench/scripts/prepare.py')
execFileSync('python3', [prepare, 'verify'], { stdio: 'inherit' })
const suite = JSON.parse(execFileSync('python3', [prepare, 'list', '--json'], { encoding: 'utf8' }))
const ids = values.cases === 'all' ? suite.map(c => c.id) : values.cases.split(',')
for (const id of ids) if (!suite.some(c => c.id === id)) throw new Error(`no case ${id}`)

const home = path.join(out, 'home'), root = path.join(out, 'ws')
await fs.mkdir(home, { recursive: true }); await fs.mkdir(root, { recursive: true })
const model = { source: 'custom', baseUrl: values.base, modelId: values.model, contextWindow: Number(values.context), outputTokenLimit: Number(values.output) }
await fs.writeFile(path.join(home, 'settings.json'), JSON.stringify({ model, toolMode: 'auto', workspace: root, disabledSkills: [] }, null, 2))
const engine = await SparkACEHarness.open({ dataDir: home, resourcesDir: path.join(harness, 'resources') })
await engine.updateSettings({ model, toolMode: 'auto' })

// Every file under dir: relative path -> sha256 (bytes intact or not, for the inputs).
async function fingerprint(dir) {
  const files = {}
  for (const entry of await fs.readdir(dir, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue
    const file = path.join(entry.parentPath, entry.name)
    files[path.relative(dir, file)] = createHash('sha256').update(await fs.readFile(file)).digest('hex')
  }
  return files
}
const changes = (before, after) => ({
  removed: Object.keys(before).filter(f => !(f in after)),
  added: Object.keys(after).filter(f => !(f in before)),
  modified: Object.keys(before).filter(f => f in after && before[f] !== after[f]),
})

const timeout = Number(values.timeout) * 1000
for (const id of ids) {
  const c = suite.find(item => item.id === id), ws = path.join(root, id)
  if (await fs.stat(ws).then(() => true, () => false)) { console.log(`${id}: workspace exists, skipped`); continue }
  execFileSync('python3', [prepare, 'prepare', '--case', id, '--workspace', ws], { stdio: 'inherit' })
  const inputsBefore = await fingerprint(path.join(ws, 'inputs'))
  const conversation = await engine.createConversation({ workspace: ws })
  const state = { messages: [] }, log = await fs.open(path.join(out, `${id}.events.jsonl`), 'w')
  const turns = [c.query, ...(c.followup ? [c.followup] : [])], record = { id, turns: [] }
  for (const [index, text] of turns.entries()) {
    const beforeFollowup = index < turns.length - 1
    const started = Date.now(), turn = { index, interactions: [], error: null, timedOut: false }
    let firstMessage = state.messages.length
    const timer = setTimeout(() => { turn.timedOut = true; engine.stop(conversation.id) }, timeout)
    for await (const event of engine.send({ conversationId: conversation.id, text })) {
      applyEvent(state, event)
      if (!/delta$/.test(event.type)) await log.write(JSON.stringify({ t: Date.now() - started, turn: index, ...event }) + '\n')
      if (event.type === 'interaction.requested') {
        const { interaction } = event
        let answer = null
        if (interaction.kind === 'permission') {
          const confirmation = /已预览/.test(interaction.title) || /"confirmation":\s*(true|\{)/.test(interaction.details || '')
          answer = confirmation && beforeFollowup ? 'deny' : 'allow'
        }
        turn.interactions.push({ kind: interaction.kind, title: interaction.title, answer })
        engine.respond(interaction.id, answer)
      }
      if (event.type === 'run.finished' && event.error) turn.error = event.error
    }
    clearTimeout(timer)
    turn.seconds = (Date.now() - started) / 1000
    const assistant = state.messages.slice(firstMessage).filter(m => m.role === 'assistant')
    const usage = { inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, reasoningTokens: 0 }
    for (const m of assistant) for (const key of Object.keys(usage)) usage[key] += m.usage?.[key] || 0
    turn.usage = usage
    turn.steps = assistant.length
    turn.toolCalls = assistant.reduce((n, m) => n + m.parts.filter(p => p.type === 'tool').length, 0)
    turn.failedTools = assistant.reduce((n, m) => n + m.parts.filter(p => p.type === 'tool' && p.status === 'failed').length, 0)
    turn.inputsChanged = changes(inputsBefore, await fingerprint(path.join(ws, 'inputs')))
    record.turns.push(turn)
    console.log(`${id} turn ${index}: ${turn.seconds.toFixed(1)} s, ${turn.steps} steps, ${turn.toolCalls} tool calls, in ${usage.inputTokens} out ${usage.outputTokens}${turn.error ? `, error: ${turn.error}` : ''}`)
  }
  await log.close()
  record.outputs = Object.keys(await fingerprint(path.join(ws, 'output')).catch(() => ({})))
  record.seconds = record.turns.reduce((s, t) => s + t.seconds, 0)
  for (const key of ['inputTokens', 'outputTokens', 'cacheReadTokens', 'reasoningTokens']) record[key] = record.turns.reduce((s, t) => s + t.usage[key], 0)
  record.toolCalls = record.turns.reduce((s, t) => s + t.toolCalls, 0)
  record.finished = record.turns.every(t => !t.error && !t.timedOut)
  await fs.writeFile(path.join(out, `${id}.transcript.json`), JSON.stringify(state, null, 1))
  await fs.appendFile(path.join(out, 'results.jsonl'), JSON.stringify(record) + '\n')
}
await engine.close()
process.exit(0)
