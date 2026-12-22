#!/usr/bin/env node
// SPDX-License-Identifier: MIT
// Runs minutes-desk through SparkACEHarness, headless, against a local OpenAI-compatible server.
//   node run.mjs --harness SPARK_ACE_HARNESS_DIR --inputs DIR --out RUN_DIR [--repeats 2] [--arms builtin,skill]
//                [--cases a,b] [--base http://127.0.0.1:8080/v1] [--model ID] [--runtime DIR]
// --inputs: what `python cases.py DIR` wrote. Arm "builtin" has the harness's own skills only; arm "skill" also
// has skill/minutes-desk in its user skills. Same prompt, same files, a new conversation and workspace per run.
// --runtime: the runtime/ folder of an earlier harness data dir (its Python environment), instead of a new one.
import { parseArgs } from 'node:util'
import fs from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const { values: v } = parseArgs({ options: {
  harness: { type: 'string' }, inputs: { type: 'string' }, out: { type: 'string' }, repeats: { type: 'string', default: '2' },
  arms: { type: 'string', default: 'builtin,skill' }, cases: { type: 'string' }, runtime: { type: 'string' },
  base: { type: 'string', default: 'http://127.0.0.1:8080/v1' }, model: { type: 'string', default: 'Franjarjar/Spark-X2.6-4B-EQ-C4' },
  context: { type: 'string', default: '65536' }, timeout: { type: 'string', default: '900' },
}, strict: true })
const here = path.dirname(fileURLToPath(import.meta.url)), harness = path.resolve(v.harness), out = path.resolve(v.out)
const { SparkACEHarness, applyEvent } = await import(pathToFileURL(path.join(harness, 'packages/core/src/index.js')))
const prompt = (await fs.readFile(path.join(v.inputs, 'prompt.txt'), 'utf8')).trim()
const cases = v.cases ? v.cases.split(',') : (await fs.readdir(v.inputs, { withFileTypes: true })).filter(d => d.isDirectory()).map(d => d.name).sort()
const model = { source: 'custom', baseUrl: v.base, modelId: v.model, contextWindow: Number(v.context), outputTokenLimit: 16384 }

const engines = {}
for (const arm of v.arms.split(',')) {
  const home = path.join(out, arm, 'home')
  await fs.mkdir(home, { recursive: true })
  if (v.runtime) await fs.symlink(path.resolve(v.runtime), path.join(home, 'runtime')).catch(e => { if (e.code !== 'EEXIST') throw e })
  if (arm === 'skill') await fs.cp(path.join(here, 'skill'), path.join(home, 'skills'), { recursive: true })
  await fs.writeFile(path.join(home, 'settings.json'), JSON.stringify({ language: 'en', model, toolMode: 'auto', workspace: path.join(out, arm, 'ws'), disabledSkills: [] }, null, 2))
  engines[arm] = await SparkACEHarness.open({ dataDir: home, resourcesDir: path.join(harness, 'resources') })
  await engines[arm].updateSettings({ model, toolMode: 'auto' })
}
for (let n = 1; n <= Number(v.repeats); n++) for (const [c, name] of cases.entries()) {
  const arms = v.arms.split(',')
  if ((n + c) % 2) arms.reverse()  // the arms take turns at going first
  for (const arm of arms) {
    const id = `${name}-${n}`, ws = path.join(out, arm, 'ws', id), engine = engines[arm]
    if (await fs.stat(ws).then(() => true, () => false)) { console.log(`${arm} ${id}: exists, skipped`); continue }
    await fs.mkdir(path.join(ws, 'inputs'), { recursive: true }); await fs.mkdir(path.join(ws, 'output'))
    await fs.copyFile(path.join(v.inputs, name, 'minutes.docx'), path.join(ws, 'inputs/minutes.docx'))
    const conversation = await engine.createConversation({ workspace: ws }), state = { messages: [] }
    const started = Date.now()
    let error = null, timedOut = false
    const timer = setTimeout(() => { timedOut = true; engine.stop(conversation.id) }, Number(v.timeout) * 1000)
    for await (const event of engine.send({ conversationId: conversation.id, text: prompt })) {
      applyEvent(state, event)
      if (event.type === 'interaction.requested') engine.respond(event.interaction.id, event.interaction.kind === 'permission' ? 'allow' : null)
      if (event.type === 'run.finished' && event.error) error = event.error
    }
    clearTimeout(timer)
    const steps = state.messages.filter(m => m.role === 'assistant'), tools = steps.flatMap(m => m.parts.filter(p => p.type === 'tool'))
    const sum = key => steps.reduce((s, m) => s + (m.usage?.[key] || 0), 0)
    const record = { arm, id, seconds: (Date.now() - started) / 1000, steps: steps.length, tools: tools.map(t => t.name), failedTools: tools.filter(t => t.status === 'failed').length,
      inputTokens: sum('inputTokens'), cacheReadTokens: sum('cacheReadTokens'), outputTokens: sum('outputTokens'), error, timedOut, outputs: await fs.readdir(path.join(ws, 'output')) }
    await fs.writeFile(path.join(out, arm, `${id}.transcript.json`), JSON.stringify(state, null, 1))
    await fs.appendFile(path.join(out, 'results.jsonl'), JSON.stringify(record) + '\n')
    console.log(`${arm} ${id}: ${record.seconds.toFixed(1)} s, ${record.steps} steps, ${tools.length} tools (${record.failedTools} failed), out ${record.outputTokens}, files ${record.outputs}${error ? `, error ${JSON.stringify(error).slice(0, 200)}` : ''}${timedOut ? ', timed out' : ''}`)
  }
}
for (const e of Object.values(engines)) await e.close()
process.exit(0)
