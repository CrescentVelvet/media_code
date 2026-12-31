// Exercise the real CaptureTraining class with delayed filesystem and pose jobs.
// Pass the DevEco SDK typescript module path as argv[2].
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const assert = require('node:assert/strict')
const ts = require(process.argv[2] || 'typescript')
const engine = fs.readFileSync(path.resolve(__dirname,
  '../../InstantGS-Studio/entry/src/main/ets/services/StudioEngine.ets'), 'utf8')
const source = engine.slice(engine.indexOf('export class CaptureTraining'), engine.indexOf('async function speculate('))
const code = ts.transpileModule(source, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }
}).outputText

function gate() {
  let open
  const done = new Promise(resolve => { open = resolve })
  return { done, open }
}

async function check(asyncClean, retry, quick = false) {
  const clean = gate(), started = gate(), seen = []
  let releases = 0, jobs = 0, dropped = 0
  const context = {
    exports: {}, recipe: () => 'QP900', console,
    estimate: async (_, count) => {
      seen.push(count)
      return { ok: true, igsFrames: Array(count === 10 && retry ? 9 : count) }
    },
    fs: { accessSync: () => true, rmdir: async dir => {
      assert.equal(dir, 'clip/rolling')
      releases++
      started.open()
      await clean.done
    } },
    native: { runInstantGS: async () => { jobs++; return 'ok' }, cancelReconstruct: () => {} }
  }
  vm.runInNewContext(code, context)
  const live = new context.exports.CaptureTraining({
    create: () => ({ id: 'm' }), folder: x => x, drop: async () => { dropped++ }
  }, { id: 'clip' }, quick)
  if (!quick) live.schedule = 'QP600_HEAD10' + (asyncClean ? '_CLEANBG' : '')
  for (const n of [9, 10, 12, 16, 20, 24, 32, 36, 39, 40]) {
    live.poll(n, n*8)
    await live.update
  }
  assert.deepEqual(seen, quick ? [10, 24, 32, 36] : retry ? [10, 12, 24, 32] : [10, 24, 32])
  assert.equal(jobs, 1)
  let sealed = false
  const sealing = live.seal().then(ok => { assert.ok(ok); sealed = true })
  await started.done
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(sealed, asyncClean)
  const discard = live.discard()
  await new Promise(resolve => setImmediate(resolve))
  assert.equal(dropped, 0)
  clean.open()
  await Promise.all([sealing, discard])
  assert.equal(releases, 1)
  assert.equal(dropped, 1)
}

async function main() {
  for (const bg of [false, true]) for (const retry of [false, true]) await check(bg, retry)
  await check(true, false, true)
  console.log('CaptureTraining retry, cleanup ordering and cancellation passed')
}
main().catch(e => { console.error(e); process.exitCode = 1 })
