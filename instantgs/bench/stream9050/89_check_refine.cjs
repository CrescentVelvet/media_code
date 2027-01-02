// Run the actual ArkTS controller and idle scheduler with a deterministic clock.
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const assert = require('node:assert/strict')
const ts = require(process.argv[2] || 'typescript')
const root = path.resolve(__dirname, '../../InstantGS-Studio/entry/src/main/ets')
const engine = fs.readFileSync(path.join(root, 'services/StudioEngine.ets'), 'utf8')
const page = fs.readFileSync(path.join(root, 'pages/Index.ets'), 'utf8')
const code = ts.transpileModule(
  engine.slice(engine.indexOf('export function recipe'), engine.indexOf('async function speculate(')) +
  'export class Probe {\n' + page.slice(page.indexOf('  private async releaseTraining'),
    page.indexOf('  private async loadModel')) + '\n}', {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2020 }
  }).outputText

async function run(scenario) {
  let ms = 0, pairs = 0, releases = 0, generation = 1, viewer
  const kept = []
  const extended = scenario === 'extended' || scenario === 'secondFailure'
  const levels = extended ? [80, 160, 240] : [20, 40, 80]
  const bridge = {
    viewerGetStats() {
      const interacting = ms >= 900 && ms < 1500
      return JSON.stringify({ interacting, geometry: generation, shDegree: 3, drawSplats: 100 })
    },
    async viewerLoadScene(ply) {
      assert.equal(ply, 'item/refine' + pairs + '.ply')
      return JSON.stringify({ ok: scenario !== 'loadFailure' && !(scenario === 'secondFailure' && pairs === 160), geometry: ++generation })
    },
    async runInstantGS(dir, scene, name) {
      assert.equal(dir, 'item')
      assert.equal(scene, 'item')
      if (name === 'REFINE_RELEASE') { releases++; return '{}' }
      assert.equal(name, 'REFINE_NEXT')
      assert.ok(ms >= 500 && (ms < 900 || ms >= 2000))
      assert.ok(viewer.active)
      pairs++
      ms += 34
      if (pairs === 2 && scenario === 'exit') viewer.ticket++
      if (pairs === 4 && scenario === 'background') viewer.active = false
      return JSON.stringify({ ok: true, steps: pairs, points: levels.includes(pairs) ? 100 : 0 })
    }
  }
  const context = {
    exports: {}, native: bridge, console, Date: { now: () => ms },
    check: o => { if (!o.ok) throw new Error('test failure') },
    setTimeout: (callback, delay) => { ms += delay; callback() }
  }
  vm.runInNewContext(code, context)
  const { Probe, CaptureTraining } = context.exports
  const store = { folder: x => x, keep: item => kept.push(item.refined) }
  const clip = { id: 'item' }
  const quick = new CaptureTraining(store, clip, true, true).schedule
  assert.ok(quick.startsWith('QP240_') && quick.endsWith('_QUICKLIVE_RESV20_VIEWMORE'))
  assert.ok(!quick.includes('_GROW') && !quick.includes('_LIMIT'))
  for (const tag of ['_SH3', '_GPU80', '_DUO', '_GPUD', '_REBASE', '_INJECT', '_NOVEL', '_RETAIN']) assert.ok(quick.includes(tag))
  const original = new CaptureTraining(store, clip).schedule
  assert.ok(!original.includes('_RETAIN'))
  assert.ok(quick.includes('_RETAIN_LAYERS_SYNCPOSE_SHIELD18_XFER02_FASTKEEP_ENDHD02_SEPARATE15_POSEMEM_METAMEM_FENCE02_PLYONCE_QUICKLIVE'))
  for (const tag of ['_FENCE','_PLYONCE','_FIRSTVIEW','_VIEWPACK']) {
    assert.ok(!original.includes(tag))
  }
  assert.ok(!quick.includes('_FIRSTVIEW') && !quick.includes('_VIEWPACK'))
  assert.ok(!original.includes('_SYNCPOSE') && !original.includes('_SHIELD'))
  assert.ok(!quick.includes('_PBANK') && !original.includes('_LAYERS') && !original.includes('_FARB'))
  assert.ok(original.startsWith('QP600_') && original.endsWith('_DEBT14_COVER16_POSEMEM_METAMEM_BATCH02_XFER02_PACED_CADENCE_GATE09_TRCUT02_LATESPLIT_MIDCV44_SPLITSAFE_SOFTFRONT'))
  assert.ok(original.includes('_CV26_') && !original.includes('_CV22_'))
  for (const tag of ['_GROW', '_SH3', '_GPU80', '_DUO', '_GPUD', '_REBASE', '_INJECT', '_HEAD10']) {
    assert.ok(original.includes(tag))
  }
  const idle = new CaptureTraining(store, clip, false, true).schedule
  assert.equal(idle, original + '_VIEWMORE_IDLE240_IDLEADAPT_IDLECOVER_IDLEHOLD_IDLEFIT_LOCALSAFE_DEPTHVOTE_IDLEANCHOR_RESTED01_RESTGAP12')
  const high = new CaptureTraining(store, clip, false, false, true).schedule
  assert.equal(high, original.split('_LATESPLIT')[0] + '_BIG16_HD432')
  assert.equal(new CaptureTraining(store, clip, false, true, true).schedule, high + '_VIEWMORE_IDLE240')
  assert.equal(new CaptureTraining(store, clip, true, true, true).schedule, quick)
  const offline = context.exports.recipe(2, 0)
  assert.ok(offline.startsWith('QP900_') && offline.includes('_CV22_') && quick.includes('_CV22_'))
  for (const tag of ['_BATCH02','_PACED','_CADENCE','_Q60','_Q66','_Q70','_GATE','_TRCUT']) {
    assert.ok(!quick.includes(tag) && !offline.includes(tag))
  }
  viewer = Object.assign(new Probe(), { store, page: 'viewer', viewReady: true, active: true, scene: { recipe: extended ? idle : quick }, ticket: 1 })
  await viewer.refineModel(1, 'item')
  assert.equal(releases, 1)
  assert.equal(pairs, { normal: 80, exit: 2, background: 4, loadFailure: 20, extended: 240, secondFailure: 160 }[scenario])
  assert.deepEqual(kept, scenario === 'secondFailure' ? [80] : scenario === 'normal' || extended ? levels : [])
}

Promise.all(['normal', 'exit', 'loadFailure', 'background', 'extended', 'secondFailure'].map(run))
  .then(() => console.log('Capture recipes, idle scheduling, release and rollback passed'))
  .catch(error => { console.error(error); process.exitCode = 1 })
