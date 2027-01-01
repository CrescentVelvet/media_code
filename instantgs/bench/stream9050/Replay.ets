// Test-only excerpt inserted into StudioEngine by the isolated harness.
let inFlight: Promise<string> | undefined = undefined
let onlineItem: StudioItem | undefined = undefined
let onlineSpec: string = ''
export let controller: CaptureTraining | undefined = undefined

function writeBinary(path: string, data: ArrayBuffer): void {
  const dst = fs.openSync(path, fs.OpenMode.CREATE | fs.OpenMode.WRITE_ONLY | fs.OpenMode.TRUNC)
  try {
    if (fs.writeSync(dst.fd, data) !== data.byteLength) { throw new Error('partial write') }
  } finally { fs.closeSync(dst) }
}

interface PreviewCounters {
  previewFramesRendered: number
  slow50: number
  slow67: number
  slow100: number
  recording: boolean
  savedCount: number
}

function counters(spec: string): number[] {
  if (!spec.includes('_SIGHT')) { return [] }
  const stat = JSON.parse(native.arCaptureGetStatus()) as PreviewCounters
  if (stat.recording || stat.savedCount !== 0 || !stat.previewFramesRendered) {
    throw new Error('Expected live preview without recording')
  }
  return [stat.previewFramesRendered, stat.slow50, stat.slow67, stat.slow100]
}

export async function playCapture(store: StudioStore, item: StudioItem, spec: string,
  pulse: (tick: number) => void): Promise<void> {
  const dir = store.folder(item.id)
  const useSession = spec.includes('_SESSION')
  const tmp = dir + (useSession ? '/ingest' : '/rolling')
  if (useSession) {
    const target = dir + '/rolling'
    if (fs.accessSync(target)) { await fs.rmdir(target) }
    fs.mkdirSync(target, true)
    put(target + '/useSession', '1')
  }
  if (fs.accessSync(tmp)) { await fs.rmdir(tmp) }
  fs.mkdirSync(tmp + '/raw', true)
  const meta = fs.openSync(dir + '/ar_frames_meta.bin', fs.OpenMode.READ_ONLY)
  const bytes = new ArrayBuffer(16 + 184 * 40)
  try {
    if (fs.readSync(meta.fd, bytes) !== bytes.byteLength) { throw new Error('bad metadata') }
  } finally { fs.closeSync(meta) }
  const clock = new DataView(bytes)
  const frames: number[] = []
  const arrivals: number[] = []
  const estimates: number[] = []
  const slots: number[] = []
  const writes: number[] = []
  const sync = displaySync.create()
  sync.setExpectedFrameRateRange({ min: 30, expected: 30, max: 30 })
  sync.on('frame', (tick: displaySync.IntervalInfo) => {
    frames.push(Date.now())
    pulse(frames.length)
  })
  const live = spec.includes('_ONLINE')
  if (useSession) { controller = new CaptureTraining(store, item) }
  else { onlineItem = store.create(true) }
  const raw = recipe(2, 580).split('_IM01')[0]
  onlineSpec = raw.replace('QP900', 'QP' + spec.split('_')[0].substring(1)) + spec.substring(spec.indexOf('_'))
  if (spec.includes('_QUICKLIVE')) { onlineSpec = onlineSpec.replace('_GROW', '') }
  if (controller) { controller.schedule = onlineSpec }
  const planned = [12, 24, 32]
  let worker: Promise<void> | undefined = undefined
  const push = async (count: number): Promise<void> => {
    const prefix = bytes.slice(0, 16 + 184 * count)
    new DataView(prefix).setUint32(8, count, true)
    writeBinary(tmp + '/ar_frames_meta.bin', prefix)
    if (controller) {
      controller.poll(count, frames.length)
      return
    }
    const begin = Date.now()
    const info = await estimate(tmp, count)
    estimates.push(Date.now() - begin)
    slots.push(info.igsFrames?.length ?? 0)
    if (info.ok && onlineItem && !inFlight && (info.igsFrames?.length ?? 0) >= 10) {
      inFlight = native.runInstantGS(dir, store.folder(onlineItem.id), onlineSpec)
    }
  }
  const before = counters(spec)
  const start = Date.now()
  const origin = clock.getFloat64(20, true)
  const stop = start + Math.round(clock.getFloat64(20 + 39 * 184, true) - origin)
  sync.start()
  try {
    for (let i = 0; i < 40; ++i) {
      const t = start + Math.round(clock.getFloat64(20 + 184 * i, true) - origin)
      while (Date.now() < t) {
        await new Promise<void>((resolve) => setTimeout(resolve, Math.max(1, t - Date.now())))
      }
      arrivals.push(Date.now() - t)
      const name = '/raw/raw_' + (i < 10 ? '000' : '00') + i + '.rgb'
      const begin = Date.now()
      await fs.copyFile(dir + name, tmp + name)
      writes.push(Date.now() - begin)
      // Scheduled pose publications alone miss the detector's frame-25 window.
      if (controller && spec.includes('_SHIELD') && i + 1 === 25) {
        controller.poll(25, frames.length)
      }
      if (live && planned.includes(i + 1)) {
        if (worker) { await worker }
        worker = push(i + 1)
      }
    }
  } finally { sync.stop() }
  if (worker) { await worker }
  const after = counters(spec)
  const finish = Date.now()
  const data = JSON.stringify({ start, stop, finish, before, after, frames, arrivals, writes, estimates, slots })
  if (controller && !await controller.seal()) { throw new Error('session unavailable') }
  const tag = controller?.model ?? onlineItem
  if (!tag) { throw new Error('session failed') }
  put(store.folder(tag.id) + '/capture.json', data)
  if (live && !controller && !inFlight) { throw new Error('Missing initial pose solution') }
  AppStorage.setOrCreate<number>('captureStop', stop)
}
