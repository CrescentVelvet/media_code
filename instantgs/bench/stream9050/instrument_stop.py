"""Add stop-path timings to the isolated replay project, after instrument_replay.py."""
from pathlib import Path
import sys

project = Path(sys.argv[1])
ets = project / 'entry/src/main/ets'
if (project/'.git').exists() or '/studio_stream60' not in (ets/'services/StudioStore.ets').read_text(encoding='utf8'):
    raise ValueError('Run instrument_replay.py on a scratch copy first')


def edit(path, changes):
    s = path.read_text(encoding='utf8')
    for old, new in changes:
        if s.count(old) != 1:
            raise ValueError((path, old))
        s = s.replace(old, new)
    path.write_text(s, encoding='utf8', newline='\n')


edit(ets/'services/StudioEngine.ets', [
    ("const planned = [12, 24, 32]", "const planned = [spec.includes('_HEAD10') ? 10 : 12, 24, 32]"),
    ("let inFlight:", """export const stopTicks: number[] = []
let captureData: string = ''
let inFlight:"""),
    ("put(store.folder(tag.id) + '/capture.json', data)", "captureData = data"),
    ("  if (controller && !await controller.seal()) { throw new Error('session unavailable') }",
     "  // Seal concurrently with preview teardown on the page."),
    ("const poses = await estimate(work, count)", """stopTicks[2] = Date.now()
    const poses = await estimate(work, count)
    stopTicks[3] = Date.now()"""),
    ("    await encodePreview(store, item)", """    stopTicks[4] = Date.now()
    await encodePreview(store, item)
    stopTicks[5] = Date.now()"""),
    ("    const trained = Date.now()", """    const trained = Date.now()
    stopTicks[6] = trained
    put(out + '/capture.json', captureData.slice(0, -1) + ',"timeline":' + JSON.stringify(stopTicks) + '}')"""),
])
edit(ets/'pages/Index.ets', [
    ('playCapture, controller }', 'playCapture, controller, stopTicks }'),
    ('              this.tickNo = 0', '''              this.tickNo = 0
              stopTicks[0] = Date.now()
              if (controller) { sealing = controller.seal() }'''),
    ('            const preview = spec.includes', '''            let sealing: Promise<boolean> | undefined = undefined
            const preview = spec.includes'''),
    ('                await this.closePreview()\n                this.page', '''                if (spec.includes('_FASTSTOP')) {
                  // Camera has never been recording. Same stop path as a saved
                  // clip, with an empty camera queue and no on-site frames.
                  const stat = JSON.parse(native.arCaptureGetStatus()) as ArStatus
                  if (stat.recording || stat.savedCount || stat.enqueuedCount) {
                    await this.closePreview()
                    throw new Error('Expected empty capture queue')
                  }
                  await native.arCaptureStopRecordingAsync(false, true)
                  this.surface = ''
                  this.ready = false
                } else {
                  await this.closePreview()
                }
                this.page'''),
    ('            this.take = await prepareClip(this.store, this.take)', '''            stopTicks[1] = Date.now()
            if (sealing && !await sealing) { throw new Error('session unavailable') }
            stopTicks[7] = Date.now()
            const released = controller?.waitForLinks().then(() => { stopTicks[8] = Date.now() })
            this.take = await prepareClip(this.store, this.take)
            if (released) { await released }'''),
])
