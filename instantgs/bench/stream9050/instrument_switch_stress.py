"""Exercise repeated switches of the same PLYs during established drags, offline only."""
from pathlib import Path
import sys

from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main/ets'
    page = main/'pages/Index.ets'
    if ((scratch/'.git').exists() or 'Offline replay only' not in page.read_text(encoding='utf8')
            or 'studio_stream60' not in (main/'services/StudioStore.ets').read_text(encoding='utf8')):
        raise ValueError('Expected isolated replay')
    patch(page, [
        ('      if (spec && this.clips.length > 0) {', '''      if (spec.startsWith('STRESS')) {
        const ids = spec.split('_').slice(1)
        if (ids.length !== 6 || ids.some((id: string) => !/^m[0-9]{13}$/.test(id))) { return }
        const scene = this.scenes.find((item: StudioItem) => item.id === ids[0])
        if (!scene) { return }
        setTimeout(() => {
          this.showModel(scene)
          this.stressSwitch(ids, spec.startsWith('STRESSB') ? 'B' : 'C')
        }, 500)
        return
      }
      if (spec && this.clips.length > 0) {'''),
        ('  private async dragTest(folder: string): Promise<void> {', '''  private async stressSwitch(ids: string[], arm: string): Promise<void> {
    const trace: number[][] = []
    const out = this.store.folder(ids[0]) + '/stress' + arm + '.json'
    try {
      const boot = Date.now()
      while (this.renderedSH !== 3) {
        if (Date.now() - boot > 8000) { throw new Error('Surface unavailable') }
        await new Promise<void>((resolve) => setTimeout(resolve, 33))
      }
      for (let k = 0; k < ids.length; ++k) {
        const folder = this.store.folder(ids[k])
        const cams = folder + '/cameras.json'
        const home = JSON.parse(await native.viewerLoadScene(folder + '/scene.ply', cams, 120000)) as ViewReply
        check(home, 'Home')
        const homeAt = Date.now()
        while ((JSON.parse(native.viewerGetStats()) as DrawStatus).geometry !== home.geometry) {
          if (Date.now() - homeAt > 4000) { throw new Error('Home timeout') }
          await new Promise<void>((resolve) => setTimeout(resolve, 20))
        }
        for (let j = 0; j < 6; ++j) {
          const step = j % 2 === 0 ? 160 : 240
          const before = JSON.parse(native.viewerGetStats()) as DrawStatus
          const start = Date.now()
          native.viewerSetTestTouch(true)
          let count = 0
          let request = 0
          let loading: Promise<string> | undefined = undefined
          while (Date.now() - start < 960) {
            if (!request && Date.now() - start >= 224) {
              request = Date.now()
              loading = native.viewerLoadScene(folder + '/refine' + step + '.ply', cams, 120000)
            }
            native.viewerStepCamera(0.008 * (count % 36 < 18 ? 1 : -1), 0.0007 * (j % 2 ? -1 : 1), 1)
            count++
            await new Promise<void>((resolve) => setTimeout(resolve, 16))
          }
          native.viewerSetTestTouch(false)
          const end = Date.now()
          if (!loading) { throw new Error('No load') }
          const next = JSON.parse(await loading) as ViewReply
          check(next, 'Update')
          const now = JSON.parse(native.viewerGetStats()) as DrawStatus
          if (now.geometry !== next.geometry || now.geometry === before.geometry || now.shDegree !== 3 ||
              now.drawSplats < 1 || now.firstSwapMs >= end) { throw new Error('Missing SH3 update') }
          trace.push([k, j, step, end-start, count, now.swaps-before.swaps, now.maxGapUs,
            now.slow50-before.slow50, now.slow100-before.slow100, request-start, now.firstSwapMs-request,
            ...now.phase])
        }
      }
      put(out, JSON.stringify(trace))
    } catch (e) {
      native.viewerSetTestTouch(false)
      put(out, JSON.stringify([this.reason(e as Error), trace.length]))
    }
  }

  private async dragTest(folder: string): Promise<void> {'''),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
