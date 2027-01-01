"""Optional compute-only benchmark path in the isolated fixed-input replay app."""
from pathlib import Path
import sys
from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main'
    ets = main/'ets'
    if (scratch/'.git').exists() or 'studio_stream60' not in (ets/'services/StudioStore.ets').read_text(encoding='utf8'):
        raise ValueError('Expected isolated replay')
    patch(ets/'services/StudioEngine.ets', [
        ('    if (elapsed >= 800) {', '''    // A compute-only trial has no camera or display stream to monitor.
    if (elapsed >= 800 && !this.schedule.includes('_COMPUTE')) {'''),
    ])
    patch(ets/'pages/Index.ets', [
        ("            const preview = spec.includes('_SIGHT')", """            const preview = spec.includes('_SIGHT')
            if (spec.includes('_COMPUTE') && (preview || spec.includes('_MOTION') || !spec.includes('_FIX'))) {
              throw new Error('Expected fixed input without camera or viewer')
            }"""),
        ('      this.showModel(made, tapped)', """      if (made.recipe.includes('_COMPUTE')) {
        const path = this.store.folder(made.id)
        const ready = Date.now()
        let jobs: string[] = []
        let counts: number[] = []
        if (made.recipe.includes('_VIEWMORE')) {
          try {
            for (let i = 1; i <= 240; i++) {
              const t = Date.now()
              const update = JSON.parse(await native.runInstantGS(path, path, 'REFINE_NEXT')) as RefineReply
              check(update, 'Idle benchmark')
              if (update.steps !== i) { throw new Error('Step order') }
              jobs.push(JSON.stringify([t, Date.now(), i, update.a, update.b, update.gpuMs, ...update.trace]))
              if (update.points > 0) { counts.push(update.points) }
            }
          } finally {
            await this.releaseTraining(path)
          }
        }
        put(path + '/compute.json', '[' + ready + ',[' + jobs.join(',') + '],' + JSON.stringify(counts) + ']')
        this.screen(false)
        return
      }
      this.showModel(made, tapped)"""),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
