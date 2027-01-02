"""Paired +240 export and camera-off drag probes on an isolated Stream128 build."""
from pathlib import Path
import sys

from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main'
    cpp, ets = main/'cpp/runtime', main/'ets'
    if (scratch/'.git').exists() or 'studio_stream60' not in (ets/'services/StudioStore.ets').read_text(encoding='utf8'):
        raise ValueError('Expected isolated replay')
    patch(cpp/'instantgs_mobile.cpp', [
        ('session->pairAxes=fixed && j.name.find("_PAIRAX")!=std::string::npos;',
         '''session->pairAxes=j.name.find("_PAIRAX")!=std::string::npos &&
                j.name.find("_AXISHOLD")!=std::string::npos && j.name.find("_SIGHT")==std::string::npos;'''),
    ])
    patch(cpp/'vk_igs/igs_refine.inl', [
        ('if(!emit(false,"raw.ply") || !emit(true,"wide.ply"))return false;',
         '''if(!emit(false,"raw.ply"))return false;
            local.keepScale=true;'''),
    ])
    patch(ets/'pages/Index.ets', [
        ('            const preview = spec.includes(\'_SIGHT\')',
         '''            if (spec.includes('_SIGHT')) { throw new Error('Offline replay only') }
            const preview = false'''),
        ('  private trialStart: number = 0', '''  private switchStep: number = 0
  private switchAt: number = 0
  private trialStart: number = 0'''),
        ('      const target = this.trialStart + (k === 0 ? 775 : 3520)', '''      const step = k === 0 ? 160 : 240
      while (this.switchStep < step && Date.now() - this.trialStart < 48000) {
        await new Promise<void>((resolve) => setTimeout(resolve, 5))
      }
      const target = this.switchAt'''),
        ('      while (Date.now() - start < 1150) {','''      let first = 0
      while (Date.now() - start < 1150) {'''),
        ('        count++\n        await new Promise<void>((resolve) => setTimeout(resolve, 16))',
         '''        count++
        if (!first && (JSON.parse(native.viewerGetStats()) as DrawStatus).swaps > before.swaps) {
          first = Date.now()
        }
        await new Promise<void>((resolve) => setTimeout(resolve, 16))'''),
        ('now.slow100 - before.slow100, now.shDegree])',
         'now.slow100 - before.slow100, now.shDegree, step, target, first])'),
        ('          const next = JSON.parse(await native.viewerLoadScene',
         '''          this.switchAt = Date.now()
          this.switchStep = i
          const next = JSON.parse(await native.viewerLoadScene'''),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
