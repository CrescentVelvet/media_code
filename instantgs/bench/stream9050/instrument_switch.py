"""Time same-scene swaps in the offline replay only. Run after instrument_generalize."""
from pathlib import Path
import sys

from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve() / 'entry/src/main'
    page = main / 'ets/pages/Index.ets'
    if ((scratch/'.git').exists() or 'Offline replay only' not in page.read_text(encoding='utf8')
            or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf8')):
        raise ValueError('Expected isolated offline replay')
    patch(main/'cpp/runtime/gs_renderer.cpp', [
        ('    std::atomic<int> probe{0}', '''    std::atomic<int> maxGapUs{0};
    std::atomic<int64_t> phase[12]{};
    void Note(int i, double ms) { phase[i].store(static_cast<int64_t>(ms * 1000.0 + 0.5)); }
    std::atomic<int> probe{0}'''),
        ('    bool directView = false;', '''    double readStart = 0, readEnd = 0;
    bool directView = false;'''),
        ('        directView = ctx->maxSplats', '''        readStart = NowMs();
        directView = ctx->maxSplats'''),
        ('        LoadCamerasJson(ctx->camerasPath, cams);\n        PackSplatsToSceneGpuData',
         '''        readEnd = NowMs();
        LoadCamerasJson(ctx->camerasPath, cams);
        PackSplatsToSceneGpuData'''),
        ('    const uint64_t sceneId = scene->geometryGen;', '''    const double packed = NowMs();
    const uint64_t sceneId = scene->geometryGen;'''),
        ('        g_viewer.studioSceneDir = dir;', '''        for (auto &v : g_viewer.phase) v.store(0);
        g_viewer.Note(0, readEnd - readStart);
        g_viewer.Note(1, readEnd ? packed - readEnd : 0);
        g_viewer.Note(2, NowMs() - t0);
        g_viewer.Note(11, t0);
        g_viewer.studioSceneDir = dir;'''),
        ('            const double tUpload0 = NowMs();', '''            const double tUpload0 = NowMs();
            g_viewer.Note(3, tUpload0 - g_viewer.phase[11].load() * .001);'''),
        ('            if (!curScene->studioSh.empty()) {', '''            const double beforeSh = NowMs();
            if (!curScene->studioSh.empty()) {'''),
        ('            gpuNumSplats = curScene->numSplats;', '''            g_viewer.Note(5, NowMs() - beforeSh);
            gpuNumSplats = curScene->numSplats;'''),
        ('            ensureVboAndCompactCapacity(gpuNumSplats);\n            fpsSmooth',
         '''            ensureVboAndCompactCapacity(gpuNumSplats);
            g_viewer.Note(4, NowMs() - tUpload0);
            fpsSmooth'''),
        ('            const bool needSyncWait =', '''            const double waitStart = NowMs();
            if (doUpload) {
                g_viewer.Note(6, doneSortMs);
                g_viewer.Note(8, !sortPending && uploadedSeq > 0 ? 1 : 0);
            }
            const bool needSyncWait ='''),
        ('                    g_viewer.statsSortMs = doneSortMs;\n                }\n            }\n        }\n\n        const bool contourHoldFrame',
         '''                    g_viewer.statsSortMs = doneSortMs;
                    if (doUpload) g_viewer.Note(6, doneSortMs);
                }
                if (doUpload) g_viewer.Note(7, NowMs() - waitStart);
            }
            if (doUpload) g_viewer.Note(9, NowMs());
        }

        const bool contourHoldFrame'''),
        ('                g_viewer.studioDrawn.store(studioFrameGeom);', '''                const double shown = NowMs();
                g_viewer.Note(10, shown - g_viewer.phase[11].load() * .001);
                g_viewer.Note(9, shown - g_viewer.phase[9].load() * .001);
                g_viewer.studioDrawn.store(studioFrameGeom);'''),
        ('                    if (t-last > 50)', '''                    const int us = static_cast<int>((t-last)*1000.0+.5);
                    if (us > g_viewer.maxGapUs.load()) g_viewer.maxGapUs.store(us);
                    if (t-last > 50)'''),
        ('        g_viewer.probe.fetch_add(1);', '''        if (active) g_viewer.maxGapUs.store(0);
        g_viewer.probe.fetch_add(1);'''),
        ('       << "\\"swaps\\":" << g_viewer.swaps.load() << ","',
         r'''       << "\"swaps\":" << g_viewer.swaps.load() << ","
       << "\"maxGapUs\":" << g_viewer.maxGapUs.load() << ","
       << "\"phase\":[";
    for (int i=0; i<11; ++i) js << (i ? "," : "") << g_viewer.phase[i].load();
    js << "],"'''),
    ])
    patch(main/'ets/services/StudioEngine.ets', [
        ('  swaps: number', '  swaps: number\n  maxGapUs: number\n  phase: number[]'),
    ])
    patch(page, [
        ('step, target, first])', 'step, target, first, now.maxGapUs])'),
        ('next.loadMs, after.geometry]))', 'next.loadMs, after.geometry, ...after.phase]))'),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
