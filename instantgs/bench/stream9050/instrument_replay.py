"""Instrument a disposable, already materialized Studio copy, never the main project."""
from pathlib import Path
import sys
import shutil

src,dest=map(Path,sys.argv[1:3])
if (dest.resolve()==src.resolve() or (src/'entry/src/main/ets').resolve() ==
        (dest/'entry/src/main/ets').resolve() or (dest/'.git').exists()):
    raise ValueError('Need a separate scratch copy')
ets=Path('entry/src/main/ets')
cpp=Path('entry/src/main/cpp')
for f in ['pages/Index.ets','services/StudioStore.ets','entryability/EntryAbility.ets','services/StudioEngine.ets']:
    shutil.copyfile(src/ets/f,dest/ets/f)
shutil.copyfile(src/cpp/'studio_media.cpp',dest/cpp/'studio_media.cpp')

def edit(p,old,new):
    f=dest/p
    s=f.read_text(encoding='utf8')
    if s.count(old)!=1:
        raise ValueError((p,old))
    f.write_text(s.replace(old,new), encoding='utf8',newline='\n')

edit(cpp/'studio_media.cpp','/files/igs_studio/','/files/studio_stream60/')
edit(ets/'entryability/EntryAbility.ets','UIAbility, ConfigurationConstant','UIAbility, ConfigurationConstant, Want')
edit(ets/'entryability/EntryAbility.ets','onCreate(): void {',"""onCreate(want: Want): void {
    AppStorage.setOrCreate<string>('imRecipe', String(want.parameters?.['im'] ?? ''))""")
edit(ets/'services/StudioStore.ets','/igs_studio','/studio_stream60')
edit(ets/'services/StudioStore.ets','  frontMs: number = 0','  reviewMs: number = 0\n  frontMs: number = 0')
engine=ets/'services/StudioEngine.ets'
edit(engine,"import native from 'libentry.so'", """import native from 'libentry.so'
import displaySync from '@ohos.graphics.displaySync'""")
edit(engine,'  const model = live?.model ?? store.create(true)','  const model = live?.model ?? onlineItem ?? store.create(true)')
edit(engine,'    model.recipe = live?.schedule ?? recipe(mode, posed - tapped, adaptiveFine, portraitFine, preferSpeed, detailFine, ultraFine, angularBudget)',"""    model.reviewMs = tapped - (AppStorage.get<number>('captureStop') ?? tapped)
    model.recipe = onlineSpec""")
edit(engine,'await (live?.job ?? native.runInstantGS(work, out, model.recipe))','await (live?.job ?? inFlight ?? native.runInstantGS(work, out, model.recipe))')
with (dest/engine).open('a',encoding='utf8',newline='\n') as out:
    out.write('\n'+Path(__file__).with_name('Replay.ets').read_text(encoding='utf8'))

page=ets/'pages/Index.ets'
edit(page,'forgetPreview, preset, reconstruct','forgetPreview, preset, reconstruct, playCapture, controller')
edit(page,'  aboutToAppear(): void {','  @State tickNo: number = 0\n  aboutToAppear(): void {')
edit(page,'      this.refresh(false)\n      if (this.clips.length',"""      this.refresh(false)
      const spec = AppStorage.get<string>('imRecipe') ?? ''
      if (spec && this.clips.length > 0) {
        const input = this.clips.find((clip: StudioItem) => clip.id === 't1798649000' + spec.substring(spec.length-3))
        if (!input) { throw new Error('Unexpected input') }
        this.take = input
        this.mode = 2
        setTimeout(async () => {
          try {
            const preview = spec.includes('_SIGHT')
            try {
              if (preview) {
                this.page = 'camera'
                this.screen(true)
                for (let k = 0; k < 40 && !this.ready; k++) {
                  await new Promise<void>((resolve) => setTimeout(resolve, 100))
                }
                if (!this.ready) { throw new Error('Camera preview unavailable') }
                await new Promise<void>((resolve) => setTimeout(resolve, 850))
              }
              native.warmBalanced(true)
              await playCapture(this.store, this.take, spec, (i: number) => { this.tickNo = i })
            } finally {
              this.tickNo = 0
              if (preview) {
                this.leaving = true
                await this.closePreview()
                this.page = 'home'
                this.screen(false)
              }
            }
            this.take = await prepareClip(this.store, this.take)
            this.run(controller)
          } catch (e) {
            native.cancelReconstruct()
            this.message = 'replay ' + String(e)
          }
        }, 600)
      }
      if (this.clips.length""")
edit(page,'      if (this.editing) { this.nameDialog() }',"""      if (this.tickNo > 0 && this.page !== 'camera') {
        Column() {
          Text('采集回放 ' + this.tickNo).fontSize(18).fontColor(primary)
          Progress({ value: this.tickNo % 300, total: 300 }).width('90%')
        }.width('100%').height('100%').justifyContent(FlexAlign.Center).backgroundColor(bg)
      }
      if (this.editing) { this.nameDialog() }""")
edit(page,'.enabled(!this.busy && (this.tracking || this.record))','.enabled(false)')
cap=cpp/'runtime/gs_ar_capture.cpp'
if 'int slow50' not in (dest/cap).read_text(encoding='utf8'):
    edit(cap,'    int previewFramesRendered = 0;',"""    int previewFramesRendered = 0;
    int slow50=0, slow67=0, slow100=0;
    double lastDraw=0;""")
    edit(cap,'                ++g_arCap.previewFramesRendered;',"""                if(g_arCap.previewFramesRendered>0) {
                    const double gap=lastNewFrameMonoMs-g_arCap.lastDraw;
                    g_arCap.slow50+=gap>50.;
                    g_arCap.slow67+=gap>67.;
                    g_arCap.slow100+=gap>100.;
                }
                g_arCap.lastDraw=lastNewFrameMonoMs;
                ++g_arCap.previewFramesRendered;""")
    edit(cap,r'       << ",\"previewFramesRendered\":" << g_arCap.previewFramesRendered',
         r'''       << ",\"previewFramesRendered\":" << g_arCap.previewFramesRendered
       << ",\"slow50\":" << g_arCap.slow50
       << ",\"slow67\":" << g_arCap.slow67
       << ",\"slow100\":" << g_arCap.slow100''')

# Replace only the camera's in-memory saver queue in this scratch build.
# The same snapshot helper sorts the prefix and links the arrived RGBs.
snapshot=cpp/'runtime/rolling_capture.inl'
code=(src/snapshot).read_text(encoding='utf8')
start=code.index('    {\n        std::lock_guard')
end=code.index('    std::sort',start)
(dest/snapshot).write_text(code[:start]+'''    if(path.find("/files/studio_stream60/")==std::string::npos)return false;
    clip=path.substr(0,path.size()-8)+"/ingest";
    if(!ReadArFramesMeta(clip+"/ar_frames_meta.bin",frames) || frames.size()!=size_t(count))return false;
'''+code[end:],encoding='utf8',newline='\n')

front=cpp/'runtime/gs_frontend.cpp'
shutil.copyfile(src/front,dest/front)
edit(front,'if(rolling && !SnapshotRollingClip(cfg.workDir,cfg.numPoseKfs))',
     'if(rolling && ::access((cfg.workDir+"/useSession").c_str(),F_OK)==0 && !SnapshotRollingClip(cfg.workDir,cfg.numPoseKfs))')
