"""Add deterministic camera drags and EGL swap counters only in the isolated phone harness."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("src", type=Path)
parser.add_argument("dest", type=Path)
parser.add_argument("--shipping-curve", action="store_true",
                    help="Measure the viewer without overriding the native refinement schedule")
args = parser.parse_args()
src, dest = args.src.resolve(), args.dest.resolve()
root = Path("entry/src/main")
cpp = root / "cpp/runtime"
ets = root / "ets"
if (src == dest or (dest / ".git").exists() or
        "studio_stream60" not in (dest / ets / "services/StudioStore.ets").read_text(encoding="utf8")):
    raise ValueError("Use after instrument_replay.py in an isolated checkout")
renderer = dest / cpp / "gs_renderer.cpp"
shutil.copyfile(src / cpp / renderer.name, renderer)
if "studioLoadTicket" not in renderer.read_text(encoding="utf8"):
    subprocess.run(["git", "apply", "--directory=entry/src/main/cpp/runtime", "-p5",
                    str(src / "refine_viewer.patch")], cwd=dest, check=True)


def edit(file, *changes):
    source = file.read_text(encoding="utf8")
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(old)
        source = source.replace(old, new)
    file.write_text(source, encoding="utf8", newline="\n")


# Record the actual first-view source independently of the recipe.
if "ConsumeStudioView(" in renderer.read_text(encoding="utf8"):
    edit(dest / ets / "services/StudioStore.ets",
         ("  loadMs: number = 0", "  directView: boolean = false\n  loadMs: number = 0"))
    edit(dest / ets / "services/StudioEngine.ets",
         ("export interface ViewReply extends Reply {",
          "export interface ViewReply extends Reply {\n  directView?: boolean"))
    edit(dest / ets / "pages/Index.ets",
         ("      this.loadTimeMs = result.loadMs || Date.now() - start",
          "      this.scene.directView = result.directView ?? false\n      this.loadTimeMs = result.loadMs || Date.now() - start"))

edit(renderer,
     ("    std::string studioSceneDir;", """    std::atomic<int> probe{0}, swaps{0}, slow50{0}, slow67{0}, slow100{0};
    std::string studioSceneDir;"""),
     ("        g_viewer.simTouchActive = active;", """        g_viewer.simTouchActive = active;
        g_viewer.probe.fetch_add(1);"""),
     ("            studioFrameGeom = 0;", """            static int previous = 0;
            static double last = 0;
            const int sample = g_viewer.probe.load();
            if ((sample & 1) && presented && err == GL_NO_ERROR && studioFrameGeom) {
                const double t = NowMs();
                if (previous == sample) {
                    if (t-last > 50) ++g_viewer.slow50;
                    if (t-last > 67) ++g_viewer.slow67;
                    if (t-last > 100) ++g_viewer.slow100;
                }
                ++g_viewer.swaps;
                previous = sample;
                last = t;
            }
            studioFrameGeom = 0;"""),
     ("    bool studioMoving = false;", """    float pitchProbe = 0, yawProbe = 0;
    bool studioMoving = false;"""),
     ("        studioMoving = g_viewer.touch.active", """        pitchProbe = g_viewer.cam.pitch;
        yawProbe = g_viewer.cam.yaw;
        studioMoving = g_viewer.touch.active"""),
     (r'       << "\"interacting\":"', r'''       << "\"swaps\":" << g_viewer.swaps.load() << ","
       << "\"slow50\":" << g_viewer.slow50.load() << ","
       << "\"slow67\":" << g_viewer.slow67.load() << ","
       << "\"slow100\":" << g_viewer.slow100.load() << ","
       << "\"yaw\":" << yawProbe << ",\"pitch\":" << pitchProbe << ","
       << "\"interacting\":"'''))

edit(dest / ets / "services/StudioEngine.ets",
     ("  interacting: boolean", """  interacting: boolean
  swaps: number
  slow50: number
  slow67: number
  slow100: number
  yaw: number
  pitch: number"""))

edit(dest / ets / "pages/Index.ets",
     ("StudioItem, StudioStore, present,", "StudioItem, StudioStore, present, put,"),
     ("  private async releaseTraining", """  private trialStart: number = 0
  private samples: string[] = []
  private marks: string[] = []

  private async dragTest(folder: string): Promise<void> {
    const result: number[][] = []
    for (let k = 0; k < 2; k++) {
      const target = this.trialStart + (k === 0 ? 775 : 3520)
      while (Date.now() < target) {
        await new Promise<void>((resolve) => setTimeout(resolve, 10))
      }
      const start = Date.now()
      const before = JSON.parse(native.viewerGetStats()) as DrawStatus
      native.viewerSetTestTouch(true)
      let count = 0
      while (Date.now() - start < 1150) {
        native.viewerStepCamera(0.008 * (count % 36 < 18 ? 1 : -1), 0.0007, 1)
        count++
        await new Promise<void>((resolve) => setTimeout(resolve, 16))
      }
      native.viewerSetTestTouch(false)
      const end = Date.now()
      const now = JSON.parse(native.viewerGetStats()) as DrawStatus
      result.push([start, end, count, now.swaps - before.swaps, now.slow50 - before.slow50,
        now.slow67 - before.slow67, now.slow100 - before.slow100, now.shDegree])
    }
    put(folder + '/motion.json', JSON.stringify(result))
  }

  private async releaseTraining"""),
     ("              if (this.scene.recipe?.includes('_VIEWMORE'))", """              this.trialStart = Date.now()
              if (this.scene.recipe?.includes('_MOTION')) { this.dragTest(folder) }
              if (this.scene.recipe?.includes('_VIEWMORE'))"""),
     ("        const update = JSON.parse", """        const t = Date.now()
        const update = JSON.parse"""),
     ("        check(update, '续训中断')", """        this.samples.push(JSON.stringify([t, Date.now(), update.steps, update.a, update.b, update.gpuMs]))
        check(update, '续训中断')"""),
     ("          const next = JSON.parse(await native.viewerLoadScene", """          const before = JSON.parse(native.viewerGetStats()) as DrawStatus
          const next = JSON.parse(await native.viewerLoadScene"""),
     ("          this.scene.refined = i", """          const after = JSON.parse(native.viewerGetStats()) as DrawStatus
          this.marks.push(JSON.stringify([i, update.points, update.gpuMs, after.firstSwapMs, after.shDegree,
            before.yaw, before.pitch, after.yaw, after.pitch, next.loadMs, after.geometry]))
          this.scene.refined = i"""),
     ("    } catch (error) {\n      if (this.ticket === seq) { this.refineNote", """      put(folder + '/refine.json', '[' + this.trialStart + ',[' + this.samples.join(',') + '],[' + this.marks.join(',') + ']]')
    } catch (error) {
      put(folder + '/refine.json', JSON.stringify([(error as Error).message, String(this.samples.length)]))
      if (this.ticket === seq) { this.refineNote"""))

if args.shipping_curve:
    sys.exit(0)

# The old and new learning-rate curves run in one signed test binary.
# No experiment switch is added to the shipping trainer.
trainer = dest / cpp / "vk_igs/igs_refine.inl"
native = dest / cpp / "instantgs_mobile.cpp"
curves = ("1.2f-.75f*float(done+1)/80", ".45f-.15f*float(done+1)/80")
current = next(x for x in curves if "d.decay=" + x in trainer.read_text(encoding="utf8"))
edit(trainer,
     ("    uint32_t base=0,done=0,limit=0;", "    bool soft=false, finalOnly=false;\n    uint32_t base=0,done=0,limit=0;"),
     ("if(base==600 && done<80)", "if(finalOnly && base==600 && done<80)"),
     ("d.decay=" + current + ";", f"d.decay=soft?{curves[1]}:{curves[0]};"))
edit(native, ("        session->base=pairSteps;", """        session->base=pairSteps;
        session->finalOnly=j.name.find("_ONLY80")!=std::string::npos;
        session->soft=j.name.find("_SOFT")!=std::string::npos;"""))
