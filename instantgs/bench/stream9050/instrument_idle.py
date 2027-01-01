"""Log per-view errors and pruning counts only in the isolated idle replay."""
from pathlib import Path
import sys


def patch(path, changes):
    text = path.read_text(encoding="utf-8")
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"{path}: missing or ambiguous {old}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8", newline="\n")


def instrument(project):
    main = project.resolve() / "entry/src/main"
    ets = main / "ets"
    page = ets / "pages/Index.ets"
    if (project / ".git").exists() or "studio_stream60" not in (ets / "services/StudioStore.ets").read_text(encoding="utf-8"):
        raise ValueError("Expected an isolated replay build")
    patch(page, [
        ("  gpuMs: number", "  gpuMs: number\n  trace: number[]"),
        ("update.a, update.b, update.gpuMs]", "update.a, update.b, update.gpuMs, ...update.trace]"),
    ])
    trainer = main / "cpp/runtime/vk_igs/igs_refine.inl"
    if 'cover.publish' in trainer.read_text(encoding="utf-8"):
        patch(trainer, [
            ("    IdleCoverage cover;", "    IdleCoverage cover;\n    unsigned boosted=0, protectedRows=0, damped=0;"),
            ("        if(cover.feedback && done<endStep) {", """        boosted=protectedRows=damped=0;
        for(size_t i=0;i<state.size();++i) {
            const float a=state[i].colorAlpha[3], b=model.gs[i].alpha;
            boosted+=b>a;
            protectedRows+=a<.045f && b>=.04f;
            damped+=b<a && a>=.045f;
        }
        if(cover.feedback && done<endStep) {"""),
            ("        ++done;", "        boosted=protectedRows=damped=0;\n        ++done;"),
        ])
    patch(trainer, [
        ("    uint32_t endStep=80;", "    uint32_t pruned=0;\n    uint32_t endStep=80;"),
        ("        gpuMs+=moved.gpuMs;", "        gpuMs+=moved.gpuMs;\n        pruned=moved.pruned;"),
        ("        ++done;", "        pruned=0;\n        ++done;"),
        (r'''<<d.viewB<<'}';''',r'''<<d.viewB
              <<",\"trace\":["<<mse.at(0)<<','<<mse.at(1)<<','<<d.decay<<','<<d.rateOverride<<','<<pruned<<"]}";'''),
    ])

    if 'cover.publish' in trainer.read_text(encoding="utf-8"):
        patch(trainer, [('<<pruned<<', "<<pruned<<','<<boosted<<','<<protectedRows<<','<<damped<<")])

    if 'IdleLocal local;' in trainer.read_text(encoding="utf-8"):
        patch(trainer, [('<<damped<<', "<<damped<<','<<(done%80?0:local.protectedCount)<<")])

    if 'IdleDepth layers;' in trainer.read_text(encoding="utf-8"):
        patch(trainer, [('<<damped<<', "<<damped<<','<<(done%80?0:layers.removed)<<")])


if __name__ == "__main__":
    instrument(Path(sys.argv[1]))
