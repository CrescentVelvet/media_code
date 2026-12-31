#!/usr/bin/env python3
"""A6 60K independent run. Revalidate the actual 5K recipe before deriving a new schedule."""
import argparse
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from omegaconf import OmegaConf
import torch

TOTAL = 60_000
GATES = (5000, 10000, 20000, 30000, 40000, 50000, TOTAL)
OLD = "895b2345787fe92259af01a05821e3ca95fe498fb6d2adc475756c576231910d"
NEW = "60bcf5389fb9e34744fe4acb1d52595ce7df39ae2e939edab9f8fff2e0f0de3a"
INIT = "f7798377b23063b59f8b758edc30731080582ca37a8982479b8d8ab176606f48"
CODE = "6a7f383956cde76609788a013f45556b5ec0b8b8a563ea7b1d168e56e3becc55"
REPO = "93807f6215964c11911910b92fba41044bff55f3305bc3536dd1c7fd7e52af94"
# All reference files come from the completed 4104 recovery, including its validated YAML.
PINS = {
    "a6_run.yaml": "8ff4b65fcffb202e3c6e16cd4aeab5747bb42e21ec589c37758678c0ca2f8715",
    "169_prepare_a6_recovery.py": "7361fb8d8621b0950f518a650f235034f8baefdfb2aa688f527b5f8a08e6eb7d",
    "snapshot/a6_runtime.py": "1b8405309a6138ad153cee97fcff8f0f2f03bf3367e443d1dfde6e54782a92ba",
    "snapshot/a6_calibration.json": "17f8f7a41f8f2f137c70dc0c6f54a21c694019f70ead6eaf00bf962999929a15",
    "snapshot/a6_manifest.json": "4790e3b414a7da1372a222ac47db4d5da5ebe0d7d4fc525eaefa4ffe53f8064e",
    "snapshot/a6_train_list.txt": "c479de1894d076a1be334906907022067b2834aa517d59a68c1d79ff83d7f2f1",
    "snapshot/hs_masks.json": "73235faedd7e72bcd292a3c34f61d48e2e937d842e1a7d07feb9cc23fb4b7cef",
}
UE = "3e52311b35cb0baaaae6630889265786a33040551da4135178e22d70adb2aad9"
BASELINES = {"E8_50K": "41b77f734ae236252f93eb315cb4bf4f5233ce073ce1fd84e13925c7c0a47dac",
             "A2_60K": "05e1152e313c2ebdabf91d0cf4ee0a8f36ca647ad41fd23c64e9c1314d7954c6"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def pinned(path, digest):
    require(path.is_file() and not path.is_symlink(), f"missing or linked: {path}")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"SHA256 mismatch: {path}")


def frozen(out):
    for name, digest in PINS.items():
        pinned(out / "reference" / name if name == "a6_run.yaml" else out / name, digest)
    pinned(out / "ue_windows.json", UE)
    snap = out / "snapshot"
    sys.path[:0] = [str(snap), str(out / "repo_2x"), str(out)]
    rt = importlib.import_module("a6_runtime")
    require(Path(rt.__file__).resolve() == snap / "a6_runtime.py", "wrong a6_runtime")
    require(rt.recovery_tree(snap) == rt.RECOVERY_TREE and rt.code_hash(snap) == CODE,
            "expected the frozen, singular-inverse-safe A6 snapshot")
    return rt


def stage(out, source, ue):
    require(not out.is_relative_to(source) and not source.is_relative_to(out), "overlapping runs")
    require((source / "A6_DONE").is_file(), "not the completed 5K run")
    (out / "snapshot").mkdir()
    (out / "reference").mkdir()
    for file in (source / "snapshot").glob("*.py"):
        shutil.copyfile(file, out / "snapshot" / file.name)
    for name in PINS:
        dest = out / "reference" if name == "a6_run.yaml" else out
        shutil.copyfile(source / name, dest / name)
    shutil.copyfile(ue, out / "ue_windows.json")
    rt = frozen(out)
    repo = out / "repo_2x"
    patcher = importlib.import_module("158_patch_a6_repo")
    patcher.prepare_isolated_copy(source / "repo_2x", repo, require_vgg=True)
    patcher.patch(repo)
    require(rt.run_repo_hash(repo) == REPO, "isolated training source changed")
    (out / "ckpt_60k").mkdir()


def derive(rt, parent, out, init, logs, resume):
    require(rt.config_fingerprint(parent)["sha256"] == OLD, "wrong historical A6 recipe")
    cfg = copy.deepcopy(parent)
    cfg.model.mvp_weights_path = str(init)
    cfg.data.data_path = str(out / "snapshot/a6_train_list.txt")
    cfg.data.a6_manifest = str(out / "snapshot/a6_manifest.json")
    t = cfg.training
    t.train_steps = t.stop_steps = TOTAL
    t.checkpoint_dir = str(out / "ckpt_60k")
    t.reset_training_state = not resume
    t.resume_ckpt = t.checkpoint_dir if resume else ""
    t.api_key_path = str(out / "repo_2x/src/configs/api_keys.yaml")
    t.a6_init_ckpt = str(init)
    t.a6_code_dir = str(out / "snapshot")
    t.a6_calibration_file = str(out / "snapshot/a6_calibration.json")
    t.a6_log_dir = str(logs)
    expected = rt.effective_config(parent)
    expected["training.train_steps"] = TOTAL
    require(rt.effective_config(cfg) == expected and rt.config_fingerprint(cfg)["sha256"] == NEW,
            "only train_steps may change the calibrated recipe")
    return cfg


def save_steps(rt):
    return [s for s in range(1, TOTAL + 1) if rt.should_save(s, 2000, TOTAL)]


def checkpoint(out, step):
    return out / "ckpt_60k" / f"ckpt_{step:016d}.pt"


def inventory(rt, out):
    folder = out / "ckpt_60k"
    require(folder.is_dir() and not folder.is_symlink(), "invalid checkpoint directory")
    files = sorted(folder.glob("*.pt"))
    steps = save_steps(rt)[:len(files)]
    require(files == [checkpoint(out, s) for s in steps], "unexpected or missing checkpoints")
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in files),
            "empty or linked checkpoint")
    return steps


def verify_checkpoint(rt, path, step, fp):
    ck = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    sched, opt, meta = ck["lr_scheduler"], ck["optimizer"], ck["a6"]
    require(meta["format"] == rt.FORMAT and meta["world_size"] == 8 and
            meta["step"] == ck["fwdbwd_pass_step"] == ck["param_update_step"] == sched["last_epoch"] == step,
            f"step or topology mismatch at {step}")
    require(fp["recipe_sha256"] == NEW and not rt._diff_fp(meta["fingerprint"], fp),
            f"foreign checkpoint at {step}")
    require(opt["state"] and len(ck["model"]) == 229 and ck["model"].keys() == ck["ema"].keys()
            and all(v.shape == ck["ema"][k].shape for k, v in ck["model"].items()), "incomplete state")
    expected = 1.5e-6 * (1 + math.cos(math.pi * (step - 500) / (TOTAL - 500))) / 2
    require(sched["base_lrs"] == [1.5e-6] * 2 and len(sched["_last_lr"]) == len(opt["param_groups"]) == 2
            and all(math.isclose(x, expected, abs_tol=1e-16)
                    for x in sched["_last_lr"] + [g["lr"] for g in opt["param_groups"]]),
            f"wrong 60K cosine LR at {step}")


def check_run(rt, out, init, logs, resume):
    # Validate the unmodified historical 20K config, including its original recovery
    # provenance. It is read-only evidence and is never passed to torchrun.
    repo, snap = out / "repo_2x", out / "snapshot"
    require((repo / ".a6-isolated").is_file() and rt.run_repo_hash(repo) == REPO, "wrong run repo")
    pinned(init, INIT)
    parent = out / "reference/a6_run.yaml"
    cfg = derive(rt, OmegaConf.load(parent), out, init, logs, resume)
    path = logs / "a6_run.yaml"
    OmegaConf.save(cfg, path)
    require(OmegaConf.load(path) == cfg, "YAML roundtrip")
    manifest = json.loads(Path(cfg.data.a6_manifest).read_text())
    rows = Path(cfg.data.data_path).read_text().splitlines()
    importlib.import_module("157_prepare_a6_data").verify(manifest, rows)
    builder = importlib.import_module("13b_build_run_yaml")
    audit = builder.validate_a6_calibration(
        cfg.training.a6_calibration_file, str(init), cfg.data.a6_manifest, str(parent),
        str(snap), True, cfg.data.data_path, str(repo))
    require(audit["code_sha256"] == CODE and audit["recipe_sha256"] == OLD, "invalid parent")
    rt.check_recovery_code(snap, repo, rt.ORIGINAL_CODE, rt.ORIGINAL_CALIB)
    fp = rt.configure(cfg, 8, 0, snap, repo)
    require(fp["recipe_sha256"] == NEW and fp["init_ckpt_sha256"] == INIT, "wrong new run")
    if logs != out / "prepare":
        prepared = json.loads((out / "prepare/check.json").read_text())
        require(prepared["mode"] == "prepare" and prepared["start"] == 0
                and not rt._diff_fp(prepared["fingerprint"], fp), "prepared fingerprint changed")
    return cfg, fp, audit


def preflight(out, logs, cfg):
    snap, repo = out / "snapshot", out / "repo_2x"
    subprocess.run([sys.executable, str(snap / "160_eval_a6.py"), "--audit-region-masks",
                    "--manifest", cfg.data.a6_manifest, "--hs-mask-index", str(snap / "hs_masks.json"),
                    "--out", str(logs / "hs_audit")], check=True)
    from src.datasets.dynamic_dataset import DynamicInputDataset
    replay = importlib.import_module("169_prepare_a6_recovery").replay(DynamicInputDataset(cfg), cfg)
    model = importlib.import_module("13b_build_run_yaml").verify_a6_init_model(
        str(snap / "156_register_a6_model.py"), str(repo), str(logs / "a6_run.yaml"), cfg.training.a6_init_ckpt)
    return {"replay": replay, "model": model}


def eval_args(out, cfg, dest, step, group, e8, a2):
    domains = {"hs": "hypersim", "scan": "scannetpp", "misc": "ue,dl3dv,wildrgbd_original"}
    require(group in domains and step in GATES, "invalid evaluation request")
    snap = out / "snapshot"
    args = [sys.executable, str(snap / "160_eval_a6.py"), "--strict", "--split", "dev",
            "--domains", domains[group], "--cfg", str(dest / "a6_run.yaml"), "--repo", str(out / "repo_2x"),
            "--manifest", cfg.data.a6_manifest, "--ue-windows", str(out / "ue_windows.json"),
            "--hs-mask-index", str(snap / "hs_masks.json"), "--out", str(dest / "metrics")]
    for label, path in (("A5_60K", cfg.training.a6_init_ckpt),
                        (f"A6_long_{step//1000}K", checkpoint(out, step)), ("E8_50K", e8), ("A2_60K", a2)):
        args.extend(["--ckpt", f"{label}={path}"])
    return args


def run_train(out, logs):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=8",
           str(out / "snapshot/13_exp448_train.py"), "--repo", str(out / "repo_2x"),
           "--config", str(logs / "a6_run.yaml")]
    with (logs / "train.log").open("x") as stream:
        subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.STDOUT, cwd=out)


def validate_mode(mode, steps):
    if mode == "start":
        require(not steps, "fresh A6 60K requires an empty checkpoint directory")
    if mode == "resume":
        require(steps, "no A6 60K checkpoint to resume")


def execute(out, logs, init, mode, step=0, group="", e8=None, a2=None):
    rt = frozen(out)
    steps = inventory(rt, out)
    validate_mode(mode, steps)
    latest = steps[-1] if steps else 0
    logs.mkdir()
    cfg, fp, audit = check_run(rt, out, init, logs, bool(latest))
    report = dict(mode=mode, start=latest, gates=GATES, fingerprint=fp, calibration=audit)
    if mode == "eval":
        require(step in steps and step in GATES, "missing evaluation checkpoint")
        verify_checkpoint(rt, checkpoint(out, step), step, fp)
        for label, path in zip(("E8_50K", "A2_60K"), (e8, a2)):
            pinned(path, BASELINES[label])
        subprocess.run(eval_args(out, cfg, logs, step, group, e8, a2), check=True)
        summary = json.loads((logs / "metrics/summary.json").read_text())
        require(summary["status"] == "ok" and summary["metrics_weighted"] is False
                and summary["split"] == "dev", "incomplete dev evaluation")
        return
    if latest:
        verify_checkpoint(rt, checkpoint(out, latest), latest, fp)
    if mode == "prepare":
        require(not latest and logs == out / "prepare", "unexpected checkpoint or preparation directory")
        report.update(preflight(out, logs, cfg))
    (logs / "check.json").write_text(json.dumps(report, indent=2))
    print(f"✅ A6 60K {mode} start={latest} horizon={TOTAL} logs={logs}", flush=True)
    if mode == "prepare":
        return
    require(mode in ("start", "resume", "requeue"), "invalid launch mode")
    require(inventory(rt, out) == steps, "checkpoint set changed during verification")
    if latest < TOTAL:
        run_train(out, logs)
    require(inventory(rt, out) == save_steps(rt), "incomplete 60K checkpoint set")
    for gate in GATES:
        verify_checkpoint(rt, checkpoint(out, gate), gate, fp)
    (out / "A6_LONG_DONE").write_text(json.dumps({"step": TOTAL, "verified_steps": GATES}))
    print("✅ 60K training complete, development evaluation still required")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "start", "resume", "requeue", "eval"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--ue", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--group", choices=("hs", "scan", "misc"))
    parser.add_argument("--e8", type=Path)
    parser.add_argument("--a2", type=Path)
    a = parser.parse_args()
    out = a.out.resolve(strict=True)
    if a.mode == "prepare":
        init = a.init.resolve(strict=True)
        pinned(init, INIT)
        stage(out, a.source.resolve(strict=True), a.ue)
        execute(out, out / "prepare", init, a.mode)
        (out / "ready.json").write_text(json.dumps({"init": str(init), "root": str(out)}))
        return
    ready = json.loads((out / "ready.json").read_text())
    require(ready["root"] == str(out), "wrong output directory")
    job = os.environ["SLURM_JOB_ID"]
    attempt = int(os.environ.get("SLURM_RESTART_COUNT", "0"))
    require(job.isdigit() and attempt >= 0, "invalid job ID or restart")
    logs = out / f"{a.mode}_{job}_{attempt}"
    execute(out, logs, Path(ready["init"]), a.mode, a.step, a.group, a.e8, a.a2)


if __name__ == "__main__":
    main()
