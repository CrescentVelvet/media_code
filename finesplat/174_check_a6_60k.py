#!/usr/bin/env python3
"""CPU regressions: production A6 metadata + pinned Python tree, local 2Xplat, no Slurm/CUDA."""
import argparse
from collections import Counter
import copy
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf
import torch

HERE = Path(__file__).resolve().parent
long = importlib.import_module("173_a6_60k")
old = importlib.import_module("159d_check_a6_recovery")
suite = importlib.import_module("159_check_a6")
reject = old.reject


def check_sampling(out, cfg):
    sampler = importlib.import_module("a6_step_sampler").A6StepSampler
    ds = SimpleNamespace(data_path=Path(cfg.data.data_path).read_text().splitlines())
    assert len(ds.data_path) == 23534
    plan = sampler(ds, cfg, world_size=8, rank=0)
    assert len(plan) == 60000
    totals, cats = Counter(), Counter()
    seen = {}
    wild = {i: k for k, ids in plan.wild_categories.items() for i in ids}
    for r in plan.iter_records():
        step, rank = r["global_step"], r["rank"]
        totals[r["source"]] += 1
        if r["source"] == "wildrgbd":
            cats[wild[r["scene_idx"]]] += 1
        if step in (4103, 5000, 19999, 20000, 59999):
            assert (step, rank) not in seen
            seen[step, rank] = (r["scene_idx"], 0, r["sample_seed"])
    assert totals == dict(hypersim=72000, ue=96000, gobjaverse=48000, blendedmvs=24000,
                          wildrgbd=24000, scannetpp=48000, dl3dv=168000)
    assert cats == dict(cake=8000, cellphone=8000, razor=8000)
    assert seen[4103, 0] == (667, 0, 1058628746)
    for rank in range(8):
        it = iter(sampler(ds, cfg, world_size=8, rank=rank, start_step=5000, stop_steps=5001))
        assert list(it) == [[seen[5000, rank]]]
    for step in (20000, 59999):
        assert next(iter(sampler(ds, cfg, world_size=8, rank=7, start_step=step))) == [seen[step, 7]]
    print("PASS 480000 slots, eight rank resume, 20K boundary and last slot", totals, cats)


def toy(tu):
    # Match the full file's 229 keys and two LR groups with scalar CPU parameters.
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(1)) for _ in range(229)])
    ema = copy.deepcopy(model)
    params = list(model.parameters())
    opt = torch.optim.AdamW([{"params": params[:100]}, {"params": params[100:]}], lr=1.5e-6)
    scheduler = tu.create_lr_scheduler(opt, 60000, 500, scheduler_type="cosine")
    return model, ema, opt, scheduler


def check_states(out, rt, cfg, fp):
    from src.utils import training_utils as tu
    folder = str(out / "ckpt_60k")
    model, ema, opt, sch = toy(tu)
    opt, sch, step, pstep, loaded = tu.auto_resume_job(folder, model, opt, sch, True, ema=ema)
    assert (step, pstep, loaded, len(opt.state)) == (0, 0, False, 0)
    rt.validate_restart(cfg, model, ema, opt, sch, 0, 0)
    reject(long.validate_mode, "resume", [])
    reject(long.validate_mode, "start", [2000])
    plan = long.save_steps(rt)
    assert plan == sorted(set(range(2000, 60001, 2000)) | {5000, 15000})
    assert set(long.GATES) <= set(plan)
    # Only scheduler epochs are advanced. No network forward or training.
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    sch.step(500)
    assert sch.get_last_lr() == [1.5e-6] * 2
    for step in plan:
        sch.step(step)
        tu.save_checkpoint(model, ema, opt, sch, step, step, folder)
        file = long.checkpoint(out, step)
        long.verify_checkpoint(rt, file, step, fp)
        if step in (5000, 20000, 58000):
            resume = copy.deepcopy(cfg)
            resume.training.reset_training_state = False
            resume.training.resume_ckpt = folder
            m, e, o, s = toy(tu)
            o, s, a, b, loaded = tu.auto_resume_job(folder, m, o, s, False, ema=e)
            assert loaded and a == b == step and o.state and s.get_last_lr() == sch.get_last_lr()
            assert torch.equal(e[0], ema[0]) and torch.equal(m[0], model[0])
            rt.validate_restart(resume, m, e, o, s, a, b)
            s.step()
            assert s.get_last_lr()[0] == 1.5e-6 * sch.lr_lambdas[0](step + 1)
    assert long.inventory(rt, out) == plan and sch.get_last_lr() == [0., 0.]
    bad = out / "ckpt_60k/foreign.pt"
    bad.touch()
    reject(long.inventory, rt, out)
    bad.unlink()
    file = long.checkpoint(out, 5000)
    ck = torch.load(file, map_location="cpu", weights_only=True)
    for target, key, wrong in ((ck["a6"]["fingerprint"], "recipe_sha256", long.OLD),
                               (ck["lr_scheduler"], "_last_lr", [1.31e-6] * 2),
                               (ck["a6"], "world_size", 4), (ck, "param_update_step", 4999),
                               (ck["optimizer"], "state", {}), (ck, "ema", {})):
        with patch.dict(target, {key: wrong}):
            torch.save(ck, file)
            reject(long.verify_checkpoint, rt, file, 5000, fp)
    torch.save(ck, file)
    print("PASS real checkpoint I/O, warm start, cosine, restores and corruptions")


def check_shell(root):
    # No real sbatch or torchrun. Feed the actual worker its Slurm positional arguments.
    sh = HERE.parent / "dubai_h100/36_e6_2_a6_60k.sh"
    trace = root / "trace"
    worker = root / "worker"
    env = dict(os.environ, E6_2_PY=str(root / "python"), A6_LONG_OUT=str(worker),
               PATH=str(root) + ":" + os.environ["PATH"], A6_INIT="/init", A6_LONG_SOURCE="/source",
               A6_LONG_UE="/ue", A6_LONG_A2="/a2", TRACE=str(trace), SLURM_JOB_ID="123")
    for name in ("python", "sbatch"):
        f = root / name
        f.write_text('#!/bin/bash\necho "$0 $*" >> "$TRACE"\n')
        f.chmod(0o755)

    def call(*args, rc=0, restart=0):
        trace.write_text("")
        r = subprocess.run(["bash", str(sh), *args], env=dict(env, SLURM_RESTART_COUNT=str(restart)),
                           text=True, capture_output=True)
        assert r.returncode == rc, (args, r.stderr, r.stdout)
        return trace.read_text()

    assert " prepare " in call("prepare") and "sbatch" not in trace.read_text()
    assert not call("start", rc=1)
    (worker / "prepare").mkdir()
    (worker / "prepare/check.json").write_text("{}")
    (worker / "ready.json").write_text("{}")
    (worker / "ckpt_60k").mkdir()
    assert "gpu:h100:8" in call("start")
    assert not call("resume", rc=1)
    assert " start " in call("worker", "start")
    assert " requeue " in call("worker", "start", restart=1)
    long.checkpoint(worker, 5000).write_bytes(b"fixture")
    assert not call("start", rc=1)
    assert "worker resume" in call("resume")
    assert " resume " in call("worker", "resume", restart=2)
    assert "gpu:h100:1" in call("eval", "5000", "hs")
    assert not call("eval", "10000", "hs", rc=1)
    assert not call("eval", "5000", "test", rc=1)
    (worker / "launcher/173_a6_60k.py").write_text("# changed")
    assert not call("worker", "resume", rc=1)
    print("PASS shell preparation, fresh/requeue/resume, eval and snapshot tamper")


def check_entry(root, meta):
    source, out = root / "source", root / "long"
    snap = source / "snapshot"
    archived = root / "b9974f00"
    for path in (snap, archived, out):
        path.mkdir(parents=True)
    old.archived_snapshot(archived)
    prep = importlib.import_module("169_prepare_a6_recovery")
    assert prep.build_snapshot(archived, snap) == long.CODE
    shutil.copyfile(HERE / "169_prepare_a6_recovery.py", source / "169_prepare_a6_recovery.py")
    for name in ("a6_manifest.json", "a6_train_list.txt", "a6_calibration.json"):
        shutil.copyfile(meta / name, snap / name)
    shutil.copyfile(meta / "a6_run.yaml", source / "a6_run.yaml")
    (source / "A6_DONE").touch()
    (snap / "hs_masks.json").write_text("{}")
    ue = source / "ue.json"
    ue.write_text("{}")
    init = root / "init.pt"
    init.write_bytes(b"fixture")
    # Local upstream + real VGG. Only external H100 resources use substitutes.
    for module in ("a6_runtime", "158_patch_a6_repo", "a6_step_sampler", "a6_data"):
        sys.modules.pop(module, None)
    sys.path.insert(0, str(snap))
    patcher = importlib.import_module("158_patch_a6_repo")
    patcher.prepare_isolated_copy(suite._src_repo(), source / "repo_2x", require_vgg=True,
                                   vgg_source=suite._vgg_source())
    patcher.patch(source / "repo_2x")
    rt = importlib.import_module("a6_runtime")
    repo_hash = rt.run_repo_hash(source / "repo_2x")
    sys.path.remove(str(snap))
    for module in ("a6_runtime", "158_patch_a6_repo", "a6_step_sampler", "a6_data"):
        sys.modules.pop(module, None)
    with patch.dict(long.PINS, {"snapshot/hs_masks.json": rt._sha256(ue)}), patch.multiple(
            long, REPO=repo_hash, INIT=rt._sha256(init), UE=rt._sha256(ue)):
        long.stage(out, source, ue)
        rt = long.frozen(out)
        assert not os.path.samefile(snap / "a6_data.py", out / "snapshot/a6_data.py")
        parent = OmegaConf.load(out / "reference/a6_run.yaml")
        cfg = long.derive(rt, parent, out, init, root, False)
        assert cfg.training.train_steps == cfg.training.stop_steps == 60000
        assert cfg.training.reset_training_state and not cfg.training.resume_ckpt
        assert cfg.training.a6_init_ckpt == cfg.model.mvp_weights_path == str(init)
        assert cfg.training.checkpoint_every == 2000 and cfg.training.warmup == 500
        for key in ("lr", "warmup", "a6_coverage_weight", "a6_novel_weight", "train_steps"):
            changed = copy.deepcopy(parent)
            changed.training[key] *= 2
            reject(long.derive, rt, changed, out, init, root, False)
        check_sampling(out, cfg)
        fp = rt.configure(cfg, 8, 0, out / "snapshot", out / "repo_2x")
        assert fp["code_sha256"] == long.CODE and fp["recipe_sha256"] == long.NEW
        for step in long.GATES:
            for group in ("hs", "misc", "scan"):
                cmd = long.eval_args(out, cfg, root, step, group, "e8", "a2")
                assert "--strict" in cmd and cmd[cmd.index("--split")+1] == "dev"
                assert cmd[cmd.index("--ckpt")+1].startswith("A5_60K=") and cmd.count("--ckpt") == 4
                assert str(long.checkpoint(out, step)) in " ".join(cmd)
        reject(long.eval_args, out, cfg, root, 15000, "hs", "e8", "a2")
        reject(long.eval_args, out, cfg, root, 5000, "test", "e8", "a2")
        # Stop at the subprocess boundary. External H100 data and init checks run in prepare.
        builder = importlib.import_module("13b_build_run_yaml")
        data = importlib.import_module("157_prepare_a6_data")
        audit = {"code_sha256": long.CODE, "recipe_sha256": long.OLD}
        with patch.object(builder, "validate_a6_calibration", return_value=audit) as validation, \
                patch.object(data, "verify"), patch.object(long, "preflight", return_value={}):
            long.execute(out, out / "prepare", init, "prepare")
            with patch.object(subprocess, "run") as launch:
                # A mocked torchrun exiting 0 without any checkpoints must still fail.
                reject(long.execute, out, out / "first", init, "start")
                launch.assert_called_once()
                cmd = launch.call_args.args[0]
                assert "--nproc_per_node=8" in cmd and cmd[-1] == str(out / "first/a6_run.yaml")
                assert OmegaConf.load(cmd[-1]).training.reset_training_state
                assert not (out / "A6_LONG_DONE").exists()
            check_states(out, rt, cfg, fp)
            reject(long.execute, out, out / "again", init, "start")
            with patch.object(long, "run_train") as launch:
                long.execute(out, out / "finish", init, "resume")
                launch.assert_not_called()
            assert (out / "A6_LONG_DONE").is_file()
            assert validation.call_args.args[3] == str(out / "reference/a6_run.yaml")
            assert not OmegaConf.load(out / "finish/a6_run.yaml").training.reset_training_state
        for name in ("a6_train_list.txt", "a6_manifest.json", "a6_calibration.json", "a6_data.py"):
            path = out / "snapshot" / name
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            reject(long.frozen, out)
            path.write_bytes(original)
        print("PASS isolated 4104 tree, real recipe and file pins, terminal recovery, 21 eval commands")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path, help="5K YAML, ordered list, manifest and calibration")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="a6_long_") as tmp:
        check_shell(Path(tmp))
        check_entry(Path(tmp), args.metadata.resolve())
