#!/usr/bin/env python3
"""Regression for rank 0 step 4104. No training, no network and no checkpoint writes."""
import importlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf


def loader_test(snapshot=None):
    checks = importlib.import_module("159_check_a6")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        repo = checks._fresh_repo(root)
        # Historical recovery must also use the patcher from that snapshot.
        with patch.object(checks, "HERE", snapshot or checks.HERE):
            result = checks._run_patch(repo)
        assert result.returncode == 0, result.stderr
        if snapshot:
            for name in ("a6_data.py", "a6_runtime.py", "a6_step_sampler.py"):
                shutil.copyfile(snapshot / name, repo / name)
        fx = checks._make_loader_fixture(root)
        scene = Path(fx["paths"]["ue"][0])
        obj = json.loads(scene.read_text())
        # Same UE timeline length, sampled indices and RNG as the failed window.
        # Each pose is SE(3), but five opposite pairs cancel the forward vector.
        frames = []
        from PIL import Image
        for i in range(180):
            frame = obj["frames"][i % 25].copy()
            frame["file_path"] = f"frame_{i:03}.png"
            Image.new("RGB", (64, 64), (i, 20, 50)).save(scene.parent / frame["file_path"])
            frame["depth_path"] = f"frame_{i:03}.npy"
            np.save(scene.parent / frame["depth_path"], np.full((64, 64), 2 + i * .01, np.float32))
            w = np.eye(4)
            if i in (3, 15, 27, 39, 51):
                w[0, 0] = w[2, 2] = -1
            w[0, 3] = 0.01 * i
            frame["w2c"] = w.tolist()
            frames.append(frame)
        scene.write_text(json.dumps(dict(obj, frames=frames)))
        sys.path.insert(0, str(repo))
        for name in list(sys.modules):
            if name == "a6_data" or name == "src" or name.startswith("src."):
                del sys.modules[name]
        from src.datasets.dynamic_dataset import DynamicInputDataset
        import a6_data
        cfg = OmegaConf.load(Path(__file__).parent / "configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml")
        cfg.data.data_path = fx["train_list"]
        cfg.data.a6_manifest = fx["manifest"]
        ds = DynamicInputDataset(cfg)
        item = (ds.data_path.index(str(scene)), 0, 1058628746)
        np.random.seed(item[2])
        ds._a6_sample_seed = item[2]
        try:
            ds._getitem_fn(item[:2])
        except (torch.linalg.LinAlgError, ValueError) as exc:
            if snapshot:
                assert isinstance(exc, torch.linalg.LinAlgError)
            else:
                from a6_step_sampler import InvalidCameraWindow
                assert isinstance(exc, InvalidCameraWindow)
            tb = exc.__traceback__
            while tb.tb_next and "_avg" not in tb.tb_frame.f_locals:
                tb = tb.tb_next
            v = tb.tb_frame.f_locals
            assert v["input_frame_idx"] == list(range(3, 58, 6))
            assert torch.linalg.matrix_rank(v["_avg"]) == 2
            print("reproduced", exc)
        else:
            raise AssertionError("fixture did not reach the singular inverse")
        for workers in (0, 1):
            loader = torch.utils.data.DataLoader(ds, batch_size=None, sampler=[item], num_workers=workers)
            batch, = list(loader)
            assert batch["sample_seed"].item() == 249613869
            assert batch["scene_path"] == batch["planned_path"] == str(scene)
            assert batch["input_indices"].flatten().tolist() == [14,20,27,34,40,47,54,60,67,74]
            ti = batch["target_indices"].flatten().tolist()
            assert ti == batch["input_indices"].flatten().tolist() + [15, 16, 45, 63, 72]
            assert len(set(ti)) == 15
            retry, = json.loads(batch["retries"])
            assert retry["attempt"] == 1 and "singular" in retry["reason"]
        # Replay gate with a small fixture standing in for the 23,534-scene pool.
        prep = importlib.import_module("169_prepare_a6_recovery")
        class ReplayFixture:
            data_path = {667: str(scene)}

            def __getitem__(self, key):
                assert key == (667, 0, item[2])
                return batch

        with patch("a6_step_sampler.A6StepSampler", return_value=[[(667, 0, item[2])]]):
            if snapshot:
                assert prep.replay(ReplayFixture(), cfg)["target_indices"] == ti
            else:
                # A proactive rejection cannot stand in for the archived inverse failure.
                reject(prep.replay, ReplayFixture(), cfg)
            with patch.dict(batch, retries="[]"):
                reject(prep.replay, ReplayFixture(), cfg)
            with patch.dict(batch, target_indices=torch.tensor(ti[:-1] + [73])):
                reject(prep.replay, ReplayFixture(), cfg)
        if not snapshot:
            # A7 shares the check, but may only retry once in the same scene.
            ds.config.a7 = {"enabled": True}
            replay = a6_data.fetch(ds, item)
            assert replay["scene_path"] == replay["planned_path"] == str(scene)
            assert replay["input_indices"].flatten().tolist() == batch["input_indices"].flatten().tolist()
            assert len(json.loads(replay["retries"])) == 1
        def fail(_):
            torch.inverse(torch.zeros(4, 4))
        ds._getitem_fn = fail
        ds.config.a7 = {"enabled": True}
        try:
            a6_data.fetch(ds, item)
        except torch.linalg.LinAlgError:
            pass
        else:
            raise AssertionError("A7 behavior changed")
        del ds.config.a7
        before = np.random.get_state()
        try:
            a6_data.fetch(ds, item, attempts=2)
        except RuntimeError as exc:
            assert "A6 exhausted" in str(exc) and str(exc).count("singular") == 2
        else:
            raise AssertionError("exhaustion accepted")
        np.testing.assert_equal(before, np.random.get_state())
        for error in (RuntimeError("oom"), torch.linalg.LinAlgError("svd failed"), a6_data.MaskError("mask")):
            def broken(_):
                raise error
            ds._getitem_fn = broken
            try:
                a6_data.fetch(ds, item)
            except Exception as exc:
                assert exc is error
            else:
                raise AssertionError("unrelated error was hidden")
        print("OK singular retry, direct/worker replay, exhaustion, RNG, unrelated errors")


def archived_snapshot(old):
    root = Path(__file__).resolve().parents[1]
    def read(rel):
        return subprocess.check_output(["git", "show", "b9974f00:" + rel], cwd=root)
    script = read("dubai_h100/30_e6_2_a6.sh").decode()
    for name in re.search(r"SNAP_PY=\(([^)]+)\)", script).group(1).split():
        (old / (name + ".py")).write_bytes(read("finesplat/" + name + ".py"))
    (old / "a6_base.yaml").write_bytes(read("finesplat/configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml"))


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, RuntimeError, SystemExit):
        return
    raise AssertionError(f"accepted invalid input: {fn}")


def calibration_test(snap, code):
    checks = importlib.import_module("159_check_a6")
    builder = checks._load("_4104_builder", snap / "13b_build_run_yaml.py")
    rt = builder._load_a6_runtime(str(snap))

    def check(init, manifest, data_list, repo, cfg, payload, resign):
        for name in ("a6_data.py", "a6_step_sampler.py", "a6_runtime.py"):
            shutil.copyfile(snap / name, repo / name)
        f = init.parent / "legacy.json"
        run = init.parent / "resume.yaml"
        cfg = OmegaConf.create(OmegaConf.to_container(cfg))
        cfg.training.a6_code_dir = str(snap)
        cfg.training.reset_training_state = False
        cfg.training.resume_ckpt = str(init.parent)
        cfg.training.stop_steps = 5000
        OmegaConf.save(cfg, run)
        f.write_text(json.dumps(resign(dict(payload, code_sha256=rt.ORIGINAL_CODE))))
        args = tuple(map(str, (f, init, manifest, run, snap))) + (True, str(data_list), str(repo))
        reject(builder.validate_a6_calibration, *args)
        # Only substitute the tiny calibration fixture's digest, not code checks
        # or 13b's independent 32-window plan/gradient/recipe recomputation.
        with patch.object(rt, "ORIGINAL_CALIB", rt._sha256(f)), patch.object(
                builder, "_load_a6_runtime", return_value=rt):
            good = builder.validate_a6_calibration(*args)
            assert good["code_sha256"] == code and good["plan"]["replay_checked"] == 32
            assert good["plan"]["aggregate_recomputed"] and good["plan"]["suggested_recomputed"]
            cfg.training.reset_training_state = True
            OmegaConf.save(cfg, run)
            reject(builder.validate_a6_calibration, *args)
            cfg.training.reset_training_state = False
            cfg.training.lr *= 2
            OmegaConf.save(cfg, run)
            reject(builder.validate_a6_calibration, *args)
        print("OK calibration transition, 32-window replay, wrong artifact/reset/LR rejected")
    checks.test_calibration_validation_round2(check)


def worker_test():
    # Capture the CLI crossing each worker boundary. No torchrun or sbatch.
    sh = Path(__file__).resolve().parents[1] / "dubai_h100/30_e6_2_a6.sh"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "snapshot").mkdir()
        probe = out / "probe"
        probe.write_text("""#!/bin/bash
echo "$@" >> "$A6_OUT/trace"
case "$1" in
  */158_patch_a6_repo.py) mkdir -p "$A6_OUT/repo_2x" && touch "$A6_OUT/repo_2x/.a6-isolated" ;;
  */13b_build_run_yaml.py|*/160_eval_a6.py|-) exit 0 ;;
  */169_prepare_a6_recovery.py) exit "$PROBE_RC" ;;
  *) exit 88 ;;
esac
""")
        probe.chmod(0o700)
        env = dict(os.environ, A6_OUT=tmp, A6_OUT_MODE="recover4k", A6_SRC_REPO=tmp,
                   E6_2_PY=str(probe), A6_INIT="init", A6_MANIFEST="manifest", A6_DATA_LIST="list",
                   A6_CKPT_DIR=str(out / "ckpt_short"), A6_STOP_STEPS="5000", A6_NPROC_JOB="8",
                   A6_BATCH_PER_GPU="1", A6_INPUT_W="1000.0", A6_TARGET_DEPTH_W="2",
                   A6_COVERAGE_W="3", A6_CHAMFER_W="4", A6_CALIB_FILE="locked",
                   SLURM_RESTART_COUNT="0", A6_WORKER_STOP_AFTER="")
        for check_only, probe_rc, expected in (("1", "0", 0), ("0", "1", 1)):
            (out / "trace").write_text("")
            r = subprocess.run(["bash", str(sh), "worker"], timeout=20, capture_output=True,
                               env=dict(env, A6_RECOVERY_CHECK_ONLY=check_only, PROBE_RC=probe_rc))
            trace = (out / "trace").read_text()
            assert r.returncode == expected and "torch.distributed" not in trace, (r, trace)
            assert all(t in trace for t in ("--resume 1", "--stop-steps 5000", "--train-steps 20000",
                       "--a6-require-calibration", "--a6-input-distance-w 1000.0", "--audit-region-masks",
                       "169_prepare_a6_recovery.py", "--verify-yaml")), trace
        print("OK worker check-only success and blocked replay never start training")


def compatibility_test():
    import a6_runtime as rt
    prep = importlib.import_module("169_prepare_a6_recovery")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        old, snap, repo = [root / name for name in ("old", "snapshot", "repo")]
        for path in (old, snap, repo):
            path.mkdir()
        archived_snapshot(old)
        code = prep.build_snapshot(old, snap)
        changes = sorted(p.name for p in old.glob("*.py") if p.read_bytes() != (snap / p.name).read_bytes())
        assert changes == ["13b_build_run_yaml.py", "a6_data.py", "a6_runtime.py"]
        assert rt.code_hash(old) == rt.ORIGINAL_CODE != code
        for name in ("a6_data.py", "a6_step_sampler.py", "a6_runtime.py"):
            shutil.copyfile(snap / name, repo / name)
        args = (snap, repo, rt.ORIGINAL_CODE, rt.ORIGINAL_CALIB)
        rt.check_recovery_code(*args)
        reject(rt.check_recovery_code, snap, repo, code, rt.ORIGINAL_CALIB)
        reject(rt.check_recovery_code, snap, repo, rt.ORIGINAL_CODE, "0"*64)
        for file in (snap / "a6_data.py", snap / "159_check_a6.py", snap / "23_prepare_dl3dv.py",
                     repo / "a6_runtime.py", repo / "a6_data.py", repo / "a6_step_sampler.py"):
            original = file.read_bytes()
            file.write_bytes(original + b"\n")
            reject(rt.check_recovery_code, *args)
            file.write_bytes(original)
        # Test the actual restart hook with tiny substitute checkpoint bytes.
        # The worker verifies the production SHA and all tensors' state metadata separately.
        ck = root / prep.CKPT
        ck.write_bytes(b"4K fixture")
        saved = {k: k for k in rt._FP_COMPARE}
        saved.update(code_sha256=rt.ORIGINAL_CODE, calibration_sha256=rt.ORIGINAL_CALIB)
        cur = dict(saved, code_sha256=code, paths={"code_dir": str(snap), "run_repo": str(repo)})
        meta = dict(format=rt.FORMAT, step=4000, world_size=8, fingerprint=saved)
        model = SimpleNamespace(_a6_resume=dict(meta=meta, ema_restored=True, path=str(ck)))
        cfg = OmegaConf.create({"training": dict(reset_training_state=False, stop_steps=5000, train_steps=20000)})
        opt = SimpleNamespace(state={1: 1})
        scheduler = SimpleNamespace(last_epoch=4000)
        def resume():
            return rt.validate_restart(cfg, model, None, opt, scheduler, 4000, 4000)
        with patch.dict(rt._CTX), patch.object(rt, "fingerprint", return_value=cur):
            rt.configure(cfg, world_size=8, rank=0, code_dir=snap, repo_dir=repo)
            reject(resume)  # real pin rejects substitute bytes
            with patch.object(rt, "ORIGINAL_4K", rt._sha256(ck)):
                assert resume()["recovery_4104"]["to"] == code
                for key in rt._FP_COMPARE:
                    with patch.dict(cur, {key: "bad"}):
                        reject(resume)
                for key, val in (("step", 3999), ("world_size", 4)):
                    with patch.dict(meta, {key: val}):
                        reject(resume)
                scheduler.last_epoch = 3999
                reject(resume)
                scheduler.last_epoch = 4000
                cfg.training.stop_steps = 20000
                reject(resume)
                cfg.training.stop_steps = 5000
                stamp = rt.stamp(5000)
                assert stamp["fingerprint"]["code_sha256"] == code
                assert rt._diff_fp(saved, cur)  # ordinary comparison stays strict
        print("OK pinned source/target, six mutations, all fingerprint fields, schedule, 5K stamp", code)
        loader_test(snap)
        calibration_test(snap, code)


if __name__ == "__main__":
    worker_test()
    loader_test()
    compatibility_test()
