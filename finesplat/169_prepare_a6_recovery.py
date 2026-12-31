#!/usr/bin/env python3
"""Stage a private 4104 recovery snapshot or verify its actual worker before torchrun."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

CKPT = "ckpt_0000000000004000.pt"


def build_snapshot(old, snap):
    import a6_runtime as rt
    if rt.recovery_tree(old, original=True) != rt.ORIGINAL_TREE or rt.code_hash(old) != rt.ORIGINAL_CODE:
        raise ValueError("expected frozen b9974f00 A6 snapshot")
    if rt._sha256(old / "a6_base.yaml") != "f1539b89e0ed4089c6bae86c640d002adfaa38dca5611e6bf10b89a1f2b08df3":
        raise ValueError("unexpected A6 base YAML")
    # Keep the exact old loader (including annotations and sampling) except
    # for the torch inverse exception handler. HEAD also contains A7 edits.
    here = Path(__file__).resolve().parent
    start = b"            except (ValueError, OSError, AssertionError, np.linalg.LinAlgError"
    end = b"                errors.append(dict(attempt="
    for source in old.glob("*.py"):
        name = source.name
        if name in ("a6_runtime.py", "13b_build_run_yaml.py"):
            shutil.copyfile(here / name, snap / name)
        elif name == "a6_data.py":
            data = source.read_bytes()
            fixed = (here / name).read_bytes()
            if any(buf.count(start) != 1 or buf.count(end) != 1 for buf in (data, fixed)):
                raise ValueError("ambiguous A6 retry handler")
            (snap / name).write_bytes(data[:data.index(start)] + fixed[fixed.index(start):fixed.index(end)]
                                      + data[data.index(end):])
        else:
            shutil.copyfile(source, snap / name)
    shutil.copyfile(old / "a6_base.yaml", snap / "a6_base.yaml")
    if rt.recovery_tree(snap) != rt.RECOVERY_TREE:
        raise ValueError("recovery tree does not match reviewed code")
    return rt.code_hash(snap)


def stage(source, out):
    import a6_runtime as rt
    old = source / "snapshot"
    snap = out / "snapshot"
    if not source.is_absolute() or not out.is_absolute() or any(snap.glob("*.py")):
        raise ValueError("expected absolute paths and fresh snapshot")
    code = build_snapshot(old, snap)
    if rt._sha256(old / "a6_calibration.json") != rt.ORIGINAL_CALIB:
        raise ValueError("unexpected 32-window calibration")
    if rt._sha256(old / "hs_masks.json") != "73235faedd7e72bcd292a3c34f61d48e2e937d842e1a7d07feb9cc23fb4b7cef":
        raise ValueError("unexpected HS index")
    dest = out / "ckpt_short"
    dest.mkdir()
    # No hardlinks, no edits to the training state or fingerprint.
    tmp = dest / (CKPT + ".tmp")
    shutil.copyfile(source / "ckpt_short" / CKPT, tmp)
    if rt._sha256(tmp) != rt.ORIGINAL_4K:
        raise ValueError("not the original A6 4000-step checkpoint")
    tmp.rename(dest / CKPT)
    print("✅ A6 4104 isolated snapshot", rt.ORIGINAL_CODE, "->", code)


def replay(ds, cfg):
    from a6_step_sampler import A6StepSampler
    sampler = A6StepSampler(ds, cfg, world_size=8, rank=0, start_step=4000, stop_steps=4104)
    item = list(sampler)[-1][0]
    if tuple(item) != (667, 0, 1058628746):
        raise ValueError(f"unexpected failing sample {item}")
    batch = ds[item]
    ci = batch["input_indices"].flatten().tolist()
    ti = batch["target_indices"].flatten().tolist()
    retries = json.loads(batch["retries"])
    if (int(batch["sample_seed"]) != 249613869 or batch["scene_path"] != batch["planned_path"]
            or batch["planned_path"] != ds.data_path[item[0]]
            or len(retries) != 1 or retries[0]["attempt"] != 1
            or "singular" not in retries[0]["reason"] or "linalg.inv:" not in retries[0]["reason"]
            or ci != [14, 20, 27, 34, 40, 47, 54, 60, 67, 74]
            or ti != ci + [15, 16, 45, 63, 72] or len(set(ti)) != 15):
        raise ValueError(f"4104 deterministic retry mismatch: {ci}, {ti}, {retries}")
    return {"rank": 0, "step": 4104, "scene": batch["scene_path"], "planned_seed": item[2],
            "sample_seed": int(batch["sample_seed"]), "retries": retries, "target_indices": ti}


def verify(out, yaml):
    snap = out / "snapshot"
    repo = out / "repo_2x"
    sys.path[:0] = [str(snap), str(repo)]
    import a6_runtime as rt
    cfg = OmegaConf.load(yaml)
    ckpt = out / "ckpt_short" / CKPT
    if list(ckpt.parent.glob("*.pt")) != [ckpt] or rt._sha256(ckpt) != rt.ORIGINAL_4K:
        raise ValueError("recovery requires only the original 4K file")
    current = rt.configure(cfg, 8, 0, snap, repo)
    ck = torch.load(ckpt, map_location="meta", weights_only=True, mmap=True)
    if (ck["a6"]["world_size"] != 8 or ck["a6"]["step"] != 4000 or not ck["optimizer"]["state"]
            or len(ck["model"]) != 229 or ck["model"].keys() != ck["ema"].keys()):
        raise ValueError("invalid A6 state")
    rt.check_recovery_checkpoint(ck["a6"]["fingerprint"], current, ckpt, ck["fwdbwd_pass_step"],
                                 ck["param_update_step"], ck["lr_scheduler"]["last_epoch"], cfg)
    from src.datasets.dynamic_dataset import DynamicInputDataset
    result = replay(DynamicInputDataset(cfg), cfg)
    result.update(old_code=rt.ORIGINAL_CODE, new_code=current["code_sha256"],
                  calibration=rt.ORIGINAL_CALIB, checkpoint=rt.ORIGINAL_4K)
    (yaml.parent / "recovery_check.json").write_text(json.dumps(result, indent=2))
    print("✅ A6 4104 recovery verified", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--stage-from", type=Path)
    action.add_argument("--verify-yaml", type=Path)
    args = parser.parse_args()
    if args.stage_from:
        stage(args.stage_from, args.out)
    else:
        verify(args.out, args.verify_yaml)
