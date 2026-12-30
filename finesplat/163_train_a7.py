#!/usr/bin/env python3
"""A7 独立训练入口。每次只运行一个验收区间，显式使用完整断点。"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, default_collate

import a6_runtime
import a7_calibration as calibration
import a7_probe as probe
from a6_step_sampler import A6StepSampler, fixed_windows
from a7_model import (CONFIG, HERE, A2_DIGESTS, activate, a2_ema, classes, packed, require,
                      sha, split_head, validate)
from a7_state import Run, check_meta, rank_world, restore_rng, rng_state

MODES = ("parity", "preflight", "protect", "calib", "sh0", "unlock", "sh1")


def ckpt_name(step):
    return f"ckpt_{step:016d}.pt"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def identity(cfg, repo):
    names = ("a7_model.py", "a7_probe.py", "a7_state.py", "a7_calibration.py", "163_train_a7.py",
             "12d_register_depth_supervision_model.py")
    return dict(recipe=a6_runtime.effective_config(cfg), repo=a6_runtime.run_repo_hash(repo),
                vgg=a6_runtime.vgg_sha256(repo), manifest=sha(cfg.data.a6_manifest),
                data=sha(cfg.data.data_path), base=a6_runtime.code_hash(HERE),
                code={name: sha(HERE/name) for name in names})


def plan(mode, step, switch, p):
    if mode in ("preflight", "protect"):
        end = 200 if mode == "preflight" else p.protect
        require(step < end and switch is None, "已完成保护段")
        return end
    if mode == "sh0":
        require(p.protect <= step < 40000 and switch is None, "SH0 状态不符")
        return (step//5000 + 1)*5000
    if mode == "unlock":
        require(switch is None and step % 5000 == 0 and 15000 <= step <= 40000, "解锁点不符")
        switch = step
    require(switch is not None and step < switch+p.refine_steps, "缺 SH1 起点或已结束")
    return switch + min(t for t in (2000, 5000, 10000, 15000, p.refine_steps)
                        if step-switch < t <= p.refine_steps)


def verify_lock(lock):
    require(set(lock) == {"input_distance", "target_depth", "chamfer"} and
            all(0 < x < float("inf") for x in lock.values()), "三项锁值不符")


def preflight_gate(path, identity):
    from collections import Counter
    from a6_step_sampler import DEFAULT_WEIGHTS
    ck = load(path/ckpt_name(200))
    check_meta(ck)
    require(ck["config"] == identity and ck["preflight"] and ck["step"] == 200, "预检断点不符")
    counts = Counter()
    hits = 0
    for rank in range(8):
        root = path/f"rank{rank}"
        require(json.loads((root/"done.json").read_text())["step"] == 200, "预检未完成")
        lines = (root/"steps.jsonl").read_text().splitlines()
        require(len(lines) == 200, "预检缺步")
        for i, line in enumerate(lines, 1):
            row = json.loads(line)
            require(i == row["step"] and row["dc_delta"] > 0, "预检更新异常")
            counts[row["stats"]["source"]] += 1
            hits += row["stats"]["bg"]["enabled_views"]
    require(counts == {k: round(w*1600) for k,w in DEFAULT_WEIGHTS.items()} and hits > 0,
            f"预检采样或随机背景异常 {counts} hits={hits}")


def gradient_probe(model, pair, step, groups):
    model.train()
    model.set_training_step(step)
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lm = model(*pair).loss_metrics
    require(lm.a6_coverage_weighted_loss == lm.opacity_loss == 0, "存在显式 alpha 损失")
    if model.protected:
        require(torch.equal(lm.loss.detach(), lm.rgb_loss), "保护期几何参与损失")
    lm.loss.backward()
    norms = {}
    for name, p in model.named_parameters():
        if p.grad is not None:
            key = ("dpt" if name.startswith("dpt_head.") else name.split(".")[-1]
                   if name.startswith("gaussian_decoder.1.") else "shared")
            norms[key] = norms.get(key, 0.) + float(p.grad.detach().float().square().sum())
    require(set(norms) == set(groups) and all(0 < v < float("inf") for v in norms.values()),
            f"step {step} 梯度异常 {norms}")
    model.zero_grad(set_to_none=True)
    return {k: v**.5 for k, v in norms.items()}


def diagnostic_model(Model, cfg, state, device):
    model = Model(cfg).to(device)
    model.load_state_dict(state, strict=True)
    activate(model)
    split_head(model)
    model.requires_grad_(False)
    return model


def unlock_check(run, pair, Model, out, device):
    before = probe.capture(run.model, pair)
    ema = diagnostic_model(Model, run.cfg, run.ema, device)
    ema_before = probe.capture(ema, pair)
    run.unlock(run.step)
    ema.gaussian_decoder[1].direction_enabled = True
    result = dict(model=probe.compare(before, probe.capture(run.model, pair)),
                  ema=probe.compare(ema_before, probe.capture(ema, pair)))
    result["grad"] = gradient_probe(run.model, pair, run.step+1,
                                    ("dc", "direction", "geo", "dpt", "shared"))
    probe.write(out, result)


def protect_check(run, reference, baseline, pair, Model, out, device):
    step = run.step
    ema = diagnostic_model(Model, run.cfg, run.ema, device)
    for name, model in (("model", run.model), ("ema", ema)):
        report = probe.drift(model, reference, baseline, pair, step, out/f"{name}_{step}.json")
        run.ledger.append(dict(step=step, name=name, mse=report["white_mse"]))
    if step == 1000:
        protection_gate(run.ledger)


def protection_gate(ledger):
    evidence = {(r["name"], r["step"]): r["mse"] for r in ledger}
    for name in ("model", "ema"):
        require(all((name, s) in evidence for s in probe.CHECKS) and
                evidence[name, 1000] < evidence[name, 0], f"{name} 保护验收不全或固定窗 MSE 未下降")


def initialize(args, cfg, Original, Model, pair, ident, device):
    # 恢复时只对保护期快照重建独立基线，不将 A2 写回恢复模型。
    protect = args.mode in ("preflight", "protect", "parity")
    baseline = reference = None
    if protect:
        state, digest = a2_ema(args.init)
        ident["a2"] = digest
        if args.mode == "protect":
            preflight_gate(args.preflight_dir, ident)
        original, fresh = Original(cfg).to(device), Model(cfg).to(device)
        baseline = probe.zero(original, fresh, state, pair, args.out/"zero.json")
        reference = {k: v.clone() for k, v in packed(fresh).items()}
        del original, state
    if args.resume:
        ck = load(args.resume)
        if not protect:
            protection_gate(ck["ledger"])
            ident["a2"] = ck["config"]["a2"]
            require(ident["a2"] in A2_DIGESTS, "A7 起点不符")
        run = Run.resume(Model(cfg).to(device), cfg, ident, ck, args.mode == "preflight")
    else:
        require(protect, "必须从 A7 完整断点继续")
        run = Run(fresh, cfg, ident, args.mode == "preflight")
        probe.weights(run.ema, reference)
    if protect:
        protect_check(run, reference, baseline, pair, Model, args.out, device)
        probe.write(args.out/"dc_grad.json", gradient_probe(run.model, pair, 1, ("dc",)))
    return run, baseline, reference


def execute(a, cfg, device):
    from src.commands.train import build_input_target_dicts
    from src.datasets.dynamic_dataset import DynamicInputDataset
    rank, world = rank_world()
    Original, Model = classes(a.repo)
    if a.mode in ("parity","preflight"):
        probe.write(a.out/"background.json", probe.background_probe(device))
    ds = DynamicInputDataset(cfg)
    sampler = A6StepSampler(ds, cfg, world, rank)
    manifest = sampler.manifest
    require(manifest["experiment"] == "E6-2-A7" and
            len(manifest["source_scene_lists"]["scannetpp"]) == 856 and
            len(manifest["validations"]["scannetpp_val"]) == 50 and
            len(manifest["excluded_scene_lists"]["scannetpp_test"]) == 50 and
            len(manifest["validations"]["wildrgbd_original"]) == 30 and
            {k:len(v) for k,v in manifest["wildrgbd_categories"].items()} ==
            {"cake":252,"cellphone":75,"razor":584}, "七源清单不符")
    ident = identity(cfg, a.repo)
    _, item = fixed_windows(sampler)[0]
    sample = ds[item]
    pair = build_input_target_dicts(default_collate([sample]), device)
    ident["fixed"] = calibration.window(sample, "hypersim", item)
    if a.mode == "calib":
        ck = load(a.resume)
        check_meta(ck)
        protection_gate(ck["ledger"])
        ident["a2"] = ck["config"]["a2"]
        require(ident["a2"] in A2_DIGESTS, "A7 标定起点不符")
        require(ck["config"] == ident and ck["step"] == 1000 and not ck["preflight"], "需要正式 1K")
        model = Model(cfg).to(device)
        model.load_state_dict(ck["model"], strict=True)
        activate(model)
        head = split_head(model)
        head.direction.requires_grad_(False)
        model.protected = False
        calibration.measure(model, sampler, dict(identity=ident, checkpoint=sha(a.resume)),
                            cfg.training.a6_input_distance_weight, a.out/"calibration.json", device)
        return
    run, baseline, reference = initialize(a, cfg, Original, Model, pair, ident, device)
    probe.write(a.out/"identity.json", ident)
    if a.mode == "parity":
        return
    end = plan(a.mode, run.step, run.switch, cfg.a7)
    if run.step == 1000:
        require(a.calibration is not None, "从 1K 进入联合训练必须给出 --calibration")
        bind = dict(identity=ident, checkpoint=sha(a.resume))
        locked = calibration.verify(a.calibration, sampler, bind, cfg.training.a6_input_distance_weight)
        verify_lock(locked)
        run.joint(dict(weights=locked, sha256=sha(a.calibration)))
    if run.lock:
        verify_lock(run.lock["weights"])
        for key, value in run.lock["weights"].items():
            run.model._a6_weights[key+"_weight"] = value
    if run.step == 1000:
        probe.write(a.out/"joint_grad.json", gradient_probe(run.model, pair, 4000,
                                                            ("dc", "geo", "dpt", "shared")))
    if a.mode == "unlock":
        import importlib
        decision = importlib.import_module("166_decide_a7").recheck(a.decision)
        require(decision["step"] == run.step and decision["sha256"] == sha(a.resume), "解锁证据不匹配")
        unlock_check(run, pair, Model, a.out/"switch.json", device)
    model = run.model
    model.train()
    if world > 1:
        run.check_sync()
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index],
                                                         broadcast_buffers=False, find_unused_parameters=True)
    sampler.set_start_step(run.step)
    sampler.stop_steps = end
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=cfg.training.num_workers,
                        generator=torch.Generator().manual_seed(777+rank), pin_memory=True)
    if a.resume:
        restore_rng(load(a.resume)["rng"][rank])
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (a.out/"steps.jsonl").open("x", encoding="utf8") as log:
        for batch in loader:
            step = run.step+1
            run.model.set_training_step(step)
            inputs = build_input_target_dicts(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(*inputs).loss_metrics.loss
            row = run.update(loss)
            row.update(loss=float(loss.detach()), elapsed=time.monotonic()-t0,
                       peak_bytes=torch.cuda.max_memory_allocated(), stats=run.model._a6_last_stats,
                       scene=batch["scene_path"], retries=batch["retries"],
                       seed=batch["sample_seed"].tolist(), indices=batch["target_indices"].flatten().tolist())
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            if step in probe.CHECKS:
                state = rng_state()
                protect_check(run, reference, baseline, pair, Model, a.out, device)
                restore_rng(state)
            if step == end or step % cfg.training.checkpoint_every == 0 or step in (100, 500):
                run.save(a.out.parent/ckpt_name(step))
                if a.mode == "preflight" and step == 100:
                    restored = Run.resume(Model(cfg).to(device), cfg, ident,
                                          load(a.out.parent/ckpt_name(step)), True)
                    probe.weights(packed(run.model), packed(restored.model))
                    probe.weights(run.ema, restored.ema)
                    require(all(torch.equal(v, restored.opt.state[restored.head.dc][k])
                                for k,v in run.opt.state[run.head.dc].items()), "AdamW 重载不一致")
                    del restored
            if rank == 0 and step % 20 == 0:
                print(f"✅ {step}/{end} loss={row['loss']:.6f}", flush=True)
    require(run.step == end, "未到达验收点")
    probe.write(a.out/"done.json", dict(step=end, phase="SH1" if run.switch else "SH0"))


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    for arg in ("repo", "manifest", "list", "out", "resume", "init", "calibration", "decision"):
        p.add_argument("--"+arg, type=Path, required=arg in ("repo","manifest","list","out"))
    p.add_argument("--cfg", type=Path, default=CONFIG)
    p.add_argument("--preflight-dir", type=Path)
    a = p.parse_args()
    if a.mode in ("parity","preflight","protect") and not a.init:
        p.error("需要 --init 指向 A2-60K")
    if a.mode == "parity" and a.resume:
        p.error("零步对拍不接受 --resume")
    if a.mode == "protect" and not a.preflight_dir:
        p.error("需要独立 200 步 --preflight-dir")
    if a.mode in ("calib","sh0","unlock","sh1") and not a.resume:
        p.error("需要 --resume 指向完整 A7 断点")
    if a.mode == "unlock" and not a.decision:
        p.error("需要 --decision 指向 166 决策")
    for k,v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.resolve())
    require((a.repo/".a6-isolated").is_file(), "必须使用 158 创建的独立副本")
    cfg = OmegaConf.load(a.cfg)
    validate(cfg)
    cfg.data.data_path, cfg.data.a6_manifest = str(a.list), str(a.manifest)
    sys.path.insert(0, str(a.repo))
    os.chdir(a.repo)
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl")
    rank, world = rank_world()
    require(world == (1 if a.mode in ("calib", "parity") else 8), "A7 world size")
    a.out = a.out / f"rank{rank}"
    a.out.mkdir(parents=True, exist_ok=False)
    random.seed(777)
    np.random.seed(777)
    torch.manual_seed(777)
    torch.backends.cuda.matmul.allow_tf32 = cfg.training.use_tf32
    try:
        execute(a, cfg, device)
    except Exception as exc:
        probe.write(a.out/"failure.json", dict(error=str(exc), rank=rank, mode=a.mode))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
