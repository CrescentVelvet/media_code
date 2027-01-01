#!/usr/bin/env python3
"""A7 独立训练入口。每次只运行一个验收区间，显式使用完整断点。"""
import argparse
import json
import os
import random
import sys
import time
import importlib
import a7_switch as switch
import a7_audit as audit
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
from a7_state import (BASE_ID, Run, check_integrity, check_long_chain, original_identity,
                      rank_world, restore_rng, rng_state)

MODES = ("parity", "preflight", "protect", "calib", "sh0", "sh0-long", "unlock", "sh1")


def ckpt_name(step):
    return f"ckpt_{step:016d}.pt"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def identity(cfg, repo):
    names = ("a7_model.py", "a7_probe.py", "a7_state.py", "a7_calibration.py", "163_train_a7.py",
             "12d_register_depth_supervision_model.py","a7_audit.py","a7_switch.py","a7_evidence.py",
             "164_prepare_a7_data.py","165_eval_a7.py","166_decide_a7.py","23_prepare_dl3dv.py",
             "170_expand_a7_wild.py")
    return dict(recipe=a6_runtime.effective_config(cfg), repo=a6_runtime.run_repo_hash(repo),
                vgg=a6_runtime.vgg_sha256(repo), manifest=sha(cfg.data.a6_manifest),
                data=sha(cfg.data.data_path), base=a6_runtime.code_hash(HERE),
                code={name: sha(HERE/name) for name in names})


def plan(mode, step, switch, p):
    if mode in ("preflight", "protect"):
        end = 200 if mode == "preflight" else p.protect
        require(step < end and switch is None, "已完成保护段")
        return end
    if mode in ("sh0", "sh0-long"):
        start, stop = (40000, 60000) if mode == "sh0-long" else (p.protect, 40000)
        require(start <= step < stop and switch is None, "SH0 状态不符")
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
    check_integrity(ck)
    require(dict(identity,preflight_id=ck["config"]["preflight_id"]) == ck["config"] and ck["preflight"] and ck["step"] == 200, "预检断点不符")
    counts = Counter()
    hits = 0
    totals = {s:[0,0] for s in DEFAULT_WEIGHTS}
    job = sha(path/ckpt_name(200))
    for rank in range(8):
        root = path/f"rank{rank}"
        done = json.loads((root/"done.json").read_text())
        require(done["step"] == 200 and done["checkpoint"] == job and done["rank"]==rank
                and done["log"]==sha(root/"steps.jsonl") and done["restart"]==sha(root/"restart_101.json")
                and done["run"]==ck["config"]["preflight_id"], "预检未完成或拼接")
        restart = json.loads((root/"restart_101.json").read_text())
        lines = (root/"steps.jsonl").read_text().splitlines()
        require(len(lines) == 200, "预检缺步")
        for i, line in enumerate(lines, 1):
            row = json.loads(line)
            require(i == row["step"] and row["dc_delta"] > 0, "预检更新异常")
            require(row["rank"]==rank and row["run"]==done["run"],"预检拼接")
            if i==101:
                switch.check_restart_report(restart)
                require(restart["step"]==i and restart["batch"] and restart["state"]
                        and restart["render"]==row["render"] and restart["background"]==row["stats"]["bg"]
                        and restart["loss"]==row["loss"] and restart["lr"]==row["lr"], "预检 101 重放")
            eligible, enabled = audit.replay(row,rank)
            source = row["stats"]["source"]
            totals[source][0] += eligible
            totals[source][1] += enabled
            counts[source] += 1
            hits += row["stats"]["bg"]["enabled_views"]
    for n,k in totals.values():
        audit.check_rate(n,k)
    audit.check_rate(sum(n for n,k in totals.values()),hits)
    print("background eligible/hit",totals,flush=True)
    require(counts == {k: round(w*1600) for k,w in DEFAULT_WEIGHTS.items()} and hits > 0,
            f"预检采样或随机背景异常 {counts} hits={hits}")
    return ck["health"]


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
            probe.write(args.out/"preflight_background.json",preflight_gate(args.preflight_dir, ident))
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
        resume_identity = ident
        if args.mode == "sh0-long":
            check_long_chain(ck)
            ident["sh0_long"] = BASE_ID
            # Only the 40K boundary consumes a pre-extension archive. Every
            # subsequent resume must match the new sources byte for byte.
            base = original_identity(ident)
            if ck["step"] == 40000:
                resume_identity = base
        run = Run.resume(Model(cfg).to(device), cfg, resume_identity, ck, args.mode == "preflight")
        run.identity = ident
    else:
        require(protect, "必须从 A7 完整断点继续")
        run = Run(fresh, cfg, ident, args.mode == "preflight")
        probe.weights(run.ema, reference)
    if protect:
        protect_check(run, reference, baseline, pair, Model, args.out, device)
        probe.write(args.out/"dc_grad.json", gradient_probe(run.model, pair, 1, ("dc",)))
    return run, baseline, reference


def approved(path):
    # Full history can span eight large optimizer checkpoints on shared storage.
    # Only the leader reads the archives. All ranks verify the selected hash.
    rank, world = rank_world()
    message = [None]
    if rank == 0:
        try:
            result = importlib.import_module("166_decide_a7").recheck(path)
            message[0] = dict(step=result["step"],sha256=result["sha256"],digest=sha(path))
        except Exception as exc:
            message[0] = dict(error=f"{type(exc).__name__}: {exc}")
    if world>1:
        dist.broadcast_object_list(message,src=0)
    result = message[0]
    require("error" not in result, str(result))
    require(result["digest"]==sha(path),"决策摘要跨卡不一致")
    return result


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
    importlib.import_module("164_prepare_a7_data").verify(manifest,a.list.read_text().splitlines())
    # 164 verifies all original candidate counts against accepted + quarantined.
    # Never require the original candidate totals again on the filtered pools.
    ident = identity(cfg, a.repo)
    if a.mode=="preflight":
        ident["preflight_id"] = str(a.out.parent)
    _, item = fixed_windows(sampler)[0]
    sample = ds[item]
    pair = build_input_target_dicts(default_collate([sample]), device)
    ident["fixed"] = calibration.checked_window(sampler, sample, "hypersim", item, 0)
    if a.mode == "calib":
        ck = load(a.resume)
        check_integrity(ck)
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
        run.joint(dict(weights=locked, sha256=sha(a.calibration), report=str(a.calibration),
                       initial=str(a.resume), checkpoint=bind["checkpoint"]))
    elif run.lock:
        lock = run.lock
        require(sha(lock["initial"])==lock["checkpoint"] and sha(lock["report"])==lock["sha256"],
                "标定或 1K 文件已变")
        bound = original_identity(ident) if a.mode == "sh0-long" else ident
        verified = calibration.verify(lock["report"],sampler,dict(identity=bound,checkpoint=lock["checkpoint"]),
                                      cfg.training.a6_input_distance_weight)
        require(verified==lock["weights"],"三项标定与断点不一致")
    if run.switch is None and run.step and run.step%5000==0:
        run.parents[str(run.step)] = sha(a.resume)
        run.health = {}
    if run.lock:
        verify_lock(run.lock["weights"])
        for key, value in run.lock["weights"].items():
            run.model._a6_weights[key+"_weight"] = value
    if run.step == 1000:
        probe.write(a.out/"joint_grad.json", gradient_probe(run.model, pair, 4000,
                                                            ("dc", "geo", "dpt", "shared")))
    previous = a.resume
    if a.mode == "unlock":
        decision = approved(a.decision)
        require(decision["step"] == run.step and decision["sha256"] == sha(a.resume), "解锁证据不匹配")
        limits = json.loads(a.limits.read_text())
        switch.validate_limits(limits,decision["sha256"])
        binding = dict(path=str(a.decision), digest=sha(a.decision),limits=limits)
        model = switch.boundary(run,pair,Model,a.out/"switch.json",device,binding,diagnostic_model,gradient_probe)
        previous = a.out.parent/"T2.pt"
        run.save(previous)
    else:
        if run.switch is not None:
            dec = run.decision
            proof = approved(dec["path"])
            switch.validate_limits(dec["limits"],proof["sha256"])
            require(proof["digest"]==dec["digest"] and proof["step"]==run.switch and
                    proof["sha256"]==run.parents[str(run.switch)],"SH1 证据失效")
        model = switch.wrap(run)
    sampler.set_start_step(run.step)
    sampler.stop_steps = end
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=cfg.training.num_workers,
                        generator=torch.Generator().manual_seed(777+rank), pin_memory=True)
    if previous:
        restore_rng(load(previous)["rng"][rank])
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with (a.out/"steps.jsonl").open("x", encoding="utf8") as log:
        for batch in loader:
            step = run.step+1
            inputs = build_input_target_dicts(batch, device)
            row = switch.advance(run,model,inputs)
            row.update(rank=rank,run=str(a.out.parent),elapsed=time.monotonic()-t0,
                       peak_bytes=torch.cuda.max_memory_allocated(), stats=run.model._a6_last_stats,
                       scene=batch["scene_path"], retries=batch["retries"],
                       seed=batch["sample_seed"].tolist(), indices=batch["target_indices"].flatten().tolist())
            audit.replay(row,rank)
            first = run.switch is not None and step==run.switch+1
            check = (a.mode=="preflight" and step==101) or (
                run.switch is not None and step-run.switch in (1,2))
            if check:
                ck = load(previous)
                if first:
                    probe.write(a.out/"T3.json",switch.first_step(run,ck,pair,Model,diagnostic_model,
                                                                device,run.decision["limits"],row))
                rec = next(r for r in sampler.iter_records(step-1,step) if r["rank"]==rank)
                # The real loader runs in workers. Rebuilding here must not
                # consume the training process's Python, NumPy or torch RNG.
                saved = rng_state()
                try:
                    again = ds[(rec["scene_idx"],0,rec["sample_seed"])]
                    rebuilt = build_input_target_dicts(default_collate([again]),device)
                finally:
                    restore_rng(saved)
                require(switch.fingerprint(inputs)==switch.fingerprint(rebuilt)
                        and batch["scene_path"]==[again["scene_path"]], "断点下一批不一致")
                switch.restart_check(run,Model,device,ck,rebuilt,row,a.out/f"restart_{step}.json")
                del rebuilt,again,ck
            run.observe(row)
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            if step in probe.CHECKS:
                state = rng_state()
                protect_check(run, reference, baseline, pair, Model, a.out, device)
                restore_rng(state)
            if first or step == end or step % cfg.training.checkpoint_every == 0 or step in (100, 500):
                previous = a.out.parent/ckpt_name(step)
                run.save(previous)
            if rank == 0 and step % 20 == 0:
                print(f"✅ {step}/{end} loss={row['loss']:.6f}", flush=True)
    require(run.step == end, "未到达验收点")
    done = dict(step=end,phase="SH1" if run.switch else "SH0",rank=rank)
    if a.mode=="preflight":
        done.update(checkpoint=sha(previous),log=sha(a.out/"steps.jsonl"),
                    restart=sha(a.out/"restart_101.json"),run=str(a.out.parent))
    probe.write(a.out/"done.json",done)


def main():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    for arg in ("repo", "manifest", "list", "out", "resume", "init", "calibration", "decision", "limits"):
        p.add_argument("--"+arg, type=Path, required=arg in ("repo","manifest","list","out"))
    p.add_argument("--cfg", type=Path, default=CONFIG)
    p.add_argument("--preflight-dir", type=Path)
    a = p.parse_args()
    if a.mode in ("parity","preflight","protect") and not a.init:
        p.error("需要 --init 指向 A2-60K")
    if a.mode in ("parity","preflight") and a.resume:
        p.error("零步和独立预检不接受 --resume")
    if a.mode == "protect" and not a.preflight_dir:
        p.error("需要独立 200 步 --preflight-dir")
    if a.mode in ("calib","sh0","sh0-long","unlock","sh1") and not a.resume:
        p.error("需要 --resume 指向完整 A7 断点")
    if a.mode == "unlock" and not (a.decision and a.limits):
        p.error("需要 --decision 和 --limits")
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
