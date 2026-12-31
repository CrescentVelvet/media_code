#!/usr/bin/env python3
"""E6-5-5 短测。E655_REPO / INIT / CONFIG / TRAIN / VAL / OUT 由 35 号提供。
preflight、train、verify 分进程，固定 8 卡、12K 调度、200 步停止。
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

c = importlib.import_module("170_e6_5_5_branch")
m, require = c.base, c.require
HERE = Path(__file__).resolve().parent
SHA = {
    "init": c.A1_SHA,
    "config": "d9b297f085696d25e136ccfddff16383b56bef346d63596f35cce9372dc2a75d",
    "train": "dfd1bb640fcff2c5e839ab359ea668755c657b3b090cdc293444d6134c91e5f1",
    "val": "30572977dd498f06112bc46eeddbd3c7ce6d50ff94018dba65996c667deb2d75",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def setup(world):
    rank = dist.get_rank()
    paths = {k: Path(os.environ["E655_" + k.upper()]).resolve()
             for k in ("repo", "out", *SHA)}
    require(dist.get_world_size() == world, f"进程数必须为 {world}")
    require(int(os.getenv("E655_SCHEDULE_STEPS", "12000")) == c.SCHEDULE and
            int(os.getenv("E655_STOP_STEPS", "200")) == c.STOP, "本入口仅允许 200/12000")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(777 + rank)
    np.random.seed(777 + rank)
    random.seed(777 + rank)
    repo = paths["repo"]
    if rank == 0:
        hashes = {k: m._sha256_file(paths[k]) for k in SHA}
        require(hashes == SHA, f"原始 A1 或 B4 快照散列不符 {hashes}")
        hashes.update({p.name: m._sha256_file(p) for p in HERE.glob("*.py")})
        for name in ("model", "dpt_head", "transformer", "prope_custom", "gaussians", "loss"):
            hashes[f"src/model/{name}.py"] = m._sha256_file(repo / f"src/model/{name}.py")
        m.log(f"🔍 A1 + B4 快照与源码 {hashes}")
    else:
        hashes = None
    spec = dict(format="E6-5-5-v1", hashes=m._broadcast_object(hashes), world=world,
                paths={k: str(p) for k, p in paths.items()}, seed=777,
                version=(HERE / "version").read_text().strip(), schedule_steps=c.SCHEDULE,
                stop_steps=c.STOP, ema=c.EMA, warmup=300, lrs={k: g[1] for k, g in c.GROUPS.items()})
    cfg = m.load_config(paths["config"], paths["train"], repo)
    require(cfg.data.target_has_input and cfg.model.stage3_nlayer == 8, "采样或 S3 结构异常")
    device = torch.device("cuda", torch.cuda.current_device())
    model = m.build_model(m._model_class(repo), cfg, m.load_a1_state(paths["init"]), device)
    branch = c.ColorBranch(model)
    manifest = branch.manifest(model)
    if rank == 0:
        m.log(f"✅ 可训练 {manifest['total']} 参数，{manifest['tensors']} 张量，{manifest['groups']}")
    return paths, spec, cfg, model, branch, manifest


def optimizer(branch):
    groups = [{"params": ps, "lr": c.GROUPS[k][1], "name": k} for k, ps in branch.groups().items()]
    ids = [id(p) for g in groups for p in g["params"]]
    require(len(ids) == len(set(ids)) == 54 and set(ids) == {id(p) for p in branch.parameters()},
            "优化器参数重复或遗漏")
    return torch.optim.AdamW(groups, betas=(.9, .95), weight_decay=0.0)


def snapshot(branch):
    return {k: p.detach().clone() for k, p in branch.named_parameters()}


def optimizer_digest(opt):
    state = {}
    for i, group in enumerate(opt.param_groups):
        for j, p in enumerate(group["params"]):
            for name, x in opt.state[p].items():
                state[f"{i}.{j}.{name}"] = x
    return m.state_sha256(state)


def sync_digest(branch, ema, opt=None):
    digest = dict(weights=m.state_sha256(branch.state_dict()), ema=m.state_sha256(ema))
    if opt is not None:
        digest["adam"] = optimizer_digest(opt)
    return digest


def batch_meta(batch):
    inputs, targets = [batch[k + "_indices"].flatten().tolist() for k in ("input", "target")]
    require(len(inputs) == len(targets) == 10, "训练视角数异常")
    return dict(scene=batch["scene_name"][0], inputs=inputs, targets=targets,
                overlap=len(set(inputs) & set(targets)))


def one_step(model, branch, opt, ema, batch, step, check):
    device = branch.rgb.device
    inp, tgt = (m._batch_views(batch, kind, device) for kind in ("input", "target"))
    factor = m.lr_factor(step, c.SCHEDULE)
    for group in opt.param_groups:
        group["lr"] = factor * c.GROUPS[group["name"]][1]
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cameras, field = c.merged_forward(model, branch, inp, tgt)
        if check:
            _, original = m.full_model_field(model, inp, tgt)
            geom = c.check_geometry(field, original)
            if step == 1:
                m._require_zero(field.feature, original.feature, "训练 BF16 step0 SH")
            del original
        _, losses = model._render_and_compute_loss(field, cameras, tgt["image"])
        loss = losses["l2_loss"] + .2 * losses["perceptual_loss"]
    require(torch.isfinite(loss).item(), "非有限 loss")
    loss.backward()
    require(not any(p.grad is not None for p in model.parameters()), "G 出现梯度")
    groups = branch.groups()
    params = [p for ps in groups.values() for p in ps]
    for name, p in branch.named_parameters():
        require(p.grad is not None, f"缺失梯度 {name}")
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(dist.get_world_size())
    # 非有限值由全局裁剪同步拦截。大张量只在验收步取跨卡哈希。
    norms = {k: float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in ps])))
             for k, ps in groups.items()}
    require(all(math.isfinite(v) and v > 0 for v in norms.values()), f"梯度异常 {norms}")
    if check:
        grad_hash = m._grad_hash(params)
        before = {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}
    clip = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    opt.step()
    with torch.no_grad():
        for key, p in branch.named_parameters():
            ema[key].lerp_(p, 1. - c.EMA)
    event = dict(step=step, loss=float(loss.detach()), mse=float(losses["l2_loss"].detach()),
                 vgg=float(losses["perceptual_loss"].detach()), grad=norms, preclip=clip,
                 postclip=min(clip, 1.), lr={g["name"]: g["lr"] for g in opt.param_groups})
    if check:
        updates = {k: m._delta_stats(before[k], ps) for k, ps in groups.items()}
        require(all(math.isfinite(d["l2"]) and d["l2"] > 0 for d in updates.values()),
                f"参数未更新 {updates}")
        synced = dict(grad=grad_hash, **sync_digest(branch, ema, opt if step >= c.STOP else None))
        ranks = m._gather_object(dict(rank=dist.get_rank(), hashes=synced, batch=batch_meta(batch),
                                      geometry=geom))
        require(all(x["hashes"] == synced for x in ranks), f"step {step} 多卡不同步")
        event.update(updates=updates, ranks=ranks)
    return event


def loader_for(cfg):
    from src.datasets import get_train_data_loader
    loader = get_train_data_loader(cfg, num_workers=cfg.training.num_workers)
    require(len(loader) >= c.STOP, "短测应在第一个 epoch 内完成")
    loader.batch_sampler.set_epoch(0)
    return loader


def validate(model, branch, baseline, step, out, ema):
    raw = snapshot(branch)
    branch.load_state_dict(ema, strict=True)
    try:
        figure = out / "figures" / f"step_{step:05d}.png" if dist.get_rank() == 0 else None
        row = c.probe(model, branch, baseline, step, figure)
        rows = m._gather_object(row)
        m.summarize_validation(step, rows, out, dist.get_rank())
        return rows
    finally:
        branch.load_state_dict(raw, strict=True)


def preflight(model, branch, baseline, cfg, spec, manifest, out):
    # 构造 loss_computer 含分布式 barrier，所有 rank 一起构造第二个完整 A1。
    reference = m.build_model(type(model), cfg, m.load_a1_state(Path(spec["paths"]["init"])), branch.rgb.device)
    rows = m._gather_object(c.probe(model, branch, baseline, 0, full_c=reference))
    del reference
    torch.cuda.empty_cache()
    first = next(iter(loader_for(cfg)))
    event = one_step(model, branch, optimizer(branch), snapshot(branch), first, 1, True)
    after = m._gather_object(c.probe(model, branch, baseline, 1))
    require(all(r["feature_max_abs_vs_a1"] > 0 and r["render_heldout_max_abs_vs_a1"] > 0
                for r in after), "首步更新未改变 SH/RGB")
    if dist.get_rank() == 0:
        m.write_json(out / "preflight.json", dict(ok=True, spec=spec, trainable=manifest,
                                                   initial=rows, first=event, updated=after))
        m.log("✅ 单批次初值、完整 C、8 卡梯度、首步颜色变化及冻结验收通过")


def save_resume(out, branch, opt, ema, step, spec, digest):
    rng = m._gather_object(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                                python=random.getstate(), numpy=np.random.get_state()))
    if dist.get_rank() == 0:
        m.atomic_save(dict(format=c.RESUME, spec=spec, step=step, epoch=0, batch_in_epoch=step,
                           current=branch.state_dict(), ema=ema, opt=opt.state_dict(),
                           rng=rng, hashes=digest), out / "resume.pt")
    dist.barrier()


def restore(out, branch, opt, spec):
    state = torch.load(out / "resume.pt", map_location="cpu", weights_only=False, mmap=True)
    require(state["format"] == c.RESUME and state["spec"] == spec and
            (state["step"], state["epoch"], state["batch_in_epoch"]) == (c.STOP, 0, c.STOP),
            "恢复来源或数据进度不符")
    c.validate_state(branch, state["current"])
    c.validate_state(branch, state["ema"])
    branch.load_state_dict(state["current"], strict=True)
    ema = {k: x.to(branch.rgb.device) for k, x in state["ema"].items()}
    opt.load_state_dict(state["opt"])
    require(all(int(opt.state[p]["step"]) == c.STOP for p in branch.parameters()),
            "Adam 计步不符")
    digest = state["hashes"]
    require(sync_digest(branch, ema, opt) == {k: digest[k] for k in ("weights", "ema", "adam")},
            "恢复权重、EMA 或 Adam 不一致")
    rng = state["rng"][dist.get_rank()]
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    return ema


def train(model, branch, baseline, cfg, spec, manifest, out):
    rank = dist.get_rank()
    pre = read(out / "preflight.json")
    require(pre["ok"] and pre["spec"] == spec and pre["trainable"] == manifest, "预检不匹配")
    opt, ema = optimizer(branch), snapshot(branch)
    initial = snapshot(branch)
    validate(model, branch, baseline, 0, out, ema)
    loader = loader_for(cfg)
    torch.cuda.reset_peak_memory_stats()
    times = []
    start = time.monotonic()
    for step, batch in enumerate(loader, 1):
        check = step in (1, 2, c.STOP)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        event = one_step(model, branch, opt, ema, batch, step, check)
        torch.cuda.synchronize()
        event["seconds"] = time.monotonic() - t0
        if not check:
            times.append(event["seconds"])
        if not rank:
            m.append_jsonl(out / "train_log.jsonl", event)
            if check or step % 10 == 0:
                m.log(f"🏋️ {step}/{c.STOP} loss={event['loss']:.6f} "
                      f"grad={event['grad']} {event['seconds']:.3f} s/step")
        if step in (1, c.STOP):
            rows = validate(model, branch, baseline, step, out, ema)
            if not rank:
                m.atomic_save(dict(format=c.CKPT, spec=spec, step=step, trainable=manifest,
                                   row_ids=branch.row_ids.tolist(), ema={k: v.cpu() for k, v in ema.items()}),
                              out / f"ckpt_{step:016d}.pt")
            dist.barrier()
        if step == c.STOP:
            drift = {}
            for group in c.GROUPS:
                keys = [k for k in ema if c.group_name(k) == group]
                drift[group] = m._delta_stats([initial[k] for k in keys], [ema[k] for k in keys])
                require(drift[group]["l2"] > 0, f"EMA 未更新 {group}")
            save_resume(out, branch, opt, ema, step, spec, event["ranks"][0]["hashes"])
            break
    require(len(times) == c.STOP - 3, "训练未到达 200 步")
    torch.cuda.synchronize()
    perf = m._gather_object(dict(rank=rank, steady_s=sum(times) / len(times),
                                 wall_s=time.monotonic() - start,
                                 peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                                 peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
    if not rank:
        m.write_json(out / "expectations.json", dict(spec=spec, scenes=rows, ema_drift=drift,
                                                       timing=perf, last=event))
        m.log("✅ 200/12000 完成，等待独立重载", perf)


def verify(model, branch, baseline, cfg, spec, out):
    rank = dist.get_rank()
    expected = read(out / "expectations.json")
    require(expected["spec"] == spec and len(expected["scenes"]) == 8, "验收配置不符")
    path = out / f"ckpt_{c.STOP:016d}.pt"
    c.load_ema(branch, path, spec, c.STOP)
    digest = m.state_sha256(branch.state_dict())
    require(digest == expected["last"]["ranks"][rank]["hashes"]["ema"], "独立 EMA 散列不符")
    other = m.build_model(type(model), cfg, m.load_a1_state(Path(spec["paths"]["init"])), branch.rgb.device)
    c.install_full_c(other, branch)
    row = c.probe(model, branch, baseline, c.STOP, full_c=other)
    del other
    torch.cuda.empty_cache()
    want = expected["scenes"][rank]
    for k, v in want.items():
        require(row[k] == v, f"独立重载不一致 {k} {row[k]} vs {v}")
    verified = m._gather_object(row)
    # 仅在独立进程对固定批次试走下一步，不覆盖 200 步权重或推进数据游标。
    opt = optimizer(branch)
    ema = restore(out, branch, opt, spec)
    require(m.state_sha256(ema) == digest, "恢复 EMA 与独立权重不符")
    batch = next(iter(loader_for(cfg)))
    event = one_step(model, branch, opt, ema, batch, c.STOP + 1, True)
    require(all(int(opt.state[p]["step"]) == c.STOP + 1 for p in branch.parameters()),
            "恢复后 Adam 未前进")
    if not rank:
        report = dict(ok=True, verify_step=c.STOP, checkpoint_sha256=m._sha256_file(path),
                      max_metric_abs_diff=0., scenes=verified, resume_probe=event, spec=spec,
                      timing=expected["timing"], ema_drift=expected["ema_drift"])
        m.write_json(out / "reload_report.json", report)
        m.log("✅ 8 卡独立重载匹配，完整 C 与共享前段逐位一致，固定批次恢复 200→201 通过")


def run(mode):
    paths, spec, cfg, model, branch, manifest = setup(8)
    rank = dist.get_rank()
    out = paths["out"]
    val = m.read_list(paths["val"])[-8:]
    require(len(set(val)) == 8, "开发场景缺失或重复")
    pair = m.validation_pair(val[rank], cfg, branch.rgb.device)
    with torch.no_grad():
        baseline = m.build_baseline(model, pair)
    frozen = m.state_sha256(model.state_dict())
    if mode == "preflight":
        preflight(model, branch, baseline, cfg, spec, manifest, out)
    elif mode == "train":
        train(model, branch, baseline, cfg, spec, manifest, out)
    else:
        verify(model, branch, baseline, cfg, spec, out)
    require(frozen == m.state_sha256(model.state_dict()), f"{mode} G 权重或持久化缓冲区变化")
    dist.barrier()


def distributed(fn):
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        fn()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "train", "verify"))
    args = parser.parse_args()
    distributed(lambda: run(args.mode))
