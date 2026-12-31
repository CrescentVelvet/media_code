#!/usr/bin/env python3
"""Replay A4 step 201 backwards on the original step-200 snapshot, without an optimizer step.

Launch with torchrun. A4_PROBE_SOURCE is the completed short-run directory,
A4_PROBE_OUT is a separate directory and A4_REPO is the original model checkout.
"""
from contextlib import nullcontext
import importlib
import json
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist


def _vjp(outputs, inputs, seeds=None):
    grads = torch.autograd.grad(tuple(outputs), tuple(inputs.values()), grad_outputs=seeds,
                                allow_unused=True, retain_graph=True)
    return {k: g.detach() for k, g in zip(inputs, grads) if g is not None}


def _cpu(grads):
    # Keep snapshots independent even if a backward kernel reuses storage.
    return {k: v.to("cpu", dtype=torch.float32, copy=True) for k, v in grads.items()}


def _compare(diff, a, b, groups):
    if set(a) != set(b):
        raise RuntimeError(f"梯度连接发生变化 {sorted(set(a) ^ set(b))[:5]}")
    result = {}
    for label, keys in groups.items():
        present = [k for k in keys if k in a]
        if not present:
            result[label] = None
            continue
        x = {k: a[k] for k in present}
        y = {k: b[k] for k in present}
        result[label] = dict(diff(x, y), tensors=len(x), elements=sum(v.numel() for v in x.values()))
    return result


def probe_graph(diff, terms, fields, features, params):
    """Local gradients before all-reduce or clipping. Every VJP uses one shared forward graph."""
    taps = {k: features[k] for k in ("dpt_out", "s3_patch_tokens")}
    all_inputs = {**fields, **taps, **params}
    if len(all_inputs) != len(fields) + len(taps) + len(params):
        raise ValueError("诊断张量名称冲突")
    field_groups = {k: [k] for k in fields}
    groups = {**field_groups, **{k: [k] for k in taps}, "trainable": list(params)}
    by_term = {}
    for k, loss in terms["raw"].items():
        if k != "input_distance" and not terms["stats"]["has_targets"]:
            continue
        if k == "face_front" and not terms["stats"]["n_front_pix"]:
            continue
        ref = _cpu(_vjp([loss], fields))
        cur = _cpu(_vjp([loss], fields))
        by_term[k] = _compare(diff, ref, cur, field_groups)

    # Use the actual first backward's field adjoints, including BF16 rounding.
    first = _vjp([terms["total"]], all_inputs)
    fixed = {k: first[k].clone() for k in fields if k in first}
    if not fixed or not set(taps).issubset(first) or not set(params).intersection(first):
        raise RuntimeError("缺少高斯、DPT、S3 或参数梯度")
    ref = _cpu(first)
    del first
    cur = _cpu(_vjp([terms["total"]], all_inputs))
    full = _compare(diff, ref, cur, groups)
    del cur

    # If two passes with identical dL/dG still differ, the loss alone cannot
    # explain the variability. Check that the cut covers every trainable path.
    def replay():
        return _cpu(_vjp([fields[k] for k in fixed], {**taps, **params}, tuple(fixed.values())))

    downstream = {k: v for k, v in groups.items() if k not in fields}
    ref_tail = {k: v for k, v in ref.items() if k not in fields}
    fixed1 = replay()
    bridge = _compare(diff, ref_tail, fixed1, downstream)
    del ref_tail, ref
    held = _compare(diff, fixed1, replay(), downstream)
    return {"loss_to_fields": by_term, "full_backward": full,
            "first_vs_fixed_fields": bridge, "repeat_fixed_fields": held}


def main():
    src = Path(os.environ["A4_PROBE_SOURCE"]).resolve(strict=True)
    out = Path(os.environ["A4_PROBE_OUT"]).resolve(strict=True)
    repo = Path(os.environ["A4_REPO"]).resolve(strict=True)
    if src == out or src in out.parents:
        raise ValueError("诊断输出不得位于短测目录内")
    snap = src / "snapshot"
    sys.path.insert(0, str(snap))
    train = importlib.import_module("144_train_a4")
    if train.HERE != snap:
        raise RuntimeError("未加载原始训练快照")
    core = train.a4
    rank, world, local, device = train._init_dist()
    if world != 8 or device.type != "cuda":
        raise RuntimeError("须用原 8 卡并行度")
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    exp = json.loads((src / "continuation_expectation.json").read_text())
    if (exp["world"], exp["from_step"], exp["to_step"]) != (world, 200, 201):
        raise ValueError("需要八卡 200→201 参照")
    init = Path(json.loads((src / "run_config.json").read_text())["init"])
    cfg_path, manifest_path = snap / "config.yaml", snap / "a4_manifest.json"
    cal_path = src / "calibration.json"
    cal = json.loads(cal_path.read_text())
    cal["_path"] = str(cal_path)
    init_sha = train._broadcast_obj(core.sha256_file(init) if rank == 0 else None, 0)
    spec = train._spec_fingerprint(init, cfg_path, manifest_path, cal, 60000, 200, world, init_sha)
    manifest = train.load_manifest(manifest_path)
    cfg = train.load_config(cfg_path, manifest, repo)
    base = train.load_e8_state(init)
    model, _ = core.build_model_from_state(train._model_class(repo), cfg, base, device)
    opt, ema = core.make_optimizer(model), core.make_trainable_ema(model)
    step, state = train.load_resume(src, model, ema, opt, spec, device)
    del state
    dataset = train.A4WindowDataset(manifest, cfg, repo)
    desc = exp["descriptors"][rank]
    sample = dataset.load_descriptor(desc, load_target_images=False, eval_mode=False)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in train.collate_a4(sample).items()}
    start = train._continuation_start(model, opt, ema, batch)
    if step != 200 or start != exp["starts"][rank] or start["steps"] != [200]:
        raise RuntimeError(f"rank {rank} 续跑起点或输入与原快照不一致")
    kernels = importlib.import_module("144c_probe_a4_kernels") if os.getenv("A4_PROBE_KERNELS") == "1" else None
    train._seed_probe(201, rank)
    with kernels.capture() if kernels else nullcontext() as ops:
        g, cams, feats = train._forward_sample(model, batch, amp=train._amp_enabled(cfg), return_features=True)
    terms = core.geometry_loss_terms(model, g, cams, batch, coefficients=cal["coefficients"], step=201)
    losses = {"loss": float(terms["total"].detach()),
              "raw": {k: float(v.detach()) for k, v in terms["raw"].items()}}
    if losses != exp["losses"][rank]:
        raise RuntimeError(f"rank {rank} 前向损失不符 {losses} vs {exp['losses'][rank]}")
    fields = {k: getattr(g, k) for k in ("xyz", "scale", "rotation", "opacity")}
    result = probe_graph(train._grad_difference, terms, fields, feats, core.trainable_named_params(model))
    if train._continuation_start(model, opt, ema, batch) != start:
        raise RuntimeError("诊断期间模型、EMA、优化器或输入发生变化")
    result.update(rank=rank, source=desc["source"], losses=losses,
                  field_dtypes={k: str(v.dtype) for k, v in fields.items()})
    core.write_json(out / f"rank_{rank}.json", result)
    all_ranks = train._gather_obj(result)
    if rank == 0:
        core.write_json(out / "backward_201.json", {
            "source": str(src), "snapshot": (snap / "version").read_text().strip(),
            "step": 201, "scope": "local_before_allreduce", "ranks": all_ranks})
        print("✅ 第 201 步逐卡反向诊断完成，未执行更新或写入验收标记", flush=True)
    if kernels:
        detail = kernels.check_live(ops, terms["total"], feats, core.trainable_named_params(model))
        if train._continuation_start(model, opt, ema, batch) != start:
            raise RuntimeError("算子诊断期间模型、EMA、优化器或输入发生变化")
        detail.update(rank=rank, source=desc["source"], torch=torch.__version__, gpu=torch.cuda.get_device_name())
        core.write_json(out / f"kernels_rank_{rank}.json", detail)
        details = train._gather_obj(detail)
        if rank == 0:
            core.write_json(out / "kernels_201.json", {
                "source": str(src), "snapshot": (snap / "version").read_text().strip(),
                "step": 201, "scope": "fixed_local_adjoints", "ranks": details})
            print("✅ DPT 与 S3 固定上游梯度的算子对照完成", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
