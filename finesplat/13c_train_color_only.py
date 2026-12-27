#!/usr/bin/env python3
"""E6-2-B3：固定 A2 的整个高斯场几何，只拟合 SH1 RGB 行，导出原结构 EMA。

torchrun 调用。B3_REPO / B3_INIT / B3_LIST / B3_VAL / B3_OUT 为必填路径。
"""
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.utils import parametrize

HEAD = "gaussian_decoder.1.weight"
FIELDS = ("xyz", "scale", "rotation", "opacity")
HERE = Path(__file__).resolve().parent


class ColorRows(nn.Module):
    """只向优化器暴露 RGB 行。权重衰减、动量和 EMA 均不能触碰冻结行。"""

    def __init__(self, weight):
        super().__init__()
        if weight.shape != (368, 1024):
            raise ValueError(f"❌ 期望 gpp16 × 23，收到 {weight.shape}")
        ids = torch.arange(368, device=weight.device).view(16, 23)[:, 3:15].reshape(-1)
        self.register_buffer("ids", ids)
        self.rgb = nn.Parameter(weight.detach().index_select(0, ids))

    def forward(self, base):
        return base.index_copy(0, self.ids, self.rgb)


def freeze(model):
    model.eval()
    model.requires_grad_(False)
    head = model.gaussian_decoder[1]
    if head.bias is not None or model.gaussian_stride != 2 or model.color_dim != 12 or model.opacity_dim != 1:
        raise ValueError("❌ 只支持 stride 2、SH1 颜色、SH0 opacity、无偏置的 r0 头")
    rows = ColorRows(head.weight)
    parametrize.register_parametrization(head, "weight", rows)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(trainable) != 1 or trainable[0] is not rows.rgb:
        raise RuntimeError("❌ 出现非颜色可训参数")
    return rows


def atomic_save(obj, path):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    tmp.replace(path)


def read_list(path):
    return [(path.parent / s.strip()).resolve() for s in path.read_text().splitlines()
            if s.strip() and not s.lstrip().startswith("#")]


def validation_pair(path, cfg, device):
    ev = importlib.import_module("90_eval_depth_geometry")
    frames = ev.mod70.load_frames(str(path))
    if len(frames) < 20:
        raise ValueError(f"❌ 验证场景不足 20 帧 {path}")
    inputs, targets = ev.pick_views(len(frames), 10, 10, np.random.default_rng(777))
    if set(inputs) & set(targets) or len(targets) != 10:
        raise ValueError("❌ 验证窗口必须是 10 输入 + 10 独立留出")
    inp, tgt, _, _ = ev.build_scene(frames, str(path.parent), inputs, targets, 768, cfg, device)
    return inp, tgt, dict(scene=path.parent.name, inputs=inputs, targets=targets)


@torch.no_grad()
def probe(model, pair, reference=None):
    """同一输入条件下检查完整场属性。只从输入帧预测一次，分别渲染输入和留出帧。"""
    inp, tgt, meta = pair
    cameras = model._gt_cameras(inp, tgt)
    rays, ks, w2c = model._build_raymap_input(inp, inp["fxfycxcy"], inp["c2w"])
    g = model.appearance_expert.predict_gaussians(
        rays, w2c, ks, inp["fxfycxcy"], inp["c2w"], cameras.pred_t_c2w)
    attrs = {name: getattr(g, name) for name in FIELDS}
    if reference is None:
        if not all(torch.isfinite(x).all() for x in attrs.values()):
            raise RuntimeError("❌ 起点几何非有限")
        reference = attrs
    drift = {k: float((x - reference[k]).abs().max()) for k, x in attrs.items()}
    if any(d != 0.0 for d in drift.values()):
        raise RuntimeError(f"❌ 固定帧几何发生变化，禁止发布 {drift}")
    metrics = dict(meta, max_abs=drift)
    # r0 opacity_degree=0，预计算的不透明度与观察方向无关，两个集合均为 10 视角。
    for name, views in (("self", inp), ("heldout", tgt)):
        render, losses = model._render_and_compute_loss(g, model._gt_cameras(inp, views), views["image"])
        mse = (render.clamp(0, 1) - views["image"]).square().mean(dim=(-3, -2, -1))
        metrics[name] = float((-10 * mse.clamp_min(1e-12).log10()).mean())
        metrics[name + "_perceptual"] = float(losses["perceptual_loss"])
        if not math.isfinite(metrics[name] + metrics[name + "_perceptual"]):
            raise RuntimeError(f"❌ {name} 验证值非有限")
    return reference, metrics


def summarize(step, metrics, out, rank, world):
    samples = [None] * world
    dist.all_gather_object(samples, metrics)
    if rank == 0:
        means = {k: sum(m[k] for m in samples) / world
                 for k in ("self", "heldout", "self_perceptual", "heldout_perceptual")}
        line = dict(step=step, means=means, scenes=samples)
        with (out / "validation.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, allow_nan=False) + "\n")
        print(f"✅ step={step} geometry_max_abs=0  {means}", flush=True)


def save_eval(base, rows, ema, step, out):
    # 基于原 A2 EMA 组装，避免对冻结参数做全模型 EMA 引入舍入漂移。
    sd = dict(base)
    sd[HEAD] = base[HEAD].index_copy(0, rows.ids.cpu(), ema.cpu())
    if torch.equal(sd[HEAD], base[HEAD]):
        raise RuntimeError("❌ 颜色行未更新")
    target = out / f"ckpt_{step:016d}.pt"
    atomic_save({"ema": sd, "fwdbwd_pass_step": step, "param_update_step": step}, target)
    print(f"✅ EMA {target}", flush=True)


def one_step(model, batch, device, rows, opt, ema, lr, world):
    def views(key):
        return {k: batch[key + "_" + k].to(device) for k in ("image", "fxfycxcy", "c2w")}

    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = lr
    with torch.autocast("cuda", dtype=torch.bfloat16):
        m = model(views("input"), views("target")).loss_metrics
        loss = m["l2_loss"] + 0.2 * m["perceptual_loss"]
    loss.backward()
    if rows.rgb.grad is None:
        raise RuntimeError("❌ 颜色梯度缺失")
    dist.all_reduce(rows.rgb.grad)
    rows.rgb.grad.div_(world)
    norm = nn.utils.clip_grad_norm_([rows.rgb], 1.0, error_if_nonfinite=True)
    if not torch.isfinite(loss) or norm.item() == 0:
        raise RuntimeError("❌ loss 非有限或颜色梯度为零")
    opt.step()
    ema.lerp_(rows.rgb.detach(), 0.01)
    return float(loss.detach()), float(norm)


def main():
    from omegaconf import OmegaConf
    repo, init, train, val, out = [Path(os.environ["B3_" + k]).resolve()
                                   for k in ("REPO", "INIT", "LIST", "VAL", "OUT")]
    cfgpath = Path(os.getenv("B3_CONFIG", HERE / "configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml")).resolve()
    steps = int(os.getenv("B3_STEPS", "12000"))
    peak = float(os.getenv("B3_LR", "0.0001"))
    warm = min(300, max(1, steps // 10))
    if steps < 2 or not 0 < peak < 0.01:
        raise ValueError("❌ B3_STEPS 或 B3_LR 不合理")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    if not Path("pretrained_weights/imagenet-vgg-verydeep-19.mat").is_file():
        raise FileNotFoundError("❌ 缺本地 VGG19")
    from src.datasets import get_train_data_loader
    model_class = importlib.import_module("11_known_camera_two_expert")._make_class(str(repo))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(777 + rank)
    random.seed(777 + rank)
    np.random.seed(777 + rank)
    val_paths = read_list(val)[-world:]
    if len(set(val_paths)) != world or {p.parent.name for p in val_paths} & {p.parent.name for p in read_list(train)}:
        raise ValueError("❌ 验证场景不足、重复或与训练集重叠")
    cfg = OmegaConf.load(cfgpath)
    cfg.model.mvp_weights_path = ""
    cfg.data.data_path, cfg.data.depth_mode = str(train), "off"
    cfg.training.depth_loss_weight = 0
    if (cfg.model.gaussians.opacity_bias, cfg.model.gaussians.scale_bias,
            cfg.data.resize_w, cfg.data.resize_h) != (-2.0, -6.9, 768, 768):
        raise ValueError("❌ 必须使用 r0 配置")
    out.mkdir(parents=True, exist_ok=True)
    resume = out / "resume.pt"
    spec = dict(init=str(init), size=init.stat().st_size, mtime=init.stat().st_mtime_ns,
                hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in (cfgpath, train, val, Path(__file__))],
                world=world, steps=steps, peak=peak)
    if rank == 0:
        print("🚀 B3", spec, flush=True)
    model = model_class(cfg)
    base = torch.load(init, map_location="cpu", weights_only=True, mmap=True)["ema"]
    model.load_state_dict(base, strict=True)
    model.to(device)
    pair = validation_pair(val_paths[rank], cfg, device)
    model.eval()
    rows = freeze(model)
    reference, baseline = probe(model, pair)
    probe(model, pair, reference)
    ema = rows.rgb.detach().clone()
    opt = torch.optim.AdamW([rows.rgb], lr=peak, betas=(0.9, 0.95), weight_decay=0)
    step = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise RuntimeError("❌ 续跑配置、输入或代码与此前不一致")
        step = state["step"]
        opt.load_state_dict(state["opt"])
        rows.rgb.detach().copy_(state["rgb"])
        ema.copy_(state["ema"])
        if rank == 0:
            print(f"♻️ 续跑 step={step}", flush=True)
    else:
        summarize(0, baseline, out, rank, world)
    if step == steps:
        return

    loader = get_train_data_loader(cfg, num_workers=cfg.training.num_workers)
    if not len(loader):
        raise RuntimeError("❌ 训练清单不足一个全局批次")
    started = time.monotonic()
    start = step
    epoch = math.ceil(step / len(loader))
    while step < steps:
        loader.batch_sampler.set_epoch(epoch)
        for batch in loader:
            step += 1
            factor = min(step / warm, 1.0) * (1 + math.cos(math.pi * max(0, step - warm) / (steps - warm))) / 2
            loss, norm = one_step(model, batch, device, rows, opt, ema, peak * factor, world)
            if rank == 0 and (step % 50 == 0 or step == start + 1):
                sps = (time.monotonic() - started) / (step - start)
                print(f"step={step}/{steps} loss0={loss:.5f} grad={norm:.6f} lr={peak*factor:.3g} "
                      f"s/step={sps:.3f} remaining_h={(steps-step)*sps/3600:.2f}", flush=True)
            check = step in (1, 200, 500, steps) or step % 1000 == 0
            if check:
                current = rows.rgb.detach().clone()
                rows.rgb.detach().copy_(ema)
                _, metrics = probe(model, pair, reference)
                summarize(step, metrics, out, rank, world)
                rows.rgb.detach().copy_(current)
                if not torch.isfinite(current).all() or torch.equal(current, base[HEAD][rows.ids.cpu()].to(device)):
                    raise RuntimeError("❌ 颜色更新检查未通过")
                if rank == 0 and (step == steps or step in (200, 1000) or step % 2000 == 0):
                    save_eval(base, rows, ema, step, out)
            if step % 500 == 0 or check:
                if rank == 0:
                    atomic_save(dict(spec=spec, step=step, opt=opt.state_dict(), rgb=rows.rgb.detach(),
                                     ema=ema), resume)
                dist.barrier()
            if step == steps:
                break
        epoch += 1
    if rank == 0:
        print(f"🎉 B3_DONE step={step}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
