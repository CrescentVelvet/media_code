#!/usr/bin/env python3
"""诊断（严格版）：把 padding 区域排除在 PSNR 之外，避免「填灰拿分」的虚高。

上一轮结论 letterbox 比官方 stretch 高 4.3 dB，但 letterbox 左右各 208px 是常量灰，
渲染平色即可拿高分。本脚本分三个指标报告：
  full    — 全图（含 pad，可与上一轮对照）
  valid   — 只算有效图像区域（letterbox 的中间 544px；stretch/centercrop 全图）
  valid-c — 有效区域再做中心裁剪 10% 后计算（排除边缘外推区）
只有 valid / valid-c 同时提升，才说明几何未被压扁是真收益。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
sys.path.insert(0, str(REPO))
os.chdir(REPO)

RW, RH = 960, 544


def build_model(ckpt: Path, cfg_path: Path):
    from omegaconf import OmegaConf
    from easydict import EasyDict as edict
    import importlib
    cfg = edict(OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True))
    cfg.compile = False
    mod, cls = cfg.model.class_name.rsplit(".", 1)
    Model = importlib.import_module(mod).__dict__[cls]
    m = Model(cfg).cuda()
    m.load_ckpt(str(ckpt))
    m.eval()
    return m


def prep(img, fx, fy, cx, cy, mode):
    h0, w0 = img.shape[:2]
    x = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0) / 255.0

    if mode == "stretch":
        y = F.interpolate(x, size=(RH, RW), mode="bilinear", align_corners=False, antialias=True)
        return y[0], [fx * RW / w0, fy * RH / h0, cx * RW / w0, cy * RH / h0], (0, RW)

    if mode == "letterbox":
        s = RH / h0
        nw = int(round(w0 * s))
        y = F.interpolate(x, size=(RH, nw), mode="bilinear", align_corners=False, antialias=True)
        pad_l = (RW - nw) // 2
        y = F.pad(y, (pad_l, RW - nw - pad_l, 0, 0), mode="constant", value=0.5)
        return y[0], [fx * s, fy * s, cx * s + pad_l, cy * s], (pad_l, pad_l + nw)

    if mode == "centercrop":
        ch = int(round(w0 * RH / RW))
        top = (h0 - ch) // 2
        y = x[:, :, top:top + ch, :]
        y = F.interpolate(y, size=(RH, RW), mode="bilinear", align_corners=False, antialias=True)
        return y[0], [fx, fy, cx, cy - top], (0, RW)

    raise ValueError(mode)


def load(case_dir, fj, mode, n_real):
    from PIL import Image
    blob = json.loads(fj.read_text(encoding="utf-8"))
    frames = blob["frames"][:n_real]
    imgs, intr, c2ws, bounds = [], [], [], []
    for f in frames:
        a = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        t, k, bd = prep(a, f["fx"], f["fy"], f["cx"], f["cy"], mode)
        imgs.append(t); intr.append(k); bounds.append(bd)
        c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())
    imgs = torch.stack(imgs)
    intr = torch.tensor(intr, dtype=torch.float32)
    c2w = torch.from_numpy(np.stack(c2ws)).float()
    if n_real < 16:
        p = 16 - n_real
        imgs = torch.cat([imgs, imgs[-1:].repeat(p, 1, 1, 1)], 0)
        intr = torch.cat([intr, intr[-1:].repeat(p, 1)], 0)
        c2w = torch.cat([c2w, c2w[-1:].repeat(p, 1, 1)], 0)
    return imgs, intr, c2w, bounds


def normalize(i_c2w, t_c2w):
    pa = i_c2w[:, :3, 3].mean(0)
    fa = F.normalize(i_c2w[:, :3, 2].mean(0), dim=0)
    dm = i_c2w[:, :3, 1].mean(0)
    da = F.normalize(dm - dm.dot(fa) * fa, dim=0)
    ra = torch.cross(da, fa)
    m = torch.stack([ra, da, fa, pa], dim=1)
    m = torch.cat([m, torch.tensor([[0, 0, 0, 1]], device=m.device).float()], 0)
    inv = torch.inverse(m)
    i = inv.unsqueeze(0) @ i_c2w
    t = inv.unsqueeze(0) @ t_c2w
    s = 1.0 / i[:, :3, 3].abs().max()
    i[:, :3, 3] *= s; t[:, :3, 3] *= s
    return i, t


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def main() -> int:
    repo = Path.home() / "repos/UMVP"
    ckpt = Path("/mnt/d/wheel/umvp/umvp_960x540.pt")
    case = Path(os.environ["CASE_DIR"])
    fj = Path(os.environ["FRAMES_JSON"])
    n_real = int(os.environ.get("N_REAL", "10"))
    model = build_model(ckpt, repo / "configs/inference.yaml")

    rows = []
    for mode in ("stretch", "letterbox", "centercrop"):
        imgs, intr, c2w, bounds = load(case, fj, mode, n_real)
        i_c2w, t_c2w = normalize(c2w, c2w)
        inp = {"image": imgs.unsqueeze(0).cuda(), "fxfycxcy": intr.unsqueeze(0).cuda(),
               "c2w": i_c2w.unsqueeze(0).cuda()}
        tgt = {"image": imgs.unsqueeze(0).cuda(), "fxfycxcy": intr.unsqueeze(0).cuda(),
               "c2w": t_c2w.unsqueeze(0).cuda(),
               "index": torch.arange(len(imgs)).view(1, -1, 1).cuda()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(inp, tgt, eval_mode=True)
        r = out.render.float()[0]
        t = imgs.cuda()

        full, valid, vc = [], [], []
        for i in range(n_real):
            full.append(psnr(r[i], t[i]))
            l, rr = bounds[i]
            valid.append(psnr(r[i][:, l:rr], t[i][:, l:rr]))
            # 有效区再裁 10% 边（按有效区自身尺寸算，不能按全图宽算，
            # 否则 letterbox 的 544 宽有效区会被裁成负宽度 → 空切片 → nan）
            w = rr - l
            ch = int(RH * 0.1)
            cw = int(w * 0.1)
            if w - 2 * cw > 8 and RH - 2 * ch > 8:
                # r[i] 形状是 (3, H, W)：h 是第 1 维（索引 1），w 是第 2 维。
                # 漏掉前导 `:` 会把 C 维当 h 维切，切出 0 高张量 → nan。
                vc.append(psnr(r[i][:, ch:RH - ch, l + cw:rr - cw],
                               t[i][:, ch:RH - ch, l + cw:rr - cw]))
        full_m, valid_m = np.mean(full), np.mean(valid)
        vc_m = float(np.mean(vc)) if vc else float("nan")
        rows.append((mode, full_m, valid_m, vc_m))
        print(f"[{mode:<11}] full {full_m:6.3f}  valid {valid_m:6.3f}  "
              f"valid-c {vc_m:6.3f}")

    print("\n=== 严格对比（只看 valid / valid-c）===")
    base = {r[0]: r for r in rows}
    for mode, f, v, c in sorted(rows, key=lambda x: -x[3]):
        d = c - base["stretch"][3]
        flag = "✅" if mode != "stretch" and d > 0.2 else ("—" if mode == "stretch" else "❓")
        print(f"  {flag} {mode:<11} valid-c {c:6.3f}  vs stretch {d:+.3f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
