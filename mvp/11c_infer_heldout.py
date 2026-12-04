#!/usr/bin/env python3
"""8 视角输入 + 2 视角 held-out target：按官方口径测 gs 的真实价值。

为什么必须补这一组：

主榜与 11b 的 PSNR 只算**输入视角的重建误差**（input-view reconstruction）。
MVP 的跨视角融合（stage2/stage3 的 PROPE attention）收益主要体现在**新视角**上；
在已观测视角上，融合反而会把邻视角信息灌进来做平滑，压低单视角细节。

实测 8 视角、等间隔子集、5 例：
    gs=1 28.288 > gs=2 26.394 > gs=4 23.881 > gs=8 22.413     ← input-view，完全单调下降

若就此得出「gs=4 有害」，与官方（训练/推理都是 gs=4）矛盾。真正要看的是
**held-out target 上 gs 是否反向**——那才是跨视角融合应该发挥作用的场景。

做法（复刻官方 `inference.py` 的 input/target 切分，`dataset.py` 的 target 相机不参与归一化拟合）：
  1. 取 8 个 input 视角 + 2 个 target 视角（每例 10 视角全用上）；
  2. 用 **input 的 8 个相机**做场景归一化（与 11_infer_case 完全一致），再把
     归一化变换同样作用到 target 相机上；
  3. 只用 8 张图 + 8 个相机前馈，得到高斯；
  4. 在 2 个 target 位姿上渲染 704²，与那 2 张 GT 算 PSNR。
  5. 同一模型分别跑 gs∈{2,4}，其余完全一致。

Env vars:
  CASE_DIR  OUT_DIR  MVP_GROUP_SIZE  IN_VIEWS  TARGET_VIEWS
  （IN_VIEWS / TARGET_VIEWS 为逗号分隔的 frames 索引）
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import PIL.Image as Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "_infer", os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_infer_case.py"))
_infer = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_infer)

MVP_REPO = os.environ.get("MVP_REPO", "/mnt/c/code/MVP")
SRC_DIR = os.environ.get("SRC_DIR", "")
CASE_DIR = SRC_DIR or os.environ.get("CASE_DIR", "")
OUT_DIR = os.environ.get("OUT_DIR", "")
WEIGHT = os.environ.get("MVP_WEIGHT", os.path.expanduser("~/model/mvp/mvp.pt"))
RENDER_SIZE = int(os.environ.get("RENDER_SIZE", "704"))
IN_H = int(os.environ.get("MVP_INPUT_H", "544"))
IN_W = int(os.environ.get("MVP_INPUT_W", "960"))
GROUP_SIZE = int(os.environ.get("MVP_GROUP_SIZE", "4"))
BG = float(os.environ.get("BG", "1.0"))
IN_VIEWS = [int(x) for x in os.environ.get("IN_VIEWS", "0,1,3,4,5,6,8,9").split(",")]
TARGET_VIEWS = [int(x) for x in os.environ.get("TARGET_VIEWS", "2,7").split(",")]

if MVP_REPO not in sys.path:
    sys.path.insert(0, MVP_REPO)


def load_split(src_dir, cams_dir, in_h, in_w, in_views, target_views):
    """读相机 + 图片，按 input/target 分开，归一化只用 input 拟合。

    与 11_infer_case.load_case 的唯一差别：target 相机不参与 pos_avg / 朝向 / 尺度
    的拟合，但**施加同一套变换**（官方 dataset.py 也是 target 沿用 input 的变换）。
    """
    cams_path = os.path.join(cams_dir, "cameras_mvp.json")
    if not os.path.exists(cams_path):
        sys.exit(f"❌ 缺 {cams_path}")
    blob = json.load(open(cams_path, encoding="utf-8"))
    frames = blob["frames"]
    src_h, src_w = int(frames[0]["h"]), int(frames[0]["w"])

    def pack(idxs):
        imgs, intrs, c2ws, gts, names = [], [], [], [], []
        for i in idxs:
            fr = frames[i]
            p = os.path.join(src_dir, fr["file_path"])
            raw = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            gts.append(raw)
            names.append(os.path.basename(fr["file_path"]))
            img = np.asarray(Image.fromarray(raw).resize((in_w, in_h), Image.LANCZOS),
                             dtype=np.float32) / 255.0
            imgs.append(torch.from_numpy(img).permute(2, 0, 1))
            intrs.append([fr["fx"] * in_w / src_w, fr["fy"] * in_h / src_h,
                          fr["cx"] * in_w / src_w, fr["cy"] * in_h / src_h])
            c2ws.append(np.linalg.inv(np.asarray(fr["w2c"], dtype=np.float64)))
        return (torch.stack(imgs, 0), torch.tensor(intrs, dtype=torch.float32),
                torch.tensor(np.stack(c2ws), dtype=torch.float32),
                np.stack(gts), names)

    in_img, in_intr, in_c2w, in_gt, in_names = pack(in_views)
    tg_img, tg_intr, tg_c2w, tg_gt, tg_names = pack(target_views)

    # 复刻 dataset.py:203-224，**只用 input 相机**拟合变换
    import torch.nn.functional as F
    pos_avg = in_c2w[:, :3, 3].mean(0)
    fwd = F.normalize(in_c2w[:, :3, 2].mean(0), dim=0)
    down = in_c2w[:, :3, 1].mean(0)
    down = F.normalize(down - down.dot(fwd) * fwd, dim=0)
    right = torch.linalg.cross(down, fwd)
    mat = torch.eye(4)
    mat[:3, 0], mat[:3, 1], mat[:3, 2], mat[:3, 3] = right, down, fwd, pos_avg
    inv = torch.linalg.inv(mat).unsqueeze(0)
    scale = 1.0 / float((inv @ in_c2w)[:, :3, 3].abs().max())

    def norm(c):
        o = (inv @ c).clone()
        o[:, :3, 3] *= scale
        return o

    return (in_img, in_intr, norm(in_c2w), in_gt, in_names,
            tg_img, tg_intr, norm(tg_c2w), tg_gt, tg_names)


@torch.no_grad()
def main() -> int:
    if not CASE_DIR or not OUT_DIR:
        sys.exit("❌ 需要 CASE_DIR 与 OUT_DIR")
    case_name = os.path.basename(CASE_DIR.rstrip("/"))
    v = len(IN_VIEWS)
    print(f"🚀 [11c] {case_name}  input={IN_VIEWS} target={TARGET_VIEWS} gs={GROUP_SIZE}")

    (in_img, in_intr, in_c2w, in_gt, in_names,
     tg_img, tg_intr, tg_c2w, tg_gt, tg_names) = load_split(
        CASE_DIR, OUT_DIR, IN_H, IN_W, IN_VIEWS, TARGET_VIEWS)

    from model.mvp import MVPModel
    model = MVPModel(_infer.build_config(GROUP_SIZE)).cuda()
    ck = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    model.load_state_dict(ck.get("ema", ck), strict=False)
    model.eval()

    batch = {"image": in_img.unsqueeze(0).cuda(),
             "fxfycxcy": in_intr.unsqueeze(0).cuda(),
             "c2w": in_c2w.unsqueeze(0).cuda()}
    t0 = time.time()
    gauss = _infer.extract_gaussians(model, batch)
    print(f"  ⏱️  前向 {time.time() - t0:.1f}s")

    intr_704 = _infer.scale_intr(tg_intr, IN_W, IN_H, RENDER_SIZE, RENDER_SIZE).cuda()
    # render_at 内部直接拿 c2w 建 w2c，必须是 CUDA tensor（11_infer_case 里
    # b_c2w 取自已 .cuda() 的 batch，天然满足；这里 target 相机是单独打包的）
    rgbs, alphas = _infer.render_at(model, gauss, tg_c2w.cuda(), intr_704,
                                    RENDER_SIZE, RENDER_SIZE)
    r_np = np.clip(rgbs.cpu().numpy() + (1.0 - alphas.cpu().numpy())[:, None] * BG, 0, 1)

    os.makedirs(os.path.join(OUT_DIR, "render"), exist_ok=True)
    per_view = {}
    for i, fn in enumerate(tg_names):
        gt = tg_gt[i].astype(np.float32) / 255.0
        r = r_np[i].transpose(1, 2, 0)
        p = _infer.psnr(r, gt)
        per_view[fn[:-4]] = p
        Image.fromarray((r * 255).astype(np.uint8)).save(
            os.path.join(OUT_DIR, "render", fn))
        print(f"  ✅ target {fn[:-4]}: PSNR {p:.3f}  alpha={alphas[i].mean():.4f}")

    mean = float(np.mean(list(per_view.values())))
    summary = {
        "case": case_name, "model": "mvp", "tag": "mvp8t",
        "mode": "heldout_target", "group_size": GROUP_SIZE,
        "resolution": [RENDER_SIZE, RENDER_SIZE],
        "input_resolution": [IN_W, IN_H],
        "in_views": IN_VIEWS, "target_views": TARGET_VIEWS,
        "n_input": v, "n_target": len(TARGET_VIEWS),
        "alpha_mean": float(alphas.cpu().numpy().mean()),
        "psnr_per_view": per_view, "psnr_target_mean": mean,
        "note": "8 input views + 2 held-out target views; 与官方 num_target_frames 口径一致",
    }
    with open(os.path.join(OUT_DIR, "psnr_target.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  🎉 target mean PSNR {mean:.3f} dB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
