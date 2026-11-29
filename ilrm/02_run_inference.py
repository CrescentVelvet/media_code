#!/usr/bin/env python3
"""在自有 capture（cameras.npz + images/）上跑 iLRM wide 分支前向，出高斯 PLY / 渲染 / 指标。

不经过官方 dataset.py：官方按 dl3dv_eval.txt + kmeans 索引选帧（硬编码在仓库内），
这里直接复刻其输入约定（resize → 相机归一化 → fxfycxcy/c2w），不改官方代码。

Env vars:
  CAP_DIR        采集目录（含 cameras.npz 与 images/）
  SCENE_NAME     场景名（输出用）
  CKPT           wide 分支权重（默认 16 视图）
  ILRM_WIDE_REPO 官方 wide 分支路径
  N_INPUT        输入视图数（默认 12；16 视图权重训练时见 16）
  TARGET_IDX     目标帧索引，逗号分隔；空则用剩余帧
  RESIZE_H/W     输出分辨率（默认 544/960，需能被 16 整除；官方 540 会 round 到 544）
  CROP_MODE      anchor = 等比缩放后按 CROP_ANCHOR_Y 裁切（默认 0.5 等价 center）；
                 center = 同上（anchor 固定 0.5）；stretch = 直接拉伸
  OUT            输出目录
  SAVE_PLY       1/0
  SAVE_AMP       1/0（bf16 autocast）
  FACE_BOX_JSON  人脸框 json（06_face_roi.py 产出）；存在则额外报人脸 ROI 指标
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict

CAP_DIR = os.environ["CAP_DIR"]
SCENE_NAME = os.environ.get("SCENE_NAME", Path(CAP_DIR).name)
ILRM_WIDE_REPO = os.environ.get("ILRM_WIDE_REPO", str(Path.home() / "repos/iLRM-wide"))
CKPT = os.environ.get("CKPT", str(Path.home() / "model/ilrm/ilrm_undistort_dl3dv_16view.pt"))
N_INPUT = int(os.environ.get("N_INPUT", "12"))
TARGET_IDX = os.environ.get("TARGET_IDX", "")
RESIZE_H = int(os.environ.get("RESIZE_H", "544"))
RESIZE_W = int(os.environ.get("RESIZE_W", "960"))
CROP_MODE = os.environ.get("CROP_MODE", "anchor")
# 纵向锚点：0=保留画面顶部（人物场景保脸），0.5=中心，1=底部
CROP_ANCHOR_Y = float(os.environ.get("CROP_ANCHOR_Y", "0.5"))
OUT = os.environ.get("OUT", str(Path.home() / "output/ilrm_results" / SCENE_NAME))
SAVE_PLY = os.environ.get("SAVE_PLY", "1") == "1"
SAVE_AMP = os.environ.get("SAVE_AMP", "1") == "1"
RENDER_CHUNK = int(os.environ.get("RENDER_CHUNK", "4"))
FACE_BOX_JSON = os.environ.get("FACE_BOX_JSON", os.path.join(CAP_DIR, "face_boxes.json"))

sys.path.insert(0, ILRM_WIDE_REPO)
import cv2  # noqa: E402
from ilrm import IterativeLRM  # noqa: E402


def load_capture(cap_dir):
    """读 cameras.npz（c2w OpenCV 约定 + 3x3 K）与 images/。"""
    d = np.load(os.path.join(cap_dir, "cameras.npz"))
    c2w = d["c2w"].astype(np.float32)
    K = d["intrinsics"].astype(np.float32)
    if "names" in d.files:
        names = [str(n) for n in d["names"]]
    else:
        names = sorted(
            p.name for p in Path(cap_dir, "images").iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
    return c2w, K, names


def resize_anchor_crop(img, K, out_h, out_w, anchor_y=0.5):
    """等比缩放 + 按 anchor_y 纵向裁切（0=顶 / 0.5=中 / 1=底），同步更新 K。

    竖图转 16:9 时中心裁切会砍掉画面 58% 的纵向内容（头顶、脸、脚），
    人物场景必须用 anchor_y=0 才能保住头部。
    """
    h, w = img.shape[:2]
    s = max(out_h / h, out_w / w)
    nh, nw = int(round(h * s)), int(round(w * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    y0 = int(round((nh - out_h) * float(np.clip(anchor_y, 0.0, 1.0))))
    x0 = max(0, (nw - out_w) // 2)
    img = img[y0:y0 + out_h, x0:x0 + out_w]
    if img.shape[0] != out_h or img.shape[1] != out_w:  # 极端比例兜底
        img = np.pad(img, ((0, out_h - img.shape[0]), (0, out_w - img.shape[1]), (0, 0)), mode="edge")
    K2 = K.copy()
    K2[0, 0] *= s
    K2[1, 1] *= s
    K2[0, 2] = K[0, 2] * s - x0
    K2[1, 2] = K[1, 2] * s - y0
    return img, K2


def resize_stretch(img, K, out_h, out_w):
    h, w = img.shape[:2]
    img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    K2 = K.copy()
    K2[0, 0] *= out_w / w
    K2[1, 1] *= out_h / h
    K2[0, 2] *= out_w / w
    K2[1, 2] *= out_h / h
    return img, K2


def normalize_cameras(c2w):
    """与官方 dataset.py 一致：对齐到平均位姿，再把最大相机距离缩放到 1。输入 (V,4,4)。"""
    pos = c2w[:, :3, 3].mean(0)
    fwd = c2w[:, :3, 2].mean(0)
    down = c2w[:, :3, 1].mean(0)
    fwd = F.normalize(fwd, dim=0)
    down = F.normalize(down - down.dot(fwd) * fwd, dim=0)
    right = torch.cross(down, fwd, dim=0)
    m = torch.stack([right, down, fwd, pos], dim=1)
    m = torch.cat([m, torch.tensor([[0, 0, 0, 1]], dtype=torch.float32)], dim=0)
    m_inv = torch.inverse(m)
    c2w = torch.matmul(m_inv.unsqueeze(0), c2w)
    scale = 1.0 / c2w[:, :3, 3].abs().max()
    c2w = c2w.clone()
    c2w[:, :3, 3] *= scale
    return c2w[None]


def to_fxfycxcy(K):
    return torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=torch.float32)


def save_ply(path, g):
    """存 3DGS PLY（SH degree 0）。坐标是归一化世界系（最大相机距离=1），不是米制。"""
    from plyfile import PlyData, PlyElement

    xyz = g["xyz"][0].float().cpu().numpy()
    feat = g["feature"][0].float().cpu().numpy().reshape(-1, 3)
    opac = g["opacity"][0].float().cpu().squeeze(-1).numpy()
    scale = g["scale"][0].float().cpu().numpy()
    rot = F.normalize(g["rotation"][0].float(), p=2, dim=-1).cpu().numpy()

    n = xyz.shape[0]
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("nx", "f4"), ("ny", "f4"), ("nz", "f4")]
    dtype += [(f"f_dc_{i}", "f4") for i in range(3)]
    dtype += [("opacity", "f4")]
    dtype += [(f"scale_{i}", "f4") for i in range(3)]
    dtype += [(f"rot_{i}", "f4") for i in range(4)]
    arr = np.zeros(n, dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    for i in range(3):
        arr[f"f_dc_{i}"] = feat[:, i]
        arr[f"scale_{i}"] = scale[:, i]
    arr["opacity"] = opac
    for i in range(4):
        arr[f"rot_{i}"] = rot[:, i]
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))
    return n


def main():
    torch.manual_seed(0)
    c2w_np, K_np, names = load_capture(CAP_DIR)
    n_all = len(names)
    if n_all < 2:
        sys.exit("❌ capture 视图数不足")
    n_input = min(N_INPUT, n_all - 1)
    if TARGET_IDX:
        target_idx = [int(x) for x in TARGET_IDX.split(",") if x != ""]
        input_idx = [i for i in range(n_all) if i not in target_idx]
    else:
        input_idx = sorted(set(np.linspace(0, n_all - 1, n_input).round().astype(int).tolist()))
        target_idx = [i for i in range(n_all) if i not in input_idx]

    print(f"🚀 [02] iLRM wide 前向: {SCENE_NAME}")
    print(f"  📁 capture: {CAP_DIR} ({n_all} 视图)")
    print(f"  🎯 input={input_idx} target={target_idx}")
    print(f"  📐 {RESIZE_H}x{RESIZE_W} crop={CROP_MODE}  ckpt={Path(CKPT).name}")

    imgs, intrs, xforms = [], [], []
    for i in range(n_all):
        img = cv2.cvtColor(cv2.imread(os.path.join(CAP_DIR, "images", names[i])), cv2.COLOR_BGR2RGB)
        h0, w0 = img.shape[:2]
        if CROP_MODE == "stretch":
            img, K = resize_stretch(img, K_np[i], RESIZE_H, RESIZE_W)
            xforms.append((RESIZE_W / w0, RESIZE_H / h0, 0.0, 0.0))
        else:
            anchor = 0.5 if CROP_MODE == "center" else CROP_ANCHOR_Y
            img, K = resize_anchor_crop(img, K_np[i], RESIZE_H, RESIZE_W, anchor)
            # 与 resize_anchor_crop 内部保持同一组几何量，供人脸框换算
            s = max(RESIZE_H / h0, RESIZE_W / w0)
            nh, nw = int(round(h0 * s)), int(round(w0 * s))
            y0 = int(round((nh - RESIZE_H) * float(np.clip(anchor, 0.0, 1.0))))
            x0 = max(0, (nw - RESIZE_W) // 2)
            xforms.append((s, s, float(x0), float(y0)))
        imgs.append(torch.from_numpy(img / 255.0).permute(2, 0, 1).float())
        intrs.append(to_fxfycxcy(K))

    image = torch.stack(imgs)[None]
    fxfycxcy = torch.stack(intrs)[None]
    c2w = normalize_cameras(torch.from_numpy(c2w_np).float())

    dev = torch.device("cuda")
    image, fxfycxcy, c2w = image.to(dev), fxfycxcy.to(dev), c2w.to(dev)

    with open(os.path.join(ILRM_WIDE_REPO, "configs/ilrm.yaml")) as f:
        cfg = edict(yaml.safe_load(f))

    model = IterativeLRM(cfg).to(dev)
    if model.load_ckpt(CKPT) is None:
        sys.exit(f"❌ 权重加载失败: {CKPT}")
    model.eval()
    n_param = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  🏋️ loaded {Path(CKPT).name}  params={n_param:.1f}M")

    def pack(idx):
        return {
            "image": image[:, idx],
            "fxfycxcy": fxfycxcy[:, idx],
            "c2w": c2w[:, idx],
            "index": torch.tensor(idx)[None],
            "scene_name": [SCENE_NAME],
        }

    inp, tgt = pack(input_idx), pack(target_idx)
    amp_dtype = torch.bfloat16 if SAVE_AMP else torch.float32

    # finetune=True 让 forward 只出高斯（跳过渲染），随后自己分块渲染，避免 OOM
    gauss = None
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=SAVE_AMP, dtype=amp_dtype):
        res = model(inp, tgt, finetune=True)
        gauss = res.gaussians
        render = model.render(
            gauss["xyz"], gauss["feature"], gauss["scale"], gauss["rotation"], gauss["opacity"],
            tgt["c2w"], tgt["fxfycxcy"], int(RESIZE_W), int(RESIZE_H),
        )  # 官方 rasterization 返回 (B,V,H,W,3)，与 forward 里 permute 成 (B,V,3,H,W)
        render = render.permute(0, 1, 4, 2, 3)
        # 自洽性对照：把输入视角本身当目标渲染（衡量"表示能力上限"，与外推质量分开）
        render_in = model.render(
            gauss["xyz"], gauss["feature"], gauss["scale"], gauss["rotation"], gauss["opacity"],
            inp["c2w"], inp["fxfycxcy"], int(RESIZE_W), int(RESIZE_H),
        ).permute(0, 1, 4, 2, 3)
    gt = tgt["image"].float()
    render = render.clamp(0, 1)
    gt_in = inp["image"].float()
    render_in = render_in.clamp(0, 1)
    # 指标 API 要 (N,3,H,W)，render/gt 是 (1,T,3,H,W)
    render_f = render.reshape(-1, 3, RESIZE_H, RESIZE_W)
    gt_f = gt.reshape(-1, 3, RESIZE_H, RESIZE_W)
    render_in_f = render_in.reshape(-1, 3, RESIZE_H, RESIZE_W)
    gt_in_f = gt_in.reshape(-1, 3, RESIZE_H, RESIZE_W)

    os.makedirs(OUT, exist_ok=True)
    mse = F.mse_loss(render, gt).item()
    psnr = -10 * np.log10(max(mse, 1e-12))
    mse_in = F.mse_loss(render_in, gt_in).item()
    psnr_in = -10 * np.log10(max(mse_in, 1e-12))
    print(f"  ✅ PSNR={psnr:.2f} dB (target {len(target_idx)} 视图, input {len(input_idx)})")
    print(f"  🔎 输入视角自洽 PSNR={psnr_in:.2f} dB（表示能力上限，非外推）")

    # ---- 人脸 ROI：全图 PSNR 被大面积静态背景稀释（本例背景约占 85% 面积），
    #      人脸是人物场景唯一不可替代的判据，必须单独报。
    face_boxes = {}
    face_src = ""
    if os.path.exists(FACE_BOX_JSON):
        with open(FACE_BOX_JSON, encoding="utf-8") as f:
            raw = json.load(f).get("boxes", {})
        for i, n in enumerate(names):
            b = raw.get(n)
            if not b:
                continue
            sx, sy, x0, y0 = xforms[i]
            bx0 = max(0, int(round(b[0] * sx - x0)))
            by0 = max(0, int(round(b[1] * sy - y0)))
            bx1 = min(RESIZE_W, int(round((b[0] + b[2]) * sx - x0)))
            by1 = min(RESIZE_H, int(round((b[1] + b[3]) * sy - y0)))
            if bx1 - bx0 >= 16 and by1 - by0 >= 16:  # 被裁切吃掉的脸不计入
                face_boxes[i] = [bx0, by0, bx1 - bx0, by1 - by0]
        face_src = Path(FACE_BOX_JSON).name

    def roi_psnr(pred, gt_t, idxs, label):
        vals = []
        for k, i in enumerate(idxs):
            b = face_boxes.get(i)
            if b is None:
                continue
            x, y, w, h = b
            m = F.mse_loss(pred[0, k, :, y:y + h, x:x + w], gt_t[0, k, :, y:y + h, x:x + w]).item()
            vals.append(-10 * np.log10(max(m, 1e-12)))
        if not vals:
            print(f"  ⚠️ 人脸 ROI（{label}）：窗口内无有效人脸框")
            return None, 0
        print(f"  🙂 人脸 ROI PSNR（{label}）={np.mean(vals):.2f} dB  见 {len(vals)}/{len(idxs)} 帧")
        return float(np.mean(vals)), len(vals)

    face_in, n_face_in = roi_psnr(render_in, gt_in, input_idx, "输入视角")
    face_tgt, n_face_tgt = roi_psnr(render, gt, target_idx, "留出视角")

    metrics = {
        "scene": SCENE_NAME,
        "ckpt": Path(CKPT).name,
        "n_gaussians": int(gauss["xyz"].shape[1]),
        "n_input": len(input_idx),
        "n_target": len(target_idx),
        "input_idx": input_idx,
        "target_idx": target_idx,
        "resolution": [RESIZE_H, RESIZE_W],
        "crop_mode": CROP_MODE,
        "psnr": float(psnr),
        "mse": mse,
        "psnr_input_views": float(psnr_in),
        "mse_input_views": mse_in,
        "face_box_source": face_src,
        "n_face_boxes": len(face_boxes),
        "face_roi_psnr_input_views": face_in,
        "face_roi_psnr_target_views": face_tgt,
        "n_face_input": n_face_in,
        "n_face_target": n_face_tgt,
        "params_m": n_param,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "torch": torch.__version__,
        "note": "target 为同序列留出帧；基线间距非官方宽基线协议，不与论文表数值直接对比",
    }
    try:
        from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
        ssim = SSIM().to(dev)
        metrics["ssim"] = float(ssim(render_f, gt_f))
        metrics["ssim_input_views"] = float(ssim(render_in_f, gt_in_f))
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ SSIM 跳过: {e}")
    try:
        import lpips
        lp = lpips.LPIPS(net="vgg").to(dev)
        metrics["lpips"] = float(lp(render_f * 2 - 1, gt_f * 2 - 1).mean())
        metrics["lpips_input_views"] = float(lp(render_in_f * 2 - 1, gt_in_f * 2 - 1).mean())
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠️ LPIPS 跳过: {e}")

    tiles_gt, tiles_pr = [], []
    for t in range(len(target_idx)):
        tiles_gt.append((gt[0, t].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
        tiles_pr.append((render[0, t].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8))
    grid = np.concatenate([np.concatenate(tiles_gt, axis=1), np.concatenate(tiles_pr, axis=1)], axis=0)
    cv2.imwrite(os.path.join(OUT, "gt_top_pred_bottom.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    inp_grid = np.concatenate(
        [(image[0, i].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8) for i in input_idx],
        axis=1,
    )
    cv2.imwrite(os.path.join(OUT, "inputs.png"), cv2.cvtColor(inp_grid, cv2.COLOR_RGB2BGR))

    # 输入视角自洽对比（上 GT / 下 渲染），用于区分"表示能力"与"外推能力"
    def to_u8(t):
        return (t.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)

    in_grid = np.concatenate(
        [np.concatenate([to_u8(gt_in[0, i]), to_u8(render_in[0, i])], axis=1) for i in range(len(input_idx))],
        axis=0,
    )
    cv2.imwrite(os.path.join(OUT, "input_view_recon.png"), cv2.cvtColor(in_grid, cv2.COLOR_RGB2BGR))

    # 人脸 ROI 逐帧对照（上 GT / 下 渲染，脸部裁切等比放大）：脸被画成人形色块还是完全消失，这里一眼可见
    if face_boxes:
        tiles = []
        for k, i in enumerate(input_idx):
            b = face_boxes.get(i)
            if b is None:
                continue
            x, y, w, h = b
            g = to_u8(gt_in[0, k, :, y:y + h, x:x + w])
            p = to_u8(render_in[0, k, :, y:y + h, x:x + w])
            hc = 240
            gw = max(1, int(round(g.shape[1] * hc / g.shape[0])))
            tiles.append(np.concatenate([
                cv2.resize(g, (gw, hc), interpolation=cv2.INTER_CUBIC),
                cv2.resize(p, (gw, hc), interpolation=cv2.INTER_CUBIC),
            ], axis=0))
        if tiles:
            cv2.imwrite(os.path.join(OUT, "face_roi_recon.png"),
                        cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR))
            print(f"  💾 人脸逐帧对照: face_roi_recon.png ({len(tiles)} 帧)")

    if SAVE_PLY:
        n = save_ply(os.path.join(OUT, "gaussians.ply"), gauss)
        print(f"  💾 PLY: {n} 高斯")

    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"  💾 {OUT}")
    print("🎉 Done.")


if __name__ == "__main__":
    main()
