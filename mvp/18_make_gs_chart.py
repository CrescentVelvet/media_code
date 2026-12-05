#!/usr/bin/env python3
"""group_size 敏感性的两张配图（PPT 用，白底）。

fig1  gs_sweep10.png    主榜 10 视角口径：gs ∈ {1,2,5,10} 的 MVP 均值 + 与海思交界
fig2  gs_dualview.png   两条口径对照：input-view（降）vs held-out target（持平）

为什么这么画：
  主榜结论 "+0.80 dB" 是在 gs=2 下成立的。官方 gs=4 在 10 视角下不合法（10%4≠0），
  gs=5 是最近合法代理。若把 gs 调到 5，MVP 会掉到 24.22，低于海思 24.59 ——
  这意味着**主榜的领先依赖 gs=2 这一配置偏离**，必须显式画出交叉点。
"""
from __future__ import annotations

import json
import os

from PIL import Image, ImageDraw, ImageFont

MOCA_ROOT = os.environ.get("MOCA_ROOT", os.path.expanduser("~/output/mvp_results"))
OUT = os.environ.get("OUT", "/mnt/d/output/results/mvp_results/figures")

HISI = 24.592
C_MVP, C_HISI = (150, 90, 20), (217, 83, 79)
INK, MUTED, GRID = (26, 34, 48), (139, 151, 168), (232, 236, 242)


def font(sz, bold=True):
    """中文字体回退链。

    历史 bug：这里原来只找 DejaVuSans，而 DejaVu **不含 CJK 字形**，
    图里的中文（「海思」「均值」「视角」）全部渲染成方框乱码。
    DejaVu 只作为最后的兜底（此时必然乱码，但至少不崩）。
    优先用 Windows 微软雅黑，其次 Linux 常见中文字体。
    """
    cands = [
        "/mnt/c/Windows/Fonts/msyhbd.ttc" if bold else "/mnt/c/Windows/Fonts/msyh.ttc",
        "/mnt/c/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold
        else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in cands:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def load_mean(sub, fname="psnr.json", key="psnr_mean"):
    d = os.path.join(MOCA_ROOT, sub)
    if not os.path.isdir(d):
        return None
    vals = []
    for root, _, files in os.walk(d):
        if fname in files:
            j = json.loads(open(os.path.join(root, fname), encoding="utf-8").read())
            vals.append(j[key])
    return sum(vals) / len(vals) if vals else None


def fig_sweep10():
    gs = ["1", "2", "5", "10"]
    subs = {"1": "mvp10g_gs1", "2": "mvp", "5": "mvp10g_gs5", "10": "mvp10g_gs10"}
    vals = [load_mean(subs[g]) for g in gs]
    W, H = 1160, 560
    L, R, T, B = 92, 44, 76, 96
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    f22, f16, f14, f13 = font(22), font(16, False), font(14, False), font(13, False)

    d.text((L, 22), "group_size 敏感性 · 主榜 10 视角口径（704² input-view PSNR）",
           fill=INK, font=f22)

    lo, hi = 22.0, 28.0
    def xy(i, v):
        x = L + i * (W - L - R) / (len(gs) - 1)
        y = T + (hi - v) / (hi - lo) * (H - T - B)
        return x, y

    for v in range(22, 29, 1):
        _, y = xy(0, v)
        d.line([(L, y), (W - R, y)], fill=GRID)
        d.text((52, y - 8), str(v), fill=MUTED, font=f13)

    # 海思基准线
    _, yh = xy(0, HISI)
    for x0 in range(L, W - R, 16):
        d.line([(x0, yh), (min(x0 + 9, W - R), yh)], fill=C_HISI, width=2)
    d.text((W - R - 168, yh - 26), f"海思 {HISI:.2f}", fill=C_HISI, font=f14)

    pts = [xy(i, v) for i, v in enumerate(vals)]
    d.line(pts, fill=C_MVP, width=4)
    for (x, y), v, g in zip(pts, vals, gs):
        d.ellipse([x - 8, y - 8, x + 8, y + 8], fill=C_MVP)
        d.text((x - 16, y - 38), f"{v:.2f}", fill=C_MVP, font=f16)
        d.text((x - 20, H - B + 14), f"gs={g}", fill=INK, font=f16)

    # 官方档位标注
    x05, _ = xy(0.5, lo)
    d.line([(x05, T - 6), (x05, H - B)], fill=(214, 220, 229), width=1)
    d.text((x05 + 8, T - 22), "官方 gs=4 与 10 视角不整除，gs=5 为最近合法代理",
           fill=MUTED, font=f13)

    # 交叉点批注
    x2, y2 = pts[1]
    x5, y5 = pts[2]
    d.line([(x2, y2), (x5, y5)], fill=(240, 200, 200), width=1)
    d.text((L + 10, H - B + 44),
           "gs 1→10 单调下降 3.67 dB；gs=5 起已低于海思 —— 主榜 +0.80 dB 依赖 gs=2 这一配置偏离",
           fill=(160, 30, 30), font=f14)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "gs_sweep10.png")
    cv.save(p)
    print("✅", p, cv.size)


def fig_dual():
    iv = [load_mean(s) for s in ("mvp10g_gs1", "mvp", "mvp10g_gs5", "mvp10g_gs10")]
    t2 = load_mean("mvp8t_gs2", "psnr_target.json", "psnr_target_mean")
    t4 = load_mean("mvp8t_gs4", "psnr_target.json", "psnr_target_mean")
    W, H = 1160, 470
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(cv)
    f22, f16, f14, f13 = font(22), font(16, False), font(14, False), font(13, False)
    d.text((44, 20), "同一权重、两条评测口径：gs 的影响方向相反", fill=INK, font=f22)

    # 左：input-view 柱
    panels = [
        (44, "① input-view 重建（已观测视角）", ["gs1", "gs2", "gs5", "gs10"], iv, 22.0, 28.0, "dB"),
        (620, "② held-out target（8 输入 + 2 留出）", ["gs2", "gs4"], [t2, t4], 15.5, 17.2, "dB"),
    ]
    for x0, title, labels, vals, lo, hi, _ in panels:
        d.text((x0, 84), title, fill=INK, font=f16)
        bw, gap = 92, 30
        base_y = H - 96
        for i, (lab, v) in enumerate(zip(labels, vals)):
            if v is None:
                continue
            bx = x0 + i * (bw + gap)
            h = int((v - lo) / (hi - lo) * 200)
            col = (120, 120, 120) if i == 0 else C_MVP
            d.rectangle([bx, base_y - h, bx + bw, base_y], fill=col)
            d.text((bx + 6, base_y - h - 30), f"{v:.2f}", fill=col, font=f16)
            d.text((bx + 16, base_y + 10), lab, fill=INK, font=f14)
        d.line([(x0, base_y), (x0 + 4 * (bw + gap), base_y)], fill=(200, 205, 214))

    d.text((44, H - 34),
           "已观测视角：gs 越大越差（-1.19 @8视角 / -1.17 @10视角）；"
           "未观测视角：基本持平（+0.06）—— 与官方按 target 评测的口径一致，不是实现错误",
           fill=(70, 80, 96), font=f13)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "gs_dualview.png")
    cv.save(p)
    print("✅", p, cv.size)


if __name__ == "__main__":
    fig_sweep10()
    fig_dual()
