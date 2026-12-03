#!/usr/bin/env python3
"""1-a 全场景渲染对照图：31 场景 x (GT + 各 ckpt 渲染)。

数据来源 = 原生评测器 `evaluate_stage1_native.py` 在 H100 上的产物：
    renders_1a/ckpt_XXXX/run_XXXX/000001_<hash>/rendering/*.png
    renders_1a/ckpt_XXXX/run_XXXX/000001_<hash>/target/*.png
    renders_1a/ckpt_XXXX/run_XXXX/000001_<hash>/metrics.json

图内只做像素级拼接与标注，**不重算任何指标**：
每个场景的 PSNR 直接读 metrics.json，避免"图上的数字"与"表里的数字"两套口径。

输出：
    fig1_all_scenes_grid.png   31 行 x 4 列总览（GT / 5K / 10K / 12K），用于纵览
    fig1_scene_<idx>_<hash>.png 单场景放大图（8 个 target 视角全给）
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

CKPT_ORDER = [
    ("ckpt_0000000000005000", "5K"),
    ("ckpt_0000000000010000", "10K"),
    ("ckpt_0000000000012000", "12K"),
]


def _pick_cjk_font() -> str | None:
    """返回可用于中文的字体名。

    两个来源，必须都试：
    1) 系统已注册字体（Linux 装了 Noto CJK 的情况）；
    2) Windows 字体文件直接注册 —— WSL 下 fontconfig 看不到 /mnt/c/Windows/Fonts，
       只靠 fontManager.ttflist 探测会得到空集，中文全变方块。
    找不到就返回 None，由调用方决定是否降级，不允许静默出方块图。
    """
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Zen Hei"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name

    win_fonts = [
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/mnt/c/Windows/Fonts/msyhbd.ttc"),
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
    ]
    for fp in win_fonts:
        if fp.exists():
            try:
                font_manager.fontManager.addfont(str(fp))
                registered = {f.name for f in font_manager.fontManager.ttflist}
                for name in candidates:
                    if name in registered:
                        return name
                # addfont 成功但名字不在候选里时，直接取该文件注册出的家族名
                for f in font_manager.fontManager.ttflist:
                    if str(fp) in f.fname or Path(f.fname).name == fp.name:
                        return f.name
            except Exception:
                continue
    return None


def find_run(ckpt_dir: Path) -> Path:
    runs = sorted([p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("run_")])
    if len(runs) != 1:
        raise RuntimeError(f"{ckpt_dir} 期望恰好 1 个 run_*，实际 {len(runs)}：{[r.name for r in runs]}")
    return runs[0]


def list_scenes(run_dir: Path) -> list[Path]:
    scenes = sorted([p for p in run_dir.iterdir() if p.is_dir()])
    if not scenes:
        raise RuntimeError(f"{run_dir} 下没有场景目录")
    return scenes


def load_metrics(scene_dir: Path) -> float:
    """读该场景 PSNR 均值；评测器已写入 metrics.json，此处只取值不重算。

    实际结构是 {"summary": {"psnr": ...}, "per_view": [...]}，故必须在 summary 里取；
    若只在顶层找 psnr 会漏（顶层的 psnr 不存在），不能靠 try 多个 key 蒙对。
    """
    return _load_summary(scene_dir)["psnr"]


def _load_summary(scene_dir: Path) -> dict:
    p = scene_dir / "metrics.json"
    if not p.exists():
        raise RuntimeError(f"缺 metrics.json: {scene_dir}")
    d = json.loads(p.read_text(encoding="utf-8"))
    summary = d.get("summary")
    if not isinstance(summary, dict):
        raise RuntimeError(f"metrics.json 缺 summary 段，实际顶层键：{list(d)}")
    if "psnr" not in summary:
        raise RuntimeError(f"summary 里没有 psnr，实际键：{list(summary)}")
    summary = dict(summary)
    summary["_psnr"] = float(summary["psnr"])
    return summary


def load_view_frames(scene_dir: Path) -> list[int]:
    """PNG 文件名是 0..N-1 的顺序索引，但每张图对应的真实帧号在 per_view[i].view。

    图上标 v0/v1 会让人误以为视频只有 8 帧，所以必须拿真实帧号。
    """
    p = scene_dir / "metrics.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    per_view = d.get("per_view")
    if not isinstance(per_view, list) or not per_view:
        raise RuntimeError(f"metrics.json 缺 per_view: {scene_dir}")
    frames = []
    for i, v in enumerate(per_view):
        if "view" not in v:
            raise RuntimeError(f"per_view[{i}] 缺 view 字段：{list(v)}")
        frames.append(int(v["view"]))
    return frames


def scene_hash(scene_dir: Path) -> str:
    m = re.match(r"^(\d{6})_(.+)$", scene_dir.name)
    if not m:
        raise RuntimeError(f"场景目录命名不符合 000001_<hash>：{scene_dir.name}")
    return m.group(2)


def scene_short(name: str) -> str:
    """场景目录名形如 000001_<hash>，取前 6 位序号。"""
    return name.split("_", 1)[0]


def name_hash(name: str) -> str:
    """同 scene_hash，但入参是目录名字符串。"""
    m = re.match(r"^(\d{6})_(.+)$", name)
    if not m:
        raise RuntimeError(f"场景目录命名不符合 000001_<hash>：{name}")
    return m.group(2)


def stack_row(images: list[Image.Image]) -> Image.Image:
    w = sum(im.width for im in images)
    h = max(im.height for im in images)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for im in images:
        canvas.paste(im.convert("RGB"), (x, 0))
        x += im.width
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="renders_1a 根目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--view", type=int, default=0, help="总览图用第几个 target 视角（默认 0）")
    ap.add_argument("--grid-cell", type=int, default=96, help="31 行总览每格像素（默认 96）")
    ap.add_argument("--top-n", type=int, default=12, help="额外产出一张最差 N 场景的中等尺寸图（0=不产）")
    ap.add_argument("--top-cell", type=int, default=180, help="最差 N 场景图每格像素（默认 180）")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    font = _pick_cjk_font()
    if not font:
        raise SystemExit(
            "找不到可用中文字体（含 /mnt/c/Windows/Fonts/msyh.ttc）。\n"
            "拒绝在无中文字体时出图——否则标题全变方块，图看着生成了、实则不可读。"
        )
    plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False
    print(f"[info] 字体 = {font}")

    # ---- 建立 (ckpt -> run) 映射并校验场景集合一致 ----
    runs = {}
    for ckpt_name, _label in CKPT_ORDER:
        ckpt_dir = root / ckpt_name
        if not ckpt_dir.exists():
            raise RuntimeError(f"缺 ckpt 目录: {ckpt_dir}")
        runs[ckpt_name] = find_run(ckpt_dir)

    base_scenes = [s.name for s in list_scenes(runs[CKPT_ORDER[0][0]])]
    for ckpt_name, _ in CKPT_ORDER[1:]:
        other = [s.name for s in list_scenes(runs[ckpt_name])]
        if other != base_scenes:
            only_a = set(base_scenes) - set(other)
            only_b = set(other) - set(base_scenes)
            raise RuntimeError(
                f"{ckpt_name} 场景集合与 5K 不一致；仅5K有={sorted(only_a)[:5]} 仅本ckpt有={sorted(only_b)[:5]}"
            )

    n = len(base_scenes)
    print(f"[info] 场景数 = {n}，ckpt 数 = {len(CKPT_ORDER)}")

    # ---- 收集每个场景的 PSNR（用于图内标注与排序） ----
    psnr = {ckpt: {} for ckpt, _ in CKPT_ORDER}
    for ckpt_name, _label in CKPT_ORDER:
        for s in base_scenes:
            psnr[ckpt_name][s] = load_metrics(runs[ckpt_name] / s)

    last_ckpt = CKPT_ORDER[-1][0]
    ordered = sorted(base_scenes, key=lambda s: psnr[last_ckpt][s])  # 由差到好

    # ---- 单场景放大图：8 个 target 视角全给 ----
    labels = [lb for _, lb in CKPT_ORDER]
    for rank, s in enumerate(ordered, 1):
        ref_dir = runs[CKPT_ORDER[0][0]] / s
        frames = load_view_frames(ref_dir)
        n_view = len(frames)
        pngs = sorted((ref_dir / "target").glob("*.png"))
        if len(pngs) != n_view:
            raise RuntimeError(f"{ref_dir}/target 图数 {len(pngs)} != per_view 数 {n_view}")
        for ckpt_name, _ in CKPT_ORDER:
            cnt = len(sorted((runs[ckpt_name] / s / "rendering").glob("*.png")))
            if cnt != n_view:
                raise RuntimeError(f"{ckpt_name}/{s} 渲染数 {cnt} != GT 数 {n_view}")

        fig, axes = plt.subplots(n_view, 5, figsize=(5 * 2.0, n_view * 2.05), squeeze=False)
        col_titles = ["GT"] + labels + [f"|GT-{labels[-1]}|"]
        for vi in range(n_view):
            gt = Image.open(ref_dir / "target" / f"{vi}.png").convert("RGB")
            ims = [gt] + [
                Image.open(runs[c] / s / "rendering" / f"{vi}.png").convert("RGB") for c, _ in CKPT_ORDER
            ]
            for ci, im in enumerate(ims):
                ax = axes[vi][ci]
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                if vi == 0:
                    ax.set_title(col_titles[ci], fontsize=11)
                if ci == 0:
                    ax.set_ylabel(f"frame {frames[vi]}", fontsize=9)
            # diff 列（GT 与最后一档的绝对差）
            a = np.asarray(gt, dtype=np.float32) / 255.0
            b = np.asarray(ims[-1], dtype=np.float32) / 255.0
            ax = axes[vi][4]
            ax.imshow(np.abs(a - b), cmap="magma", vmin=0, vmax=0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if vi == 0:
                ax.set_title(col_titles[4], fontsize=11)

        ps = "  ".join(f"{lb}={psnr[c][s]:.2f}" for c, lb in CKPT_ORDER)
        fig.suptitle(
            f"scene #{rank}/{n}  {scene_short(ref_dir.name)}  {scene_hash(ref_dir)[:12]}…   {ps} dB",
            fontsize=12,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        outp = out / f"fig1_scene_{rank:02d}_{scene_short(ref_dir.name)}_{scene_hash(ref_dir)[:8]}.png"
        fig.savefig(outp, dpi=110)
        plt.close(fig)
        print(f"  [scene] {outp.name}")

    # ---- 总览：每行 = 一个场景，列 = GT / 5K / 10K / 12K ----
    if not 0 <= args.view < len(load_view_frames(runs[CKPT_ORDER[0][0]] / ordered[0])):
        raise SystemExit(f"--view {args.view} 越界：总共 8 个 target 视角（0-7）")
    v = args.view

    def _render_grid(sub_ordered: list[str], cell: int, fname: str, title_suffix: str) -> None:
        rows = []
        for s in sub_ordered:
            ref = runs[CKPT_ORDER[0][0]] / s
            ims = [Image.open(ref / "target" / f"{v}.png").convert("RGB")]
            ims += [Image.open(runs[c] / s / "rendering" / f"{v}.png").convert("RGB") for c, _ in CKPT_ORDER]
            ims = [im.resize((cell, cell), Image.LANCZOS) for im in ims]
            rows.append((s, stack_row(ims)))

        # 行高按 cell 等比，保证 4*cell 宽 + 左侧标注不被压扁
        row_in = cell / 100.0
        fig, axes = plt.subplots(
            len(rows), 1, figsize=(4 * row_in + 1.5, max(3, len(rows) * row_in)), squeeze=False
        )
        for i, (s, im) in enumerate(rows):
            ax = axes[i][0]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ps = " ".join(f"{lb}={psnr[c][s]:.1f}" for c, lb in CKPT_ORDER)
            ax.set_ylabel(
                f"#{i+1} {scene_short(s)}\n{ps}",
                fontsize=max(5.5, cell / 14), rotation=0, ha="right", va="center", labelpad=cell / 3,
            )
        axes[0][0].set_title(
            f"GT | " + " | ".join(labels) + f"   ({title_suffix}, target view v{v})", fontsize=11
        )
        fig.tight_layout(rect=(0, 0, 1, 0.997))
        outp = out / fname
        fig.savefig(outp, dpi=200)
        plt.close(fig)
        print(f"  [grid]  {fname}  {len(rows)} rows  cell={cell}px")

    _render_grid(ordered, args.grid_cell, "fig1_all_scenes_grid.png", f"all {len(ordered)} scenes")
    if args.top_n > 0:
        # 由差到好取前 N 个：最差的场景最能暴露问题，汇报时比随机挑更有说服力
        _render_grid(ordered[: args.top_n], args.top_cell, f"fig1_worst{args.top_n}_grid.png",
                     f"worst {args.top_n} of {len(ordered)}")

    # ---- 落一份清单，便于复核 ----
    manifest = {
        "n_scenes": n,
        "ckpts": [{"dir": c, "label": lb, "psnr_mean": sum(psnr[c].values()) / n} for c, lb in CKPT_ORDER],
        "order_worst_to_best": [
            {"rank": i + 1, "scene": s, "idx": scene_short(s), "hash": name_hash(s),
             "psnr": {lb: psnr[c][s] for c, lb in CKPT_ORDER}}
            for i, s in enumerate(ordered)
        ],
    }
    (out / "fig1_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
