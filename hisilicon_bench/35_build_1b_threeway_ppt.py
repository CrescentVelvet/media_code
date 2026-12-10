#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""35 号：海思 / 官方 Stage-1 s1_p / 自训 1-b 三方对比 PPT 构建。

## 页序（39 页）
  P01        封面
  P02        平均 PSNR（整页插图）
  P03        逐样例折线（整页插图）
  P04        差距定位（已排除 / 仍存疑）
  P05-P38    34 个样例，每页三个算法内插轨迹视频
  P39        结论

## 与 29 号的关系
复用 29 号的 `_slidep_cmd` / `slidep` / `slidep_append` 与视频几何算法，
**不复制 slidep 调用与 add_movie 逻辑**（那份踩过「新建页再重排导致视频全跑到末尾」
与「第三列右缘超画布 22pt」两个坑）。

## 视频来源
- 海思 / 官方 s1_p：**复用** `threeway_video/case<N>/{hisi,fs224}`（不重渲）
- 自训 1-b：`threeway_1b_video/case<N>/my1b`（76/77 号新渲）

## DSL 坐标换算
DSL 画布 1280×720，slidep 成品实测 **960×540 pt（×0.75）**。
`add_movie` 吃成品坐标，所以 DSL 里的 x 必须 ×0.75。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module

_b = import_module("29_build_threeway_ppt")
slidep, slidep_append = _b.slidep, _b.slidep_append

# 视频臂：(源目录名, 标签, 说明, 颜色)
ARMS = [
    ("hisi", "海思竞品", "704 × 704 输入", (217, 83, 79)),
    ("fs224", "官方 Stage-1", "224 × 224 输入 · 输入位姿 JSON", (30, 79, 168)),
    ("my1b", "自训 1-b", "224 × 224 输入 · 70K 权重", (194, 87, 10)),
]


def hexs(rgb):
    return "%02X%02X%02X" % rgb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--src-dir", required=True, help="已生成 39 个 .slide 的目录")
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--vid-root-old", required=True, help="threeway_video 根（hisi/fs224）")
    ap.add_argument("--vid-root-new", required=True, help="threeway_1b_video 根（my1b）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int, default=34)
    a = ap.parse_args()

    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if a.expect and len(rows) != a.expect:
        sys.exit("❌ 期望 %d 例，实得 %d" % (a.expect, len(rows)))
    rows.sort(key=lambda r: int("".join(c for c in r["case"] if c.isdigit()) or 0))
    print("📊 %d 例" % len(rows))

    src = Path(a.src_dir)
    order = (["p01.slide", "p02.slide", "p03.slide", "p04.slide"]
             + ["c%02d.slide" % i for i in range(1, len(rows) + 1)]
             + ["z99.slide"])
    missing = [n for n in order if not (src / n).is_file()]
    if missing:
        sys.exit("❌ 缺 DSL：%s" % missing[:6])

    out = Path(a.out)
    if out.exists():
        out.unlink()
    print("🏗  创建空白 PPT")
    r = slidep("create", str(out))
    if r.returncode != 0:
        sys.exit("❌ slidep create 失败：%s\n%s" % (r.stdout, r.stderr))

    # ⚠️ 顺序 append，**不带 --page-index**（那个是覆盖语义，曾导致整页错位）
    for i, name in enumerate(order):
        if not slidep_append(out, src / name):
            sys.exit("❌ 第 %d 页（%s）失败" % (i + 1, name))
        if (i + 1) % 10 == 0:
            print("  ... %d/%d 静态页" % (i + 1, len(order)))

    prs = Presentation(str(out))
    print("📄 slidep 阶段完成：%d 页" % len(prs.slides))

    def _slide_text(s):
        return " ".join(sh.text_frame.text for sh in s.shapes
                        if sh.has_text_frame and sh.text_frame.text)

    # 按页内文本定位 case 页（不用「总页数 − case 数」推算，会偏页）
    case_pages = {}
    for i, s in enumerate(prs.slides):
        t = _slide_text(s)
        for r in rows:
            if t.startswith(r["case"] + "\u3000三方内插轨迹视频"):
                case_pages[r["case"]] = i
    miss = [r["case"] for r in rows if r["case"] not in case_pages]
    if miss:
        sys.exit("❌ 找不到 case 页：%s" % miss)

    # ---- 三列几何（pt，成品画布 960×540）
    # 约束：2*MARGIN + 3*W + 2*GAP = 960 → MARGIN=16, GAP=10, W=302.667
    # 右缘 = 16 + 3*302.667 + 2*10 = 944，右侧余 16（与左边距对称）
    # 旧值 XS=[12,338,664] W=318 会让第三列右缘落到 982（超画布 22pt）
    SLIDE_W, SLIDE_H = 960.0, 540.0
    MARGIN, GAP = 16.0, 10.0
    VID_W = (SLIDE_W - 2 * MARGIN - 2 * GAP) / 3.0
    VID_H = VID_W
    TEXT_BOTTOM = 118.0
    VID_TOP = TEXT_BOTTOM + (SLIDE_H - TEXT_BOTTOM - VID_H) / 2.0
    XS = [MARGIN + j * (VID_W + GAP) for j in range(3)]
    assert XS[-1] + VID_W <= SLIDE_W - MARGIN + 1e-6, "视频超出画布右缘"
    assert VID_TOP + VID_H <= SLIDE_H, "视频超出画布下缘"

    n_movie, n_miss = 0, 0
    for idx, r in enumerate(rows):
        case = r["case"]
        slide = prs.slides[case_pages[case]]
        for j, (arm, _, _, _rgb) in enumerate(ARMS):
            root = Path(a.vid_root_new) if arm == "my1b" else Path(a.vid_root_old)
            mp4 = root / case / arm / "walkthrough.mp4"
            poster = root / case / arm / "frames" / "frame_0000.png"
            if not mp4.exists():
                print("  ⚠️ %s/%s 缺视频" % (case, arm))
                n_miss += 1
                continue
            slide.shapes.add_movie(
                str(mp4), Pt(XS[j]), Pt(VID_TOP), Pt(VID_W), Pt(VID_H),
                poster_frame_image=str(poster) if poster.exists() else None,
                mime_type="video/mp4")
            n_movie += 1
        if (idx + 1) % 10 == 0:
            print("  ... %d/%d 视频页" % (idx + 1, len(rows)))

    print("📄 视频叠加：%d 个 mp4（缺 %d）" % (n_movie, n_miss))
    if n_miss:
        sys.exit("❌ 有 %d 个视频缺失，不出成品" % n_miss)

    prs.save(str(out))

    # zip 去重（python-pptx 可能写重复 part）
    with zipfile.ZipFile(out) as z:
        seen, items = set(), []
        for it in z.infolist():
            if it.filename not in seen:
                seen.add(it.filename)
                items.append((it, z.read(it.filename)))
    with zipfile.ZipFile(out, "w") as z:
        for it, data in items:
            z.writestr(it, data)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert len(names) == len(set(names)), "仍有重复条目"
        assert z.testzip() is None, "zip 损坏"
        mp4s = [n for n in names if n.endswith(".mp4")]
    print("🎉 %s  %.1f MB  %d 页  内嵌 mp4 %d 个"
          % (out, out.stat().st_size / 1e6, len(prs.slides), len(mp4s)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
