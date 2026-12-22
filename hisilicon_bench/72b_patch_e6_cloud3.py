#!/usr/bin/env python3
"""72b_patch_e6_cloud3.py — 给 E6 六方 PPT 的 34 张「深度 + 单斜侧点云」附页各补一页三视角点云（本机，python-pptx）。

不重新生成整份 deck：直接打开现有 E6 PPT，找到标题含「斜侧点云」的附页（73c 合成图），
在每页后面插入一页 73d 的 *_cloud3.png（右斜侧 / 左斜侧 / 俯视 × B003 / E6，同相机同色标，无 GT）。
原文件先备份到 D:/ppt/_backup/。

用法：
  python 72b_patch_e6_cloud3.py [--ppt D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx]
      [--cloud-dir D:/output/results/hisilicon_bench/vis_cloud3_hisi]
"""
from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from pptx.util import Pt

FONT = "Microsoft YaHei"


def tb(slide, x, y, w, h, text, size, color, bold=False, spacing=1.2):
    box = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Pt(0))
    p = tf.paragraphs[0]
    p.line_spacing = spacing
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = RGBColor.from_string(color)
    rPr = r._r.get_or_add_rPr()
    ea = rPr.makeelement(qn("a:ea"), {"typeface": FONT})
    rPr.append(ea)
    return box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppt", default="D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx")
    ap.add_argument("--cloud-dir", default="D:/output/results/hisilicon_bench/vis_cloud3_hisi")
    a = ap.parse_args()
    ppt = Path(a.ppt)
    cloud = {re.search(r"(case\d+)", p.stem).group(1): p for p in Path(a.cloud_dir).glob("*_cloud3.png")}
    if len(cloud) != 34:
        raise SystemExit(f"❌ 三视角点云应有 34 张，实得 {len(cloud)}")

    bak = Path("D:/ppt/_backup") / f"{ppt.stem}_{time.strftime('%Y%m%d_%H%M')}{ppt.suffix}"
    bak.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ppt, bak)
    prs = Presentation(str(ppt))
    n0 = len(prs.slides)
    layout = prs.slides[0].slide_layout
    targets = []   # (case, slide_index)
    for i, s in enumerate(prs.slides):
        for sh in s.shapes:
            if sh.has_text_frame and "斜侧点云" in sh.text_frame.text:
                m = re.search(r"(case\d+)", sh.text_frame.text)
                if not m:
                    raise SystemExit(f"❌ 第 {i + 1} 页标题里找不到 case 编号")
                targets.append((m.group(1), i))
                break
    if len(targets) != 34:
        raise SystemExit(f"❌ 应有 34 页点云合成图，实得 {len(targets)}")
    # 已补过（存在「三视角」页）则拒绝重复插入
    if any(sh.has_text_frame and "三视角" in sh.text_frame.text for s in prs.slides for sh in s.shapes):
        raise SystemExit("❌ deck 里已有「三视角」页，请从备份重新开始")

    lst = prs.slides._sldIdLst
    for k, (case, idx) in enumerate(targets, start=1):
        s = prs.slides.add_slide(layout)
        bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(0), Pt(0), Pt(960), Pt(540))
        bg.fill.solid()
        bg.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
        bg.line.fill.background()
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(0), Pt(0), Pt(960), Pt(6))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor.from_string("1E4FA8")
        bar.line.fill.background()
        tb(s, 30, 10, 900, 22,
           f"附 {k}（续）· {case} · 三视角高斯中心点云：右斜侧 / 左斜侧 / 俯视 — 上 B003 / 下 E6，"
           "同一列共用相机与色标，红三角为输入相机；无 GT，看浮点与结构差异", 12, "1A2230", True)
        w, h = Image.open(cloud[case]).size
        sc = min(930 / w, 490 / h)
        s.shapes.add_picture(str(cloud[case]), Pt((960 - w * sc) / 2), Pt(40), Pt(w * sc), Pt(h * sc))
        # 把新页移到对应合成图后面（前面已插入 k-1 页，所以目标索引 = idx + k）
        new = lst[-1]
        lst.remove(new)
        lst.insert(idx + k, new)
    try:
        prs.save(str(ppt))
        out = ppt
    except PermissionError:
        # 原文件正被 PowerPoint 打开（D:/ppt 下有 ~$ 锁文件）时另存，不碰正在编辑的文件
        out = ppt.with_name(ppt.stem + "-三视角点云" + ppt.suffix)
        prs.save(str(out))
    print(f"✅ 插入 {len(targets)} 页三视角点云：{n0} → {len(prs.slides)} 页 → {out}；备份 {bak}")


if __name__ == "__main__":
    main()
