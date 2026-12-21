#!/usr/bin/env python3
"""72_patch_e7_to_e6_ppt.py — 复制 E7 六方 PPT，原地替换成 E6 版（本机 Windows 侧，python-pptx）。

与 65 号（E5→E7）同款思路：版式 / 坐标 / 字号 / 配色全部沿用，只换文字、图、视频字节。
E7 deck = E5 deck + 封面后插一页口径页（65 号产物），case 页 shape id 与 E5 相同，
只是整体后移一页：口径页 slides[1]，整页图 slides[2]/[3]，规格表 slides[4]，
case 页 slides[5:39]，结论页 slides[39]。

E6 = GT 深度监督（Hypersim+DL3DV 混合，w=1000），只改训练侧，推理结构与 B003 逐键相同
→ 规格行继承 B003 实测值（与 E7 同款处理）。

## 可选：附页「几何评测」
E6 的目标是几何，RGB 自一致 PSNR 看不出来。给了 --geom-json（23 号 90 号产物）/
--cons-json（91 号产物）/ --vis-dir（24 号 vis_depth 目录）时，在结论页后追加：
  附 1  Hypersim test（有 GT）B vs E6 几何指标表 + DL3DV 一致性
  附 2+ 每张 vis png 一页（GT/渲染/GT 深度/预测深度/差异，B 与 E6 并排）

用法（Windows 侧 python-pptx）：
  python 72_patch_e7_to_e6_ppt.py \
    --csv D:/output/results/hisilicon_bench/sixway_e6.csv \
    --stats D:/output/results/hisilicon_bench/sixway_e6_stats.json \
    --fig-dir D:/output/results/hisilicon_bench/figures_sixway_e6 \
    --vid-root D:/output/results/hisilicon_bench/sixway_e6_video \
    --out D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx \
    [--geom-json .../hypersim_geom_*.json --cons-json .../dl3dv_consistency_*.json --vis-dir .../vis_depth]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_p65", SCRIPT_DIR / "65_patch_e5_to_e7_ppt.py")
p65 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p65)
set_text, by_id = p65.set_text, p65.by_id
picture_blob_replace, rightmost_movie_replace = p65.picture_blob_replace, p65.rightmost_movie_replace
shape_text_replace = p65.shape_text_replace

ARMS = p65.ARMS
E6_NAME = "E6 depth supervision"
E6_SUB = "448² p8/gpp64 · 2/4/8 层 · GT depth"
FONT = p65.FONT


# ---------- 口径页（E7 deck 已有，只改 E7 配方卡与副标题） ----------
def edit_protocol_slide(prs):
    s = prs.slides[1]
    hit = 0
    for sh in s.shapes:
        if not sh.has_text_frame:
            continue
        t = sh.text_frame.text
        if "E7 的训练配方" in t:
            set_text(sh, t.replace("E7 的训练配方", "E6 的训练配方")); hit += 1
        elif t.startswith("E7 配方"):
            set_text(sh, "E6 配方 · B003 续训 + GT 深度监督"); hit += 1
        elif t.startswith("基座 = B003（E3 C80K）权重，续训 80K"):
            set_text(sh,
                     "基座 = B003（E3 C80K）权重，续训 120K；训练数据 DL3DV + Hypersim 各半，"
                     "Hypersim 输入视角加 GT 深度 loss（距离 L1，w=1000），DL3DV 样本无深度 GT 不参与该项。"
                     "推理结构与 B003 相同；与 B003 的差异含「多训 120K + 换数据」，不能单独归因于深度监督。")
            hit += 1
        elif "B003 与 E7 448" in t:
            set_text(sh, t.replace("B003 与 E7 448", "B003 与 E6 448")); hit += 1
    if hit < 3:
        sys.exit(f"❌ 口径页只命中 {hit} 处 E7 文案（E7 模板结构变了？）")
    print("✅ 口径页（E7 → E6 配方）")


# ---------- 附页：几何评测 ----------
def _tb(slide, x, y, w, h, text, size, color, bold=False, spacing=1.3):
    tb = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = tb.text_frame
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
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)
    return tb


def _blank(prs):
    s = prs.slides.add_slide(prs.slides[0].slide_layout)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(0), Pt(0), Pt(960), Pt(540))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
    bg.line.fill.background()
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(0), Pt(0), Pt(960), Pt(6))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor.from_string("1E4FA8")
    bar.line.fill.background()
    return s


def drop_tail_slides(prs, start):
    """删掉 start 之后（含）的页：E7 deck 末尾 5 页是 opacity/E7/E8 叙事，与 E6 无关。"""
    lst = prs.slides._sldIdLst
    for sld in list(lst)[start:]:
        rId = sld.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        prs.part.drop_rel(rId)
        lst.remove(sld)


def add_geom_slide(prs, geom_json, cons_json):
    g = json.load(open(geom_json, encoding="utf-8"))
    labels = list(g["ckpts"].keys())
    ref, e6 = labels[0], labels[-1]
    gs, ge = g["ckpts"][ref]["summary"], g["ckpts"][e6]["summary"]
    rows = [("Hypersim test（有 GT）", ref, e6)]
    for name, k, fmt in (("输入视角深度 MAE (m)", "in_mae_m", "{:.3f}"),
                         ("target 渲染深度 MAE (m)", "tgt_mae_m", "{:.3f}"),
                         ("target AbsRel", "tgt_absrel", "{:.3f}"),
                         ("target δ<1.25", "tgt_delta1", "{:.3f}"),
                         ("target floater 占比", "tgt_floater", "{:.3f}"),
                         ("target 近 <2m MAE (m)", "tgt_near_mae_m", "{:.3f}"),
                         ("target 中 2–5m MAE (m)", "tgt_mid_mae_m", "{:.3f}"),
                         ("target 远 >5m MAE (m)", "tgt_far_mae_m", "{:.3f}"),
                         ("target PSNR (dB)", "psnr", "{:.2f}")):
        rows.append((name, fmt.format(gs[k]) if gs.get(k) is not None else "—",
                     fmt.format(ge[k]) if ge.get(k) is not None else "—"))
    if cons_json and Path(cons_json).is_file():
        c = json.load(open(cons_json, encoding="utf-8"))
        cl = list(c["ckpts"].keys())
        cs, ce = c["ckpts"][cl[0]]["summary"], c["ckpts"][cl[-1]]["summary"]
        rows.append(("DL3DV test（无 GT）", cl[0], cl[-1]))
        rows.append(("跨视角深度一致性 AbsRel", f"{cs['cons_absrel']:.3f}", f"{ce['cons_absrel']:.3f}"))
        rows.append(("一致性 p90", f"{cs['cons_p90']:.3f}", f"{ce['cons_p90']:.3f}"))
        rows.append(("DL3DV PSNR (dB)", f"{cs['psnr']:.2f}", f"{ce['psnr']:.2f}"))
    s = _blank(prs)
    _tb(s, 45, 19.5, 870, 26, "附 1 · E6 几何评测：深度监督学到的是几何", 21, "1A2230", True, 1.2)
    _tb(s, 45, 50, 870, 14,
        "23 号（90 号 Hypersim test 31 场景×2 窗口，有 GT；91 号 DL3DV test 20 场景，无 GT）。"
        "B = E3 C80K（训练前），E6 = 续训 120K。target 视角未被深度监督，其渲染深度误差是 3D 一致性的核心证据。",
        10, "4A5568")
    n = len(rows)
    tbl_shape = s.shapes.add_table(n, 3, Pt(45), Pt(86), Pt(870), Pt(26 * n))
    tbl = tbl_shape.table
    tbl.columns[0].width = Pt(430)
    tbl.columns[1].width = Pt(220)
    tbl.columns[2].width = Pt(220)
    for i, (a, b, c_) in enumerate(rows):
        for j, v in enumerate((a, b, c_)):
            cell = tbl.cell(i, j)
            cell.text = str(v)
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(10.5 if i else 11)
                    r.font.name = FONT
                    r.font.bold = (i == 0)
        if i == 0:
            for j in range(3):
                cell = tbl.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor.from_string("EFF4FB")
    print("✅ 附 1 几何指标表")


def add_vis_slides(prs, vis_dir, start=1):
    import re

    def _case_key(p):
        m = re.search(r"case(\d+)", p.stem)
        return (int(m.group(1)) if m else 10**6, p.stem)

    pngs = sorted(Path(vis_dir).glob("*.png"), key=_case_key)   # case1, case2, … case34（自然序）
    if not pngs:
        sys.exit(f"❌ {vis_dir} 下没有 png")
    for i, png in enumerate(pngs, start=start):
        s = _blank(prs)
        _tb(s, 45, 14, 870, 20,
            f"附 {i} · 海思 34 例预测深度对比（无 GT）：{png.stem} — 行 1 B003 / 行 2 E6 / 行 3 |Δz|",
            13, "1A2230", True, 1.2)
        # 原图由 93 号生成（约 1650×~700，行 = ckpt×视角类型）；等比放到 960×485 内
        from PIL import Image
        w, h = Image.open(png).size
        scale = min(900 / w, 480 / h)
        s.shapes.add_picture(str(png), Pt(30), Pt(44), Pt(w * scale), Pt(h * scale))
    print(f"✅ 附页可视化 {len(pngs)} 张")


def add_combo_slides(prs, combo_dir):
    """73c 号合成图（16:9：左深度对比 / 右斜侧点云），每 case 一页，整页铺图 + 顶部标题条。"""
    import re

    def _case_key(p):
        m = re.search(r"case(\d+)", p.stem)
        return (int(m.group(1)) if m else 10**6, p.stem)

    pngs = sorted(Path(combo_dir).glob("*_combo.png"), key=_case_key)
    if not pngs:
        sys.exit(f"❌ {combo_dir} 下没有 *_combo.png")
    from PIL import Image
    for i, png in enumerate(pngs, start=1):
        s = _blank(prs)
        _tb(s, 30, 10, 900, 22,
            f"附 {i} · {png.stem.replace('_combo', '')} · 预测深度（左，B003 / E6 / |Δz|）与斜侧点云（右）— 无 GT，看结构差异",
            12, "1A2230", True, 1.2)
        w, h = Image.open(png).size
        scale = min(930 / w, 490 / h)
        s.shapes.add_picture(str(png), Pt((960 - w * scale) / 2), Pt(40), Pt(w * scale), Pt(h * scale))
    print(f"✅ 附页合成图（深度 + 点云）{len(pngs)} 张")


# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/ppt/20261217-海思vsFineSplat六方对比E7.pptx")
    ap.add_argument("--csv", default="D:/output/results/hisilicon_bench/sixway_e6.csv")
    ap.add_argument("--stats", default="D:/output/results/hisilicon_bench/sixway_e6_stats.json")
    ap.add_argument("--flops", default="D:/output/results/hisilicon_bench/flops_patch_gpp.json")
    ap.add_argument("--fig-dir", default="D:/output/results/hisilicon_bench/figures_sixway_e6")
    ap.add_argument("--vid-root", default="D:/output/results/hisilicon_bench/sixway_e6_video")
    ap.add_argument("--out", default="D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx")
    ap.add_argument("--geom-json", default="", help="23 号 90 号 hypersim_geom_*.json（附页 1）")
    ap.add_argument("--cons-json", default="", help="23 号 91 号 dl3dv_consistency_*.json（附页 1）")
    ap.add_argument("--vis-dir", default="", help="24 号 vis_depth 目录（附页 2+）")
    ap.add_argument("--combo-dir", default="", help="73c 号 vis_combo_hisi 目录（每 case 一页：深度 + 点云）")
    ap.add_argument("--date", default="2026-12-22")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if len(rows) != 34:
        sys.exit(f"❌ 期望 34 例，实得 {len(rows)}")
    by_case = {r["case"]: r for r in rows}
    st = json.load(open(a.stats, encoding="utf-8"))
    fl = json.load(open(a.flops, encoding="utf-8"))
    fl_by = {r["label"]: r for r in fl["results"]}
    b3 = fl_by["p8g64_448"]
    avg = {k: sum(float(r[k]) for r in rows) / len(rows) for k in ARMS}
    c43, c4h = st["pairs"]["b004_vs_b003"], st["pairs"]["b004_vs_hisi"]
    cross43 = c43["ci95_t"][0] < 0 < c43["ci95_t"][1]
    n = len(rows)
    w43 = sum(1 for r in rows if float(r["b004"]) > float(r["b003"]))
    w4h = sum(1 for r in rows if float(r["b004"]) > float(r["hisi"]))

    src, out = Path(a.src), Path(a.out)
    if not src.is_file():
        sys.exit(f"❌ 缺 E7 模板 {src}")
    if out.resolve() != src.resolve():
        shutil.copyfile(src, out)
    prs = Presentation(str(out))
    # E7 deck 2026-12-21 版 45 页：0 封面 / 1 口径 / 2-3 图 / 4 规格表 / 5-38 case / 39 结论 / 40-44 E7 叙事
    if len(prs.slides) < 40:
        sys.exit(f"❌ E7 模板至少 40 页，实得 {len(prs.slides)}")

    # ── P01 封面
    s0 = prs.slides[0]
    set_text(by_id(s0, 265), a.date)
    set_text(by_id(s0, 267), "E6 深度监督加入 · 六方渲染质量对比")
    set_text(by_id(s0, 266), "海思竞品 · FineSplat 原版 · 448 / 896 增训 · B003 消融 · E6 深度监督")
    set_text(by_id(s0, 275), f"海思 {avg['hisi']:.2f} | 224 {avg['fs224']:.2f} | 448 {avg['fs448']:.2f} "
                             f"| 896 {avg['b002']:.2f} | B003 {avg['b003']:.2f} | E6 {avg['b004']:.2f} dB")
    print("✅ 封面")

    # ── P03/P04 整页插图（P02 是口径页）
    picture_blob_replace(prs.slides[2], Path(a.fig_dir) / "sixway_e6_avg.png")
    picture_blob_replace(prs.slides[3], Path(a.fig_dir) / "sixway_e6_curve.png")
    print("✅ 平均卡片图 / 逐例折线图")

    # ── P05 规格表
    s3 = prs.slides[4]
    set_text(by_id(s3, 841), "计算量：E6 只改训练侧（GT 深度 loss），推理算力与 B003 完全相同")
    tbl = next(sh.table for sh in s3.shapes if sh.has_table)
    e6_rows = [r for r in tbl.rows if "E7" in r.cells[0].text]
    if len(e6_rows) != 1:
        sys.exit(f"❌ 规格表应有 1 行 E7（待换成 E6），实得 {len(e6_rows)}")
    rel = b3["gflops"] / fl_by["p4g4_448"]["gflops"] * 100
    vals = ["E6 配方（448²） ▲", b3.get("n_layers", "2/4/8"), str(b3["patch"]), str(b3["gpp"]),
            f"{b3['tokens_per_view']:,}", f"{b3['n_gaussians_total']:,}",
            f"{b3['n_param']/1e6:.2f} M", f"{b3['gflops']:,.1f}",
            f"{b3.get('fwd_sec', float('nan')):.3f}", f"{b3.get('mem_gib', float('nan')):.2f}",
            f"{rel:.1f}%"]
    for c, v in zip(e6_rows[0].cells, vals):
        c.text_frame.paragraphs[0].runs[0].text = v
        for r in c.text_frame.paragraphs[0].runs[1:]:
            r._r.getparent().remove(r._r)
    set_text(by_id(s3, 846), f"① E6：算力 1.00×，PSNR {c43['mean_diff']:+.2f} dB")
    set_text(by_id(s3, 847), "GT 深度监督只在训练时生效（Hypersim+DL3DV 混合数据）；推理的参数量 / FLOPs / "
                             "时延 / 显存与 B003 逐项相同，高斯数不变")
    set_text(by_id(s3, 858), "为什么深度监督不影响推理算力")
    box860 = by_id(s3, 860)
    shape_text_replace(box860, [("▲ E7 行继承 B003 行的实测值：随机背景与 alpha loss 只在"
                                 "训练时存在，推理结构与 B003 逐键相同，50 号未单独重测。",
                                 "▲ E6 行继承 B003 行的实测值：深度 loss 只在训练时存在，"
                                 "推理结构与 B003 逐键相同，50 号未单独重测。")])
    print("✅ 规格表")

    # ── case 页（slides[5:39]）：臂名 / 副标题 / PSNR / 极差 / 视频
    n_vid = 0
    for s in list(prs.slides)[5:39]:
        title = next(sh.text_frame.text for sh in s.shapes
                     if sh.has_text_frame and "六方内插轨迹视频" in sh.text_frame.text)
        case = title.split("\u3000")[0].strip()
        r = by_case[case]
        vals = [float(r[k]) for k in ARMS]
        name_box = next(sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text == p65.E7_NAME)
        xcol = name_box.left
        col_boxes = sorted((sh for sh in s.shapes if sh.has_text_frame
                            and abs(sh.left - xcol) < Emu(360000)),
                           key=lambda sh: sh.top)
        if len(col_boxes) != 3:
            sys.exit(f"❌ {case}: E6 列应有 3 个文本框，实得 {len(col_boxes)}")
        set_text(col_boxes[0], E6_NAME)
        set_text(col_boxes[1], E6_SUB)
        set_text(col_boxes[2], f"PSNR {vals[5]:.2f}")
        summ = next(sh for sh in s.shapes if sh.has_text_frame
                    and sh.text_frame.text.startswith("本页 PSNR 极差"))
        old_tail = summ.text_frame.text.split("）", 1)[1]
        set_text(summ, f"本页 PSNR 极差 {max(vals) - min(vals):.2f} dB（最高 {max(vals):.2f} / "
                       f"最低 {min(vals):.2f}）{old_tail}")
        vd = Path(a.vid_root) / case / "b004"
        mp4, poster = vd / "walkthrough.mp4", vd / "frames" / "frame_0000.png"
        if not mp4.is_file() or not poster.is_file():
            sys.exit(f"❌ {case}: 缺 E6 视频 {mp4} 或封面帧 {poster}")
        rightmost_movie_replace(s, mp4, poster)
        n_vid += 1
    print(f"✅ case 页 {n_vid} 个（臂名 / PSNR / 极差 / 视频）")

    # ── 结论页（slides[39]）
    s38 = prs.slides[39]
    set_text(by_id(s38, 810), "① E6 vs B003")
    set_text(by_id(s38, 811), f"{c43['mean_diff']:+.2f} dB")
    set_text(by_id(s38, 812), f"{w43}/{n} 例胜出；{'CI 跨零 → 不可区分' if cross43 else 'CI 不含零 → 显著'}")
    set_text(by_id(s38, 822), "④ E6 vs 海思")
    set_text(by_id(s38, 823), f"{c4h['mean_diff']:+.2f} dB")
    set_text(by_id(s38, 824), f"{w4h}/{n} 例胜出")
    set_text(by_id(s38, 832),
             "2. E6 与 B003 的推理结构完全相同（448²/p8/gpp64，2/4/8 层，高斯数都 2,007,040），"
             "算力逐项相同；差异只在训练侧：GT 深度监督（输入视角，距离 L1，w=1000；Hypersim 有 GT，"
             "DL3DV 样本不参与深度 loss）。")
    set_text(by_id(s38, 833),
             f"3. E6 由 B003（E3 C80K）续训 120K 得到，{c43['mean_diff']:+.2f} dB（{w43}/{n} 胜）含「深度监督 + "
             "多训 120K + 换混合数据」，不能单独归因；严格归因需补同数据无深度 loss 对照组。")
    set_text(by_id(s38, 834),
             "4. E6 的目标是几何，本榜只评 RGB 自一致 PSNR；几何证据（未监督 target 视角的渲染深度误差、"
             "DL3DV 跨视角深度一致性）见附页 / 方案 §7。")
    box79 = by_id(s38, 837)
    shape_text_replace(box79, [("B003/E7", "B003/E6"), ("E7 行继承 B003 实测值", "E6 行继承 B003 实测值")])
    print("✅ 结论页")

    # ── 口径页改配方
    edit_protocol_slide(prs)

    # ── 删 E7 专属叙事页（opacity 解释 / E7→E8 故事 / 下一步）
    if len(prs.slides) > 40:
        n_tail = len(prs.slides) - 40
        drop_tail_slides(prs, 40)
        print(f"✅ 删除 E7 专属叙事页 {n_tail} 页")

    # ── 附页：几何评测（可选）
    if a.geom_json:
        add_geom_slide(prs, a.geom_json, a.cons_json)
    if a.vis_dir:
        add_vis_slides(prs, a.vis_dir, start=2 if a.geom_json else 1)
    if a.combo_dir:
        add_combo_slides(prs, a.combo_dir)

    prs.save(str(out))
    print(f"🎉 {len(prs.slides)} 页 → {out}  ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
