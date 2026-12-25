#!/usr/bin/env python3
"""96_build_view_eval_ppt.py — E6 深度监督「输入 / 内插 / 外推视角」渲染收益评测 PPT + 海思 34 例三视角点云附页
（本机 Windows，python-pptx）。

以六方 E6 PPT 为模板：保留封面版式（只换文字），其余页删掉后用同款空白页（白底 + 蓝顶条）新建 8 页。
正文 8 页配图来自 95 号（figs/）；附页 = 1 页读图说明 + 34 页三视角点云（hisilicon_bench 73d 号，caseN_cloud3.png）。

用法（python-pptx 1.0）：
  python 96_build_view_eval_ppt.py [--template D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx]
      [--fig-dir D:/output/results/finesplat_results/extrap_eval/figs]
      [--cloud-dir D:/output/results/hisilicon_bench/vis_cloud3_hisi]
      [--out D:/ppt/20261222-E6深度监督-输入内插外推视角渲染收益.pptx]
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

FONT = "Microsoft YaHei"
INK, INK2, MUTED, RULE = "1A2230", "4A5568", "8B97A8", "D6DCE5"
BLUE, RED, GREEN, ORANGE = "1E4FA8", "D9534F", "1E965A", "A8651A"
BLUE_L, RED_L, GREEN_L, ORANGE_L = "EEF2F8", "FDF2F2", "EFF8F2", "FDF6EB"
SEM = {  # 语义色：负 = 红 / 正 = 绿 / 持平 = 蓝 / 下降但可解释 = 橙
    "neg": (RED, RED_L), "pos": (GREEN, GREEN_L), "flat": (BLUE, BLUE_L), "warn": (ORANGE, ORANGE_L),
}


def _font(run, size, color, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)


def tb(slide, x, y, w, h, paras, size=10.5, color=INK2, bold=False, spacing=1.25, align=None,
       anchor=MSO_ANCHOR.TOP, space_after=0):
    """paras：字符串或 [(text, size, color, bold), ...]；每个元素一段。"""
    box = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Pt(0))
    if isinstance(paras, str):
        paras = [paras]
    for i, item in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        if align:
            p.alignment = align
        if isinstance(item, str):
            item = (item, size, color, bold)
        text, sz, col, bd = item
        r = p.add_run()
        r.text = text
        _font(r, sz, col, bd)
    return box


def blank(prs):
    s = prs.slides.add_slide(prs.slides[0].slide_layout)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(0), Pt(0), Pt(960), Pt(540))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
    bg.line.fill.background()
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(0), Pt(0), Pt(960), Pt(6))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor.from_string(BLUE)
    bar.line.fill.background()
    return s


def title(slide, text):
    tb(slide, 45, 26, 870, 29, [(text, 24, INK, True)], spacing=1.0)
    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(45), Pt(62), Pt(66), Pt(3))
    rule.fill.solid()
    rule.fill.fore_color.rgb = RGBColor.from_string(BLUE)
    rule.line.fill.background()


def footer(slide, text):
    tb(slide, 45, 512, 870, 24, [(text, 9, MUTED, False)], spacing=1.15)


def card(slide, x, y, w, h, fill, label, value, note, vcolor, label_size=11.5, value_size=22.5,
         note_size=9.5):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor.from_string(fill)
    box.line.fill.background()
    tb(slide, x + 12, y + 10, w - 24, 16, [(label, label_size, vcolor, True)], spacing=1.0)
    tb(slide, x + 12, y + 30, w - 24, 30, [(value, value_size, vcolor, True)], spacing=1.0)
    if note:
        tb(slide, x + 12, y + 62, w - 24, max(h - 66, 12), [(note, note_size, INK2, False)], spacing=1.15)


def table(slide, x, y, col_w, rows, row_h=20, size=10, header_fill="EFF4FB", bold_col0=True):
    shp = slide.shapes.add_table(len(rows), len(col_w), Pt(x), Pt(y), Pt(sum(col_w)), Pt(row_h * len(rows)))
    t = shp.table
    for j, w in enumerate(col_w):
        t.columns[j].width = Pt(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Pt(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            c.margin_left = c.margin_right = Pt(6)
            c.margin_top = c.margin_bottom = Pt(2)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in c.text_frame.paragraphs:
                numeric = re.fullmatch(r"[−+\-\d.%×/ ]+", str(v)) is not None
                p.alignment = PP_ALIGN.RIGHT if (j > 0 and numeric) else PP_ALIGN.LEFT
                for r in p.runs:
                    _font(r, size, INK if i else INK2, bold=(i == 0))
            c.fill.solid()
            c.fill.fore_color.rgb = RGBColor.from_string(header_fill if i == 0 else ("FFFFFF" if i % 2 else "F7F9FC"))
    return t


def pic(slide, path, x, y, max_w, max_h):
    w, h = Image.open(path).size
    sc = min(max_w / w, max_h / h)
    return slide.shapes.add_picture(str(path), Pt(x), Pt(y), Pt(w * sc), Pt(h * sc))


def pic_c(slide, path, y, max_w, max_h):
    """水平居中放图。"""
    w, h = Image.open(path).size
    sc = min(max_w / w, max_h / h)
    return slide.shapes.add_picture(str(path), Pt((960 - w * sc) / 2), Pt(y), Pt(w * sc), Pt(h * sc))


def notes(slide, text):
    """模板的 notes master 没有任何占位符，带备注页的文件会被 PowerPoint 判为损坏（实测 0x80070570）。
    讲稿改为写到 PPT 同目录的 *_讲稿.md。"""
    NOTES.append((len(NOTES) + 1, text))   # 按调用顺序对应页码


NOTES: list[tuple[int, str]] = []


def by_id(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    raise SystemExit(f"❌ 找不到 shape id {sid}")


def set_text(shape, text):
    """保留原 run 的字体设置，只换文字（多段用 \n 分）。"""
    tf = shape.text_frame
    lines = text.split("\n")
    p0 = tf.paragraphs[0]
    if not p0.runs:
        p0.add_run().text = lines[0]
    else:
        p0.runs[0].text = lines[0]
        for r in p0.runs[1:]:
            r._r.getparent().remove(r._r)
    for extra in lines[1:]:
        p = tf.add_paragraph()
        r = p.add_run()
        r.text = extra
        r.font.name = FONT
        r.font.size = p0.runs[0].font.size
        r.font.color.rgb = p0.runs[0].font.color.rgb


def drop_after_cover(prs):
    lst = prs.slides._sldIdLst
    for sld in list(lst)[1:]:
        rId = sld.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
        prs.part.drop_rel(rId)
        lst.remove(sld)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx")
    ap.add_argument("--fig-dir", default="D:/output/results/finesplat_results/extrap_eval/figs")
    ap.add_argument("--cloud-dir", default="D:/output/results/hisilicon_bench/vis_cloud3_hisi")
    ap.add_argument("--views-dir", default="D:/output/results/finesplat_results/extrap_eval/views_near",
                    help="97/98 号产物（grid_<key>.jpg + grid_index.json），缺省则不加外推渲染附页")
    ap.add_argument("--out", default="D:/ppt/20261222-E6深度监督-输入内插外推视角渲染收益.pptx")
    ap.add_argument("--date", default="2026-12-22")
    ap.add_argument("--upto", type=int, default=99, help="调试：只生成到第 N 页（含封面）")
    a = ap.parse_args()
    fig = lambda n: Path(a.fig_dir) / f"fig_{n}.png"
    clouds = {int(re.search(r"case(\d+)", p.stem).group(1)): p for p in Path(a.cloud_dir).glob("*_cloud3.png")}
    if len(clouds) != 34:
        raise SystemExit(f"❌ 三视角点云应有 34 张，实得 {len(clouds)}")
    for p in (fig("protocol"), fig("self"), fig("interp"), fig("extrap"), fig("floor"), clouds[6]):
        if not p.is_file():
            raise SystemExit(f"❌ 缺图 {p}")
    out = Path(a.out)
    shutil.copyfile(a.template, out)
    prs = Presentation(str(out))

    # ── 封面：沿用六方 deck 版式，只换文字
    s0 = prs.slides[0]
    set_text(by_id(s0, 265), a.date)
    set_text(by_id(s0, 266), "E6 深度监督的渲染收益评测")
    set_text(by_id(s0, 267), "输入视角 · 内插视角 · 外推视角")
    set_text(by_id(s0, 269), "Does depth supervision improve rendering? Input, interpolated and extrapolated views")
    set_text(by_id(s0, 270), "B = E3 C80K　·　E6 = e6mix2 120K　·　同口径逐例配对　·　几何指标取自 Hypersim GT")
    set_text(by_id(s0, 273), "数据：海思端侧 34 例（输入视角自一致）· DL3DV 960P test 119 例（内插 / 外推）")
    by_id(s0, 274).left, by_id(s0, 274).width = Emu(Pt(45)), Emu(Pt(60))
    set_text(by_id(s0, 274), "")
    nums = by_id(s0, 275)
    nums.left, nums.top, nums.width = Emu(Pt(45)), Emu(Pt(500)), Emu(Pt(870))
    set_text(nums, "自一致 −1.01 dB | 内插 −0.54 dB | 外推 ≥1.5× +0.01 dB · 1.0–1.3× −0.07 dB | target 深度 MAE −33% | 一致性 −32%")
    notes(s0, "开场：E6 用 GT 深度监督改善几何，这份评测回答一个问题：几何变好之后，输入视角、内插视角和外推视角的渲染 PSNR 有没有跟着变好。"
              "结论先讲：几何指标全面改善，三种渲染口径都没有收益。")

    drop_after_cover(prs)

    def save():
        prs.save(str(out))
        print(f"saved {len(prs.slides)} pages")

    if a.upto == 1:
        save(); return

    # ── 2 结论
    s = blank(prs)
    title(s, "几何指标全面改善，三种渲染口径都没有带来 PSNR 收益")
    cards = [
        ("① 输入视角自一致", "−1.01 dB", "海思 34 例 · 1/34 例 E6 更高", "neg"),
        ("② 内插视角", "−0.54 dB", "DL3DV 119 例 · 0 例 E6 更高", "warn"),
        ("③ 外推视角", "+0.01 dB", "≥1.5× 半径，119 例；温和外推 1.0–1.3× 为 −0.07 dB", "flat"),
        ("④ target 深度 MAE", "−33%", "Hypersim 有 GT · 未监督视角", "pos"),
        ("⑤ 跨视角一致性", "−32%", "DL3DV test 20 例 · 无 GT", "pos"),
    ]
    for i, (lab, val, note, key) in enumerate(cards):
        card(s, 45 + i * 175, 78, 168, 150, SEM[key][1], lab, val, note, SEM[key][0], value_size=28, note_size=10.5)
    tb(s, 45, 256, 870, 250, [
        ("1. ④⑤ 说明深度监督把几何拉近真值。被监督的只有 Hypersim 输入视角，未被监督的 target 视角渲染深度同步改善，"
         "并迁移到没有深度 GT 的 DL3DV。", 13.5, INK2, False),
        ("2. ①②③ 是同一个 e6mix2 模型在三类视角上与 B 的逐例配对结果。输入视角与内插视角下降，外推视角持平，"
         "没有任何视角的 PSNR 因几何改善而上升。", 13.5, INK2, False),
        ("3. ①②③ 含数据域代价：e6mix2 的训练集一半是合成室内场景 Hypersim。纯 Hypersim 臂 DL3DV −2.60 dB，"
         "混合臂 −1.01 dB，降幅随 Hypersim 占比接近线性变化。", 13.5, INK2, False),
        ("4. 1.5× 以外的外推两臂都只有 10.8 dB，指标接近地板。补评的温和外推（1.0–1.3×，134 例，B 15.6 dB）画面可辨认，"
         "E6 −0.07 dB，仍然不可区分。", 13.5, INK2, False),
    ], spacing=1.3, space_after=12)
    footer(s, "来源：sixway_e6.csv / sixway_e6_stats.json（海思 34 例，704² 输入视角自一致）；94 号外推评测 extrap_20261222_0717.json 与 "
              "extrap_band_10_13.json（蓝区 H100，DL3DV 960P test，448²）；E6 方案文档 §7（黄区 23 号几何评测，Hypersim test 31 场景 × 2 窗口）。")
    notes(s, "先讲右边两张绿卡：几何确实变好。再讲前三张卡：三类渲染口径都没有收益。第 3 条是归因限定：渲染差值里混着数据域代价。"
             "第 4 条是外推评测本身的限定，下一页开始逐项展开。")

    if a.upto == 2:
        save(); return

    # ── 3 口径
    s = blank(prs)
    title(s, "评测口径：同一对模型在三类视角上逐例配对")
    pic(s, fig("protocol"), 45, 76, 700, 268)
    rows = [
        ("口径", "数据", "目标视角", "分辨率", "例数"),
        ("输入视角自一致", "海思端侧 v2", "10 个输入视角渲染回自身，白底", "704²", "34"),
        ("内插", "DL3DV 960P test", "轨迹前 60 帧窗口内，非输入帧随机 10 帧", "448²", "119"),
        ("外推", "DL3DV 960P test", "到输入相机质心距离 > 1.5× 输入半径的帧随机 10 帧（中位 2.25×）", "448²", "119"),
    ]
    table(s, 45, 352, [110, 120, 460, 80, 100], rows, row_h=21, size=10)
    tb(s, 45, 446, 870, 60, [
        ("B = E3 C80K（448² / p8 / gpp64，各消融臂的共同起点）。E6 = e6mix2：由 B 续训 120K，训练集 DL3DV 与 Hypersim 各半，"
         "深度 loss 只作用于 Hypersim 输入视角。两臂推理结构相同。", 10.5, INK2, False),
        ("DL3DV 134 例中 120 例有包围圈外的帧可评，119 例两种目标都评出结果；随机种子 777，视角划分与 ckpt 无关。", 10.5, INK2, False),
    ], spacing=1.2, space_after=4)
    footer(s, "来源：finesplat/94_eval_extrapolation.py 与 canada_h100/69_extrap_eval_job.bash；hisilicon_bench 43/44/62b 号（六方评测）。左图为示意，非真实轨迹。")
    notes(s, "解释三类视角的差别：自一致只看输入帧本身，内插看输入帧之间，外推看输入相机包围圈之外。外推是几何最应该起作用的口径。")

    if a.upto == 3:
        save(); return

    # ── 4 输入视角
    s = blank(prs)
    title(s, "输入视角：自一致 PSNR 下降 1.01 dB，34 例中 31 例下降")
    pic(s, fig("self"), 45, 76, 870, 420)
    footer(s, "B 越高的案例下降越多（B003 分数与降幅的相关系数 −0.28），B003 低于 21 dB 的难例基本不变。"
              "E6-pure 在 Hypersim 域内的 target PSNR 也只从 19.72 升到 19.80 dB。来源：sixway_e6.csv / sixway_e6_stats.json（704²，白底，整图无 mask）。")
    notes(s, "左图每根竖线是一个案例，上端 B、下端 E6。右侧直方图是配对差。95% 置信区间 [−1.24, −0.78]，统计显著。")

    if a.upto == 4:
        save(); return

    # ── 5 内插
    s = blank(prs)
    title(s, "内插视角：下降 0.54 dB，119 例没有一例 E6 更高")
    pic(s, fig("interp"), 45, 76, 870, 420)
    footer(s, "56 例下降超过 0.5 dB，63 例在 ±0.5 dB 内。内插目标位于输入帧之间，基线小，像素位置对深度误差不敏感。"
              "来源：94 号外推评测 JSON（内插栏，DL3DV 960P test，448²）。")
    notes(s, "内插的下降幅度（−0.54）与自一致（−1.01）方向一致、幅度更小，符合数据域代价的解释：DL3DV 测试集上合成数据的影响比在真实手机数据上小。")

    if a.upto == 5:
        save(); return

    # ── 6 外推
    s = blank(prs)
    title(s, "外推视角：两臂不可区分，平均差 +0.01 dB")
    pic(s, fig("extrap"), 45, 76, 870, 420)
    footer(s, "外推目标到输入质心的距离超过 1.5× 输入半径（中位 2.25×），每个场景随机 10 帧。94/119 例差值在 ±0.5 dB 内；"
              "唯一明显离群的一例 E6 高 6.1 dB（B 9.55 → E6 15.70）。来源：94 号外推评测 JSON（外推栏）。")
    notes(s, "散点贴着等值线，配对差集中在 0 附近，中位差 −0.001 dB。按外推距离分组：1.5–2.0× +0.06（50 例）、2–3× −0.03（54 例）、3–5× −0.01（15 例），各组都没有差异。")

    if a.upto == 6:
        save(); return

    # ── 6b 温和外推
    s = blank(prs)
    title(s, "温和外推（1.0–1.3×）：画面可辨认，两臂仍然一致")
    pic(s, fig("extrap_mild"), 45, 76, 870, 420)
    footer(s, "外推目标限制在到输入质心 1.0–1.3× 输入半径的帧（均值 1.14×），每场景随机 10 帧，134 例全部可评。"
              "B 15.61 vs E6 15.54 dB（−0.07，中位 −0.125），118/134 例差值在 ±0.5 dB 内，8 例 E6 高出 0.5 dB 以上、8 例低 0.5 dB 以上。"
              "来源：94 号 --extrap-ratio 1.0 --extrap-max-ratio 1.3，extrap_band_10_13.json。")
    notes(s, "这是对「外推指标接近地板」这条限定的回应：把外推距离压到包围圈外侧 30% 以内，PSNR 从 10.8 升到 15.6 dB，"
             "画面已经能认出场景，两臂的差值仍然集中在 0 附近。")

    # ── 7 地板
    s = blank(prs)
    title(s, "1.5× 以外的外推指标接近地板：119 例中 86 例的 B 低于 12 dB")
    pic(s, fig("floor"), 45, 76, 870, 312)
    bins = [("1.5–2.0× · 50 例", "+0.06 dB"), ("2–3× · 54 例", "−0.03 dB"), ("3–5× · 15 例", "−0.01 dB")]
    for i, (lab, val) in enumerate(bins):
        card(s, 45 + i * 175, 396, 168, 56, BLUE_L, lab, val, "", BLUE, label_size=10, value_size=16)
    tb(s, 585, 398, 330, 60, [
        ("内插 25.9 dB，外推 10.8 dB。10 个输入视角对 2 倍半径以外的外推本身就极难，两臂都塌到同一水平，几何差异被压平。", 10, INK2, False),
    ], spacing=1.15)
    tb(s, 45, 462, 870, 44, [
        ("温和外推已补评（上一页）：指标脱离地板后两臂仍不可区分，所以「外推持平」不能只归因于地板效应。"
         "随外推距离从 1.1× 增加到 2× 以上，两臂的 PSNR 同步下滑，差值始终在 0 附近。", 10.5, INK2, False),
    ], spacing=1.15)
    footer(s, "按外推距离分组的配对差（E6 − B）：左三张卡。来源：94 号外推评测 JSON；E6 方案文档 §7「外推视角评测」。")
    notes(s, "两臂的直方图几乎重合，大部分场景在 10–12 dB。这个口径的区分力有限，所以外推持平不能直接读成「几何对外推无用」，"
             "只能读成「在 1.5× 以上的外推上，两臂都塌了，看不出差别」。")

    if a.upto == 7:
        save(); return

    # ── 8 几何 vs 渲染
    s = blank(prs)
    title(s, "几何更接近真值，渲染对几何不敏感")
    rows = [
        ("黄区 23 号几何评测", "B", "E6"),
        ("Hypersim 输入视角深度 MAE (m)", "1.38", "0.62"),
        ("Hypersim target 渲染深度 MAE (m)", "1.53", "1.03"),
        ("Hypersim target floater 占比", "33%", "23%"),
        ("Hypersim target PSNR (dB)", "19.72", "19.80"),
        ("DL3DV 跨视角一致性 AbsRel", "0.310", "0.212"),
        ("DL3DV PSNR (dB)", "24.85", "22.25"),
    ]
    table(s, 45, 78, [300, 75, 75], rows, row_h=25, size=11)
    tb(s, 45, 258, 450, 40, [("表为 E6-pure D40K 的结果；e6mix2 的 target 深度 MAE −33% 与一致性 −32% 保持。target 视角未被深度监督。", 9, MUTED, False)],
       spacing=1.15)
    pic(s, clouds[6], 500, 76, 440, 248)
    tb(s, 500, 330, 440, 60, [("海思 case6 高斯中心点云（无 GT），上 B003、下 E6。B003 在相机与物体之间有连片的浮点（俯视图的细长条带、左斜侧的扇形），E6 没有这些结构。",
                              9, INK2, False)], spacing=1.15)
    tb(s, 45, 306, 440, 22, [("为什么几何变好而 PSNR 不升", 12.5, INK, True)], spacing=1.0)
    tb(s, 45, 334, 440, 170, [
        ("1. 自一致与内插视角的基线小，深度错了像素也几乎不动，PSNR 对几何不敏感。", 11.5, INK2, False),
        ("2. RGB-only 训练可以用相机前的半透明高斯复现视角相关效果（depth_collapse，即右图 B003 的浮点）。深度监督堵住这条捷径，"
         "几何变对，捷径带来的分数随之丢失。", 11.5, INK2, False),
        ("3. 外推视角本应由几何决定。1.5× 以外两臂都塌到 10.8 dB；紧贴包围圈的温和外推（15.6 dB）也不分高下。", 11.5, INK2, False),
    ], spacing=1.25, space_after=7)
    footer(s, "来源：E6 方案文档 §7（黄区 23 号：90 号 Hypersim test 31 场景 × 2 窗口，91 号 DL3DV test 20 场景）；点云：hisilicon_bench 73d 号，34 例三视角点云见本 PPT 附页。")
    notes(s, "表格证明几何真的变好：连未被监督的 target 视角也改善，说明学到的是 3D 一致性。右边点云是同一现象在真实数据上的样子：B003 的浮点在 E6 里消失。"
             "但同一个模型在三种渲染口径上都没有加分，原因见左下三条。")

    if a.upto == 8:
        save(); return

    # ── 9 建议
    s = blank(prs)
    title(s, "下一步取决于产品 KPI：几何是交付物，还是只看渲染 PSNR")
    for x, (fill, col, head, lead, items) in zip((45, 490), [
        (GREEN_L, GREEN, "产品交付物包含几何", "以几何 KPI 继续 E6 系列",
         ["验收用几何指标：target 深度 MAE、跨视角一致性、floater 占比。",
          "增加约束：渲染 PSNR 不低于 B。E6-2 把 Hypersim 降到 25% 并加入 UE 人像 RGB 域，就是为了满足这条约束。",
          "Chamfer 匹配已并入 E6-2-A3（原 E6-3 编号取消），由 5K 冒烟决定是否启用，不单独做消融。"]),
        (RED_L, RED, "产品 KPI 是渲染 PSNR", "停止 E6 系列，资源回到 E8",
         ["E6-2（分两段 + 多数据集）最多把掉点拉回基线；Chamfer 匹配改善的是几何，而几何改善已经证明不换 PSNR。",
          "E8 直接提升分辨率：E8-1（768² / p8 / gpp16）26K 海思自一致 24.67 dB，已追平竞品 24.59 dB。",
          "深度监督保留为几何工具，在需要几何交付物的项目里再启用。"]),
    ]):
        box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(78), Pt(425), Pt(196))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor.from_string(fill)
        box.line.fill.background()
        tb(s, x + 16, 90, 393, 16, [(head, 11.5, col, True)], spacing=1.0)
        tb(s, x + 16, 110, 393, 30, [(lead, 17, col, True)], spacing=1.0)
        tb(s, x + 16, 150, 393, 120, [(t, 11.5, INK2, False) for t in items], spacing=1.2, space_after=6)
    tb(s, 45, 298, 870, 22, [("实验侧还能补的一步", 12.5, INK, True)], spacing=1.0)
    tb(s, 45, 326, 870, 120, [
        ("温和外推已补评（1.0–1.3×，134 例，−0.07 dB），外推这条线可以收口。", 12, INK2, False),
        ("E6-pure 的外推评测可以把数据域代价与几何收益分开，但该 ckpt 只在黄区，需手动执行。", 12, INK2, False),
        ("17 号 self / heldout 拆分同样待黄区执行，可进一步区分数据域偏移与自一致口径的影响。", 12, INK2, False),
    ], spacing=1.2, space_after=8)
    footer(s, "来源：finesplat/EXPERIMENTS.md E 编号索引与 2026-12-22 条目；ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md §7；E6-2 方案文档（含 Chamfer 附录 A）；E8-1 六方 PPT（2026-12-21）。")
    notes(s, "这是产品定义问题，实验回答不了。两条路的实验侧动作不同：左边继续 E6-2 并以几何 KPI 验收，右边停掉 E6 并把算力给 E8。"
             "无论选哪条，温和外推那一步都值得跑，因为它决定外推结论的可信度。")

    # ── 附 A：外推视角渲染对比（97/98 号）
    views_dir = Path(a.views_dir)
    gidx_p = views_dir / "grid_index.json"
    if gidx_p.is_file():
        import json
        gidx = json.load(open(gidx_p, encoding="utf-8"))
        s = blank(prs)
        title(s, "附 A：外推视角渲染对比（紧贴输入包围圈），13 例的 GT / B / E6")
        tb(s, 45, 80, 870, 60, [
            ("每例一页：行 = GT、B（E3 C80K）、E6（e6mix2 120K）；列 = 1 个内插目标 + 3 个外推目标。外推帧取输入包围圈外最近的 10% 候选里均匀三帧（距离 1.0–1.3× 半径），"
             "这是画面还能辨认的最温和外推；1.5× 以外的帧两臂都只剩一团平均色，没有放进对比图。"
             "格下标 PSNR，E6 行括号里是与 B 的差；列标题的距离 = 该帧到输入相机质心的距离 / 输入半径，页标题的 PSNR 是本页 3 个外推帧的均值。", 11.5, INK2, False),
        ], spacing=1.25)
        keys = sorted(gidx, key=lambda k: -gidx[k]["extrap_B"])
        grid = lambda k: next(p for e in (".png", ".jpg") if (p := views_dir / f"grid_{k}{e}").is_file())
        pic_c(s, grid(keys[0]), 146, 870, 330)
        tb(s, 45, 494, 870, 16, [("13 例按 B 的外推 PSNR 从高到低排列。448² 渲染；两臂的画面几乎逐像素相同，包括同样的涂抹和拖影。", 9.5, MUTED, False)],
           spacing=1.0)
        notes(s, "先说明读图方式。13 例覆盖 B 外推 PSNR 5.6–12.9 dB，含离群例。")
        for n, k in enumerate(keys, start=1):
            g = gidx[k]
            s = blank(prs)
            tb(s, 30, 10, 900, 22,
               f"附 A-{n} · {k[:8]} · 外推 PSNR：B {g['extrap_B']:.2f} / E6 {g['extrap_E6']:.2f}"
               f"（{g['extrap_E6'] - g['extrap_B']:+.2f}）· 外推距离 {g['ratio'][0]:.1f}–{g['ratio'][1]:.1f}× · "
               f"内插 B {g['interp_B']:.2f} / E6 {g['interp_E6']:.2f}", 12, INK, True)
            pic_c(s, grid(k), 38, 930, 495)
            notes(s, f"外推渲染对比 {k}。")
    elif a.views_dir:
        print(f"⚠️ 未找到 {gidx_p}，跳过外推渲染附页")

    # ── 附 B：三视角点云读图说明 + 34 例
    s = blank(prs)
    title(s, "附 B：海思 34 例三视角点云，看 E6 对几何结构的改变")
    tb(s, 45, 80, 450, 400, [
        ("怎么看", 13, INK, True),
        ("每例一页，上排 B003（E3 C80K），下排 E6（e6mix2 120K）。三列是同一场景的三个虚拟相机：右斜侧 40°、左斜侧 40°、俯视 65°。",
         11.5, INK2, False),
        ("同一列两臂共用相机与色标，颜色是沿该视角光轴的深度（近红远蓝）。红三角是 10 个输入相机，点是不透明度 ≥ 0.1 的高斯中心。",
         11.5, INK2, False),
        ("看什么", 13, INK, True),
        ("相机与物体之间的浮点（B003 的 depth_collapse 表现）：俯视图里的细长条带、斜侧图里贴近相机的扇形。",
         11.5, INK2, False),
        ("表面厚度与细长物体：E6 的点云更紧凑、贴合物体轮廓。行标题给了每臂可见高斯数。", 11.5, INK2, False),
        ("限定", 13, RED, True),
        ("海思数据没有 GT，这些图说明两臂结构不同，不直接说明谁更正确。正确性证据是第 8 页的 Hypersim 几何指标。",
         11.5, INK2, False),
    ], spacing=1.25, space_after=8)
    pic(s, clouds[6], 520, 80, 400, 225)
    tb(s, 520, 312, 400, 60, [("示例 case6：B003 俯视图里有一条从相机连到物体的浮点条带，左斜侧是一整片贴近相机的扇形，E6 没有这些结构。", 10, INK2, False)],
       spacing=1.2)
    footer(s, "点云：hisilicon_bench/73d_vis_cloud3_hisi.py（只读 PLY 与 cameras_mvp.json，不跑模型）。")
    notes(s, "先讲读图方式，再用 case6 举例。强调无 GT 的限定。")
    for k in range(1, 35):
        s = blank(prs)
        tb(s, 30, 10, 900, 22,
           f"附 B-{k} · case{k} · 三视角高斯中心点云：右斜侧 / 左斜侧 / 俯视 — 上 B003 / 下 E6，"
           "同一列共用相机与色标，红三角为输入相机；无 GT", 12, INK, True)
        pic(s, clouds[k], 15, 40, 930, 490)
        notes(s, f"case{k} 三视角点云。")

    prs.save(str(out))
    md = out.with_name(out.stem + "_讲稿.md")
    md.write_text("\n\n".join(f"## 第 {i} 页\n\n{t}" for i, t in NOTES), encoding="utf-8")
    print(f"🎉 {len(prs.slides)} 页 → {out}  ({out.stat().st_size / 1e6:.1f} MB)；讲稿 → {md.name}")


if __name__ == "__main__":
    main()
