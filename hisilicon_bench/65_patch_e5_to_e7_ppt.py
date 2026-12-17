#!/usr/bin/env python3
"""65_patch_e5_to_e7_ppt.py — 复制 E5 六方 PPT，原地替换成 E7 版（本机 Windows 侧，python-pptx）。

## 为什么是「复制再改」而不是走 60 号的 slidep 链路
60 号用 `slidep page append` 写 DSL 页，依赖 WorkBuddy 本地文档服务
（127.0.0.1:39099），其凭证 `CODEBUDDY_DOCUMENT_TOKEN` 只注入 WorkBuddy 会话内的
子进程；在会话外调用会得到 HTTP 401。峰哥 2026-12-17 定的方案 A 就是「复制一份
E5 PPT，在此基础上只换指标与视频，其余规格不变」，所以本脚本直接：
  1. 文字：封面 / 规格表 / 结论页 / 34 个 case 页的臂名、副标题、PSNR、极差
  2. 图片：平均卡片图、逐例折线图（63 号产物）——换图片部件的字节，位置不动
  3. 视频：34 个 case 页最右一列（E5 → E7）的 mp4 与封面帧——换媒体部件的字节，
     `p:timing` 里的形状 id 不变，播放行为与 E5 版一致
  4. 新增：封面后插一页「评测口径」（峰哥：可以放一页，别多）
版式、坐标、字号、配色全部沿用 E5 版，不重新排版。

## 输入
  --src     E5 版 PPT（D:/ppt/20261216-海思vsFineSplat六方对比E5.pptx）
  --csv     sixway_e7.csv（62 号）        --stats sixway_e7_stats.json（62 号）
  --flops   flops_patch_gpp.json（50/51 号） --fig-dir figures_sixway_e7（63 号）
  --vid-root sixway_e7_video（64 号）：<case>/b004/{walkthrough.mp4, frames/frame_0000.png}
  --out     输出 PPT（默认 D:/ppt/20261217-海思vsFineSplat六方对比E7.pptx）

## E7 规格行的数字怎么来
E7 只改训练侧（随机背景 + alpha_dense_loss），推理结构与 B003 逐键相同，
FLOPs / 参数量 / 时延 / 显存与 B003 行完全一致——表里直接写 B003 行的实测值，
并在表下注明「继承 B003 实测」，不另造数字。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ARMS = ("hisi", "fs224", "fs448", "b002", "b003", "b004")
E7_NAME = "E7 opacity loss"
E7_SUB = "448² p8/gpp64 · 2/4/8 层 · α loss"
FONT = "Microsoft YaHei"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


# ---------- 文本工具（保留首个 run 的格式） ----------
def set_text(shape, text):
    """整段改写：保留第一段首 run 的格式，删掉其余 run/段。"""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    for p in list(tf.paragraphs)[1:]:
        p._p.getparent().remove(p._p)
    runs = p0.runs
    if not runs:
        p0.add_run()
        runs = p0.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def para_replace(para, old, new):
    """跨 run 的子串替换：命中段用命中处 run 的格式，前后 run 边界保持。"""
    runs = para.runs
    text = "".join(r.text for r in runs)
    idx = text.find(old)
    if idx < 0:
        return False
    end = idx + len(old)
    pos = 0
    for r in runs:
        rs, re_ = pos, pos + len(r.text)
        pos = re_
        if re_ <= idx or rs >= end:
            continue
        ls, le = max(idx, rs) - rs, min(end, re_) - rs
        if rs <= idx and re_ >= end:
            r.text = r.text[:ls] + new + r.text[le:]
        elif rs <= idx:
            r.text = r.text[:ls] + new
        else:
            r.text = r.text[le:]
    return True


def shape_text_replace(shape, pairs):
    hit = 0
    for p in shape.text_frame.paragraphs:
        for old, new in pairs:
            while para_replace(p, old, new):
                hit += 1
    return hit


def by_id(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    sys.exit(f"❌ 幻灯片缺 shape id={sid}（E5 模板结构变了？）")


def replace_part_blob(slide, rid, data):
    part = slide.part.related_part(rid)
    part._blob = data


def picture_blob_replace(slide, png_path):
    pics = [sh for sh in slide.shapes if sh.shape_type == 13]
    if len(pics) != 1:
        sys.exit(f"❌ 整页插图页应有 1 张图片，实得 {len(pics)}")
    rid = pics[0]._element.xpath(".//a:blip/@r:embed")[0]
    replace_part_blob(slide, rid, Path(png_path).read_bytes())


def rightmost_movie_replace(slide, mp4_path, poster_path):
    """把一页里最右一列的视频（E5 那一臂）换成 E7 的 mp4 + 封面帧。"""
    pics = [el for el in slide._element.xpath(".//p:pic")
            if el.xpath(".//a:videoFile")]
    if len(pics) != 6:
        sys.exit(f"❌ case 页应有 6 个视频形状，实得 {len(pics)}")
    pic = max(pics, key=lambda e: int(e.xpath("./p:spPr/a:xfrm/a:off/@x")[0]))
    rids = set(pic.xpath(".//a:videoFile/@r:link"))
    for el in pic.iter():
        if el.tag.endswith("}media") and el.get(R_NS + "embed"):
            rids.add(el.get(R_NS + "embed"))
    if len(rids) != 2:
        sys.exit(f"❌ 视频形状应引用 2 个媒体关系（video + p14 media），实得 {rids}")
    mp4 = Path(mp4_path).read_bytes()
    for rid in rids:
        replace_part_blob(slide, rid, mp4)
    blip = pic.xpath(".//a:blip/@r:embed")[0]
    replace_part_blob(slide, blip, Path(poster_path).read_bytes())


# ---------- 口径页 ----------
def add_protocol_slide(prs):
    """封面后插一页口径页。坐标 = 65 号 DSL 设计稿 ×0.75（成品 pt）。"""
    s = prs.slides.add_slide(prs.slides[0].slide_layout)
    lst = prs.slides._sldIdLst
    el = list(lst)[-1]
    lst.remove(el)
    lst.insert(1, el)

    def rect(x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, radius=None):
        sh = s.shapes.add_shape(shape, Pt(x), Pt(y), Pt(w), Pt(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(color)
        sh.line.fill.background()
        if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        return sh

    def text(x, y, w, h, runs, size, color, bold=False, spacing=1.35):
        tb = s.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Pt(0))
        p = tf.paragraphs[0]
        p.line_spacing = spacing
        r = p.add_run()
        r.text = runs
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

    rect(0, 0, 960, 540, "FFFFFF")
    rect(0, 0, 960, 6, "1E4FA8")
    text(45, 19.5, 870, 26, "评测口径：数字可比的前提", 21, "1A2230", True, 1.2)
    rect(45, 52, 66, 3, "1E4FA8")
    text(45, 63, 870, 14,
         "三条铁律缺一则数字不可比 · 评测视角与统计方法 · E7 的训练配方", 11.25, "4A5568")

    cards = [
        ("铁律 1 · 渲染统一 704²，输入各自原生", "1E4FA8", "EFF4FB",
         "海思 704 / 原版 224 / 448 增训 448 / 896 增训 896 / B003 与 E7 448。"
         "推理后一律渲到 704×704 再算 PSNR——同一份 PLY 从 224² 渲到 704² 会掉约 7 dB，"
         "不同分辨率的 PSNR 不可比。"),
        ("铁律 2 · 位姿统一喂竞品位姿", "1E4FA8", "EFF4FB",
         "六个 arm 全部用海思端侧 cameras_mvp.json（gt_pose_gt_intr）。"
         "若让各家自估位姿，差距里会混进位姿估计质量（自估比竞品位姿低 0.4～1.3 dB），"
         "不能归因于模型。"),
        ("铁律 3 · 只跑 Stage-1，不做 Stage-2 精修", "1E4FA8", "EFF4FB",
         "海思竞品只有 stage1；FineSplat 官方对比也不跑 stage2；2Xplat 系本身无 stage2。"
         "FineSplat 侧 STAGE2_STEPS=0（已实测与官方默认 4 步逐位相同）。"),
        ("评测视角 · 输入 10 视角自一致（self）", "8E44AD", "F6F1FB",
         "每个输入位姿渲一次、与对应输入图算整图 PSNR，10 视角取均值；alpha 手工合成白底，"
         "无 mask（含约 4.6% 白底惩罚）。这是自一致评测，不是留出视角评测。"),
        ("统计 · 34 例配对检验", "8E44AD", "F6F1FB",
         "逐例配对：均值差 + 配对 t 检验 95% CI + bootstrap 95% CI（10000 次）+ 胜负数。"
         "CI 含零即统计上不可区分，不凭均值下结论。"),
        ("E7 配方 · B003 续训 + 随机背景 + alpha loss", "14A0A8", "E8F8F9",
         "基座 = B003（E3 C80K）权重，续训 80K；训练时背景逐视角随机，加 alpha_dense_loss"
         "（w=0.1）促使 opacity 饱和。推理结构与 B003 相同；与 B003 的差异含「多训 80K」，"
         "不能单独归因于 alpha 机制。"),
    ]
    for i, (title, color, bg, body) in enumerate(cards):
        x = 45 + (i % 3) * 294
        y = 112.5 if i < 3 else 258.0
        rect(x, y, 282, 130, bg, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
        text(x + 10.5, y + 10.5, 261, 15, title, 12, color, True, 1.2)
        text(x + 10.5, y + 30, 261, 96, body, 9.75, "4A5568", False, 1.4)
    rect(45, 442.5, 870, 1, "D6DCE5")
    text(45, 452, 870, 30,
         "主榜所有数字：704×704 渲染 · 10 个输入视角自一致 PSNR · 34 个真实拍摄场景"
         "（海思端侧重建拍摄数据 v2）。与 FineSplat 官方「留出视角」评测口径不同，不可混谈。",
         9.75, "8B97A8", False, 1.5)
    return s


# ---------- 主流程 ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/ppt/20261216-海思vsFineSplat六方对比E5.pptx")
    ap.add_argument("--csv", default="D:/output/results/hisilicon_bench/sixway_e7.csv")
    ap.add_argument("--stats", default="D:/output/results/hisilicon_bench/sixway_e7_stats.json")
    ap.add_argument("--flops", default="D:/output/results/hisilicon_bench/flops_patch_gpp.json")
    ap.add_argument("--fig-dir", default="D:/output/results/hisilicon_bench/figures_sixway_e7")
    ap.add_argument("--vid-root", default="D:/output/results/hisilicon_bench/sixway_e7_video")
    ap.add_argument("--out", default="D:/ppt/20261217-海思vsFineSplat六方对比E7.pptx")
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
        sys.exit(f"❌ 缺 E5 模板 {src}")
    if out.resolve() != src.resolve():
        shutil.copyfile(src, out)
    prs = Presentation(str(out))
    if len(prs.slides) != 39:
        sys.exit(f"❌ E5 模板应为 39 页，实得 {len(prs.slides)}")

    # ── P01 封面
    s0 = prs.slides[0]
    set_text(by_id(s0, 265), "2026-12-17")
    set_text(by_id(s0, 267), "E7 opacity loss 加入 · 六方渲染质量对比")
    cover = by_id(s0, 275)
    set_text(cover, f"海思 {avg['hisi']:.2f} | 224 {avg['fs224']:.2f} | 448 {avg['fs448']:.2f} "
                    f"| 896 {avg['b002']:.2f} | B003 {avg['b003']:.2f} | E7 {avg['b004']:.2f} dB")
    print("✅ 封面")

    # ── P03/P04 整页插图
    picture_blob_replace(prs.slides[1], Path(a.fig_dir) / "sixway_e7_avg.png")
    picture_blob_replace(prs.slides[2], Path(a.fig_dir) / "sixway_e7_curve.png")
    print("✅ 平均卡片图 / 逐例折线图")

    # ── P05 规格表
    s3 = prs.slides[3]
    set_text(by_id(s3, 841), "计算量：E7 只改训练侧，推理算力与 B003 完全相同")
    set_text(by_id(s3, 843), "同一 2Xplat 架构内只改 patch/gpp/输入分辨率/训练配方 · 前向 10 视角 · "
                             "按演进时间顺序（与视频页 arm 顺序一致）")
    tbl = next(sh.table for sh in s3.shapes if sh.has_table)
    e5_rows = [r for r in tbl.rows if "E5" in r.cells[0].text]
    if len(e5_rows) != 1:
        sys.exit(f"❌ 规格表应有 1 行 E5，实得 {len(e5_rows)}")
    rel = b3["gflops"] / fl_by["p4g4_448"]["gflops"] * 100
    vals = ["E7 配方（448²） ▲", b3.get("n_layers", "2/4/8"), str(b3["patch"]), str(b3["gpp"]),
            f"{b3['tokens_per_view']:,}", f"{b3['n_gaussians_total']:,}",
            f"{b3['n_param']/1e6:.2f} M", f"{b3['gflops']:,.1f}",
            f"{b3.get('fwd_sec', float('nan')):.3f}", f"{b3.get('mem_gib', float('nan')):.2f}",
            f"{rel:.1f}%"]
    for c, v in zip(e5_rows[0].cells, vals):
        c.text_frame.paragraphs[0].runs[0].text = v
        for r in c.text_frame.paragraphs[0].runs[1:]:
            r._r.getparent().remove(r._r)
    set_text(by_id(s3, 846), f"① E7：算力 1.00×，PSNR {c43['mean_diff']:+.2f} dB")
    set_text(by_id(s3, 847), "随机背景 + alpha_dense_loss 只在训练时生效；推理的参数量 / FLOPs / "
                             "时延 / 显存与 B003 逐项相同，高斯数不变")
    set_text(by_id(s3, 858), "为什么 token 减少的收益远大于 gpp 放大的代价")
    set_text(by_id(s3, 860),
             f"口径：{fl['flops_convention']}；{fl['num_views']} 视角。不含反向（训练约 3×）、不含 gsplat "
             "光栅化（渲染成本与高斯数强相关，端侧部署需另测）。B001 属 FineSplat 架构，故在同一 2Xplat "
             "代码上构造各配置以隔离架构差异。▲ E7 行继承 B003 行的实测值：随机背景与 alpha loss 只在"
             "训练时存在，推理结构与 B003 逐键相同，50 号未单独重测。海思竞品只有产物 PLY、无推理代码，"
             f"其高斯数 {st['n_gaussians']['hisi']:,} = 2^10 × 7 × 173 不能被 10 整除、反推不出 patch/gpp，"
             "PLY 为 SH degree 3（FineSplat 系为 degree 1），故 FLOPs 与参数量标「不可测」而非留空。")
    print("✅ 规格表")

    # ── P06-P39 case 页：臂名 / 副标题 / PSNR / 极差 / 视频
    n_vid = 0
    for s in list(prs.slides)[4:38]:
        title = next(sh.text_frame.text for sh in s.shapes
                     if sh.has_text_frame and "六方内插轨迹视频" in sh.text_frame.text)
        case = title.split("\u3000")[0].strip()
        r = by_case[case]
        vals = [float(r[k]) for k in ARMS]
        name_box = next(sh for sh in s.shapes if sh.has_text_frame and sh.text_frame.text == "E5 cascade")
        xcol = name_box.left
        col_boxes = sorted((sh for sh in s.shapes if sh.has_text_frame
                            and abs(sh.left - xcol) < Emu(360000)),
                           key=lambda sh: sh.top)
        if len(col_boxes) != 3:
            sys.exit(f"❌ {case}: E7 列应有 3 个文本框，实得 {len(col_boxes)}")
        set_text(col_boxes[0], E7_NAME)
        set_text(col_boxes[1], E7_SUB)
        set_text(col_boxes[2], f"PSNR {vals[5]:.2f}")
        summ = next(sh for sh in s.shapes if sh.has_text_frame
                    and sh.text_frame.text.startswith("本页 PSNR 极差"))
        old_tail = summ.text_frame.text.split("）", 1)[1]
        set_text(summ, f"本页 PSNR 极差 {max(vals) - min(vals):.2f} dB（最高 {max(vals):.2f} / "
                       f"最低 {min(vals):.2f}）{old_tail}")
        vd = Path(a.vid_root) / case / "b004"
        mp4, poster = vd / "walkthrough.mp4", vd / "frames" / "frame_0000.png"
        if not mp4.is_file() or not poster.is_file():
            sys.exit(f"❌ {case}: 缺 E7 视频 {mp4} 或封面帧 {poster}")
        rightmost_movie_replace(s, mp4, poster)
        n_vid += 1
    print(f"✅ case 页 {n_vid} 个（臂名 / PSNR / 极差 / 视频）")

    # ── P40 结论
    s38 = prs.slides[38]
    set_text(by_id(s38, 810), "① E7 vs B003")
    set_text(by_id(s38, 811), f"{c43['mean_diff']:+.2f} dB")
    set_text(by_id(s38, 812), f"{w43}/{n} 例胜出；{'CI 跨零 → 不可区分' if cross43 else 'CI 不含零 → 显著'}")
    set_text(by_id(s38, 822), "④ E7 vs 海思")
    set_text(by_id(s38, 823), f"{c4h['mean_diff']:+.2f} dB")
    set_text(by_id(s38, 824), f"{w4h}/{n} 例胜出")
    set_text(by_id(s38, 832),
             "2. E7 与 B003 的推理结构完全相同（448²/p8/gpp64，2/4/8 层，高斯数都 2,007,040），"
             "算力逐项相同；差异只在训练侧：随机背景 + alpha_dense_loss（w=0.1）。")
    set_text(by_id(s38, 833),
             f"3. E7 由 B003（E3 C80K）续训 80K 得到，{c43['mean_diff']:+.2f} dB（{w43}/{n} 胜）含「alpha 机制 + 多训 80K」，"
             "不能单独归因；严格归因需补白背景续训对照组。")
    set_text(by_id(s38, 834),
             "4. E7 的训练目标是让 opacity 饱和（像素级 alpha 已接近 1）；本榜只评 RGB 自一致 PSNR，"
             "alpha 分布需另看高斯级 opacity 直方图（70 号 ABC_OPACITY_HIST=1）。")
    box79 = by_id(s38, 837)
    shape_text_replace(box79, [("B003/B004", "B003/E7"),
                               ("与 FLOPs 表同口径。", "与 FLOPs 表同口径；E7 行继承 B003 实测值。")])
    print("✅ 结论页")

    # ── P02 口径页
    add_protocol_slide(prs)
    print("✅ 口径页（插在封面后）")

    prs.save(str(out))
    print(f"🎉 {len(prs.slides)} 页 → {out}  ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
