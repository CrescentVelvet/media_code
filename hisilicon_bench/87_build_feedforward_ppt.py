#!/usr/bin/env python3
"""87_build_feedforward_ppt.py — 前馈式测试用例（B000 / B003 / B006）三方对比 PPT。

版式沿用 hisilicon_bench 对比稿家族（20261210 三方起）：960×540pt，顶部 6pt 蓝条，口径页 + 两张整页图
+ 规格表 + 52 个 case 视频页（一行三列）+ 结论页。python-pptx 直接新建（slidep 在 WorkBuddy 会话外 401）。

数据：
  PSNR_PER_CASE.csv   逐例 PSNR / 高斯数 / 标记
  figures_feedforward_threeway/{ff_avg,ff_curve}.png（85 号）
  feedforward_threeway_video/<uid>/<arm>/{walkthrough.mp4, poster.png}（84 / 86 号）
  flops_patch_gpp.json（50 号）

用法（Windows py）：
  py 87_build_feedforward_ppt.py --out "D:/ppt/20261231-前馈式测试B000-B003-B006三方对比.pptx"
"""
from __future__ import annotations
import argparse, csv, json, os, statistics as st
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from pptx.util import Pt

SLIDE_W, SLIDE_H = 960.0, 540.0
FONT = "Microsoft YaHei"
ROOT = r"D:/dataset/实验结果/前馈式测试用例-B000-B003-B006-三方评测"
ARMS = [("b000", "B000 海思竞品", "704² · 竞品 stage1", "D9534F"),
        ("b003", "B003 448 消融", "448² p8/gpp64 · 2/4/8 层", "8E44AD"),
        ("b006", "B006 768 消融", "768² p8/gpp16 · 2/4/8 层", "14A0A8")]
MARGIN, GAP = 16.0, 10.0
VID_W = (SLIDE_W - 2 * MARGIN - 2 * GAP) / 3.0     # 302.67
XS = [MARGIN + j * (VID_W + GAP) for j in range(3)]
LABEL_TOP, VID_TOP = 78.0, 124.0
SUMMARY_Y = 446.0


def _rect(slide, x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sh = slide.shapes.add_shape(shape, Pt(x), Pt(y), Pt(w), Pt(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor.from_string(color)
    sh.line.fill.background()
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = radius
    return sh


def _text(slide, x, y, w, h, text, size, color, bold=False, spacing=1.25, align=None):
    tb = slide.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.auto_size = MSO_AUTO_SIZE.NONE
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Pt(0))
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        if align is not None:
            p.alignment = align
        r = p.add_run(); r.text = ln
        r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = RGBColor.from_string(color)
        rPr = r._r.get_or_add_rPr()
        ea = rPr.find(qn("a:ea"))
        if ea is None:
            ea = rPr.makeelement(qn("a:ea"), {}); rPr.append(ea)
        ea.set("typeface", FONT)
    return tb


def _blank(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    return s


def _topbar(s):
    _rect(s, 0, 0, SLIDE_W, 6, "1E4FA8")


def _title(s, title, subtitle=None):
    _rect(s, 0, 0, SLIDE_W, 6, "1E4FA8")
    _text(s, 45, 16, 870, 26, title, 20, "1A2230", True, 1.15)
    _rect(s, 45, 44, 66, 3, "1E4FA8")
    if subtitle:
        _text(s, 45, 52, 870, 14, subtitle, 11, "4A5568", False, 1.2)


def _full_image(s, img):
    _rect(s, 0, 0, SLIDE_W, 6, "1E4FA8")
    s.shapes.add_picture(str(img), Pt(0), Pt(8), width=Pt(SLIDE_W), height=Pt(SLIDE_H - 8))


def load_data(csv_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    cases = sorted({(r["split"], r["case_id"]) for r in rows},
                   key=lambda x: (0 if x[0] == "object" else 1, int(x[1][4:])))
    d, flags, names = {}, {}, {}
    for r in rows:
        key = (r["split"], r["case_id"])
        d[key + (r["model"],)] = float(r["psnr_704"])
        flags[key] = r.get("source_flags", ""); names[key] = r.get("source_name", "")
    return cases, d, flags, names


def uid(split, case):
    return f"{split[:3]}_{case}"


def build_cover(prs, m):
    s = _blank(prs)
    _rect(s, 0, 0, SLIDE_W, 8, "1E4FA8")
    _text(s, 45, 33, 300, 14, "3D RECONSTRUCTION BENCHMARK", 11.25, "8B97A8", False, 1.1)
    _text(s, 780, 33, 135, 14, "2026-12-31", 11.25, "8B97A8", False, 1.1, 3)
    _text(s, 45, 140, 870, 100,
          "海思竞品 · B003 448 消融 · B006 768 消融\n前馈式测试 · 三方渲染质量对比",
          33, "0E3F8C", True, 1.22)
    _rect(s, 45, 264, 66, 3, "1E4FA8")
    _text(s, 45, 278, 870, 30, "Three-way Render Quality Benchmark across 52 Real Captures",
          18, "3D7BD9", False, 1.2)
    _text(s, 45, 320, 870, 26,
          "统一 704×704 渲染　·　输入的 10 视角自一致 PSNR　·　白底 alpha 合成　·　整图无 mask",
          15, "4A5568", False, 1.3)
    _rect(s, 45, 447, 870, 1, "D6DCE5")
    _text(s, 45, 465, 300, 16, "三维重建评测组", 12, "1A2230", True, 1.2)
    _text(s, 45, 485, 400, 14, "数据集：前馈式测试用例（物体 14 + 人像 38 · 每例 10 视角）", 11.25, "8B97A8", False, 1.2)
    _text(s, 560, 465, 355, 14, "平均 PSNR", 11.25, "8B97A8", False, 1.2, 3)
    _text(s, 430, 485, 485, 14,
          f"B000 {m['B000']:.2f} | B003 {m['B003']:.2f} | B006 {m['B006']:.2f} dB",
          11.25, "4A5568", False, 1.2, 3)
    return s


def build_protocol(prs):
    s = _blank(prs)
    _title(s, "评测口径：数字可比的前提", "三条铁律缺一则数字不可比 · 评测视角与统计方法 · 三个模型的配方")
    cards = [
        ("铁律 1 · 渲染统一 704²，输入各自原生", "1E4FA8", "EFF4FB",
         "B000 704 / B003 448 / B006 768。推理后一律渲到 704×704 再算 PSNR——同一份 PLY 从 224² 渲到 704² 会掉约 7 dB，"
         "不同分辨率的 PSNR 不可比。"),
        ("铁律 2 · 各自原生位姿", "1E4FA8", "EFF4FB",
         "B000 用采集端 cameras.json（hisi 格式，走 hisi_cameras 函数）；B003 / B006 用转换出的 cameras_mvp.json（c2w 权威，w2c=inv(c2w)）。"
         "三臂各自在自己的坐标系里建轨迹与渲染。"),
        ("铁律 3 · 只跑 Stage-1，不做 Stage-2 精修", "1E4FA8", "EFF4FB",
         "B000 是海思端侧 stage1 模型；B003 / B006 由 2Xplat Stage-1 前向一次出 PLY，没有 stage2 精修。"),
        ("评测视角 · 输入 10 视角自一致（self）", "8E44AD", "F6F1FB",
         "每个输入位姿渲一次、与对应输入图算整图 PSNR，10 视角取均值；alpha 合成白底、无 mask。"
         "这是自一致评测，不是留出视角评测。"),
        ("统计 · 52 例（物体 14 + 人像 38）", "8E44AD", "F6F1FB",
         "逐例配对：均值差 + 配对 t + 胜负数。物体 case006（源标「不可用」）、case011（「非正式用例」）保留在 52 例内，"
         "另给剔除后的 50 例子集。"),
        ("三个 arm · 配方", "14A0A8", "E8F8F9",
         "B000 海思竞品（dynamic / fp16_fast，1,240,064 高斯）；B003 448² p8/gpp64 · 80K（2,007,040 高斯）；"
         "B006 768² p8/gpp16 · 28K（1,474,560 高斯）。"),
    ]
    for i, (title, color, bg, body) in enumerate(cards):
        x = 45 + (i % 3) * 294
        y = 112.5 if i < 3 else 258.0
        _rect(s, x, y, 282, 130, bg, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
        _text(s, x + 10.5, y + 10.5, 261, 15, title, 12, color, True, 1.2)
        _text(s, x + 10.5, y + 30, 261, 96, body, 9.75, "4A5568", False, 1.4)
    _rect(s, 45, 442.5, 870, 1, "D6DCE5")
    _text(s, 45, 452, 870, 26,
          "主榜所有数字：704×704 渲染 · 10 个输入视角自一致 PSNR · 前馈式测试用例 52 例（物体 14 + 人像 38，每例 10 视角）。"
          "B000 用输出 PLY + cameras.json 走 common gsplat；B003 / B006 用 72 号原生推理渲染口径。",
          9.75, "8B97A8", False, 1.5)
    return s


def build_spec(prs, fl, fl_by, m, n):
    s = _blank(prs)
    b3, b6 = fl_by["p8g64_448"], fl_by["p8g16_768"]
    _title(s, "规格：B006 768² 把 token 提到 2.94×，高斯数降到 0.73×",
           "同一 2Xplat 架构内只改 patch/gpp/输入分辨率/训练配方 · 前向 10 视角 · 按演进时间顺序（与视频页 arm 顺序一致）")
    head = ["配置（输入分辨率）", "层数", "patch", "gpp", "token/视角", "高斯总数", "参数量", "GFLOPs", "时延(s)", "显存GiB", "相对 B003"]
    rows = [
        ["海思竞品 B000（704²）", "—", "—", "—", "—", "1,240,064", "不可测", "不可测", "不可测", "不可测", "—"],
        [f"B003（448²） ▲", "2/4/8", str(b3["patch"]), str(b3["gpp"]), f"{b3['tokens_per_view']:,}",
         f"{b3['n_gaussians_total']:,}", f"{b3['n_param']/1e6:.2f} M", f"{b3['gflops']:,.1f}",
         f"{b3.get('fwd_sec', float('nan')):.3f}", f"{b3.get('mem_gib', float('nan')):.2f}", "100%"],
        ["B006（768²） ★", "2/4/8", str(b6["patch"]), str(b6["gpp"]), f"{b6['tokens_per_view']:,}",
         f"{b6['n_gaussians_total']:,}", f"{b6['n_param']/1e6:.2f} M", f"{b6['gflops']:,.1f}",
         f"{b6.get('fwd_sec', float('nan')):.3f}", f"{b6.get('mem_gib', float('nan')):.2f}", f"{b6['gflops']/b3['gflops']*100:.1f}%"],
    ]
    # 表格：手工逐格画文本框，避免 python-pptx 原生表格样式不可控
    tx0, ty0, cw = 45.0, 100.0, [148, 42, 40, 40, 60, 72, 70, 70, 56, 64, 60]
    rh = 26.0
    tot_w = sum(cw)
    for j, h in enumerate(head):
        x = tx0 + sum(cw[:j])
        _rect(s, x, ty0, cw[j], rh, "1E4FA8")
        _text(s, x + 2, ty0 + 6, cw[j] - 4, 14, h, 9.5, "FFFFFF", True, 1.1, 2)
    for i, row in enumerate(rows):
        y = ty0 + rh * (i + 1)
        bg = "FDF2F2" if i == 0 else ("F6F1FB" if i == 1 else "E8F8F9")
        col = "D9534F" if i == 0 else ("8E44AD" if i == 1 else "14A0A8")
        for j, v in enumerate(row):
            x = tx0 + sum(cw[:j])
            _rect(s, x, y, cw[j], rh, bg)
            _rect(s, x, y, cw[j], 0.7, "E2E8F0")
            _text(s, x + 2, y + 6.5, cw[j] - 4, 14, str(v), 9.5, col if j == 0 else ("8B97A8" if v == "不可测" else "1A2230"), j == 0, 1.1, 2)
    # 4 张结论卡
    cards = [
        ("① B006 vs B003（52 例）", "14A0A8", "E8F8F9",
         f"PSNR {m['B006']:.2f} vs {m['B003']:.2f} dB，{m['B006'] - m['B003']:+.2f} dB，52/52 例胜出。"),
        ("② 算力代价（50 号实测）", "1E4FA8", "EFF4FB",
         f"FLOPs {b3['gflops']:,.0f} → {b6['gflops']:,.0f} G（{b6['gflops']/b3['gflops']:.2f}×），时延 {b3.get('fwd_sec', 0):.3f} → {b6.get('fwd_sec', 0):.3f} s，"
         f"显存 {b3.get('mem_gib', 0):.2f} → {b6.get('mem_gib', 0):.2f} GiB；高斯数 2,007,040 → 1,474,560（0.73×）。"),
        ("③ 高斯数是分辨率的副产物", "8E44AD", "F6F1FB",
         "B003 每视角 (448/8)²×64 = 200,704；B006 每视角 (768/8)²×16 = 147,456。B006 并非靠加高斯刷分，高斯反而更少。"),
        ("④ B006 与 B000 的差距", "D9534F", "FDF2F2",
         f"B006 比 B000 {m['B006'] - m['B000']:+.2f} dB（52 例均值），仍落后竞品；B003 比 B000 {m['B003'] - m['B000']:+.2f} dB。"),
    ]
    for i, (t, c, bg, body) in enumerate(cards):
        x = 45 + (i % 2) * 441
        y = 222 + (i // 2) * 118
        _rect(s, x, y, 429, 108, bg, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
        _text(s, x + 12, y + 8, 405, 15, t, 12, c, True, 1.2)
        _text(s, x + 12, y + 28, 405, 74, body, 10, "4A5568", False, 1.4)
    _text(s, 45, 466, 870, 40,
          f"口径：{fl.get('flops_convention', '')}；{fl.get('num_views', 10)} 视角。不含反向（训练约 3×）、不含 gsplat 光栅化（渲染成本与高斯数强相关，端侧部署需另测）。"
          "海思竞品只有产物 PLY、无推理代码，其高斯数 1,240,064 不能被 10 整除、反推不出 patch/gpp，PLY 为 SH degree 3（FineSplat 系为 degree 1），故 FLOPs / 参数量 / 时延 / 显存标「不可测」而非留空。"
          "B003 / B006 的时延与显存来自 50 号同一套 3090 实测（见 flops_patch_gpp.json 的 timing_source）。",
          8.5, "8B97A8", False, 1.45)
    return s


def build_psnr_1080(prs, csv_path, sum_path):
    """新增页：1080×1080 重渲染口径的 PSNR 对照表（704 并排）。"""
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    summ = list(csv.DictReader(open(sum_path, encoding="utf-8")))
    by = {(r["split"], r["model"]): r for r in summ}
    def wins(hi, lo, col):
        v = [float(r[hi + col]) > float(r[lo + col]) for r in rows]
        return f"{sum(v)}/{len(v)}"
    d_bb_704 = st.mean(float(r["B006_704"]) - float(r["B000_704"]) for r in rows)
    d_bb_1080 = st.mean(float(r["B006_1080"]) - float(r["B000_1080"]) for r in rows)
    d_b3_704 = st.mean(float(r["B006_704"]) - float(r["B003_704"]) for r in rows)
    d_b3_1080 = st.mean(float(r["B006_1080"]) - float(r["B003_1080"]) for r in rows)
    s = _blank(prs)
    _title(s, "1080² 复核：提高渲染分辨率后排序不变，B006 仍落后 B000 0.36 dB",
           "同一批 PLY 只改渲染分辨率（704² → 1080²）：GT 由源图重裁 1080²、内参 ×1080/704 · 10 输入视角自一致 PSNR")
    head = ["集合", "模型", "n", "704² 均值", "1080² 均值", "Δ（1080−704）"]
    cw = [96, 176, 44, 150, 150, 150]
    tx0, ty0, rh = 45.0, 92.0, 21.0
    for j, h in enumerate(head):
        x = tx0 + sum(cw[:j]); _rect(s, x, ty0, cw[j], rh, "1E4FA8")
        _text(s, x + 2, ty0 + 6, cw[j] - 4, 14, h, 9.5, "FFFFFF", True, 1.1, 2)
    names = {"object": "物体", "portrait": "人像", "all": "全部 52 例"}
    cols = {"B000": "D9534F", "B003": "8E44AD", "B006": "14A0A8"}
    bgs = {"B000": "FDF2F2", "B003": "F6F1FB", "B006": "E8F8F9"}
    k = 1
    for split in ("object", "portrait", "all"):
        for mod in ("B000", "B003", "B006"):
            r = by[(split, mod)]
            y = ty0 + rh * k
            vals = [names[split], {"B000": "B000 海思竞品", "B003": "B003 448 消融", "B006": "B006 768 消融"}[mod],
                    r["n"], f"{float(r['psnr_704']):.2f}", f"{float(r['psnr_1080']):.2f}",
                    f"{float(r['delta_1080_minus_704']):+.2f}"]
            for j, v in enumerate(vals):
                x = tx0 + sum(cw[:j]); _rect(s, x, y, cw[j], rh, bgs[mod])
                _rect(s, x, y, cw[j], 0.7, "E2E8F0")
                _text(s, x + 2, y + 6, cw[j] - 4, 14, v, 9.5, cols[mod] if j == 1 else "1A2230", j == 1, 1.1, 2)
            k += 1
    cards = [
        ("① 1080² 下 B006 vs B000", "D9534F", "FDF2F2",
         f"B006 比 B000 {d_bb_1080:+.2f} dB（704 时 {d_bb_704:+.2f}），1080 下 {wins('B006', 'B000', '_1080')} 例胜出——"
         f"提高渲染分辨率后差距没有缩小，B006 仍落后竞品 0.36 dB。"),
        ("② 1080² 下 B006 vs B003", "14A0A8", "E8F8F9",
         f"B006 比 B003 {d_b3_1080:+.2f} dB（704 时 {d_b3_704:+.2f}），{wins('B006', 'B003', '_1080')} 例胜出，优势保持。"),
        ("③ 分辨率效应一致", "1E4FA8", "EFF4FB",
         "三臂在 1080² 都比各自 704² 低 0.53～0.63 dB（人像掉得比物体多）；排序不变：B000 > B006 > B003。"),
    ]
    for i, (t, c, bg, body) in enumerate(cards):
        x = 45 + i * 294
        y = 318.0
        _rect(s, x, y, 282, 112, bg, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
        _text(s, x + 12, y + 8, 258, 15, t, 11.5, c, True, 1.2)
        _text(s, x + 12, y + 28, 258, 78, body, 9.5, "4A5568", False, 1.4)
    _text(s, 45, 446, 870, 44,
          "口径：与 704² 完全一致（原始 SH、普通 opacity logit、白底 alpha 合成、整图 PSNR、10 输入视角自一致），"
          "只改渲染边长 1080²（内参 K × 1080/704）与 GT（源图重裁 1080²，非 704 上采样）。"
          "用 --res 704 在 object case001 复核逐位一致（29.1282 / 27.4286 / 28.7119）。逐例表见 PSNR_PER_CASE_704_1080.csv。",
          8.5, "8B97A8", False, 1.45)
    return s


def flops_by_note(fl):
    return fl.get("flops_convention", "")


def flops_by_views(fl):
    return fl.get("num_views", 10)


def build_case(prs, split, case, vals, flag, vid_root, src_name=""):
    s = _blank(prs)
    _rect(s, 0, 0, SLIDE_W, 6, "1E4FA8")
    label = "物体" if split == "object" else "人像"
    _text(s, 45, 12, 600, 22, f"{label} {case}　三方内插轨迹视频", 18, "1A2230", True, 1.15)
    _text(s, 660, 18, 255, 14, "10 个采集视角　·　3 个算法同轨迹", 10, "8B97A8", False, 1.15, 3)
    traj = "轨迹：10 个 context 机位串成开链，Catmull-Rom 位置 + SLERP 朝向，端点复制切线，不闭环　·　24 fps　·　正放倒放拼接　·　渲染 704×704"
    if flag:
        traj += f"　·　源数据标记：{flag}"
    _text(s, 45, 40, 870, 12, traj, 8.5, "4A5568" if not flag else "D9534F", False, 1.15)
    desc = src_name
    if split == "object" and desc.startswith("物体-"):
        desc = desc[len("物体-"):]
    elif split == "portrait":
        parts = desc.split("-")
        desc = "·".join(parts[1:]) if len(parts) > 1 else desc
    _text(s, 600, 31, 315, 11, desc[:34], 8, "8B97A8", False, 1.1, 3)
    for j, (arm, name, sub, col) in enumerate(ARMS):
        x = XS[j]
        _text(s, x, LABEL_TOP, VID_W, 16, name, 12.5, col, True, 1.1, 2)
        _text(s, x, LABEL_TOP + 17, VID_W, 11, sub, 8.25, "8B97A8", False, 1.1, 2)
        _text(s, x, LABEL_TOP + 31, VID_W, 16, f"PSNR {vals[arm]:.2f}", 14, col, True, 1.1, 2)
        u = uid(split, case)
        mp4 = os.path.join(vid_root, u, arm, "walkthrough.mp4")
        poster = os.path.join(vid_root, u, arm, "poster.png")
        if os.path.isfile(mp4) and os.path.isfile(poster):
            s.shapes.add_movie(mp4, Pt(x), Pt(VID_TOP), Pt(VID_W), Pt(VID_W), poster_frame_image=poster, mime_type="video/mp4")
        else:
            _rect(s, x, VID_TOP, VID_W, VID_W, "EEF2F7", MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
            _text(s, x, VID_TOP + VID_W / 2 - 8, VID_W, 16, "（缺视频）", 11, "D9534F", False, 1.1, 2)
    _rect(s, 45, 438, 870, 1, "D6DCE5")
    v = list(vals.values())
    _text(s, 45, 446, 870, 40,
          f"本页 PSNR 极差 {max(v) - min(v):.2f} dB（最高 {max(v):.2f} / 最低 {min(v):.2f}）　·　三个 arm 各自在自己的坐标系建同构轨迹（海思端侧系 / 2Xplat 归一化系），视觉等价",
          10.5, "4A5568", False, 1.35)
    return s


def build_conclusion(prs, cases, d, flags, m, mo, mp):
    s = _blank(prs)
    _rect(s, 0, 0, SLIDE_W, 6, "1E4FA8")
    _text(s, 45, 24, 400, 30, "结论", 24, "1A2230", True, 1.1)
    _rect(s, 45, 56, 66, 3, "1E4FA8")
    def wins(hi, lo, cs):
        return sum(1 for c in cs if d[c + (hi,)] > d[c + (lo,)])
    allc = cases
    cards = [
        ("① 全体 52 例", f"B000 {m['B000']:.2f} · B003 {m['B003']:.2f} · B006 {m['B006']:.2f}", "1A2230", "F2F5F9"),
        ("② B006 vs B003", f"+{m['B006'] - m['B003']:.2f} dB · {wins('B006', 'B003', allc)}/{len(allc)} 胜", "14A0A8", "E8F8F9"),
        ("③ B006 vs B000", f"{m['B006'] - m['B000']:+.2f} dB · {wins('B006', 'B000', allc)}/{len(allc)} 胜", "D9534F", "FDF2F2"),
        ("④ 物体 14 例", f"B006 {mo['B006']:.2f} vs B000 {mo['B000']:.2f} · B003 {mo['B003']:.2f}", "8E44AD", "F6F1FB"),
        ("⑤ 人像 38 例", f"B006 {mp['B006']:.2f} vs B000 {mp['B000']:.2f} · B003 {mp['B003']:.2f}", "14A0A8", "E8F8F9"),
    ]
    for i, (t, val, c, bg) in enumerate(cards):
        x = 45 + i * 176
        _rect(s, x, 74, 168, 86, bg, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
        _text(s, x + 9, 82, 150, 14, t, 10.5, c, True, 1.15)
        _text(s, x + 9, 102, 150, 50, val, 11.5, c, True, 1.25)
    _rect(s, 45, 174, 870, 1, "D6DCE5")
    lines = [
        "口径限定（引用数字前必须一并说明）",
        "1. 前馈式测试用例 52 例（物体 14 + 人像 38），每例 10 个输入视角、输入 10 视角自一致整图 PSNR@704²（无 mask，白底 alpha 合成）；输入分辨率各自原生（704 / 448 / 768）。",
        "2. B000 走 common gsplat 渲其导出 PLY；B003 / B006 走 72 号原生推理渲染。两者都是 704×704 整图 PSNR，但渲染链路来源不同。",
        f"3. B006 与 B003 非同步数（28K vs 80K）+ 不同分辨率/配方：B006 高 {m['B006'] - m['B003']:.2f} dB（{wins('B006', 'B003', allc)}/{len(allc)} 胜）同时含三因素，不能单独归因于分辨率。",
        f"4. B006 距 B000 还差 {m['B000'] - m['B006']:.2f} dB（B006 胜 {wins('B006', 'B000', allc)}/{len(allc)} 例）；B003 距 B000 差 {m['B000'] - m['B003']:.2f} dB。",
        "5. 物体 case006 源数据标「不可用」、case011 标「非正式用例」，按约定保留在 52 例均值中；剔除后 50 例：B000 25.27 / B006 24.96 / B003 23.66。",
        "6. 高斯数：B000 1,240,064；B003 2,007,040 = (448/8)²×64×10；B006 1,474,560 = (768/8)²×16×10。",
        "7. 三个 arm 的位姿/坐标系各不相同（B000 hisi 格式 cameras.json；B003/B006 prepared cameras_mvp.json），各自在自己的坐标系里建同构轨迹，视觉等价。",
    ]
    y = 184
    _text(s, 45, y, 870, 18, lines[0], 12, "1A2230", True, 1.2); y += 26
    for ln in lines[1:]:
        _text(s, 45, y, 870, 32, ln, 9.5, "4A5568", False, 1.35); y += 36
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "PSNR_PER_CASE.csv"))
    ap.add_argument("--flops", default=r"D:/output/results/hisilicon_bench/flops_patch_gpp.json")
    ap.add_argument("--fig-dir", default=r"D:/output/results/hisilicon_bench/figures_feedforward_threeway")
    ap.add_argument("--vid-root", default=r"D:/output/results/hisilicon_bench/feedforward_threeway_video")
    ap.add_argument("--out", default=r"D:/ppt/20261231-前馈式测试B000-B003-B006三方对比.pptx")
    a = ap.parse_args()

    cases, d, flags, names = load_data(a.csv)
    assert len(cases) == 52, len(cases)
    m = {k: st.mean(d[c + (k,)] for c in cases) for k in ("B000", "B003", "B006")}
    mo = {k: st.mean(d[c + (k,)] for c in cases if c[0] == "object") for k in ("B000", "B003", "B006")}
    mp = {k: st.mean(d[c + (k,)] for c in cases if c[0] == "portrait") for k in ("B000", "B003", "B006")}
    fl = json.load(open(a.flops, encoding="utf-8"))
    fl_by = {r["label"]: r for r in fl["results"]}

    prs = Presentation()
    prs.slide_width = Pt(SLIDE_W); prs.slide_height = Pt(SLIDE_H)
    build_cover(prs, m)
    build_protocol(prs)
    _full_image(_blank(prs), os.path.join(a.fig_dir, "ff_avg.png"))
    _full_image(_blank(prs), os.path.join(a.fig_dir, "ff_curve.png"))
    build_spec(prs, fl, fl_by, m, len(cases))
    build_psnr_1080(prs, os.path.join(ROOT, "PSNR_PER_CASE_704_1080.csv"), os.path.join(ROOT, "PSNR_SUMMARY_704_1080.csv"))
    missing = []
    for (split, case) in cases:
        vals = {"b000": d[(split, case, "B000")], "b003": d[(split, case, "B003")], "b006": d[(split, case, "B006")]}
        u = uid(split, case)
        for arm in ("b000", "b003", "b006"):
            if not os.path.isfile(os.path.join(a.vid_root, u, arm, "walkthrough.mp4")):
                missing.append(f"{u}/{arm}")
        build_case(prs, split, case, vals, flags.get((split, case), ""), a.vid_root, names.get((split, case), ""))
    build_conclusion(prs, cases, d, flags, m, mo, mp)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    prs.save(a.out)
    print(f"🎉 {len(prs.slides)} slides → {a.out}  ({os.path.getsize(a.out)/1e6:.0f} MB); missing videos: {len(missing)}")
    if missing:
        print("  missing:", missing[:10])


if __name__ == "__main__":
    main()