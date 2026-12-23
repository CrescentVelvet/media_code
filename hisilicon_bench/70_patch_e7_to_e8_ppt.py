#!/usr/bin/env python3
"""70_patch_e7_to_e8_ppt.py — 复制 E7 六方 PPT，改成五方 E8 版（本机 Windows 侧，python-pptx）。

## 改动（峰哥 2026-12-21：复制 E7 版，删原版 224 / 896 B002 / E7，加 E8 的 6K 与 40K）
  版式沿用：一行 N 列、名称在上视频在下、底部一行汇总；口径页、规格表、结论页结构不变。
  1. case 页：六列 → 五列。删掉第 2/4/6 列（fs224 / b002 / E7）的 3 个文本框 + 视频形状
     + `p:timing` 里对应的 `p:video` 节点；剩下的 hisi / fs448 / b003 三列按五列坐标
     （W=179.2，XS=[14, 201.2, 388.4, 575.6, 762.8]）重排并放大；再以 B003 列为模板
     深拷贝出两列文本框（改文字/颜色/shape id），视频用 `add_movie` 新挂。
  2. 封面 / 规格表 / 结论 / 口径页：按五方改文案；数字全部从 csv / stats / flops json 现算。
  3. 整页插图：换成 68 号的 fiveway_e8_{avg,curve}.png（换图片部件字节，位置不动）。

## 输入
  --src      E7 版 PPT（默认 D:/ppt/20261217-海思vsFineSplat六方对比E7.pptx）
  --csv/--stats/--flops/--fig-dir/--vid-root  62/63/50 号同款产物（67/68 号的 E8 版）
  --out      默认 D:/ppt/20261221-海思vsFineSplat五方对比E8.pptx
"""
from __future__ import annotations

import argparse
import copy
import csv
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

ARMS = ("hisi", "fs448", "b003", "e8_768_40k", "e8_768_40k_accpose")
NAMES = {"hisi": "海思竞品", "fs448": "448 增训 B001", "b003": "B003 消融",
         "e8_768_40k": "E8 40K 旧位姿", "e8_768_40k_accpose": "E8 40K 新位姿"}
SUBS = {"e8_768_40k": "768² p8/gpp16 · 位姿 v2", "e8_768_40k_accpose": "768² p8/gpp16 · 位姿 v3（新）"}
COLORS = {"e8_768_40k": "14A0A8", "e8_768_40k_accpose": "C43C6E"}
FONT = "Microsoft YaHei"

# 六列（E7 版）与五列（本版）的几何，单位 pt（与 60 / 48 号 DSL 坐标 ×0.75 一致）
XS6 = [14 + j * (148.7 + 8) for j in range(6)]
W6 = 148.7
XS5 = [14 + j * (179.2 + 8) for j in range(5)]
W5 = 179.2
VID_TOP = 124.0


# ---------- 文本工具 ----------
def set_text(shape, text):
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


def sp_set_text(sp, text, color=None):
    """直接操作 sp 元素的文本（深拷贝出来的形状没有 python-pptx 包装）。"""
    ts = sp.xpath(".//a:t")
    ts[0].text = text
    for t in ts[1:]:
        # 🔴 删多余的 a:t 必须连 run（a:r）一起删，留下 <a:r><a:rPr/></a:r> 是非法 XML
        #    （实测 PowerPoint 直接拒绝打开整份文件，python-pptx 却能正常读写）。
        r = t.getparent()
        if r.tag.endswith("}r"):
            r.getparent().remove(r)
        else:
            r.remove(t)
    if color:
        for clr in sp.xpath(".//a:srgbClr"):
            clr.set("val", color)


def by_id(slide, sid):
    for sh in slide.shapes:
        if sh.shape_id == sid:
            return sh
    sys.exit(f"❌ 幻灯片缺 shape id={sid}（E7 模板结构变了？）")


def replace_part_blob(slide, rid, data):
    slide.part.related_part(rid)._blob = data


def picture_blob_replace(slide, png_path):
    pics = [sh for sh in slide.shapes if sh.shape_type == 13]
    if len(pics) != 1:
        sys.exit(f"❌ 整页插图页应有 1 张图片，实得 {len(pics)}")
    replace_part_blob(slide, pics[0]._element.xpath(".//a:blip/@r:embed")[0],
                      Path(png_path).read_bytes())


def para_replace(para, old, new):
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
    for p in shape.text_frame.paragraphs:
        for old, new in pairs:
            while para_replace(p, old, new):
                pass


def set_color(shape, rgb):
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            r.font.color.rgb = RGBColor.from_string(rgb)


def _x_of(el):
    return int(el.xpath("./p:spPr/a:xfrm/a:off/@x")[0])


def _set_xfrm(el, x_pt, w_pt=None, h_pt=None):
    off = el.xpath("./p:spPr/a:xfrm/a:off")[0]
    off.set("x", str(int(round(x_pt * 12700))))
    if w_pt is not None:
        ext = el.xpath("./p:spPr/a:xfrm/a:ext")[0]
        ext.set("cx", str(int(round(w_pt * 12700))))
        if h_pt is not None:
            ext.set("cy", str(int(round(h_pt * 12700))))


# ---------- case 页 ----------
def rebuild_case_slide(slide, case, vals, vid_root):
    """六列 → 五列。vals 按 ARMS 顺序。"""
    spTree = slide._element.xpath("./p:cSld/p:spTree")[0]
    shapes = list(slide.shapes)
    labels = [sh for sh in shapes if sh.has_text_frame
              and sh.top is not None and 70 <= Emu(sh.top).pt <= 112]
    movies = [el for el in slide._element.xpath(".//p:pic") if el.xpath(".//a:videoFile")]
    if len(labels) != 18 or len(movies) != 6:
        sys.exit(f"❌ {case}: 期望 18 个标签框 + 6 个视频，实得 {len(labels)} / {len(movies)}")

    def col_of(x_pt):
        return min(range(6), key=lambda j: abs(x_pt - (XS6[j] + W6 / 2)))

    cols = {j: {"labels": [], "movie": None} for j in range(6)}
    for sh in labels:
        cols[col_of(Emu(sh.left + sh.width / 2).pt)]["labels"].append(sh)
    for el in movies:
        cols[col_of(_x_of(el) / 12700 + W6 / 2)]["movie"] = el
    for j in range(6):
        cols[j]["labels"].sort(key=lambda s: s.top)
        if len(cols[j]["labels"]) != 3 or cols[j]["movie"] is None:
            sys.exit(f"❌ {case}: 第 {j} 列结构不完整")

    # 1) 删除 fs224(1) / b002(3) / E7(5) 三列 + 对应 p:timing 节点
    dead_ids = set()
    for j in (1, 3, 5):
        for sh in cols[j]["labels"]:
            dead_ids.add(sh.shape_id)
            spTree.remove(sh._element)
        m = cols[j]["movie"]
        sid = int(m.xpath("./p:nvPicPr/p:cNvPr/@id")[0])
        dead_ids.add(sid)
        spTree.remove(m)
    for v in slide._element.xpath(".//p:timing//p:video"):
        spid = v.xpath(".//p:spTgt/@spid")
        if spid and int(spid[0]) in dead_ids:
            v.getparent().remove(v)

    # 2) 保留列重排到五列坐标（0→0, 2→1, 4→2）
    keep = {0: 0, 2: 1, 4: 2}
    for old, new in keep.items():
        cx = XS5[new] + W5 / 2
        for sh in cols[old]["labels"]:
            w = Emu(sh.width).pt
            _set_xfrm(sh._element, cx - w / 2)
        _set_xfrm(cols[old]["movie"], XS5[new], W5, W5)

    # 3) 新增 E8 两列：文本框深拷贝 B003 列，视频 add_movie
    b003_labels = sorted(cols[4]["labels"], key=lambda s: s.top)
    for new, arm in ((3, "e8_768_40k"), (4, "e8_768_40k_accpose")):
        # 🔴 每列重新取最大 id：add_movie 会自己分配 shape id，沿用旧计数器会撞 id
        #    （首版实测 id=895 重复 → PowerPoint 拒绝打开）。
        max_id = max(int(e.get("id")) for e in spTree.xpath(".//p:cNvPr"))
        cx = XS5[new] + W5 / 2
        for sh, txt in zip(b003_labels, (NAMES[arm], SUBS[arm], f"PSNR {vals[arm]:.2f}")):
            el = copy.deepcopy(sh._element)
            max_id += 1
            el.xpath("./p:nvSpPr/p:cNvPr")[0].set("id", str(max_id))
            spTree.append(el)
            w = int(el.xpath("./p:spPr/a:xfrm/a:ext/@cx")[0]) / 12700
            _set_xfrm(el, cx - w / 2)
            sp_set_text(el, txt, COLORS[arm])
        vd = Path(vid_root) / case / arm
        mp4, poster = vd / "walkthrough.mp4", vd / "frames" / "frame_0000.png"
        if not mp4.is_file() or not poster.is_file():
            sys.exit(f"❌ {case}: 缺 E8 视频 {mp4} 或封面帧 {poster}")
        slide.shapes.add_movie(str(mp4), Pt(XS5[new]), Pt(VID_TOP), Pt(W5), Pt(W5),
                               poster_frame_image=str(poster), mime_type="video/mp4")

    # 4) B003 列的 PSNR 不变；底部汇总按五臂重算
    set_text(b003_labels[2], f"PSNR {vals['b003']:.2f}")
    summ = next(sh for sh in slide.shapes if sh.has_text_frame
                and sh.text_frame.text.startswith("本页 PSNR 极差"))
    old_tail = summ.text_frame.text.split("）", 1)[1]
    tail = old_tail.replace("六个 arm", "五个 arm")
    set_text(summ, f"本页 PSNR 极差 {max(vals.values()) - min(vals.values()):.2f} dB"
                   f"（最高 {max(vals.values()):.2f} / 最低 {min(vals.values()):.2f}）{tail}")
    title = next(sh for sh in slide.shapes if sh.has_text_frame
                 and "六方内插轨迹视频" in sh.text_frame.text)
    set_text(title, title.text_frame.text.replace("六方内插轨迹视频", "五方内插轨迹视频"))
    tag = next(sh for sh in slide.shapes if sh.has_text_frame
               and "6 个算法同轨迹" in sh.text_frame.text)
    set_text(tag, tag.text_frame.text.replace("6 个算法同轨迹", "5 个算法同轨迹"))


def relabel_case_slide_e8(slide, case, vals, vid_root):
    """以 E8 五方 pptx（已是一行五列）为底：第 4 列 → E8 40K 旧位姿，第 5 列 → E8 40K 新位姿。
    只改这两列的文字与视频媒体，其余三列不动。"""
    shapes = list(slide.shapes)
    labels = [sh for sh in shapes if sh.has_text_frame and 70 <= Emu(sh.top).pt <= 112]
    movies = [el for el in slide._element.xpath(".//p:pic") if el.xpath(".//a:videoFile")]
    if len(labels) != 15 or len(movies) != 5:
        sys.exit(f"❌ {case}: E8 模板应为 15 个标签框 + 5 个视频，实得 {len(labels)} / {len(movies)}")
    cols = {j: {"labels": [], "movie": None} for j in range(5)}
    for sh in labels:
        j = min(range(5), key=lambda k: abs(Emu(sh.left + sh.width / 2).pt - (XS5[k] + W5 / 2)))
        cols[j]["labels"].append(sh)
    for el in movies:
        j = min(range(5), key=lambda k: abs(_x_of(el) / 12700 - XS5[k]))
        cols[j]["movie"] = el
    for j, arm in ((3, "e8_768_40k"), (4, "e8_768_40k_accpose")):
        lb = sorted(cols[j]["labels"], key=lambda s: s.top)
        if len(lb) != 3 or cols[j]["movie"] is None:
            sys.exit(f"❌ {case}: 第 {j} 列结构不完整")
        set_text(lb[0], NAMES[arm]); set_text(lb[1], SUBS[arm]); set_text(lb[2], f"PSNR {vals[arm]:.2f}")
        set_color(lb[0], COLORS[arm]); set_color(lb[2], COLORS[arm])
        vd = Path(vid_root) / case / arm
        mp4, poster = vd / "walkthrough.mp4", vd / "frames" / "frame_0000.png"
        if not mp4.is_file() or not poster.is_file():
            sys.exit(f"❌ {case}: 缺视频 {mp4} 或封面帧 {poster}")
        pic = cols[j]["movie"]
        rids = set(pic.xpath(".//a:videoFile/@r:link"))
        for el in pic.iter():
            if el.tag.endswith("}media") and el.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"):
                rids.add(el.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"))
        data = mp4.read_bytes()
        for rid in rids:
            replace_part_blob(slide, rid, data)
        replace_part_blob(slide, pic.xpath(".//a:blip/@r:embed")[0], poster.read_bytes())
    summ = next(sh for sh in slide.shapes if sh.has_text_frame and sh.text_frame.text.startswith("本页 PSNR 极差"))
    tail = summ.text_frame.text.split("）", 1)[1]
    set_text(summ, f"本页 PSNR 极差 {max(vals.values()) - min(vals.values()):.2f} dB"
                   f"（最高 {max(vals.values()):.2f} / 最低 {min(vals.values()):.2f}）{tail}")


# ---------- 口径页 / 封面 / 规格表 / 结论 ----------
def edit_protocol(slide):
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        t = sh.text_frame.text
        if t.startswith("海思 704 / 原版 224"):
            set_text(sh, "海思 704 / 448 增训 B001 448 / B003 448 / E8 两个 ckpt 768。"
                         "推理后一律渲到 704×704 再算 PSNR——同一份 PLY 从 224² 渲到 704² 会掉约 7 dB，"
                         "不同分辨率的 PSNR 不可比。")
        elif t.startswith(("六个 arm 全部用海思端侧", "五个 arm 全部用海思端侧", "五个 arm 都喂海思端侧")):
            set_text(sh, "五个 arm 都喂海思端侧 cameras_mvp.json（gt_pose_gt_intr）：四个臂用 v2 旧位姿，E8 40K 新位姿臂用同事重估的 v3_accpose（34 例中 6 例有实质修正，最大 4.8°）。"
                         "若让各家自估位姿，差距里会混进位姿估计质量（自估比竞品位姿低 0.4～1.3 dB），"
                         "不能归因于模型。")
        elif t.startswith("基座 = B003（E3 C80K）权重"):
            set_text(sh, "基座 = B003（E3 C80K）权重，在 DL3DV-2K 上按 768²/p8/gpp16 续训；"
                         "从 E3 C80K 按设计值（scale_bias -5.5137 / opacity_bias +4.0）独立起训 40K 的同一个 ckpt，"
                         "只换推理位姿（v2 旧 / v3 新）。与 B003 非同步数。")
        elif t.startswith("E7 配方"):
            set_text(sh, "E8 配方 · B003 续训 768²/p8/gpp16 · 同权重换位姿")
        elif t.startswith("统计 · 34 例配对检验"):
            pass
        elif "三条铁律" in t:
            set_text(sh, "三条铁律缺一则数字不可比 · 评测视角与统计方法 · E8 的训练配方")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="D:/ppt/20261217-海思vsFineSplat六方对比E7.pptx")
    ap.add_argument("--csv", default="D:/output/results/hisilicon_bench/fiveway_e8.csv")
    ap.add_argument("--stats", default="D:/output/results/hisilicon_bench/fiveway_e8_stats.json")
    ap.add_argument("--flops", default="D:/output/results/hisilicon_bench/flops_patch_gpp.json")
    ap.add_argument("--fig-dir", default="D:/output/results/hisilicon_bench/figures_fiveway_e8")
    ap.add_argument("--vid-root", default="D:/output/results/hisilicon_bench/fiveway_e8_video")
    ap.add_argument("--out", default="D:/ppt/20261221-海思vsFineSplat五方对比E8.pptx")
    ap.add_argument("--src-e8", default="",
                    help="以 E8 五方 pptx（40 页）为底而不是 E7 六方：最后两列直接换臂（6K→40K 旧位姿，40K→新位姿）")
    ap.add_argument("--allow-partial", action="store_true",
                    help="干跑：允许 csv 不足 34 例（只重建 csv 里有的 case 页，其余 case 页原样保留）")
    ap.add_argument("--no-videos", action="store_true",
                    help="不挂视频：删除 34 个 case 视频页，只保留封面/口径/平均图/折线图/规格表/结论")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    if len(rows) != 34 and not a.allow_partial:
        sys.exit(f"❌ 期望 34 例，实得 {len(rows)}（干跑可加 --allow-partial）")
    by_case = {r["case"]: r for r in rows}
    st = json.load(open(a.stats, encoding="utf-8"))
    fl = json.load(open(a.flops, encoding="utf-8"))
    fl_by = {r["label"]: r for r in fl["results"]}
    b1, b3 = fl_by["p4g4_448"], fl_by["p8g64_448"]
    e8 = fl_by.get("p8g16_768")
    avg = {k: sum(float(r[k]) for r in rows) / len(rows) for k in ARMS}
    n = len(rows)
    P = st["pairs"]

    def wins(hi, lo):
        return sum(1 for r in rows if float(r[hi]) > float(r[lo]))

    def sig(q):
        return "CI 跨零 → 不可区分" if q["ci95_t"][0] < 0 < q["ci95_t"][1] else "CI 不含零 → 显著"

    src, out = Path(a.src_e8 or a.src), Path(a.out)
    if not src.is_file():
        sys.exit(f"❌ 缺 E7 模板 {src}")
    if out.resolve() != src.resolve():
        shutil.copyfile(src, out)
    prs = Presentation(str(out))
    if len(prs.slides) != 40:
        sys.exit(f"❌ 模板应为 40 页，实得 {len(prs.slides)}（E7 文件若被手动加过页，改用 --src-e8）")

    # ── P01 封面
    s0 = prs.slides[0]
    set_text(by_id(s0, 265), "2026-12-23")
    set_text(by_id(s0, 266), "海思竞品 · 448 增训 B001 · B003 消融 · E8 768² 消融")
    set_text(by_id(s0, 267), "E8 768²/p8/gpp16 40K 加入 · 旧位姿 / 新位姿五方对比")
    set_text(by_id(s0, 269), "Five-way Render Quality Benchmark across 34 Real Captures")
    # 峰哥 2026-12-23：封面单独加一行注明 40K 的训练/评测口径（原副标题行不改动，另起一行）
    import copy as _copy
    _sub = by_id(s0, 270)._element
    _el = _copy.deepcopy(_sub)
    _maxid = max(int(e.get("id")) for e in s0._element.xpath(".//p:cNvPr")) + 1
    _el.xpath("./p:nvSpPr/p:cNvPr")[0].set("id", str(_maxid))
    _el.xpath("./p:spPr/a:xfrm/a:off")[0].set("y", str(int(362 * 12700)))
    s0._element.xpath("./p:cSld/p:spTree")[0].append(_el)
    sp_set_text(_el, "E8 40K 训练/评测口径：scale_bias −5.5137 / opacity_bias +4.0（与 6K / 26K 谱系的 −6.9 / −2.0 不同）", "1E965A")
    set_text(by_id(s0, 275),
             f"海思 {avg['hisi']:.2f} | 448 {avg['fs448']:.2f} | B003 {avg['b003']:.2f} "
             f"| E8 40K 旧位姿 {avg['e8_768_40k']:.2f} | 新位姿 {avg['e8_768_40k_accpose']:.2f} dB")
    print("✅ 封面")

    # ── P02 口径页
    edit_protocol(prs.slides[1])
    # ── P03/P04 整页插图
    picture_blob_replace(prs.slides[2], Path(a.fig_dir) / "fiveway_e8_avg.png")
    picture_blob_replace(prs.slides[3], Path(a.fig_dir) / "fiveway_e8_curve.png")
    print("✅ 口径页 / 平均卡片图 / 逐例折线图")

    # ── P05 规格表
    s3 = prs.slides[4]
    tok_ratio = 9216 / b3["tokens_per_view"]
    g_ratio = 1474560 / b3["n_gaussians_total"]
    set_text(by_id(s3, 841), f"计算量：E8 把 token 提到 {tok_ratio:.2f}×，高斯数反而降到 {g_ratio:.2f}×")
    set_text(by_id(s3, 843), "同一 2Xplat 架构内只改 patch/gpp/输入分辨率/训练配方 · 前向 10 视角 · "
                             "按演进时间顺序（与视频页 arm 顺序一致）")
    tbl = next(sh.table for sh in s3.shapes if sh.has_table)
    # 删 224 原版 / 896 B002 两行；E7 行改成 E8 行（两个 ckpt 同结构，算力相同，合一行）
    # 🔴 按行首文字匹配删除，不要按索引（首版按索引删错了行：把 B001 删掉了）
    for r in [r for r in tbl.rows if r.cells[0].text.startswith(("官方原版配方", "B002 配方"))]:
        tbl._tbl.remove(r._tr)
    e8_rows = [r for r in tbl.rows if ("E7" in r.cells[0].text or r.cells[0].text.startswith("E8 配方"))]
    if len(e8_rows) != 1:
        sys.exit(f"❌ 规格表应有 1 行 E7/E8，实得 {len(e8_rows)}")

    def _f(v, fmt):
        return fmt % v if v is not None else "未测"
    if e8 is not None:
        vals = ["E8 配方（768²） ▲", e8.get("n_layers", "2/4/8"), str(e8["patch"]), str(e8["gpp"]),
                f"{e8['tokens_per_view']:,}", f"{e8['n_gaussians_total']:,}",
                f"{e8['n_param']/1e6:.2f} M", f"{e8['gflops']:,.1f}",
                _f(e8.get("fwd_sec"), "%.3f"), _f(e8.get("mem_gib"), "%.2f"),
                f"{e8['gflops']/b1['gflops']*100:.1f}%"]
        e8_txt = (f"token {tok_ratio:.2f}×、高斯 {g_ratio:.2f}×；FLOPs {b3['gflops']/1e3:,.1f}→{e8['gflops']/1e3:,.1f} T"
                  f"（{e8['gflops']/b3['gflops']:.1f}×），时延 {b3.get('fwd_sec', 0):.2f}→{e8.get('fwd_sec', float('nan')):.2f} s，"
                  f"显存 {b3.get('mem_gib', 0):.1f}→{e8.get('mem_gib', float('nan')):.1f} GiB（对 B003）")
        e8_foot = "▲ E8 行为 50 号实测（768²/p8/gpp16，结构 = KC 2/4/8 层）；两个 E8 臂同一结构，共用此行。"
    else:
        vals = ["E8 配方（768²） ▲", "2/4/8", "8", "16", "9,216", "1,474,560",
                "未测", "未测", "未测", "未测", "未测"]
        e8_txt = (f"token 3,136→9,216（{tok_ratio:.2f}×）、高斯 2,007,040→1,474,560（{g_ratio:.2f}×）；"
                  "FLOPs / 时延 / 显存本轮未测")
        e8_foot = "▲ E8 行的 FLOPs / 时延 / 显存本轮未测（50 号尚未加 768 配置），按「未测」标注而非留空。"
    for c, v in zip(e8_rows[0].cells, vals):
        p = c.text_frame.paragraphs[0]
        p.runs[0].text = v
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
    set_text(by_id(s3, 846), "① E8：token 2.94×，高斯 0.73×")
    set_text(by_id(s3, 847), e8_txt)
    set_text(by_id(s3, 852), "③ 高斯容量是 E8 的主风险")
    set_text(by_id(s3, 853), "同视野下高斯格数 448→384（0.86×），清晰度上限由 gpp16 的容量决定；"
                             "768² 的细节能否兑现要看渲染，不看 token 数")
    set_text(by_id(s3, 858), "为什么 token 减少的收益远大于 gpp 放大的代价")
    set_text(by_id(s3, 860),
             f"口径：{fl['flops_convention']}；{fl['num_views']} 视角。不含反向（训练约 3×）、不含 gsplat "
             "光栅化（渲染成本与高斯数强相关，端侧部署需另测）。B001 属 FineSplat 架构，故在同一 2Xplat "
             "代码上构造各配置以隔离架构差异。" + e8_foot +
             f"海思竞品只有产物 PLY、无推理代码，其高斯数 {st['n_gaussians']['hisi']:,} 不能被 10 整除、"
             "反推不出 patch/gpp，FLOPs 与参数量标「不可测」而非留空。")
    print("✅ 规格表")

    # ── case 页（视频页）。--no-videos：整段删除，只留静态页（峰哥 2026-12-21：先不跑视频）
    case_slides = list(prs.slides)[5:39]
    if a.no_videos:
        lst = prs.slides._sldIdLst
        for sldId in list(lst)[5:39]:
            prs.part.drop_rel(sldId.rId)
            lst.remove(sldId)
        print("⏭️  跳过 34 个视频页（--no-videos），只保留静态页")
    elif a.src_e8:
        for s in case_slides:
            title = next(sh.text_frame.text for sh in s.shapes
                         if sh.has_text_frame and "五方内插轨迹视频" in sh.text_frame.text)
            case = title.split("\u3000")[0].strip()
            r = by_case[case]
            relabel_case_slide_e8(s, case, {k: float(r[k]) for k in ARMS}, a.vid_root)
        print("✅ case 页 34 个（以 E8 五方为底，换最后两列臂与视频）")
    else:
        for s in case_slides:
            title = next(sh.text_frame.text for sh in s.shapes
                         if sh.has_text_frame and "六方内插轨迹视频" in sh.text_frame.text)
            case = title.split("\u3000")[0].strip()
            if case not in by_case:
                continue
            r = by_case[case]
            rebuild_case_slide(s, case, {k: float(r[k]) for k in ARMS}, a.vid_root)
        print("✅ case 页 34 个（五列重排 + E8 两列新挂视频）")

    # ── 结论
    s39 = prs.slides[39] if not a.no_videos else prs.slides[5]
    q66, q6b, q0b, q0h = (P["e8_accpose_vs_e8_40k"], P["e8_40k_vs_b003"],
                          P["e8_accpose_vs_b003"], P["e8_accpose_vs_hisi"])
    set_text(by_id(s39, 810), "① 新位姿 vs 旧位姿")
    set_text(by_id(s39, 811), f"{q66['mean_diff']:+.2f} dB")
    set_text(by_id(s39, 812), f"{q66['wins']}/{n} 例胜出；{'CI 不含零 → 显著' if not (q66['ci95_t'][0] < 0 < q66['ci95_t'][1]) else 'CI 跨零'}")
    set_text(by_id(s39, 814), "② E8 40K 新位姿 vs B003")
    set_text(by_id(s39, 815), f"{q0b['mean_diff']:+.2f} dB")
    set_text(by_id(s39, 816), f"{sig(q0b)}；{q0b['wins']}/{n} 例胜出；非同步数")
    set_text(by_id(s39, 818), "③ B003 vs 448")
    set_text(by_id(s39, 819), f"{P['b003_vs_fs448']['mean_diff']:+.2f} dB")
    set_text(by_id(s39, 820), f"{sig(P['b003_vs_fs448'])}；{P['b003_vs_fs448']['wins']}/{n} 例胜出")
    set_text(by_id(s39, 822), "④ E8 40K 新位姿 vs 海思")
    set_text(by_id(s39, 823), f"{q0h['mean_diff']:+.2f} dB")
    set_text(by_id(s39, 824), f"{q0h['wins']}/{n} 例胜出；{sig(q0h)}")
    set_text(by_id(s39, 826), "⑤ E8 40K 旧位姿 vs B003")
    set_text(by_id(s39, 827), f"{q6b['mean_diff']:+.2f} dB")
    set_text(by_id(s39, 828), f"{sig(q6b).replace(' → ', '→')}；{q6b['wins']}/{n} 胜")
    set_color(by_id(s39, 826), "C43C6E")
    set_color(by_id(s39, 827), "C43C6E")
    set_color(by_id(s39, 828), "C43C6E")
    set_text(by_id(s39, 831),
             "1. 五方输入分辨率各自原生（704 / 448 / 448 / 768 / 768），渲染统一 704×704；PSNR 评的是输入的 10 视角自身，非留出视角。")
    set_text(by_id(s39, 832),
             "2. E8 = B003（E3 C80K）权重在 DL3DV-2K 上按 768²/p8/gpp16 续训 40K；每视角高斯 147,456（B003 为 200,704）。"
             "E8 的 768→704 是下采样渲染，B003 的 448→704 是上采样渲染。")
    set_text(by_id(s39, 833),
             f"3. E8 与 B003 非同步数：新位姿 vs B003 {q0b['mean_diff']:+.2f} dB（{q0b['wins']}/{n} 胜）同时包含"
             "「768 数据 + 再训」两部分，不能单独归因于分辨率；两个 E8 臂权重相同，差异只来自位姿文件。")
    set_text(by_id(s39, 834),
             "4. 40K 按文档设计值训练（scale_bias -5.5137 / opacity_bias +4.0），评测直接用训练 yaml；此前的 6K / 26K"
             "谱系是 -6.9 / -2.0，40K 不是它们的续训，不构成同步数对照。")
    set_text(by_id(s39, 835),
             "5. 高斯数成因：E8 每视角 (768/8)²×16 = 147,456，B003 (448/8)²×64 = 200,704；"
             "E8 同视野下高斯格数为 B003 的 0.86×，容量是主风险（文档 §1.2）。")
    set_text(by_id(s39, 836),
             "6. 五个 arm 分属三套互不通用的坐标系（海思端侧 / FineSplat 归一化 / 2Xplat 归一化），"
             "各用自己系里的相机建同构轨迹。")
    shape_text_replace(by_id(s39, 837), [("B003/E7", "B003/E8"), ("E7 行继承 B003 实测值", "E8 行为 50 号 768 配置实测")])
    print("✅ 结论页")

    prs.save(str(out))
    print(f"🎉 {len(prs.slides)} 页 → {out}  ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
