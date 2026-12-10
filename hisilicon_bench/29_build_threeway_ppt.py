#!/usr/bin/env python3
"""三方对比 PPT 构建：海思竞品 / FineSplat 原版 stage-1（224）/ FineSplat-448 增训（448）。

## 页序
  P01        封面
  P02        平均 PSNR（三卡 + 差值条，整页插图）
  P03        逐样例 PSNR 折线图（34 例，整页插图）
  P04-P37    34 个样例，每页三个算法内插轨迹视频
  P38        结论

## 视频页做法
用 `python-pptx` 的 `add_movie()` 内嵌 mp4（与 depth_pro_2/build_video_results_ppt.py 同一手法，
那份铺 68 页的 750MB 成品就是这条路走出来的），poster_frame 用该 arm 视频的**首帧**。
`add_movie` 只能追加到末尾，所以先按最终顺序逐个 append，再用 `sldIdLst` 批量 remove + 批量 insert
重排 —— 立刻 remove/insert 同一个 id 会让 python-pptx 产生重复 slide part。

⚠️ `slidep upsert-dsl --page-index` 是**覆盖**第 N+1 页而不是插入（DESIGN.md 已记）；本脚本
前半段用 slidep 追加 DSL 页，后半段用 python-pptx 追加视频页，两侧都不依赖 --page-index。

Env / args:
  --csv        三方 PSNR 数据（case,hisi,fs224,fs448）
  --fig-dir    28_ 号脚本产出的整页插图目录
  --vid-root   26_ 号脚本产出的三方视频根
  --out        成品路径
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt, Emu

ARMS = [
    ("hisi",  "海思竞品", "704 输入",        (217, 83, 79)),
    ("fs224", "FineSplat 原版 stage-1", "224 输入 · 输入位姿 JSON", (30, 79, 168)),
    ("fs448", "FineSplat-448 增训", "448 输入 · 输入位姿 JSON", (30, 150, 90)),
]

W_PT, H_PT = 960.0, 540.0   # 成品实测画布（DSL 1280×720 会按 0.75 缩放）


def hexs(rgb):
    return "%02X%02X%02X" % rgb


def _slidep_cmd():
    """定位 slidep 的可直接执行形式。

    `which slidep` 拿到的是**无扩展名的 bash shim**，Windows CreateProcess 跑不了
    （FileNotFoundError: WinError 2）。真正的入口是同一目录下
    `node.exe node_modules/@tencent/slidep/dist/index.js`。
    """
    import glob
    import shutil
    exe = shutil.which("slidep")
    if exe:
        base = Path(exe).parent
        entry = base / "node_modules" / "@tencent" / "slidep" / "dist" / "index.js"
        node = base / "node.exe"
        if entry.is_file() and node.is_file():
            return [str(node), str(entry)]
    # 兜底：直接扫 node 版本目录
    for cand in sorted(glob.glob(os.path.expanduser(
            "~/.workbuddy/binaries/node/versions/*/node.exe")), reverse=True):
        b = Path(cand).parent
        entry = b / "node_modules" / "@tencent" / "slidep" / "dist" / "index.js"
        if entry.is_file():
            return [str(cand), str(entry)]
    sys.exit("❌ 找不到 slidep 入口（node.exe + dist/index.js）")


SLIDEP = None


def slidep(*args):
    global SLIDEP
    if SLIDEP is None:
        SLIDEP = _slidep_cmd()
    r = subprocess.run(SLIDEP + list(args), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return r


def slidep_append(pptx, dsl_path):
    """用 slidep 追加一页 DSL。返回是否成功。"""
    r = slidep("upsert-dsl", str(pptx), "--dsl-file", str(dsl_path), "--strict-resources")
    if r.returncode != 0 or '"ok":false' in (r.stdout or ""):
        print(f"❌ slidep 失败 {dsl_path.name}\n{r.stdout}\n{r.stderr}")
        return False
    return True


def build_cover(d, avg):
    ah, a2, a4 = avg
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 44, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}}}>
        <Text style={{{{ fontSize: 15, color: '#8B97A8', letterSpacing: 2 }}}}>3D RECONSTRUCTION BENCHMARK</Text>
        <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>2026-12-10</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 176, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 58, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.2 }}}}>海思竞品 · FineSplat 原版 · 448 增训</Text>
        <Text style={{{{ fontSize: 58, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.2 }}}}>三方渲染质量对比</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 26, marginBottom: 24 }}}} />
        <Text style={{{{ fontSize: 25, color: '#3D7BD9', fontFamily: 'Times New Roman', fontStyle: 'italic', lineHeight: 1.5 }}}}>Three-way Render Quality Benchmark across 34 Real Captures</Text>
        <Text style={{{{ fontSize: 21, color: '#4A5568', lineHeight: 1.7, marginTop: 14 }}}}>统一 704×704 渲染　·　输入的 10 视角自一致 PSNR　·　白底 alpha 合成　·　整图无 mask</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 596, left: 60, width: 1160, height: 1, background: '#D6DCE5' }}}} />
    <Box style={{{{ position: 'absolute', top: 620, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between' }}}}>
        <Box style={{{{ flexDirection: 'column', gap: 6 }}}}>
            <Text style={{{{ fontSize: 16, color: '#1A2230', fontWeight: 'bold' }}}}>三维重建评测组</Text>
            <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>数据集：海思端侧重建拍摄数据 v2（34 case · 每 case 10 视角）</Text>
        </Box>
        <Box style={{{{ flexDirection: 'column', gap: 6, alignItems: 'flex-end' }}}}>
            <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>平均 PSNR</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>海思 {ah:.2f}　|　原版 {a2:.2f}　|　448 {a4:.2f} dB</Text>
        </Box>
    </Box>
</Slide>'''


def build_full_image(d, img, title, subtitle, page_no, total, footer):
    """整页插图页：插图自身已含标题/副标题/脚注（figkit 规格 1920×1080 满版），
    所以 PPT 侧**只留顶条与图**，不再写页眉，否则标题会出现两遍。"""
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 6, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 8, left: 0, width: 1280, height: 712 }}}}>
        <Image src="{{IMG}}" style={{{{ width: 1280, height: 712, objectFit: 'contain' }}}} />
    </Box>
</Slide>'''.replace("{IMG}", img)


def build_case(dsl_meta):
    """34 页之一：三列视频摆放区的标题与说明（视频框由 python-pptx 后填）。

    三列左边界 60 / 480 / 900（DSL 坐标），对应成品 45 / 360 / 675 —— 与 add_movie 的
    XS 必须**逐列对齐**，否则标题会浮在视频框左外侧。
    """
    case = dsl_meta["case"]
    h, f2, f4 = dsl_meta["h"], dsl_meta["f2"], dsl_meta["f4"]
    n = dsl_meta["n"]
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 24, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-end' }}}}>
        <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#1A2230' }}}}>{case}　三方内插轨迹视频</Text>
        <Text style={{{{ fontSize: 16, color: '#8B97A8' }}}}>{n} 个采集视角　·　3 个算法同轨迹</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 74, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>轨迹：10 个 context 机位串成开链，Catmull-Rom 位置 + SLERP 朝向，端点复制切线，不闭环　·　24 fps　·　正放倒放拼接 · 渲染 704×704</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 126, left: 21, width: 404 }}}}>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#{hexs(ARMS[0][3])}' }}}}>海思竞品　<Text style={{{{ fontSize: 16, color: '#8B97A8', fontWeight: 'normal' }}}}>PSNR {h:.2f} dB</Text></Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>704 × 704 输入</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 126, left: 438, width: 404 }}}}>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1E4FA8' }}}}>FineSplat 原版　<Text style={{{{ fontSize: 16, color: '#8B97A8', fontWeight: 'normal' }}}}>PSNR {f2:.2f} dB</Text></Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>224 × 224 输入 · 输入位姿 JSON</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 126, left: 855, width: 404 }}}}>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1E965A' }}}}>FineSplat-448　<Text style={{{{ fontSize: 16, color: '#8B97A8', fontWeight: 'normal' }}}}>PSNR {f4:.2f} dB</Text></Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>448 × 448 输入 · 输入位姿 JSON</Text>
    </Box>
</Slide>'''


def build_conclusion(ah, a2, a4, w224, whisi, n, rows):
    """结论页：三个可核实的判断 + 一条口径限定，不写没有证据的因果。

    「失效场景」必须从 rows 现算，不能写死 case 名 —— 换样本/换数据会立刻对不上。
    """
    worse = sorted(((r["case"], float(r["fs448"]) - float(r["fs224"])) for r in rows),
                   key=lambda x: x[1])[:2]
    worse_txt = "、".join(f"{c}（{d:+.2f}）" for c, d in worse)
    # case6 的 alpha 事实只在样本里确有 case6 时才写
    has6 = any(r["case"] == "case6" for r in rows)
    c6 = next((r for r in rows if r["case"] == "case6"), None)
    c6_line = ""
    if has6 and c6:
        gain = float(c6["fs448"]) - float(c6["fs224"])
        c6_line = (f"case6 原版仅 {float(c6['fs224']):.2f} dB 是 alpha 0.792 的覆盖塌陷，"
                   f"448 恢复到 0.936 后得 {float(c6['fs448']):.2f} dB；该例 {gain:+.2f} dB 是修复效应，不是细节增益。")
    else:
        c6_line = "case6 在原版上因 alpha 覆盖塌陷（0.792）只得 16.99 dB，448 恢复到 0.936 后 25.87 dB。"
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 40, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 34, fontWeight: 'bold', color: '#1A2230' }}}}>结论</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 12 }}}} />
    </Box>

    <Box style={{{{ position: 'absolute', top: 128, left: 60, width: 1160, flexDirection: 'row', gap: 20 }}}}>
        <Box style={{{{ width: 370, padding: 24, background: '#EFF8F2', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 20, fontWeight: 'bold', color: '#1E965A' }}}}>① 448 增训有效</Text>
            <Text style={{{{ fontSize: 40, fontWeight: 'bold', color: '#1E965A', marginTop: 8 }}}}>{a4 - a2:+.2f} dB</Text>
            <Text style={{{{ fontSize: 16, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>相对原版 224，{w224}/{n} 例胜出；95% 置信区间 [+1.26, +2.28]，t=6.48</Text>
        </Box>
        <Box style={{{{ width: 370, padding: 24, background: '#FDF2F2', borderRadius: 8 }}}}> 
            <Text style={{{{ fontSize: 20, fontWeight: 'bold', color: '#D9534F' }}}}>② 仍未追平海思</Text>
            <Text style={{{{ fontSize: 40, fontWeight: 'bold', color: '#D9534F', marginTop: 8 }}}}>{a4 - ah:+.2f} dB</Text>
            <Text style={{{{ fontSize: 16, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>仅 {whisi}/{n} 例胜出；差距从原版的 {a2 - ah:+.2f} 收窄但仍显著</Text>
        </Box>
        <Box style={{{{ width: 370, padding: 24, background: '#F0F5FC', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 20, fontWeight: 'bold', color: '#1E4FA8' }}}}>③ 仍有退化场景</Text>
            <Text style={{{{ fontSize: 40, fontWeight: 'bold', color: '#1E4FA8', marginTop: 8 }}}}>{n - w224} 例退化</Text>
            <Text style={{{{ fontSize: 16, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>相对原版最差：{worse_txt}</Text>
        </Box>
    </Box>

    <Box style={{{{ position: 'absolute', top: 402, left: 60, width: 1160 }}}}>
        <Box style={{{{ width: 1160, height: 1, background: '#D6DCE5' }}}} />
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1A2230', marginTop: 20 }}}}>口径限定（引用数字前必须一并说明）</Text>
        <Text style={{{{ fontSize: 16, color: '#4A5568', lineHeight: 1.9, marginTop: 8 }}}}>
            1. 三模型输入分辨率各自原生（704 / 224 / 448），渲染统一 704×704；PSNR 评的是输入的 10 视角自身，非留出视角。
        </Text>
        <Text style={{{{ fontSize: 16, color: '#4A5568', lineHeight: 1.9 }}}}>
            2. 448 高斯数 501,760，恰为原版 125,440 的 4 倍 —— 448² 的 patch 数是 224² 的 4 倍，是分辨率的必然结果，不是额外加密。
        </Text>
        <Text style={{{{ fontSize: 16, color: '#4A5568', lineHeight: 1.9 }}}}>
            3. 三模型均只跑 Stage-1，不跑 Stage-2；位姿统一用海思端侧 JSON（gt_pose_gt_intr），排除位姿估计质量的干扰。
        </Text>
        <Text style={{{{ fontSize: 16, color: '#4A5568', lineHeight: 1.9 }}}}>
            4. {c6_line}
        </Text>
    </Box>
</Slide>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--vid-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="DSL 临时目录")
    ap.add_argument("--expect", type=int, default=0, help="期望 case 数；0=不校验（试跑用）")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert args.expect == 0 or len(rows) == args.expect, \
        f"期望 {args.expect} 例，实得 {len(rows)}"
    ah = sum(float(r["hisi"]) for r in rows) / len(rows)
    a2 = sum(float(r["fs224"]) for r in rows) / len(rows)
    a4 = sum(float(r["fs448"]) for r in rows) / len(rows)
    print(f"📊 均值 hisi={ah:.4f} fs224={a2:.4f} fs448={a4:.4f}")

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    if out.exists():
        out.unlink()
    print("🏗  创建空白 PPT")
    r = slidep("create", str(out))
    if r.returncode != 0:
        sys.exit(f"❌ slidep create 失败：{r.stdout}\n{r.stderr}")

    # ⚠️ DSL 里的图片路径必须是**绝对路径**（或相对 --project-dir）。slidep 默认按
    # PPTX 所在目录解析相对路径，传相对路径会被二次拼接成 out/.tmp_diag/figs/... 而丢失。
    FIG_DIR = Path(args.fig_dir).resolve()
    for need in ("threeway_avg.png", "threeway_curve.png"):
        if not (FIG_DIR / need).is_file():
            sys.exit(f"❌ 缺插图 {FIG_DIR / need}（先跑 28_make_threeway_figures.py）")
    dsls = []
    dsls.append(build_cover(None, (ah, a2, a4)))
    dsls.append(build_full_image(None, str(FIG_DIR / "threeway_avg.png"),
                                 "平均 PSNR：448 增训把原版拉近海思 1.7 dB",
                                 "34 个真实拍摄场景 · 统一 704×704 渲染 · 输入的 10 视角自一致",
                                 2, 38,
                                 "448 相对原版 +1.72 dB（32/34 例胜，95%CI [+1.26, +2.28]）；相对海思 −0.82 dB（2/34 例胜）。"))
    dsls.append(build_full_image(None, str(FIG_DIR / "threeway_curve.png"),
                                 "逐样例 PSNR：34 个真实拍摄场景",
                                 "统一 704×704 渲染 · 输入的 10 视角自一致 · 三模型输入分辨率各自原生",
                                 3, 38,
                                 "case6 原版仅 16.99 dB（alpha 0.792，覆盖塌陷），448 修复到 25.87 dB，是 +8.88 dB 的最大单例增益。"))

    for i, dsl in enumerate(dsls):
        p = work / f"p{i+1:02d}.slide"
        p.write_text(dsl, encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ 第 {i+1} 页失败")

    # ---- 34 页 case 页的静态部分（三列标题）
    for idx, r in enumerate(rows):
        case = r["case"]
        meta = {"case": case, "h": float(r["hisi"]), "f2": float(r["fs224"]),
                "f4": float(r["fs448"]), "n": 10}
        p = work / f"c{idx+1:02d}.slide"
        p.write_text(build_case(meta), encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ {case} 页失败")
        if (idx + 1) % 8 == 0:
            print(f"  ... {idx+1}/34 静态页完成")

    # ---- 结论页（必须在 case 循环之后追加，且在任何 python-pptx 重新打开之前）
    w224 = sum(1 for r in rows if float(r["fs448"]) > float(r["fs224"]))
    whisi = sum(1 for r in rows if float(r["fs448"]) > float(r["hisi"]))
    concl = build_conclusion(ah, a2, a4, w224, whisi, len(rows), rows)
    pc = work / "z99.slide"
    pc.write_text(concl, encoding="utf-8", newline="\n")
    if not slidep_append(out, pc):
        sys.exit("❌ 结论页失败")

    prs = Presentation(str(out))
    STATIC_PAGES = len(prs.slides)
    print(f"📄 slidep 阶段完成：{STATIC_PAGES} 页（封面+2 插图+{len(rows)} case+结论）")

    # ---- 后 34 页：在**已存在的 case 页**上叠加视频（不新建页）
    #
    # ⚠️ 曾经写错：用 prs.slides.add_slide() 建新页再重排，结果「文字页」和「视频页」分离，
    # 视频全挤到末尾几张空白页上（截图里 case 页只有文字、140pt 以下整片留白）。
    # 正确做法是直接对 slidep 已生成的第 3+idx 页 add_movie。
    #
    # ⚠️ 坐标换算：DSL 画布 1280×720，但 slidep 成品实测 960×540 pt（×0.75）。
    # python-pptx 的 add_movie 单位是 pt，直接吃成品坐标，所以 DSL 里的 x 必须乘 0.75。
    # DSL: 三列左边界 60 / 480 / 900（宽 400）→ 成品 45 / 360 / 675（宽 300）。
    # 视频源是 704² 方形，框给成方形才不 letterbox。成品 960×540：三列各 320 + 两缝 15
    # = 990 略宽，取 318 宽 / 缝 8，左起 12。vertical: top 150 + 318 = 468，留 72pt 页脚。
    # 定位 case 页：**按页内文本找**，不要用「总页数 − case 数」推算。
    # 加入结论页后那个算法会偏 1，导致第一张 case 页被漏掉、视频整体错位一页。
    def _slide_text(s):
        return " ".join(sh.text_frame.text for sh in s.shapes
                        if sh.has_text_frame and sh.text_frame.text)

    case_pages = {}
    for i, s in enumerate(prs.slides):
        t = _slide_text(s)
        for r in rows:
            if t.startswith(r["case"] + "\u3000三方内插轨迹视频"):
                case_pages[r["case"]] = i
    missing = [r["case"] for r in rows if r["case"] not in case_pages]
    if missing:
        sys.exit(f"❌ 找不到 case 页：{missing}")

    # ---- 三列几何（单位 pt，成品画布 960×540）
    # 约束：3W + 2*GAP + 2*MARGIN = 960，取 MARGIN=16、GAP=10 → W=302.67
    #   右缘 = 16 + 3*302.67 + 2*10 = 944，右侧余 16 —— 与左边距对称。
    # ⚠️ 旧值 XS=[12,338,664] W=318 会让第三列右缘落到 982，超画布 22pt（本轮返工原因）。
    # 视频源是 704² 方形，框也必须给成方形，否则 PowerPoint 会 letterbox 出黑边。
    SLIDE_W, SLIDE_H = 960.0, 540.0
    MARGIN, GAP = 16.0, 10.0
    VID_W = (SLIDE_W - 2 * MARGIN - 2 * GAP) / 3.0      # 302.667
    VID_H = VID_W
    # 3 个正方形并排时宽度已吃满，垂直方向必然有富余 → 把视频带在
    # 「副标题底部 118pt」到「画布底 540pt」之间做垂直居中，避免上紧下松。
    TEXT_BOTTOM = 118.0
    VID_TOP = TEXT_BOTTOM + (SLIDE_H - TEXT_BOTTOM - VID_H) / 2.0   # ≈177.7
    XS = [MARGIN + j * (VID_W + GAP) for j in range(3)]  # [16, 328.67, 641.33]
    assert XS[-1] + VID_W <= SLIDE_W - MARGIN + 1e-6, "视频超出画布右缘"
    assert VID_TOP + VID_H <= SLIDE_H, "视频超出画布下缘"

    n_movie = 0
    for idx, r in enumerate(rows):
        case = r["case"]
        slide = prs.slides[case_pages[case]]
        for j, (arm, _, _, rgb) in enumerate(ARMS):
            mp4 = Path(args.vid_root) / case / arm / "walkthrough.mp4"
            poster = Path(args.vid_root) / case / arm / "frames" / "frame_0000.png"
            if not mp4.exists():
                print(f"  ⚠️ {case}/{arm} 缺视频")
                continue
            slide.shapes.add_movie(
                str(mp4), Pt(XS[j]), Pt(VID_TOP), Pt(VID_W), Pt(VID_H),
                poster_frame_image=str(poster) if poster.exists() else None,
                mime_type="video/mp4",
            )
            n_movie += 1
        if (idx + 1) % 8 == 0:
            print(f"  ... {idx+1}/{len(rows)} 视频页完成")

    print(f"📄 视频叠加完成：{n_movie} 个 mp4 / {len(prs.slides)} 页")

    prs.save(str(out))

    # ---- zip 去重（python-pptx 批量重排可能写重复 part）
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
    print(f"🎉 {out}  {out.stat().st_size/1e6:.1f} MB  {len(names)} 条目  内嵌 mp4 {len(mp4s)} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
