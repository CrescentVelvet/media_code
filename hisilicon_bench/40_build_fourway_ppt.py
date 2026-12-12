#!/usr/bin/env python3
"""四方对比 PPT 构建：海思 / FineSplat 原版224 / 448增训B001 / 896增训B002。

## 页序
  P01        封面
  P02        平均 PSNR（四卡 + 差值条，整页插图）
  P03        逐样例 PSNR 折线图（34 例，整页插图）
  P04-P37    34 个样例，每页四个算法内插轨迹视频（一行四列）
  P38        结论

## 版式：为什么是「一行四列」而不是「2×2」
四臂对比的叙事是 海思 → 224 → 448 → 896 **逐级增训**，横向一行读得通顺；
2×2 会把这个顺序拆成 Z 字（896 落到右下），读者得回头找对应关系。

几何上两种排法的单格边长：
  一行四列：宽度绑定 4W + 3·gap + 2·margin = 960 → **W = 223 pt**
  2×2：高度绑定，扣掉标题带后每格只有约 200 pt
一行四列反而更大，所以取它。**不要照抄 29 号三方版**（那是 3 列 302.67 的解）。

## 视频页做法（沿用三方版已验证的路子）
`python-pptx` 的 `add_movie()`，**必须挂在 slidep 已生成的 case 页上**，不能 add_slide() 新建
（否则文字页与视频页拆两批，视频全跑到末尾空白页）。poster 用该 arm 视频首帧。

DSL 画布 1280×720，成品 960×540 pt（×0.75）；add_movie 吃成品 pt 坐标，DSL 的 x 必须 ×0.75。

Args:
  --csv        四方 PSNR 数据（case,hisi,fs224,fs448,b002）
  --fig-dir    39_ 号脚本产出的整页插图目录
  --vid-root   37_ 号脚本产出的四方视频根
  --out        成品路径
  --work       DSL 临时目录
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
from pptx.util import Pt

ARMS = [
    ("hisi",  "海思竞品",           "704 输入",                    (217, 83, 79)),
    ("fs224", "FineSplat 原版",      "224 输入 · 输入位姿 JSON",    (30, 79, 168)),
    ("fs448", "FineSplat-448 增训",  "448 输入 · 输入位姿 JSON",    (30, 150, 90)),
    ("b002",  "FineSplat-896 增训",  "896 输入 · 输入位姿 JSON",    (199, 124, 30)),
]

W_PT, H_PT = 960.0, 540.0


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
    return subprocess.run(SLIDEP + list(args), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def slidep_append(pptx, dsl_path):
    """追加一页。

    ⚠️ slidep 6.x 移除了 `upsert-dsl`（旧版 29 号脚本用的是它），现在是
    `page append <file> --dsl-file <path>`，且**写入前强制跑 lint**
    （`lint.ok === true` 才落盘）。所以 DSL 只要有一点语法/资源问题就会整体失败，
    错误信息在 stdout 的 JSON 里。
    """
    r = slidep("page", "append", str(pptx), "--dsl-file", str(dsl_path))
    if r.returncode != 0 or '"ok":false' in (r.stdout or ""):
        print(f"❌ slidep 失败 {dsl_path.name}\n{r.stdout}\n{r.stderr}")
        return False
    return True


def build_cover(avg):
    ah, a2, a4, a8 = avg
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 44, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}}}>
        <Text style={{{{ fontSize: 15, color: '#8B97A8', letterSpacing: 2 }}}}>3D RECONSTRUCTION BENCHMARK</Text>
        <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>2026-12-12</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 200, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 46, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.24 }}}}>海思竞品 · FineSplat 原版 · 448 / 896 增训</Text>
        <Text style={{{{ fontSize: 46, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.24 }}}}>四方渲染质量对比</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 24, marginBottom: 20 }}}} />
        <Text style={{{{ fontSize: 24, color: '#3D7BD9', fontFamily: 'Times New Roman', fontStyle: 'italic', lineHeight: 1.5 }}}}>Four-way Render Quality Benchmark across 34 Real Captures</Text>
        <Text style={{{{ fontSize: 20, color: '#4A5568', lineHeight: 1.7, marginTop: 12 }}}}>统一 704×704 渲染　·　输入的 10 视角自一致 PSNR　·　白底 alpha 合成　·　整图无 mask</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 596, left: 60, width: 1160, height: 1, background: '#D6DCE5' }}}} />
    <Box style={{{{ position: 'absolute', top: 620, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between' }}}}>
        <Box style={{{{ flexDirection: 'column', gap: 6 }}}}>
            <Text style={{{{ fontSize: 16, color: '#1A2230', fontWeight: 'bold' }}}}>三维重建评测组</Text>
            <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>数据集：海思端侧重建拍摄数据 v2（34 case · 每 case 10 视角）</Text>
        </Box>
        <Box style={{{{ flexDirection: 'column', gap: 6, alignItems: 'flex-end' }}}}>
            <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>平均 PSNR</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>海思 {ah:.2f}　|　224 {a2:.2f}　|　448 {a4:.2f}　|　896 {a8:.2f} dB</Text>
        </Box>
    </Box>
</Slide>'''


def build_full_image(img):
    """整页插图页：插图自身已含标题/副标题/脚注（figkit 规格 1920×1080 满版），
    所以 PPT 侧**只留顶条与图**，不再写页眉，否则标题会重复出现两遍。"""
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 6, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 8, left: 0, width: 1280, height: 712 }}}}>
        <Image src="{{IMG}}" style={{{{ width: 1280, height: 712, objectFit: 'contain' }}}} />
    </Box>
</Slide>'''.replace("{IMG}", img)


def build_case(case, vals, strip, n=10):
    """case 页 = 标题区 + 一行四列视频（后填）+ 底部静态对比带（图片）。

    ## 版式：一行四列，不是 2×2
    四臂对比的叙事是「海思 → 224 → 448 → 896 逐级增训」，横向一行读得通顺；
    2×2 会把这个顺序拆成 Z 字（896 落到右下），读者要回头找对应关系。

    ## 视频列必须与底部静态带的臂格**逐列对齐**
    静态带是 5 格等宽方形（GT 在第 1 格，四臂在 2–5 格）：
        5S + 4×8 + 2×16 = 960 → S = 179.2；格 x = [16, 203.2, 390.4, 577.6, 764.8]
    所以视频也落在第 2–5 列（x 与 S 同上），**不要从 x=16 起铺四列** ——
    那样四臂会与静态带错开一格，读者把第 2 格「海思」读成第 1 列。

    DSL(1280×720) → 成品(960×540) 是 ×0.75，所以 DSL 侧坐标要 ÷0.75。
    ⚠️ DSL 的 top 与 add_movie 的 TOP 必须对齐：标签在 y=94 DSL（≈70.5pt），视频从 104pt 起。
    """
    # 成品坐标（pt）：与 41 号脚本 strip 的格 x 完全一致
    S = 179.2
    VID_W = S
    xs_dsl = [(203.2 + j * (S + 8.0)) / 0.75 for j in range(4)]
    w_dsl = VID_W / 0.75
    blocks = []
    for x, (arm, name, sub, rgb), v in zip(xs_dsl, ARMS, vals):
        col = "#%s" % hexs(rgb)
        blocks.append(f'''    <Box style={{{{ position: 'absolute', top: 94, left: {x:.1f}, width: {w_dsl:.1f} }}}}>
        <Text style={{{{ fontSize: 16, fontWeight: 'bold', color: '{col}' }}}}>{name}</Text>
        <Text style={{{{ fontSize: 11, color: '#8B97A8' }}}}>{sub}　·　PSNR {v:.2f}</Text>
    </Box>''')
    body = "\n".join(blocks)
    # 静态带：成品 x=16 w=928 → DSL 21.3 / 1237.3；top 298 → DSL 397.3；高 217 → 289.3
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 16, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-end' }}}}>
        <Text style={{{{ fontSize: 27, fontWeight: 'bold', color: '#1A2230' }}}}>{case}　四方内插轨迹视频</Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>{n} 个采集视角　·　4 个算法同轨迹</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 56, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 13, color: '#4A5568' }}}}>上：内插轨迹视频（Catmull-Rom + SLERP，24 fps，正放倒放拼接）　·　下：view_00 静态帧，首列为输入原图，2–5 列与上方视频严格同列　·　均渲染 704×704</Text>
    </Box>
{body}
    <Box style={{{{ position: 'absolute', top: 397.3, left: 21.3, width: 1237.3, height: 289.3 }}}}>
        <Image src="{{STRIP}}" style={{{{ width: 1237.3, height: 289.3, objectFit: 'contain' }}}} />
    </Box>
</Slide>'''.replace("{STRIP}", strip)


def build_conclusion(avg, rows):
    """结论页：四个可核实判断 + 口径限定。所有数字从 rows 现算，不写死。"""
    ah, a2, a4, a8 = avg
    n = len(rows)
    w448 = sum(1 for r in rows if float(r["b002"]) > float(r["fs448"]))
    w224 = sum(1 for r in rows if float(r["b002"]) > float(r["fs224"]))
    whisi = sum(1 for r in rows if float(r["b002"]) > float(r["hisi"]))
    worst = sorted(((r["case"], float(r["b002"]) - float(r["fs448"])) for r in rows),
                   key=lambda x: x[1])[:2]
    # |d| < 0.01 dB 视为持平（case26 是 −0.0033，两位小数会显示成 −0.00，容易被读成退化）
    def _fmt(c, d):
        return f"{c}（{d:+.3f}）" if abs(d) < 0.01 else f"{c}（{d:+.2f}）"
    neg = [(c, d) for c, d in worst if d < 0]
    worst_txt = "、".join(_fmt(c, d) for c, d in neg) if neg else "无"
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 34, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 32, fontWeight: 'bold', color: '#1A2230' }}}}>结论</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 10 }}}} />
    </Box>

    <Box style={{{{ position: 'absolute', top: 112, left: 60, width: 1160, flexDirection: 'row', gap: 18 }}}}>
        <Box style={{{{ width: 276, padding: 20, background: '#FDF6EB', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 18, fontWeight: 'bold', color: '#A8651A' }}}}>① 896 比 448 又进一档</Text>
            <Text style={{{{ fontSize: 36, fontWeight: 'bold', color: '#A8651A', marginTop: 6 }}}}>{a8 - a4:+.2f} dB</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 4, lineHeight: 1.5 }}}}>相对 448 增训，{w448}/{n} 例胜出</Text>
        </Box>
        <Box style={{{{ width: 276, padding: 20, background: '#EFF8F2', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 18, fontWeight: 'bold', color: '#1E965A' }}}}>② 相对原版累计提升</Text>
            <Text style={{{{ fontSize: 36, fontWeight: 'bold', color: '#1E965A', marginTop: 6 }}}}>{a8 - a2:+.2f} dB</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 4, lineHeight: 1.5 }}}}>相对原版 224，{w224}/{n} 例胜出</Text>
        </Box>
        <Box style={{{{ width: 276, padding: 20, background: '#FDF2F2', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 18, fontWeight: 'bold', color: '#D9534F' }}}}>③ 仍未追平海思</Text>
            <Text style={{{{ fontSize: 36, fontWeight: 'bold', color: '#D9534F', marginTop: 6 }}}}>{a8 - ah:+.2f} dB</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 4, lineHeight: 1.5 }}}}>仅 {whisi}/{n} 例胜出，差距比 448 更小仍为负</Text>
        </Box>
        <Box style={{{{ width: 276, padding: 20, background: '#F0F5FC', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 18, fontWeight: 'bold', color: '#1E4FA8' }}}}>④ 反向样本</Text>
            <Text style={{{{ fontSize: 36, fontWeight: 'bold', color: '#1E4FA8', marginTop: 6 }}}}>{n - w448} 例</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 4, lineHeight: 1.5 }}}}>896 未超 448：{worst_txt}（后者为持平）</Text>
        </Box>
    </Box>

    <Box style={{{{ position: 'absolute', top: 344, left: 60, width: 1160 }}}}>
        <Box style={{{{ width: 1160, height: 1, background: '#D6DCE5' }}}} />
        <Text style={{{{ fontSize: 18, fontWeight: 'bold', color: '#1A2230', marginTop: 16 }}}}>口径限定（引用数字前必须一并说明）</Text>
        <Text style={{{{ fontSize: 15, color: '#4A5568', lineHeight: 1.85, marginTop: 8 }}}}>
            1. 四模型输入分辨率各自原生（704 / 224 / 448 / 896），渲染统一 704×704；PSNR 评的是输入的 10 视角自身，非留出视角。
        </Text>
        <Text style={{{{ fontSize: 15, color: '#4A5568', lineHeight: 1.85 }}}}>
            2. 高斯数严格等于 125,440×(res/224)²：224→125,440、448→501,760、896→2,007,040。是 patch 网格随分辨率平方增长的必然结果，不是额外加密。
        </Text>
        <Text style={{{{ fontSize: 15, color: '#4A5568', lineHeight: 1.85 }}}}>
            3. 四模型均只跑 Stage-1，不跑 Stage-2；位姿统一用海思端侧 JSON（gt_pose_gt_intr），排除位姿估计质量的干扰。
        </Text>
        <Text style={{{{ fontSize: 15, color: '#4A5568', lineHeight: 1.85 }}}}>
            4. 896 增训（B002）只提供 PLY，无自带 cameras.json；其点云与 448/224 同处 FineSplat 归一化系，相机沿用同批 10 个 context 机位。
        </Text>
    </Box>
</Slide>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--vid-root", required=True)
    ap.add_argument("--strip-dir", required=True,
                    help="41_ 号脚本产出目录（strip_case<N>.png）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--expect", type=int, default=0)
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert args.expect == 0 or len(rows) == args.expect, \
        f"期望 {args.expect} 例，实得 {len(rows)}"
    n = len(rows)
    ah = sum(float(r["hisi"]) for r in rows) / n
    a2 = sum(float(r["fs224"]) for r in rows) / n
    a4 = sum(float(r["fs448"]) for r in rows) / n
    a8 = sum(float(r["b002"]) for r in rows) / n
    print(f"📊 均值 hisi={ah:.4f} fs224={a2:.4f} fs448={a4:.4f} b002={a8:.4f}")

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    if out.exists():
        out.unlink()
    print("🏗  创建空白 PPT")
    r = slidep("create", str(out))
    if r.returncode != 0:
        sys.exit(f"❌ slidep create 失败：{r.stdout}\n{r.stderr}")

    FIG_DIR = Path(args.fig_dir).resolve()
    for need in ("fourway_avg.png", "fourway_curve.png"):
        if not (FIG_DIR / need).is_file():
            sys.exit(f"❌ 缺插图 {FIG_DIR / need}（先跑 39_make_fourway_figures.py）")

    dsls = [build_cover((ah, a2, a4, a8)),
            build_full_image(str(FIG_DIR / "fourway_avg.png")),
            build_full_image(str(FIG_DIR / "fourway_curve.png"))]
    for i, dsl in enumerate(dsls):
        p = work / f"p{i+1:02d}.slide"
        p.write_text(dsl, encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ 第 {i+1} 页失败")

    for idx, row in enumerate(rows):
        vals = (float(row["hisi"]), float(row["fs224"]),
                float(row["fs448"]), float(row["b002"]))
        strip_png = (Path(args.strip_dir) / f"strip_{row['case']}.png").resolve()
        if not strip_png.is_file():
            sys.exit(f"❌ 缺静态带 {strip_png}（先跑 41_make_fourway_case_strip.py）")
        p = work / f"c{idx+1:02d}.slide"
        p.write_text(build_case(row["case"], vals, str(strip_png)),
                     encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ {row['case']} 页失败")
        if (idx + 1) % 8 == 0:
            print(f"  ... {idx+1}/{n} 静态页完成")

    pc = work / "z99.slide"
    pc.write_text(build_conclusion((ah, a2, a4, a8), rows), encoding="utf-8", newline="\n")
    if not slidep_append(out, pc):
        sys.exit("❌ 结论页失败")

    prs = Presentation(str(out))
    print(f"📄 slidep 阶段完成：{len(prs.slides)} 页")

    # ---- case 页定位：**按页内文本找**，不要用「总页数 − case 数」推算
    # （加结论页后该算法会偏 1，导致第一张 case 页漏掉、视频整体错位一页）
    def _slide_text(s):
        return " ".join(sh.text_frame.text for sh in s.shapes
                        if sh.has_text_frame and sh.text_frame.text)

    case_pages = {}
    for i, s in enumerate(prs.slides):
        t = _slide_text(s)
        for row in rows:
            if t.startswith(row["case"] + "\u3000四方内插轨迹视频"):
                case_pages[row["case"]] = i
    missing = [r["case"] for r in rows if r["case"] not in case_pages]
    if missing:
        sys.exit(f"❌ 找不到 case 页：{missing}")

    # ---- 视频几何：必须与 build_case 的标签、41 号脚本的静态带格 x **三处一致**
    # 静态带 5 格等宽：5S + 4×8 + 2×16 = 960 → S = 179.2，格 x = [16, 203.2, 390.4, 577.6, 764.8]
    # 四臂落在 2–5 格，视频用同一组 x / S。
    SLIDE_W, SLIDE_H = 960.0, 540.0
    S = 179.2
    VID_W = VID_H = S
    VID_TOP = 104.0
    XS = [203.2 + j * (S + 8.0) for j in range(4)]
    assert abs(XS[0] - (16.0 + S + 8.0)) < 1e-6, "视频首列未与静态带第 2 格对齐"
    assert abs(XS[-1] + VID_W - (16.0 + 5 * S + 4 * 8.0)) < 1e-6, "末列右缘与静态带不一致"
    assert XS[-1] + VID_W <= SLIDE_W - 16.0 + 1e-6, "视频超出画布右缘"
    assert VID_TOP + VID_H < 397.3, "视频压到底部静态带"
    print(f"  📐 四列（对齐静态带 2–5 格）：S={VID_W:.1f} XS={[round(x,1) for x in XS]} "
          f"右缘 {XS[-1]+VID_W:.1f} 底 {VID_TOP+VID_H:.1f} / 静态带起 397.3")

    n_movie = 0
    miss_vid = []
    for idx, row in enumerate(rows):
        case = row["case"]
        slide = prs.slides[case_pages[case]]
        for j, (arm, *_rest) in enumerate(ARMS):
            mp4 = Path(args.vid_root) / case / arm / "walkthrough.mp4"
            poster = Path(args.vid_root) / case / arm / "frames" / "frame_0000.png"
            if not mp4.exists():
                miss_vid.append(f"{case}/{arm}")
                continue
            slide.shapes.add_movie(
                str(mp4), Pt(XS[j]), Pt(VID_TOP), Pt(VID_W), Pt(VID_H),
                poster_frame_image=str(poster) if poster.exists() else None,
                mime_type="video/mp4",
            )
            n_movie += 1
        if (idx + 1) % 8 == 0:
            print(f"  ... {idx+1}/{n} 视频页完成")

    if miss_vid:
        print(f"⚠️  缺视频 {len(miss_vid)} 个：{miss_vid[:6]}")
    print(f"📄 视频叠加完成：{n_movie} 个 mp4 / {len(prs.slides)} 页")

    prs.save(str(out))

    # ---- zip 去重（python-pptx 批量写可能产生重复 part）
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
        mp4s = [x for x in names if x.endswith(".mp4")]
    print(f"🎉 {out}  {out.stat().st_size/1e6:.1f} MB  {len(names)} 条目  内嵌 mp4 {len(mp4s)} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
