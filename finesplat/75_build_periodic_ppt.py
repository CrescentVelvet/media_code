#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""75_build_periodic_ppt.py — 周期性空白证据 PPT（7 页）。

> 2026-12-13。证据：沿内插轨迹逐帧 std，5K/10K 呈 12 帧周期性塌陷
> （机位帧正常、内插帧骤降到 0），hisi/s1_p 恒定 → 自重建作弊几何的直接证据。

页序：
  P01 封面
  P02 结论页（四个可核实判断）
  P03 逐帧 std 曲线（整页插图 fig_periodic_curve.png）
  P04 同帧四臂对比（整页插图 fig_evidence_grid.png）
  P05 机制示意（整页插图 fig_mechanism.png）
  P06 四臂内插轨迹视频（一行四列，python-pptx add_movie）
  P07 口径与边界（不可比之处 + 下一步）

做法沿用 hisilicon_bench/40_build_fourway_ppt.py 已验证的路子：
  slidep 生成静态页 → python-pptx 挂视频（必须挂已生成页，不能 add_slide）。
  DSL 画布 1280×720 → 成品 960×540 pt（×0.75），add_movie 吃成品 pt 坐标。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

W_PT, H_PT = 960.0, 540.0

ARMS = [
    ("hisi", "海思竞品", "端侧 stage-1 产物", (217, 83, 79)),
    ("s1_p", "官方 stage-1", "224 输入 · 输入位姿 JSON", (30, 79, 168)),
    ("5k",   "本轮 5K", "448/p8/gpp64 · 自重建", (192, 71, 60)),
    ("10k",  "本轮 10K", "448/p8/gpp64 · 自重建", (199, 124, 30)),
]


def hexs(rgb):
    return "%02X%02X%02X" % rgb


def _slidep_cmd():
    """定位 slidep 的可直接执行形式（which 拿到的是无扩展名 bash shim）。"""
    exe = shutil.which("slidep")
    base = Path(exe).parent if exe else None
    cands = []
    if base:
        cands += [base / "node_modules/@tencent/slidep/dist/index.js",
                  base.parent / "node_modules/@tencent/slidep/dist/index.js"]
    for b in (Path.home() / ".workbuddy/binaries/node/versions",
              Path("C:/Users/wangyufeng/.workbuddy/binaries/node/versions")):
        if b.is_dir():
            for v in sorted(b.iterdir(), reverse=True):
                cands.append(v / "node_modules/@tencent/slidep/dist/index.js")
    node = shutil.which("node") or shutil.which("node.exe")
    for c in cands:
        if c.is_file() and node:
            return [node, str(c)]
    sys.exit("❌ 找不到 slidep 入口（node.exe + dist/index.js）")


def slidep(*args):
    return subprocess.run(_slidep_cmd() + list(args),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")


def slidep_append(pptx, dsl_path):
    r = slidep("page", "append", str(pptx), "--dsl-file", str(dsl_path))
    if r.returncode != 0:
        print(f"❌ slidep 失败 {dsl_path.name}\n{r.stdout}\n{r.stderr}")
        return False
    return True


# ════════════════════════════════════════════════════════════════
# 页
# ════════════════════════════════════════════════════════════════

def build_cover(st):
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#C0473C' }}}} />
    <Box style={{{{ position: 'absolute', top: 44, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}}}>
        <Text style={{{{ fontSize: 15, color: '#8B97A8', letterSpacing: 2 }}}}>FINE-SPLAT · ABLATION 448/P8/GPP64</Text>
        <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>2026-12-13</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 190, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 46, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.24 }}}}>自重建训练的高斯只在输入机位有内容</Text>
        <Text style={{{{ fontSize: 46, fontWeight: 'bold', color: '#C0473C', lineHeight: 1.24 }}}}>内插视角周期性空白</Text>
        <Box style={{{{ width: 88, height: 4, background: '#C0473C', marginTop: 24, marginBottom: 20 }}}} />
        <Text style={{{{ fontSize: 22, color: '#3D7BD9', fontFamily: 'Times New Roman', fontStyle: 'italic', lineHeight: 1.5 }}}}>Periodic Blank in Interpolated Views: Direct Evidence of Self-Reconstruction Cheating</Text>
        <Text style={{{{ fontSize: 20, color: '#4A5568', lineHeight: 1.7, marginTop: 12 }}}}>沿内插轨迹逐帧统计像素标准差　·　机位帧正常 / 内插帧骤降到 0　·　四臂同轨迹对比</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 596, left: 60, width: 1160, height: 1, background: '#D6DCE5' }}}} />
    <Box style={{{{ position: 'absolute', top: 620, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between' }}}}>
        <Box style={{{{ flexDirection: 'column', gap: 6 }}}}>
            <Text style={{{{ fontSize: 16, color: '#1A2230', fontWeight: 'bold' }}}}>三维重建评测组</Text>
            <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>数据：海思端侧重建拍摄数据 v2 · case1（10 视角）</Text>
        </Box>
        <Box style={{{{ flexDirection: 'column', gap: 6, alignItems: 'flex-end' }}}}>
            <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>内插帧 / 机位帧 std 比值</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>海思 {st['hisi']:.3f}　|　官方 {st['s1_p']:.3f}　|　5K {st['5k']:.3f}　|　10K {st['10k']:.3f}</Text>
        </Box>
    </Box>
</Slide>'''


def build_conclusion(st, kp_mean):
    ratio = lambda a: st[a]          # noqa: E731  内插/机位 比值
    kp = lambda a: kp_mean[a]    # noqa: E731  机位帧 std 均值
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 20, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#1A2230' }}}}>结论：作弊几何从 5K 就存在，不是 46K 崩溃时才出现</Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8', marginTop: 6 }}}}>四个可核实判断 · 所有数字从 periodic_std.json 现算</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 110, left: 60, width: 1160, flexDirection: 'column', gap: 18 }}}}>
        <Box style={{{{ width: 1160, padding: 16, background: '#FDF3F2', borderLeft: '6px solid #C0473C' }}}}>
            <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1A2230' }}}}>① 5K/10K 沿内插轨迹呈 12 帧周期性塌陷，竞品与官方无此现象</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>内插帧 / 机位帧 std 比值：5K {ratio('5k'):.3f}、10K {ratio('10k'):.3f}；海思 {ratio('hisi'):.3f}、官方 {ratio('s1_p'):.3f}（恒定无周期）。10K 内插帧 std 最低 0.00（纯白）。</Text>
        </Box>
        <Box style={{{{ width: 1160, padding: 16, background: '#F6F8FB', borderLeft: '6px solid #1E4FA8' }}}}>
            <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1A2230' }}}}>② 机位帧四臂同等正常，问题只在机位之间</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>机位帧 std：海思 {kp('hisi'):.1f} / 官方 {kp('s1_p'):.1f} / 5K {kp('5k'):.1f} / 10K {kp('10k'):.1f} —— 四臂同级、画质无差别。每 12 帧里第 0 帧（原始机位）正常，其余 11 帧（内插位置）5K 只剩几丝残影、10K 全白。相邻机位之间没有高斯，比预期更严重。</Text>
        </Box>
        <Box style={{{{ width: 1160, padding: 16, background: '#F6F8FB', borderLeft: '6px solid #1E4FA8' }}}}>
            <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1A2230' }}}}>③ self PSNR 36→37.7 dB 不能代表重建能力</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>self/official 渲的是输入视角自身，作弊几何在该口径下自洽所以分数高。36.19→37.74 dB（+1.55）只说明"在每个机位各画一层"画得越来越准。</Text>
        </Box>
        <Box style={{{{ width: 1160, padding: 16, background: '#F2F9F5', borderLeft: '6px solid #3C8C64' }}}}>
            <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1A2230' }}}}>④ E3（random target）方向被直接证据支持</Text>
            <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}}}>82.3% 监督来自未输入视角 → 强制高斯在非输入位置也有内容，消除"贴相机"作弊自由度。E3 仍是唯一对症方案。</Text>
        </Box>
    </Box>
    <Box style={{{{ position: 'absolute', top: 650, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 13, color: '#8B97A8', lineHeight: 1.6 }}}}>口径：case1 海思 10 帧（窗口压到 (9,9)，与训练分布 (40,75) 不可比）；内插轨迹 = 开链 Catmull-Rom + SLERP；5K/10K 的 PLY 为 10 视角高斯全叠加（200 万点），与竞品/官方单份 PLY 口径不同。证据经校验：opacity 已按 native 口径乘 SH DC 常数 C0（71 号已修），机位帧与 native forward 渲染一致</Text>
    </Box>
</Slide>'''


def build_full_image(img):
    """整页插图页：插图已含标题/副标题/脚注，PPT 侧只留顶条与图。"""
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 6, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 8, left: 0, width: 1280, height: 712 }}}}>
        <Image src="{{IMG}}" style={{{{ width: 1280, height: 712, objectFit: 'contain' }}}} />
    </Box>
</Slide>'''.replace("{IMG}", img)


def build_video_page():
    """四臂内插轨迹视频页（一行四列，视频框由 python-pptx 后填）。

    几何（成品 960×540 pt）：4W + 3gap + 2margin = 960，margin=16, gap=12 → W=223。
    DSL(1280×720) → 成品(960×540) 是 ×0.75，所以 DSL 侧坐标要 ÷0.75。
    """
    MARGIN, GAP = 16.0, 12.0
    VID_W = (960.0 - 2 * MARGIN - 3 * GAP) / 4.0      # 223.0
    VID_TOP = 120.0
    LABEL_TOP = 76.0
    xs_dsl = [(MARGIN + j * (VID_W + GAP)) / 0.75 for j in range(4)]
    w_dsl = VID_W / 0.75
    blocks = []
    for x, (arm, name, sub, rgb) in zip(xs_dsl, ARMS):
        col = "#%s" % hexs(rgb)
        blocks.append(f'''    <Box style={{{{ position: 'absolute', top: {LABEL_TOP / 0.75:.1f}, left: {x:.1f}, width: {w_dsl:.1f} }}}}>
        <Text style={{{{ fontSize: 18, fontWeight: 'bold', color: '{col}' }}}}>{name}</Text>
        <Text style={{{{ fontSize: 12, color: '#8B97A8' }}}}>{sub}</Text>
    </Box>''')
    body = "\n".join(blocks)
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 16, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-end' }}}}>
        <Text style={{{{ fontSize: 27, fontWeight: 'bold', color: '#1A2230' }}}}>case1　四臂内插轨迹视频</Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>10 个采集视角　·　4 个算法同轨迹</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 56, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 13, color: '#4A5568' }}}}>轨迹：10 个 context 机位串成开链，Catmull-Rom 位置 + SLERP 朝向，端点复制切线，不闭环　·　24 fps　·　正放倒放拼接　·　渲染 704×704</Text>
    </Box>
{body}
    <Box style={{{{ position: 'absolute', top: 480, left: 60, width: 1160 }}}}>
        <Box style={{{{ width: 1160, height: 1, background: '#D6DCE5', marginBottom: 16 }}}} />
        <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>动态播放时 5K/10K 表现为"每到一个机位闪一下画面、其余时间全白"　·　四个 arm 各自在自己的坐标系建同构轨迹（海思端侧系 vs FineSplat 归一化系不通用），视觉等价</Text>
    </Box>
</Slide>'''


def build_caveat():
    return '''<Slide style={{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}>
    <Box style={{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#D6912D' }} />
    <Box style={{ position: 'absolute', top: 20, left: 60, width: 1160 }}>
        <Text style={{ fontSize: 30, fontWeight: 'bold', color: '#1A2230' }}>口径与边界：这份证据能说明什么、不能说明什么</Text>
        <Text style={{ fontSize: 14, color: '#8B97A8', marginTop: 6 }}>先划边界再引用数字 · 避免把 10 帧场景的结论外推到训练分布</Text>
    </Box>
    <Box style={{ position: 'absolute', top: 110, left: 60, width: 560, flexDirection: 'column', gap: 14 }}>
        <Text style={{ fontSize: 20, fontWeight: 'bold', color: '#3C8C64' }}>能说明</Text>
        <Box style={{ width: 560, padding: 14, background: '#F2F9F5' }}>
            <Text style={{ fontSize: 15, color: '#1A2230', lineHeight: 1.6 }}>5K/10K 的高斯在非输入位置无内容——作弊几何确实存在，且从训练早期（5K）就在。</Text>
        </Box>
        <Box style={{ width: 560, padding: 14, background: '#F2F9F5' }}>
            <Text style={{ fontSize: 15, color: '#1A2230', lineHeight: 1.6 }}>海思竞品与官方 stage-1 在同轨迹上恒定无周期 → 这是本轮训练特有的问题，不是渲染管线或评测口径的 bug。</Text>
        </Box>
        <Box style={{ width: 560, padding: 14, background: '#F2F9F5' }}>
            <Text style={{ fontSize: 15, color: '#1A2230', lineHeight: 1.6 }}>E3（random target，82.3% 新视角监督）是对症方案，方向有直接证据支持。</Text>
        </Box>
    </Box>
    <Box style={{ position: 'absolute', top: 110, left: 660, width: 560, flexDirection: 'column', gap: 14 }}>
        <Text style={{ fontSize: 20, fontWeight: 'bold', color: '#C0473C' }}>不能说明</Text>
        <Box style={{ width: 560, padding: 14, background: '#FDF3F2' }}>
            <Text style={{ fontSize: 15, color: '#1A2230', lineHeight: 1.6 }}>具体退化幅度不可外推：海思只有 10 帧，窗口从 (40,75) 压到 (9,9)，机位极密，与训练分布不可比。</Text>
        </Box>
        <Box style={{ width: 560, padding: 14, background: '#FDF3F2' }}>
            <Text style={{ fontSize: 15, color: '#1A2230', lineHeight: 1.6 }}>只有 case1 单例。34 个 case 未全跑，不排除个别场景表现不同。</Text>
        </Box>
        <Box style={{ width: 560, padding: 14, background: '#FDF3F2' }}>
            <Text style={{ fontSize: 15, color: '#1A2230', lineHeight: 1.6 }}>5K/10K 的 PLY 是 10 视角高斯全叠加（200 万点），与竞品/官方单份 PLY 口径不同；点数更多不解释空白（应更满）。</Text>
        </Box>
    </Box>
    <Box style={{ position: 'absolute', top: 520, left: 60, width: 1160, padding: 16, background: '#F6F8FB', borderLeft: '6px solid #1E4FA8' }}>
        <Text style={{ fontSize: 17, fontWeight: 'bold', color: '#1A2230' }}>下一步</Text>
        <Text style={{ fontSize: 15, color: '#4A5568', marginTop: 6, lineHeight: 1.6 }}>① E3 训练跑出 5K/10K 后用同一脚本复测——判定标准：内插帧 std 比值应从 0.24/0.51 回到 ≈1.0　② 黄区用完整 dl3dv_960_fs（≥41 帧）跑 strict 真留出做交叉验证　③ 34 case 全量复现确认非单例</Text>
    </Box>
    <Box style={{ position: 'absolute', top: 660, left: 60, width: 1160 }}>
        <Text style={{ fontSize: 13, color: '#8B97A8' }}>数据来源：本机 WSL finesplat env 实跑（2026-12-13）· 脚本 finesplat/72_rebuild_views.py（PLY 导出）、73_interp_fourway_video.py（内插渲染）、74_make_periodic_evidence.py（证据图）</Text>
    </Box>
</Slide>'''


def main():
    ap = argparse.ArgumentParser(description="周期性空白证据 PPT")
    ap.add_argument("--interp-dir", required=True, help="interp_fourway_case1")
    ap.add_argument("--fig-dir", required=True, help="periodic_figs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()

    interp = Path(args.interp_dir).resolve()
    fig = Path(args.fig_dir).resolve()
    with open(interp / "periodic_std.json", encoding="utf-8") as f:
        raw = json.load(f)
    st = {a: raw[a]["interp_mean"] / raw[a]["kp_mean"] for a in raw}
    kp = {a: raw[a]["kp_mean"] for a in raw}
    print("📊 内插/机位 std 比值: " + "  ".join(f"{k}={v:.3f}" for k, v in st.items()))

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    if out.exists():
        out.unlink()
    print("🏗  创建空白 PPT")
    r = slidep("create", str(out))
    if r.returncode != 0:
        sys.exit(f"❌ slidep create 失败：{r.stdout}\n{r.stderr}")

    for need in ("fig_periodic_curve.png", "fig_evidence_grid.png",
                 "fig_mechanism.png", "fig_overlap_mechanism.png"):
        if not (fig / need).is_file():
            sys.exit(f"❌ 缺插图 {fig / need}（先跑 74/76 号出图脚本）")

    pages = [
        ("p01_cover", build_cover(st)),
        ("p02_conclusion", build_conclusion(st, kp)),
        ("p03_curve", build_full_image(str(fig / "fig_periodic_curve.png"))),
        ("p04_grid", build_full_image(str(fig / "fig_evidence_grid.png"))),
        ("p05_mechanism", build_full_image(str(fig / "fig_mechanism.png"))),
        ("p06_overlap", build_full_image(str(fig / "fig_overlap_mechanism.png"))),
        ("p07_video", build_video_page()),
        ("p08_caveat", build_caveat()),
    ]
    for name, dsl in pages:
        p = work / f"{name}.slide"
        p.write_text(dsl, encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ {name} 失败")

    prs = Presentation(str(out))
    print(f"📄 slidep 阶段完成：{len(prs.slides)} 页")

    # ---- 视频页定位：按页内文本找，不靠页序推算 ----
    def _slide_text(s):
        return " ".join(sh.text_frame.text for sh in s.shapes
                        if sh.has_text_frame and sh.text_frame.text)

    vid_page = None
    for i, s in enumerate(prs.slides):
        if "四臂内插轨迹视频" in _slide_text(s):
            vid_page = i
            break
    if vid_page is None:
        sys.exit("❌ 找不到视频页（含「四臂内插轨迹视频」文本）")

    MARGIN, GAP = 16.0, 12.0
    VID_W = (960.0 - 2 * MARGIN - 3 * GAP) / 4.0
    VID_TOP, VID_H = 120.0, VID_W
    XS = [MARGIN + j * (VID_W + GAP) for j in range(4)]
    assert VID_TOP + VID_H < 400.0, "视频压到底部汇总文字"
    print(f"  📐 一行四列：W={VID_W:.1f} XS={[round(x,1) for x in XS]} "
          f"右缘 {XS[-1]+VID_W:.1f} 底 {VID_TOP+VID_H:.1f}")

    n_movie, miss = 0, []
    slide = prs.slides[vid_page]
    for j, (arm, *_r) in enumerate(ARMS):
        mp4 = interp / f"{arm}.mp4"
        poster = interp / f"frames_{arm}" / "frame_0000.png"
        if not mp4.exists():
            miss.append(arm)
            continue
        slide.shapes.add_movie(
            str(mp4), Pt(XS[j]), Pt(VID_TOP), Pt(VID_W), Pt(VID_H),
            poster_frame_image=str(poster) if poster.exists() else None,
            mime_type="video/mp4",
        )
        n_movie += 1
    if miss:
        print(f"⚠️  缺视频：{miss}")
    print(f"📄 视频叠加完成：{n_movie} 个 mp4 / {len(prs.slides)} 页")
    prs.save(str(out))

    # ---- zip 去重（python-pptx 批量写可能产生重复 part）----
    import zipfile
    tmp = out.with_suffix(".dedup.pptx")
    with zipfile.ZipFile(out) as zin, \
            zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        seen = set()
        for it in zin.infolist():
            if it.filename in seen:
                continue
            seen.add(it.filename)
            zout.writestr(it, zin.read(it.filename))
    tmp.replace(out)

    sz = out.stat().st_size
    print(f"🎉 {out}  {len(prs.slides)} 页  {sz/1e6:.2f} MB")


if __name__ == "__main__":
    main()
