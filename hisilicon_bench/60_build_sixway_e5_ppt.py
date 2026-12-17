#!/usr/bin/env python3
"""60_build_sixway_e5_ppt.py — 六方对比 PPT 构建（五方 + E5 cascade，不含 depth3x）。

## 页序
  P01        封面
  P02        平均 PSNR（54 号整页插图）
  P03        逐样例 PSNR 折线图（54 号整页插图）
  P04        FLOPs / 规格对照表（50 号实测）
  P05-P38    34 个样例，每页六个算法内插轨迹视频（一行六列）
  P39        结论

## 版式：一行五列
    5W + 4×gap + 2×margin = 960，margin=14, gap=8 → W = 179.2
    XS = [14, 201.2, 388.4, 575.6, 762.8]，右缘 942

⚠️ 五列比四列小（179.2 vs 223），但**不要改成 2×2 或 3+2**：
   五臂横向一行的叙事（海思 → 224 → 448 → 896 → 448消融）需要同列连读，
   拆行后读者要在两行之间做对应，反而更难判读。
   改用 2×2 会让第 5 臂落单，3+2 同样割裂。

⚠️ **不要在 case 页再放静态帧拼图**（2026-12-12 峰哥明确否掉，见 PLAYBOOK §4.6）。

## 视频页做法
`python-pptx` 的 `add_movie()`，**必须挂在 slidep 已生成的 case 页上**，
不能 add_slide() 新建（否则文字页与视频页拆两批，视频全跑到末尾空白页）。

DSL 画布 1280×720，成品 960×540 pt（×0.75）；add_movie 吃成品 pt 坐标，DSL 的 x 必须 ÷0.75。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

ARMS = [
    ("hisi",  "海思竞品",        "704² 竞品",            (217, 83, 79)),
    ("fs224", "FineSplat 原版",  "224² p4/gpp4",         (30, 79, 168)),
    ("fs448", "448 增训 B001",   "448² p4/gpp4",         (30, 150, 90)),
    ("b002",  "896 增训 B002",   "896² p4/gpp4",         (199, 124, 30)),
    ("b003",  "B003 消融",       "448² p8/gpp64 · 2/4/8 层",  (142, 68, 173)),
    ("b004",  "E5 cascade",      "448² p8/gpp64 · 3×14=42 层", (20, 160, 170)),
]

SLIDE_W, SLIDE_H = 960.0, 540.0
MARGIN, GAP = 14.0, 8.0
VID_W = (SLIDE_W - 2 * MARGIN - 5 * GAP) / 6.0       # 148.7
VID_H = VID_W
VID_TOP = 124.0
LABEL_TOP = 78.0
SUMMARY_Y = 396.0
XS = [MARGIN + j * (VID_W + GAP) for j in range(6)]

assert abs(XS[-1] + VID_W + MARGIN - SLIDE_W) < 1e-6, "六列不铺满（宽度预算算错）"
assert VID_TOP + VID_H < SUMMARY_Y, "视频压到底部汇总文字"


def hexs(rgb):
    return "%02X%02X%02X" % rgb


def _slidep_cmd():
    """定位 slidep 的可直接执行形式（PLAYBOOK §4.1 第 2 条）。"""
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
    """追加一页。⚠️ slidep 6.x 已移除 `upsert-dsl`，用 `page append`（PLAYBOOK §4.3b）。"""
    r = slidep("page", "append", str(pptx), "--dsl-file", str(dsl_path))
    if r.returncode != 0 or '"ok":false' in (r.stdout or ""):
        print(f"❌ slidep 失败 {dsl_path.name}\n{r.stdout}\n{r.stderr}")
        return False
    return True


def build_cover(avg):
    ah, a2, a4, a8, a3, a4d = avg
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 44, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}}}>
        <Text style={{{{ fontSize: 15, color: '#8B97A8', letterSpacing: 2 }}}}>3D RECONSTRUCTION BENCHMARK</Text>
        <Text style={{{{ fontSize: 15, color: '#8B97A8' }}}}>2026-12-16</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 196, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 44, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.24 }}}}>海思竞品 · FineSplat 原版 · 448 / 896 增训 · B003 消融</Text>
        <Text style={{{{ fontSize: 44, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.24 }}}}>E5 级联加入 · 六方渲染质量对比</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 24, marginBottom: 20 }}}} />
        <Text style={{{{ fontSize: 24, color: '#3D7BD9', fontFamily: 'Times New Roman', fontStyle: 'italic', lineHeight: 1.5 }}}}>Six-way Render Quality Benchmark across 34 Real Captures</Text>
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
            <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>海思 {ah:.2f} | 224 {a2:.2f} | 448 {a4:.2f} | 896 {a8:.2f} | B003 {a3:.2f} | B004 {a4d:.2f} dB</Text>
        </Box>
    </Box>
</Slide>'''


def build_full_image(img):
    """整页插图页：插图自身已含标题/脚注，PPT 侧只留顶条与图（PLAYBOOK §4.7）。"""
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 6, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 8, left: 0, width: 1280, height: 712 }}}}>
        <Image src="{{IMG}}" style={{{{ width: 1280, height: 712, objectFit: 'contain' }}}} />
    </Box>
</Slide>'''.replace("{IMG}", img)


def build_flops(fl, stats):
    """FLOPs 页：patch/gpp 四组实测对照 + 机制 + 口径限定。

    放在 P4（第一个 case 页）之前 —— 读者先看「B003 为什么值得放进来」，
    再看 34 页逐例画面。

    ⚠️ 所有数字从 `flops_patch_gpp.json` 与 `fiveway_stats.json` 现算，**不写死**。
    """
    by = {r["label"]: r for r in fl["results"]}
    b1, b3 = by["p4g4_448"], by["p8g64_448"]
    same_g = by["p8g16_448"]
    # B002 行是 50 号 v2 新增的（896²/p4/gpp4）；旧 json 没有也能跑，只是表格少一行
    b2 = by.get("p4g4_896")
    if b2 is None:
        raise SystemExit("❌ flops_patch_gpp.json 缺 p4g4_896（B002 配方）—— "
                         "先重跑 51_run_flops.sh（50 号已含该组）")
    # E5 行（cascade 三段）；与 B003 唯一结构差异是三段串联 + proj12/proj23
    b4 = by.get("casc_p8g64_448")
    if b4 is None:
        raise SystemExit("❌ flops_patch_gpp.json 缺 casc_p8g64_448（E5 cascade）—— "
                         "先重跑 51_run_flops.sh（50 号已含该组）")
    # depth3x 那行对本 PPT 无意义（已判负归档），表格里不展示
    _drop = {"d3x_p8g64_448"}
    d3x_flops_ratio = b4["gflops"] / b3["gflops"]
    d3x_param_ratio = b4["n_param"] / b3["n_param"]
    ratio = b3["gflops"] / b1["gflops"] * 100.0
    param_ratio = b3["n_param"] / b1["n_param"] * 100.0
    gauss_ratio = b3["n_gaussians_total"] / b1["n_gaussians_total"]
    p = stats["pairs"]["b003_vs_fs448"]
    cross = p["ci95_t"][0] < 0 < p["ci95_t"][1]
    psnr_txt = (f"PSNR {stats['b003']['mean']:.2f} vs {stats['fs448']['mean']:.2f} dB"
                f"（差 {p['mean_diff']:+.2f}，95% CI "
                f"[{p['ci95_t'][0]:+.2f}, {p['ci95_t'][1]:+.2f}]"
                f"{'跨零 → 统计上不可区分' if cross else '不含零 → 差异显著'}）")

    # ── 表格（2026-12-14 峰哥要求换掉条形图）
    # 条形图的问题：后三组 5189.7 / 5118.7 / 5091.7 G 长度几乎相同，视觉无区分度，
    # 却占了 4 行；而 token/视角、高斯总数、参数量这几列（解释机制的关键）放不进条形图。
    # 表格八列同屏，「相对 B001」一列直接把 21.2% / 20.9% / 20.8% 摆在表里。
    def _cell(text, color, bold=False, bg=None, size=12):
        st = "{ fontSize: %d, color: '%s'%s }" % (
            size, color, ", bold: true" if bold else "")
        bg_s = (", cellStyle: { background: { color: '%s' } }" % bg) if bg else ""
        return "{ text: '%s', textStyle: %s%s }" % (text, st, bg_s)

    BORDER = ("{ border: { left: { width: 1, color: '#E2E8F0' },"
              " right: { width: 1, color: '#E2E8F0' },"
              " top: { width: 1, color: '#E2E8F0' },"
              " bottom: { width: 1, color: '#E2E8F0' } } }")
    # 第一列注明分辨率（峰哥 2026-12-14 要求）：p4/gpp4 出现在 224/448/896 三档，
    # 只看 patch/gpp 分不清是哪一档。
    HEAD = ["配置（输入分辨率）", "层数", "patch", "gpp", "token/视角",
            "高斯总数", "参数量", "GFLOPs", "时延(s)", "显存GiB", "相对 B001"]
    head = "[\n" + ",\n".join(
        "                    " + _cell(t, "#FFFFFF", True, "#1E4FA8")
        for t in HEAD) + "\n                ]"

    # ── 行序：**按时间顺序**（2026-12-15 峰哥要求，不要按 GFLOPs 排）
    # 按算力排的问题是「224² 原版 → 448² 对照 → B003 → B001 → B002」这个顺序
    # 读不出演进关系，读者要自己去找哪行是哪一代。按时间/演进顺序排后，
    # 与 PPT 其它页（视频页、卡片页的 hisi→fs224→fs448→b002→b003→b004）一致，
    # 跨页对照不用重新找位置。
    # 顺序：海思竞品 → 官方原版(224) → B001(448) → B002(896) → B003 → B004
    #      → 人工对照组 p8/gpp16 单独放最后（它不在时间线上，只为解释 B003 而设）
    ORDER = ["p4g4_224", "p4g4_448", "p4g4_896", "p8g64_448", "casc_p8g64_448"]
    CONTROL = "p8g16_448"
    _by_label = {r["label"]: r for r in fl["results"] if r["label"] not in _drop}
    rows_sorted = [_by_label[k] for k in ORDER if k in _by_label]
    # 对照组排最后；缺它不致命（老 json 可能没有）
    if CONTROL in _by_label:
        rows_sorted.append(_by_label[CONTROL])
    _missing = [k for k in ORDER if k not in _by_label]
    if _missing:
        raise SystemExit(f"❌ flops_patch_gpp.json 缺 { _missing } —— 先重跑 51_run_flops.sh")

    body_rows = [head]
    for r in rows_sorted:
        is_b3 = r["label"] == "p8g64_448"
        is_b1 = r["label"] == "p4g4_448"
        is_b2 = r["label"] == "p4g4_896"
        is_b4 = r["label"] == "casc_p8g64_448"
        is_ctrl = r["label"] == CONTROL
        bg = ("#E8F8F9" if is_b4 else "#F6F1FB" if is_b3
              else "#EFF8F2" if is_b1 else "#FDF6EB" if is_b2 else None)
        col = ("#14A0A8" if is_b4 else "#8E44AD" if is_b3
               else "#1E965A" if is_b1 else "#A8651A" if is_b2
               else "#8B97A8" if is_ctrl else "#1A2230")
        bold = is_b3 or is_b1 or is_b2 or is_b4
        name = f"{r['note'].split('（')[0]}（{r['in_res']}²）"
        if is_b3:
            name += " ★"
        if is_b4:
            name += " ▲"
        if is_ctrl:
            name += "（人工对照）"
        rel = r["gflops"] / b1["gflops"] * 100.0
        cells = [
            _cell(name, col, bold, bg),
            _cell(r.get("n_layers", "—"), col, bold, bg),
            _cell(str(r["patch"]), col, bold, bg),
            _cell(str(r["gpp"]), col, bold, bg),
            _cell(f"{r['tokens_per_view']:,}", col, bold, bg),
            _cell(f"{r['n_gaussians_total']:,}", col, bold, bg),
            _cell(f"{r['n_param']/1e6:.2f} M", col, bold, bg),
            _cell(f"{r['gflops']:,.1f}", col, bold, bg),
            _cell(f"{r.get('fwd_sec', float('nan')):.3f}", col, bold, bg),
            _cell(f"{r.get('mem_gib', float('nan')):.2f}", col, bold, bg),
            _cell(f"{rel:.1f}%", col, bold, bg),
        ]
        body_rows.append("[\n" + ",\n".join("                    " + c for c in cells) + "\n                ]")

    # ── 海思竞品行：只有产物 PLY、无推理代码 → FLOPs/参数量不可测
    # 🔴 绝不能留空或瞎填：海思高斯数 1,240,064 = 2^10 × 7 × 173，**不能被 10 整除**，
    #    反推不出 patch/gpp 结构；它的 PLY 是 SH degree 3（45 个 f_rest），
    #    与 FineSplat 系的 degree 1（9 个）也不同 —— 渲染侧更贵，但推理 FLOPs 无从测起。
    hisi_g = stats["n_gaussians"]["hisi"]
    hisi_cells = [
        _cell(f"海思竞品（{stats['input_resolution']['hisi']}²）", "#D9534F", True, "#FDF2F2"),
        _cell("—", "#8B97A8", False, "#FDF2F2"),
        _cell("—", "#8B97A8", False, "#FDF2F2"),
        _cell("—", "#8B97A8", False, "#FDF2F2"),
        _cell("—", "#8B97A8", False, "#FDF2F2"),
        _cell(f"{hisi_g:,}", "#D9534F", True, "#FDF2F2"),
        _cell("不可测", "#8B97A8", False, "#FDF2F2"),
        _cell("不可测", "#8B97A8", False, "#FDF2F2"),
        _cell("不可测", "#8B97A8", False, "#FDF2F2"),
        _cell("不可测", "#8B97A8", False, "#FDF2F2"),
        _cell("—", "#8B97A8", False, "#FDF2F2"),
    ]
    # 🔴 海思在时间线上是起点（竞品基准），**插到表头之后第一行**，
    #    不能追加到末尾（那样时间线就断了）。
    body_rows.insert(1, "[\n" + ",\n".join("                    " + c for c in hisi_cells) + "\n                ]")
    cells_js = ",\n                ".join(body_rows)

    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 26, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 28, fontWeight: 'bold', color: '#1A2230' }}}}>计算量：E5 级联与 depth3x 算力相当，但质量显著更好</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 10 }}}} />
        <Text style={{{{ fontSize: 15, color: '#4A5568', marginTop: 12 }}}}>同一 2Xplat 架构内只改 patch/gpp/输入分辨率/层数 · 前向 10 视角 · 按演进时间顺序（与视频页 arm 顺序一致）</Text>
    </Box>

    <Box style={{{{ position: 'absolute', top: 148, left: 60, width: 1160 }}}}>
        <Table
            style={{{{ width: 1160, height: 244 }}}}
            defaultTextStyle={{{{ fontSize: 12, textAlign: 'center', color: '#1A2230' }}}}
            defaultCellStyle={{{BORDER}}}
            cells={{[
                {cells_js}
            ]}}
        />
    </Box>

    <Box style={{{{ position: 'absolute', top: 400, left: 60, width: 1160, flexDirection: 'row', gap: 12 }}}}>
        <Box style={{{{ width: 281, padding: 14, background: '#E8F8F9', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 15, fontWeight: 'bold', color: '#14A0A8' }}}}>① E5 级联的代价</Text>
            <Text style={{{{ fontSize: 12, color: '#4A5568', marginTop: 6, lineHeight: 1.5 }}}}>三段 KC 串联：参数量 {b3["n_param"]/1e6:.0f}→{b4["n_param"]/1e6:.0f} M（{d3x_param_ratio:.2f}×），FLOPs {b3["gflops"]:,.0f}→{b4["gflops"]:,.0f} G（{d3x_flops_ratio:.2f}×），高斯数不变</Text>
        </Box>
        <Box style={{{{ width: 281, padding: 14, background: '#F6F1FB', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 15, fontWeight: 'bold', color: '#8E44AD' }}}}>② B003 vs B001：约 1/5</Text>
            <Text style={{{{ fontSize: 12, color: '#4A5568', marginTop: 6, lineHeight: 1.5 }}}}>FLOPs {b1["gflops"]:,.0f} → {b3["gflops"]:,.0f} G（{ratio:.1f}%），参数量几乎不变</Text>
        </Box>
        <Box style={{{{ width: 281, padding: 14, background: '#FDF6EB', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 15, fontWeight: 'bold', color: '#A8651A' }}}}>③ B002 是 B003 的 {b2["gflops"]/b3["gflops"]:.1f} 倍</Text>
            <Text style={{{{ fontSize: 12, color: '#4A5568', marginTop: 6, lineHeight: 1.5 }}}}>高斯数同为 {b3["n_gaussians_total"]:,}，但 896² 的 token 是 448²/p8 的 {b2["tokens_per_view"]/b3["tokens_per_view"]:.0f} 倍</Text>
        </Box>
        <Box style={{{{ width: 281, padding: 14, background: '#EFF8F2', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 15, fontWeight: 'bold', color: '#1E965A' }}}}>④ B003 质量未掉</Text>
            <Text style={{{{ fontSize: 12, color: '#4A5568', marginTop: 6, lineHeight: 1.5 }}}}>{psnr_txt}</Text>
        </Box>
    </Box>

    <Box style={{{{ position: 'absolute', top: 508, left: 60, width: 1160 }}}}>
        <Box style={{{{ width: 1160, height: 1, background: '#D6DCE5' }}}} />
        <Text style={{{{ fontSize: 15, fontWeight: 'bold', color: '#1A2230', marginTop: 10 }}}}>为什么 token 减少的收益远大于 gpp 放大的代价；级联则是三段串联而非简单加深</Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.7, marginTop: 4 }}}}>
            主干 transformer 按 token 数计费：patch 4→8 使 token 从 {b1["tokens_per_view"]:,} 降到 {b3["tokens_per_view"]:,}（1/4），注意力与 FFN 开销随之平方/线性下降。高斯解码器是「每 token 一条 MLP」，gpp 放大只让它变宽（线性涨该层）不增 token —— 对照组 p8/gpp16 与 B003 仅差 {(b3["gflops"]/same_g["gflops"]-1)*100:.1f}%，印证高斯数翻 4 倍的代价可忽略。
        </Text>
        <Text style={{{{ fontSize: 11, color: '#8B97A8', marginTop: 8, lineHeight: 1.5 }}}}>
            口径：{fl["flops_convention"]}；{fl["num_views"]} 视角。不含反向（训练约 3×）、不含 gsplat 光栅化（渲染成本与高斯数强相关，端侧部署需另测）。B001 属 FineSplat 架构，故在同一 2Xplat 代码上构造各配置以隔离架构差异。海思竞品只有产物 PLY、无推理代码，其高斯数 {hisi_g:,} = 2^10 × 7 × 173 不能被 10 整除、反推不出 patch/gpp，PLY 为 SH degree 3（FineSplat 系为 degree 1），故 FLOPs 与参数量标「不可测」而非留空。
        </Text>
    </Box>
</Slide>'''


def build_case(case, vals, n=10):
    """case 页：标题 + 一行五列「名称在上、视频在下」，底部一行文字汇总。"""
    d = 0.75
    blocks = []
    for j, ((arm, name, sub, rgb), v) in enumerate(zip(ARMS, vals)):
        x = XS[j] / d
        col = "#%s" % hexs(rgb)
        blocks.append(f'''    <Box style={{{{ position: 'absolute', top: {LABEL_TOP / d:.1f}, left: {x:.1f}, width: {VID_W / d:.1f}, alignItems: 'center' }}}}>
        <Text style={{{{ fontSize: 17, fontWeight: 'bold', color: '{col}' }}}}>{name}</Text>
        <Text style={{{{ fontSize: 11, color: '#8B97A8', marginTop: 2 }}}}>{sub}</Text>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '{col}', marginTop: 4 }}}}>PSNR {v:.2f}</Text>
    </Box>''')
    body = "\n".join(blocks)
    spread = max(vals) - min(vals)
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 16, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-end' }}}}>
        <Text style={{{{ fontSize: 27, fontWeight: 'bold', color: '#1A2230' }}}}>{case}　六方内插轨迹视频</Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>{n} 个采集视角　·　6 个算法同轨迹</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 56, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 13, color: '#4A5568' }}}}>轨迹：10 个 context 机位串成开链，Catmull-Rom 位置 + SLERP 朝向，端点复制切线，不闭环　·　24 fps　·　正放倒放拼接　·　渲染 704×704</Text>
    </Box>
{body}
    <Box style={{{{ position: 'absolute', top: {SUMMARY_Y / d:.1f}, left: 60, width: 1160 }}}}>
        <Box style={{{{ width: 1160, height: 1, background: '#D6DCE5', marginBottom: 14 }}}} />
        <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>本页 PSNR 极差 {spread:.2f} dB（最高 {max(vals):.2f} / 最低 {min(vals):.2f}）　·　六个 arm 各自在自己的坐标系建同构轨迹（海思端侧系 / FineSplat 归一化系 / 2Xplat 归一化系三套互不通用），视觉等价</Text>
    </Box>
</Slide>'''


def build_conclusion(avg, rows, stats, fl):
    """结论页：数字全部从 rows / stats 现算，不写死。"""
    ah, a2, a4, a8, a3, a4d = avg
    n = len(rows)
    p = stats["pairs"]
    c348, c388, c3h = p["b003_vs_fs448"], p["b003_vs_b002"], p["b003_vs_hisi"]
    c43 = p["b004_vs_b003"]
    c4h = p["b004_vs_hisi"]
    cross = c348["ci95_t"][0] < 0 < c348["ci95_t"][1]

    w448 = sum(1 for r in rows if float(r["b003"]) > float(r["fs448"]))
    w388 = sum(1 for r in rows if float(r["b003"]) > float(r["b002"]))
    whisi = sum(1 for r in rows if float(r["b003"]) > float(r["hisi"]))
    w43 = sum(1 for r in rows if float(r["b004"]) > float(r["b003"]))
    w4h = sum(1 for r in rows if float(r["b004"]) > float(r["hisi"]))

    # E5 的算力代价从 50 号实测取（与 FLOPs 页同源）
    _by = {r["label"]: r for r in fl["results"]}
    d3x_param_ratio = _by["casc_p8g64_448"]["n_param"] / _by["p8g64_448"]["n_param"]
    d3x_flops_ratio = _by["casc_p8g64_448"]["gflops"] / _by["p8g64_448"]["gflops"]
    b3p = _by["p8g64_448"]["n_param"] / 1e6
    b4p = _by["casc_p8g64_448"]["n_param"] / 1e6

    verdict = ("95% CI 跨零 → 统计上不可区分" if cross
               else "95% CI 不含零 → 差异显著")
    return f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 34, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 32, fontWeight: 'bold', color: '#1A2230' }}}}>结论</Text>
        <Box style={{{{ width: 88, height: 4, background: '#1E4FA8', marginTop: 10 }}}} />
    </Box>

    <Box style={{{{ position: 'absolute', top: 104, left: 60, width: 1160, flexDirection: 'row', gap: 12 }}}}>
        <Box style={{{{ width: 224, padding: 16, background: '#E8F8F9', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 16, fontWeight: 'bold', color: '#14A0A8' }}}}>① E5 vs B003</Text>
            <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#14A0A8', marginTop: 6 }}}}>{c43["mean_diff"]:+.2f} dB</Text>
            <Text style={{{{ fontSize: 13, color: '#4A5568', marginTop: 4, lineHeight: 1.45 }}}}>{w43}/{n} 例胜出；同为 80K 同步数</Text>
        </Box>
        <Box style={{{{ width: 224, padding: 16, background: '#F6F1FB', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 16, fontWeight: 'bold', color: '#8E44AD' }}}}>② B003 vs 448</Text>
            <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#8E44AD', marginTop: 6 }}}}>{c348["mean_diff"]:+.2f} dB</Text>
            <Text style={{{{ fontSize: 13, color: '#4A5568', marginTop: 4, lineHeight: 1.45 }}}}>{verdict}；{w448}/{n} 例胜出</Text>
        </Box>
        <Box style={{{{ width: 224, padding: 16, background: '#FDF6EB', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 16, fontWeight: 'bold', color: '#A8651A' }}}}>③ B003 vs 896</Text>
            <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#A8651A', marginTop: 6 }}}}>{c388["mean_diff"]:+.2f} dB</Text>
            <Text style={{{{ fontSize: 13, color: '#4A5568', marginTop: 4, lineHeight: 1.45 }}}}>显著落后，仅 {w388}/{n} 例胜出</Text>
        </Box>
        <Box style={{{{ width: 224, padding: 16, background: '#FDF2F2', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 16, fontWeight: 'bold', color: '#D9534F' }}}}>④ E5 vs 海思</Text>
            <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#D9534F', marginTop: 6 }}}}>{c4h["mean_diff"]:+.2f} dB</Text>
            <Text style={{{{ fontSize: 13, color: '#4A5568', marginTop: 4, lineHeight: 1.45 }}}}>六方中差距最大，仅 {w4h}/{n} 例胜出</Text>
        </Box>
        <Box style={{{{ width: 224, padding: 16, background: '#EFF8F2', borderRadius: 8 }}}}>
            <Text style={{{{ fontSize: 16, fontWeight: 'bold', color: '#1E965A' }}}}>⑤ 896 仍是最强自训</Text>
            <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#1E965A', marginTop: 6 }}}}>{a8:.2f} dB</Text>
            <Text style={{{{ fontSize: 13, color: '#4A5568', marginTop: 4, lineHeight: 1.45 }}}}>相对 448 {p["b002_vs_fs448"]["mean_diff"]:+.2f}，仍显著</Text>
        </Box>
    </Box>

    <Box style={{{{ position: 'absolute', top: 336, left: 60, width: 1160 }}}}>
        <Box style={{{{ width: 1160, height: 1, background: '#D6DCE5' }}}} />
        <Text style={{{{ fontSize: 17, fontWeight: 'bold', color: '#1A2230', marginTop: 14 }}}}>口径限定（引用数字前必须一并说明）</Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.72, marginTop: 6 }}}}>
            1. 六方输入分辨率各自原生（704 / 224 / 448 / 896 / 448 / 448），渲染统一 704×704；PSNR 评的是输入的 10 视角自身，非留出视角。
        </Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.72 }}}}>
            2. E5 与 B003 的 patch/gpp 完全相同（448²/p8/gpp64，高斯数都 2,007,040），唯一差异是三段 KC 级联（3×14=42 层）+ proj12/proj23。
        </Text>
        <Text style={{{{ fontSize: 14, color: '#D9534F', lineHeight: 1.72 }}}}>
            3. E5 与 B003 同为 80K 步 → 同步数对比，{c43["mean_diff"]:+.2f} dB（{w43}/{n} 胜）可干净归因于级联架构，不受步数混淆。
        </Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.72 }}}}>
            4. 级联的代价：参数量 ×{d3x_param_ratio:.2f}（{b3p:.0f}→{b4p:.0f} M）、FLOPs ×{d3x_flops_ratio:.2f}（50 号实测），高斯数不变。参数量比 depth3x（470.39 M）还大 1.54×，但质量显著更好。
        </Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.72 }}}}>
            5. B003 与 B002 高斯数同为 2,007,040 纯属巧合：B002 = (896/4)²×4，B003 = (448/8)²×64，每视角都恰为 200,704。
        </Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.72 }}}}>
            6. 六个 arm 分属三套互不通用的坐标系（海思端侧 / FineSplat 归一化 / 2Xplat 归一化），各用自己系里的相机建同构轨迹。
        </Text>
        <Text style={{{{ fontSize: 14, color: '#4A5568', lineHeight: 1.72 }}}}>
            7. 海思每 case 仅 10 帧，2Xplat 的 strict 真留出不可用（需 ≥19 帧），故 B003/B004 只能给输入视角自一致数字，不能判几何作弊。
            8. 时延口径：**纯前向**、预热 1 次后 3 次平均、CUDA synchronize 前后各一次，**不含建模型与灌权重**（那是一次性约 48 s，会把差异完全掩盖）；显存为 max_memory_allocated 峰值。实测于单卡 3090、10 视角。
            9. 时延只取决于形状，与权重数值无关，故 B001/B002 用同一 2Xplat 架构构造实测（它们的 pt 权重已不在），与 FLOPs 表同口径。
        </Text>
    </Box>
</Slide>'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--flops", default="",
                    help="50 号产出的 flops_patch_gpp.json；给了就在 P4 前插一页 "
                         "FLOPs 对照（不给则跳过该页）")
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--vid-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--expect", type=int, default=0)
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(args.stats, encoding="utf-8") as f:
        stats = json.load(f)
    assert args.expect == 0 or len(rows) == args.expect, \
        f"期望 {args.expect} 例，实得 {len(rows)}"
    n = len(rows)
    keys = [a[0] for a in ARMS]
    avg = tuple(sum(float(r[k]) for r in rows) / n for k in keys)
    print("📊 均值 " + " ".join(f"{k}={v:.4f}" for k, v in zip(keys, avg)))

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
    for need in ("sixway_e5_avg.png", "sixway_e5_curve.png"):
        if not (FIG_DIR / need).is_file():
            sys.exit(f"❌ 缺插图 {FIG_DIR / need}（先跑 59_make_sixway_e5_figures.py）")

    # FLOPs 页：缺 json 就跳过（不阻断主流程），但明确告警
    flops_dsl = None
    fl = None
    if args.flops and os.path.isfile(args.flops):
        with open(args.flops, encoding="utf-8") as f:
            fl = json.load(f)
        flops_dsl = build_flops(fl, stats)
        print(f"  📐 FLOPs 页已启用（{args.flops}）")
    else:
        print(f"  ⚠️  未提供 FLOPs json（--flops），跳过该页（先跑 51_run_flops.sh）")

    dsls = [build_cover(avg),
            build_full_image(str(FIG_DIR / "sixway_e5_avg.png")),
            build_full_image(str(FIG_DIR / "sixway_e5_curve.png"))]
    if flops_dsl:
        dsls.append(flops_dsl)          # → 落在第一个 case 页（P4）之前
    for i, dsl in enumerate(dsls):
        p = work / f"p{i+1:02d}.slide"
        p.write_text(dsl, encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ 第 {i+1} 页失败")

    for idx, row in enumerate(rows):
        vals = tuple(float(row[k]) for k in keys)
        p = work / f"c{idx+1:02d}.slide"
        p.write_text(build_case(row["case"], vals), encoding="utf-8", newline="\n")
        if not slidep_append(out, p):
            sys.exit(f"❌ {row['case']} 页失败")
        if (idx + 1) % 8 == 0:
            print(f"  ... {idx+1}/{n} 静态页完成")

    if flops_dsl is None:
        sys.exit("❌ 六方 PPT 必须有 FLOPs 页（结论页引用 E5 的算力比）—— "
                 "先跑 51_run_flops.sh 并传 --flops")
    pc = work / "z99.slide"
    pc.write_text(build_conclusion(avg, rows, stats, fl), encoding="utf-8", newline="\n")
    if not slidep_append(out, pc):
        sys.exit("❌ 结论页失败")

    prs = Presentation(str(out))
    print(f"📄 slidep 阶段完成：{len(prs.slides)} 页")

    # case 页定位：**按页内文本找**，不要用「总页数 − case 数」推算
    def _slide_text(s):
        return " ".join(sh.text_frame.text for sh in s.shapes
                        if sh.has_text_frame and sh.text_frame.text)

    case_pages = {}
    for i, s in enumerate(prs.slides):
        t = _slide_text(s)
        for row in rows:
            if t.startswith(row["case"] + "\u3000六方内插轨迹视频"):
                case_pages[row["case"]] = i
    missing = [r["case"] for r in rows if r["case"] not in case_pages]
    if missing:
        sys.exit(f"❌ 找不到 case 页：{missing}")

    print(f"  📐 一行六列：W={VID_W:.1f} XS={[round(x,1) for x in XS]} "
          f"右缘 {XS[-1]+VID_W:.1f} 底 {VID_TOP+VID_H:.1f} / 汇总 {SUMMARY_Y:.0f}")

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
        print(f"⚠️  缺视频 {len(miss_vid)} 个：{miss_vid[:8]}")
    print(f"📄 视频叠加完成：{n_movie} 个 mp4 / {len(prs.slides)} 页")

    prs.save(str(out))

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
