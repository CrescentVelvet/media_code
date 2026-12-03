#!/usr/bin/env python3
"""为「6 图 vs 10 图」消融的 10 个抽样 case 各生成一页 slide DSL。

版式与既有 p01-p34（四模型逐样例页）保持一致：顶部标题 + 副标题、中间大图、
底部灰条写列序与口径。区别只在列序变成 GT | 10 图 | 6 图，且多了 Δ 与判读文字。

输入（`23_make_vcount_case_pages.py` 的产物 + 20 的 psnr.json）：
  <ABL_ROOT>/<case>/{v6_704,v10_704}/000001_<case>/psnr.json
  <ABL_ROOT>/case_pages/vcase_<case>.jpg   -> assets/vcase_<case>.jpg

产物：<SLIDES_DIR>/v01.slide ... v10.slide

Env vars:
  ABL_ROOT, SLIDES_DIR, ASSET_PREFIX（默认 assets/vcase_）
"""
import json
import os
import sys

ABL_ROOT = os.environ.get("ABL_ROOT", "/mnt/d/output/results/hisilicon_bench/vcount_ablation")
SLIDES_DIR = os.environ.get(
    "SLIDES_DIR", "/mnt/d/ppt/_src/20261202-海思vsFineSplat渲染质量对比/slides")
PREFIX = os.environ.get("ASSET_PREFIX", "assets/vcase_")

# 顺序 = 抽样时挑的 10 例；note 只写能从 per_view 直接核实的数字事实，
# 不做「重影 / 模糊」这类未经目检的画面归因。
CASES = [
    ("case1", "两臂近乎重合"),
    ("case2", "纹理丰富，差异在噪声内"),
    ("case3", "仅 view 00 领先 1.70，其余互有胜负"),
    ("case4", "6 图小幅领先，6 视角方向一致"),
    ("case6", "6 个视角一致回落 0.45，系统性而非单点塌陷"),
    ("case15", "两视角塌陷：view05 −6.84、view09 −4.21"),
    ("case16", "6 图领先；10 图 view 00 只有 16.19"),
    ("case19", "轻微反向，两臂同档"),
    ("case31", "全部 6 视角一致领先 1.3～2.3，最大正向例"),
    ("case34", "6 图领先；10 图最差视角 21.79"),
]


def load(case):
    out = {}
    for arm in ("v6", "v10"):
        p = os.path.join(ABL_ROOT, case, f"{arm}_704", f"000001_{case}", "psnr.json")
        if not os.path.exists(p):
            sys.exit(f"❌ 缺 {p}")
        with open(p, encoding="utf-8") as f:
            out[arm] = json.load(f)
    return out


def slide(idx, case, note):
    m = load(case)
    v6, v10 = m["v6"], m["v10"]
    p6, p10 = v6["psnr_mean"], v10["psnr_mean"]
    dv = p6 - p10
    dcol = "#D9534F" if dv > 0.05 else ("#1E965A" if dv < -0.05 else "#8B97A8")
    per = m["v6"]["psnr_per_view"]
    per10 = m["v10"]["psnr_per_view"]
    # min(per, key=per.get) 返回的是 key（文件名），要再取一次值才是 dB
    w_k = min(per, key=per.get)
    b_k = max(per, key=per.get)
    worst10 = min(per10.values())
    ptxt = "　".join(f"{k[5:7]}:{v:.1f}" for k, v in per.items())

    return f'''// 视角数消融 · 单 case 定性页（GT | 10 图 | 6 图，view 00 / 09）
<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />

    <Box style={{{{ position: 'absolute', top: 24, left: 80, width: 1120, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}}}>
        <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#0E3F8C' }}}}>
            {case}　10 图 {p10:.2f} dB / 6 图 {p6:.2f} dB
        </Text>
        <Text style={{{{ fontSize: 26, fontWeight: 'bold', color: '{dcol}' }}}}>
            Δ {dv:+.2f} dB
        </Text>
    </Box>

    <Text style={{{{ position: 'absolute', top: 66, left: 80, width: 1120, fontSize: 14, color: '#6B7A90' }}}}>
        {note}　·　6 图逐视角 {ptxt}　·　高斯 {v6['n_gaussians']:,} vs {v10['n_gaussians']:,}　·　10 图最差视角 {worst10:.2f}
    </Text>

    <Image src="{PREFIX}{case}.jpg" style={{{{ position: 'absolute', top: 96, left: 80, width: 1120, height: 542, objectFit: 'contain' }}}} />

    <Box style={{{{ position: 'absolute', top: 648, left: 80, width: 1120, background: '#F0F5FC', border: '1px solid #D6DCE5', borderRadius: 4, padding: '8px 18px' }}}}>
        <Text style={{{{ fontSize: 13, color: '#4A5568', lineHeight: 1.4 }}}}>
            列序 GT | 10 图输入 | 6 图输入　·　行序 view 00（src 000） / view 09（src 029）　·　
            同一 backbone 与权重、同一竞品位姿、同一批 6 个 GT 视角，唯一变量是喂进去几张图　·　704×704 白底整图 PSNR，图上数字为该视角单值
        </Text>
    </Box>
</Slide>
'''


def main():
    os.makedirs(SLIDES_DIR, exist_ok=True)
    for i, (case, note) in enumerate(CASES, 1):
        p = os.path.join(SLIDES_DIR, f"v{i:02d}.slide")
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(slide(i, case, note))
        m = load(case)
        print(f"✅ v{i:02d}.slide  {case}  Δ{m['v6']['psnr_mean'] - m['v10']['psnr_mean']:+.3f}  -> {p}")
    print(f"🎉 {len(CASES)} 页 -> {SLIDES_DIR}")


if __name__ == "__main__":
    main()
