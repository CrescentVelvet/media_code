#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""34 号：批量生成 34 个三方视频页的 .slide DSL（海思 / 官方 s1_p / 自训 1-b）。

数字**全部从 CSV 读**，不手抄 —— 34 页手抄必错。

版式与 `20261210-海思vsFineSplat448三方对比/slides/c01.slide` 对齐：
三列 x = 21 / 438 / 855（DSL 坐标），视频框由 29 号用 python-pptx 按 ×0.75 加。
"""
from __future__ import annotations

import argparse
import csv
import os

TPL = """<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />
    <Box style={{{{ position: 'absolute', top: 24, left: 60, width: 1160, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'flex-end' }}}}>
        <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#1A2230' }}}}>{case}　三方内插轨迹视频</Text>
        <Text style={{{{ fontSize: 16, color: '#8B97A8' }}}}>10 个采集视角　·　3 个算法同轨迹</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 74, left: 60, width: 1160 }}}}>
        <Text style={{{{ fontSize: 15, color: '#4A5568' }}}}>轨迹：10 个 context 机位串成开链，Catmull-Rom 位置 + SLERP 朝向，端点复制切线，不闭环　·　24 fps　·　正放倒放拼接 · 渲染 704×704</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 126, left: 21, width: 404 }}}}>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#D9534F' }}}}>海思竞品　<Text style={{{{ fontSize: 16, color: '#8B97A8', fontWeight: 'normal' }}}}>PSNR {hisi:.2f} dB</Text></Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>704 × 704 输入</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 126, left: 438, width: 404 }}}}>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#1E4FA8' }}}}>官方 Stage-1　<Text style={{{{ fontSize: 16, color: '#8B97A8', fontWeight: 'normal' }}}}>PSNR {s1p:.2f} dB</Text></Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>224 × 224 输入 · 输入位姿 JSON</Text>
    </Box>
    <Box style={{{{ position: 'absolute', top: 126, left: 855, width: 404 }}}}>
        <Text style={{{{ fontSize: 19, fontWeight: 'bold', color: '#C2570A' }}}}>自训 1-b　<Text style={{{{ fontSize: 16, color: '#8B97A8', fontWeight: 'normal' }}}}>PSNR {my:.2f} dB</Text></Text>
        <Text style={{{{ fontSize: 14, color: '#8B97A8' }}}}>224 × 224 输入 · 70K 权重</Text>
    </Box>
</Slide>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with open(a.csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int("".join(c for c in r["case"] if c.isdigit()) or 0))

    for i, r in enumerate(rows, 1):
        txt = TPL.format(case=r["case"],
                         hisi=float(r["hisi"]), s1p=float(r["s1_p"]),
                         my=float(r["my1b"]))
        p = os.path.join(a.out_dir, "c%02d.slide" % i)
        with open(p, "w", encoding="utf-8", newline="\n") as fo:
            fo.write(txt)
    print("✅ 生成 %d 页 → %s" % (len(rows), a.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
