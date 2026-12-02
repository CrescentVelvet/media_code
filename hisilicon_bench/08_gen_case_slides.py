#!/usr/bin/env python3
"""生成逐 case 定性对比页的 slide DSL（每个 case 一页）。

版式：1280x720，顶部标题 + PSNR 摘要，主体是一张 2400x1200 的 2:1 五列三行对比图，
底部统一说明条。图内已含 PSNR 条形面板，页面文字只做数字与口径提示。

Env:
  SLIDES_DIR   输出目录（默认脚本同级的 slides 目录）
"""
import csv
import io
import json
import os

OUT_ROOT = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
SLIDES_DIR = os.environ.get("SLIDES_DIR", "/mnt/d/ppt/_src/20261202-海思vsFineSplat渲染质量对比/slides")

MODELS = ["hisi", "fs_s1_p", "fs_s1_sfm", "fs_s1_np"]


def load(tag):
    p = os.path.join(OUT_ROOT, f"summary_{tag}.csv")
    with open(p, encoding="utf-8") as f:
        return {r["case"]: r for r in csv.DictReader(f) if r["status"] == "ok"}


def fnum(v):
    return "—" if v is None else f"{v:.2f}"


def main():
    d = {m: load(m) for m in MODELS}
    base = set(d["hisi"]) & set(d["fs_s1_p"]) & set(d["fs_s1_np"])
    # 按 case 编号排序（与数据集一致，便于对照查找）
    def cnum(c):
        return int(c.replace("case", "").split("_")[0])
    rows = sorted(base, key=cnum)
    n = len(rows)
    print(f"case 数 {n}")

    # 海思排名（1 = 最高）
    by_h = sorted(base, key=lambda c: -float(d["hisi"][c]["psnr_mean"]))
    rank_of = {c: i for i, c in enumerate(by_h, 1)}

    for idx, case in enumerate(rows, 1):
        rank = rank_of[case]
        num = case.replace("case", "").replace("_nopose_recentered", "")
        h = float(d["hisi"][case]["psnr_mean"])
        p = float(d["fs_s1_p"][case]["psnr_mean"])
        npv = float(d["fs_s1_np"][case]["psnr_mean"])
        s = float(d["fs_s1_sfm"][case]["psnr_mean"]) if case in d["fs_s1_sfm"] else None
        best_fs = max([x for x in (p, s, npv) if x is not None])

        # 排名注记
        if rank == 1:
            note = "海思 34 例中最高"
        elif rank == n:
            note = "海思 34 例中最低"
        else:
            note = f"海思排第 {rank}/{n}"

        fs_parts = [f"s1_p {fnum(p)}"]
        if s is None:
            fs_parts.append("s1_sfm 缺 PLY")
        else:
            fs_parts.append(f"s1_sfm {fnum(s)}")
        fs_parts.append(f"s1_np {fnum(npv)}")
        fs_txt = "　".join(fs_parts)

        dsl = f'''<Slide style={{{{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}}}>
    <Box style={{{{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }}}} />

    <Box style={{{{ position: 'absolute', top: 26, left: 80, width: 1120, flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' }}}}>
        <Text style={{{{ fontSize: 30, fontWeight: 'bold', color: '#0E3F8C' }}}}>
            case {num}　海思 {h:.2f} dB
        </Text>
        <Text style={{{{ fontSize: 17, color: '#4A5568' }}}}>
            {fs_txt}
        </Text>
    </Box>

    <Text style={{{{ position: 'absolute', top: 68, left: 80, width: 1120, fontSize: 15, color: '#6B7A90' }}}}>
        定性对比 · {note} · FineSplat 最佳变体 {best_fs:.2f} dB，与海思差 {best_fs - h:+.2f} dB
    </Text>

    <Image src="assets/pcase_{case}.jpg" style={{{{ position: 'absolute', top: 98, left: 80, width: 1120, height: 560, objectFit: 'contain' }}}} />

    <Box style={{{{ position: 'absolute', top: 664, left: 80, width: 1120, background: '#F0F5FC', border: '1px solid #D6DCE5', borderRadius: 4, padding: '9px 18px' }}}}>
        <Text style={{{{ fontSize: 13, color: '#4A5568', lineHeight: 1.4 }}}}>
            列序 GT | 海思 | s1_p 竞品位姿 | s1_sfm SfM 位姿 | s1_np DA3 自估计　·　行序 view 00 / 04 / 08　·　输入视角、704×704 白底整图 PSNR 均值
        </Text>
    </Box>
</Slide>
'''
        out = os.path.join(SLIDES_DIR, f"p{idx:02d}.slide")
        with io.open(out, "w", encoding="utf-8", newline="\n") as f:
            f.write(dsl)

    print(f"✅ 写出 {n} 个 slide 到 {SLIDES_DIR}")


if __name__ == "__main__":
    main()
