#!/usr/bin/env python3
"""99_build_depth_extrap_ppt.py — E6 深度监督 · 海思 34 例：深度、外推渲染与相机位姿（一例一页）。

输入：hisilicon_bench/75_compose_depth_virtual.py 生成的
  vis_virtual_range/page_caseN.jpg（N=1..34）
版式：沿用六方 E6 模板封面；正文只有一页读图说明 + 34 页案例。
每页案例：B003 / E6 两行 × [输入深度 | 输入渲染 | 外推左 | 外推右]，
最右上为相机位姿分布，右下为视角 0 的 GT。

用法：
  python finesplat/99_build_depth_extrap_ppt.py \
    --page-dir D:/output/results/hisilicon_bench/vis_virtual_range \
    --out D:/ppt/20261222-E6深度监督-海思深度图与外推视角渲染对比.pptx
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

from PIL import Image
from pptx.util import Pt

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_p96", HERE / "96_build_view_eval_ppt.py")
p96 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p96)
blank, title, footer, tb, pic, pic_c, by_id, set_text, drop_after_cover = (
    p96.blank, p96.title, p96.footer, p96.tb, p96.pic, p96.pic_c,
    p96.by_id, p96.set_text, p96.drop_after_cover,
)
INK, INK2, MUTED, RED = p96.INK, p96.INK2, p96.MUTED, p96.RED


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="D:/ppt/20261222-海思vsFineSplat六方对比E6.pptx")
    ap.add_argument("--page-dir", default="D:/output/results/hisilicon_bench/vis_virtual_range")
    ap.add_argument("--out", default="D:/ppt/20261222-E6深度监督-海思深度图与外推视角渲染对比.pptx")
    ap.add_argument("--date", default="2026-12-22")
    a = ap.parse_args()

    pages = {k: Path(a.page_dir) / f"page_case{k}.jpg" for k in range(1, 35)}
    missing = [str(p) for p in pages.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"❌ 缺 {len(missing)} 张 case 合成图，例如 {missing[0]}")
    sizes = {Image.open(p).size for p in pages.values()}
    if len(sizes) != 1:
        raise SystemExit(f"❌ 34 张 case 图尺寸不一致: {sizes}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.template, out)
    prs = p96.Presentation(str(out))

    # ── 封面：沿用六方 E6 deck 版式，只替换文字
    s0 = prs.slides[0]
    set_text(by_id(s0, 265), a.date)
    set_text(by_id(s0, 266), "E6 深度监督 · 海思 34 例")
    set_text(by_id(s0, 267), "预测深度、输入渲染与逐例外推视角对比")
    set_text(by_id(s0, 269), "Predicted depth, input render and per-case extrapolated views on 34 real captures")
    set_text(by_id(s0, 270), "B003（E3 80K）vs E6（e6mix2 120K）　·　同一输入 / 同一外推相机　·　无 GT，看结构差异")
    set_text(by_id(s0, 273), "数据：海思端侧重建拍摄数据 v2（34 例 · 每例 10 视角）")
    by_id(s0, 274).left, by_id(s0, 274).width = p96.Emu(Pt(45)), p96.Emu(Pt(60))
    set_text(by_id(s0, 274), "")
    nums = by_id(s0, 275)
    nums.left, nums.top, nums.width = p96.Emu(Pt(45)), p96.Emu(Pt(500)), p96.Emu(Pt(870))
    set_text(
        nums,
        "34 例单页：输入深度 / 输入渲染 / 外推左 / 外推右 / 相机位姿分布 / GT　·　"
        "外推 = 每例输入左右范围各外扩 7.5% 跨度")
    drop_after_cover(prs)

    # ── 读图说明
    s = blank(prs)
    title(s, "读图说明：每例一页看输入视角与外推视角")
    tb(s, 45, 78, 385, 420, [
        ("每页怎么排", 12.5, INK, True),
        ("左侧四列都是上下两行：上 B003（E3 80K），下 E6（e6mix2 120K）。列依次为："
         "输入视角 0 预测深度、输入视角 0 渲染、外推左、外推右。", 10.5, INK2, False),
        ("外推相机怎么取", 12.5, INK, True),
        ("逐例取 10 个输入相机相对场景中心的水平方位范围，在左右端点外各扩展该跨度的 7.5%"
         "（总跨度 +15%）。外推相机保持对应输入端点的半径与高度，并朝向同一中心。"
         "接近整圈环绕的 case24 / case31 按未覆盖空隙上限控制步长，页内会明确标注。", 10.5, INK2, False),
        ("最右栏", 12.5, INK, True),
        ("上：相机位姿分布俯视图。蓝点为 10 个输入视角及朝向箭头，红三角为左右外推视角，"
         "黑十字为目标中心，径向按本例均值归一化。下：视角 0 的输入 GT。", 10.5, INK2, False),
        ("限定", 12.5, RED, True),
        ("海思每例只有 10 帧且全部用于重建，外推视角没有留出 GT，不能算 PSNR；深度图也没有米制 GT，"
         "只用于比较两臂的结构差异。定量结论以 Hypersim / DL3DV 评测为准。", 10.5, INK2, False),
    ], spacing=1.18, space_after=5)
    pic(s, pages[1], 445, 78, 480, 225)
    tb(s, 445, 311, 470, 112, [
        ("示例 case1：输入轨迹覆盖约 76.8°，左右各外扩 5.8°，对应方位 −44.4° / +43.9°。"
         "位姿小图里红线从目标中心指向两个外推位置；右侧两张外推图也显示同一对 PLY 在该相机上的渲染。", 10.2, INK2, False),
        ("注意：相机位姿图是俯视图，三个轴都按该例输入轨迹的平均半径归一化，不能直接读绝对距离。", 10.2, MUTED, False),
    ], spacing=1.18, space_after=6)
    footer(s, "图：hisilicon_bench/74_render_ply_virtual_views.py（逐例外推相机 + PLY 渲染）；"
              "75_compose_depth_virtual.py（深度 / 外推 / 位姿合成）；73b_vis_depth_hisi.py（预测深度面板）。")

    # ── 34 例：一例一页，保持全部图像大小一致
    for k in range(1, 35):
        s = blank(prs)
        # 合成图本身已有 case 标题；这里只放统一页码与无 GT 提示，主图尽量占满页面。
        tb(s, 30, 9, 900, 18,
           f"case{k} / 34　·　B003 vs E6　·　输入深度 / 输入渲染 / 外推左 / 外推右 / 相机位姿 / GT　·　无外推 GT",
           10.5, INK2, False)
        pic_c(s, pages[k], 30, 930, 474)
        footer(s, "外推相机：逐例按输入左右方位范围各外扩 7.5%；两臂共用同一组相机与内参，白底、704² 渲染。"
                  "无 GT 只比结构形态，不计算 PSNR。")

    prs.save(str(out))
    print(f"🎉 {len(prs.slides)} 页 → {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
