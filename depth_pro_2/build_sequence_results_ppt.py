#!/usr/bin/env python3
"""Add the 82-camera depth/PCD experiment to the current 47-page report.

Env vars: PPTX_INPUT (clean backup), PPTX_PATH, RESULTS_DIR, ASSET_DIR.
Run on Windows with python-pptx available. All existing slide content is kept;
only footers and new-page content change. Movie bytes are embedded exactly.
"""
import copy
import json
import os
import re
import zipfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.util import Pt

from build_full_view_splat_depth_ppt import card, text
from io_utils import write_json

# Deck palette (see DESIGN.md); figures must match the dark slides.
_FIG_BG = (35, 44, 55)
_FIG_PANEL = (24, 31, 41)
_FIG_TEXT = (231, 232, 233)
_FIG_SUB = (201, 204, 206)
_FIG_ACCENT = (99, 167, 212)
_FIG_CORAL = (240, 153, 123)


def _cjk_font(size, bold=False):
    from PIL import ImageFont
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    path = Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(path), size)


def _person(image, x, y, color, alpha=255, scale=1.0):
    """Head + torso glyph drawn as an alpha overlay so ghosts stay faint."""
    from PIL import Image, ImageDraw
    radius = int(20 * scale)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    fill = color + (alpha,)
    draw.ellipse([x - radius, y, x + radius, y + 2 * radius], fill=fill)
    draw.rounded_rectangle([x - int(34 * scale), y + 2 * radius + 8,
                            x + int(34 * scale), y + int(150 * scale)],
                           radius=int(18 * scale), fill=fill)
    image.paste(overlay, (0, 0), overlay)


def draw_routes_figure(target):
    """Route A (fuse-then-feedforward) vs route B (per-image init + joint opt)."""
    from PIL import Image, ImageDraw
    width, height = 1740, 700
    image = Image.new("RGB", (width, height), _FIG_BG)
    draw = ImageDraw.Draw(image)
    lane_font = _cjk_font(34, True)
    title_font = _cjk_font(36, True)
    sub_font = _cjk_font(27)
    lanes = [
        ("路线 A · 先融合再前馈（不推荐）", _FIG_CORAL, [
            ("多图 DP2 深度", "单图各自准确"),
            ("融合成单一点云", "动态主体本质不可融 · 静态区也有系统性错层"),
            ("前馈高斯训练", "拟合融合结果"),
            ("误差烘焙进参数", "继承全部融合错误 ×"),
        ]),
        ("路线 B · 单图 init + 联合优化（推荐）", _FIG_ACCENT, [
            ("每图 DP2 深度 / 点云", "单图质量高 · 已实测"),
            ("init 多视图高斯", "不做显式融合 · 不做 ICP"),
            ("3DGS 联合优化", "光度损失跨视图求解一致性"),
            ("吸收逐帧不一致", "静态区收敛好 √"),
        ]),
    ]
    box_w, box_h, box_x, top, gap = 720, 108, 70, 100, 46
    for lane_index, (lane, color, boxes) in enumerate(lanes):
        x0 = lane_index * 880
        draw.text((x0 + box_x, 42), lane, font=lane_font, fill=color)
        y = top
        for index, (title, sub) in enumerate(boxes):
            draw.rounded_rectangle([x0 + box_x, y, x0 + box_x + box_w, y + box_h],
                                   radius=16, fill=_FIG_PANEL, outline=color, width=3)
            draw.text((x0 + box_x + 36, y + 20), title, font=title_font, fill=_FIG_TEXT)
            draw.text((x0 + box_x + 36, y + 64), sub, font=sub_font, fill=_FIG_SUB)
            if index < 3:
                ax = x0 + box_x + box_w // 2
                draw.line([ax, y + box_h + 6, ax, y + box_h + gap - 8], fill=color, width=4)
                draw.polygon([(ax - 10, y + box_h + gap - 18), (ax + 10, y + box_h + gap - 18),
                              (ax, y + box_h + gap - 2)], fill=color)
            y += box_h + gap
    image.save(target)


def draw_covis_opacity_figure(target):
    """Co-visibility accumulation: per-image partial alpha sums to opaque only
    for static structure; a moving subject sits at a different 3D spot in each
    image and stays a faint ghost."""
    from PIL import Image, ImageDraw
    width, height = 1740, 640
    image = Image.new("RGB", (width, height), _FIG_BG)
    draw = ImageDraw.Draw(image)
    head_font = _cjk_font(32, True)
    body_font = _cjk_font(27)
    note_font = _cjk_font(25)
    # Left panel: mechanism.
    draw.text((60, 30), "机制：逐图部分透明度，同 3D 位置才累积", font=head_font, fill=_FIG_TEXT)
    for i in range(10):
        cx = 90 + i * 84
        draw.ellipse([cx - 12, 110, cx + 12, 134], fill=_FIG_ACCENT)
        draw.line([cx, 134, 330, 380], fill=(70, 90, 110), width=2)
    draw.text((60, 70), "10 张输入图（各贡献 α ≈ 1/10）", font=note_font, fill=_FIG_SUB)
    _person(image, 330, 330, _FIG_ACCENT)
    draw.text((170, 512), "静止人物：10/10 图共视 → α≈1 不透明", font=body_font, fill=_FIG_ACCENT)
    _person(image, 620, 300, _FIG_CORAL, alpha=70)
    _person(image, 760, 360, _FIG_CORAL, alpha=70)
    draw.line([120, 134, 620, 330], fill=_FIG_CORAL, width=2)
    draw.line([810, 134, 760, 380], fill=_FIG_CORAL, width=2)
    draw.text((500, 545), "运动人物：每图不同 3D 位置", font=body_font, fill=_FIG_CORAL)
    draw.text((500, 582), "→ 同一位置仅 ≈1/10 贡献", font=body_font, fill=_FIG_CORAL)
    # Right panel: accumulated opacity bars.
    draw.text((940, 30), "透明度累积结果", font=head_font, fill=_FIG_TEXT)
    bar_x0, bar_w = 990, 500
    for row, (label, ratio, color, tag) in enumerate((
            ("静止人物", 1.0, _FIG_ACCENT, "α≈1.0 不透明"),
            ("运动人物", 0.12, _FIG_CORAL, "α≈0.1 虚影"))):
        y0 = 150 + row * 190
        draw.text((bar_x0, y0 - 44), label, font=body_font, fill=_FIG_TEXT)
        draw.rounded_rectangle([bar_x0, y0, bar_x0 + bar_w, y0 + 64], radius=14,
                               fill=_FIG_PANEL, outline=(96, 103, 111), width=2)
        draw.rounded_rectangle([bar_x0, y0, bar_x0 + int(bar_w * ratio), y0 + 64],
                               radius=14, fill=color)
        draw.text((bar_x0 + bar_w + 24, y0 + 14), tag, font=note_font, fill=color)
    draw.text((940, 560), "α_有效 = Σ 同一 3D 位置的逐图贡献 ≈ 共视图数 / N",
              font=note_font, fill=_FIG_SUB)
    image.save(target)

def video_poster(source, target, width):
    import subprocess
    import tempfile
    ffmpeg = os.environ.get("FFMPEG_PATH", "ffmpeg")
    with tempfile.TemporaryDirectory(prefix="dp2_video_poster_") as directory:
        frame = Path(directory) / "poster.png"
        # Do not assume frame count here: the final validator checks the exact
        # 82-frame video. The ordered midpoint is only a representative cover.
        subprocess.run([ffmpeg, "-y", "-ss", "3.4166666667", "-i", str(source),
                        "-frames:v", "1", str(frame)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with Image.open(frame) as image:
            image = image.convert("RGB")
            image.resize((width, round(width * image.height / image.width)),
                         Image.Resampling.LANCZOS).save(target)


def main():
    results = Path(os.environ["RESULTS_DIR"])
    scene = results / "human_sequence_82"
    assets = Path(os.environ["ASSET_DIR"])
    source, output = Path(os.environ["PPTX_INPUT"]), Path(os.environ["PPTX_PATH"])
    assert source.resolve() != output.resolve() and source.is_file() and not source.is_symlink()
    assert output.is_file() and not output.is_symlink()
    assets.mkdir(parents=True, exist_ok=True)
    inference = json.loads((scene / "inference.json").read_text(encoding="utf-8"))
    render = json.loads((scene / "render_audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((scene / "input/manifest.json").read_text(encoding="utf-8"))
    assert inference["processed_frames"] == manifest["frame_count"] == 82
    assert render["fused_ply"]["points"] == sum(render["per_frame_pcd"]["counts"])
    assert (scene / render["fused_ply"]["file"]).is_file()
    for video in render["videos"]:
        assert (scene / video["file"]).is_file()
        poster = assets / f"sequence_{video['file'].replace('.mp4', '_poster.png')}"
        if os.environ.get("GENERATE_POSTERS", "0") == "1":
            video_poster(scene / video["file"], poster, 1280)
        assert poster.is_file() and not poster.is_symlink(), poster
    if os.environ.get("RESTORE_LEGACY_MEDIA", "1") == "1":
        with zipfile.ZipFile(source) as package:
            # The recovery input already has four valid MP4s. Never discard
            # valid legacy media while adding this experiment's two new videos.
            assert len([name for name in package.namelist()
                        if name.startswith("ppt/media/") and name.endswith(".mp4")]) == 4
    prs = Presentation(str(source))
    assert len(prs.slides) == 47
    cloudcompare = prs.slides[40]
    assert any(shape.has_text_frame and "CloudCompare" in shape.text
               for shape in cloudcompare.shapes)
    # The recovered page originally used the depth image dimensions. Keep the
    # real 2560x1372 screenshot aspect ratio and its text inside the slide.
    screenshot = assets / "cloudcompare_original.jpg"
    with Image.open(screenshot) as image:
        assert image.size == (2560, 1372)
    pictures = [shape for shape in cloudcompare.shapes
                if shape.shape_type == MSO_SHAPE_TYPE.PICTURE]
    assert len(pictures) == 1
    picture = pictures[0]
    assert picture.image.size == (2560, 1372)
    picture.crop_left = picture.crop_right = 0
    picture.crop_top = picture.crop_bottom = 0
    # Fit the whole landscape screenshot into the 304 pt content region.
    picture.width = Pt(304 * 2560 / 1372)
    picture.height = Pt(304)
    picture.left = Pt((960 - 304 * 2560 / 1372) / 2)
    picture.top = Pt(164)
    for shape in cloudcompare.shapes:
        if not shape.has_text_frame:
            continue
        if shape.text.strip() == "1152 × 1536 · 原图比例":
            shape.text_frame.paragraphs[0].runs[0].text = "2560 × 1372 · 原图比例"
            shape.top = Pt(474)
        elif "PCD splat 不是训练得到的 3DGS" in shape.text:
            # This duplicate note was already covered on the preceding PLY page
            # and was below the 540 pt canvas in the malformed legacy package.
            shape._element.getparent().remove(shape._element)
    layout = prs.slide_layouts[0]
    assert not layout.placeholders
    old_pages = list(prs.slides)
    new_ids = []

    def base(kicker, title, subtitle):
        slide = prs.slides.add_slide(layout)
        slide.shapes._spTree.insert(2, copy.deepcopy(old_pages[40].shapes[0]._element))
        text(slide, kicker, 45, 32, 870, 18, 12, "8FBCE4")
        text(slide, title, 45, 54, 870, 35, 27, "FFFFFF", True)
        text(slide, subtitle, 45, 94, 870, 20, 12, "63A7D4", True)
        new_ids.append(prs.slides._sldIdLst[-1])
        return slide

    def movie(slide, name, poster, x=45, y=126, w=870, h=348):
        card(slide, x, y, w, h)
        slide.shapes.add_movie(str(scene / name), Pt(x + 10), Pt(y + 10), Pt(w - 20), Pt(h - 20),
                               poster_frame_image=str(assets / poster), mime_type="video/mp4")

    slide = base("连续机位 / 82 帧官方 buffered 滑窗", "佳佳抱枕 · RGB / 全场景深度",
                 f"82 帧 · 12 fps 浏览 · {inference['inference_seconds']:.1f}s 推理及导出 · 峰值 {inference['peak_vram_gib']:.2f} GiB")
    movie(slide, "rgb_depth_comparison.mp4", "sequence_rgb_depth_comparison_poster.png")
    card(slide, 45, 487, 870, 48)
    text(slide, "16 帧窗口 / 4 帧重叠；显式使用去畸变后的标定 fx。深度近红远蓝，未输入外参。",
         62, 495, 836, 15, 10.5, "E7E8E9")
    text(slide, "有序静态图片按 12 fps 浏览；无采集时间戳，不把播放速度解释为人物运动速度。",
         62, 516, 836, 14, 9, "C9CCCE")

    slide = base("连续机位 / 世界坐标 PCD 邻域投影", "佳佳抱枕 · PCD Splat / PCD Depth",
                 "每帧前后各 8 帧 · 真实 c2w 后处理变换 · 不做 ICP / 逐帧尺度")
    movie(slide, "pcd_splat_depth_comparison.mp4", "sequence_pcd_splat_depth_comparison_poster.png")
    card(slide, 45, 487, 870, 48)
    text(slide, "预览每 2×2 像素取 1 点；左 RGB 点圆盘，右投影轴向 Z。圆盘不是训练的 3DGS。",
         62, 495, 836, 15, 10.5, "E7E8E9")
    text(slide, "密机位没有自动消除重影：头发、抱枕边缘仍见多层，遮挡与人物微动不能归于位姿缺失。",
         62, 516, 836, 14, 9, "C9CCCE")

    slide = base("同一滑窗深度 / 稀疏三帧 vs 全 82 帧", "增加机位不等于改善几何",
                 "固定目标相机 41 · 同一批 DP2 深度 · 仅改变参与融合的点云帧数")
    for column, kind in enumerate(("splat", "pcd_depth")):
        for row, group in enumerate(("three", "dense")):
            image = scene / "three_vs_82" / f"{group}_{kind}.png"
            x, y = 45 + 460 * column, 132 + 179 * row
            card(slide, x, y, 420, 170)
            label = ("三帧 00 / 41 / 81" if row == 0 else "全部 82 帧") + (" · Splat" if column == 0 else " · Depth")
            text(slide, label, x + 12, y + 8, 396, 16, 11, "FFFFFF", True)
            slide.shapes.add_picture(str(image), Pt(x + (420 - 100) / 2), Pt(y + 31), Pt(100), Pt(133))
    card(slide, 45, 491, 870, 42)
    text(slide, "实测：全 82 帧直接叠加把多时刻人物姿态全部保留，头发、衣服、抱枕重影反而更明显。",
         62, 497, 790, 13, 9.5, "E7E8E9")
    text(slide, "同 buffered 深度，仅改变融合成员；不是旧 T=3 推理复刻。",
         62, 515, 780, 12, 8.5, "C9CCCE")

    slide = base("连续机位 / CloudCompare 实测复核", "82 份逐帧 PLY 直接叠加：静态场景同样错层",
                 "峰哥将 pcd/ 全部 82 份全点 PLY 载入 CloudCompare · 未做配准或深度融合")
    fused_shot = assets / "cloudcompare_all82_fused.jpg"
    with Image.open(fused_shot) as image:
        assert image.size == (1920, 852)
    card(slide, 45, 126, 870, 326)
    picture = slide.shapes.add_picture(
        str(fused_shot), Pt((960 - 320 * 1920 / 852) / 2), Pt(132),
        Pt(320 * 1920 / 852), Pt(320))
    card(slide, 45, 462, 870, 56)
    text(slide, "与 P44 结论一致：重影不止人物区域——墙面、柜体、桌面均见多重表面，逐帧外参/深度存在系统性不一致。",
         62, 470, 836, 14, 10, "E7E8E9")
    text(slide, "错误来源 = 人物微动 + 逐帧相机位姿/深度不一致；需要运动分区与可见性筛选，而不是继续堆机位。",
         62, 493, 836, 13, 9, "C9CCCE")

    near_medians = [r["all_projected"]["median"] for r in render["near_pairs"]]
    slide = base("连续机位 / 实测判断", "视角变密有帮助，但不能单独解决动态几何",
                 "旧三帧：64.6°～163.7°；相邻：中位 3.35°；相邻 Z 中位误差 "
                 f"{min(near_medians):.2%}～{max(near_medians):.2%}（无遮挡筛选）")
    for column, frame in enumerate((10, 70)):
        for row, kind in enumerate(("rgb", "splat", "pcd_depth")):
            image = scene / "previews" / f"{frame:06d}_{kind}.png"
            x, y = 45 + 300 * column, 132 + row * 125
            card(slide, x, y, 280, 118)
            text(slide, f"Frame {frame:02d} · {dict(rgb='RGB', splat='邻域 Splat', pcd_depth='邻域 Depth')[kind]}",
                 x + 10, y + 6, 260, 15, 10.5, "E7E8E9", True)
            slide.shapes.add_picture(str(image), Pt(x + (280 - 67.5) / 2), Pt(y + 26), Pt(67.5), Pt(90))
    card(slide, 660, 132, 255, 368)
    text(slide, "判断", 680, 150, 215, 24, 17, "63A7D4", True)
    text(slide, "✓ 短基线观测更连续\n\n✓ 局部邻域可补充覆盖\n\n✕ 头发 / 抱枕仍多层\n\n✕ 全弧叠加保留多时刻姿态\n\n需要运动分区、可见性筛选与时间邻域选择，而不是简单堆更多帧。",
         680, 190, 215, 265, 13, "E7E8E9")
    text(slide, f"82 份逐帧全点 PLY；融合 {render['fused_ply']['points']:,} 点。无体素合并，未拟合 target。",
         45, 508, 780, 13, 8.5, "C9CCCE")

    routes_figure = assets / "sequence_routes_ab.png"
    covis_figure = assets / "sequence_covis_opacity.png"
    draw_routes_figure(routes_figure)
    draw_covis_opacity_figure(covis_figure)

    slide = base("DP2 定位判断 / 多图前馈高斯的路线选择", "DP2 是单图几何先验，不是多视图重建器",
                 "单图深度准、多图融合失败 ≠ 没用；一致性应交给高斯联合优化求解")
    card(slide, 45, 126, 870, 348)
    with Image.open(routes_figure) as figure:
        assert figure.size == (1740, 700)
    slide.shapes.add_picture(str(routes_figure), Pt(91), Pt(132), Pt(778), Pt(313))
    card(slide, 45, 482, 870, 36)
    text(slide, "关键认识：3DGS 联合优化本身就是多视图一致性求解器；前馈网络只负责逐视图先验。DP2 价值场景全部是逐帧消费：几何教师 / init / 深度正则 / 诊断。",
         62, 490, 836, 15, 9.5, "E7E8E9")

    slide = base("动态干扰 / 竞品做法调研", "动静分解：让干扰物自动变虚影",
                 "按输入图拆分高斯 · 透明度随共视累积 · 静态不透明、运动半透明")
    card(slide, 45, 126, 550, 244)
    with Image.open(covis_figure) as figure:
        assert figure.size == (1740, 640)
    slide.shapes.add_picture(str(covis_figure), Pt(51), Pt(132), Pt(538), Pt(198))
    card(slide, 45, 382, 550, 112)
    text(slide, "机制：每张输入图贡献一组带部分透明度（≈1/N）的高斯；只有跨图对齐的静态结构能在同一 3D 位置累积到不透明；运动物体每图处于不同 3D 位置，各点只得到单图贡献 → 淡虚影。",
         62, 392, 516, 44, 9.5, "E7E8E9")
    text(slide, "依据：3D 点投影共视关系赋透明度——静态多图共视累积，运动不可累积。",
         62, 458, 516, 15, 9, "C9CCCE")
    card(slide, 615, 126, 300, 186)
    text(slide, "同族已发表做法", 633, 138, 264, 16, 11, "63A7D4", True)
    text(slide, "DeSplat（CVPR 2025）：逐视图干扰物高斯集，新视角只渲静态集\nWildGaussians（ECCV 2024）：瞬态预测器压低动态高斯 α\nSpotLessSplats / DeGauss / HybridGS：动静两组分解\n【待核实】所见演示与哪一家的具体对应",
         633, 162, 268, 138, 9, "E7E8E9")
    card(slide, 615, 326, 300, 168)
    text(slide, "对 SA 三图的借鉴与边界", 633, 338, 264, 16, 11, "63A7D4", True)
    text(slide, "人物是主体不是干扰，虚影化即失败 → 只可用于 scene_gs 背景层\nN=3 视角少，微动人物仍被三图共视，分不开\n82 帧密弧下人物被多数帧共视，同样失效\n人物层仍走运动分区 + 固定表情 + 时序建模",
         633, 362, 268, 120, 9, "E7E8E9")

    # Insert as a block before the existing monkey page (old P42, index 41).
    for slide_id in new_ids:
        prs.slides._sldIdLst.remove(slide_id)
    for offset, slide_id in enumerate(new_ids):
        prs.slides._sldIdLst.insert(41 + offset, slide_id)
    assert len(prs.slides) == 54
    for page, slide in enumerate(prs.slides, 1):
        for shape in slide.shapes:
            if shape.shape_type == MSO_SHAPE_TYPE.MEDIA or not shape.has_text_frame:
                continue
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    if re.fullmatch(r"\d{2} / (?:12|18|24|42|44|46|51|52|54)", run.text.strip()):
                        run.text = f"{page:02d} / 54"
        if 1 < page < 54:
            footer = f"{page:02d} / 54"
            if not any(s.has_text_frame and s.text.strip() == footer for s in slide.shapes):
                text(slide, footer, 884, 513, 50, 15, 10.5, "C9CCCE", align=PP_ALIGN.RIGHT)
    if os.environ.get("RESTORE_LEGACY_MEDIA", "1") == "1":
        legacy = [
            (9, "human", "rgb_depth_pcd_comparison.mp4", "human_rgb_depth_pcd_comparison_poster.jpg"),
            (25, "router", "rgb_depth_pcd_comparison.mp4", "router_rgb_depth_pcd_comparison_poster.jpg"),
            (49, "video_7ef19637", "rgb_depth_comparison.mp4", "video_7ef19637_rgb_depth_poster.png"),
            (50, "video_a964d156", "rgb_depth_comparison.mp4", "video_a964d156_rgb_depth_poster.png"),
        ]
        for page, group, filename, poster_name in legacy:
            slide = prs.slides[page - 1]
            shapes = [shape for shape in slide.shapes if shape.shape_type == MSO_SHAPE_TYPE.MEDIA]
            assert len(shapes) == 1, (page, len(shapes))
            left, top, width, height = shapes[0].left, shapes[0].top, shapes[0].width, shapes[0].height
            for shape in shapes:
                shape._element.getparent().remove(shape._element)
            for rel in list(slide.part.rels.values()):
                if rel.reltype in (RT.VIDEO, RT.MEDIA):
                    slide.part.drop_rel(rel.rId)
            for node in list(slide._element.findall(".//{http://schemas.openxmlformats.org/presentationml/2006/main}video")):
                node.getparent().remove(node)
            poster = assets / poster_name
            assert poster.is_file(), poster
            slide.shapes.add_movie(str(results / group / filename), left, top, width, height,
                                   poster_frame_image=str(poster), mime_type="video/mp4")
    prs.save(str(output))
    with zipfile.ZipFile(output) as package:
        seen, items = set(), []
        for item in package.infolist():
            if item.filename not in seen:
                seen.add(item.filename)
                items.append((item, package.read(item.filename)))
    with zipfile.ZipFile(output, "w") as package:
        for item, data in items:
            package.writestr(item, data)
    write_json(results / "human_sequence_82/ppt_build_audit.json", {
        "input": str(source), "output": str(output), "old_pages": 47, "new_pages": [42, 43, 44, 45, 46, 47, 48],
        "slides": 54,
        "unresolved_media": {"page": 41, "action": "Retained original screenshot as a static image; original malformed package preserved separately",
                             "note": "Original CloudCompare recording unavailable; no replacement fabricated."},
        "notes": "Preserve the pre-existing CloudCompare page; its unavailable original recording is not replaced with a new result."})
    print(json.dumps({"pptx": str(output), "slides": 54, "new_pages": [42, 43, 44, 45, 46, 47, 48]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
