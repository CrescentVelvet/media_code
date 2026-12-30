#!/usr/bin/env python3
"""151_prepare_twinsplat_b006_repo.py — 为归档权重 twinsplatB006 准备「独立 2Xplat 副本」（不改本仓 / 不改 C:/code/2Xplat）。

背景（2026-12-30）：
  TwinSplat-B006（gitcode SpatialImage/TwinSplat commit 98a60ca2，branch B006）相对 E8-1-A1 的 2Xplat
  只改了高斯解码后的前向（src/model/stage1.py::AppearanceBackbone.gaussians_from_raw）：
    1. rotation += [1,0,0,0]（在预测四元数上加 (1,0,0,0)，wxyz；gsplat 内部归一化）——patch 文本里写成 `=`，
       同事 2026-12-30 确认实际训练代码是 `+=`
    2. opacity = opacity / 0.28209479177387814（不再 + opacity_bias；与 Y00 抵消，使 sigmoid 输入=原始输出）
    3. feature = torch.tanh(feature) * 2（SH 系数限幅 ±2）
  另外他们 _expand_gaussian_head 加了「head shape 与目标一致即放行」：B006 的 ema 是 slim 版，
  没有 `_image_offset_version` 标记；我们 2Xplat 旧逻辑（image_offset and shape==…）会把 depth 行按 xyz 均值
  改写、offset 行清零 —— 静默损坏权重。
  我们的 2Xplat 对应代码在 src/model/model.py::AppearanceExpert.predict_gaussians / TwoExpertModel._expand_gaussian_head。

本脚本把 --src（默认 /mnt/c/code/2Xplat）复制到 --dst（默认
/mnt/d/output/results/hisilicon_bench/_twinsplat_b006/repo_2x），只在副本里打上述两处补丁并校验。
后续 43/72 重建、91 一致性、71 分布均通过 `REPO=<副本>` / `--repo <副本>` 使用它。

用法（WSL）：
  python finesplat/151_prepare_twinsplat_b006_repo.py
  python finesplat/151_prepare_twinsplat_b006_repo.py --force     # 删副本重来
"""
import argparse
import hashlib
import os
import shutil
import sys

DEFAULT_SRC = "/mnt/c/code/2Xplat"
DEFAULT_DST = "/mnt/d/output/results/hisilicon_bench/_twinsplat_b006/repo_2x"
MARK = "TwinSplat-B006"

OLD_FORWARD = '''            scale = (scale + self.scale_bias).clamp(max=self.scale_max)
            # Bias only the DC (sh0) component; higher-order terms are bias-free.
            if self.image_offset_layout:
                # Out-of-place: `opacity` is a torch.split view, and in-place writes
                # into it fail once tokens require grad (TTO); FineSplat stage1.py.
                dc_bias = torch.zeros_like(opacity)
                dc_bias[..., 0] = self.opacity_bias
                opacity = opacity + dc_bias
            else:
                opacity[..., 0] = opacity[..., 0] + self.opacity_bias
            feature = rearrange(feature, "b n (c d) -> b n d c", c=3).contiguous()
            opacity = rearrange(opacity, "b n (c d) -> b n d c", c=1).contiguous()
'''

NEW_FORWARD = '''            # === [TwinSplat-B006 98a60ca2] head forward changes (this isolated copy ONLY) ===
            # 1) rotation: ADD [1,0,0,0] to the predicted quaternion (wxyz); gsplat normalizes it.
            #    Colleague 2026-12-30 confirmed the training code is `rotation += rotation.new_tensor([1.0, 0.0, 0.0, 0.0])`
            #    (the patch file text showed `=` but the run used `+=`). Out-of-place here (same math).
            rotation = rotation + rotation.new_tensor([1.0, 0.0, 0.0, 0.0])
            scale = (scale + self.scale_bias).clamp(max=self.scale_max)
            # 2) no opacity_bias; divide by Y00 (0.28209479177387814) so the SH0 evaluation cancels
            #    it and sigmoid receives the raw decoder output.
            opacity = opacity / 0.28209479177387814
            # 3) SH feature bounded: tanh(feature) * 2
            feature = rearrange(feature, "b n (c d) -> b n d c", c=3).contiguous()
            feature = torch.tanh(feature) * 2
            opacity = rearrange(opacity, "b n (c d) -> b n d c", c=1).contiguous()
'''

OLD_HEAD = '''        image_offset = "_image_offset_version" in state_dict
        if image_offset and w.shape == self.gaussian_decoder[1].weight.shape:
            return state_dict
'''

NEW_HEAD = '''        image_offset = "_image_offset_version" in state_dict
        # [TwinSplat-B006 98a60ca2] shape already matches target layout -> pass through unchanged.
        # Slim checkpoints drop the `_image_offset_version` marker; without this early return the
        # MVP pixel-aligned conversion below would average xyz->depth and zero the image_offset rows.
        if w.shape == self.gaussian_decoder[1].weight.shape:
            return state_dict
'''

# 70_eval 的加载路径是直接 model.load_state_dict(sd, strict=False)，不走 _expand_gaussian_head；
# B006 ema 缺 `_image_offset_version`（仅布局标记，不是权重）会让 missing=1，触发 72 号旧 bug
# （len(int)）。在副本的 TwoExpertModel 里覆写 load_state_dict：形状已匹配时补回 marker。
ANCHOR_LSD = "    def _expand_gaussian_head(self, state_dict: dict) -> dict:"
NEW_LSD = '''    def load_state_dict(self, state_dict, strict=True, assign=False):
        # [TwinSplat-B006 98a60ca2] slim checkpoints drop the `_image_offset_version` marker (a layout
        # marker only). If the gaussian head already has this model's target shape, re-inject the
        # marker so strict=False reports missing=0; weights load unchanged. Equivalent to TwinSplat's
        # `_expand_gaussian_head` early return when w.shape == target shape.
        _key = "gaussian_decoder.1.weight"
        _w = state_dict.get(_key, None) if isinstance(state_dict, dict) else None
        if ("_image_offset_version" not in state_dict and _w is not None
                and hasattr(self, "_image_offset_version")
                and tuple(_w.shape) == tuple(self.gaussian_decoder[1].weight.shape)):
            state_dict = dict(state_dict)
            state_dict["_image_offset_version"] = self._image_offset_version.clone()
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _expand_gaussian_head(self, state_dict: dict) -> dict:'''


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def patch_file(path):
    s = open(path, encoding="utf-8").read()
    if MARK in s:
        if ("rotation = rotation + rotation.new_tensor([1.0, 0.0, 0.0, 0.0])" not in s
                or "[TwinSplat-B006 98a60ca2] shape already matches" not in s
                or "def load_state_dict(self, state_dict, strict=True, assign=False):" not in s):
            raise SystemExit(f"❌ {path} 含 B006 标记但内容不完整，请 --force 重建副本")
        return "already"
    n1 = s.count(OLD_FORWARD)
    n2 = s.count(OLD_HEAD)
    n3 = s.count(ANCHOR_LSD)
    if n1 != 1 or n2 != 1 or n3 != 1:
        raise SystemExit(f"❌ {path} 期望三处锚点各出现 1 次，实际 forward={n1} head={n2} lsd={n3}（源码变了？）")
    s = s.replace(OLD_FORWARD, NEW_FORWARD, 1).replace(OLD_HEAD, NEW_HEAD, 1).replace(ANCHOR_LSD, NEW_LSD, 1)
    open(path, "w", encoding="utf-8", newline="\n").write(s)
    return "patched"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--dst", default=DEFAULT_DST)
    ap.add_argument("--force", action="store_true", help="删除并重建副本")
    a = ap.parse_args()
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)
    if src == dst or dst.startswith(src + os.sep) or src.startswith(dst + os.sep):
        raise SystemExit("❌ --src 与 --dst 不能相同/互相包含（绝不能改原仓）")
    if not os.path.isdir(src):
        raise SystemExit(f"❌ 缺源仓 {src}")
    if a.force and os.path.isdir(dst):
        shutil.rmtree(dst)
    if not os.path.isdir(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "pretrained_weights"))
        print(f"📁 已复制独立副本：{src} → {dst}")
    mp = os.path.join(dst, "src/model/model.py")
    if not os.path.isfile(mp):
        raise SystemExit(f"❌ 副本缺 {mp}")
    st = patch_file(mp)
    print(f"🩹 model.py 补丁: {st}")
    s = open(mp, encoding="utf-8").read()
    for mark, why in (("[TwinSplat-B006 98a60ca2] head forward changes", "B006 forward 补丁"),
                      ("[TwinSplat-B006 98a60ca2] shape already matches", "slim ckpt 加载兼容补丁"),
                      ("[TwinSplat-B006 98a60ca2] slim checkpoints drop", "slim ckpt load_state_dict 覆写"),
                      ("[exp448-loadckpt]", "原 2Xplat loadckpt 补丁")):
        if mark not in s:
            raise SystemExit(f"❌ 副本 model.py 缺标记 {mark!r}（{why}）")
    dd = os.path.join(dst, "src/datasets/dynamic_dataset.py")
    if "10: (40," not in open(dd, encoding="utf-8").read():
        raise SystemExit("❌ 副本 dynamic_dataset.py 缺 10 视角窗口补丁")
    if os.path.abspath(src) == os.path.abspath(DEFAULT_SRC):
        print(f"🔒 原仓未动：{DEFAULT_SRC}/src/model/model.py sha256={sha(os.path.join(DEFAULT_SRC, 'src/model/model.py'))[:16]}…")
    print(f"✅ B006 独立副本就绪：{dst}（model.py sha256={sha(mp)[:16]}…）")


if __name__ == "__main__":
    main()