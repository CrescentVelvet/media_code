# -*- coding: utf-8 -*-
"""test_stage1c_conversion.py —— 2Xplat 1-c 补丁与 FineSplat 官方实现对拍。

不实例化任何模型：从两侧源文件提取 _compute_offset_rays / _expand_gaussian_head
方法源码（test_mvp_offset_conversion 的同一套路），注入取值 = 官方 stage1 配置的
FakeSelf，对同一批随机输入逐元素比对：

1. _compute_offset_rays：rays through sub-cell centers（offset 解码几何，FineSplat
   stage1.py:505 逐行移植的官方口径）。
2. _expand_gaussian_head：1-a -> 1-b/1-c 头部转换（与 mvp_offset 同一逻辑，此处验证
   2Xplat 补丁内嵌副本无漂移）。

用法（WSL/服务器，任一含 torch+einops 的 env）：
  python finesplat/test_stage1c_conversion.py \
      --finesplat-stage1 /mnt/c/code/FineSplat/src/model/stage1.py \
      --xplat-model /mnt/c/code/2Xplat/src/model/model.py
退出码 0 = 逐元素一致。
"""
import argparse
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mvp_offset_conversion import (  # noqa: E402
    extract_method_source, build_method, FakeSelf, make_state_dict, compare, KEY)


class FakeSelf1C(FakeSelf):
    """1-c 口径 FakeSelf：额外需要 gaussian_stride（_compute_offset_rays 用）。"""

    def __init__(self):
        super().__init__()
        self.gaussian_stride = 2  # patch_size 4 // gaussian_side 2


def check_offset_rays(finesplat_stage1, xplat_model):
    official = build_method(extract_method_source(finesplat_stage1, "_compute_offset_rays"),
                            "_compute_offset_rays")
    ours = build_method(extract_method_source(xplat_model, "_compute_offset_rays"),
                        "_compute_offset_rays")
    g = torch.Generator().manual_seed(42)
    b, v, h, w = 2, 3, 224, 224
    stride = 2
    gh, gw = h // stride, w // stride
    fxfycxcy = torch.tensor([105.0, 105.0, 111.5, 111.5]).repeat(b, v, 1)
    fxfycxcy = fxfycxcy + torch.randn(b, v, 4, generator=g) * 3.0
    # 随机合法 c2w（旋转 + 平移）
    A = torch.randn(b, v, 3, 3, generator=g)
    R, _ = torch.linalg.qr(A.reshape(b * v, 3, 3))
    R = R.reshape(b, v, 3, 3)
    t = torch.randn(b, v, 3, generator=g) * 5.0
    c2w = torch.eye(4).repeat(b, v, 1, 1)
    c2w[:, :, :3, :3] = R
    c2w[:, :, :3, 3] = t
    image_offset = torch.randn(b, v * gh * gw, 2, generator=g)

    ro_off, rd_off = official(FakeSelf1C(), fxfycxcy, c2w, h, w, image_offset.clone())
    ro_ours, rd_ours = ours(FakeSelf1C(), fxfycxcy, c2w, h, w, image_offset.clone())
    for name, a, bb in (("ray_o", ro_off, ro_ours), ("ray_d", rd_off, rd_ours)):
        diff = (a - bb).abs().max().item()
        assert diff == 0.0, f"_compute_offset_rays {name}: max abs diff {diff}"
        assert torch.isfinite(bb).all(), f"_compute_offset_rays {name}: 非有限值"
    print(f"✅ _compute_offset_rays: ray_o/ray_d 逐元素一致 (B={b},V={v},gh*gw={gh*gw})")


def check_expand_head(finesplat_stage1, xplat_model):
    official = build_method(extract_method_source(finesplat_stage1, "_expand_gaussian_head"),
                            "_expand_gaussian_head")
    ours = build_method(extract_method_source(xplat_model, "_expand_gaussian_head"),
                        "_expand_gaussian_head")
    cases = [
        (224, False, "1-a SH0 xyz 布局（核心转换路径）"),
        (92, True, "已转换标记 ckpt（直通路径）"),
        (92, False, "无标记 SH1 23 维（k=1 转换）"),
    ]
    for i, (rows, marked, desc) in enumerate(cases):
        sd = make_state_dict(rows, marked, seed=200 + i)
        out_off = official(FakeSelf1C(), dict(sd))
        out_ours = ours(FakeSelf1C(), dict(sd))
        compare(out_off, out_ours, tol=0.0)
        print(f"✅ _expand_gaussian_head case {i+1} ({desc}): 逐元素一致")
    # 非法输入应一致抛 ValueError
    for bad_rows in (100,):
        raised = []
        for fn in (official, ours):
            try:
                fn(FakeSelf1C(), make_state_dict(bad_rows, False, seed=7))
                raised.append(False)
            except ValueError:
                raised.append(True)
        assert raised == [True, True], f"rows={bad_rows} 异常行为不一致: {raised}"
        print(f"✅ _expand_gaussian_head 非法 rows={bad_rows}: 两侧均 ValueError")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finesplat-stage1", default=r"C:\code\FineSplat\src\model\stage1.py")
    ap.add_argument("--xplat-model", default=r"C:\code\2Xplat\src\model\model.py")
    args = ap.parse_args()
    print(f"official 源: {args.finesplat_stage1}\n补丁源: {args.xplat_model}")
    check_offset_rays(args.finesplat_stage1, args.xplat_model)
    check_expand_head(args.finesplat_stage1, args.xplat_model)
    print("\n🎉 全部对拍通过：2Xplat 1-c 补丁与 FineSplat 官方实现逐元素一致")


if __name__ == "__main__":
    main()
