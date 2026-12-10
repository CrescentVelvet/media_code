# -*- coding: utf-8 -*-
"""test_mvp_offset_conversion.py —— mvp_offset 与 FineSplat 官方 _expand_gaussian_head 对拍。

不实例化任何模型：从两侧源文件提取 _expand_gaussian_head 方法源码，注入同一个
FakeSelf（属性取值 = 官方 stage1 配置：patch4 / gpp4 / SH1 / opacity0），分别 exec
后对同一批随机 1-a 格式 state_dict 做转换，逐元素比对。

用法（WSL/服务器，任一含 torch 的 env）：
  python finesplat/test_mvp_offset_conversion.py \
      --finesplat-stage1 /mnt/c/code/FineSplat/src/model/stage1.py
退出码 0 = 逐元素一致。
"""
import argparse
import ast
import re
import sys

import torch
from torch import nn

KEY = "gaussian_decoder.1.weight"


def extract_method_source(path, method_name):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and item.name == method_name:
                    seg = ast.get_source_segment(src, item)
                    if seg is not None:
                        return seg
    raise RuntimeError(f"{path} 里找不到方法 {method_name}")


class FakeSelf:
    """两侧方法用到的 self.* 属性。

    默认值 = 官方 stage1 配置（1-b 口径：patch4 / gpp4 / SH1 / opacity0）。
    448² 实验要 gpp64 / patch8，用 FakeSelf(gpp=64) 显式覆盖——**不能靠默认值**
    猜，否则 1472 行那组用例会算出 side_old=8 却拿 gpp=4 的 side 去比，
    静默走错分支还"通过"。
    """

    def __init__(self, gpp: int = 4, color_dim: int = 12, opacity_dim: int = 1):
        self.color_dim = color_dim      # 3*(sh_degree+1)^2, sh_degree=1 → 12
        self.opacity_dim = opacity_dim  # (opacity_degree+1)^2, opacity_degree=0 → 1
        self.gaussians_per_patch = gpp
        self.gaussian_side = int(round(gpp ** 0.5))
        rows = gpp * (1 + 2 + self.color_dim + 3 + 4 + self.opacity_dim)
        # gaussian_decoder.1 = Linear(dim3=1024, rows)
        self.gaussian_decoder = nn.Sequential(
            nn.LayerNorm(1024, bias=False), nn.Linear(1024, rows, bias=False))
        self.registered_buffer = torch.tensor(1)

    @property
    def _image_offset_version(self):
        return self.registered_buffer


def build_method(src, method_name):
    """把缩进过的类方法源码 exec 成独立函数（缩进对齐 + 预置名字空间）。"""
    import textwrap
    from collections import OrderedDict
    from einops import rearrange
    src = textwrap.dedent(src)
    ns = {"torch": torch, "nn": nn, "rearrange": rearrange,
          "OrderedDict": OrderedDict}
    exec(src, ns)
    return ns[method_name]


def make_state_dict(rows, marked=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    sd = {KEY: torch.randn(rows, 1024, generator=g), "other.weight": torch.randn(8, generator=g)}
    if marked:
        sd["_image_offset_version"] = torch.tensor(1)
    return sd


def compare(a, b, tol=0.0):
    assert set(a.keys()) == set(b.keys()), f"键集合不同: {set(a) ^ set(b)}"
    for k in a:
        va, vb = a[k], b[k]
        assert va.shape == vb.shape, f"{k}: shape {va.shape} vs {vb.shape}"
        diff = (va - vb).abs().max().item()
        assert diff <= tol, f"{k}: max abs diff {diff} > {tol}"
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finesplat-stage1",
                    default=r"C:\code\FineSplat\src\model\stage1.py",
                    help="FineSplat stage1.py 路径")
    ap.add_argument("--ours", default=None,
                    help="我们的 mvp_offset.py（默认同目录）")
    args = ap.parse_args()
    ours_path = args.ours or re.sub(r"[^/\\]+$", "mvp_offset.py", __file__)

    official = build_method(extract_method_source(args.finesplat_stage1,
                                                  "_expand_gaussian_head"),
                            "_expand_gaussian_head")
    ours = build_method(extract_method_source(ours_path, "_expand_gaussian_head"),
                        "_expand_gaussian_head")
    print(f"official 源: {args.finesplat_stage1}\nours 源: {ours_path}")

    cases = [
        # (rows, marked, gpp, 说明)
        (224, False, 4, "1-a SH0 xyz 布局（16 高斯×14 维）——核心转换路径"),
        (92, True, 4, "已转换标记 ckpt（直通路径）"),
        (92, False, 4, "无标记 SH1 23 维（k=1 不池化但仍走 xyz->depth 转换）"),
        (224, True, 4, "有标记但 shape 不符（直通分支形状不匹配 -> 继续转换）"),
        # 448² 实验（gpp16+SH1 消融）：16×23 = 368，1024 下 k=4//4=1 是 no-op pooling
        (368, False, 16, "gpp16+SH1 消融臂（16×23=368，stride=1）"),
        # 448² 主实验：patch8/gpp64/SH1 → 64×23 = 1472，side_old=8=gaussian_side → k=1
        (1472, False, 64, "448² 主实验（gpp64×23=1472，k=1 逐像素原样保留）"),
    ]
    for i, (rows, marked, gpp, desc) in enumerate(cases):
        sd = make_state_dict(rows, marked, seed=100 + i)
        fs = FakeSelf(gpp=gpp)
        out_off = official(fs, dict(sd))
        out_ours = ours(FakeSelf(gpp=gpp), dict(sd))
        compare(out_off, out_ours, tol=0.0)
        print(f"✅ case {i+1} ({desc}): 逐元素一致, 输出行数 {out_off[KEY].shape[0]}")
        # 额外断言：转换后行数必须等于 gpp×(1+2+12+3+4+1)，即目标布局自洽
        want_rows = gpp * 23
        assert out_off[KEY].shape[0] == want_rows, \
            f"case {i+1} 输出 {out_off[KEY].shape[0]} 行，应为 {want_rows}"

    # 非法输入应一致抛 ValueError
    for bad_rows in (100, 66):
        raised = []
        for fn, name in ((official, "official"), (ours, "ours")):
            try:
                fn(FakeSelf(), make_state_dict(bad_rows, False, seed=7))
                raised.append(False)
            except ValueError:
                raised.append(True)
        assert raised == [True, True], f"rows={bad_rows} 异常行为不一致: {raised}"
        print(f"✅ 非法 rows={bad_rows}: 两侧均 ValueError")

    print("\n🎉 全部对拍通过：本侧 _expand_gaussian_head 与 FineSplat 官方实现逐元素一致")


if __name__ == "__main__":
    main()
