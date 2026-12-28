#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A5 隔离仓补丁：只修改作业复制的 2Xplat 副本，幂等写入 target-depth 与 step hook。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

MARK = "[exp448-a5-target-depth]"
HOOK_MARK = "[exp448-a5-step-hook]"


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"❌ A5 patch {label}: 期望唯一锚点，实际 {n} 次")
    return text.replace(old, new, 1)


def _patch_train(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    if MARK not in s:
        old = '''    for _k in ("input_depth", "input_depth_valid", "input_depth_scale_f"):
        if _k in tensors:
            input_dict[_k[len("input_"):]] = tensors[_k]
    return input_dict, target_dict
'''
        new = '''    for _k in ("input_depth", "input_depth_valid", "input_depth_scale_f"):
        if _k in tensors:
            input_dict[_k[len("input_"):]] = tensors[_k]
    # [exp448-a5-target-depth] Pass visible target GT to the A5 wrapper.
    for _k in ("target_depth", "target_depth_valid"):
        if _k in tensors:
            target_dict[_k[len("target_"):]] = tensors[_k]
    return input_dict, target_dict
'''
        s = _replace_once(s, old, new, "train.depth")
    if HOOK_MARK not in s:
        old2 = "            model_output = forward_step(model, input_dict, target_dict, amp_context)\n"
        new2 = ("            # [exp448-a5-step-hook] A5 ramp step hook; ignored by other models.\n"
                "            if hasattr(model.module, \"set_training_step\"):\n"
                "                model.module.set_training_step(cur_step + 1)\n" + old2)
        s = _replace_once(s, old2, new2, "train.step_hook")
    path.write_text(s, encoding="utf-8", newline="\n")


def _patch_dataset(path: Path) -> None:
    s = path.read_text(encoding="utf-8")
    if MARK not in s:
        if '"target_depth": target_depth_m' in s:
            # 兼容历史标准补丁：代码已加但缺统一标记，只补标记供作业幂等检查。
            anchor = "            _depth_extra = {\n"
            s = _replace_once(s, anchor,
                              "            # [exp448-a5-target-depth] Target GT for visible geometry.\n" + anchor,
                              "dataset.marker")
            path.write_text(s, encoding="utf-8", newline="\n")
            return
        old = '''            _depth_extra = {
                "input_depth": input_depth_m * _sf,
                "input_depth_valid": input_depth_valid,
                "input_depth_scale_f": torch.full((input_depth_m.shape[0],), float(_sf)),
            }
'''
        new = '''            target_depth_m, target_depth_valid = self._load_depth_stack(
                [frames[i] for i in target_frame_idx], image_base_dir, target_h, target_w
            )
            _depth_extra = {
                "input_depth": input_depth_m * _sf,
                "input_depth_valid": input_depth_valid,
                "input_depth_scale_f": torch.full((input_depth_m.shape[0],), float(_sf)),
                # [exp448-a5-target-depth] Target views share scene normalization.
                "target_depth": target_depth_m * _sf,
                "target_depth_valid": target_depth_valid,
            }
'''
        s = _replace_once(s, old, new, "dataset.target_depth")
        path.write_text(s, encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    tr = repo / "src" / "commands" / "train.py"
    ds = repo / "src" / "datasets" / "dynamic_dataset.py"
    for p in (tr, ds):
        if not p.is_file():
            raise SystemExit(f"❌ 缺 {p}")
    _patch_train(tr)
    _patch_dataset(ds)
    for p in (tr, ds):
        txt = p.read_text(encoding="utf-8")
        need = HOOK_MARK if p == tr else MARK
        if need not in txt:
            raise SystemExit(f"❌ 补丁后缺标记: {p} ({need})")
    print(f"✅ [A5] 隔离仓补丁完成: {repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
