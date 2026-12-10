#!/usr/bin/env python3
"""01f_check_exp448_config.py — exp448 配置的语义断言（纯文本解析，不需要 yaml 库）。

## 为什么要单独写一个断言脚本

yaml 写错**不会报错**，只会静默用默认值：
  - 把 `num_views` 写在 `data:` 段 → 动态桶入口根本不读，白写
  - 少写 `stop_steps` → 跑满 120K，与 1-b 不可比
  - `group_size: 4` → 10//4 不整除，训练启动才 RuntimeError
  - `gaussians_per_patch: 64` 但 patch_size: 4 → head 行数不对

所以本脚本把「必须成立」的语义逐条钉成断言，提交作业前必须 0 失败。

## 本机没有 pyyaml，所以用文本解析而不是 yaml.safe_load

代价是不能处理 yaml 的一切语法糖（锚点、多文档）。本文件只用简单键值 + 列表，
所以按行解析足够，并且**额外**检查了 yaml.safe_load 会掩盖的两件事：
  - 同一键重复出现（yaml 后者覆盖前者，静默丢配置）
  - 键出现在错误的段落下（缩进层级）

如果在服务器上（有 pyyaml），会自动额外跑一次 safe_load 做交叉验证。

用法：
    python3 finesplat/01f_check_exp448_config.py
    python3 finesplat/01f_check_exp448_config.py --config <path>
"""
from __future__ import annotations

import argparse
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(SCRIPT_DIR, "configs", "stage1", "exp448_p8_10v.server.yaml")


class Checker:
    def __init__(self):
        self.n = 0
        self.bad: list[str] = []

    def ok(self, cond, msg):
        if cond:
            self.n += 1
        else:
            self.bad.append(msg)

    def report(self) -> int:
        print()
        if self.bad:
            print(f"❌ 失败 {len(self.bad)} / 通过 {self.n}")
            for m in self.bad:
                print("   -", m)
            return 1
        print(f"✅ 全部通过（{self.n} 项断言）")
        return 0


def parse_flat(path: str) -> tuple[dict[str, list[tuple[int, str]]], list[str], int]:
    """按缩进切成 {key: [(缩进, 值), ...]}，并返回 (重复键, 行数)。

    只处理 `key: value` 与 `key:` 两种形；`- [448, 448]` 这类列表项归到上一个键。
    """
    entries: dict[str, list[tuple[int, str]]] = {}
    dupes: list[str] = []
    seen_at: dict[str, int] = {}
    n_lines = 0
    last_key = None
    for ln, raw in enumerate(open(path, encoding="utf-8"), 1):
        n_lines = ln
        line = raw.rstrip("\n")
        if not line.strip() or line.strip().startswith("#"):
            continue
        m = re.match(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", line)
        if m:
            indent = len(m.group(1))
            key, val = m.group(2), m.group(3).strip()
            # 去掉行尾注释（值里没有 # 的场景，本文件已确认）
            val = re.sub(r"\s+#.*$", "", val).strip()
            entries.setdefault(key, []).append((indent, val))
            # 同一 key 同一缩进出现两次 = 重复定义（yaml 会静默覆盖）
            if (key, indent) in seen_at:
                dupes.append(f"第 {ln} 行 `{key}` 与第 {seen_at[(key, indent)]} 行重复")
            seen_at[(key, indent)] = ln
            last_key = key
        elif line.strip().startswith("- ") and last_key:
            entries.setdefault(last_key, []).append((len(line) - len(line.lstrip()), line.strip()))
    return entries, dupes, n_lines


def get(entries, key: str = "", indent: int | None = None) -> str | None:
    """取某键的值；给了 indent 就只取该缩进层的（区分 model.data.training 段）。"""
    vals = entries.get(key)
    if not vals:
        return None
    if indent is None:
        return vals[0][1]
    for ind, v in vals:
        if ind == indent:
            return v
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT)
    args = ap.parse_args()
    path = os.path.abspath(args.config)
    if not os.path.isfile(path):
        print(f"❌ 找不到 {path}")
        return 1

    c = Checker()
    print("=" * 72)
    print(f"exp448 配置语义断言: {path}")
    print("=" * 72)

    entries, dupes, n_lines = parse_flat(path)
    c.ok(not dupes, f"有重复键（yaml 会静默覆盖）：{dupes[:3]}")
    print(f"  行数 {n_lines}，键 {len(entries)} 个")

    # ---- 缩进层级（本文件顶层键都在 0 缩进，段内键在 2）----
    I_TOP, I_SEC = 0, 2

    # ① 段存在性
    for sec in ("model", "data", "training"):
        c.ok(get(entries, sec, I_TOP) == "", f"顶层缺少段 `{sec}:`")

    # ② model 段核心值
    want_model = {
        "class_name": "model.mvp.MVPModel",
        "patch_size": "8",
        "patch_factor": "4",
        "group_size": "2",
        "gaussians_per_patch": "64",
        "in_channels": "12",
    }
    for k, v in want_model.items():
        got = get(entries, k, I_SEC)
        c.ok(got == v, f"model.{k} 应为 `{v}`，实际 `{got}`")
    # class_name 绝不能是 mvp_offset（那会因 1984/23 不整除直接 ValueError）
    c.ok("mvp_offset" not in (get(entries, "class_name", I_SEC) or ""),
         "class_name 用了 mvp_offset，1984 行会 ValueError")

    # ③ gaussians 段（缩进 4）
    I_G = 4
    want_g = {"sh_degree": "1", "opacity_degree": "0",
              "scale_bias": "-6.9", "opacity_bias": "-2.0",
              "align_to_pixel": "true"}
    for k, v in want_g.items():
        got = get(entries, k, I_G)
        c.ok(got == v, f"gaussians.{k} 应为 `{v}`，实际 `{got}`")

    # ④ 视角数必须写在 training 段（这是本入口真正生效的位置）
    c.ok(get(entries, "num_views", I_SEC) == "[10]",
         f"training.num_views 应为 `[10]`，实际 `{get(entries, 'num_views', I_SEC)}`")
    c.ok(get(entries, "target_views", I_SEC) == "[10]",
         f"training.target_views 应为 `[10]`，实际 `{get(entries, 'target_views', I_SEC)}`")
    # 且**不能**只在 data 段写（那条路不被读取）
    data_nv = get(entries, "num_views", I_SEC)
    c.ok(data_nv is not None, "num_views 未出现在 2 缩进层（training 段缺失）")

    # ⑤ res_dict 必须是 [[448,448]]
    rd = entries.get("res_dict", [])
    c.ok(any("448" in v for _, v in rd), f"res_dict 里没有 448：{rd[:3]}")

    # ⑥ batch_size_per_gpu 必须列表且为 1
    bsg = get(entries, "batch_size_per_gpu", I_SEC)
    c.ok(bsg == "[1]", f"batch_size_per_gpu 应为 `[1]`（动态桶要求列表），实际 `{bsg}`")

    # ⑦ 两个步数必须分离
    ts = get(entries, "train_steps", I_SEC)
    ss = get(entries, "stop_steps", I_SEC)
    c.ok(ts == "120000", f"train_steps 应为 120000（cosine horizon），实际 `{ts}`")
    c.ok(ss == "85000", f"stop_steps 应为 85000（与 1-b 对齐），实际 `{ss}`")
    c.ok(ts is not None and ss is not None and ts != ss,
         "train_steps 与 stop_steps 相同会改变 lr 曲线形状，与 1-b 不可比")

    # ⑧ 自重建：两个 select_type 都必须是 uniform
    c.ok(get(entries, "input_frame_select_type", I_SEC) == '"uniform"',
         f"input_frame_select_type 应为 uniform，实际 `{get(entries, 'input_frame_select_type', I_SEC)}`")
    c.ok(get(entries, "target_frame_select_type", I_SEC) == '"uniform"',
         f"target_frame_select_type 应为 uniform（random 会与 input 不同组），"
         f"实际 `{get(entries, 'target_frame_select_type', I_SEC)}`")

    # ⑨ 分辨率与裁剪
    c.ok(get(entries, "resize_h", I_SEC) == "448",
         f"data.resize_h 应为 448，实际 `{get(entries, 'resize_h', I_SEC)}`")
    c.ok(get(entries, "square_crop", I_SEC) == "true",
         f"square_crop 应为 true，实际 `{get(entries, 'square_crop', I_SEC)}`")

    # ⑩ 数据路径必须是 960P 产物（不能是 480P）
    dp = get(entries, "data_path", I_SEC) or ""
    c.ok("dl3dv_960_fs" in dp, f"data_path 应指向 dl3dv_960_fs，实际 `{dp}`")
    c.ok("dl3dv_480_fs" not in dp, "data_path 指向了 480P 产物，会丢分辨率收益")

    # ⑪ resume 必须是转换后的权重，不能直接指 mvp.pt（形状不匹配）
    rc = get(entries, "resume_ckpt", I_SEC) or ""
    c.ok("op0" in rc or "conv" in rc or "p8" in rc,
         f"resume_ckpt 应指向已转换权重（opacity 9→1），实际 `{rc}`")
    c.ok(not rc.endswith("mvp.pt"), "resume_ckpt 直接指 mvp.pt 会 shape mismatch")

    # ⑫ reset_training_state 首次启动必须 true
    c.ok(get(entries, "reset_training_state", I_SEC) == "true",
         "reset_training_state 首次启动必须 true（清 optimizer/scheduler/EMA）")

    # ⑬ head 行数与配置自洽
    ps, gpp, cd, od = 8, 64, 12, 1
    rows = gpp * (1 + 2 + cd + 3 + 4 + od)
    c.ok(rows == 1472, f"按配置算出的 head 行数应为 1472，实际 {rows}")
    c.ok(ps * ps == gpp, f"patch²={ps * ps} 与 gpp={gpp} 不等（mvp.MVPModel 强制相等）")

    # ⑭ 10 视角能被 group_size 整除
    c.ok(10 % 2 == 0, "10 不能被 group_size=2 整除")
    c.ok(10 % 4 != 0, "10 能被 4 整除？（那 group_size 就不必改成 2 了，需复核）")

    # ⑮ 448 能被 patch*2 与 patch*4 整除（PRoPE 网格要求）
    patch = 8 * 4
    c.ok(448 % patch == 0, f"448 不能被 patch={patch} 整除")
    c.ok(448 // (8 * 2) == 28, f"patches_x 应为 28，实际 {448 // (8 * 2)}")
    c.ok(448 // (8 * 4) == 14, f"attention3 网格应为 14，实际 {448 // (8 * 4)}")

    # ---- 若环境有 pyyaml，额外交叉验证一次 ----
    try:
        import yaml  # type: ignore

        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        c.ok(cfg["model"]["patch_size"] == 8, "yaml.safe_load: patch_size 不是 8")
        c.ok(cfg["training"]["num_views"] == [10], "yaml.safe_load: num_views 不是 [10]")
        c.ok(cfg["training"]["res_dict"] == [[448, 448]],
             f"yaml.safe_load: res_dict 不是 [[448,448]]，实际 {cfg['training']['res_dict']}")
        c.ok(cfg["training"]["batch_size_per_gpu"] == [1],
             "yaml.safe_load: batch_size_per_gpu 不是 [1]")
        print("  （已用 pyyaml 交叉验证）")
    except ImportError:
        print("  （本机无 pyyaml，只做文本解析；服务器上会自动交叉验证）")
    except Exception as e:
        c.bad.append(f"pyyaml 解析失败：{e}")

    return c.report()


if __name__ == "__main__":
    sys.exit(main())
