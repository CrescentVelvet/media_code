#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""13_exp448_train.py —— 448²/p8/gpp64/10v 自重建的**训练入口**（薄壳，官方 train.py 一行不改）。

## 为什么需要自己的入口

官方入口是 `torchrun -m src.commands.train --config <yaml>`，它做两件本实验必须改的事：

| 官方行为 | 本实验需要 | 落点 |
|---|---|---|
| `load_model` 用 `class_name` 字符串取类 | 取 **11 号动态生成的薄壳类**（不在任何 `__dict__` 里） | `12_register_known_camera_model.py` 注册成 `src.commands.exp448_entry.KnownCameraTwoExpert` |
| `init_wandb_and_backup` 断言 `api_keys.yaml` 存在且 `wandb` 非空，然后 `wandb.init()` | 黄区上行被阻断，必须 **offline** | 本文件启动前设 `WANDB_MODE=offline` |

所以本文件只做「**启动前的环境准备 + 注册薄壳 + 转调官方 `main()`**」，
训练循环、优化器、EMA、checkpoint 全部走官方实现。

## ⚠️ 启动方式（不能直接 `-m src.commands.train`）

```bash
cd <2Xplat 仓根>                       # 官方 init_wandb_and_backup 的 cwd 假设
TORCH_CUDA_ARCH_LIST=10.0 \
HISI_B200_EXP448_REPO=<2Xplat 仓根> \
torchrun --nproc_per_node 2 \\
    <media_code>/finesplat/13_exp448_train.py \\
    --config <yaml>  [key=value ...]
```

直接跑官方 `-m src.commands.train` 会 `ModuleNotFoundError: src.commands.exp448_entry`。

## 三个必须在本文件里做的前置（否则报错点离真因很远）

1. **`WANDB_MODE=offline`**：官方 `init_wandb_and_backup` 会 `wandb.init()`，
   默认 online → 黄区上行被阻断 → 挂住或失败。offline 只写本地 `wandb/` 目录。
   ⚠️ 不能改成「跳过 wandb」：官方 `init_wandb_and_backup` 还会**备份源码 + dump config**，
   那些是有用的归档；且 `log_to_wandb` 每 `wandb_log_every` 步都会 `wandb.log`，
   没有 `wandb.init` 会直接抛错。

2. **`api_keys.yaml` 必须存在且 `wandb:` 非空**：官方有两条 assert。
   离线模式不需要真 key，但**断言只看「非 None」**，写占位即可。

3. **注册薄壳类**：见 `12_register_known_camera_model.py`。

## 环境变量

| 变量 | 必须 | 含义 |
|---|---|---|
| `HISI_B200_EXP448_REPO` | ✅ | 2Xplat 仓根（注册薄壳时要 import 官方模块） |
| `HISI_B200_EXP448_API_KEYS` | ❌ | `api_keys.yaml` 落点；缺省用 `<repo>/src/configs/api_keys.yaml` |

## 与 10/11/12/13 号（yellow_hisi_b200）的关系

本文件是**算法侧通用入口**（换台机器也能跑），黄区只提供薄壳 `14_*`/`15_*` 传路径变量。
不要把黄区路径写进本文件。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# 🔴 E5 级联入口开关（2026-12-15）：HISI_B200_ENTRY=cascade 时加载 12b 注册器
#   （内部已调 12 号 register——KC 与 CascadeTwoExpert 共存于同一 ENTRY_MODULE）。
#   无 env 时行为与历史完全一致（只注册 12 号 KC），E3/E4 链路零影响。
#   同一 env 也驱动 15 号 heredoc 的 class_name（见 15_formal_85k.sh）。
# 🔴 E7 随机背景入口（2026-12-16）：ENTRY=alpha_bg 时加载 12c 注册器
#   （AlphaBgTwoExpert 与 KC 共存同一 ENTRY_MODULE；E3/E5 链路零影响）。
#   同一 env 也驱动 14b/15b heredoc 的 class_name（见 yellow_hisi_b200/14b、15b）。
_ENTRY = os.environ.get("HISI_B200_ENTRY", "")
_REG_MAP = {
    "cascade": "12b_register_cascade_model.py",   # E5 级联
    "alpha_bg": "12c_register_alpha_bg_model.py",  # E7 随机背景+alpha loss
}
_REG_PATH = os.path.join(
    _THIS_DIR, _REG_MAP.get(_ENTRY, "12_register_known_camera_model.py"))


def _load_reg():
    if not os.path.isfile(_REG_PATH):
        raise FileNotFoundError(f"缺 {_REG_PATH}（注册器必须与本文件同目录）")
    spec = importlib.util.spec_from_file_location("_exp448_reg", _REG_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_api_keys(repo: str) -> str:
    """确保 `api_keys.yaml` 存在且 `wandb:` 非空（官方两条 assert 的要求）。

    离线模式下不需要真 key，但官方 `init_wandb_and_backup` 只检查
    `os.path.exists(...)` 与 `api_keys.wandb is not None`。
    """
    path = os.environ.get(
        "HISI_B200_EXP448_API_KEYS",
        os.path.join(repo, "src", "configs", "api_keys.yaml"),
    )
    if os.path.isfile(path):
        print(f"✅ api_keys.yaml 已存在: {path}")
        return path

    parent = os.path.dirname(path)
    if not os.path.isdir(parent):
        print(f"⚠️  {parent} 不存在，改写到 {repo}/api_keys.yaml")
        path = os.path.join(repo, "api_keys.yaml")

    # ⚠️ 这里**只**在文件不存在时创建占位，绝不覆盖已有文件（可能含真 key）。
    content = (
        "# 由 finesplat/13_exp448_train.py 自动创建的占位（离线 wandb 用）。\n"
        "# 官方 init_wandb_and_backup 只断言 `wandb` 非 None，不校验真伪。\n"
        "# 黄区上行被阻断，WANDB_MODE=offline，这个值不会被用于联网鉴权。\n"
        "wandb: offline-placeholder\n"
    )
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        print(f"✅ 已创建占位 api_keys.yaml: {path}")
    except OSError as e:
        print(f"❌ 写不了 {path}: {e}")
        print("   → 设 HISI_B200_EXP448_API_KEYS 指向一个可写路径")
        raise SystemExit(1)
    return path


def main() -> int:
    # ── 0. 参数（先解析，因为官方 init_config 会自己再解析一次 argv）──
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--repo", default=os.environ.get("HISI_B200_EXP448_REPO", ""))
    ap.add_argument("--api-keys", default="")
    ap.add_argument("--skip-register", action="store_true",
                    help="只做环境准备不训练（调试用）")
    known, rest = ap.parse_known_args()

    repo = known.repo or os.getcwd()
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        print(f"❌ {repo} 不像 2Xplat 仓（缺 src/model/model.py）")
        print("   → 设 HISI_B200_EXP448_REPO 或 --repo，或 cd 到仓根再跑")
        return 1
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)
    print(f"📁 2Xplat 仓根: {repo}")
    print(f"   cwd 已切到仓根（官方 init_wandb_and_backup 按相对路径找 pretrained_weights/）")

    # ── 1. wandb 必须 offline（黄区上行被阻断）──
    os.environ.setdefault("WANDB_MODE", "offline")
    # 官方会 os.environ["WANDB_API_KEY"] = api_keys.wandb；offline 下不联网
    os.environ.setdefault("WANDB_SILENT", "true")
    print(f"🌐 WANDB_MODE={os.environ['WANDB_MODE']}（黄区上行阻断，禁止 online）")

    # ── 2. api_keys.yaml（官方两条 assert）──
    if known.api_keys:
        os.environ["HISI_B200_EXP448_API_KEYS"] = known.api_keys
    # 🔴 2026-12-11 审查指出、已用源码核实的坑：
    #    官方 init_utils.py:216-218 是 `assert os.path.exists(config.training.api_key_path)`，
    #    而 14/15 号把 api_key_path 写成 `""` → `os.path.exists("")` 恒为 False → 必失败。
    #    原实现只调 `_ensure_api_keys(repo)` 却**丢弃返回值**，配置里仍是空串。
    #    这里把实际路径写进 config（通过环境变量传给 14/15 号的 yaml 生成，
    #    同时打印出来便于核对）。
    _api_keys_path = _ensure_api_keys(repo)
    if not _api_keys_path or not os.path.isfile(_api_keys_path):
        print(f"❌ api_keys.yaml 路径无效: {_api_keys_path!r}")
        return 1
    os.environ["HISI_B200_EXP448_API_KEYS"] = _api_keys_path
    print(f"🔑 api_keys.yaml 就绪: {_api_keys_path}")
    print("   ⚠️ yaml 里的 api_key_path 必须指向它（见 14/15 号），否则官方 assert 失败")

    # ── 3. 注册薄壳类，让 class_name 能指向它 ──
    reg = _load_reg()
    dotted = reg.register(repo)
    print(f"🔗 class_name 必须是: {dotted}")
    print("   （yaml 里若不是这个值，官方 load_model 会取到官方原版 → DA3 复活）")

    if known.skip_register:
        print("⏭️  --skip-register：环境准备完成，不启动训练")
        return 0

    # ── 4. 转调官方 main()，argv 去掉本文件私有参数 ──
    sys.argv = [sys.argv[0]] + rest
    print(f"🚀 转调官方 src.commands.train.main()  argv={sys.argv[1:]}")
    print("─" * 60)
    from src.commands.train import main as official_main
    official_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
