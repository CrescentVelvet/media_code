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
| `HISI_B200_TB` | ❌ | 默认 1 开启 tensorboard 桥（未装 tensorboard 自动降级跳过）；0 关闭 |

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
# 🔴 E6 深度监督入口（2026-12-17）：ENTRY=depth 时加载 12d 注册器
#   （DepthSupervisedTwoExpert 与 KC 共存同一 ENTRY_MODULE；E3/E5/E7 链路零影响）。
#   同一 env 也驱动 14/15 号 heredoc 的 class_name。
_ENTRY = os.environ.get("HISI_B200_ENTRY", "")
_REG_MAP = {
    "cascade": "12b_register_cascade_model.py",   # E5 级联
    "alpha_bg": "12c_register_alpha_bg_model.py",  # E7 随机背景+alpha loss
    "depth": "12d_register_depth_supervision_model.py",  # E6 GT 深度监督
    "a5": "147_register_a5_model.py",  # E6-2-A5 六源联合精修
    "a6": "156_register_a6_model.py",  # E6-2-A6 10+5 联合精修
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


def _install_tb_bridge(argv_rest: list) -> None:
    """安装 tensorboard 桥：monkey-patch train 模块的 log_to_console / log_to_wandb，
    在原函数之外叠加 SummaryWriter 写 event 文件（官方仓零改动）。

    背景：官方 logging 只有 console 文本 + wandb 两条路（training_utils.py:306/328）；
    黄区 wandb 是 offline 且上行被阻断（sync 不可行也不该试），训练期间没有
    本地可视化。tensorboard 读本地 event 文件不需要网络，是黄区正确补位。

    ⚠️ patch 点必须是 **train 模块自己的命名空间**：train.py:16 是
    `from src.utils.training_utils import log_to_console, log_to_wandb`（from-import），
    名字在 train 模块里已绑定原函数——patch training_utils 不会影响 train.py:186/188
    的调用点（from-import 的坑，patch 错位置**无报错静默无效**）。
    ✅ rank 安全：train.py:181 `if ddp_info.is_main_process` 保护，只 rank 0 调用。
    ✅ 频率忠实：官方节流在函数内部（training_utils.py:317/339），wrapper 外层
    每步都被调，必须复制同一节流条件，否则 event 文件按每步一点爆炸。

    tb 目录推导：从 argv 的 --config yaml 读 training.checkpoint_dir，取其同级
    `tb/`（checkpoint_dir=OUT_DIR/ckpt_formal → tb=OUT_DIR/tb）。解析失败或
    tensorboard 未安装时降级跳过（打印警告，绝不影响训练）。
    """
    if os.environ.get("HISI_B200_TB", "1") != "1":
        print("📊 HISI_B200_TB=0 —— tensorboard 桥关闭")
        return

    # ── tb 目录：--config yaml 的 checkpoint_dir 同级 tb/ ──
    cfg_path = None
    for i, a in enumerate(argv_rest):
        if a == "--config" and i + 1 < len(argv_rest):
            cfg_path = argv_rest[i + 1]
    if cfg_path is None:
        print("⚠️  argv 里找不到 --config —— tensorboard 桥跳过（不影响训练）")
        return
    try:
        from omegaconf import OmegaConf
        ckpt_dir = OmegaConf.load(cfg_path).training.checkpoint_dir
        tb_dir = os.path.join(os.path.dirname(ckpt_dir), "tb")
    except Exception as e:
        print(f"⚠️  解析 {cfg_path} 的 checkpoint_dir 失败（{e}）—— tb 桥跳过")
        return

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("⚠️  训练 env 未装 tensorboard —— tb 桥跳过（不影响训练）")
        print("   → 装到**训练 env**：~/miniconda3/envs/<训练env>/bin/pip install tensorboard")
        return

    import src.commands.train as train_mod  # 触发顶层 from-import 绑定后再 patch
    orig_console = train_mod.log_to_console
    orig_wandb = train_mod.log_to_wandb
    writer = SummaryWriter(log_dir=tb_dir, flush_secs=30)
    print(f"📊 tensorboard 桥已装 → {tb_dir}")
    print(f"   查看：tensorboard --logdir {tb_dir} --port 6006")

    def console_wrapper(epoch, cur_step, param_step, iter_time, lr,
                        loss_dict, print_every, start_step):
        orig_console(epoch, cur_step, param_step, iter_time, lr,
                     loss_dict, print_every, start_step)
        # 复制官方节流（training_utils.py:317）：打印当且仅当
        # cur_step % print_every == 0 或 cur_step < start_step+100
        if cur_step % print_every != 0 and cur_step >= start_step + 100:
            return
        writer.add_scalar("train/lr", lr, cur_step)
        writer.add_scalar("train/iter_time", iter_time, cur_step)
        writer.add_scalar("train/param_update_step", param_step, cur_step)
        for k, v in loss_dict.items():
            writer.add_scalar("train/" + k, v, cur_step)

    def wandb_wrapper(cur_step, param_step, iter_time, lr, grad_norm,
                      loss_dict, wandb_log_every, start_step):
        orig_wandb(cur_step, param_step, iter_time, lr, grad_norm,
                   loss_dict, wandb_log_every, start_step)
        # 复制官方节流（training_utils.py:339，start_step+200）
        if cur_step % wandb_log_every != 0 and cur_step >= start_step + 200:
            return
        writer.add_scalar("train/grad_norm", grad_norm, cur_step)

    train_mod.log_to_console = console_wrapper
    train_mod.log_to_wandb = wandb_wrapper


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

    # ── 3.5 tensorboard 桥（官方 logging 之外叠加本地 event 文件；失败自动降级）──
    _install_tb_bridge(rest)

    # ── 4. 转调官方 main()，argv 去掉本文件私有参数 ──
    sys.argv = [sys.argv[0]] + rest
    print(f"🚀 转调官方 src.commands.train.main()  argv={sys.argv[1:]}")
    print("─" * 60)
    from src.commands.train import main as official_main
    official_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
