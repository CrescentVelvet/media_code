#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12_register_known_camera_model.py —— 让官方 `train.py` 能取到已知相机薄壳类。

## 为什么需要它（这是本实验最后一个实现障碍）

官方 `src/commands/train.py::load_model` 取模型类的方式是**字符串**：

```python
module_path, class_name = config.model.class_name.rsplit(".", 1)
ModelClass = importlib.import_module(module_path).__dict__[class_name]
```

而 `finesplat/11_known_camera_two_expert.py` 的 `KnownCameraTwoExpert` 是
`_make_class(repo)` **函数内部动态生成**的类 —— 它不在任何模块的 `__dict__` 里，
`class_name` **无法指向它**。

11 号不能用静态 `class KnownCameraTwoExpert(TwoExpertModel)` 的原因（该文件已写明）：
官方 `TwoExpertModel.__init__` 第一句是零参 `super().__init__()`，依赖 `__class__`
单元；静态子类在 import 期才拿到父类时，零参 super 会抛
`obj must be an instance or subtype of type`。

**本模块的解法：把动态生成的类「注册」进一个真实模块的 `__dict__`。**
`class_name` 写 `src.commands.exp448_entry.KnownCameraTwoExpert`，官方
`importlib.import_module("src.commands.exp448_entry")` 就能取到。

**为什么注册到 `src.commands.exp448_entry` 而不是别的路径**：
`src/commands/` 目录里官方只有 `train.py` 与 `inference.py`，
**没有 `__init__.py`**（实测 2Xplat 仓树），但 `python -m src.commands.train`
能跑 ⇒ Python 3.3+ 的 namespace package 生效，`import src.commands.xxx` 同样可用。

## 与官方仓的关系：不改一行

本文件**放在 media_code 仓**，运行时由 `exp448_train.py` 用
`importlib` 装进 `sys.modules["src.commands.exp448_entry"]`，**不往 2Xplat 仓里写文件**
（遵守「官方仓一行不改」与黄区「不主动写机器」的约束）。

## ⚠️ 必须先 import 本模块，`class_name` 才有意义

单跑官方 `python -m src.commands.train --config <yaml>` 会
`ModuleNotFoundError: No module named 'src.commands.exp448_entry'`。
**必须**通过 `exp448_train.py` 启动（它先装好本模块，再转调官方 `main()`）。

## 用法

    # 自检（打印注册结果，不训练）
    python 12_register_known_camera_model.py --repo /path/2Xplat

    # 在 exp448_train.py 里
    import register_helper  # 本文件
    register_helper.register("/path/2Xplat")   # 之后 class_name 即可指向薄壳类
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import types

# 注册目标：官方 importlib.import_module 要能按这个名字找到模块
ENTRY_MODULE = "src.commands.exp448_entry"
ENTRY_CLASS = "KnownCameraTwoExpert"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_KC_PATH = os.path.join(_THIS_DIR, "11_known_camera_two_expert.py")


def _load_kc():
    """按路径加载 11 号（文件名数字开头，不能用 import 语句）。"""
    if not os.path.isfile(_KC_PATH):
        raise FileNotFoundError(f"缺 {_KC_PATH}（11 号薄壳必须与本文件同目录）")
    spec = importlib.util.spec_from_file_location("_kc_known_camera", _KC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def register(repo: str, verbose: bool = True) -> str:
    """把薄壳类注册成 `src.commands.exp448_entry.KnownCameraTwoExpert`。

    Args:
        repo: 2Xplat 仓根（作为 cwd 与 import 根）。
        verbose: 打印注册结果。

    Returns:
        可直接写进 `model.class_name` 的字符串。
    """
    repo = os.path.abspath(repo)
    if not os.path.isfile(os.path.join(repo, "src", "model", "model.py")):
        raise FileNotFoundError(f"{repo} 不像 2Xplat 仓（缺 src/model/model.py）")

    # 11 号的 `_import_two_expert` 靠 sys.path + cwd 找官方模块，
    # 这里先把 repo 放进 sys.path（官方 train.py 本来也是从仓根跑的）。
    if repo not in sys.path:
        sys.path.insert(0, repo)

    kc = _load_kc()
    ModelClass = kc._make_class(repo)

    # 造一个真实模块对象并塞进 sys.modules，使 importlib.import_module 命中
    mod = types.ModuleType(ENTRY_MODULE)
    mod.KnownCameraTwoExpert = ModelClass
    mod.__file__ = os.path.abspath(__file__)      # 让 traceback 指向本文件而非 "<frozen>"
    mod.__doc__ = "由 finesplat/12_register_known_camera_model.py 动态注册（不含源码文件）"
    sys.modules[ENTRY_MODULE] = mod

    dotted = f"{ENTRY_MODULE}.{ENTRY_CLASS}"
    if verbose:
        print(f"✅ 已注册 {dotted}")
        print(f"   来源: {os.path.abspath(_KC_PATH)} → _make_class({repo})")
        print(f"   基类: {ModelClass.__mro__[1].__module__}.{ModelClass.__mro__[1].__name__}")
        print(f"   class_name 请写: {dotted}")
    return dotted


def verify_registered(repo: str) -> int:
    """注册后自检：模拟官方取类路径，确认真能取到、且 DA3 已排除。"""
    dotted = register(repo, verbose=False)
    module_path, class_name = dotted.rsplit(".", 1)
    try:
        ModelClass = importlib.import_module(module_path).__dict__[class_name]
    except Exception as e:
        print(f"❌ 官方取类路径失败: {type(e).__name__}: {e}")
        return 1
    print(f"✅ importlib.import_module('{module_path}').__dict__['{class_name}'] 取到 {ModelClass}")

    # 确认它确实覆盖了 _build_geometry_modules（不是官方原版）
    import inspect
    src = inspect.getsource(ModelClass._build_geometry_modules)
    if "pose_regressor = None" not in src:
        print("❌ 取到的类没有覆盖 _build_geometry_modules —— DA3 仍会被构造")
        return 1
    print("✅ 薄壳已覆盖 _build_geometry_modules（DA3 不会被构造）")

    # 确认 forward 也被覆盖（不调 predict_cameras）
    src_f = inspect.getsource(ModelClass.forward)
    if "predict_cameras" in src_f:
        print("❌ forward 里仍出现 predict_cameras —— 位姿仍由 DA3 预测")
        return 1
    print("✅ forward 不调 predict_cameras（GT 相机直达 raymap/高斯/渲染）")
    print(f"🎉 注册自检通过，class_name = {dotted}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="注册已知相机薄壳类")
    ap.add_argument("--repo", required=True, help="2Xplat 仓根")
    args = ap.parse_args()
    return verify_registered(args.repo)


if __name__ == "__main__":
    sys.exit(main())
