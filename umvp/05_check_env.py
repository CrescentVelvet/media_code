#!/usr/bin/env python3
"""检查 umvp env 是否满足 UMVP 推理/训练的前置条件。

检查项（每项失败都要能说清是哪一环）：
  1. torch 版本与 CUDA 运行时版本
  2. GPU 可见性与算力，是否在 gsplat 编译的 arch 列表内
  3. gsplat 是否来自官方 fork（1.5.3+hb）且带 sh_degree_opacity 参数
  4. sh_cuda 的 mvp_cuda 扩展能否 import 与调用
  5. 官方仓关键文件是否齐全、submodule 是否初始化

Env vars:
  UMVP_REPO   官方仓路径（默认 ~/repos/UMVP）
"""
import inspect
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
# model/umvp.py 首行就 `from sh_cuda.mvp_cuda import spherical_harmonics_opacity`，
# 而 sh_cuda 是官方仓里的源码目录包（不是 pip 包），必须把仓根放进 sys.path。
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

fails: list[str] = []


def check(name: str, fn):
    try:
        msg = fn()
        print(f"  ✅ {name}: {msg}")
    except Exception as e:  # noqa: BLE001 — 要把每种失败原因都打出来
        print(f"  ❌ {name}: {e}")
        fails.append(name)


def _torch():
    import torch
    arch = torch.cuda.get_arch_list()
    return f"{torch.__version__} / cuda {torch.version.cuda} / arch {arch}"


def _gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    cap = torch.cuda.get_device_capability(0)
    arch_tag = f"sm_{cap[0]}{cap[1]}"
    arch = torch.cuda.get_arch_list()
    if arch and arch_tag not in arch:
        raise RuntimeError(f"GPU {arch_tag} 不在 torch 编译 arch 列表 {arch} 内")
    return f"{torch.cuda.get_device_name(0)} ({arch_tag}, {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB)"


def _gsplat():
    import gsplat
    from gsplat.rendering import rasterization
    ver = getattr(gsplat, "__version__", "?")
    params = set(inspect.signature(rasterization).parameters)
    # MVP / UMVP 都靠这个非官方参数做视角相关 opacity 球谐
    if "sh_degree_opacity" not in params:
        raise RuntimeError(f"gsplat {ver} 缺 sh_degree_opacity（不是官方 fork，装成 PyPI 版了）")
    if "hb" not in ver:
        raise RuntimeError(f"gsplat 版本 {ver} 不是 1.5.3+hb（官方 fork）")
    # 编译产物必须存在，否则 import 成功但一到 rasterization 就炸
    ext = Path(gsplat.__file__).parent / "csrc.so"
    if not ext.exists():
        raise RuntimeError(f"缺编译产物 {ext}（CUDA 扩展没编）")
    return f"{ver} @ {Path(gsplat.__file__).parent}"


def _mvp_cuda():
    import torch
    from sh_cuda.mvp_cuda import spherical_harmonics_opacity
    deg = 2
    K = (deg + 1) ** 2
    dirs = torch.randn(100, 3, device="cuda")
    # 形状契约见 sh_cuda/mvp_cuda/spherical_harmonics.py:18-26：
    # dirs=[..., 3]，coeffs=[..., K, 1]（K 在倒数第二维，最后一维必须是 1）
    coeff = torch.randn(100, K, 1, device="cuda")
    out = spherical_harmonics_opacity(deg, dirs, coeff)
    if tuple(out.shape) != (100, 1):
        raise RuntimeError(f"输出形状异常 {tuple(out.shape)}，期望 (100, 1)")
    return f"ok, out {tuple(out.shape)}"


def _files():
    need = [
        "inference.py", "train.py", "train_single.py", "train_stage3.py",
        "setup.py", "dataset.py", "metric_utils.py",
        "model/umvp.py", "data/dataset.py",
        "configs/inference.yaml",
        "rendering_cuda/setup.py",
        "sh_cuda/setup.py",
        "sh_cuda/csrc/third_party/glm/glm/glm.hpp",
    ]
    missing = [p for p in need if not (REPO / p).exists()]
    if missing:
        raise RuntimeError(f"缺 {missing}")
    return f"{len(need)} 个关键文件齐全 @ {REPO}"


def _avoid_conflict():
    """确认没有把 mvp/finesplat 的 gsplat 混进来（sys.path 污染会让 sh_degree_opacity 时有时无）。"""
    import gsplat
    path = str(Path(gsplat.__file__).parent.resolve())
    other = [p for p in ("MVP", "FineSplat", "repos/gsplat") if p in path]
    if other:
        raise RuntimeError(f"导入的是别的仓的 gsplat: {path}")
    return path


def main() -> int:
    print(f"🔍 自检 UMVP 环境（repo={REPO}）")
    check("torch", _torch)
    check("gpu", _gpu)
    check("gsplat", _gsplat)
    check("gsplat 来源隔离", _avoid_conflict)
    check("mvp_cuda (sh_cuda)", _mvp_cuda)
    check("官方仓文件", _files)
    if fails:
        print(f"\n❌ {len(fails)} 项未通过: {fails}")
        return 1
    print("\n🎉 环境就绪")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
