#!/usr/bin/env bash
# 环境自检：跑 heisi_bench 任何渲染前先执行这一条。
#
# 存在理由：2026-12-12 因把 CUDA_HOME 指到 finesplat（缺 include/cuda_runtime_api.h）
# 导致 gsplat JIT 失败，报错却被包装成 `ImportError: cannot import name 'csrc'`，
# 排查花了很久。见 BENCHMARK_PLAYBOOK.md §5.1。
#
# 用法（Git Bash）：
#   MSYS_NO_PATHCONV=1 wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/hisilicon_bench/00b_check_env_wsl.sh
set -o pipefail

PY_VGGT="$HOME/miniconda3/envs/vggt_human/bin/python"
PY_FS="$HOME/miniconda3/envs/finesplat/bin/python"
FAIL=0

echo "🔍 [00b] 环境自检"

# ---- 1. gsplat JIT 的硬前提：CUDA 头文件
echo "── CUDA 头文件（gsplat JIT 必需）"
for e in vggt_human finesplat; do
    f="$HOME/miniconda3/envs/$e/include/cuda_runtime_api.h"
    if [ -f "$f" ]; then
        echo "   ✅ $e: 有 include/cuda_runtime_api.h（可作 CUDA_HOME）"
    else
        echo "   ⚠️  $e: 无 include/cuda_runtime_api.h（不可单独作 CUDA_HOME）"
    fi
done

# ---- 2. 光栅化依赖（PSNR 渲染用）
echo "── vggt_human（704 PSNR 渲染 / 出图）"
for m in torch gsplat numpy PIL; do
    if "$PY_VGGT" -c "import $m" 2>/dev/null; then
        echo "   ✅ $m"
    else
        echo "   ❌ $m 缺失"; FAIL=1
    fi
done
for m in imageio imageio_ffmpeg; do
    if "$PY_VGGT" -c "import $m" 2>/dev/null; then
        echo "   ✅ $m"
    else
        echo "   ⚠️  $m 缺失（只影响 26/37 视频链路，PSNR 不需要）"
    fi
done

# ---- 3. 视频链路（写 mp4 必须有 imageio + ffmpeg）
echo "── finesplat（视频链路的 python，要 imageio）"
for m in torch gsplat imageio; do
    if "$PY_FS" -c "import $m" 2>/dev/null; then
        echo "   ✅ $m"
    else
        echo "   ❌ $m 缺失"; FAIL=1
    fi
done
if "$PY_FS" -c "import imageio_ffmpeg; imageio_ffmpeg.get_ffmpeg_exe()" 2>/dev/null; then
    echo "   ✅ imageio_ffmpeg（ffmpeg 可执行）"
else
    echo "   ⚠️  imageio_ffmpeg 不可用：先 pip install imageio imageio-ffmpeg（别加 --no-deps）"
fi

# ---- 4. cuda 可见
if "$PY_VGGT" -c "import torch; assert torch.cuda.is_available(); print('   ✅ cuda', torch.cuda.get_device_name(0))" 2>/dev/null; then
    :
else
    echo "   ❌ torch 看不到 CUDA"; FAIL=1
fi

# ---- 5. 字体（出图用，WSL 无中文字体须借 /mnt/c）
if [ -f /mnt/c/Windows/Fonts/msyh.ttc ]; then
    echo "   ✅ 中文字体 /mnt/c/Windows/Fonts/msyh.ttc"
else
    echo "   ⚠️  找不到 /mnt/c/Windows/Fonts/msyh.ttc，出图会 fallback 到 DejaVu（中文变方块）"
fi

echo
if [ $FAIL -ne 0 ]; then
    echo "❌ 自检失败，先修环境再跑（见 BENCHMARK_PLAYBOOK.md §5）" >&2
    exit 1
fi
echo "🎉 自检通过。视频链路正确组合：PY=finesplat + CUDA_HOME=vggt_human（§5.2）"
