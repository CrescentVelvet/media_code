#!/usr/bin/env bash
# WSL 侧统一入口：在 Linux 里跑 36/37/38/39/41 号（它们要 gsplat / PIL）。
#
# ## 为什么要有这个文件（2026-12-12 教训）
# 上一轮的真凶不是脚本写错，而是**正确的调用方式只存在于被 gitignore 的 `.tmp_diag/` 里**。
# 12-10 靠那些临时 wrapper 侥幸跑通，12-12 换成新写的全量 wrapper 就崩了，
# 而「当时到底怎么跑通的」只能翻临时文件考古。所以把入口固化进仓库。
#
# ## 环境组合（关键，别自行"统一"成同一个 env）
#   PSNR 渲染（36/38）：PY=vggt_human，CUDA_HOME=vggt_human   ← 一个 env 够
#   视频链路（37）：    PY=finesplat，CUDA_HOME=vggt_human   ← 必须跨 env
#      · finesplat 有 imageio（写 mp4 要），但没有 include/cuda_runtime_api.h
#      · vggt_human 有头文件 + 编译缓存（gsplat JIT 要），但 imageio 不全
#   图（39/41）：        PY=vggt_human，不需要 CUDA
# 详见 BENCHMARK_PLAYBOOK.md §5.1 / §5.2。
#
# 用法（Git Bash）：
#   MSYS_NO_PATHCONV=1 wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/hisilicon_bench/00c_wsl_run.sh <step>
#   step ∈ check | render896 | video | stats | figs | strip | all
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
B=/mnt/d/output/results/hisilicon_bench

STEP="${1:-all}"

run_vggt() {
    export CUDA_HOME="$HOME/miniconda3/envs/vggt_human"
    export CC=x86_64-conda-linux-gnu-gcc
    export CXX=x86_64-conda-linux-gnu-g++
    export PATH="$CUDA_HOME/bin:/usr/bin:/bin"
    "$HOME/miniconda3/envs/vggt_human/bin/python" "$@"
}

echo "🚀 [00c] WSL 运行入口 | step=$STEP"
echo "   📄 代码版本 $(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || echo '(非 git 仓)')"

case "$STEP" in
check)
    bash "$SCRIPT_DIR/00b_check_env_wsl.sh" || exit 1
    ;;
render896)
    # 896（B002）PLY → 704 渲染 + PSNR。相机复用 fs448 的 cameras.json。
    SAVE_RENDER=1 run_vggt "$SCRIPT_DIR/36_render_b002_704.py" || exit 1
    ;;
video)
    # 四方轨迹视频（内部自己设 env，见 37 号脚本头注释）
    bash "$SCRIPT_DIR/37_render_fourway_videos.sh" || exit 1
    ;;
stats)
    run_vggt "$SCRIPT_DIR/38_fourway_stats.py" || exit 1
    ;;
figs)
    mkdir -p "$B/figures_fourway"
    run_vggt "$SCRIPT_DIR/39_make_fourway_figures.py" \
        --csv "$B/fourway.csv" --out-dir "$B/figures_fourway" || exit 1
    ;;
strip)
    run_vggt "$SCRIPT_DIR/41_make_fourway_case_strip.py" \
        --out-dir "$B/figures_fourway/strips" || exit 1
    ;;
all)
    bash "$SCRIPT_DIR/00b_check_env_wsl.sh" || exit 1
    SAVE_RENDER=1 run_vggt "$SCRIPT_DIR/36_render_b002_704.py" || exit 1
    bash "$SCRIPT_DIR/37_render_fourway_videos.sh" || exit 1
    run_vggt "$SCRIPT_DIR/38_fourway_stats.py" || exit 1
    mkdir -p "$B/figures_fourway"
    run_vggt "$SCRIPT_DIR/39_make_fourway_figures.py" \
        --csv "$B/fourway.csv" --out-dir "$B/figures_fourway" || exit 1
    run_vggt "$SCRIPT_DIR/41_make_fourway_case_strip.py" \
        --out-dir "$B/figures_fourway/strips" || exit 1
    echo "🎉 全部完成。PPT 构建在 Windows 侧：bash 42_build_fourway_ppt.sh"
    ;;
*)
    echo "❌ 未知 step: $STEP（可选 check|render896|video|stats|figs|strip|all）" >&2
    exit 2
    ;;
esac
