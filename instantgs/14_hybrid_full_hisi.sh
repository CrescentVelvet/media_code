#!/usr/bin/env bash
# instantgs/14_hybrid_full_hisi.sh — 「B005 完整参数初始化 + InstantGS 精修」批量（海思 v2，32 例）
#
# 前置：11_hybrid_hisi.sh 已跑过（复用它产出的 B005-8v PLY 与 hybrid_summary.csv）。
# 为什么单独一个脚本：11 号在跑的时候不能改它（bash 边读边执行，见 AGENTS.md §3）。
#
#   hyb_full        B005 的全部高斯（位置/尺度/朝向/不透明度/球谐）灌入 InstantGS，再按官方 1000 步优化
#   hyb_full_it100  同上，只跑 100 步（压缩调度）
#
#   场景建在 B005 自己的坐标系里（位姿用 cameras_mvp.json，整体只做无旋转的均匀缩放）：
#   B005 的高斯长宽比中位数 ~1e4，带旋转的 Sim(3) 会让 fp32 协方差掉 4.5 dB。
#
# 用法：bash instantgs/14_hybrid_full_hisi.sh          # 全部（缺 B005-8v PLY 的 case 自动跳过）
#       CASES="case1 case2" bash instantgs/14_hybrid_full_hisi.sh
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HISI_ROOT="${HISI_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
INSTANTGS_DATA_DIR="${INSTANTGS_DATA_DIR:-$HOME/data/instantgs}"
INSTANTGS_RESULTS_DIR="${INSTANTGS_RESULTS_DIR:-$HOME/output/instantgs_results}"
INSTANTGS_DIR="${INSTANTGS_DIR:-$HOME/repos/InstantGS}"
MC_DIR="$(dirname "$SCRIPT_DIR")"
B005_CONFIG="${B005_CONFIG:-$MC_DIR/finesplat/configs/stage1/exp768_p8_gpp16_b005_eval.yaml}"
REPO_2X="${REPO_2X:-/mnt/c/code/2Xplat}"
IGS_ROOT="$INSTANTGS_DATA_DIR/hisi"
SPLIT_ROOT="$INSTANTGS_DATA_DIR/b005_8v"
FULL_ROOT="$INSTANTGS_DATA_DIR/hyb_full"
OUT_ROOT="${OUT_ROOT:-$INSTANTGS_RESULTS_DIR/hybrid}"
CSV="${CSV:-$OUT_ROOT/hybrid_summary.csv}"
ITERS="${ITERS:-1000}"
SHORT_ITERS="${SHORT_ITERS:-100}"
FORCE="${FORCE:-0}"
FS_ENV="${FS_ENV:-$HOME/miniconda3/envs/finesplat}"
CU="${CU:-$HOME/miniconda3/envs/vggt_human}"
GCC="${GCC:-$HOME/miniconda3/envs/flashworld/bin}"

fs_py() {  # 与 11 号相同：主 shell 不激活任何 conda env，B005/gsplat 相关步骤显式给环境
    PATH="$GCC:$CU/bin:$FS_ENV/bin:/usr/bin:/bin" CUDA_HOME="$CU" \
        CC="$GCC/gcc" CXX="$GCC/g++" "$FS_ENV/bin/python" "$@"
}
igs_py() { ( source "$SCRIPT_DIR/_env.sh" && cd "$INSTANTGS_DIR" && exec python -u "$@" ); }
SHORT_FLAGS="--sh_degree_iterations 15 35 55 --res_downscale_until_iter 40 60 --batch_size_until_iter 80 --densify_until_iter 70 --prune_iterations 50 75 --structure_densification_interval 10 --densification_interval 4 --densify_from_iter 6"

if [ -n "${CASES:-}" ]; then CASE_LIST="$CASES"; else
    CASE_LIST=$(cd "$HISI_ROOT" && ls -d case*_nopose_recentered 2>/dev/null | sed 's/_nopose_recentered$//' | sort -V); fi
echo "=============================================================="
echo " 完整参数初始化混合：B005 → InstantGS | $(echo "$CASE_LIST" | wc -w) 例 | $ITERS / $SHORT_ITERS 步"
echo " CSV: $CSV"
echo "=============================================================="

for CASE in $CASE_LIST; do
    OUT="$OUT_ROOT/$CASE"
    echo ""
    echo "──────── $CASE ────────"
    PLY=$(ls "$OUT"/b005_8v/b005_8v_*.ply 2>/dev/null | head -1)
    [ -n "$PLY" ] || { echo "  ⏭ 没有 B005-8v PLY（先跑 11_hybrid_hisi.sh），跳过"; continue; }
    if [ "$FORCE" != "1" ] && [ -f "$OUT/hyb_full/results.json" ] && [ -f "$OUT/hyb_full_it100/results.json" ]; then
        echo "  ⏭ 已有结果，跳过（FORCE=1 重跑）"; continue
    fi
    SCENE="$IGS_ROOT/$CASE"; [ -f "$SCENE/sparse/0/images.bin" ] || SCENE="$IGS_ROOT/${CASE}_nopose_recentered"
    FULL_SCENE="$FULL_ROOT/$CASE"; rm -rf "$FULL_SCENE"; mkdir -p "$FULL_SCENE"
    echo "  ▶ 生成完整参数 PLY + 场景"
    fs_py "$SCRIPT_DIR/10_hybrid_prepare.py" full \
        --case-dir "$HISI_ROOT/${CASE}_nopose_recentered" --split-dir "$SPLIT_ROOT/$CASE" \
        --ply "$PLY" --igs-scene "$SCENE" --out-ply "$OUT/b005_8v/b005_full_init.ply" \
        --out-scene "$FULL_SCENE" --repo "$REPO_2X" --config "$B005_CONFIG" \
        > "$OUT/b005_full.log" 2>&1 || { echo "  ❌ 准备失败"; tail -5 "$OUT/b005_full.log" >&2; continue; }
    for V in "hyb_full:$ITERS:" "hyb_full_it100:$SHORT_ITERS:$SHORT_FLAGS"; do
        NAME="${V%%:*}"; REST="${V#*:}"; IT="${REST%%:*}"; EXTRA="${REST#*:}"
        MD="$OUT/$NAME"; rm -rf "$MD"; mkdir -p "$MD"
        echo "  ▶ InstantGS $NAME（$IT 步）"
        # shellcheck disable=SC2086
        igs_py "$SCRIPT_DIR/13_train_full_init.py" -s "$FULL_SCENE" -m "$MD" --eval -w \
            --init_ply "$OUT/b005_8v/b005_full_init.ply" --iterations "$IT" $EXTRA \
            -i images --compact_box_mult 0.25 --lambda_dssim 0.65 > "$MD/train.log" 2>&1 \
            || { echo "  ❌ 训练失败，见 $MD/train.log"; tail -3 "$MD/train.log" >&2; continue; }
        igs_py render.py -m "$MD" --iteration "$IT" -w --skip_metrics > "$MD/render_test.log" 2>&1
        igs_py render.py -m "$MD" --iteration "$IT" -w --skip_metrics --render_train --skip_test > "$MD/render_train.log" 2>&1
    done
    fs_py "$SCRIPT_DIR/15_hybrid_full_metrics.py" --out "$OUT" --csv "$CSV" \
        --iters "$ITERS" --short-iters "$SHORT_ITERS" | sed 's/^/  ✅ /'
done

echo ""
echo "=============================================================="
fs_py "$SCRIPT_DIR/15_hybrid_full_metrics.py" --csv "$CSV" --summary
