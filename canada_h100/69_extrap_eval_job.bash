#!/bin/bash
#SBATCH --job-name=extrap_eval
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/data/sata/00950754/stage1_e6_extrap/logs/extrap_%j.out

# 69 号：外推视角评测（1 卡）——几何改善能否转化为渲染收益（方案 E6 §7 原因 B 的直接检验）。
# 调 finesplat/94_eval_extrapolation.py：输入 = 轨迹前段 10 帧；外推目标 = 输入相机包围圈之外
# （距离 > 1.5× 输入半径）；内插目标 = 窗口内非输入帧（对照）。B = E3 C80K，E6 = e6mix2 120K。
#
# 必填：EXTRAP_E6_CKPT（E6 ckpt 文件）、EXTRAP_FS（仓内 finesplat/ 目录，含 90/70/12d 号）
# 可选：EXTRAP_B_CKPT（默认 E3 C80K）、EXTRAP_LIMIT（先 3 小试）、EXTRAP_TEST_ROOT（默认 dl3dv_960_fs/test）
# 本脚本可放在仓外 scratch 运行（不改服务器仓）；94 号同样通过 FS_DIR 借仓内助手。
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTD="${EXTRAP_OUT:-/data/sata/00950754/stage1_e6_extrap}"
mkdir -p "$OUTD/logs"
REPO_2X="${EXTRAP_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY="${EXTRAP_PY:-/data/00950754/envs/twoxplat/bin/python}"
B_CKPT="${EXTRAP_B_CKPT:-/data/sata/00950754/model/exp448/e3_c80k/ckpt_0000000000080000.pt}"
TEST_ROOT="${EXTRAP_TEST_ROOT:-/data/sata/00950754/dl3dv/dl3dv_960_fs/test}"
LIMIT="${EXTRAP_LIMIT:-0}"
: "${EXTRAP_E6_CKPT:?❌ 请设置 EXTRAP_E6_CKPT}"
: "${EXTRAP_FS:?❌ 请设置 EXTRAP_FS（仓内 finesplat/ 目录）}"
export HISI_B200_EXP448_REPO="$REPO_2X"
export FS_DIR="$EXTRAP_FS"

die(){ echo "❌ EXTRAP_FAIL: $*"; exit 1; }
[ -f "$B_CKPT" ] && [ -f "$EXTRAP_E6_CKPT" ] || die "缺 B 或 E6 ckpt"
[ -f "$EXTRAP_FS/90_eval_depth_geometry.py" ] || die "EXTRAP_FS 下缺 90 号"
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓"
[ -f "$HERE/94_eval_extrapolation.py" ] || die "缺 94 号（与本脚本同目录）"

# 960 测试集清单（全部场景，排序；配对比较不要求与 17 号同一 20 例）
LIST="$OUTD/test_list_960.txt"
ls -d "$TEST_ROOT"/*/opencv_cameras.json 2>/dev/null | sort > "$LIST" || die "扫不到 $TEST_ROOT/*/opencv_cameras.json"
[ "$(grep -c . "$LIST")" -ge 3 ] || die "测试场景 <3"
TS=$(date +%Y%m%d_%H%M)
echo "🚀 [69] 外推评测 $(date -Is) job=${SLURM_JOB_ID:-none}"
echo "  B        : $B_CKPT"
echo "  E6       : $EXTRAP_E6_CKPT"
echo "  FS_DIR   : $EXTRAP_FS   repo: $REPO_2X"
echo "  test     : $LIST（$(grep -c . "$LIST") 场景）limit=$LIMIT"
cd "$REPO_2X" || die "cd 仓失败"
"$PY" "$HERE/94_eval_extrapolation.py" --repo "$REPO_2X" --scenes-file "$LIST" \
    --ckpt "B=$B_CKPT" --ckpt "E6=$EXTRAP_E6_CKPT" --limit "$LIMIT" \
    --out "$OUTD/extrap_${TS}.json" || die "94 号失败"
echo "🎉 EXTRAP_EVAL_JOB_DONE → $OUTD/extrap_${TS}.json"
