#!/usr/bin/env bash
# 21_inspect_hypersim.sh — Hypersim 数据验收薄壳（E6 §4.1 七项清单）
#
# 调用 finesplat/84_inspect_hypersim.py，与 19 号同款机制：内部 source +
# conda 激活 + HEAD 打印 + 贴回汇总。只读数据，不写数据目录。
#
# 用法：
#   bash 21_inspect_hypersim.sh                      # 默认目录 ~/w00950754/dataset/Hypersim_incomplete
#   HISI_B200_HYPERSIM_DIR=<其它目录> bash 21_inspect_hypersim.sh
#   HISI_B200_INSPECT_SCENES=5 bash 21_inspect_hypersim.sh   # 加几何采样场景数
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_paths.sh"
source "$SCRIPT_DIR/_conda.sh"

die()  { echo "❌ 终止: $*" >&2; exit 1; }
warn() { echo "⚠️ $*" >&2; }

echo "🚀 21_inspect_hypersim — Hypersim 数据验收（E6 §4.1）"
echo "  HEAD: $(git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo '<未知>')"

HYPERSIM_DIR="${HISI_B200_HYPERSIM_DIR:-$HOME/w00950754/dataset/Hypersim_incomplete}"
OUT_JSON="${HISI_B200_INSPECT_OUT:-$HOME/hypersim_inspect_report.json}"
SCENES="${HISI_B200_INSPECT_SCENES:-3}"
TRACKS="${HISI_B200_INSPECT_TRACKS:-1}"
FRAMES="${HISI_B200_INSPECT_FRAMES:-2}"

echo "  📁 数据目录: $HYPERSIM_DIR"
echo "  📄 报告输出: $OUT_JSON"
echo "  🔍 采样: scenes=$SCENES tracks/场景=$TRACKS frames/轨迹=$FRAMES"

[ -d "$HYPERSIM_DIR" ] || die "数据目录不存在: $HYPERSIM_DIR（用 HISI_B200_HYPERSIM_DIR 覆盖）"

hq_conda_activate "$HISI_B200_CONDA_ENV" || die "conda 激活失败（env=$HISI_B200_CONDA_ENV）"

# h5py 依赖：Hypersim 是 HDF5 格式；缺失时自动补（黄区可 pip install）
python -c "import h5py" 2>/dev/null || {
    warn "缺 h5py，自动 pip install h5py …"
    pip install h5py || die "h5py 安装失败——手动 pip install h5py 后重跑"
    python -c "import h5py" 2>/dev/null || die "h5py 安装后仍不可 import"
    echo "  ✅ h5py 已补装"
}

PY_INSPECTION="$SCRIPT_DIR/../finesplat/84_inspect_hypersim.py"
[ -f "$PY_INSPECTION" ] || die "检验脚本不存在: $PY_INSPECTION（先 push → 黄区 pull）"

python "$PY_INSPECTION" \
    --root "$HYPERSIM_DIR" \
    --scenes "$SCENES" --tracks-per-scene "$TRACKS" --frames-per-track "$FRAMES" \
    --out "$OUT_JSON"
rc=$?

echo ""
echo "══════════════════════════════════════════════════════════"
echo "📊 DIAG 贴回段"
echo "  报告: $OUT_JSON"
echo "  贴回上面 VERDICT 一行即可；FAIL 时同时贴回 JSON 里对应 FAIL 项"
echo "══════════════════════════════════════════════════════════"
exit $rc
