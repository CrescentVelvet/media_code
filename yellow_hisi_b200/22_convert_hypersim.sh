#!/usr/bin/env bash
# 22_convert_hypersim.sh — Hypersim → 2Xplat 转换薄壳（E6 §8 步骤1）
#
# 顺序跑 finesplat/81_convert_depth_data.py（转换）+ 82_check_scale_alignment.py
# （尺度验收+视差审计）。81 是 IO 重活（~46K 帧 hdf5→npy，预计 15-30 分钟），
# 按 AGENTS.md 长跑规则：启动时 cp 本脚本快照到日志目录，跑快照，防边读边改事故。
#
# 用法：
#   bash 22_convert_hypersim.sh                      # 默认数据目录 + 输出目录
#   HISI_B200_HYPERSIM_DIR=<数据目录> HISI_B200_E6_OUT=<输出目录> bash 22_convert_hypersim.sh
#   默认输出 = 原始数据目录的旁边：~/w00950754/dataset/Hypersim_e6_converted（2026-12-17 峰哥定，
#   原先放 ~/hypersim_e6_converted 不符合黄区「数据都在 dataset 下」的布局）
#   HISI_B200_CONVERT_REPORT_ONLY=1 bash 22_convert_hypersim.sh   # 只重建 json+report（不重转 npy）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 🔴 2026-12-17 黄区实测踩坑：下面的快照机制会把本脚本 cp 到 $OUT_DIR/logs 再 exec，
#    快照里的 BASH_SOURCE 指向 logs/，SCRIPT_DIR 随之变成 logs/ → _paths.sh/_conda.sh
#    source 失败（静默）→ 表现为「conda 激活失败（env=）」。首轮把真实目录经 env 传入。
SCRIPT_DIR="${HISI_22_SCRIPT_DIR:-$SCRIPT_DIR}"
for _f in _paths.sh _conda.sh; do
    [ -f "$SCRIPT_DIR/$_f" ] || { echo "❌ 终止: 缺 $SCRIPT_DIR/$_f（SCRIPT_DIR 解析错了？）" >&2; exit 1; }
done
source "$SCRIPT_DIR/_paths.sh"
source "$SCRIPT_DIR/_conda.sh"

die()  { echo "❌ 终止: $*" >&2; exit 1; }
warn() { echo "⚠️ $*" >&2; }

HYPERSIM_DIR="${HISI_B200_HYPERSIM_DIR:-$HOME/w00950754/dataset/Hypersim_incomplete}"
OUT_DIR="${HISI_B200_E6_OUT:-$(dirname "$HYPERSIM_DIR")/Hypersim_e6_converted}"
REPORT_ONLY="${HISI_B200_CONVERT_REPORT_ONLY:-0}"

# 长跑快照机制（AGENTS.md §3 教训：bash 按字节偏移边读边执行，运行中改文件会炸）
if [ -z "${HISI_22_SNAPSHOT_DONE:-}" ]; then
    mkdir -p "$OUT_DIR/logs"
    SNAP="$OUT_DIR/logs/22_convert_hypersim.snapshot.sh"
    cp "${BASH_SOURCE[0]}" "$SNAP" || die "快照 cp 失败: $SNAP"
    bash -n "$SNAP" || die "快照语法校验失败: $SNAP"
    echo "📸 快照: $SNAP"
    HISI_22_SNAPSHOT_DONE=1 HISI_22_SCRIPT_DIR="$SCRIPT_DIR" exec bash "$SNAP" "$@"
fi

echo "🚀 22_convert_hypersim — Hypersim → 2Xplat 转换（E6 §8 步骤1）"
echo "  HEAD: $(git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo '<未知>')"
echo "  📂 脚本目录: $SCRIPT_DIR   conda env: ${HISI_B200_CONDA_ENV:-<空>}"
echo "  📁 数据目录: $HYPERSIM_DIR"
echo "  💾 输出目录: $OUT_DIR"
[ "$REPORT_ONLY" = "1" ] && echo "  📝 REPORT_ONLY 模式（不重转 npy）"

[ -d "$HYPERSIM_DIR" ] || die "数据目录不存在: $HYPERSIM_DIR（用 HISI_B200_HYPERSIM_DIR 覆盖）"

hq_conda_activate "$HISI_B200_CONDA_ENV" || die "conda 激活失败（env=$HISI_B200_CONDA_ENV）"

# h5py 依赖：Hypersim 是 HDF5 格式；缺失时自动补（黄区可 pip install）
python -c "import h5py" 2>/dev/null || {
    warn "缺 h5py，自动 pip install h5py …"
    pip install h5py || die "h5py 安装失败——手动 pip install h5py 后重跑"
    python -c "import h5py" 2>/dev/null || die "h5py 安装后仍不可 import"
    echo "  ✅ h5py 已补装"
}

PY_CONVERT="$SCRIPT_DIR/../finesplat/81_convert_depth_data.py"
PY_CHECK="$SCRIPT_DIR/../finesplat/82_check_scale_alignment.py"
[ -f "$PY_CONVERT" ] || die "81 号不存在: $PY_CONVERT（先 push → 黄区 pull）"
[ -f "$PY_CHECK" ] || die "82 号不存在: $PY_CHECK（先 push → 黄区 pull）"

EXTRA=""
[ "$REPORT_ONLY" = "1" ] && EXTRA="--report-only"

echo "▶ 步骤 1/2: 81 转换（hdf5→npy + json + split_report.csv）"
python "$PY_CONVERT" --dataset-root "$HYPERSIM_DIR" --out "$OUT_DIR" $EXTRA || die "81 转换失败"

echo "▶ 步骤 2/2: 82 尺度验收 + 视差审计"
WIN_ARGS=""
[ -n "${HISI_B200_WINDOW_MIN:-}" ] && WIN_ARGS="$WIN_ARGS --window-min $HISI_B200_WINDOW_MIN"
[ -n "${HISI_B200_WINDOW_MAX:-}" ] && WIN_ARGS="$WIN_ARGS --window-max $HISI_B200_WINDOW_MAX"
python "$PY_CHECK" --out "$OUT_DIR" $WIN_ARGS
rc=$?

echo ""
echo "══════════════════════════════════════════════════════════"
echo "📊 贴回段"
echo "  报告: $OUT_DIR/split_report.csv + $OUT_DIR/scale_report.csv"
echo "  贴回 82 号的 VERDICT 汇总段（尺度 worst 值 + 视差 med/max）即可；"
echo "  FAIL 时同时贴回 scale_report.csv 里 FAIL 轨迹行"
echo "══════════════════════════════════════════════════════════"
exit $rc
