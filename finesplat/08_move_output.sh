#!/usr/bin/env bash
# 08_move_output.sh — WSL：把结果从 Linux fs 搬到 Windows 盘（D:\output\results\finesplat_results）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

SRC="${SRC:-$RESULTS_DIR}"
DST="${DST:-/mnt/d/output/results/finesplat_results}"

[ -d "$SRC" ] || { echo "❌ 源目录不存在: $SRC" >&2; exit 1; }
mkdir -p "$DST"
echo "🚀 [08] 搬运 $SRC → $DST"
rsync -a --info=progress2 "$SRC/" "$DST/" || exit 1
echo "🎉 Done: $DST"
