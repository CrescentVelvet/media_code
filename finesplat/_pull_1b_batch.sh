#!/usr/bin/env bash
# 串行拉取 1-b 多档精简 ckpt（65 号是单份，这里做批处理壳）
# 用法: bash _pull_1b_batch.sh 45000 50000 55000 60000
# ⚠️ 必须串行：4 份并行时链路会退化到 220KB/s（见 memory 2026-12-08）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_DIR=/data/sata/00950754/stage1_formal/ckpt_1b_ema
DEST_DIR="${DEST_DIR:-/d/output/model/finesplat/1b}"
mkdir -p "$DEST_DIR"

for st in "$@"; do
    s=$(printf "%016d" "$st")
    name="ckpt_${s}_ema.pt"
    if [ -f "$DEST_DIR/$name" ] && [ "$(stat -c%s "$DEST_DIR/$name")" -eq 1531319473 ]; then
        echo "⏭  $st 已在本机，跳过"
        continue
    fi
    echo "=== 🚀 pull $st  $(date -u +%H:%M:%SZ)"
    bash "$SCRIPT_DIR/65_pull_ckpt.sh" "$REMOTE_DIR/$name" "$name" 2097152 64 "$DEST_DIR"
    rc=$?
    if [ $rc -ne 0 ]; then echo "❌ pull $st 失败 rc=$rc"; exit $rc; fi
    echo "=== ✅ pull done $st  size=$(stat -c%s "$DEST_DIR/$name")"
done
echo "ALL_PULL_DONE"
