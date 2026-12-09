#!/usr/bin/env bash
# 服务器侧：串行导出 1-b 指定步数的 ema-only 精简 ckpt（45 号脚本的批处理壳）
# 用法: bash export_1b_ema.sh 45000 50000 55000 60000
set -o pipefail
SRC_DIR=/data/sata/00950754/stage1_formal/ckpt_1b
OUT_DIR=/data/sata/00950754/stage1_formal/ckpt_1b_ema
PY=/data/00950754/envs/mvp/bin/python
EX=/data/00950754/code/media_code/finesplat/45_export_eval_ckpt.py
mkdir -p "$OUT_DIR"

for st in "$@"; do
    s=$(printf "%016d" "$st")
    src="$SRC_DIR/ckpt_${s}.pt"
    out="$OUT_DIR/ckpt_${s}_ema.pt"
    if [ -f "$out" ] && [ "$(stat -c%s "$out")" -eq 1531319473 ]; then
        echo "⏭  $st 已存在，跳过"
        continue
    fi
    echo "=== 🚀 export $st  $(date -u +%H:%M:%SZ)"
    "$PY" "$EX" --src "$src" --out "$out" || { echo "❌ FAIL $st"; exit 1; }
    echo "=== ✅ done $st  size=$(stat -c%s "$out")"
done
echo "ALL_EXPORT_DONE"
