#!/usr/bin/env bash
# 01_download_models.sh — 下载官方权重并挂到官方仓根（configs/inference.yaml 指向 ./umvp_960x540.pt）
#
# 权重落点按用户要求：D:\wheel\umvp\（WSL: /mnt/d/wheel/umvp/）
# 官方 HF: skyang0/UMVP，只有一个 umvp_960x540.pt（717,391,362 B ≈ 684 MiB）
#
# 通道实测（2026-12-04，本机 WSL）：
#   huggingface.co 直连   000（不可用）
#   huggingface.co 经代理 154 KB/s
#   hf-mirror.com         661 KB/s ← 默认
# 慢速单连接用 pget.py 多线程分块下载（8 线程 ≈ 1.2 MB/s）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

FORCE="${FORCE:-0}"
CONN="${CONN:-8}"
CKPT_NAME="umvp_960x540.pt"
DEST="$WHEEL_DIR/umvp/$CKPT_NAME"
EXPECT_SIZE=717391362

mkdir -p "$WHEEL_DIR/umvp" "$MODEL_DIR"
[ -f "$UMVP_REPO/inference.py" ] || { echo "❌ 缺官方仓 $UMVP_REPO，先跑 00a_setup_env.sh" >&2; exit 1; }

echo "🚀 [01] 下载 UMVP 权重 → $DEST（≈684 MiB）"

size_of() { stat -c %s "$1" 2>/dev/null || echo 0; }
cur="$(size_of "$DEST")"
if [ "$FORCE" != "1" ] && [ "$cur" = "$EXPECT_SIZE" ]; then
    echo "⏭️  已完整（$cur B），跳过（FORCE=1 可重下）"
else
    # hf-mirror 实测比直连/huggingface 代理都快；可用 HF_ENDPOINT 覆盖
    HOST="${HF_ENDPOINT:-https://hf-mirror.com}"
    URL="$HOST/skyang0/UMVP/resolve/main/$CKPT_NAME"
    echo "  🌐 $URL"
    if [ "$cur" != "0" ]; then
        echo "  ↩️  已有部分文件 $cur B，继续"
    fi
    python "$SCRIPT_DIR/pget.py" "$URL" "$DEST" --conn "$CONN" || exit 1
fi

got="$(size_of "$DEST")"
if [ "$got" != "$EXPECT_SIZE" ]; then
    echo "❌ 大小不符: $got ≠ $EXPECT_SIZE" >&2
    exit 1
fi

# configs/inference.yaml 写死 ./umvp_960x540.pt，用软链指到 D:\wheel 落点，避免复制 684MB
ln -sfn "$DEST" "$UMVP_REPO/$CKPT_NAME"
ln -sfn "$DEST" "$MODEL_DIR/$CKPT_NAME"
echo "✅ 挂载: $UMVP_REPO/$CKPT_NAME -> $DEST"
echo "✅ 备份挂载: $MODEL_DIR/$CKPT_NAME"

echo "🔍 校验 checkpoint 结构"
python "$SCRIPT_DIR/06_inspect_ckpt.py" --ckpt "$DEST" || exit 1
echo "🎉 Done. 下一步: bash umvp/02_run_inference.sh（需先把数据放到 data/）"
