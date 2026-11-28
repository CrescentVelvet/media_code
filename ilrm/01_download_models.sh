#!/usr/bin/env bash
# 01_download_models.sh — 下载 iLRM 官方权重（共约 3.6 GB）
# 三个文件：wide 16 视图 / wide 32 视图 DL3DV / main 2 视图 RE10K 基线
# 2026-11-28 本机实测：huggingface.co 0/5 可用（TLS 被 reset），hf-mirror.com 5/5 可用
# → 默认走镜像 + 多线程分段（01b_fetch.py）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

HF_BASE="${HF_BASE:-https://hf-mirror.com/Gynjn/iLRM/resolve/main}"
NCONN="${NCONN:-8}"
TARGETS="${TARGETS:-16view,32view,2view}"

mkdir -p "$MODEL_DIR"
echo "🚀 [01] 下载 iLRM 权重 → $MODEL_DIR"

fetch() {
    local name="$1"
    echo "📦 $name"
    python "$SCRIPT_DIR/01b_fetch.py" "$HF_BASE/$name" "$MODEL_DIR/$name" "$NCONN" || {
        echo "❌ 失败: $name" >&2
        exit 1
    }
}

IFS=',' read -ra want <<< "$TARGETS"
for t in "${want[@]}"; do
    case "$t" in
        16view) fetch "ilrm_undistort_dl3dv_16view.pt" ;;
        32view) fetch "ilrm_undistort_dl3dv.pt" ;;
        2view)  fetch "re10k_2view.ckpt" ;;
        *) echo "⚠️ 未知目标 $t" ;;
    esac
done

echo "🎉 Done."
ls -lh "$MODEL_DIR"
