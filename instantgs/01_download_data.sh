#!/usr/bin/env bash
# instantgs/01_download_data.sh — 下载 InstantGS 评测数据集
#
# ⚠️ 网络实测（2026-12-25）：
#   repo-sam.inria.fr 直连仅 12 KB/s，走 v2rayN 10808 代理 226 KB/s（快 18 倍）。
#   所以 tandt_db.zip **必须走代理**；googleapis 的 360_v2 直连正常。
#   记忆教训：多份并行下载会互相拖慢（曾退化到 220KB/s），**必须串行**。
#
# 体积：360_v2.zip 12.5GB / 360_extra_scenes.zip 4.5GB / tandt_db.zip 682MB
#
# 用法：
#   bash instantgs/01_download_data.sh minimal   # 只下 tandt_db.zip（682MB，含 db+tandt 共 4 场景）
#   bash instantgs/01_download_data.sh full      # 全量 13 场景（约 17GB）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

MODE="${1:-minimal}"
echo "=============================================================="
echo " InstantGS 数据下载  mode=$MODE"
echo " repo: $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo " 目标: $INSTANTGS_DATA_DIR"
echo "=============================================================="

# 代理：inria 站直连极慢，强制走 10808（v2rayN 需已勾选「允许来自局域网的连接」）
GW=$(ip route show default 2>/dev/null | awk '{print $3}' | head -1)
if [ -n "$GW" ] && timeout 4 bash -c "cat < /dev/null > /dev/tcp/${GW}/10808" 2>/dev/null; then
    export http_proxy="http://${GW}:10808"
    export https_proxy="http://${GW}:10808"
    export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy"
    echo "  ✅ 代理可用: ${GW}:10808"
else
    echo "  ⚠️ 10808 不可用，将直连（inria 站可能只有 ~12KB/s）"
fi

mkdir -p "$INSTANTGS_DATA_DIR"
cd "$INSTANTGS_DATA_DIR" || exit 1

# 串行下载：wget -c 支持断点续传，中断后重跑即可
fetch() {
    local url="$1" out="$2"
    if [ -f "$out" ]; then
        echo "  已存在 $out ($(du -h "$out" | cut -f1))，跳过"
        return 0
    fi
    echo "  → $out"
    wget -c --progress=dot:giga --tries=5 --timeout=60 "$url" -O "$out" || return 1
}

# ── tandt_db.zip（682MB，含 tandt/train,truck + db/drjohnson,playroom）────────
echo ""
echo "[1] tandt_db.zip (682MB)"
fetch "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip" tandt_db.zip \
    || { echo "❌ tandt_db.zip 下载失败" >&2; exit 1; }
unzip -q -o tandt_db.zip -d "$INSTANTGS_DATA_DIR"
echo "  ✅ 解压完成"

if [ "$MODE" = "full" ]; then
    echo ""
    echo "[2] 360_v2.zip (12.5GB) — 串行，勿并行"
    fetch "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip" 360_v2.zip \
        || { echo "❌ 360_v2.zip 下载失败" >&2; exit 1; }
    mkdir -p "$INSTANTGS_DATA_DIR/mipnerf360"
    unzip -q -o 360_v2.zip -d "$INSTANTGS_DATA_DIR/mipnerf360"

    echo ""
    echo "[3] 360_extra_scenes.zip (4.5GB) — 串行"
    fetch "https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip" 360_extra_scenes.zip \
        || { echo "❌ 360_extra_scenes.zip 下载失败" >&2; exit 1; }
    unzip -q -o 360_extra_scenes.zip -d "$INSTANTGS_DATA_DIR/mipnerf360"
fi

echo ""
echo "=== 目录校验 ==="
for d in tandt/train tandt/truck db/drjohnson db/playroom; do
    if [ -d "$INSTANTGS_DATA_DIR/$d" ]; then
        n=$(ls "$INSTANTGS_DATA_DIR/$d/images" 2>/dev/null | wc -l)
        sp="$INSTANTGS_DATA_DIR/$d/sparse/0"
        printf "  ✅ %-16s images=%-4s sparse=%s\n" "$d" "$n" "$([ -d "$sp" ] && echo yes || echo NO)"
    else
        printf "  ❌ %-16s 缺失\n" "$d"
    fi
done

echo ""
echo "🎉 数据就绪: $INSTANTGS_DATA_DIR"
echo "   下一步: bash instantgs/02_train_single.sh db/playroom"
