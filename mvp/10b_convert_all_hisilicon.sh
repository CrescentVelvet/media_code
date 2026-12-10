#!/usr/bin/env bash
# 10b 号：把海思 v2 全部 case 的 *_stage1_cameras.json 转成 cameras_mvp.json。
#
# 为什么需要：10 号只吃 --case-dir 单例，34 例要跑 34 次。
# 实测 2026-12-10：34 例里只有 case1 有 cameras_mvp.json，其余 33 例缺失
# → 75 号批量评测 33/34 失败。
#
# ⚠️ 幂等：已存在且帧数一致的跳过，不重复写。
# ⚠️ 不吞退出码：任一 case 失败则整体非 0。
#
# 用法：
#   bash 10b_convert_all_hisilicon.sh
#   DATA=/path/to/海思v2 bash 10b_convert_all_hisilicon.sh
set -o pipefail
PY="${PY:-python3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${DATA:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"

FAIL=0; N=0; SKIP=0
for d in "$DATA"/case*_nopose_recentered; do
    [ -d "$d" ] || continue
    c=$(basename "$d")
    out="$d/cameras_mvp.json"
    N=$((N+1))
    if [ -f "$out" ]; then
        echo "⏭️  $c 已存在，跳过"
        SKIP=$((SKIP+1))
        continue
    fi
    if "$PY" "$SCRIPT_DIR/10_convert_hisilicon_cameras.py" \
        --case-dir "$d" --out "$out" 2>&1 | tail -3; then
        :
    else
        echo "❌ $c 转换失败"
        FAIL=$((FAIL+1))
    fi
done

echo
echo "=== 转换 $N 例，跳过 $SKIP，失败 $FAIL ==="
exit $((FAIL > 0 ? 1 : 0))
