#!/usr/bin/env bash
# 71_build_accpose_dataset.sh — 用同事重估的准确位姿建评测集副本 v3_accpose。
#
# 背景（2026-12-21）：同事指出 v2 评测集的 `*_stage1_cameras.json` 位姿不准，重跑了一份放在
#   D:\dataset\测试数据\前馈重建训练结果\scenes\<case>_nopose_recentered\<case>_nopose_stage1_cameras.json
# 实测 34 例中只有 6 例有实质变化（case3/12/14/15/24/31，最大 4.8°、case31 平移相对差 100%），
# 其余 28 例在 0.4° 以内。
#
# 做法：整目录硬链接复制（不占空间），只替换 stage1_cameras.json，并用
#   mvp/10_convert_hisilicon_cameras.py 重新生成 cameras_mvp.json（FineSplat / 2Xplat 臂吃这个）。
# v2 原样保留，老结果仍可复现。
#
# 用法：
#   bash 71_build_accpose_dataset.sh            # 全部 34 例（已存在的 case 跳过，FORCE=1 重建）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
SRC="${SRC:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
POSES="${POSES:-/mnt/d/dataset/测试数据/前馈重建训练结果/scenes}"
DST="${DST:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v3_accpose}"
PY="${PY:-$HOME/miniconda3/envs/finesplat/bin/python}"
FORCE="${FORCE:-0}"

[ -d "$SRC" ] || { echo "❌ 缺源数据集 $SRC" >&2; exit 1; }
[ -d "$POSES" ] || { echo "❌ 缺新位姿目录 $POSES" >&2; exit 1; }
mkdir -p "$DST"

N=0; OK=0; SKIP=0; FAIL=0
for d in "$SRC"/case*_nopose_recentered; do
    c=$(basename "$d" | sed 's/_nopose_recentered//')
    N=$((N+1))
    out="$DST/${c}_nopose_recentered"
    new_json="$POSES/${c}_nopose_recentered/${c}_nopose_stage1_cameras.json"
    if [ ! -f "$new_json" ]; then
        echo "  ❌ [$c] 缺新位姿 $new_json" >&2; FAIL=$((FAIL+1)); continue
    fi
    if [ -f "$out/cameras_mvp.json" ] && [ "$FORCE" != "1" ]; then
        SKIP=$((SKIP+1)); continue
    fi
    rm -rf "$out"
    mkdir -p "$out"
    # 硬链接整目录（同一块盘），位姿文件单独换
    cp -al "$d"/. "$out"/
    rm -f "$out/${c}_nopose_stage1_cameras.json" "$out/cameras_mvp.json"
    cp "$new_json" "$out/"
    if ! "$PY" "$MC_DIR/mvp/10_convert_hisilicon_cameras.py" \
            --case-dir "$out" --out "$out/cameras_mvp.json" \
            --scene-name "${c}_nopose_recentered" > "$out/_convert_cameras.log" 2>&1; then
        echo "  ❌ [$c] cameras_mvp.json 转换失败，见 $out/_convert_cameras.log" >&2
        FAIL=$((FAIL+1)); continue
    fi
    OK=$((OK+1))
done

echo
echo "=== 汇总 ==="
echo "  ✅ 新建 $OK | ⏭️ 跳过 $SKIP | ❌ 失败 $FAIL | 共 $N 例"
echo "  产物: $DST"
echo "  用法: DATA_ROOT=$DST 跑 43/44/26（只给需要新位姿的臂）"
