#!/usr/bin/env bash
# 19 号：ScanNet++（iPhone RGB + LiDAR depth）→ E6-2 训练契约（调 finesplat/23f_prepare_scannetpp.py）。
# 前置：$SP_ROOT/data/<scene_id>/iphone/{rgb.mkv,rgb_mask.mkv,depth.bin,pose_intrinsic_imu.json} 已下齐（12 号），
#   官方 splits 在 $SP_ROOT/splits（nvs_sem_train / nvs_sem_val / nvs_test）。
#
# 用法（登录节点，CPU）：
#   bash dubai_h100/19_scannetpp_convert.sh run      # SP_SHARDS=16 份 nohup + ionice -c3；日志 $SP_FS/_convert_tmp/23f_s*.log
#   bash dubai_h100/19_scannetpp_convert.sh status   # 进程数 / 已完成场景 / 各分片最后一行
#   bash dubai_h100/19_scannetpp_convert.sh merge    # 全部分片完成后合并 train/val/test 清单，写 _PREP_DONE
#   SP_SHARDS=1 SP_LIMIT=1 bash dubai_h100/19_scannetpp_convert.sh run   # 单场景冒烟（看 $SP_FS/_convert_tmp/23f_s0.log）
#   可选环境变量：SP_STRIDE=10（抽帧步长） SP_ERODE=1（远侧腐蚀，256×192 上） SP_RGB_W=1024（落盘 RGB 宽）
#                SP_MAX_DIST=10（米）
# ⚠️ 运行中的脚本一律跑快照（AGENTS.md：bash 边读边执行，改源文件会错位）；快照含 23f 与它 import 的 23g。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
SP_ROOT="${SP_ROOT:-$DATASETS_DIR/scannetpp_raw}"
SP_FS="${SP_FS:-$DATASETS_DIR/scannetpp_fs}"
SP_SHARDS="${SP_SHARDS:-16}"
SP_STRIDE="${SP_STRIDE:-10}"
SP_ERODE="${SP_ERODE:-1}"
SP_RGB_W="${SP_RGB_W:-1024}"
SP_MAX_DIST="${SP_MAX_DIST:-10}"
SP_LIMIT="${SP_LIMIT:-0}"
LOGD="$SP_FS/_convert_tmp"; mkdir -p "$LOGD" "$SP_FS/lists"
REPO="${REPO_DIR:-$(dirname "$SCRIPT_DIR")}"
cmd="${1:-run}"
running_23f() { local n=0 p; for p in $(pgrep -f "[2]3f_prepare_scannetpp.py" || true); do [ "$(cut -c1-6 "/proc/$p/comm" 2>/dev/null)" = "python" ] && n=$((n + 1)); done; echo "$n"; }

if [ "$cmd" = "status" ]; then
    echo "🔍 [19] ScanNet++ 转换  进程：$(running_23f)   已完成场景：$(ls -d "$SP_FS"/*/opencv_cameras.json 2>/dev/null | wc -l)"
    for log in "$LOGD"/23f_s*.log; do [ -f "$log" ] && echo "   $(basename "$log"): $(grep -E '^\s+\[|✅|❌' "$log" | tail -1 | cut -c1-100)"; done
    exit 0
fi

if [ "$cmd" = "merge" ]; then
    [ "$(running_23f)" = "0" ] || die "23f 仍在运行，先等它结束"
    want_logs=$(ls "$LOGD"/23f_s*.log 2>/dev/null | wc -l)
    [ "$want_logs" -gt 0 ] || die "找不到 $LOGD/23f_s*.log"
    ok_logs=$(grep -l "✅ 清单" "$LOGD"/23f_s*.log 2>/dev/null | wc -l)
    [ "$ok_logs" = "$want_logs" ] || die "分片未全部完成（含 ✅ 清单 $ok_logs/$want_logs）"
    for name in train val test; do
        cat "$SP_FS"/lists/${name}_*of*.txt 2>/dev/null | sort -u > "$SP_FS/lists/$name.txt"
        echo "   lists/$name.txt: $(wc -l < "$SP_FS/lists/$name.txt") 行"
    done
    date +%F_%T > "$SP_FS/_PREP_DONE"
    echo "✅ [19] 合并完成 → $SP_FS/lists/{train,val,test}.txt"
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status | merge）"
[ -d "$SP_ROOT/data" ] || die "缺 $SP_ROOT/data（先确认 12 号已下完）"
[ -d "$SP_ROOT/splits" ] || die "缺 $SP_ROOT/splits"

SNAP="$LOGD/snap_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SNAP"
cp "$REPO/finesplat/23f_prepare_scannetpp.py" "$SNAP/23f_prepare_scannetpp.py" || die "快照 23f 失败"
cp "$REPO/finesplat/23g_prepare_blendedmvs.py" "$SNAP/23g_prepare_blendedmvs.py" || die "快照 23g 失败"
cp "$SCRIPT_DIR/19_scannetpp_convert.sh" "$SNAP/19_scannetpp_convert.sh" || die "快照 19 失败"
"$E6_2_PY" -m py_compile "$SNAP/23f_prepare_scannetpp.py" || die "快照 23f 语法检查失败"
bash -n "$SNAP/19_scannetpp_convert.sh" || die "快照 19 语法检查失败"
echo "📸 快照: $SNAP"

echo "🚀 [19] ScanNet++ → $SP_FS  shards=$SP_SHARDS  stride=$SP_STRIDE  erode=$SP_ERODE  rgb_w=$SP_RGB_W  max_dist=$SP_MAX_DIST  limit=$SP_LIMIT  HEAD=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo na)"
export PYTHONUNBUFFERED=1
for ((k = 0; k < SP_SHARDS; k++)); do
    extra=()
    [ "$SP_LIMIT" != "0" ] && extra+=(--limit "$SP_LIMIT")
    ionice -c3 nohup "$E6_2_PY" "$SNAP/23f_prepare_scannetpp.py" --src "$SP_ROOT/data" --out "$SP_FS" \
        --splits-dir "$SP_ROOT/splits" --shard "$k/$SP_SHARDS" \
        --frame-stride "$SP_STRIDE" --erode-px "$SP_ERODE" --rgb-width "$SP_RGB_W" --max-dist "$SP_MAX_DIST" \
        --skip-existing "${extra[@]}" \
        > "$LOGD/23f_s$k.log" 2>&1 < /dev/null &
    echo "   ▶ shard $k/$SP_SHARDS pid $!"
done
echo "   ⏳ 全部完成后：bash $0 merge；查看：bash $0 status"