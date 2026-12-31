#!/usr/bin/env bash
# 34 号：MVHumanNet++（解压产物）→ E6-2 训练契约（调 finesplat/23k_prepare_mvhumannet.py）。
# 前置：bash dubai_h100/33_mvhumannet_extract.sh run 完成（extracted/main 与 extracted/depth 就位）。
# 口径：每个 (id, frame) 时间点 = 一个场景（16 机位 16 帧，json 带 frame_window_mode="random"）；
#   深度 exr → 默认视为 z 深度转射线距离（以 23k --audit 实测为准，用 MVH_DEPTH_SEM 切换 z/ray）；npy 默认 768² float16。
#
# 用法（登录节点，CPU）：
#   bash dubai_h100/34_mvhumannet_convert.sh run      # MVH_SPLITS=train 默认；16 分片 nohup + ionice -c3
#   MVH_SPLITS=test bash dubai_h100/34_mvhumannet_convert.sh run
#   bash dubai_h100/34_mvhumannet_convert.sh status   # 各 split 已完成场景 / 日志
#   bash dubai_h100/34_mvhumannet_convert.sh merge    # 合并 {train,test}_*of*.txt → *.txt，写 _PREP_DONE
#   MVH_LIMIT=1 MVH_SHARDS=1 bash ... run             # 单场景冒烟
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
MVH_ROOT="${MVH_ROOT:-$DATASETS_DIR/mvhumannet_pp}"
MVH_EXTRACT_DIR="${MVH_EXTRACT_DIR:-$MVH_ROOT/extracted}"
MVH_FS="${MVH_FS:-$DATASETS_DIR/mvhumannet_fs}"
MVH_SPLITS="${MVH_SPLITS:-train}"
MVH_SHARDS="${MVH_SHARDS:-16}"
MVH_DEPTH_SIZE="${MVH_DEPTH_SIZE:-768}"
MVH_RGB_SIZE="${MVH_RGB_SIZE:-768}"
MVH_MAX_DIST="${MVH_MAX_DIST:-10}"
MVH_DEPTH_SEM="${MVH_DEPTH_SEM:-z}"
MVH_ERODE="${MVH_ERODE:-0}"
MVH_LIMIT="${MVH_LIMIT:-0}"
MVH_IDS="${MVH_IDS:-}"
LOGD="$MVH_FS/_convert_tmp"; mkdir -p "$LOGD" "$MVH_FS/lists"
REPO="${REPO_DIR:-$(dirname "$SCRIPT_DIR")}"
cmd="${1:-run}"
running_23k() { local n=0 p; for p in $(pgrep -f "[2]3k_prepare_mvhumannet.py" || true); do [ "$(cut -c1-6 "/proc/$p/comm" 2>/dev/null)" = "python" ] && n=$((n + 1)); done; echo "$n"; }

if [ "$cmd" = "status" ]; then
    echo "🔍 [34] MVHumanNet++ 转换  进程：$(running_23k)"
    for s in $(echo "$MVH_SPLITS" | tr ',' ' '); do
        echo "   $s: 已存在场景 $(ls "$MVH_FS/$s" 2>/dev/null | wc -l)  清单文件 $(ls "$MVH_FS/lists/${s}"_*.txt 2>/dev/null | wc -l)"
    done
    for log in "$LOGD"/23k_s*.log; do [ -f "$log" ] && echo "   $(basename "$log"): $(tail -1 "$log" | cut -c1-110)"; done
    exit 0
fi

if [ "$cmd" = "merge" ]; then
    [ "$(running_23k)" = "0" ] || die "23k 仍在运行，先等它结束"
    want_logs=$(ls "$LOGD"/23k_s*.log 2>/dev/null | wc -l)
    [ "$want_logs" -gt 0 ] || die "找不到 $LOGD/23k_s*.log"
    ok_logs=$(grep -l "✅ 清单" "$LOGD"/23k_s*.log 2>/dev/null | wc -l)
    [ "$ok_logs" = "$want_logs" ] || die "分片未全部完成（含 ✅ 清单 $ok_logs/$want_logs）"
    for name in $(echo "$MVH_SPLITS" | tr ',' ' '); do
        cat "$MVH_FS"/lists/${name}_*of*.txt 2>/dev/null | sort -u > "$MVH_FS/lists/$name.txt"
        echo "   lists/$name.txt: $(wc -l < "$MVH_FS/lists/$name.txt") 行"
    done
    date +%F_%T > "$MVH_FS/_PREP_DONE"
    echo "✅ [34] 合并完成 → $MVH_FS/lists/{$MVH_SPLITS}.txt"
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status | merge）"
[ -d "$MVH_EXTRACT_DIR/main" ] || die "缺 $MVH_EXTRACT_DIR/main（先 33 号解压）"
[ -d "$MVH_EXTRACT_DIR/depth" ] || die "缺 $MVH_EXTRACT_DIR/depth（先 33 号解压）"

SNAP="$LOGD/snap_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$SNAP"
cp "$REPO/finesplat/23k_prepare_mvhumannet.py" "$SNAP/23k_prepare_mvhumannet.py" || die "快照 23k 失败"
cp "$REPO/finesplat/23g_prepare_blendedmvs.py" "$SNAP/23g_prepare_blendedmvs.py" || die "快照 23g 失败"
cp "$SCRIPT_DIR/34_mvhumannet_convert.sh" "$SNAP/34_mvhumannet_convert.sh" || die "快照 34 失败"
"$E6_2_PY" -m py_compile "$SNAP/23k_prepare_mvhumannet.py" || die "快照 23k 语法检查失败"
bash -n "$SNAP/34_mvhumannet_convert.sh" || die "快照 34 语法检查失败"
echo "📸 快照: $SNAP"

echo "🚀 [34] MVHumanNet++ → $MVH_FS  splits=$MVH_SPLITS  shards=$MVH_SHARDS  depth_sem=$MVH_DEPTH_SEM  rgb_size=$MVH_RGB_SIZE  depth_size=$MVH_DEPTH_SIZE  max_dist=$MVH_MAX_DIST  HEAD=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo na)"
export PYTHONUNBUFFERED=1
for ((k = 0; k < MVH_SHARDS; k++)); do
    extra=()
    [ "$MVH_LIMIT" != "0" ] && extra+=(--limit "$MVH_LIMIT")
    [ -n "$MVH_IDS" ] && extra+=(--ids "$MVH_IDS")
    ionice -c3 nohup "$E6_2_PY" "$SNAP/23k_prepare_mvhumannet.py" --root "$MVH_EXTRACT_DIR" --out "$MVH_FS" \
        --splits "$MVH_SPLITS" --shard "$k/$MVH_SHARDS" --skip-existing \
        --depth-semantics "$MVH_DEPTH_SEM" --depth-size "$MVH_DEPTH_SIZE" --rgb-size "$MVH_RGB_SIZE" --max-dist "$MVH_MAX_DIST" --erode-px "$MVH_ERODE" \
        "${extra[@]}" > "$LOGD/23k_s$k.log" 2>&1 < /dev/null &
    echo "   ▶ shard $k/$MVH_SHARDS pid $!"
done
echo "   ⏳ 全部完成后：bash $0 merge；查看：bash $0 status"