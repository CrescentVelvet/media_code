#!/usr/bin/env bash
# 14 号：UE 417 组（含 24-bit 深度）→ E6-2 训练契约。登录节点跑，按 archive 分 6 份并行（CPU + 磁盘）。
# 调用 finesplat/23i_prepare_ue_depth.py（契约与相机口径见其头注释）。
# 前置：原始包在 $DATASETS_DIR/ue_20261214_417/<archive>/<case>/（DATASETS.md §3，depths 已在服务器）。
#
# 用法：
#   bash dubai_h100/13_ue_convert.sh run         # 按 archive × UE_SHARDS 份并行（默认 6×4=24；SATA 是共享阵列，单请求延迟高，并发多一点才跑得动），nohup 后台；日志 $DATASETS_DIR/_convert_tmp/23i_*.log
#   bash dubai_h100/13_ue_convert.sh status      # 各份进度 + 是否仍在跑
#   bash dubai_h100/13_ue_convert.sh merge       # 全部结束后合并清单 → $UE_OUT/lists/train.txt，写 _PREP_DONE
#   UE_LIMIT=3 bash dubai_h100/13_ue_convert.sh run   # 每份只转前 3 个 case（对拍）
#   重跑 run 自动带 --skip-existing：只补失败 / 中断的 case（SATA 读错误 Errno 5 重试即可）
#   UE_CROP=1024 bash ... run                   # 裁底部居中方窗（默认 0 = 不裁，同 91 组全幅）
# 转完：merge → 70/02 号清单契约抽查 → 82 号尺度验收。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
UE_SRC="${UE_SRC:-$DATASETS_DIR/ue_20261214_417}"
UE_OUT="${UE_OUT:-$DATASETS_DIR/ue_417_fs}"
UE_CROP="${UE_CROP:-0}"
UE_DEPTH_SIZE="${UE_DEPTH_SIZE:-1024}"
UE_SHARDS="${UE_SHARDS:-4}"
UE_LIMIT="${UE_LIMIT:-0}"
LOGD="$DATASETS_DIR/_convert_tmp"; mkdir -p "$LOGD" "$UE_OUT/lists"
REPO="${REPO_DIR:-$(dirname "$SCRIPT_DIR")}"
cmd="${1:-run}"

# 正在跑的 23i python 进程数（只认 comm=python：pgrep -f 会被同一命令行里的字面量误匹配，比如 ssh bash -c 里带 23i 路径）
running_23i() {
    local n=0 p
    for p in $(pgrep -f "[2]3i_prepare_ue_depth.py" || true); do
        [ "$(cat "/proc/$p/comm" 2>/dev/null)" = "python" ] && n=$((n + 1))
    done
    echo "$n"
}

if [ "$cmd" = "status" ]; then
    running=$(running_23i)
    echo "🔍 [14] 23i 进程数：$running"
    done_n=$(cat "$UE_OUT"/part_*/split_report.csv 2>/dev/null | awk -F, 'NR>1' | wc -l)
    fail_n=$(cat "$UE_OUT"/part_*/split_report.csv 2>/dev/null | awk -F, '$2=="fail"' | wc -l)
    echo "   已出报告的 case：$done_n（fail $fail_n）"
    for log in "$LOGD"/23i_*_archive*.log; do
        [ -f "$log" ] || continue
        a="$(basename "$log" .log)"; a="${a#23i_}"
        last=$(grep -E "🚀|^\s+\[|✅|❌|🎉" "$log" 2>/dev/null | tail -2 | tr '\n' ' ')
        printf "  %-40s %s\n" "$a" "${last:-（无日志）}"
    done
    exit 0
fi

if [ "$cmd" = "merge" ]; then
    if [ "$(running_23i)" != "0" ]; then die "23i 仍在运行，先等它结束"; fi
    for log in "$LOGD"/23i_*_archive*.log; do
        grep -q "🎉 \[23i\] Done" "$log" 2>/dev/null || die "$log 没有 Done 标记"
    done
    # 按 scene_name 去重：尾段加速时正反进程可能在汇合点各转一份到不同 part 目录（内容相同）。
    # skip-existing 的分片清单会记录别的 part 目录里的路径，若那份重复产物后来被删，路径悬空 → 跳过并计数
    cat "$UE_OUT"/part_*/lists/train.txt | sort -u | "$E6_2_PY" -c '
import json, os, sys
seen = set()
missing = 0
for line in sys.stdin:
    p = line.strip()
    if not p:
        continue
    if not os.path.isfile(p):
        missing += 1
        continue
    s = json.load(open(p, encoding="utf-8"))["scene_name"]
    if s not in seen:
        seen.add(s); print(p)
print(f"   （悬空路径 {missing} 条已跳过）", file=sys.stderr)
' > "$UE_OUT/lists/train.txt"
    n=$(wc -l < "$UE_OUT/lists/train.txt")
    fail=$(cat "$UE_OUT"/part_*/split_report.csv | awk -F, '$2=="fail"' | wc -l)
    echo "✅ [14] 合并 $n case → $UE_OUT/lists/train.txt；split_report 中 fail $fail（重跑 run --skip-existing 可补）"
    date +%F_%T > "$UE_OUT/_PREP_DONE"
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status | merge）"
export PYTHONUNBUFFERED=1   # nohup 重定向时 python 默认块缓冲，日志会一直为空
[ -d "$UE_SRC" ] || die "缺 $UE_SRC"
echo "🚀 [14] UE 417 → $UE_OUT  crop $UE_CROP  depth-size $UE_DEPTH_SIZE  shards/archive $UE_SHARDS  limit $UE_LIMIT  HEAD=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo na)"
n=0
for arch in "$UE_SRC"/*_archive; do
    a="$(basename "$arch")"
    for ((k = 0; k < UE_SHARDS; k++)); do
        tag="$a"; extra=()
        if [ "$UE_SHARDS" -gt 1 ]; then tag="${a}_s$k"; extra=(--shard "$k/$UE_SHARDS"); fi
        nohup "$E6_2_PY" "$REPO/finesplat/23i_prepare_ue_depth.py" \
            --src "$UE_SRC" --out "$UE_OUT/part_$tag" --archives "$a" --crop-size "$UE_CROP" \
            --depth-size "$UE_DEPTH_SIZE" --limit "$UE_LIMIT" --skip-existing "${extra[@]}" \
            > "$LOGD/23i_$tag.log" 2>&1 &
        n=$((n + 1)); echo "  ▶ $tag pid $!"
    done
done
echo "   共 $n 份；日志：$LOGD/23i_*_archive*.log；全 Done 后：bash $0 merge"
