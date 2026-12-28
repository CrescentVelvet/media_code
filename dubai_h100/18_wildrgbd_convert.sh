#!/usr/bin/env bash
# 18 号：WildRGB-D → E6-2 训练契约（调 finesplat/23j_prepare_wildrgbd.py），新路径薄壳。登录节点 CPU，按场景分片并行。
# 前置：WildRGB-D 解压出 $WR_ROOT/data/<cat>/scenes/scene_* 或旧 $WR_ROOT/data/<cat>/<cat>/scenes/scene_*（已解压类别自动纳入，WR_CATS 可筛选）
#   解压完成后重跑 run --skip-existing 即补上）。
#
# 用法：
#   bash dubai_h100/18_wildrgbd_convert.sh run          # WR_SHARDS=16 份并行 nohup，日志 $WR_FS/_convert_tmp/23j_s*.log
#   bash dubai_h100/18_wildrgbd_convert.sh status       # 各分片进度、已完成场景数、进程数
#   bash dubai_h100/18_wildrgbd_convert.sh merge        # 全部结束后合并 lists/train_*.txt → lists/train.txt（去重），val 同理；写 _PREP_DONE
#   WR_STRIDE=3 WR_ERODE=2 WR_CATS=razor bash ... run   # 抽帧步长 / 腐蚀像素 / 只转指定类别
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
WR_ROOT="${WR_ROOT:-$DATASETS_DIR/wildrgbd}"
WR_FS="${WR_FS:-$DATASETS_DIR/wildrgbd_fs}"
WR_SHARDS="${WR_SHARDS:-16}"
WR_STRIDE="${WR_STRIDE:-3}"
WR_ERODE="${WR_ERODE:-2}"
WR_CATS="${WR_CATS:-}"
LOGD="$WR_FS/_convert_tmp"; mkdir -p "$LOGD" "$WR_FS/lists"
REPO="${REPO_DIR:-$(dirname "$SCRIPT_DIR")}"
cmd="${1:-run}"
running_23j() { local n=0 p; for p in $(pgrep -f "[2]3j_prepare_wildrgbd.py" || true); do [ "$(cut -c1-6 "/proc/$p/comm" 2>/dev/null)" = "python" ] && n=$((n + 1)); done; echo "$n"; }

if [ "$cmd" = "status" ]; then
    echo "🔍 [18] WildRGB-D 转换  进程：$(running_23j)   已完成场景：$(find "$WR_FS" -maxdepth 3 -name opencv_cameras.json 2>/dev/null | wc -l)   体积：$(du -sh "$WR_FS" 2>/dev/null | cut -f1)"
    for log in "$LOGD"/23j_s*.log; do [ -f "$log" ] && echo "   $(basename "$log"): $(grep -E '^\s+\[|✅|🎉|❌' "$log" | tail -1 | cut -c1-90)"; done
    exit 0
fi
if [ "$cmd" = "merge" ]; then
    [ "$(running_23j)" = "0" ] || die "23j 仍在运行，先等它结束"
    want_logs=$(ls "$LOGD"/23j_s*.log 2>/dev/null | wc -l)
    [ "$want_logs" -gt 0 ] || die "找不到 $LOGD/23j_s*.log"
    ok_logs=$(grep -l "✅ 清单" "$LOGD"/23j_s*.log 2>/dev/null | wc -l)
    [ "$ok_logs" = "$want_logs" ] || die "分片未全部完成（含 ✅ 清单 $ok_logs/$want_logs）"
    for name in train val; do
        cat "$WR_FS"/lists/${name}_*of*.txt 2>/dev/null | sort -u > "$WR_FS/lists/$name.txt"
        echo "   lists/$name.txt: $(wc -l < "$WR_FS/lists/$name.txt") 行"
    done
    date +%F_%T > "$WR_FS/_PREP_DONE"
    echo "✅ [18] 合并完成 → $WR_FS/lists/{train,val}.txt"
    exit 0
fi
[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status | merge）"
[ -d "$WR_ROOT/data" ] || die "缺 $WR_ROOT/data（先跑 17 号解压）"
cats=""
for d in "$WR_ROOT"/data/*/*/scenes "$WR_ROOT"/data/*/scenes; do
    [ -d "$d" ] || continue
    c="$(basename "$(dirname "$d")")"
    cats="$cats,$c"
done
cats="$(printf '%s\n' "$cats" | tr ',' '\n' | awk 'NF' | sort -u | paste -sd, -)"
if [ -n "$WR_CATS" ]; then
    out=""; IFS=',' read -ra want <<< "$WR_CATS"
    for w in "${want[@]}"; do case ",$cats," in *",$w,"*) out="$out,$w";; esac; done
    cats="${out#,}"
fi
[ -n "$cats" ] || die "没有已解压的类别"
echo "🚀 [18] WildRGB-D → $WR_FS  cats=[$cats]  shards=$WR_SHARDS  stride=$WR_STRIDE  erode=$WR_ERODE  HEAD=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo na)"
export PYTHONUNBUFFERED=1
for ((k = 0; k < WR_SHARDS; k++)); do
    nohup "$E6_2_PY" "$REPO/finesplat/23j_prepare_wildrgbd.py" --src "$WR_ROOT/data" --out "$WR_FS" --cats "$cats" \
        --shard "$k/$WR_SHARDS" --frame-stride "$WR_STRIDE" --erode-px "$WR_ERODE" --skip-existing \
        > "$LOGD/23j_s$k.log" 2>&1 &
done
echo "   ▶ $WR_SHARDS 份已启动；日志 $LOGD/23j_s*.log；全 Done 后：bash $0 merge"
