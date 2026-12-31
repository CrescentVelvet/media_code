#!/usr/bin/env bash
# 33 号：MVHumanNet++ 分卷 tar.gz 解压（登录节点后台；与 15 号下载配对）。
# 输入：$MVH_ROOT/raw/{main,depth,normal}/*.tar.gz.part_NNN（main 24 / depth 10 / normal 5 卷，按 000.. 顺序拼接）
# 输出：$MVH_ROOT/extracted/
#   main/  -> <split>/{test,train}/<id>/{images,masks}/cam_XX/<frame>.jpg|png + cameras/cam_XX/camera.npz
#            （tar --wildcards 只抽 images/masks/cameras，跳过 openpose/smplx 等 E6-2 不需要的文件以省时间）
#   depth/ -> data_lg/mvhuman_absdepth/<id>/depths/cam_XX/<frame>.exr（全抽）
#   normal/-> data_lg/mvhuman_normal_uint8/<id>/normal/cam_XX/<frame>.jpg（可选，默认不抽）
# 说明：tar.gz 是单个 gzip 流分卷，**不能用 gzip -dc 单独解某卷**；必须 cat 全部分卷后一次 tar -xzf - 顺序流式解压。
#
# 用法（登录节点）：
#   bash dubai_h100/33_mvhumannet_extract.sh run          # 默认 DJ 求 main+depth 同时后台解（各一条 tar 流）
#   bash dubai_h100/33_mvhumannet_extract.sh status       # 进程 / 已解出 id 数 / 日志末行
#   MVH_EXTRACT_SETS="main depth normal" bash ... run
#   可选 MVH_OUT=/... （默认 $MVH_ROOT/extracted）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
MVH_ROOT="${MVH_ROOT:-$DATASETS_DIR/mvhumannet_pp}"
RAW="$MVH_ROOT/raw"; OUT="${MVH_OUT:-$MVH_ROOT/extracted}"; LOGD="$MVH_ROOT/logs"; mkdir -p "$OUT" "$LOGD"
MVH_EXTRACT_SETS="${MVH_EXTRACT_SETS:-main depth}"
cmd="${1:-run}"
expected() { case "$1" in main) echo 24;; depth) echo 10;; normal) echo 5;; *) echo "?";; esac; }
part_prefix() { case "$1" in main) echo "main_data.tar.gz.part_";; depth) echo "absdepth.tar.gz.part_";; normal) echo "normal_unit8.tar.gz.part_";; esac; }
is_running() { local pf="$OUT/.extract_$1.pid"; [ -f "$pf" ] && kill -0 "$(cat "$pf" 2>/dev/null)" 2>/dev/null; }

if [ "$cmd" = "status" ]; then
    echo "🔍 [33] MVHumanNet++ 解压  out=$OUT"
    for s in main depth normal; do
        if is_running "$s"; then st="🔄 运行中(pid $(cat "$OUT/.extract_$s.pid"))"; else st="⏹ 停止/结束"; fi
        n=0
        if [ "$s" = "main" ]; then
            n=$(( $(ls "$OUT/main/test" 2>/dev/null | wc -l) + $(ls "$OUT/main/train" 2>/dev/null | wc -l) ))
            echo "  main   $st   已解出 id: $n（test $(ls "$OUT/main/test" 2>/dev/null | wc -l) + train $(ls "$OUT/main/train" 2>/dev/null | wc -l)）"
        elif [ "$s" = "depth" ]; then
            n=$(ls "$OUT/depth/data_lg/mvhuman_absdepth" 2>/dev/null | wc -l)
            echo "  depth  $st   已解出 id: $n"
        else
            n=$(ls "$OUT/normal/data_lg/mvhuman_normal_uint8" 2>/dev/null | wc -l)
            echo "  normal $st   已解出 id: $n"
        fi
        [ -f "$LOGD/extract_$s.log" ] && echo "     log: $LOGD/extract_$s.log ($(stat -c %s "$LOGD/extract_$s.log" 2>/dev/null) bytes)  末行: $(tail -1 "$LOGD/extract_$s.log" 2>/dev/null | cut -c1-110)"
    done
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status）"
for s in $MVH_EXTRACT_SETS; do
    [ -d "$OUT/$s" ] || mkdir -p "$OUT/$s"
    base="$RAW/$s/$(part_prefix "$s")"
    have=0; [ -d "$RAW/$s" ] && have=$(ls "$RAW/$s" 2>/dev/null | grep -c "^$(part_prefix "$s")[0-9][0-9][0-9]$")
    exp=$(expected "$s")
    [ "$have" = "$exp" ] || die "$s 分卷不齐：$have / $exp（先 15 号 download 完）"
    inc=$(ls "$RAW/$s" 2>/dev/null | grep -c '\.incomplete$')
    [ "$inc" = "0" ] || die "$s 仍有 $inc 个 .incomplete（下载未完成）"
    if is_running "$s"; then echo "⏭️ $s 已在解压（pid $(cat "$OUT/.extract_$s.pid")），跳过"; continue; fi
    log="$LOGD/extract_$s.log"; : > "$log"
    # 注意：后台进程不再读取本脚本文件，内联命令本身即快照；stdin 必须重定向 /dev/null
    pfx="$(part_prefix "$s")"
    if [ "$s" = "main" ]; then
        nohup bash -c 'set -o pipefail; cat "$1/$3/$4"* | tar -xzf - -C "$2/main" --wildcards "*/cameras/*" "*/images/*" "*/masks/*" --checkpoint=200000 --checkpoint-action=echo' _ "$RAW" "$OUT" "$s" "$pfx" > "$log" 2>&1 < /dev/null &
    else
        nohup bash -c 'set -o pipefail; cat "$1/$3/$4"* | tar -xzf - -C "$2/$3" --checkpoint=200000 --checkpoint-action=echo' _ "$RAW" "$OUT" "$s" "$pfx" > "$log" 2>&1 < /dev/null &
    fi
    echo $! > "$OUT/.extract_$s.pid"
    echo "🚀 [33] $s 开始解压 pid $! → $OUT/$s  日志 $log"
done