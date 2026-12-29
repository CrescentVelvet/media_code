#!/usr/bin/env bash
# 17 号：WildRGB-D 分卷 zip 解压薄壳（新路径），复用 canada_h100/68_wildrgbd_extract.sh（按序拼接分卷 + python zipfile
# 逐文件 CRC 校验，成功后删该类分卷）。68 号串行，这里按类别分给 WR_WORKERS 个 worker 并行；已解压的类别自动跳过。
#
# 用法（登录节点）：
#   bash dubai_h100/17_wildrgbd_extract.sh run       # WR_WORKERS=4 个 nohup worker，日志 $WR_ROOT/logs/extract_w*.log
#   bash dubai_h100/17_wildrgbd_extract.sh status    # 已解压类别 / 待解压类别 / 体积 / 进程
#   bash dubai_h100/17_wildrgbd_extract.sh repair    # 对日志里「合并失败」的类别做分卷读测试，删坏块并调 16 号补下
#   可选：WR_WORKERS=4  KEEP_PARTS=1（解压后保留分卷，默认删）
# 产物：$WR_ROOT/data/<cat>/<cat>/scenes/scene_XXX/{rgb,masks,depth}/NNNNN.png + cam_poses.txt + metadata；顶层 nvs_list.json / types.json
# ⚠️ 68 号用系统 python3 解压（节点无 unzip）；每类峰值空间 ≈ 分卷 + 合并 zip + 产物 ≈ 2.3×该类分卷，4 worker 约 600 GB 瞬时。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
WR_ROOT="${WR_ROOT:-$DATASETS_DIR/wildrgbd}"
PARTS="$WR_ROOT/parts"; OUT="$WR_ROOT/data"; LOGD="$WR_ROOT/logs"; mkdir -p "$OUT" "$LOGD"
DL68="${REPO_DIR:-$(dirname "$SCRIPT_DIR")}/canada_h100/68_wildrgbd_extract.sh"
WR_WORKERS="${WR_WORKERS:-4}"
cmd="${1:-run}"

done_cat() { [ -d "$OUT/$1/scenes" ] || [ -d "$OUT/$1/$1/scenes" ]; }
pending() {  # 有分卷、且还没解压出 scenes 的类别（兼容 <cat>/scenes 与 <cat>/<cat>/scenes 两种布局）
    for f in "$PARTS"/*.zip; do
        [ -f "$f" ] || continue
        c="$(basename "$f" .zip)"
        case "$c" in *-full) continue ;; esac   # <cat>-full.zip 是 68 号的中间合并文件，不是类别
        done_cat "$c" || echo "$c"
    done | sort
}

if [ "$cmd" = "status" ]; then
    running=0
    for p in $(pgrep -f "[6]8_wildrgbd_extract.sh" || true); do [ "$(cut -c1-4 "/proc/$p/comm" 2>/dev/null)" = "bash" ] && running=$((running + 1)); done
    done_n=0; for d in "$OUT"/*/; do [ -d "$d" ] && done_cat "$(basename "$d")" && done_n=$((done_n + 1)); done
    echo "🔍 [17] WildRGB-D 解压  worker 进程：$running   已解压类别：$done_n   分卷文件：$(ls "$PARTS" 2>/dev/null | wc -l) 个"
    echo "   待解压：$(pending | tr '\n' ' ')"
    echo "   产物：$OUT；日志：$LOGD/extract_w*.log"
    for f in "$LOGD"/extract_w*.log; do [ -f "$f" ] && echo "   $(basename "$f"): $(grep -E '✅|❌|⏳' "$f" | tail -1 | cut -c1-90)"; done
    exit 0
fi

# repair：解压报「合并失败 <cat>」的类别，分卷里多半有 SATA 坏块（大小与清单一致、读失败）。
#   逐个分卷读测试 → 删掉读失败的 → 调 16 号补下（14 号按大小跳过其余文件）→ 补下完成后重跑 run 解压。
if [ "$cmd" = "repair" ]; then
    failed=$(grep -hoE "合并失败 [A-Za-z_]+" "$LOGD"/extract_w*.log 2>/dev/null | awk '{print $2}' | sort -u)
    [ -n "$failed" ] || { echo "✅ 日志里没有合并失败的类别"; exit 0; }
    echo "🔧 [17] 读测试失败类别的分卷：$failed"
    bad=()
    for c in $failed; do
        for f in "$PARTS"/"$c".z* "$PARTS"/"$c".zip; do
            [ -f "$f" ] || continue
            if python3 -c '
import sys
try:
    with open(sys.argv[1], "rb") as r:
        while r.read(256 << 20):
            pass
    sys.exit(0)
except OSError as e:
    print("   ❌", sys.argv[1].split("/")[-1], e); sys.exit(1)
' "$f"; then echo "   ✅ $(basename "$f")"; else rm -f "$f"; bad+=("$(basename "$f")"); fi
        done
    done
    if [ ${#bad[@]} -gt 0 ]; then
        echo "   已删坏分卷：${bad[*]} → 调 16 号补下"
        bash "$SCRIPT_DIR/16_wildrgbd_download.sh" run | tail -1
    fi
    exit 0
fi
[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status）"
[ -f "$DL68" ] || die "缺 $DL68"
[ -d "$PARTS" ] || die "缺 $PARTS"
mapfile -t cats < <(pending)
[ ${#cats[@]} -gt 0 ] || { echo "✅ 没有待解压类别"; exit 0; }
n=${#cats[@]}; [ "$WR_WORKERS" -gt "$n" ] && WR_WORKERS=$n
ZIPENV="${ZIPENV:-$SHARE_ROOT/envs/zipenv/bin}"
if [ -x "$ZIPENV/zip" ] && [ -x "$ZIPENV/unzip" ]; then
    export ZIP_BIN="${ZIP_BIN:-$ZIPENV/zip}" UNZIP_BIN="${UNZIP_BIN:-$ZIPENV/unzip}"
else
    warn "未找到 $ZIPENV/{zip,unzip}；68 号会退回 python 拼接（分卷会 CRC 全失败）"
fi
echo "🚀 [17] WildRGB-D 解压 $n 类 → $OUT，$WR_WORKERS 个 worker（每类成功后删分卷，KEEP_PARTS=${KEEP_PARTS:-0}，zip=${ZIP_BIN:-none}）"
for ((w = 0; w < WR_WORKERS; w++)); do
    mine=(); for ((i = w; i < n; i += WR_WORKERS)); do mine+=("${cats[$i]}"); done
    log="$LOGD/extract_w$w.log"
    WR_ROOT="$WR_ROOT" KEEP_PARTS="${KEEP_PARTS:-0}" nohup bash "$DL68" "${mine[@]}" >> "$log" 2>&1 < /dev/null &
    echo "  ▶ worker $w pid $!  类别 ${#mine[@]}：${mine[*]:0:6}…"
done
