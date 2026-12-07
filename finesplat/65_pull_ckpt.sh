#!/usr/bin/env bash
# 65 号：高丢包链路的并行分块下载（支持断点续传）
#
# 背景：到 H100 的链路 RTT ~175ms，丢包会恶化到 60%+。此时单连接只有 ~2KB/s，
# 瓶颈是"连接数 × RTT × 丢包重传"，不是带宽。实测吞吐随并发近似线性上升：
#   并发 1 → 2KB/s、16 → 155KB/s、32 → 156KB/s、48 → 366KB/s、64 → 401KB/s
# 因此用 48 并发 + 2MB 分块（块太大在丢包下次次传不完，重试成本高）。
#
# 用法:
#   bash 65_pull_ckpt.sh <远端路径> <输出文件名> [chunk_bytes] [parallel] [dest_dir]
#   bash 65_pull_ckpt.sh /data/.../ckpt_0000000000045000_ema.pt ckpt_0000000000045000_ema.pt
#
# 断点续传：中断后重跑会自动跳过已完成块。
# ⚠️ 坑：ssh 必须写明主机名，漏写会把 "dd if=..." 当成主机名，
#    报 hostname contains invalid characters 且静默返回 0 字节，很容易误判成链路问题。
set -o pipefail
REMOTE="${1:?need remote path}"
OUTNAME="${2:?need out name}"
CH="${3:-2097152}"
PAR="${4:-48}"
DEST="${5:-${DEST:-/mnt/d/output/model/finesplat}}"

PART="$DEST/.part_$OUTNAME"
mkdir -p "$DEST" "$PART"

# ⚠️ 这一步也要重试。链路对 h100 是**时通时断**（banner exchange / connection reset
# 轮着来），单次 stat 失败很常见；2026-12-07 就因此把一次完整可用的下载判成
# "取不到远端大小"直接退出，断点续传连第一块都没开始下。
# 12 次重试×2s 覆盖了本机实测的最大中断时长（约 20s）。
SIZE=""
for _a in $(seq 1 12); do
    SIZE=$(ssh -n -o BatchMode=yes -o ConnectTimeout=15 h100 "stat -c%s $REMOTE" 2>/dev/null)
    case "$SIZE" in ''|*[!0-9]*) SIZE=""; sleep 2 ;; *) break ;; esac
done
if [ -z "$SIZE" ]; then
    echo "❌ 取不到远端大小（已重试 12 次；检查 ssh 主机名与路径）"
    exit 1
fi
N=$(((SIZE + CH - 1) / CH))
echo "远端 $SIZE bytes  chunk=$CH  并发=$PAR  共 $N 块"

done_n=$(find "$PART" -name 'c.*' -size ${CH}c 2>/dev/null | wc -l)
echo "已完成 $done_n / $N，断点续传"

# ⚠️ 不要用 `export -f` + `xargs bash -c`：本会话环境变量极多（工具注入的
# PATH/PYTHON*/代理等上百个），`export -f` 会把整份函数与 env 塞进每个子进程的
# 环境块，触发 `xargs: environment is too large for exec`，731 块一块都没下。
# 改为写一个独立 worker 脚本，参数走位置参数、环境用 `env -i` 清空后只留必需项。
WORKER="$PART/.worker.sh"
cat > "$WORKER" <<'WORKER_EOF'
#!/usr/bin/env bash
# 单块拉取 worker：$1=块号。参数全部从位置参数/文件读取，不依赖父进程环境。
i="$1"
PART="$2"; CH="$3"; SIZE="$4"; REMOTE="$5"
o=$((i * CH)); l=$CH
if [ $((o + l)) -gt "$SIZE" ]; then l=$((SIZE - o)); fi
out="$PART/c.$i"
if [ -s "$out" ] && [ "$(stat -c%s "$out")" -eq "$l" ]; then exit 0; fi
for a in 1 2 3 4 5 6 7 8 9 10 11 12; do
    ssh -n -o BatchMode=yes -o Compression=no -o ConnectTimeout=15 h100 \
        "dd if=$REMOTE bs=64k skip=$((o / 65536)) count=$(((l + 65535) / 65536)) 2>/dev/null" \
        > "$out" 2>/dev/null
    sz=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$sz" -eq "$l" ]; then exit 0; fi
    rm -f "$out"; sleep 1
done
echo "FAIL $i"
exit 1
WORKER_EOF
chmod +x "$WORKER"

TODO=/tmp/todo_$$.txt
: > "$TODO"
for i in $(seq 0 $((N - 1))); do
    f="$PART/c.$i"; o=$((i * CH)); l=$CH
    if [ $((o + l)) -gt "$SIZE" ]; then l=$((SIZE - o)); fi
    if [ -s "$f" ] && [ "$(stat -c%s "$f")" -eq "$l" ]; then continue; fi
    echo "$i" >> "$TODO"
done
todo=$(wc -l < "$TODO")
echo "本次需拉 $todo 块"
# ⚠️ `env -i` 必须套在 **xargs 自己**外面，不能只套在被它 fork 的 bash 上。
# 本会话有 251 个环境变量（30KB），xargs 启动时会把这整份环境带给每个子进程，
# 在 fork 阶段就报 `environment is too large for exec`，子进程里再 env -i 来不及。
# 2026-12-07 两次踩到：第一次是 export -f 装箱，第二次是 env -i 位置不对。
# 清空后只保留 ssh 必需的 PATH 与 HOME（HOME 用于读 ~/.ssh/config 与私钥）。
[ "$todo" -gt 0 ] && env -i PATH=/usr/bin:/bin HOME="$HOME" \
    xargs -P "$PAR" -I{} bash "$WORKER" {} "$PART" "$CH" "$SIZE" "$REMOTE" < "$TODO"
rm -f "$TODO"

got=0
for i in $(seq 0 $((N - 1))); do
    f="$PART/c.$i"; o=$((i * CH)); l=$CH
    if [ $((o + l)) -gt "$SIZE" ]; then l=$((SIZE - o)); fi
    if [ -s "$f" ] && [ "$(stat -c%s "$f")" -eq "$l" ]; then got=$((got + 1)); fi
done
echo "完成 $got / $N"
if [ "$got" -ne "$N" ]; then
    echo "⚠️ 缺 $((N - got)) 块，重跑本脚本会续传"
    exit 2
fi

echo "拼接..."
TMPOUT="$DEST/.concat_$OUTNAME"
( for i in $(seq 0 $((N - 1))); do cat "$PART/c.$i"; done ) > "$TMPOUT" || exit 3
sz=$(stat -c%s "$TMPOUT")
if [ "$sz" -ne "$SIZE" ]; then echo "❌ 大小不符 $sz != $SIZE"; rm -f "$TMPOUT"; exit 4; fi
mv "$TMPOUT" "$DEST/$OUTNAME"
echo "sha256_partial 请用 63 号脚本核对，全量 sha256: $(sha256sum "$DEST/$OUTNAME" | cut -d' ' -f1)"
rm -rf "$PART"
echo "✅ $DEST/$OUTNAME"
