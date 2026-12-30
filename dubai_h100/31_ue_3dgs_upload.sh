#!/usr/bin/env bash
# 31 号：本机 F:\UE_3DGS_Render_002 → 蓝区 H100 共享盘（经 hq_jump 跳板，rsync 断点续传；WSL 里跑）。
#
# 目的目录：$SHARE_ROOT/datasets/ue_3dgs_render_002/parts/<archive>.zip
#   - 数据直接写 H100 共享盘（/share_data/...）；跳板机只做 SSH 端口转发，不落盘。
#   - 单流速度受本机宽带上行限制（实测 1.3–1.7 MB/s，并发无收益）；本脚本只开一条连接。
#   - 可反复重跑：远端已有且大小一致的文件跳过；未传完的 *.part 由 rsync --append-verify 接着补。
#   - 先传小 zip（体积升序，UE_ORDER=name 可按名字）；22 B 的空 zip 自动跳过；全部完成后写 ../_UPLOAD_DONE。
#   - rsync --append-verify 在续传完成后校验整文件校验和；远端大小 == 本地大小才 mv .part → 正式文件。
#
# 用法（WSL 或 Windows: wsl -e bash /mnt/c/code/media_code/dubai_h100/31_ue_3dgs_upload.sh）：
#   bash /mnt/c/code/media_code/dubai_h100/31_ue_3dgs_upload.sh
# 环境变量：
#   UE_SRC=/mnt/d/dataset/训练数据/UE_3DGS_Render_002  UE_DST=$DATASETS_DIR/ue_3dgs_render_002/parts  H100_SSH=hq_h100
#   UE_ORDER=size|name  UE_TIMEOUT=180（rsync --timeout 秒）  UE_MAX_RETRY=200
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

SRC="${UE_SRC:-/mnt/d/dataset/训练数据/UE_3DGS_Render_002}"  # 2026-12-30 从 F: 移到 D:\dataset\训练数据\
DST="${UE_DST:-$DATASETS_DIR/ue_3dgs_render_002/parts}"
HOST_="${H100_SSH:-hq_h100}"
ORDER="${UE_ORDER:-size}"
RSTIMEOUT="${UE_TIMEOUT:-180}"
MAX_RETRY="${UE_MAX_RETRY:-200}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o Compression=no)
RSYNC_SSH="ssh ${SSH_OPTS[*]}"
log() { echo "[$(date '+%F %T')] $*"; }
log_err() { echo "[$(date '+%F %T')] $*" >&2; }
is_int() { [[ "$1" =~ ^-?[0-9]+$ ]]; }
ssh_run() { ssh "${SSH_OPTS[@]}" "$HOST_" "$@"; }

# 连不上就退避重试；只用于「必须拿到输出」的远端命令（stat 用 `|| echo -1` 保证有输出）
ssh_wait() {
    local cmd="$1" out wait=15 i=0
    while :; do
        out=$(ssh_run "$cmd" 2>/dev/null)
        if [ $? -eq 0 ]; then printf '%s' "$out"; return 0; fi
        i=$((i + 1)); log_err "  ⚠️ ssh 失败（第 $i 次），${wait}s 后重试"; sleep "$wait"
        wait=$((wait * 2)); [ "$wait" -gt 300 ] && wait=300
    done
}

[ -d "$SRC" ] || { echo "❌ 缺源目录: $SRC"; exit 1; }
shopt -s nullglob
all=("$SRC"/*.zip)
[ ${#all[@]} -gt 0 ] || { echo "❌ $SRC 下没有 zip"; exit 1; }
if [ "$ORDER" = "name" ]; then
    mapfile -t files < <(printf '%s\n' "${all[@]}" | sort)
else
    mapfile -t files < <(for f in "${all[@]}"; do printf '%s\t%s\n' "$(stat -c %s "$f")" "$f"; done | sort -n | cut -f2-)
fi
total=${#files[@]}
log "🚀 UE_3DGS_Render_002 → $HOST_:$DST  ($total 个 zip，order=$ORDER)"

while :; do out=$(ssh_wait "mkdir -p '$DST' && rm -f '$DST/../_UPLOAD_DONE' && echo OK"); [ -n "$out" ] && break; done
log "远端目录就绪: $DST"

round=0
while :; do
    round=$((round + 1))
    done_n=0; skip_n=0; empty_n=0; fail_n=0; byte_done=0
    t_all=$(date +%s)
    idx=0
    for f in "${files[@]}"; do
        idx=$((idx + 1))
        base=$(basename "$f")
        [ -f "$f" ] || { log "❌ 源文件不见了：$f（移动盘/U 盘断开了？）"; exit 2; }
        lsize=$(stat -c %s "$f")
        if [ "$lsize" -lt 1024 ]; then
            log "[$idx/$total] ⏭️ 跳过空包 $base（${lsize} B）"
            empty_n=$((empty_n + 1)); continue
        fi
        rfinal=$(ssh_wait "stat -c %s '$DST/$base' 2>/dev/null || echo -1")
        is_int "$rfinal" || { log "❌ rfinal 非数字: [$rfinal]"; exit 1; }
        if [ "$rfinal" = "$lsize" ]; then
            log "[$idx/$total] ✅ 已存在且大小一致，跳过 $base"
            skip_n=$((skip_n + 1)); byte_done=$((byte_done + lsize)); continue
        fi
        if [ -n "$rfinal" ] && [ "$rfinal" != "-1" ]; then
            if [ "$rfinal" -lt "$lsize" ]; then
                log "⚠️ 远端 $base 只有 $rfinal < $lsize，改名为 .part 续传"
                ssh_wait "mv -f '$DST/$base' '$DST/$base.part' && echo OK" >/dev/null
            else
                log "⚠️ 远端 $base 大于本地（$rfinal > $lsize），删除重传"
                ssh_wait "rm -f '$DST/$base' && echo OK" >/dev/null
            fi
        fi
        part="$DST/$base.part"
        cur=$(ssh_wait "stat -c %s '$part' 2>/dev/null || echo 0")
        is_int "$cur" || { log "❌ cur 非数字: [$cur]"; exit 1; }
        if [ "$cur" -gt "$lsize" ]; then
            log "⚠️ .part 过大（$cur > $lsize），删除重传"
            ssh_wait "rm -f '$part' && echo OK" >/dev/null; cur=0
        fi
        retry=0; backoff=15; last="$cur"; t1=$(date +%s)
        ok=0
        while :; do
            [ -f "$f" ] || { log "❌ 源文件在传输中断开：$f；已保留 $part，接回盘后重跑续传"; exit 2; }
            if [ "$cur" = "$lsize" ]; then ok=1; break; fi
            pct=$(awk -v a="$cur" -v b="$lsize" 'BEGIN{printf "%.1f", a*100.0/b}')
            log "[$idx/$total] ⬆️ $base：$((cur / 1048576))/$((lsize / 1048576)) MiB（${pct}%）"
            rsync --append-verify --partial --timeout="$RSTIMEOUT" -e "$RSYNC_SSH" "$f" "$HOST_:$part"
            rc=$?
            cur=$(ssh_wait "stat -c %s '$part' 2>/dev/null || echo 0")
        is_int "$cur" || { log "❌ cur 非数字: [$cur]"; exit 1; }
            if [ "$rc" -eq 0 ] && [ "$cur" = "$lsize" ]; then ok=1; break; fi
            if [ "$cur" -gt "$last" ]; then
                retry=0; backoff=15; last="$cur"
                log "  ⚠️ rsync rc=$rc，但已收到 $((cur / 1048576))/$((lsize / 1048576)) MiB；立即续传"
            else
                retry=$((retry + 1))
                if [ "$retry" -gt "$MAX_RETRY" ]; then
                    log "❌ $base 连续 $retry 次无进展，本轮放弃（稍后自动重扫续传）"; break
                fi
                log "  ⚠️ 无进展（rc=$rc，cur=$cur），${backoff}s 后重试（$retry/$MAX_RETRY）"
                sleep "$backoff"; backoff=$((backoff * 2)); [ "$backoff" -gt 300 ] && backoff=300
            fi
        done
        if [ "$ok" = "1" ] && [ "$cur" = "$lsize" ]; then
            r=$(ssh_wait "mv -f '$part' '$DST/$base' && stat -c %s '$DST/$base'")
            if [ "$r" = "$lsize" ]; then
                log "✅ [$idx/$total] $base 完成（$((lsize / 1048576)) MiB，本文件用时 $(( $(date +%s) - t1 ))s）"
                done_n=$((done_n + 1)); byte_done=$((byte_done + lsize))
            else
                log "❌ $base 收尾 mv/校验失败（r=$r）；保留 .part 续传"; fail_n=$((fail_n + 1))
            fi
        else
            fail_n=$((fail_n + 1))
        fi
    done
    el=$(( $(date +%s) - t_all ))
    if [ "$fail_n" -eq 0 ]; then
        log "🎉 第 $round 轮完成：新传 $done_n，跳过 $skip_n，空包 $empty_n，失败 0；共 $(awk -v b="$byte_done" 'BEGIN{printf "%.1f", b/1073741824}') GiB，用时 ${el}s"
        break
    fi
    log "⚠️ 第 $round 轮还有 $fail_n 个文件未完成（新传 $done_n / 跳过 $skip_n）；60s 后重新扫描续传"
    sleep 60
done

# 最终硬校验：逐个数远端最终文件大小，必须全部等于本地；否则不写 _UPLOAD_DONE
verify_ok=1; vn=0; vbytes=0
for f in "${files[@]}"; do
    base=$(basename "$f")
    [ -f "$f" ] || { log "❌ 校验时源文件不见了: $f"; exit 2; }
    lsize=$(stat -c %s "$f")
    [ "$lsize" -lt 1024 ] && continue
    rsize=$(ssh_wait "stat -c %s '$DST/$base' 2>/dev/null || echo -1")
    if is_int "$rsize" && [ "$rsize" = "$lsize" ]; then
        vn=$((vn + 1)); vbytes=$((vbytes + lsize))
    else
        log "❌ 最终校验不一致: $base 本地=$lsize 远端=[$rsize]"; verify_ok=0
    fi
done
if [ "$verify_ok" != "1" ]; then
    log "❌ 最终校验未通过（$vn 个一致），不写 _UPLOAD_DONE；重跑脚本继续补"; exit 1
fi
log "🔍 最终大小校验通过：$vn 个非空 zip / $(awk -v b="$vbytes" 'BEGIN{printf "%.1f", b/1073741824}') GiB"
out=$(ssh_wait "date -u '+%F %T UTC' > '$DST/../_UPLOAD_DONE' && echo OK")
log "✅ 全部完成，远端标记 $DST/../_UPLOAD_DONE ($out)"