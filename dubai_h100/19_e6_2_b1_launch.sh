#!/usr/bin/env bash
# 19 号：E6-2 **B1**（B 段，从 A1 的 60K 续训）提交链。与 16 号（B2）同构，只换起点：
#   ① 04 号冒烟，E6_2_STAGE=B E6_2_B_FROM=A1（作业名 e6_2_B1_smoke；V1 渲染侧 detach，保留 A1 颜色行、不清零，
#      与正式完全相同，同时是 768² 下带 perceptual 的显存实测）
#   ② 轮询冒烟 status=ok（默认最多等 48 h）
#   ③ 05 号正式 60K（作业名 e6_2_B1_formal → formal_B_A1_8gpu_b1，lr 5e-6 / warmup 1000）
# 清单：$E6_2_BASE/lists/train_mix_e6_2B.txt（r0：DL3DV 768 92% + Hypersim 8%；无 UE / WildRGB-D）。
# DEPTH_W：E6-2 §1.1 规定 WildRGB-D 缺位时 B 段 1000→1500 补偿锚强度（E6_2_DEPTH_W 可覆盖）。
# 用法（后台）：DUBAI_DIR=<仓>/dubai_h100 nohup bash dubai_h100/19_e6_2_b1_launch.sh >/dev/null 2>&1 &
#       可选：E6_2_B1_SMOKE_JOB=<作业号>（冒烟已提交，跳过 ①）；E6_2_A1_WAIT_H 不适用。
# 与 B2 的差异只有两点：起点 A1 vs A2、颜色行保留 vs 清零；清单 / lr / 步数 / DEPTH_W / V1 相同，两臂差值含这两个因素。
set -o pipefail
DUBAI_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="${DUBAI_MC:-$(dirname "$DUBAI_DIR")}"
source "$DUBAI_DIR/_env.sh"
export DUBAI_MC="$REPO_DIR" DUBAI_DIR

BL="${E6_2_DATA_LIST_B:-$E6_2_BASE/lists/train_mix_e6_2B.txt}"
[ -f "$BL" ] || die "缺 B 段清单 $BL（92 号：--part dl3dv=$DL3DV_768_TRAIN_2K:0.92 --part hs0..3=…:0.02 各）"
A_OUT=$(ls -1d "$E6_2_BASE"/formal_A1_8gpu_b* 2>/dev/null | tail -1)
[ -n "$A_OUT" ] && grep -q "finished=1" "$A_OUT/run_status_formal.txt" 2>/dev/null \
    || warn "A1 未见 finished=1 —— 05 号会拒绝，除非显式给 E6_2_INIT_CKPT"
[ -f "$E6_2_BASE/formal_B_A1_8gpu_b1/run_status_formal.txt" ] && warn "formal_B_A1_8gpu_b1 已有 run_status，05 号会按 RESUME 语义处理，请确认"
IDX="$E6_2_BASE/logs/runs_index.txt"; ST="$E6_2_BASE/logs/b1_launch_status.txt"
mkdir -p "$E6_2_BASE/logs"
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
WAIT_H="${E6_2_B1_WAIT_H:-48}"
export E6_2_STAGE=B E6_2_B_FROM=A1 E6_2_DATA_LIST_B="$BL" E6_2_DEPTH_W="${E6_2_DEPTH_W:-1500}"
unset HISI_B100_DEPTH_ONLY
log "B1_LAUNCH_START HEAD=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo na) list=$BL depth_w=$E6_2_DEPTH_W"
T0=$(date +%s)

# ① 冒烟（已提交则复用）。⚠️ 只用纯 --export=ALL（本集群 ALL,VAR=val 写法会被 Held）
if [ -n "${E6_2_B1_SMOKE_JOB:-}" ]; then
    JS="$E6_2_B1_SMOKE_JOB"; log "B1_SMOKE_REUSE job=$JS"
else
    JS=$(cd "$E6_2_BASE/logs" && sbatch --job-name=e6_2_B1_smoke --export=ALL "$DUBAI_DIR/04_e6_2_smoke_job.bash" 2>&1) \
        || { log "B1_LAUNCH_FAIL sbatch 冒烟失败：$JS"; exit 1; }
    log "B1_SMOKE_SUBMITTED job=$JS"
    echo "$(date '+%F %T') B1 smoke job=$JS list=$BL" >> "$IDX"
fi

# ② 等冒烟（只认本次之后生成的 smoke_B_A1_b* 目录）
SM=""
while :; do
    for d in $(ls -dt "$E6_2_BASE"/smoke_B_A1_b* 2>/dev/null); do
        [ "$(stat -c %Y "$d")" -ge "$T0" ] || continue
        [ -f "$d/run_status_smoke.txt" ] || continue
        SM="$d/run_status_smoke.txt"; break 2
    done
    [ $(( ($(date +%s) - T0) / 3600 )) -ge "$WAIT_H" ] && { log "B1_LAUNCH_FAIL 等冒烟超时 ${WAIT_H}h"; exit 1; }
    sleep 120
done
grep -q "status=ok" "$SM" || { log "B1_LAUNCH_FAIL 冒烟未通过：$SM"; exit 1; }
log "B1_SMOKE_OK $SM ($(grep -oE 'sec_per_step_med=[0-9.]+|peak_mem_mib=[0-9]+' "$SM" | tr '\n' ' '))"

# ③ 正式（05 号带 --requeue；被重排时自动 RESUME=1，颜色零初始化只在首次启动做）
JF=$(cd "$E6_2_BASE/logs" && sbatch --job-name=e6_2_B1_formal --export=ALL "$DUBAI_DIR/05_e6_2_formal_job.bash" 2>&1) \
    || { log "B1_LAUNCH_FAIL sbatch 正式失败：$JF"; exit 1; }
log "B1_FORMAL_SUBMITTED job=$JF → $E6_2_BASE/formal_B_A1_8gpu_b1"
echo "$(date '+%F %T') B1 formal job=$JF out=formal_B_A1_8gpu_b1 depth_w=$E6_2_DEPTH_W" >> "$IDX"
