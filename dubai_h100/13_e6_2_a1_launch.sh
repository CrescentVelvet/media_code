#!/usr/bin/env bash
# 13 号：E6-2 **A1 对照臂**提交（登录节点，2026-12-24）。与已跑的 A2（07 号，depth-only）同清单 / 同起点 /
# 同 lr / 同 DEPTH_W / 同 60K，**唯一变量是 RGB 开关**：A1 = 全部 loss 正常（RGB + perceptual + opacity 正则 + depth）。
#   ① 04 号冒烟，E6_2_STAGE=A1，作业名 e6_2_A1_smoke（8 卡，200 步；验证 768² 下带 perceptual 的显存与步速）
#   ② 轮询冒烟 status=ok（排队时间不计，默认最多等 48 h）
#   ③ 05 号正式 60K，E6_2_STAGE=A1，作业名 e6_2_A1_formal
# 区分：作业名后缀 A1/A2；输出目录 formal_A1_8gpu_b1 vs formal_A2_8gpu_b1；run_status 的 stage / depth_only；
#       两个作业号追加到 $E6_2_BASE/logs/runs_index.txt。本脚本自身状态写 logs/a1_launch_status.txt。
# 用法（后台）：DUBAI_DIR=<仓>/dubai_h100 nohup bash dubai_h100/13_e6_2_a1_launch.sh >/dev/null 2>&1 &
#       可选：E6_2_A1_WAIT_H（默认 48）；E6_2_A1_SMOKE_JOB=<作业号> = 冒烟已提交，跳过 ① 只做 ②③；
#             E6_2_A1_WAIT_IDLE=1 = 先等有 ≥8 卡空闲的节点再提交（可选；2026-12-25 作业 FAILED 事件已由管理员
#             定位为账号未绑定文件系统并修复，排队本身并非不可用）
set -o pipefail
DUBAI_DIR="${DUBAI_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_DIR="${DUBAI_MC:-$(dirname "$DUBAI_DIR")}"
source "$DUBAI_DIR/_env.sh"
export DUBAI_MC="$REPO_DIR" DUBAI_DIR

A="$E6_2_BASE/lists/train_mix_e6_2A.txt"
[ -f "$A" ] || die "缺 A 段清单 $A（先跑 07 号的 ①②，或确认 A2 用的清单名）"
[ -d "$E6_2_BASE/formal_A2_8gpu_b1" ] || warn "未见 formal_A2_8gpu_b1 —— A2 还没开训？两臂仍可对照，但请确认清单一致"
IDX="$E6_2_BASE/logs/runs_index.txt"
ST="$E6_2_BASE/logs/a1_launch_status.txt"
mkdir -p "$E6_2_BASE/logs"
log() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
WAIT_H="${E6_2_A1_WAIT_H:-48}"

log "A1_LAUNCH_START HEAD=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo na) list=$A"
export E6_2_STAGE=A1 E6_2_DATA_LIST_A="$A" E6_2_DATA_LIST_B="$A"

# ⓪ 等空闲（可选）：2026-12-24/25 的 A1 冒烟多次 FAILED，管理员定位为执行节点访问不到文件系统（账号绑定，
#    已修复）；此模式只是「等空卡再提交」的保守选项，默认不启用。
if [ "${E6_2_A1_WAIT_IDLE:-0}" = "1" ]; then
    # 2026-12-25：本集群排队作业会被清，必须等有整节点（8 卡）空闲的瞬间提交
    while [ "$(free_gpu_max)" -lt 8 ]; do
        log "A1_WAIT_IDLE 最大单节点空闲 GPU=$(free_gpu_max) < 8"
        sleep 60
    done
    log "A1_IDLE 有节点空出 ≥8 卡，立即提交"
fi
T0=$(date +%s)

# ① 冒烟（已提交过则跳过）
if [ -n "${E6_2_A1_SMOKE_JOB:-}" ]; then
    JS="$E6_2_A1_SMOKE_JOB"; log "A1_SMOKE_REUSE job=$JS"
else
    # ⚠️ 只能用纯 --export=ALL：本集群 --export=ALL,VAR=val 混合写法会触发「user env retrieval failed requeued held」
    #    （2026-12-25 探针：ALL 正常启动，ALL,FOO=bar 被 Held）。变量靠下面的 export 继承。
    export DUBAI_MC="$REPO_DIR" DUBAI_DIR E6_2_STAGE=A1 E6_2_DATA_LIST_A="$A" E6_2_DATA_LIST_B="$A"
    JS=$(cd "$E6_2_BASE/logs" && sbatch --job-name=e6_2_A1_smoke --export=ALL "$DUBAI_DIR/04_e6_2_smoke_job.bash" 2>&1) \
        || { log "A1_LAUNCH_FAIL sbatch 冒烟失败：$JS"; exit 1; }
    log "A1_SMOKE_SUBMITTED job=$JS"
    echo "$(date '+%F %T') A1 smoke job=$JS list=$A HEAD=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null)" >> "$IDX"
fi

# ② 等冒烟（只认本次提交之后生成的 smoke_A_b* 目录）
SM=""
while :; do
    for d in $(ls -dt "$E6_2_BASE"/smoke_A1_b* 2>/dev/null); do
        [ "$(stat -c %Y "$d")" -ge "$T0" ] || continue
        f="$d/run_status_smoke.txt"
        [ -f "$f" ] || continue
        SM="$f"; break 2
    done
    [ $(( ($(date +%s) - T0) / 3600 )) -ge "$WAIT_H" ] && { log "A1_LAUNCH_FAIL 等冒烟超时 ${WAIT_H}h"; exit 1; }
    sleep 120
done
grep -q "status=ok" "$SM" || { log "A1_LAUNCH_FAIL 冒烟未通过：$SM"; exit 1; }
log "A1_SMOKE_OK $SM ($(grep -oE 'sec_per_step_med=[0-9.]+|peak_mem_mib=[0-9]+' "$SM" | tr '\n' ' '))"

# ③ 正式
unset HISI_B200_DEPTH_ONLY
export DUBAI_MC="$REPO_DIR" DUBAI_DIR E6_2_STAGE=A1 E6_2_DATA_LIST_A="$A" E6_2_DATA_LIST_B="$A"
JF=$(cd "$E6_2_BASE/logs" && sbatch --job-name=e6_2_A1_formal --export=ALL "$DUBAI_DIR/05_e6_2_formal_job.bash" 2>&1) \
    || { log "A1_LAUNCH_FAIL sbatch 正式失败：$JF"; exit 1; }
log "A1_FORMAL_SUBMITTED job=$JF → $E6_2_BASE/formal_A1_8gpu_b1"
echo "$(date '+%F %T') A1 formal job=$JF out=$E6_2_BASE/formal_A1_8gpu_b1" >> "$IDX"
