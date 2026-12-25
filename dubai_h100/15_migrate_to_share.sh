#!/usr/bin/env bash
# 15 号：把登录节点本地盘上的项目**复制**（不剪切、不动源目录）到迪拜共享目录 /share_data，让作业排到任何节点都能读到。
#
# 为什么：/data 与 /data/sata 是 h100a011 的本地盘，其它节点看不到；只有 /share_data 是 NFS（管理员规则见 SLURM_RULES.md §3）。
#
# 用法（登录节点，后台）：
#   nohup bash dubai_h100/15_migrate_to_share.sh tier1 > /dev/null 2>&1 &     # 训练直接需要的：环境/代码/权重 + 转换后的数据集
#   nohup bash dubai_h100/15_migrate_to_share.sh tier2 > /dev/null 2>&1 &     # 原始数据与历史训练输出（很大，单独跑）
#   JOBS=6 bash ... tier1                                                      # 并行 rsync 路数（默认 4）
# 进度：$SHARE_ROOT/_migrate/<tier>/<条目>.log（rsync 自带进度），总进度看 $SHARE_ROOT/_migrate/<tier>.status
# 可重跑：rsync 按大小+时间戳续传，中断后用同一命令接着复制。
# 复制完还要做的事见 README「迁移到共享目录之后」：改副本里的绝对路径（09 号 --map）、修 env 启动脚本的 shebang、修 worktree 链接。
#
# 不复制：私钥/令牌（.ssh、api_keys.yaml——共享目录由团队共用）、缓存与临时文件、路径改写的备份。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

TIER="${1:-tier1}"
SHARE_ROOT="${SHARE_ROOT:-/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4}"
JOBS="${JOBS:-4}"
LOGD="$SHARE_ROOT/_migrate/$TIER"; mkdir -p "$LOGD"
STATUS="$SHARE_ROOT/_migrate/$TIER.status"
umask 0002   # 团队目录协作写入：新文件组可写（管理员建议）

# 排除规则写成字符串：xargs 起的子进程里数组没法原样传过去，字符串按空格拆开即可（规则里没有空格）
RSYNC_EXCL="--exclude=.ssh --exclude=api_keys.yaml --exclude=__pycache__ --exclude=.pip_cache --exclude=.torch_extensions --exclude=.torch_extensions_fs --exclude=_path_fix_backup_* --exclude=*.pathfix.tmp --exclude=.dd_probe --exclude=.cp_probe --exclude=.hq_write_probe_*"

# 条目：<本地绝对路径>|<共享目录下的相对路径>
# tier1 = 训练直接读取的东西。注意 stage1_e6_2_r0 只复制清单与日志（当前 A2 仍在往本地写 ckpt，不复制）。
T1=(
  "$DATA_SSD/code|code" "$DATA_SSD/repos|repos" "$DATA_SSD/envs|envs" "$DATA_SSD/model|model"
  "$DATA_SSD/models|models" "$DATA_SSD/weights|weights" "$DATA_SSD/logs|ssd_logs"
  "$DATA_SATA/model|sata_model" "$DATA_SATA/stage1_e6_2_r0/lists|stage1_e6_2_r0/lists" "$DATA_SATA/stage1_e6_2_r0/logs|stage1_e6_2_r0/logs"
  "$DATA_SATA/datasets/hypersim_fs|datasets/hypersim_fs" "$DATA_SATA/datasets/blendedmvs_fs|datasets/blendedmvs_fs"
  "$DATA_SATA/datasets/gobjaverse_fs|datasets/gobjaverse_fs" "$DATA_SATA/datasets/ue_20261208_91|datasets/ue_20261208_91"
  "$DATA_SATA/datasets/ue_20261214_417|datasets/ue_20261214_417" "$DATA_SATA/datasets/ue_417_fs|datasets/ue_417_fs"
  "$DATA_SATA/datasets/mvhumannet_pp|datasets/mvhumannet_pp"
  "$DATA_SATA/dl3dv/dl3dv_2k_fs_768|dl3dv/dl3dv_2k_fs_768" "$DATA_SATA/dl3dv/dl3dv_960_fs|dl3dv/dl3dv_960_fs"
)
# tier2 = 原始数据（只有重新转换时才读）与历史训练输出。
T2=(
  "$DATA_SATA/datasets/wildrgbd|datasets/wildrgbd" "$DATA_SATA/datasets/hypersim_raw|datasets/hypersim_raw"
  "$DATA_SATA/datasets/gobjaverse|datasets/gobjaverse" "$DATA_SATA/datasets/blendedmvs|datasets/blendedmvs"
  "$DATA_SATA/datasets/scannetpp_raw|datasets/scannetpp_raw" "$DATA_SATA/datasets/_convert_tmp|datasets/_convert_tmp"
  "$DATA_SATA/bedlam|bedlam"
  "$DATA_SATA/dl3dv/DL3DV-ALL-480P|dl3dv/DL3DV-ALL-480P" "$DATA_SATA/dl3dv/dl3dv_480_fs|dl3dv/dl3dv_480_fs"
  "$DATA_SATA/dl3dv/dl3dv_2k_fs|dl3dv/dl3dv_2k_fs" "$DATA_SATA/dl3dv/DL3DV-ALL-960P|dl3dv/DL3DV-ALL-960P" "$DATA_SATA/dl3dv/DL3DV-ALL-2K|dl3dv/DL3DV-ALL-2K"
  "$DATA_SATA/stage1_e6_2_r0|stage1_e6_2_r0" "$DATA_SATA/stage1_e8|stage1_e8" "$DATA_SATA/stage1_formal|stage1_formal"
  "$DATA_SATA/stage1_e6_extrap|stage1_e6_extrap" "$DATA_SATA/warmstart_ab|warmstart_ab" "$DATA_SATA/ctx_fit_1a|ctx_fit_1a"
  "$DATA_SATA/ctx_fit_1b|ctx_fit_1b" "$DATA_SATA/ctx_fit_all|ctx_fit_all" "$DATA_SATA/ctx_fit_1c_10k|ctx_fit_1c_10k"
  "$DATA_SSD/output|output" "$DATA_SSD/runs|runs"
)
case "$TIER" in tier1) LIST=("${T1[@]}") ;; tier2) LIST=("${T2[@]}") ;; *) die "第一个参数只能是 tier1 或 tier2" ;; esac

echo "$(date '+%F %T') START tier=$TIER jobs=$JOBS entries=${#LIST[@]} -> $SHARE_ROOT" | tee -a "$STATUS"
[ -d "$SHARE_ROOT" ] || die "共享目录不存在：$SHARE_ROOT"
command -v rsync >/dev/null || die "没有 rsync"
copy_one() {   # copy_one <src|dst>
    local src="${1%%|*}" dst="${1#*|}"
    local name; name="$(echo "$dst" | tr '/' '_')"
    if [ ! -d "$src" ]; then echo "$(date '+%F %T') SKIP 缺 $src" >> "$STATUS"; return 0; fi
    mkdir -p "$SHARE_ROOT/$(dirname "$dst")"
    # 默认空闲级 IO（有 ionice 时），不与正在跑的训练抢本地盘；但同节点别人的作业把盘占满时空闲级会被饿死，
    # 训练结束后用 NO_IONICE=1 改回普通优先级
    local ion=""; [ "${NO_IONICE:-0}" != "1" ] && command -v ionice >/dev/null && ion="ionice -c3"
    # shellcheck disable=SC2086
    if $ion rsync -a --info=progress2,stats2 $RSYNC_EXCL "$src/" "$SHARE_ROOT/$dst/" > "$LOGD/$name.log" 2>&1; then
        echo "$(date '+%F %T') DONE $dst" >> "$STATUS"
    else
        local rc=$?; echo "$(date '+%F %T') FAIL(rc=$rc) $dst  见 $LOGD/$name.log" >> "$STATUS"
    fi
}
export -f copy_one; export SHARE_ROOT LOGD STATUS RSYNC_EXCL NO_IONICE

# 条目大的放前面先开始；小条目并行补位
printf '%s\n' "${LIST[@]}" | xargs -P "$JOBS" -I{} bash -c 'copy_one "$@"' _ {}
N_DONE=$(grep -c " DONE " "$STATUS"); N_FAIL=$(grep -c " FAIL" "$STATUS")
echo "$(date '+%F %T') END tier=$TIER done=$N_DONE fail=$N_FAIL" | tee -a "$STATUS"
[ "$N_FAIL" = "0" ] || exit 1
