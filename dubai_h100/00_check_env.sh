#!/usr/bin/env bash
# 00 号：迪拜 H100 **登录节点**体检，只读，不占 GPU。换机器、迁移后、每次开训前都可以跑。
#
# 查：代码仓版本 → 两个数据盘与关键路径 → 训练 env（python / import）→ 2Xplat 仓与 VGG19
#     → Slurm 分区、作业队列、本账号能否提交（sbatch --test-only，不真正提交）→ 磁盘。
# 在服务器上运行（仓已 pull 到最新）：
#   bash /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code/dubai_h100/00_check_env.sh
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"

echo "🚀 [00] 迪拜 H100 体检 $(date -Is)  host=$(hostname)  user=$USER"
echo "  HEAD    : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
git -C "$REPO_DIR" status --short 2>/dev/null | head -8 | sed 's/^/  未提交: /'

echo "🔍 路径"
for p in "$DATA_SSD" "$DATA_SATA" "$REPO_DIR/finesplat" "$E6_2_REPO_2X" \
         "$(dirname "$E6_2_PY")" "$E6_2_E3_CKPT" "$(dirname "$E6_2_CFG_SRC")"; do
    [ -e "$p" ] && ok "$p" || warn "不存在: $p"
done
[ -x "$E6_2_PY" ] || die "训练 env 的 python 不可执行: $E6_2_PY"

echo "🔍 训练 env"
"$E6_2_PY" - <<'PY' || die "import 自检失败"
import importlib, torch
for m in ("torch", "gsplat", "einops", "omegaconf", "wandb", "scipy", "numpy", "PIL"):
    mod = importlib.import_module(m)
    print(f"  ✅ {m:9s} {getattr(mod, '__version__', '?')}")
print(f"  ✅ torch {torch.__version__} / cuda {torch.version.cuda}")
PY

echo "🔍 2Xplat 仓"
[ -f "$E6_2_REPO_2X/src/model/model.py" ] || die "不是 2Xplat 仓: $E6_2_REPO_2X"
echo "  HEAD    : $(git -C "$E6_2_REPO_2X" rev-parse --short HEAD 2>/dev/null || echo na)  改动文件数: $(git -C "$E6_2_REPO_2X" status --porcelain 2>/dev/null | wc -l)"
[ -f "$E6_2_REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat" ] && ok "VGG19 .mat 在位" || warn "VGG19 未归位（跑 01 号）"

echo "🔍 Slurm"
command -v sbatch >/dev/null || die "没有 sbatch"
sinfo -p "$SLURM_PARTITION" -o "  分区 %P 状态 %a 节点 %D %T" 2>&1 | head -3
timeout 15 scontrol ping 2>&1 | sed 's/^/  /'
echo "  我的作业:"; squeue -u "$USER" -o "    %i %j %T %M %R" 2>&1 | head -6
# 分区按 Slurm 账号放行；本账号不在 AllowAccounts 里时 sbatch 会被拒（报错文案是「Unable to contact slurm controller」，有误导性）
ACCT=$(sacctmgr -n -P show assoc where user="$USER" format=account 2>/dev/null | cut -d'|' -f1 | sort -u | tr '\n' ' ')
ALLOW=$(scontrol show partition "$SLURM_PARTITION" 2>/dev/null | grep -oE "AllowAccounts=[^ ]+" | cut -d= -f2 | tr ',' ' ')
echo "  Slurm 账号: ${ACCT:-未知}   分区 $SLURM_PARTITION 允许: ${ALLOW:-未知}"
if [ -z "$ACCT" ]; then
    warn "slurmdb 里查不到本用户的账号关联（sacctmgr 无输出）—— sbatch 会被拒；需管理员为 $USER 添加 Slurm 账号关联（分区允许：${ALLOW:-?}）"
elif [ -n "$ALLOW" ]; then
    allowed=0
    for a in $ACCT; do for x in $ALLOW; do [ "$a" = "$x" ] && allowed=1; done; done
    if [ "$allowed" = "1" ]; then ok "Slurm 账号在分区允许列表里"; else warn "Slurm 账号不在分区允许列表里 —— 提交会被拒，需管理员把账号 $ACCT 加到分区 $SLURM_PARTITION 的 AllowAccounts"; fi
fi
# --test-only 只做调度器侧的可行性检查，不入队
TMP_SB="$(mktemp -d)"; cat > "$TMP_SB/t.sh" <<EOF
#!/bin/bash
#SBATCH --partition=$SLURM_PARTITION
#SBATCH --job-name=dubai_h100_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --time=00:01:00
sleep 0
EOF
if sbatch --test-only "$TMP_SB/t.sh" >/dev/null 2>"$TMP_SB/err"; then ok "sbatch --test-only 通过（本账号可提交 8 卡作业）"; else warn "sbatch --test-only 未通过: $(tr '\n' ' ' < "$TMP_SB/err")"; fi
rm -rf "$TMP_SB"
if nvidia-smi -L >/dev/null 2>&1; then ok "登录节点 nvidia-smi 可用"; else warn "登录节点 nvidia-smi 不可用（直跑模式 E6_2_DIRECT=1 不能用，走 sbatch）"; fi

echo "🔍 磁盘"
df -h "$DATA_SSD" "$DATA_SATA" | awk 'NR==1 || /\//{print "  " $0}'
[ -d "$E6_2_BASE" ] && echo "  E6_2_BASE 已存在: $(ls -d "$E6_2_BASE"/formal_* 2>/dev/null | tr '\n' ' ')" || echo "  E6_2_BASE 尚未创建（首次开训时自动建）"

echo "🎉 00 号完成 $(date -Is)"
