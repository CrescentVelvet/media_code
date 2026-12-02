#!/usr/bin/env bash
# stage1_resume_wrapper.sh —— FineSplat Stage-1 长训启动包装（2026-12-02 复审 P1-3）
#
# 解决上游 trainer 的恢复缺陷：train_stage3.py 只要配置了显式 resume_ckpt 就每次
# 优先加载它（1-b 中断重启会重新从 1-a 初始化，忽略已产出的 1-b checkpoint）。
# 本包装按 checkpoint_dir 状态区分两种启动：
#   - checkpoint_dir 中已有 ckpt_*.pt  → 断点恢复：临时 yaml 改指 checkpoint_dir
#     （auto_resume_job 取最新一个），reset_training_state=false，
#     配合 [stage1-repro] 补丁恢复 model/EMA/optimizer/scheduler/步数；
#   - checkpoint_dir 为空              → 首次初始化：原样使用官方配置
#     （1-b 走 resume_ckpt=1-a/120000 + reset_training_state=true）；
#   - 最新 ckpt 步数 >= train_steps    → 拒绝启动（该段已完成，防覆盖）。
#
# 用法（先激活对应 conda env）：
#   stage1_resume_wrapper.sh <repo_root> <train_entry> <config.yaml> [torchrun 额外参数...]
#     repo_root:  MVP 或 2Xplat 仓根（作为 cwd；MVP 用 train_stage3.py，2Xplat 用 -m src.commands.train）
#     train_entry: train_stage3.py 或 -m src.commands.train
#   环境变量：NPROC（默认 8，对齐官方 8 卡）、MASTER_PORT（默认随机）
set -eo pipefail

REPO_ROOT="${1:?用法: stage1_resume_wrapper.sh <repo_root> <train_entry> <config.yaml> [额外参数...]}"
ENTRY="${2:?缺 train_entry（train_stage3.py 或 -m src.commands.train）}"
CONFIG="${3:?缺 config.yaml}"; shift 3
NPROC="${NPROC:-8}"

# 决策：生成（或沿用）启动配置。注意此处必须用训练 env 的 python（含 pyyaml）。
PYBIN="${PYBIN:-python}"
TMP_CONFIG="$("$PYBIN" - "$CONFIG" <<'EOF'
import re, sys, pathlib, yaml

cfg_path = pathlib.Path(sys.argv[1])
cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
training = cfg.setdefault("training", {})
ckpt_dir = training.get("checkpoint_dir", "")
train_steps = training.get("train_steps", 0)
# W5 独立停止上限：配置了 stop_steps 且更早时，完成判定以 stop_steps 为准
# （LR horizon 仍是 train_steps，训练脚本需已打 patch_stop_cap 补丁）
stop_steps = int(training.get("stop_steps", 0) or 0)
effective_cap = min(train_steps, stop_steps) if stop_steps else train_steps

def latest_step(d):
    steps = []
    for p in pathlib.Path(d).glob("ckpt_*.pt"):
        m = re.match(r"ckpt_0*(\d+)\.pt$", p.name)
        if m:
            steps.append(int(m.group(1)))
    return max(steps) if steps else None

step = latest_step(ckpt_dir) if ckpt_dir else None
if step is not None and effective_cap and step >= effective_cap:
    print(f"REFUSE: {ckpt_dir} 最新 ckpt 步数 {step} >= 有效上限 {effective_cap}"
          f"（train_steps={train_steps}, stop_steps={stop_steps}），该段已完成",
          file=sys.stderr)
    sys.exit(2)
if step is not None:
    # 断点恢复：指回 checkpoint_dir（trainer 取最新 ckpt），恢复全部训练状态
    training["resume_ckpt"] = ckpt_dir
    training["reset_training_state"] = False
    out = cfg_path.with_name(cfg_path.stem + ".resume.tmp.yaml")
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"RESUME from step {step} -> {out}", file=sys.stderr)
    print(out)
else:
    print("FRESH init（使用原配置）", file=sys.stderr)
    print(cfg_path)
EOF
)"

cd "$REPO_ROOT"
export WANDB_MODE=offline
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
echo "=== Stage-1 launch: REPO_ROOT=$REPO_ROOT CONFIG=$TMP_CONFIG NPROC=$NPROC ==="
"$PYBIN" -c "import torch, gsplat; print('torch', torch.__version__, '| gsplat', gsplat.__version__, '| gpus', torch.cuda.device_count())"

exec torchrun --nproc_per_node "$NPROC" --master_port "${MASTER_PORT:-$((29000 + RANDOM % 1000))}" \
    $ENTRY --config "$TMP_CONFIG" "$@"
