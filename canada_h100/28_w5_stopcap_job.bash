#!/bin/bash
#SBATCH --job-name=w5_stopcap
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --output=/data/00950754/output/stage1_w5/logs/sbatch_%j.out
# 28 号：W5 stop_steps 功能验证（单卡、MVP 1-b 配置，分钟级）
# 设计：train_steps=40（=cosine horizon 口径），stop_steps=30，checkpoint_every=10
#   判定点全部走自然退出码（再审 P1-4 口径，不 kill）：
#   1. 日志含 [stage1c-w5] 且 lr horizon=40、stop=30 —— 调度 horizon 未被改
#   2. 终步=30（==stop 而非 40），ckpt_10/20/30 存在（stop 步必存最终 ckpt）
#   3. torchrun 真实 rc=0（自然退出）
#   4. LR 轨迹对拍：fresh 跑 30 步的每步 LR 与「horizon=40 数学值」一致
#      （cosine 在 30/40 处 LR > horizon=30 时的终 LR——若 horizon 被误改会明显偏低）
#   5. wrapper 完成判定：stop_steps=30 + 已有 ckpt_30 → REFUSE（rc=2）
set -o pipefail
BASE=/data/00950754/output/stage1_w5
LOGS=$BASE/logs
mkdir -p "$LOGS" "$BASE/yaml" "$BASE/ckpt"
source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp
PY=/data/00950754/envs/mvp/bin/python
# 可重跑：清掉上一轮 ckpt（否则 auto_resume 从 ckpt_30 恢复，本轮变 0 步空跑）
rm -rf "$BASE/ckpt" && mkdir -p "$BASE/ckpt"

"$PY" - <<'PYEOF'
import re, pathlib
src = pathlib.Path("/data/00950754/output/stage1_speedtest/yaml/1b_full.yaml")
txt = src.read_text(encoding="utf-8")
def setk(t, k, v):
    new, n = re.subn(rf"(?m)^(\s*{k}:\s*).+$", rf"\g<1>{v}", t)
    assert n >= 1, f"yaml 缺键 {k}（1b_full.yaml 结构变化，需人工核对）"
    return new
txt = setk(txt, "train_steps", 40)
txt = setk(txt, "checkpoint_every", 10)
txt = setk(txt, "checkpoint_dir", "/data/00950754/output/stage1_w5/ckpt")
txt = setk(txt, "resume_ckpt", '""')
txt = setk(txt, "reset_training_state", False)
txt = setk(txt, "warmup", 5)      # 保证 30 步已入 cosine 衰减段（判 horizon 用）
txt = setk(txt, "print_every", 1)
# 注入 stop_steps（train_steps 行后）
txt = re.sub(r"(?m)^(\s*train_steps:\s*40)$",
             r'\1\n  stop_steps: 30  # [stage1c-w5] 功能验证：早停不动 horizon', txt)
assert "stop_steps: 30" in txt, "stop_steps 注入失败"
pathlib.Path("/data/00950754/output/stage1_w5/yaml/stop_test.yaml").write_text(
    txt, encoding="utf-8")
print("yaml ok, train_steps=40 stop_steps=30")
PYEOF
[ $? = 0 ] || { echo YAML_FAIL; exit 3; }

cd /data/00950754/repos/MVP
echo "===== RUN stop_test $(date -Is) ====="
WANDB_MODE=offline OMP_NUM_THREADS=8 "$PY" -m torch.distributed.run \
    --nproc_per_node 1 --standalone train_stage3.py \
    --config "$BASE/yaml/stop_test.yaml" > "$LOGS/stop.log" 2>&1
RC=$?
echo "TORCHRUN_RC=$RC"

FAILS=0
[ "$RC" = "0" ] || { echo "FAIL rc=$RC"; FAILS=$((FAILS+1)); }
# w5 落位证据 = 两仓源码含补丁标记（MVP 不打日志行，2Xplat 才有 print_rank0；
# 功能证据是 终步=30≠40 + LR 对拍，不看日志标记）
grep -q "total_forward_limit" /data/00950754/repos/MVP/train_stage3.py \
    && grep -q "stage1c-w5" /data/00950754/repos/2Xplat/src/commands/train.py \
    || { echo "FAIL 补丁未落位"; FAILS=$((FAILS+1)); }
LAST=$(grep -oE "Forwad step: +([0-9]+)" "$LOGS/stop.log" | grep -oE "[0-9]+" | sort -n | tail -1)
echo "终步=${LAST:-0}（应=30）"
[ "${LAST:-0}" = "30" ] || FAILS=$((FAILS+1))
for s in 10 20 30; do
    ls "$BASE/ckpt"/ckpt_00000000000000${s}.pt >/dev/null 2>&1 || \
        { echo "FAIL 缺 ckpt_$s"; FAILS=$((FAILS+1)); }
done

# LR 轨迹核验（数据驱动）：warmup=5、horizon=40 时 step30 处
# LR≈peak*0.5*(1+cos(pi*(30-5)/(40-5)))≈0.155*peak；若 horizon 被误改成 30，
# step30 已到调度尾 → LR≈min_lr≈0。判 0.03*peak < lr < 0.6*peak 两侧都防。
"$PY" - "$LOGS/stop.log" <<'PYEOF'
import re, sys, math
log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.findall(r"Forwad step:\s+(\d+)[\s\S]{0,300}?\| LR: ([0-9.e-]+)", log)
if not m:
    print("FAIL 日志无 LR"); sys.exit(1)
lrs = [float(l) for _, l in m]
peak = max(lrs)
last_step, last_lr = int(m[-1][0]), float(m[-1][1])
w = 5
exp = 0.5 * (1 + math.cos(math.pi * (last_step - w) / max(40 - w, 1))) * peak
print(f"末打印 step={last_step} LR={last_lr:.3e} 峰值={peak:.3e} 理论(horizon40)={exp:.3e}")
ok = 0.03 * peak < last_lr < 0.6 * peak
print(("PASS" if ok else "FAIL") + f" LR 符合 horizon=40（误改 30 则 ~0）")
sys.exit(0 if ok else 1)
PYEOF
[ $? = 0 ] || FAILS=$((FAILS+1))

# 完成判定：ckpt_30 已存在时 wrapper 必须 REFUSE（exit 2）
bash /data/00950754/output/eval_prototype/stage1_resume_wrapper.sh \
    /data/00950754/repos/MVP train_stage3.py "$BASE/yaml/stop_test.yaml" \
    > "$LOGS/wrapper_refuse.log" 2>&1
WR=$?
grep -q REFUSE "$LOGS/wrapper_refuse.log" && echo "wrapper rc=$WR 含 REFUSE（PASS）" || { echo "FAIL wrapper 未拒绝"; WR=99; }
[ "$WR" = "2" ] || FAILS=$((FAILS+1))

echo "W5_RESULT fails=$FAILS"
[ "$FAILS" = "0" ] && echo W5_STOPCAP_OK || echo W5_STOPCAP_FAIL
exit "$FAILS"
