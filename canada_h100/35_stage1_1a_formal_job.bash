#!/bin/bash
#SBATCH --job-name=stage1_1a_formal
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=14:00:00
#SBATCH --output=/data/sata/00950754/stage1_formal/logs/sbatch_%j.out

# 35 号：正式 1-a 长训首轮（官方配置 + 墙钟截断）
#
# 口径（与 24 号冒烟的关键区别）：
#   - 源配置 = 官方 `app_backbone_pretrain.server.yaml`；train_steps=120000、
#     warmup=3000、checkpoint_every=5000、lr=2e-4、四桶 [6,12,24,32] 全保留。
#   - 只加 **stop_steps=STOP**（墙钟截断），**不改 train_steps**——LR 的 cosine
#     horizon 仍是官方 120K，所以曲线可直接与官方/后续续训对比（28 号已实证
#     stop_steps 只影响退出与末步保存，不影响调度）。
#   - 选 stop_steps 而不是等 SLURM --time 杀：SIGTERM 下能否可靠保存末步 ckpt
#     未经验证，靠它会在到点时丢掉整轮最后一段。stop_steps 是自然退出 + 末步
#     强制保存，rc=0，判据干净。
#   - 落盘到 /data/sata（103T 可用），不占 /data 的 121G 余量。
#
# 与"缩水版"的界线：本轮只截断**步数进度**（受今夜墙钟约束），不改**训练配方**
# （LR/桶/batch/warmup/每 5K 保存全为官方值）。明天曲线若未收敛，那是步数不够。
#
# 前置断言（任一失败即不启动，避免白跑一晚）：
#   ① 环境/数据清单/补丁在位；② 生成 yaml 后逐项断言关键语义 == 官方原值；
#   ③ 明确报出起点 ckpt（不静默恢复）。
STOP=${STOP_STEPS:-18000}
export STOP_STEPS=$STOP
set -o pipefail
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK=$BASE/ckpt_1a
YAML=$BASE/yaml
PYGEN=/data/00950754/envs/finesplat/bin/python
PYTRAIN=/data/00950754/envs/mvp/bin/python
REPO=/data/00950754/repos/MVP
FSDIR=/data/00950754/code/media_code/finesplat
mkdir -p "$LOGS" "$YAML" "$CK" "$BASE/dmon"

echo "===== [0] 前置核验 $(date -Is) ====="
# 记录本次 jobid，供 36 号汇总脚本精确查状态（squeue -u 在非 tty 下不可靠）
echo "${SLURM_JOB_ID:-unknown}" > "$BASE/last_job"
fail() { echo "PREFLIGHT_FAIL: $*"; exit 1; }
[ -f "$REPO/train_stage3.py" ] || fail "缺 $REPO/train_stage3.py"
[ -f "$FSDIR/configs/stage1/app_backbone_pretrain.server.yaml" ] || fail "缺官方 1-a 配置"
[ -d /data/sata/00950754/dl3dv/dl3dv_480_fs/train ] || fail "缺训练数据目录"
[ -f "$REPO/data/dl3dv_train.txt" ] || fail "缺数据清单"
echo "数据清单行数: $(wc -l < "$REPO/data/dl3dv_train.txt")（应为 10347）"
[ "$(wc -l < "$REPO/data/dl3dv_train.txt")" = "10347" ] || fail "数据清单不是 10347 行"

# 部署补丁在位（否则：EMA 恢复失效 / 无末步保存）
grep -q "\[stage1-repro\]" "$REPO/train_stage3.py" || fail "1-a trainer 缺 [stage1-repro] 补丁"
grep -q "\[stage1c-w5\]" "$REPO/train_stage3.py" || fail "1-a trainer 缺 [stage1c-w5] 停止/末步保存补丁"

# ---------- 生成正式 1-a yaml：源=官方配置，只改落盘路径 ----------
"$PYGEN" - <<'PYEOF'
import os, re, pathlib, sys

SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/app_backbone_pretrain.server.yaml"
DST = "/data/sata/00950754/stage1_formal/yaml/1a.yaml"
CK = "/data/sata/00950754/stage1_formal/ckpt_1a"
STOP = int(os.environ["STOP_STEPS"])   # heredoc 是引号形式，靠环境变量传入

txt = pathlib.Path(SRC).read_text(encoding="utf-8")

def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).+$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new

txt = setk(txt, "checkpoint_dir", CK)
# 墙钟截断：只加 stop_steps，保留官方 train_steps=120000（LR horizon 不变）
if not re.search(r"(?m)^\s*stop_steps:", txt):
    txt, n = re.subn(r"(?m)^(\s*train_steps:[^\n]*)$",
                     lambda m: m.group(1) + f"\n  stop_steps: {STOP}", txt, count=1)
    assert n == 1, "未找到 train_steps 行，无法插入 stop_steps"
txt = setk(txt, "stop_steps", STOP)

pathlib.Path(DST).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(DST).write_text(txt, encoding="utf-8")

# ---- 逐项断言：关键训练语义必须等于官方原值（防手改漂移）----
want = {"train_steps": "120000", "warmup": "3000", "lr": "0.0002",
        "checkpoint_every": "5000", "grad_checkpoint_every": "1",
        "batch_size_per_gpu": "[32, 16, 8, 8]", "num_views": "[6, 12, 24, 32]",
        "stop_steps": str(STOP)}
new = pathlib.Path(DST).read_text(encoding="utf-8")
for k, v in want.items():
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?$", new)
    assert m, f"生成后找不到 {k}"
    got = m.group(1).strip()
    assert got == v, f"{k} 期望 {v!r}，实际 {got!r}"
    print(f"  OK {k} = {v}")
print("yaml ->", DST)
PYEOF
[ $? = 0 ] || fail "yaml 生成或官方语义断言失败"

echo ""
echo "===== [1] 官方 1-a 长训（8 卡）$(date -Is) ====="
echo "起点 ckpt: $(ls "$CK"/ckpt_*.pt 2>/dev/null | tail -1 || echo '无（从零开始，官方口径）')"
source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp
nvidia-smi dmon -s um -d 5 -f "$BASE/dmon/1a_formal.csv" &
DMON=$!
cd "$REPO"
# 直接前台跑，让 SLURM 的 --time 到点信号能进到 trainer（由它保存末步 ckpt）
env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$PYTRAIN" -m torch.distributed.run --nproc_per_node 8 --master_port 29517 \
    train_stage3.py --config "$YAML/1a.yaml" 2>&1 | tee "$LOGS/1a_formal.log"
RC=${PIPESTATUS[0]}
kill "$DMON" 2>/dev/null || true
conda deactivate

echo ""
echo "===== [2] 结果核验 $(date -Is) ====="
STEPS=$(grep -a -oE "For[a-z]*d step: +[0-9]+" "$LOGS/1a_formal.log" 2>/dev/null \
        | grep -oE "[0-9]+" | sort -n | tail -1)
SAVED=$(grep -a -oE "Saved checkpoint at step [0-9]+" "$LOGS/1a_formal.log" 2>/dev/null \
        | grep -oE "[0-9]+" | sort -n | tail -1)
CKN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
LAST=$(ls "$CK"/ckpt_*.pt 2>/dev/null | sort | tail -1)
# 计数必须只取一个整数。原写法 `grep -acE ... || echo 0` 在"匹配 0 条"时
# grep 退出码为 1 → `||` 追加一次 echo，变量拿到 "0\n0" 两行；后面用
# [ "$OOM" != "0" ] 比较必然成立，把健康训练误判成 FAILED（2026-12-03 作业
# 201394189 实况触发：rc=0/12000步/3个ckpt 却被判 FORMAL_1A_FAILED）。
# grep -c 无匹配时本身已输出 0，故壳去掉；再兜底空串。
OOM=$(grep -acE "CUDA out of memory" "$LOGS/1a_formal.log" 2>/dev/null); OOM=${OOM:-0}
NAN=$(grep -acE "(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)" "$LOGS/1a_formal.log" 2>/dev/null); NAN=${NAN:-0}
echo "trainer rc=$RC"
echo "终步=${STEPS:-0} 日志末次保存=${SAVED:-none} ckpt文件数=$CKN 最新=$LAST"
echo "OOM=$OOM NaN/Inf行=$NAN"
{
  echo "job=$SLURM_JOB_ID rc=$RC steps=${STEPS:-0} saved=${SAVED:-none} ckpts=$CKN oom=$OOM nan=$NAN"
} > "$BASE/run_status.txt"
cat "$BASE/run_status.txt"

# 判定：只要有 ckpt 落盘且无 OOM/NaN、步数>0、trainer 正常退出，就算本轮完成。
# 长训可能被 --time 正常截断，故 rc 非 0 不必然是失败；但 trainer 真异常（非 0
# 且非 SIGTERM 截断）必须判失败，否则有旧 ckpt 时会把异常中断写成 ROUND_DONE。
# 真失败：无步数、无 ckpt、有 OOM/NaN、或 trainer rc 非 0。
if [ "${STEPS:-0}" = "0" ] || [ "$CKN" = "0" ] || [ "$OOM" != "0" ] || [ "$NAN" != "0" ] || [ "$RC" != "0" ]; then
  echo "FORMAL_1A_FAILED rc=$RC steps=${STEPS:-0} ckpts=$CKN oom=$OOM nan=$NAN"
  exit 1
fi
echo "FORMAL_1A_ROUND_DONE $(date -Is) steps=${STEPS} ckpts=$CKN"
