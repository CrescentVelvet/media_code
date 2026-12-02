#!/bin/bash
#SBATCH --job-name=s1_2xp_resume8
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH --output=/data/00950754/output/stage1_2xp_resume/logs/sbatch_%j.out

# 33 号：2Xplat（1-c）8 卡长程恢复验收（最后一个关卡）
#
# 要证明的东西（单卡 40 步那次证明不了的）：
#   ① 8 卡 DDP 下能恢复：ckpt 只由 rank0 存，8 个 rank 各自 load + load_state_dict，
#      任一 rank 失败必撞 NCCL → 崩或挂；再配 dmon 证 8 张卡都真升载。
#   ② 长程：跨两次 checkpoint_every 边界、经历真实中断→重启（不是伪重启）。
#   ③ 恢复后 LR 仍在**官方 5000 horizon** 的 cosine 上（用 stop_steps 早停，
#      train_steps 保持 5000 —— 改 train_steps 会把 horizon 压到 240，
#      LR 就失去判据意义，这正是 19 号坑）。
#
# 组次设计（stop=240，mid=120）：
#   A  : 连续跑 240，checkpoint_every=120 → ckpt_120 / ckpt_240
#   B1 : 跑 120（同种子同配置）→ ckpt_120，须与 A 的 ckpt_120 逐张量一致
#   B2 : 经 stage1_resume_wrapper.sh 从 B1 的 ckpt_120 续到 240 → ckpt_240
# 判据全在 finesplat/compare_2xplat_8card_resume.py。
set -o pipefail
BASE=/data/00950754/output/stage1_2xp_resume
WORK=$BASE/work
# 日志与 dmon 都放进 WORK：判定脚本按 <workdir>/A.log、B1.log、B2.log、dmon/*.csv 读取
LOGS=$WORK
mkdir -p "$LOGS" "$BASE/yaml" "$WORK/dmon"
STOP=240
MID=120
TWOX=/data/00950754/envs/twoxplat/bin
PYGEN=/data/00950754/envs/finesplat/bin/python

# 清空本轮自产 ckpt：2Xplat auto_resume_job 对**目录**会取最新 ckpt 恢复，
# 残留 ckpt_240 会让本段一启动即「已达步数」秒退 rc=0（24 号踩过的坑）。
for d in ckpt_A ckpt_B; do
    n=$(ls "$WORK/$d"/ckpt_*.pt 2>/dev/null | wc -l)
    [ "$n" != "0" ] && { echo "清理旧产物: $WORK/$d 中 $n 个 ckpt"; rm -f "$WORK/$d"/ckpt_*.pt; }
done

# ---------- 生成 A / B1 / B2 三份 yaml ----------
# 源 = 官方 stage1.server.yaml（train_steps=5000 保持不动），只加 stop_steps，
# 并把桶裁到授权范围（24v/32v OOM 例外，用户已授权）以便在 80G 内跑长程。
"$PYGEN" - <<'PYEOF'
import re, pathlib

BASE = "/data/00950754/output/stage1_2xp_resume"
SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/stage1.server.yaml"
STOP, MID = 240, 120
# 1-b 衔接源：用 24 号作业本轮产出的 ckpt_1b（已在 8 卡下验证过），
# 不用 sata 上的 85K 占位路径（那个文件不存在）。
MVP_CKPT = "/data/00950754/output/stage1_8card/ckpt_1b/ckpt_0000000000000200.pt"


def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).+$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new


def ensure_key(txt, key, val, after="  checkpoint_every:"):
    """键不存在时插入（官方 1-c yaml 没有 reset_training_state 这一项）。"""
    if re.search(rf"(?m)^\s*{key}:", txt):
        return setk(txt, key, val)
    # 插在 checkpoint_every 行之后，保持键落在 training 段内
    new, n = re.subn(rf"(?m)^({after}.*)$",
                     lambda m: m.group(1) + f"\n  {key}: {val}", txt, count=1)
    assert n == 1, f"{key} 插入点未找到（{after}）"
    return new


def build(dst, ckdir, stop, extra=None):
    txt = pathlib.Path(SRC).read_text(encoding="utf-8")
    assert "stop_steps" not in txt, "源配置已含 stop_steps，核对后重写本脚本"
    # train_steps 行带行尾注释（"train_steps: 5000 # 8 GPUs"），用整行插入
    txt, n = re.subn(r"(?m)^(\s*train_steps:[^\n]*)$",
                     lambda m: m.group(1) + f"\n  stop_steps: {stop}", txt, count=1)
    assert n == 1, "未找到 train_steps 行"
    txt = setk(txt, "checkpoint_dir", ckdir)
    txt = setk(txt, "checkpoint_every", MID)     # 240 步内触发两次周期保存
    txt = setk(txt, "mvp_weights_path", f'"{MVP_CKPT}"')
    # 官方 1-c yaml 无 reset_training_state 键（1-b 才有）：A/B1/B2 都是「从 1-b
    # 权重做首次初始化」，必须显式 true，否则会连 1-b 的 optimizer 状态也恢复。
    txt = ensure_key(txt, "reset_training_state", "true")
    # 授权桶（去 24v/32v）；四者必须同长同序
    txt = setk(txt, "num_views", "[6, 12]")
    txt = setk(txt, "target_views", "[6, 6]")
    txt = setk(txt, "batch_size_per_gpu", "[4, 2]")
    txt, n = re.subn(r"(?ms)^(\s*res_dict:\n)(?:\s*- \[[^\]]*\]\n)+",
                     r"\1    - [224, 224]\n    - [224, 224]\n", txt)
    assert n == 1, f"res_dict 替换 {n} 处"
    if extra:
        txt = extra(txt)
    pathlib.Path(dst).write_text(txt, encoding="utf-8")
    print("yaml ->", dst)


# A：连续组。reset=true → 从 1-b ckpt 做「首次初始化」（见上，已在 build 内保证）
def fresh(txt):
    return txt


build(f"{BASE}/yaml/A.yaml", f"{BASE}/work/ckpt_A", STOP, fresh)
build(f"{BASE}/yaml/B1.yaml", f"{BASE}/work/ckpt_B", MID, fresh)
# B2：同一 ckpt 目录，stop 到 240；由 wrapper 决定是否走断点恢复
build(f"{BASE}/yaml/B2.yaml", f"{BASE}/work/ckpt_B", STOP, fresh)
PYEOF

echo "===== yaml 关键字段核对（必须 train_steps=5000 + stop_steps 生效）====="
# 前置门：heredoc 里 python 出错时后续 grep 只会打印空，作业会白跑到
# FileNotFoundError（34 号连踩两次）。先硬断言文件存在，再核字段。
for t in A B1 B2; do
    [ -f "$BASE/yaml/$t.yaml" ] || { echo "❌ 缺 $BASE/yaml/$t.yaml（生成段失败）"; exit 1; }
done
for t in A B1 B2; do
    echo "--- $t ---"
    grep -E "^  (train_steps|stop_steps|checkpoint_every|checkpoint_dir|reset_training_state|mvp_weights_path|num_views|target_views|batch_size_per_gpu):" \
        "$BASE/yaml/$t.yaml"
    # train_steps 必须保持官方 5000（horizon 不能压缩，否则 LR 判据失去意义）
    ts=$(grep -oE "^  train_steps: *[0-9]+" "$BASE/yaml/$t.yaml" | grep -oE "[0-9]+$")
    [ "$ts" = "5000" ] || { echo "❌ $t train_steps=$ts 应为 5000"; exit 1; }
done

# ---------- 启动与监视（只等自然退出，超时判失败）----------
source /data/conda/etc/profile.d/conda.sh
FAILS=0
RES="$WORK/../run_status.txt"
: > "$RES"

launch() {  # $1=tag $2=cap秒 $3..=命令（stdout/stderr 由调用方重定向）
    local tag=$1 cap=$2; shift 2
    local t0=$SECONDS
    "$@" &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if (( SECONDS - t0 > cap )); then
            echo "watchdog[$tag]: 超时 ${cap}s → kill -KILL，本段判失败（非正常完成）"
            kill -KILL "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            return 124
        fi
        sleep 20
    done
    wait "$pid"; return $?
}

# A：连续 240 步
echo ""
echo "===== RUN A (8卡, 连续 240) $(date -Is) ====="
conda activate /data/00950754/envs/twoxplat
nvidia-smi dmon -s um -d 2 -f "$WORK/dmon/A.csv" & DMON=$!
cd /data/00950754/repos/2Xplat
launch A 5400 env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$TWOX/torchrun" --nproc_per_node 8 --master_port $((29000 + RANDOM % 900)) \
    -m src.commands.train --config "$BASE/yaml/A.yaml" > "$LOGS/A.log" 2>&1
RC_A=$?
kill "$DMON" 2>/dev/null || true
conda deactivate
echo "A rc=$RC_A" | tee -a "$RES"

# B1：只跑 120，产出与 A 的 ckpt_120 对拍
echo ""
echo "===== RUN B1 (8卡, 0→120) $(date -Is) ====="
conda activate /data/00950754/envs/twoxplat
nvidia-smi dmon -s um -d 2 -f "$WORK/dmon/B1.csv" & DMON=$!
launch B1 3600 env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$TWOX/torchrun" --nproc_per_node 8 --master_port $((29000 + RANDOM % 900)) \
    -m src.commands.train --config "$BASE/yaml/B1.yaml" > "$LOGS/B1.log" 2>&1
RC_B1=$?
kill "$DMON" 2>/dev/null || true
conda deactivate
echo "B1 rc=$RC_B1" | tee -a "$RES"

# B2：经 wrapper 从 ckpt_120 恢复到 240（wrapper 会打印 RESUME from step 120）
echo ""
echo "===== RUN B2 (8卡, 120→240, 经 resume wrapper) $(date -Is) ====="
conda activate /data/00950754/envs/twoxplat
nvidia-smi dmon -s um -d 2 -f "$WORK/dmon/B2.csv" & DMON=$!
cd /data/00950754/repos/2Xplat
PYBIN="$TWOX/python" NPROC=8 MASTER_PORT=$((29500 + RANDOM % 400)) \
    launch B2 5400 bash /data/00950754/code/media_code/finesplat/stage1_resume_wrapper.sh \
    /data/00950754/repos/2Xplat "-m src.commands.train" "$BASE/yaml/B2.yaml" \
    > "$LOGS/B2.log" 2>&1
RC_B2=$?
kill "$DMON" 2>/dev/null || true
conda deactivate
echo "$RC_B2" > "$WORK/B2.exit"
echo "B2 rc=$RC_B2" | tee -a "$RES"
grep -E "RESUME from step|FRESH init|REFUSE" "$LOGS/B2.log" | tee -a "$RES" || true

# ---------- 恢复瞬间 EMA 探针（2xplat flavor，纯 CPU）----------
# 直接调 2Xplat 真实 auto_resume_job，人造 model=3.0/EMA=1.0 ckpt 逐张量对拍；
# --simulate-bug 重现旧实现的无条件 decay=0，要求必被检出（证明判据有判别力）。
echo ""
echo "===== 恢复瞬间 EMA 探针（2xplat）====="
PROBE=/data/00950754/code/media_code/finesplat/verify_ema_restore_instant.py
"$TWOX/python" "$PROBE" --repo /data/00950754/repos/2Xplat --flavor 2xplat \
    --out "$WORK/restore_probe.json" || echo "PROBE_FAILED"
"$TWOX/python" "$PROBE" --repo /data/00950754/repos/2Xplat --flavor 2xplat --simulate-bug \
    --out "$WORK/restore_probe_bug.json" || echo "BUG_PROBE_FAILED"

# ---------- 判定 ----------
echo ""
echo "===== 判定 (compare_2xplat_8card_resume.py) ====="
"$TWOX/python" /data/00950754/code/media_code/finesplat/compare_2xplat_8card_resume.py \
    "$WORK" "$STOP"
RC_JUDGE=$?

for r in $RC_A $RC_B1 $RC_B2; do [ "$r" = "0" ] || FAILS=$((FAILS + 1)); done
echo ""
echo "===== 汇总 ====="
cat "$RES"
echo "RC_A=$RC_A RC_B1=$RC_B1 RC_B2=$RC_B2 JUDGE_RC=$RC_JUDGE FAILS=$FAILS"
if [ "$RC_JUDGE" = "0" ] && [ "$FAILS" = "0" ]; then
    echo "ALL_DONE $(date -Is)"
    exit 0
fi
echo "RESUME8_FAILED (judge=$RC_JUDGE fails=$FAILS) $(date -Is)"
exit 1
