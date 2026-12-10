#!/bin/bash
#SBATCH --job-name=exp448_smoke
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=02:00:00
#SBATCH --output=/data/sata/00950754/stage1_exp448/logs/sbatch_%j.out

# 43 号：448²/p8/10v 自一致实验的 **200 步冒烟**（唯一目的：把未知量测出来）
#
# 方案：finesplat/ABLATION_448_P8_GPP64.md（§5 显存与步速、§6.3 定性检查）
#
# 为什么必须先冒烟：方案 §5.3 的两项最大未知（显存峰值、s/step）**区间太宽**
#   （3~6 s/step、70~142h），差 2 倍。而且 `batch_size_per_gpu` 该取 1 还是 2
#   完全取决于实测显存。冒烟 200 步就能把这两个数字钉死，成本 ~20 分钟。
#
# 本脚本只跑 200 步，**不产出可交付权重**，判定看：
#   ① 显存峰值（dmon）→ 决定 batch 能否 2
#   ② s/step 中位数 → 回填方案 §5.3、决定 85K 要多久
#   ③ 无 OOM / 无 NaN / 无 Inf
#   ④ 前若干步的 render 值域与 psnr（§6.3 诊断项，不作硬门）
#
# ⚠️ 硬门前置（未过不许冒烟，更不许正式训练）：
#   9 号转换产物存在 + 01e --full 等价性通过 + 01f 配置 40 项断言通过。
#   本脚本把它们做成 preflight，失败直接退非零，一秒钟都不训练。
#
# ⚠️ 与 38 号（1-b）的关键差别：
#   - 起点是 `mvp.pt` 转换产物（**不是** 1-a 的 ckpt），走 `reset_training_state: true`
#   - 模型类 `model.mvp.MVPModel`（per-pixel xyz），**不是** `mvp_offset`
#   - 头 1472 行（64×23），**不是** 224/92 行 → 51 号的 cfg_for_ckpt 自动判阶段会失败，
#     所以 44 号必须显式传 CFG_STAGE 或用本文的评测入口（见 45 号说明）
#   - 入口仍是 `train_stage3.py`（动态桶），配置是 exp448_p8_10v.server.yaml
set -o pipefail

SMOKE=${SMOKE_STEPS:-200}          # 冒烟墙钟上限，可覆盖但别调大
BASE=/data/sata/00950754/stage1_exp448
LOGS=$BASE/logs
CK=$BASE/ckpt_smoke
YAML=$BASE/yaml
DMON=$BASE/dmon
PYTRAIN=/data/00950754/envs/mvp/bin/python
PYGEN=/data/00950754/envs/finesplat/bin/python
REPO=/data/00950754/repos/MVP
MC=/data/00950754/code/media_code
FSDIR=$MC/finesplat
SRCCFG=$FSDIR/configs/stage1/exp448_p8_10v.server.yaml
CVT=$BASE/ckpt_mvp_p8_op0.pt
LOG=$LOGS/exp448_smoke.log
mkdir -p "$LOGS" "$YAML" "$CK" "$DMON"

echo "===== [0] 前置核验 $(date -Is) ====="
echo "${SLURM_JOB_ID:-unknown}" > "$BASE/last_job_smoke"
fail() { echo "PREFLIGHT_FAIL: $*"; exit 1; }

# ── 0.1 代码与数据在位
[ -f "$REPO/train_stage3.py" ] || fail "缺 $REPO/train_stage3.py"
[ -f "$SRCCFG" ] || fail "缺实验配置 $SRCCFG"
[ -f "$FSDIR/01f_check_exp448_config.py" ] || fail "缺 01f 配置断言脚本"
[ -f "$FSDIR/01e_check_opacity_equiv.py" ] || fail "缺 01e 等价性脚本"
[ -f "$FSDIR/mvp_pt_to_p8_op0.py" ] || fail "缺 9 号转换脚本"
# 训练清单与数据目录：data_path 是**相机 json 清单**，不是场景 ID 清单（见下）
[ -d /data/sata/00950754/dl3dv/dl3dv_960_fs/train ] || fail "缺 960P 训练目录"
grep -q "\[stage1-repro\]" "$REPO/train_stage3.py" || fail "trainer 缺 [stage1-repro] 补丁"
grep -q "\[stage1c-w5\]" "$REPO/train_stage3.py" || fail "trainer 缺 [stage1c-w5] 停步/末步保存补丁"
[ -f "$REPO/model/mvp.py" ] || fail "缺 model/mvp.py（本实验的模型类）"

# ── 0.2 预处理补丁：square_crop 在 **data/dataset.py** 上，不在根目录 dataset.py
# 方案 §4.3 / 待核实 8、11：未打补丁时 data/dataset.py:34 的 resize_and_crop 是
# 3 参数版本，直接 cv2.resize 拉伸，`square_crop: true` 会被**静默忽略**。
# 本检查只报状态不硬退（补丁由 stage1ab_setup.py 打），但会喊得很响。
if grep -q "\[stage1-repro\]" "$REPO/data/dataset.py" 2>/dev/null; then
  echo "  ✅ data/dataset.py 已有 [stage1-repro] 补丁（square_crop 生效）"
  HAS_SC_PATCH=1
else
  echo "  ⚠️ data/dataset.py **没有** [stage1-repro] 补丁"
  echo "     ⇒ square_crop: true 会被静默忽略，实际是 960×540 直接拉伸到 448×448"
  echo "     ⇒ 宽高比被压扁（横向 0.47×、纵向 0.83× 不等比），与方案 §4.3 的声明不符"
  echo "     处置：先跑 finesplat/stage1ab_setup.py 的补丁，或显式接受拉伸并在报告里写明"
  HAS_SC_PATCH=0
fi

# ── 0.3 起点权重：转换产物必须在，且 sha256 要对上元数据
[ -f "$CVT" ] || fail "缺转换后的起点权重 $CVT（先跑 mvp_pt_to_p8_op0.py）"
[ -f "$CVT.meta.json" ] || fail "缺 $CVT.meta.json（转换脚本会自动写，缺了说明转换不完整）"
echo "  起点权重: $CVT ($(du -h "$CVT" | cut -f1))"

# ── 0.4 硬门 A：权重本身形状/键正确（不需 GPU，秒级）
"$PYTRAIN" "$FSDIR/mvp_pt_to_p8_op0.py" --check-only --out "$CVT" \
  || fail "起点权重自检失败（--check-only）"

# ── 0.5 硬门 B：01f 配置 40 项语义断言（防 yaml 静默失效）
"$PYGEN" "$FSDIR/01f_check_exp448_config.py" --config "$SRCCFG" \
  || fail "01f 配置语义断言失败"

# ── 0.6 生成冒烟 yaml：源=实验配置，只改 落盘目录 / 步数 / ckpt 频率
"$PYGEN" - <<'PYEOF'
import os, re, pathlib

SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/exp448_p8_10v.server.yaml"
DST = "/data/sata/00950754/stage1_exp448/yaml/exp448_smoke.yaml"
CK = "/data/sata/00950754/stage1_exp448/ckpt_smoke"
CVT = "/data/sata/00950754/stage1_exp448/ckpt_mvp_p8_op0.pt"
SMOKE = int(os.environ.get("SMOKE_STEPS", "200"))

txt = pathlib.Path(SRC).read_text(encoding="utf-8")

def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new

txt = setk(txt, "resume_ckpt", f'"{CVT}"')
txt = setk(txt, "checkpoint_dir", f'"{CK}"')
# 首次启动：只取权重，optimizer/scheduler/EMA/步数全清零（方案 §3.2.1）
txt = setk(txt, "reset_training_state", "true")
# 冒烟：train_steps 是 cosine horizon，必须保持 120000（否则曲线形状变）
# stop_steps 才是墙钟/步数上限
txt = setk(txt, "stop_steps", SMOKE)
# 冒烟每 100 步存一次，用来验「保存→可加载」链路（正式仍用 5000）
txt = setk(txt, "checkpoint_every", 100)

pathlib.Path(DST).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(DST).write_text(txt, encoding="utf-8")

# ---- 生成后逐项断言（防 setk 静默改错）----
want = {
    "reset_training_state": "true",
    "stop_steps": str(SMOKE),
    "train_steps": "120000",          # horizon 不能因冒烟而变
    "checkpoint_every": "100",
    "num_views": "[10]",
    "target_views": "[10]",
    "batch_size_per_gpu": "[1]",      # 冒烟先按最保守的 1；显存够就由 44 号提到 2
    "group_size": "2",
    "patch_size": "8",
    "opacity_degree": "0",
    "sh_degree": "1",
}
new = pathlib.Path(DST).read_text(encoding="utf-8")
for k, v in want.items():
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?$", new)
    assert m, f"生成后找不到 {k}"
    got = m.group(1).strip()
    assert got == v, f"{k} 期望 {v!r}，实际 {got!r}"
    print(f"  OK {k} = {v}")
# 模型类必须是 mvp（per-pixel xyz），不是 mvp_offset
m = re.search(r"(?m)^\s*class_name:\s*(.+?)\s*$", new)
assert m and m.group(1).strip() == "model.mvp.MVPModel", \
    f"class_name 应为 model.mvp.MVPModel，实际 {m.group(1) if m else None}"
print(f"  OK class_name = {m.group(1).strip()}")
print("yaml ->", DST)
PYEOF
[ $? = 0 ] || fail "冒烟 yaml 生成或断言失败"

# ── 0.7 训练清单：data_path 必须指向 **json 清单**，且每行文件真实存在
# 方案 §3.0.2：data/dataset.py:49-57 逐行读路径，非绝对路径会拼成
# `<清单所在目录>/<行>`。23 号产出的 train_scenes.txt 是**场景 ID**，
# 不是 json 路径，直接塞进 data_path 会让 dataset 打不开任何一条样本。
DP=$("$PYGEN" - "$YAML/exp448_smoke.yaml" <<'PYEOF'
import re, sys, pathlib
txt = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
m = re.search(r'(?m)^\s*data_path:\s*"?([^"\n]+)"?', txt)
print(m.group(1).strip() if m else "")
PYEOF
)
echo "  data_path = ${DP:-（空）}"
[ -n "${DP:-}" ] || fail "yaml 里读不到 data_path"
[ -f "$DP" ] || fail "data_path 指向的文件不存在: $DP"
NLINE=$(grep -c . "$DP" 2>/dev/null || echo 0)
echo "  清单行数 = $NLINE"
[ "$NLINE" -ge 100 ] || fail "清单只有 $NLINE 行，太少（疑似塞进了场景 ID 清单）"
# 抽首行判形态：必须是 .json 结尾的路径，不能是裸 scene_id
FIRST=$(grep -m1 . "$DP")
case "$FIRST" in
  *.json) echo "  ✅ 首行是 json 路径: $(basename "$FIRST")" ;;
  *) fail "首行不是 .json 路径（是 '$FIRST'）——data_path 要相机 json 清单，不是场景 ID 清单" ;;
esac
# 抽 3 行验存在性（全量 exists 检查在 960P 上要扫 1 万条，冒烟不做）
CHK=$(grep -m3 . "$DP" | while read -r p; do
        case "$p" in /*) ;; *) p="$(dirname "$DP")/$p" ;; esac
        [ -f "$p" ] && echo OK || echo "MISS $p"
      done)
echo "$CHK" | sed 's/^/    /'
echo "$CHK" | grep -q "^MISS" && fail "清单里的相机 json 有缺失（见上）"

echo ""
echo "===== [1] 200 步冒烟（8 卡）$(date -Is) ====="
echo "起点: $CVT（mvp.pt 转 opacity_degree=0，patch=8）"
echo "步数: ${SMOKE}（train_steps horizon 仍 120000）"
echo "目标: 只测显存与步速，不产出可交付权重"

source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/mvp
# dmon 5 秒一采，用于取显存峰值（hbm 列）与利用率
nvidia-smi dmon -s um -d 5 -f "$DMON/exp448_smoke.csv" &
DMON_PID=$!
cd "$REPO"

LOG_LINES_BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
echo "日志基线行数: ${LOG_LINES_BEFORE}（断言只看这之后的新增行）"

env WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$PYTRAIN" -m torch.distributed.run --nproc_per_node 8 --master_port 29531 \
    train_stage3.py --config "$YAML/exp448_smoke.yaml" > >(tee -a "$LOG") 2>&1 &
TRAIN=$!
trap 'echo "SIGTERM: 转给 trainer"; kill -TERM $TRAIN 2>/dev/null' TERM

tail_new() { tail -n +$((LOG_LINES_BEFORE + 1)) "$LOG" 2>/dev/null; }

# ── 断言：加载路径必须是「载入权重 + 无 optimizer 恢复」
# reset_training_state=true 时 auto_resume_job 只 load model，打印
# "Loaded model from ... the status is ..."；**不应**出现 "Resumed optimizer"。
echo "等待 trainer 载入转换权重..."
OK=0
for i in $(seq 1 60); do
  if tail_new | grep -aq "Loaded model from"; then OK=1; break; fi
  kill -0 $TRAIN 2>/dev/null || break
  sleep 10
done
if [ "$OK" != "1" ]; then
  echo "LOAD_ASSERT_FAIL: 10 分钟内未见 'Loaded model from'"
  tail_new | tail -30
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi
tail_new | grep -a "Loaded model from" | head -1

if tail_new | grep -aq "Resumed optimizer and lr_scheduler from"; then
  echo "RESET_ASSERT_FAIL: 出现 optimizer 恢复日志"
  echo "  ⇒ reset_training_state 未生效；转换产物不含 optimizer 状态，"
  echo "    这会让 optimizer 用空状态起步或直接报错，必须先查 yaml"
  kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
  exit 1
fi
echo "  ✅ 无 optimizer 恢复日志（reset_training_state=true 生效）"

# ── 断言：头形状必须是 1472（不是 1984/224/92），且 missing 只能是 loss_computer.*
#
# ⚠️ 这里不能断言 missing_keys 为空。实测 `mvp.MVPModel` 有 228 个键，而
# `mvp.pt` 只存 162 个 —— 差的 66 个**全部是 `loss_computer.*`**（VGG19
# perceptual loss）。那部分权重按设计来自外部 `imagenet-vgg-verydeep-19.mat`
# （`model/loss.py:37-66`，`requires_grad=False` 冻结），本来就不进 checkpoint。
# 所以「missing=0」是错的期望，写成那样会天天误报。
#
# 真正要防的是 `strict=False` 掩盖主干缺键：只要 missing 里出现任何
# **非** loss_computer 前缀，就是权重文件不对或有键被转换丢了 → 必须 fail。
LOADLINE=$(tail_new | grep -a "Loaded model from" | head -1)
echo "  $LOADLINE"
if echo "$LOADLINE" | grep -aq "missing_keys="; then
  # ⚠️ 必须用 `[^]]*` 非贪婪。写成 `\(.*\)` 会把后面的 `unexpected_keys=[]`
  #    一起吃进来，导致「全是 loss_computer」也被判成 FAIL（已实测踩到）。
  MISSING=$(echo "$LOADLINE" | sed -n "s/.*missing_keys=\[\([^]]*\)\].*/\1/p")
  echo "  missing_keys: ${MISSING:-<空>}"
  # 逐个拆开，凡不以 loss_computer. 开头的都是真问题
  BAD=$(echo "$MISSING" | tr ',' '\n' | tr -d " '[]" | grep -v '^$' \
        | grep -v '^loss_computer\.' | head -5)
  if [ -n "${BAD:-}" ]; then
    echo "  ❌ 出现非 loss_computer 的缺失键（权重文件不对或转换丢键）："
    echo "$BAD" | sed 's/^/       /'
    echo "LOAD_ASSERT_FAIL: 主干键缺失"
    exit 1
  fi
  echo "  ✅ missing 全部是 loss_computer.*（VGG 从 .mat 加载，非 checkpoint 责任）"
else
  echo "  ℹ️ 日志里没有 missing_keys 字段（可能 strict 加载成功），跳过该断言"
fi
if tail_new | grep -aqE "unexpected_keys=\['[^']" ; then
  echo "  ❌ load_state_dict 有 unexpected_keys（转换不该引入新键）："
  tail_new | grep -aE "unexpected_keys=" | head -2
  echo "LOAD_ASSERT_FAIL: 存在 unexpected_keys"
  exit 1
fi

# ── 断言：步数从 1 起（reset 后 cur_train_step=0，首步打印 1）
FIRST=""
for i in $(seq 1 40); do
  FIRST=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | head -1 | grep -oE "[0-9]+")
  [ -n "${FIRST:-}" ] && break
  sleep 10
done
echo "  首步 = ${FIRST:-unknown}"
case "${FIRST:-}" in
  ""|1) ;;
  *) if [ "${FIRST:-0}" -gt 1000 ]; then
       echo "START_STEP_ASSERT_FAIL: 首步 ${FIRST} 过大，疑似误接了别的 ckpt 的步数"
       kill -TERM $TRAIN 2>/dev/null; sleep 5; kill -KILL $TRAIN 2>/dev/null
       exit 1
     fi ;;
esac

# ── 等 200 步跑完或自然退出（最多 90 分钟，冒烟不该更久）
echo "等待跑到 ${SMOKE} 步..."
for i in $(seq 1 540); do
  kill -0 $TRAIN 2>/dev/null || break
  LAST=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | tail -1 | grep -oE "[0-9]+")
  if [ -n "${LAST:-}" ] && [ "${LAST:-0}" -ge "$SMOKE" ]; then
    echo "  已到 ${LAST} 步，等 trainer 自行退出（stop_steps 会触发保存）"
    break
  fi
  sleep 10
done

# 给它时间做末步保存与退出；仍不退出就礼貌终止（冒烟目的已达成）
for i in $(seq 1 30); do
  kill -0 $TRAIN 2>/dev/null || break
  sleep 10
done
if kill -0 $TRAIN 2>/dev/null; then
  echo "  trainer 仍在跑（可能 stop_steps 尚未触发），发送 TERM"
  kill -TERM $TRAIN 2>/dev/null
  sleep 20
  kill -KILL $TRAIN 2>/dev/null || true
fi
wait $TRAIN 2>/dev/null
RC=$?
trap - TERM
sleep 5
kill "$DMON_PID" 2>/dev/null || true

echo ""
echo "===== [2] 结果核验与回填数字 $(date -Is) ====="
STEPS=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | grep -oE "[0-9]+" | sort -n | tail -1)
OOM=$(tail_new | grep -acE "CUDA out of memory" 2>/dev/null); OOM=${OOM:-0}
NAN=$(tail_new | grep -acE "(loss|Loss|total).{0,24}(nan|NaN|inf|Inf)" 2>/dev/null); NAN=${NAN:-0}
CKN=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)

# 步速：取 Iter Time 的中位数（单条噪声大）
ITERS=$(tail_new | grep -a -oE "Iter Time: [0-9.]+s" | grep -oE "[0-9.]+" | sort -n)
NIT=$(echo "$ITERS" | grep -c . 2>/dev/null || echo 0)
if [ "${NIT:-0}" -gt 0 ]; then
  MED=$(echo "$ITERS" | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
  P90=$(echo "$ITERS" | awk '{a[NR]=$1} END{print a[int(NR*0.9)]}')
  echo "  s/step: 中位 ${MED}s  p90 ${P90}s  （n=${NIT}）"
else
  MED=""; P90=""
  echo "  ⚠️ 日志里没抓到 Iter Time"
fi

# 显存峰值：dmon 的 hbm 列（MiB）
if [ -f "$DMON/exp448_smoke.csv" ]; then
  GMEM=$(grep -v "^#" "$DMON/exp448_smoke.csv" 2>/dev/null | awk '$2 ~ /^[0-9]+$/ {print $2}' | sort -n | tail -1)
  echo "  显存峰值(dmon hbm 最大) = ${GMEM:-?} MiB"
  echo "  （H100 80GiB 卡，超过 ~76000 MiB 就别想 batch=2）"
else
  GMEM=""
fi

# 训练期损失趋势（诊断）
echo "  最近 5 条 loss 行:"
tail_new | grep -aE "loss:" | tail -5 | sed 's/^/    /'

# 85K 要多久（按中位步速线性外推，仅供决策）
if [ -n "${MED:-}" ]; then
  HRS=$(awk -v s="$MED" 'BEGIN{printf "%.1f", s*85000/3600}')
  HRS5=$(awk -v s="$MED" 'BEGIN{printf "%.1f", s*5000/3600}')
  echo "  外推：5K 阶段验收 ~${HRS5}h，85K 正式 ~${HRS}h（中位步速，未计评测与重启）"
fi

STATUS="ok"
[ "${STEPS:-0}" -lt $((SMOKE / 2)) ] && { STATUS="too_few_steps"; }
[ "$OOM" != "0" ] && STATUS="oom"
[ "$NAN" != "0" ] && STATUS="nan"
echo "trainer rc=$RC  终步=${STEPS:-0}  ckpt数=$CKN  OOM=$OOM  NaN/Inf=$NAN"

{
  echo "job=${SLURM_JOB_ID:-unknown} rc=$RC steps=${STEPS:-0} ckpts=$CKN oom=$OOM nan=$NAN"
  echo "sec_per_step_med=${MED:-?} sec_per_step_p90=${P90:-?} n_iter=${NIT:-0}"
  echo "gpu_mem_peak_mib=${GMEM:-?} has_square_crop_patch=$HAS_SC_PATCH"
  echo "status=$STATUS"
} > "$BASE/run_status_smoke.txt"
cat "$BASE/run_status_smoke.txt"

echo ""
echo "===== [3] 判定 ====="
if [ "$STATUS" != "ok" ]; then
  echo "SMOKE_FAILED status=$STATUS"
  echo "  处置见方案 §5.2：OOM 就先 batch=1；仍 OOM 说明本配置在 80GiB 不可行，"
  echo "  必须回到设计层（降分辨率或换 mvp_offset 子网格），那是新决策不是调参。"
  exit 1
fi
echo "  ✅ 无 OOM / 无 NaN / 步数达标"
echo "  ⚠️ 但这只是「跑得动」，**不代表模型在工作**。下一步必做："
echo "     ① 44 号正式训练前先看 §6.3 定性检查（render 值域、psnr vs flat）"
echo "     ② batch 该取 1 还是 2，看上面的 gpu_mem_peak_mib 决定，并写进 44 号"
echo "     ③ 把 sec_per_step_med 回填方案 §5.3 与 §11 待核实项 1、2"
echo "SMOKE_DONE $(date -Is) steps=${STEPS:-0} sps=${MED:-?}s mem=${GMEM:-?}MiB"
