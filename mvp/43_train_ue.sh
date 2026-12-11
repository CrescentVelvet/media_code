#!/usr/bin/env bash
# 43_train_ue.sh — UE 增训实验的通用训练入口（跨机可跑，不绑任何集群路径）
#
# 设计纪律（本实验的核心）
# ------------------------
# 只增训人像数据，**训练逻辑必须与原代码完全一致**。因此本脚本：
#   1) 不复制、不改写 train_stage3.py / model/ / loss/ 任何代码，直接调官方入口；
#   2) 配置由 43a 从官方 train_stage3.yaml 派生，且 43a 断言"白名单外的键零差异"；
#   3) 只在外面加 preflight / 日志断言 / 收尾核验，不改变训练语义。
#
# 三种模式互斥（§4.1）：
#   MODE=first    首次增训：从 mvp_init.pt 只取权重，重置 optimizer/scheduler/步数
#   MODE=smoke    工程冒烟：同 first 的初始化，但 stop_steps 提前结束（lr 日程不变）
#   MODE=resume   断点恢复：不设 resume_ckpt，恢复 model/EMA/optimizer/scheduler/步数
#
# 用法
# ----
#   ARM=a2 MODE=first NPROC=8 OUT=/data/sata/.../mvp_ue bash mvp/43_train_ue.sh
#   ARM=a1 MODE=smoke STOP_STEPS=100 NPROC=1 OUT=... bash mvp/43_train_ue.sh
#   ARM=a2 MODE=resume NPROC=8 OUT=... bash mvp/43_train_ue.sh
#
# 退出码：0 成功 / 2 前置失败 / 3 资源不足 / 4 配置断言失败 / 5 训练失败 / 6 收尾核验失败
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

ARM="${ARM:-a2}"
MODE="${MODE:-first}"
NPROC="${NPROC:-8}"
# stop_steps 默认值按模式区分（原来统一 100 会让"正式 first 训练"只跑 100 步就
# 正常退出并打印成功 —— 等于把阶段完成误报成正式完成）：
#   smoke  -> 100（工程冒烟的固定终点）
#   first/resume -> 0（跑满 train_steps=20000；分段时由调用方显式传 STOP_STEPS）
if [ -z "${STOP_STEPS:-}" ]; then
  case "$MODE" in
    smoke) STOP_STEPS=100 ;;
    *)     STOP_STEPS=0 ;;
  esac
fi
MASTER_PORT="${MASTER_PORT:-29541}"
PYBIN="${PYBIN:-python}"
# 训练产物根目录（yaml / init / ckpt / logs 都在其下）
OUT="${OUT:-$SCRIPT_DIR/../mvp_ue_runs}"
# 官方仓（含 train_stage3.py）
MVP_REPO="${MVP_REPO:-/mnt/c/code/MVP}"
# 原始权重
MVP_WEIGHT="${MVP_WEIGHT:-$HOME/model/mvp/mvp.pt}"
# 数据清单：A1=DL3DV，A2=UE 86 例
DATA_LIST_A1="${DATA_LIST_A1:-$MVP_REPO/data/dl3dv_train.txt}"
DATA_LIST_A2="${DATA_LIST_A2:-}"
# 磁盘余量门槛（GB）：按实测 ckpt 大小 × 剩余保存数计算，不再写死 80G。
#   实测 2026-12-10 蓝区 H100：一个完整训练 ckpt = 4.889 GB
#   （model + EMA + AdamW + scheduler + loss 模块，train_stage3.py:235-242）。
#   预算 = ckpt 大小 × 本次还要保存的个数。first 跑满 20K、每 1000 保存 -> 20 个 ≈ 98G；
#   分段/续训时只需为「剩余保存数」留空间，不再按整段预算。
CKPT_SIZE_GB="${CKPT_SIZE_GB:-4.89}"
MIN_FREE_GB="${MIN_FREE_GB:-}"   # 显式给值时优先，否则下面按剩余保存数推算
# 目标卡已用显存超过此值即视为被占用（单卡 16v/bs4 实测峰值 ~30G，H100 80G）
MIN_GPU_FREE_USED_MIB="${MIN_GPU_FREE_USED_MIB:-2000}"
WANDB_MODE_VAL="${WANDB_MODE_VAL:-offline}"

OUT="$(cd "$OUT" 2>/dev/null && pwd || (mkdir -p "$OUT" && cd "$OUT" && pwd))"
INIT_CKPT="$OUT/init/mvp_init.pt"
YAML_DIR="$OUT/yaml"
TAG="${ARM}_${MODE}"
# ckpt 目录按 arm 定，模式不参与：
#   first 与 resume 必须共用同一目录，否则 resume 找不到 first 的 ckpt（接不上进度）；
#   smoke 单独目录，避免冒烟产物混进正式训练、也避免 resume 误续冒烟 ckpt。
if [ -z "${CKPT_DIR:-}" ]; then
  if [ "$MODE" = "smoke" ]; then
    CKPT_DIR="$OUT/ckpt/${ARM}_smoke"
  else
    CKPT_DIR="$OUT/ckpt/${ARM}"
  fi
fi
LOG_DIR="$OUT/logs"
LOG="$LOG_DIR/${TAG}.log"
STATUS="$OUT/run_status_${TAG}.txt"
mkdir -p "$YAML_DIR" "$LOG_DIR" "$CKPT_DIR"

fail() {
  local msg="$1" code="${2:-2}"
  echo "❌ $msg" >&2
  echo "$msg" > "$STATUS"
  exit "$code"
}

echo "🚀 [43] UE 增训训练入口"
echo "  arm=$ARM mode=$MODE nproc=$NPROC stop_steps=$STOP_STEPS"
echo "  repo=$MVP_REPO"
echo "  输出=$OUT"

# ---------------------------------------------------------------- 0. 参数校验
case "$ARM" in a1|a2) ;; *) fail "ARM 必须是 a1/a2（实际 $ARM）" 2 ;; esac
case "$MODE" in first|smoke|resume) ;; *) fail "MODE 必须是 first/smoke/resume（实际 $MODE）" 2 ;; esac

echo ""
echo "===== [0] 前置核验 ====="
[ -f "$MVP_REPO/train_stage3.py" ] || fail "缺 $MVP_REPO/train_stage3.py"
grep -q "\[stage1-repro\]" "$MVP_REPO/train_stage3.py" || fail "train_stage3.py 缺 [stage1-repro] 补丁"
grep -q "\[stage1c-w5\]" "$MVP_REPO/train_stage3.py" || fail "train_stage3.py 缺 [stage1c-w5] 补丁（无 stop_steps 支持）"

if [ "$ARM" = "a1" ]; then
  DATA_LIST="$DATA_LIST_A1"
else
  [ -n "$DATA_LIST_A2" ] || fail "A2 需要 DATA_LIST_A2 指向 UE 训练清单"
  DATA_LIST="$DATA_LIST_A2"
fi
[ -f "$DATA_LIST" ] || fail "数据清单不存在: $DATA_LIST"
NLIST=$(grep -c . "$DATA_LIST")
[ "$NLIST" -gt 0 ] || fail "数据清单为空: $DATA_LIST"
echo "  数据清单 $DATA_LIST ：$NLIST 行"

# 首次/冒烟必须有原始权重；断点恢复不需要
if [ "$MODE" != "resume" ]; then
  [ -f "$MVP_WEIGHT" ] || fail "缺原始权重 $MVP_WEIGHT"
fi

# 【三臂公平性】first/smoke 必须从干净目录起步：
#   checkpoint_dir 里已有 ckpt 说明这个臂跑过（或跑挂过），此时 reset_training_state=true
#   虽然会重置步数，但旧 ckpt 仍留在目录里，后续 resume 会挑到不属于本轮的那个；
#   评测也可能拿错文件。要求显式确认，不默默续用。
if [ "$MODE" != "resume" ]; then
  if [ -n "$(ls -1 "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | head -1)" ]; then
    echo "  ❌ $CKPT_DIR 里已有旧 ckpt（$(ls -1 "$CKPT_DIR"/ckpt_*.pt | wc -l) 个）"
    ls -1t "$CKPT_DIR"/ckpt_*.pt | head -3 | sed 's/^/     /'
    if [ "${ALLOW_DIRTY_OUT:-0}" = "1" ]; then
      echo "  ⚠️ ALLOW_DIRTY_OUT=1：显式覆盖本检查，旧 ckpt 保留在目录内"
    else
      fail "首次训练拒绝复用非空 ckpt 目录。换 OUT，或先移走旧 ckpt；确认要覆盖设 ALLOW_DIRTY_OUT=1" 2
    fi
  fi
fi

# 磁盘余量（训练 ckpt 在此盘）。
# 门槛按「本次还要保存几个 ckpt」推算，而不是写死 80G（旧值低于实测 98G/臂，
# 会让磁盘真不足时照样放行）。剩余保存数：
#   smoke              -> 1（只在 stop_steps 存一次）
#   first 跑满 20000   -> ceil(20000/1000) = 20
#   first/resume 分段  -> ceil((STOP_STEPS - 已有最新步数)/1000) + 1（留一个余量）
CKPT_EVERY=1000
if [ "$MODE" = "smoke" ]; then
  N_SAVE=1
else
  resumed_step=0
  if [ -d "$CKPT_DIR" ]; then
    _last=$(ls -1 "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | sort | tail -1)
    # ckpt_0000000000000100.pt -> 100（文件名是前向计数，够用于估算保存数）
    [ -n "${_last:-}" ] && resumed_step=$((10#$(basename "$_last" .pt | sed 's/^ckpt_0*//' )))
    resumed_step=${resumed_step:-0}
  fi
  target_step=${STOP_STEPS}
  [ "${target_step:-0}" -le 0 ] && target_step=20000
  remain=$(( (target_step - resumed_step + CKPT_EVERY - 1) / CKPT_EVERY + 1 ))
  [ "$remain" -lt 1 ] && remain=1
  N_SAVE=$remain
fi
if [ -z "${MIN_FREE_GB:-}" ]; then
  MIN_FREE_GB=$(awk -v a="$CKPT_SIZE_GB" -v b="$N_SAVE" 'BEGIN{printf "%d", a*b + 10}')
  echo "  磁盘门槛按实测推算: ${CKPT_SIZE_GB}G/ckpt × ${N_SAVE} 个 + 10G 余量 = ${MIN_FREE_GB}G"
fi
FREE_GB=$(df -BG --output=avail "$CKPT_DIR" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "$FREE_GB" ] && [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
  fail "磁盘余量 ${FREE_GB}G < 门槛 ${MIN_FREE_GB}G（$CKPT_DIR，预计还要存 ${N_SAVE} 个 ckpt）" 3
fi
echo "  磁盘余量 ${FREE_GB:-?}G ≥ ${MIN_FREE_GB}G"

# 显存预检：裸跑没有调度器保护，抢卡=事故（实测被 48G 孤儿进程挤到 OOM）。
# 只查前 NPROC 张卡（本机直连单机；多机请各自在本机跑本脚本）。
if command -v nvidia-smi >/dev/null 2>&1; then
  VIZ="${CUDA_VISIBLE_DEVICES:-}"
  if [ -n "$VIZ" ]; then
    MAP=(${VIZ//,/ })
  else
    MAP=($(seq 0 $((NPROC - 1))))
  fi
  SHORT=0
  for gi in "${MAP[@]}"; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gi" 2>/dev/null | tr -dc '0-9')
    TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$gi" 2>/dev/null | tr -dc '0-9')
    if [ -n "$USED" ] && [ "${USED:-0}" -gt "$MIN_GPU_FREE_USED_MIB" ]; then
      echo "  ⚠️ GPU$gi 已用 ${USED}/${TOTAL} MiB（>${MIN_GPU_FREE_USED_MIB} 视为被占用）"
      SHORT=1
    else
      echo "  GPU$gi 空闲（已用 ${USED:-?}/${TOTAL:-?} MiB）"
    fi
  done
  if [ "$SHORT" = "1" ]; then
    echo "  ❌ 目标卡上有他人/残留进程。裸跑无调度器保护，拒绝启动。"
    echo "     查占用: nvidia-smi --query-compute-apps=pid,used_memory --format=csv"
    echo "     若是自己上次的孤儿: pkill -u \$(whoami) -f train_stage3"
    fail "显存不足或被占用（门槛 ${MIN_GPU_FREE_USED_MIB} MiB）" 3
  fi
fi

echo "  repo HEAD(mvp) = $(git -C "$MVP_REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "  media_code HEAD = $(git -C "$SCRIPT_DIR/.." rev-parse --short HEAD 2>/dev/null || echo '?')"

# --------------------------------------------------- 1. 生成初始化 ckpt（43b）
echo ""
echo "===== [1] 初始化 ckpt ====="
if [ "$MODE" = "resume" ]; then
  echo "  resume 模式：不生成/不覆盖初始化 ckpt（从 $CKPT_DIR 最新 ckpt 恢复）"
  EXISTING=$(ls -1 "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | sort | tail -1)
  [ -n "$EXISTING" ] || fail "resume 模式下 $CKPT_DIR 里没有可恢复的 ckpt" 2
  echo "  将恢复自: $(basename "$EXISTING")"
  # ⚠️ 超目标/已达标必须在**启动前**判定，不能留到训练结束（原实现放在收尾比较）。
  # 原因：trainer 只在 `cur_train_step == total_forward_limit` 时停（train_stage3.py:153），
  # 而 cur_train_step 只增不减。若恢复点已越过目标（例：从 100 步恢复、目标 15），
  # 永远不会再等于 15 —— 训练既停不下来也不报错，等于失控。
  RESUME_STATE=$("$PYBIN" - "$EXISTING" "$STOP_STEPS" <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
stop = int(sys.argv[2])
fwd = int(ck.get("fwdbwd_pass_step", -1))
pup = ck.get("param_update_step", -1)
target = stop if stop > 0 else 20000
if fwd < 0:
    print("ERR -1 %s %d" % (pup, target)); sys.exit(3)
print("OVER" if fwd > target else ("DONE" if fwd == target else "OK"), fwd, pup, target)
PYEOF
)
  RS_RC=$?
  [ "$RS_RC" -eq 0 ] || fail "读取恢复 ckpt 步数失败（rc=$RS_RC，ckpt=$EXISTING）" 2
  read -r RS_VERDICT RS_FWD RS_PUP RS_TARGET <<< "$RESUME_STATE"
  echo "  恢复点 fwdbwd_pass_step=$RS_FWD param_update_step=$RS_PUP 目标=$RS_TARGET -> $RS_VERDICT"
  if [ "$RS_VERDICT" = "OVER" ]; then
    fail "恢复点 $RS_FWD 已超过目标 $RS_TARGET：trainer 只在『相等』时停，起训将失控。
     处理（二选一）：① 把 STOP_STEPS 调大到 > $RS_FWD；② 将目标那一步的 ckpt 单独放到干净目录，再用 OUT 指过去" 2
  elif [ "$RS_VERDICT" = "DONE" ]; then
    echo "  ✅ 恢复点恰好等于目标 $RS_TARGET：预算已完成，不启动训练"
    echo "arm=$ARM mode=$MODE skipped=already_at_target step=$RS_PUP" > "$STATUS"
    exit 0
  fi
else
  INIT_LOG="$LOG_DIR/${TAG}_initckpt.log"
  "$PYBIN" "$SCRIPT_DIR/43b_prepare_init_ckpt.py" \
      --src "$MVP_WEIGHT" --dst "$INIT_CKPT" > "$INIT_LOG" 2>&1
  INIT_RC=$?
  tail -6 "$INIT_LOG"
  [ "$INIT_RC" -eq 0 ] || fail "初始化 ckpt 生成失败（rc=$INIT_RC，详见 $INIT_LOG）"
  [ -f "$INIT_CKPT" ] || fail "初始化 ckpt 不存在: $INIT_CKPT"
fi

# ------------------------------------------------- 2. 生成配置 + 语义断言（43a）
echo ""
echo "===== [2] 生成配置（白名单外零差异断言）====="
MODE_ARGS=(--arm "$ARM" --mode "$MODE" --out "$OUT" --repo "$MVP_REPO"
           --data-path "$DATA_LIST" --ckpt-dir "$CKPT_DIR" --init-ckpt "$INIT_CKPT")
# stop_steps 三模式都要传：smoke 用它做工程冒烟，first/resume 用它做长训分段。
# （早期只给 smoke 传，导致 first/resume 的 STOP_STEPS 被静默忽略——长训分段时
#   想"先跑 5000 步再续"会直接跑满 20000，必须避免。）
MODE_ARGS+=(--stop-steps "$STOP_STEPS")
# 注意：不能用 `cmd | tail` 后看 $? —— 管道返回的是 tail 的退出码，会吞掉真实失败
# （记忆里的老坑：曾因此把失败当成功）。先把输出落盘，再判真实退出码，最后打印。
GEN_LOG="$LOG_DIR/${TAG}_gencfg.log"
"$PYBIN" "$SCRIPT_DIR/43a_make_ue_config.py" "${MODE_ARGS[@]}" > "$GEN_LOG" 2>&1
GEN_RC=$?
tail -10 "$GEN_LOG"
[ "$GEN_RC" -eq 0 ] || fail "配置生成或断言失败（rc=$GEN_RC，详见 $GEN_LOG）" 4
CFG="$YAML_DIR/${TAG}.yaml"
[ -f "$CFG" ] || fail "配置未生成: $CFG"

# ---------------------------------------------------------- 3. 启动训练
echo ""
echo "===== [3] 启动训练（$(date -Is)）====="

# 端口占用检测：上一次异常退出可能留下孤儿 torchrun（实测会 EADDRINUSE 直接失败，
# 且孤儿进程会占住 50GB 显存）。宁可提前报错，也不要起一个抢卡的僵尸。
port_busy() {
  if command -v ss >/dev/null 2>&1; then
    ss -tln 2>/dev/null | grep -q ":$MASTER_PORT "
  else
    return 1
  fi
}
if port_busy; then
  OWNER=$(ss -tlnp 2>/dev/null | grep ":$MASTER_PORT " | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
  fail "MASTER_PORT=$MASTER_PORT 已被占用${OWNER:+（pid=$OWNER）}。先确认并清理：ps -p ${OWNER:-?} -o cmd=；然后换端口或 kill 掉" 3
fi
echo "  MASTER_PORT=$MASTER_PORT 空闲"

LOG_LINES_BEFORE=$(wc -l < "$LOG" 2>/dev/null || echo 0)
echo "  日志基线行数 $LOG_LINES_BEFORE（断言只看新增行）：$LOG"

cd "$MVP_REPO" || fail "无法进入 $MVP_REPO"
export WANDB_MODE="$WANDB_MODE_VAL"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# 【进程组纪律】torchrun 会 fork 出 worker，只 kill 父进程会留孤儿（实测占 50GB 显存 +
# 占住端口）。必须让 trainer 落在一个**我们确知 PGID** 的独立进程组里，才能整组清理。
# 旧实现的问题：注释写了 setsid，命令里却没有（于是 `kill -TERM -$TRAIN` 打的是本脚本
# 自己的进程组，或根本不存在该组，实际退化成只杀父进程）——注释与实现必须一致。
#
# 做法：用 setsid 起一个 wrapper，wrapper 的第一件事是 `echo $$` 把真实 PGID 写文件；
# 父脚本轮询该文件拿到 PGID，后续所有清理都针对这个 PGID。
PGID_FILE="$OUT/.trainer_pgid_${TAG}"
rm -f "$PGID_FILE"
setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$PGID_FILE" \
    "$PYBIN" -m torch.distributed.run --nproc_per_node "$NPROC" --master_port "$MASTER_PORT" \
    train_stage3.py --config "$CFG" > >(tee -a "$LOG") 2>&1 &
TRAIN=$!

TRAIN_PGID=""
for _ in $(seq 1 20); do
  if [ -s "$PGID_FILE" ]; then TRAIN_PGID=$(tr -dc '0-9' < "$PGID_FILE"); [ -n "$TRAIN_PGID" ] && break; fi
  kill -0 "$TRAIN" 2>/dev/null || break
  sleep 0.5
done
if [ -n "${TRAIN_PGID:-}" ]; then
  echo "  trainer PGID=$TRAIN_PGID（setsid 独立进程组，pid=$TRAIN）"
else
  echo "  ⚠️ 未能读到 trainer PGID，清理退化为按 PID 杀（可能有 worker 残留）"
fi

cleanup_train() {
  # 优先按进程组清理（负 PGID）；拿不到 PGID 时才退化为整棵子进程树。
  if [ -n "${TRAIN_PGID:-}" ]; then
    kill -TERM -"$TRAIN_PGID" 2>/dev/null
  fi
  pkill -TERM -P "$TRAIN" 2>/dev/null
  kill -TERM "$TRAIN" 2>/dev/null
  for _ in $(seq 1 15); do
    local alive=0
    [ -n "${TRAIN_PGID:-}" ] && kill -0 -"$TRAIN_PGID" 2>/dev/null && alive=1
    kill -0 "$TRAIN" 2>/dev/null && alive=1
    [ "$alive" = "0" ] && break
    sleep 1
  done
  if [ -n "${TRAIN_PGID:-}" ]; then
    kill -KILL -"$TRAIN_PGID" 2>/dev/null
  fi
  pkill -KILL -P "$TRAIN" 2>/dev/null
  kill -KILL "$TRAIN" 2>/dev/null
  sleep 1
  # 清理结果自证：端口必须释放、组内不能还有活进程（不能只打印"已清理"）
  if port_busy; then
    echo "  ⚠️ 清理后 MASTER_PORT=$MASTER_PORT 仍被占用，请手工检查：ss -tlnp | grep :$MASTER_PORT"
  else
    echo "  ✅ 清理完成：进程组已退出，MASTER_PORT=$MASTER_PORT 已释放"
  fi
}
trap 'echo "收到信号，清理 trainer 进程组"; cleanup_train; exit 130' TERM INT

tail_new() { tail -n +$((LOG_LINES_BEFORE + 1)) "$LOG" 2>/dev/null; }

# ------------------------------------------------------ 4. 启动阶段断言
echo ""
echo "===== [4] 启动阶段断言 ====="

# 4a) 加载日志必须出现（证明初始化真的加载了，不是随机初始化）
OK=0
for _ in $(seq 1 60); do
  if tail_new | grep -aq "Loaded model from"; then OK=1; break; fi
  kill -0 $TRAIN 2>/dev/null || break
  sleep 10
done
if [ "$OK" != "1" ]; then
  echo "ASSERT_FAIL: 10 分钟内未见 'Loaded model from'"
  tail_new | tail -20
  cleanup_train
  fail "初始化未加载" 5
fi
tail_new | grep -a "Loaded model from" | head -1

# 4b) missing_keys 必须全部落在 loss_computer.*（训练专用 VGG，从 .mat 自加载）
MK_LOG="$LOG_DIR/${TAG}_missingkeys.log"
"$PYBIN" - "$LOG" "$LOG_LINES_BEFORE" > "$MK_LOG" 2>&1 <<'PYEOF'
import re, sys

log, skip = sys.argv[1], int(sys.argv[2])
lines = open(log, encoding="utf-8", errors="replace").read().splitlines()[skip:]
# minecraft: rich 的 print 会把长列表按终端宽度折行，直接用正则匹配 "missing_keys=[...]"
# 会因换行而失败（实测触发过）。先把整段拼成一个串、把换行替换为空格后再匹配。
blob = " ".join(lines)
blob = re.sub(r"\s+", " ", blob)

m = re.search(r"missing_keys=\[([^\]]*)\]", blob)
if not m:
    print("  ⚠️ 未解析到 missing_keys（日志可能未打印该字段），跳过该子断言")
    sys.exit(0)

keys = re.findall(r"'([^']+)'", m.group(1))
allowed = [k for k in keys if k.startswith("loss_computer.")]
bad = [k for k in keys if not k.startswith("loss_computer.")]
print("  missing_keys 总数 %d，其中 loss_computer.* %d" % (len(keys), len(allowed)))
if bad:
    print("  ❌ 出现非 loss 模块的缺失键：")
    for k in bad[:10]:
        print("     -", k)
    sys.exit(1)
print("  ✅ 缺失键全部是训练专用 VGG 感知损失（由 imagenet-vgg-verydeep-19.mat 自加载）")
PYEOF
MK_RC=$?
cat "$MK_LOG"
if [ "$MK_RC" -ne 0 ]; then
  cleanup_train
  fail "missing_keys 出现非 loss 模块（详见 $MK_LOG）" 5
fi

# 4c) 模式互斥断言
if [ "$MODE" = "resume" ]; then
  OK=0
  for _ in $(seq 1 30); do
    if tail_new | grep -aq "Resumed optimizer and lr_scheduler from"; then OK=1; break; fi
    kill -0 $TRAIN 2>/dev/null || break
    sleep 10
  done
  [ "$OK" = "1" ] || { cleanup_train; \
      fail "resume 模式未见 'Resumed optimizer'（未真正续训）" 5; }
  echo "  ✅ resume: 已恢复 optimizer/scheduler/步数"
  if tail_new | grep -aq "\[stage1-repro\] resumed: keep EMA"; then
    echo "  ✅ resume: EMA 保持恢复值，未被当前 model 覆盖"
  else
    echo "  ⚠️ resume: 未见 EMA 保持日志，需人工确认"
  fi
else
  if tail_new | grep -aq "Resumed optimizer and lr_scheduler from"; then
    echo "  ❌ first/smoke 模式出现 optimizer 恢复日志 -> reset_training_state 未生效"
    tail_new | grep -a -A1 "Resumed optimizer" | head -4
    cleanup_train
    fail "模式互斥失败：不该恢复 optimizer" 5
  fi
  echo "  ✅ first/smoke: 无 optimizer 恢复日志（只取权重，符合 reset 语义）"
fi

# 4d) 首步必须从 1 附近开始（reset 后不应是 20001）
FIRST=""
for _ in $(seq 1 30); do
  FIRST=$(tail_new | grep -a -oE "Forwad step: +[0-9]+" | head -1 | grep -oE "[0-9]+")
  [ -n "${FIRST:-}" ] && break
  kill -0 $TRAIN 2>/dev/null || break
  sleep 10
done
echo "  首步 = ${FIRST:-unknown}"
if [ "$MODE" = "resume" ]; then
  echo "  （resume 模式首步应接上原进度，不做数值断言）"
else
  if [ -n "${FIRST:-}" ] && [ "$FIRST" -gt 500 ]; then
    cleanup_train
    fail "首步 ${FIRST} 过大，疑似未重置训练状态" 5
  fi
fi

# ------------------------------------------------------------ 5. 等待结束
echo ""
echo "===== [5] 训练中（$(date -Is)）====="
wait $TRAIN
RC=$?
trap - TERM INT
echo "  trainer rc=$RC（$(date -Is)）"

# ------------------------------------------------------------ 6. 收尾核验
echo ""
echo "===== [6] 收尾核验 ====="
OOM=$(tail_new | grep -acE "CUDA out of memory"); OOM=${OOM:-0}
NAN=$(tail_new | grep -acE "NaN or Inf loss detected"); NAN=${NAN:-0}
LAST_CK=$(ls -1 "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | sort | tail -1)
NCK=$(ls -1 "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | wc -l)

if [ "$MODE" = "smoke" ]; then
  EXPECT_UPD=$STOP_STEPS
  STAGE_LABEL="工程冒烟（非正式结果）"
elif [ "$STOP_STEPS" -gt 0 ]; then
  # first/resume 的分段续训：只到 stop_steps，属**阶段完成**，不是正式完成
  EXPECT_UPD=$STOP_STEPS
  STAGE_LABEL="分段阶段完成（非正式终点，尚未跑满 20000）"
else
  EXPECT_UPD=20000
  STAGE_LABEL="正式完成（20K 终点 EMA）"
fi

echo "  ckpt 数=$NCK 最新=${LAST_CK:-none}"
echo "  OOM=$OOM NaN跳过行=$NAN"
echo "  期望 param_update_step=$EXPECT_UPD -> $STAGE_LABEL"

PU=""
if [ -n "${LAST_CK:-}" ]; then
  PU=$("$PYBIN" - "$LAST_CK" <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(ck.get("param_update_step", -1))
PYEOF
)
  PU=$(echo "$PU" | tail -1 | tr -dc '0-9-')
  echo "  实际 param_update_step=$PU（读 ckpt 内字段，不看文件名/日志）"
fi

{
  echo "arm=$ARM mode=$MODE nproc=$NPROC"
  echo "rc=$RC oom=$OOM nan_skip=$NAN ckpts=$NCK last_ckpt=$(basename "${LAST_CK:-none}")"
  echo "param_update_step=${PU:-none} expected=$EXPECT_UPD"
  echo "yaml=$CFG data=$DATA_LIST"
  echo "repo_head=$(git -C "$MVP_REPO" rev-parse HEAD 2>/dev/null || echo '?')"
  echo "finished=$(date -Is)"
} > "$STATUS"

cat "$STATUS"

# 判定：rc / OOM / ckpt 数 / param_update_step
if [ "$RC" != "0" ]; then echo "❌ trainer 退出码 $RC"; exit 5; fi
if [ "$OOM" != "0" ]; then echo "❌ 出现 OOM"; exit 5; fi
if [ "$NAN" != "0" ]; then echo "⚠️ 有 $NAN 次 NaN 跳步（已跳过 optimizer.step），可用但需记录"; fi
if [ "${NCK:-0}" = "0" ]; then echo "❌ 没有任何 ckpt"; exit 6; fi
# param_update_step 判据（按 ckpt 内字段，不看文件名/日志）：
#   = 期望值 -> 到达目标，通过
#   其余     -> 失败。**不再容忍 resume 超目标"视为完成"**：超目标的场景已在启动前
#              拦截（见 [1]），能走到这里还超目标说明状态被外部改动，必须报错。
if [ "${PU:-none}" = "$EXPECT_UPD" ]; then
  :
else
  echo "❌ param_update_step=${PU:-none} != 期望 $EXPECT_UPD（未完成训练预算）"
  exit 6
fi

# 正式成功状态必须额外满足 20K（防止把分段完成误当正式结果上报）
if [ "$MODE" != "smoke" ] && [ "$EXPECT_UPD" = "20000" ] && [ "${PU:-0}" != "20000" ]; then
  echo "❌ 正式训练未达 20000 更新（实际 $PU）"; exit 6
fi

echo ""
if [ "$EXPECT_UPD" = "20000" ]; then
  echo "🎉 [43] 正式完成：$ARM/$MODE param_update_step=$PU ckpt=$NCK"
else
  echo "✅ [43] $STAGE_LABEL：$ARM/$MODE param_update_step=$PU ckpt=$NCK"
fi
exit 0
