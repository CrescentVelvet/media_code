#!/usr/bin/env bash
# 80 号：1-a 暖启动 vs 随机初始化，各 N 步对照（**服务器 8 卡版**）。
#
# ## 判什么
# 官方 `mvp.pt` 与我们 1-a 共有 162 键、160 个同形，主干距离异常小
# （`image_tokenizer` 0.1449、`stage1` 0.7358，远低于独立随机初始化的 ~1.0）。
# 假设：**官方 1-a 可能从 mvp.pt 暖启动**，而我们 1-a 是随机初始化
# （`STAGE1_ALIGNMENT.md:220-222`：日志 `No checkpoint found`、yaml 无 `resume_ckpt`）。
#
# 两臂唯一差异是初始化：
#   warm —— 主干来自 mvp.pt，高斯头与 image_tokenizer 随机（78 号产物）
#   cold —— 不给 resume_ckpt，纯随机初始化
# 其余（数据/超参/种子/步数/batch）完全相同。
#
# ## 为什么不能在 79 号的本机版跑（实测 2026-12-10）
# 本机 test 31/31 场景缺图（声明 304~410 帧、实有 14~44 张），1-a 需 129 帧连续窗口
# ⇒ 抽窗必越界 → `base_dataset.py:95-110` 重试 10 次后返回 None → collate 才崩。
# **本脚本用服务器完整 train 10347 场景。**
#
# ## batch 口径（重要）
# 官方 `batch_size_per_gpu: [32,16,8,8]` 是 **8 卡**配置，本脚本走 8 卡 → **官方 batch 原值**，
# 不缩放。⚠️ 但两臂各只跑 N 步（默认 200），远小于 120K，**不可**外推为正式训练效果，
# 只用于判「初始化是否影响收敛速度」这单一变量。
#
# ## 判据
#   warm 明显更快（loss 更低 / psnr 更高）⇒ 支持「官方 1-a 用了预训练起点」
#   两者接近 ⇒ 排除，差距另有原因
#
# ## 用法
#   bash 80_warmstart_ab_server.sh                 # 默认只补 cold 臂
#   ARMS=warm,cold bash 80_warmstart_ab_server.sh  # 两臂全重跑（会 rm -rf 已有 ckpt）
#   STEPS=400 bash 80_warmstart_ab_server.sh
set -o pipefail

STEPS="${STEPS:-200}"
REPO2X=/data/00950754/repos/MVP
MC=/data/00950754/code/media_code
FSDIR=$MC/finesplat
# ⚠️ 1-a/1-b 用 **mvp** env（`canada_h100/35_*.bash:39` 的 `PYTRAIN=/data/00950754/envs/mvp/bin/python`
# + `:106` 的 `conda activate /data/00950754/envs/mvp`）。
# 🔴 2026-12-10 首跑踩坑：误用 finesplat env → `ModuleNotFoundError: No module named 'mvp_cuda'`
# （MVP 的 CUDA 扩展）。实测只有 **mvp** env 有 mvp_cuda：
#   finesplat: 缺 / mvp: OK / twoxplat: 缺
# 注意 twoxplat 是 1-c 用的（2Xplat 自己的渲染路径，不吃 mvp_cuda）。
PY="${PY:-/data/00950754/envs/mvp/bin/python}"
PY_MVP="${PY_MVP:-/data/00950754/envs/mvp/bin/python}"

DATA_LIST="${DATA_LIST:-$REPO2X/data/dl3dv_train.txt}"
OUT_ROOT="${OUT_ROOT:-/data/sata/00950754/warmstart_ab}"
WARM="${WARM:-$OUT_ROOT/warmstart_1a_from_mvp.pt}"
SRC_YAML="${SRC_YAML:-$FSDIR/configs/stage1/app_backbone_pretrain.server.yaml}"
NPROC="${NPROC:-8}"
# 只跑某几臂（逗号分隔）。warm 臂 200 步已跑完并落盘（2026-12-10），
# 故默认只补 cold；**不要**重跑 warm（会 rm -rf ckpt_warm，白费 40 分钟）。
ARMS="${ARMS:-cold}"

for p in "$DATA_LIST" "$SRC_YAML" "$PY_MVP"; do
    [ -e "$p" ] || { echo "❌ 缺 $p"; exit 1; }
done
mkdir -p "$OUT_ROOT"

# ---- 1. 暖启动权重（78 号逻辑，服务器就地生成，避免 3.2GB 过链路）----
if [ ! -f "$WARM" ]; then
    echo "📦 生成暖启动权重 → $WARM"
    S78="$MC/finesplat/78_make_warmstart_ckpt.py"
    if [ -f "$S78" ]; then
        "$PY" "$S78" \
            --mvp-pt /data/00950754/model/mvp/mvp.pt \
            --ref-1a /data/sata/00950754/stage1_formal/ckpt_1a/ckpt_0000000000120000.pt \
            --out "$WARM" || { echo "❌ 78 号失败"; exit 1; }
    else
        # 服务器还没 pull 到 78 号时，用内联等价实现（与 78 号逐行同逻辑）
        echo "  ℹ️ 服务器缺 78 号，用内联等价实现"
        "$PY" - /data/00950754/model/mvp/mvp.pt \
              /data/sata/00950754/stage1_formal/ckpt_1a/ckpt_0000000000120000.pt \
              "$WARM" <<'PYEOF' || { echo "❌ 内联 78 号失败"; exit 1; }
import os, sys, torch
mvp_pt, ref_pt, out = sys.argv[1:4]
src = torch.load(mvp_pt, map_location="cpu", weights_only=True)["ema"]
ref = torch.load(ref_pt, map_location="cpu", weights_only=True)["ema"]
g = torch.Generator().manual_seed(0)
sd, copied, rand, frozen = {}, [], [], []
for k, v in ref.items():
    if k not in src:
        sd[k] = v.clone(); frozen.append(k)      # 冻结 VGG，必须保留
        continue
    if tuple(src[k].shape) == tuple(v.shape):
        sd[k] = src[k].clone(); copied.append(k)
    else:
        sd[k] = torch.empty(v.shape, dtype=v.dtype).normal_(
            0.0, float(v.float().std()), generator=g); rand.append(k)
print("  搬入 %d / 随机 %d / 冻结保留 %d" % (len(copied), len(rand), len(frozen)))
assert len(sd) == len(ref), "键数不符 %d != %d" % (len(sd), len(ref))
assert len(copied) == 160, "搬入数应为 160，实得 %d" % len(copied)
assert len(rand) == 2, "随机数应为 2，实得 %d" % len(rand)
assert len(frozen) == 66, "冻结数应为 66，实得 %d" % len(frozen)
os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
tmp = out + ".tmp"
torch.save({"model": sd, "ema": {k: v.clone() for k, v in sd.items()},
            "optimizer": {}, "lr_scheduler": {},
            "fwdbwd_pass_step": 0, "param_update_step": 0}, tmp)
os.replace(tmp, out)
r = torch.load(out, map_location="cpu", weights_only=True)
assert len(r["model"]) == len(ref) and r["param_update_step"] == 0
print("  ✅ 回读自检通过 %d 键" % len(r["model"]))
PYEOF
    fi
fi
[ -f "$WARM" ] || { echo "❌ 缺 $WARM"; exit 1; }

# ---- 2. 两臂 yaml：只差 resume_ckpt 与 checkpoint_dir ----
for ARM in warm cold; do
    Y="$OUT_ROOT/1a_$ARM.yaml"
    "$PY" - "$SRC_YAML" "$Y" "$ARM" "$OUT_ROOT/ckpt_$ARM" "$STEPS" "$WARM" <<'PYEOF'
import re, sys
src, dst, arm, ckdir, steps, warm = sys.argv[1:7]
s = open(src, encoding="utf-8").read()
s = re.sub(r'checkpoint_dir: "[^"]*"', 'checkpoint_dir: "%s"' % ckdir, s)
s = re.sub(r'train_steps: \d+', 'train_steps: %s' % steps, s)
s = re.sub(r'checkpoint_every: \d+', 'checkpoint_every: %s' % steps, s)
if 'stop_steps:' not in s:
    s = s.replace('train_steps: %s' % steps,
                  'train_steps: %s\n  stop_steps: %s' % (steps, steps))
if arm == "warm":
    s = re.sub(r'(train_steps: %s)' % steps,
               r'resume_ckpt: "%s"\n  reset_training_state: true\n  \1' % warm, s)
open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("  %s -> %s" % (arm, dst))
PYEOF
done

echo
echo "🔍 两臂 yaml 差异（应只有 resume_ckpt / checkpoint_dir）"
diff <(grep -vE "^\s*#|^\s*$" "$OUT_ROOT/1a_warm.yaml") \
     <(grep -vE "^\s*#|^\s*$" "$OUT_ROOT/1a_cold.yaml") || true
echo
echo "📋 batch 口径（应为官方原值 [32,16,8,8]，8 卡）"
grep -n "batch_size_per_gpu" "$OUT_ROOT/1a_warm.yaml"

cd "$REPO2X" || exit 1
FAIL=0
for ARM in $(echo "$ARMS" | tr ',' ' '); do
    LOG="$OUT_ROOT/${ARM}_${STEPS}.log"
    echo
    echo "🚀 [$ARM] $NPROC 卡跑 $STEPS 步 → $LOG"
    rm -rf "$OUT_ROOT/ckpt_$ARM"
    WANDB_MODE=offline OMP_NUM_THREADS=12 \
        timeout 3600 "$PY_MVP" -m torch.distributed.run --nproc_per_node "$NPROC" \
        --master_port 29888 train_stage3.py --config "$OUT_ROOT/1a_$ARM.yaml" \
        > "$LOG" 2>&1
    RC=$?
    echo "  rc=$RC"
    if [ "$RC" -ne 0 ]; then
        echo "  ❌ 失败，真因："
        grep -E "Error|error|Traceback|assert|raise|FileNotFound|NoneType" "$LOG" \
            | grep -vE "distributed|elastic|launcher|run\.py" | head -8
        tail -12 "$LOG"
        FAIL=$((FAIL+1))
        continue
    fi
    echo "  📉 loss 曲线（每 20 步）："
    tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+\).*psnr: [0-9.]+" | \
        sed -E 's/.*Param update step: +([0-9]+)\).*loss: ([0-9.]+).*psnr: ([0-9.]+)/    step \1  loss=\2  psnr=\3/' | tail -12
done

echo
echo "=== 对照汇总（两臂都列，warm 用已有日志）==="
for ARM in warm cold; do
    LOG="$OUT_ROOT/${ARM}_${STEPS}.log"
    [ -f "$LOG" ] || continue
    echo "--- $ARM"
    tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+\).*psnr: [0-9.]+" | \
        sed -E 's/.*Param update step: +([0-9]+)\).*loss: ([0-9.]+).*psnr: ([0-9.]+)/\1 \2 \3/' | \
        awk 'NR==1{printf "  首步 loss=%s psnr=%s\n",$2,$3} {l=$2;p=$3;s=$1} END{printf "  末步(step %s) loss=%s psnr=%s\n",s,l,p}'
done
echo
echo "💾 $OUT_ROOT"
exit $((FAIL > 0 ? 1 : 0))
