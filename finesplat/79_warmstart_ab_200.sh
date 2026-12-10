#!/usr/bin/env bash
# 79 号：1-a 暖启动 vs 随机初始化，各 200 步对照（本机单卡）。
#
# ## 判什么
# 官方 `mvp.pt` 与我们 1-a 共有 162 键、160 个同形，主干距离异常小
# （`image_tokenizer` 0.1449、`stage1` 0.7358，远低于独立随机初始化的 ~1.0）。
# 假设：**官方 1-a 可能从 mvp.pt 暖启动**，而我们 1-a 是随机初始化
# （`STAGE1_ALIGNMENT.md:220-222`：日志 `No checkpoint found`、yaml 无 `resume_ckpt`）。
#
# 两臂唯一差异是初始化：
#   warm  —— `78` 号产物（主干来自 mvp.pt，高斯头与 image_tokenizer 随机）
#   cold  —— 不给 resume_ckpt，纯随机初始化
# 其余（数据/超参/种子/步数）完全相同，**同 seed 同数据顺序**才能比 loss 曲线。
#
# ## 🔴 本机跑不了（2026-12-10 实测）
#
# 原计划在本机跑（3090 空闲），但**本机 test 数据是评测子集、严重缺图**：
#   31/31 场景的 `opencv_cameras.json` 声明 304~410 帧，
#   而 `images_8/` 实有仅 **14~44 张**（缺 276~396 帧）。
# 1-a 的 `max_frame_dist: 128` 需要**至少 129 帧连续可用**，本机最多 44 帧
# ⇒ `_get_views` 抽窗必越界 → `FileNotFoundError` → `base_dataset.py:95-110`
#   重试 10 次后**返回 None**（不抛错）→ DataLoader collate 收到 None 才崩
#   （`TypeError: batch must contain tensors... found <class 'NoneType'>`）。
#
# **必须在服务器跑**（有完整 train 10347 场景）。本脚本保留 `DATA_ROOT` 可覆盖，
# 默认指向本机 test 仅为留痕；换服务器时设 `DATA_ROOT=/data/sata/.../dl3dv_480_fs`
# 且 `LIST` 改用官方 `dl3dv_train.txt`。
#
# ## 另一个坑：单卡跑不动官方 batch
# 官方 `batch_size_per_gpu: [32,16,8,8]` 是 **8 卡 × 80GB** 的配置。
# 本机照抄时首步 18 分钟未完成（主进程 87.8% CPU、无 OOM、显存仅 8.2GB），
# 故加了 `BATCH_SCALE`（默认 8 → `[4,2,1,1]`）。**两臂同改**，仍可判「初始化」
# 这个单一变量，但结论**不可**外推到官方 batch 下的训练效果。
#
# ## 判据
# 比 200 步内的 loss / psnr 下降曲线（每 20 步打印一次）：
#   warm 明显更快 ⇒ 支持「官方 1-a 用了预训练起点」假设
#   两者接近     ⇒ 排除，差距另有原因
#
# ## 用法
#   bash 79_warmstart_ab_200.sh
#   STEPS=400 bash 79_warmstart_ab_200.sh
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp
PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code
FSDIR=$MC/finesplat
MVP=/mnt/c/code/MVP

STEPS="${STEPS:-200}"
# 单卡 24GB 跑不动官方每卡 batch [32,16,8,8]（那是 8 卡 × 80GB 的配置）。
# 实测 2026-12-10：照抄时首步 18 分钟未完成（主进程 87.8% CPU、无 OOM、显存仅 8.2GB，
# 卡在单进程吃 8 卡工作量的前向）。故按 BATCH_SCALE 等比缩 batch。
# ⚠️ 这改变了 batch 语义（全局 batch 变小），**两臂同改**，故仍可判「初始化」这个单一变量；
#    但结论**不可**外推到官方 batch 下的训练效果。
BATCH_SCALE="${BATCH_SCALE:-8}"
WARM="${WARM:-/mnt/d/output/model/finesplat/warmstart_1a_from_mvp.pt}"
OUT_ROOT="${OUT_ROOT:-/mnt/d/output/results/finesplat_results/warmstart_ab}"
DATA_ROOT=/home/velvet/datasets/dl3dv_480_fs
LIST="$OUT_ROOT/test_scenes.txt"

[ -f "$WARM" ] || { echo "❌ 缺暖启动权重（先跑 78 号）: $WARM"; exit 1; }
[ -d "$MVP" ] || { echo "❌ 缺 MVP 仓: $MVP"; exit 1; }
mkdir -p "$OUT_ROOT"

# 训练清单：逐行 scene 的 opencv_cameras.json（官方语义）
ls -1 "$DATA_ROOT"/test/*/opencv_cameras.json > "$LIST" 2>/dev/null
NSC=$(wc -l < "$LIST")
[ "$NSC" -gt 0 ] || { echo "❌ 没找到 test 场景"; exit 1; }
echo "📋 训练清单 $NSC 个场景（本机无 train，用 test 顶替，仅作对照）"

# 两臂各一份 yaml：只差 resume_ckpt 与 checkpoint_dir
for ARM in warm cold; do
  Y="$OUT_ROOT/1a_$ARM.yaml"
  "$PY" - "$FSDIR/configs/stage1/app_backbone_pretrain.server.yaml" "$Y" "$ARM" \
        "$LIST" "$OUT_ROOT/ckpt_$ARM" "$STEPS" "$WARM" "$BATCH_SCALE" <<'PYEOF'
import sys
src, dst, arm, lst, ckdir, steps, warm, scale = sys.argv[1:9]
scale = int(scale)
s = open(src, encoding="utf-8").read()
s = s.replace('data_path: "/data/00950754/repos/MVP/data/dl3dv_train.txt"',
              'data_path: "%s"' % lst)
s = s.replace('api_key_path: "/data/00950754/repos/MVP/configs/api_keys.yaml"',
              'api_key_path: "%s/configs/api_keys.yaml"' % "/mnt/c/code/MVP")
import re
s = re.sub(r'checkpoint_dir: "[^"]*"', 'checkpoint_dir: "%s"' % ckdir, s)
s = re.sub(r'train_steps: \d+', 'train_steps: %s' % steps, s)
# 缩 batch：num_views/target_views/res_dict 桶结构不变，只缩每卡样本数
import ast as _ast
def _shrink(m):
    v = _ast.literal_eval(m.group(2))
    return "%s: %s" % (m.group(1), [max(1, x // scale) for x in v])
s = re.sub(r'(batch_size_per_gpu): (\[[^\]]*\])',
           lambda m: _shrink(m), s)
s = re.sub(r'checkpoint_every: \d+', 'checkpoint_every: %s' % steps, s)
# stop_steps 让外层循环也退出（[stage1c-w5] 补丁读这个键）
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

cd "$MVP" || exit 1
for ARM in warm cold; do
  LOG="$OUT_ROOT/${ARM}_${STEPS}.log"
  echo
  echo "🚀 [$ARM] 跑 $STEPS 步 → $LOG"
  rm -rf "$OUT_ROOT/ckpt_$ARM"
  CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline OMP_NUM_THREADS=8 \
    timeout 3000 "$PY" -m torch.distributed.run --nproc_per_node 1 --master_port 29877 \
    train_stage3.py --config "$OUT_ROOT/1a_$ARM.yaml" > "$LOG" 2>&1
  RC=$?
  echo "  rc=$RC"
  if [ "$RC" -ne 0 ]; then
    echo "  ❌ 失败，尾部："
    tail -25 "$LOG"
    exit "$RC"
  fi
  echo "  📉 loss 曲线："
  tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+\).*psnr: [0-9.]+" | \
    sed -E 's/.*Param update step: +([0-9]+)\).*loss: ([0-9.]+).*psnr: ([0-9.]+)/\1 loss=\2 psnr=\3/' | tail -12
done

echo
echo "=== 对照汇总 ==="
for ARM in warm cold; do
  LOG="$OUT_ROOT/${ARM}_${STEPS}.log"
  echo "--- $ARM"
  tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+\).*psnr: [0-9.]+" | \
    sed -E 's/.*Param update step: +([0-9]+)\).*loss: ([0-9.]+).*psnr: ([0-9.]+)/\1 \2 \3/' | \
    awk 'NR==1{print "  首步 loss="$2" psnr="$3} {l=$2;p=$3;s=$1} END{print "  末步(step "s") loss="l" psnr="p}'
done
echo
echo "💾 $OUT_ROOT"
