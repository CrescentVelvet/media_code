#!/bin/bash
#SBATCH --job-name=stage1_eval
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/data/00950754/logs/stage1_eval_%j.out
# 26 号：评测闭环首轮——官方 stage1_224res.pt 基线 + 自训 8 卡短跑 ckpt_200
#   各跑主监测(main)与 GT 对照(gt)协议、6v、monitor32；
#   评测脚本只写 /data/00950754/output/stage1_eval/，不动训练产物
set -u
PY=/data/00950754/envs/finesplat/bin/python
REPO=/data/00950754/repos/FineSplat
EV=/data/00950754/output/eval_prototype/evaluate_stage1.py
OUT=/data/00950754/output/stage1_eval
DATAROOT=/data/sata/00950754/dl3dv/dl3dv_480_fs
OFFICIAL=$REPO/pretrained_weights/train/stage1_224res.pt
MINE=/data/00950754/output/stage1_8card/ckpt_1c/ckpt_0000000000000200.pt

mkdir -p "$OUT"
{ date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } > "$OUT/job_meta.txt"

run_eval () {
  local label="$1" ck="$2" proto="$3"
  echo "===== $label / $proto ====="
  "$PY" "$EV" --repo "$REPO" --ckpt "$ck" --ref-ckpt "$OFFICIAL" \
    --data-root "$DATAROOT" --protocol "$proto" --views 6 \
    --scene-set monitor32 --out-base "$OUT" --label "$label"
  echo "EVAL_EXIT($label/$proto)=$?"
}

run_eval official_stage1_224res "$OFFICIAL" main
run_eval official_stage1_224res "$OFFICIAL" gt
run_eval ours_1c_step200        "$MINE"     main
run_eval ours_1c_step200        "$MINE"     gt
echo ALL_EVAL_DONE
