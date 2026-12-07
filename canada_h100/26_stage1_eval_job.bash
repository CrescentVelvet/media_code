#!/bin/bash
#SBATCH --job-name=stage1_eval
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/data/00950754/logs/stage1_eval_%j.out
# 26 号：评测闭环——官方 stage1_224res.pt 基线 + 自训 8 卡 ckpt，各跑 main/gt 两协议。
#
# v3（应 GPT 第三轮复核 P2「monitor31 尚未接入实际 26 号入口」）：
#   ① 评测脚本改用**仓内受版本管理**的 finesplat/evaluate_stage1.py；
#      此前指向 output/eval_prototype/ 的手工副本（md5 d2c57607…、无 monitor31 分支），
#      仓内/副本不一致 → 跑的根本不是已验证的那份代码。
#   ② 协议固定 `--scene-set monitor31 --strict`：31 是注册子集，缺任一场景即失败，
#      不再用 monitor32 掉到 31 后靠 report 里的 complete=False 口头说明。
#   ③ 旧副本一致性前置门：EV 必须含 monitor31 分支，否则直接失败，
#      防止"又有人把旧副本放回去"而作业静默跑错版本。
#   ④ 逐项 EVAL_EXIT 聚合，任一失败则 job 末尾非零退出（不用 ALL_DONE 假成功）。
set -u -o pipefail
PY=/data/00950754/envs/finesplat/bin/python
REPO=/data/00950754/repos/FineSplat
MC=/data/00950754/code/media_code
# 评测脚本取仓内版本（受 git 版本管理、与冻结清单/负例测试同一份）
EV=$MC/finesplat/evaluate_stage1.py
SMOKE=$MC/canada_h100/27_gsplat_gpu_smoke.py
OUT=/data/00950754/output/stage1_eval
DATAROOT=/data/sata/00950754/dl3dv/dl3dv_480_fs
SCENESET=monitor31
OFFICIAL=$REPO/pretrained_weights/train/stage1_224res.pt
MINE=/data/00950754/output/stage1_8card/ckpt_1c/ckpt_0000000000000200.pt

mkdir -p "$OUT"
{ date; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; } > "$OUT/job_meta.txt"

echo "===== 评测脚本身份核验 ====="
if [ ! -f "$EV" ]; then
  echo "EVAL_SCRIPT_MISSING —— 评测终止：$EV"
  exit 8
fi
# 前置门：必须是带 monitor31 分支的版本（旧 eval_prototype 副本无此分支）
if ! grep -q "monitor31" "$EV"; then
  echo "EVAL_SCRIPT_STALE —— 评测终止：$EV 不含 monitor31 分支"
  md5sum "$EV"
  exit 8
fi
md5sum "$EV" | tee "$OUT/eval_script_md5.txt"
# 若仓内是 git 工作副本，附带记录版本，便于溯源
git -C "$MC" log -1 --format="%H %ci %s" -- finesplat/evaluate_stage1.py \
  2>/dev/null | tee "$OUT/eval_script_commit.txt" || true

FAILS=0

# 前置门：fork gsplat 真实 GPU render+backward 冒烟（符号探针只证加载）。
# 失败 = 环境仍不可用，直接判整个 job 失败，不跑注定静默挂的评测。
echo "===== gsplat GPU smoke ====="
if [ ! -f "$SMOKE" ]; then
  echo "GS_SMOKE_MISSING —— 评测终止：$SMOKE"
  exit 9
fi
"$PY" "$SMOKE" 2>&1 | tee "$OUT/gsplat_smoke.txt"
if [ "${PIPESTATUS[0]}" != "0" ]; then
  echo "GS_SMOKE_FAIL —— 评测终止"
  exit 9
fi

run_eval () {
  local label="$1" ck="$2" proto="$3"
  echo "===== $label / $proto / $SCENESET ====="
  "$PY" "$EV" --repo "$REPO" --ckpt "$ck" --ref-ckpt "$OFFICIAL" \
    --data-root "$DATAROOT" --protocol "$proto" --views 6 \
    --scene-set "$SCENESET" --strict --out-base "$OUT" --label "$label"
  local rc=$?
  echo "EVAL_EXIT($label/$proto)=$rc"
  [ "$rc" = "0" ] || FAILS=$((FAILS + 1))
}

run_eval official_stage1_224res "$OFFICIAL" main
run_eval official_stage1_224res "$OFFICIAL" gt
run_eval ours_1c_step200        "$MINE"     main
run_eval ours_1c_step200        "$MINE"     gt
if [ "$FAILS" != "0" ]; then
  echo "EVAL_DONE_WITH_FAILURES failed_runs=$FAILS"
  exit 1
fi
echo "ALL_EVAL_DONE scenes=$SCENESET strict=1"
