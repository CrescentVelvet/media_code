#!/bin/bash
#SBATCH --job-name=e8_eval
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/data/sata/00950754/stage1_e8/logs/eval_%j.out

# 64 号：E8 评测（1 卡）。调 finesplat/70_eval_abc_dl3dv.py，**分两次调用**（方案 §6.1）：
#   A' = E3 C80K @ 448²（cfg 448 / gpp64 / scale -6.9）      → $E8_BASE/eval/A_e3c80k_448.json
#   C' = E8 ckpt @ 768²（cfg 768 / gpp16 / scale -5.5137）   → $E8_BASE/eval/C_<step>_768.json
# 两次都是 self + heldout（heldout = uniform 的兼容别名，官方 4 帧留出）。
#
# ⚠️ 跨分辨率不能直接比 PSNR（方案 §6.2）：A'@448 与 C'@768 的数字**不可相减**。
#    口径①（C' 降到 448 对 A'）需要 94 号跨分辨率配对脚本，**尚未编写** —— 本作业只产两份原生 json。
#    在 94 号补齐前，G2/G3 的口径①判定不能做，只能看 C' 自身的 self/heldout 与 HF 比（52 号）。
#
# 必填：E8_INIT_CKPT（A' 点）、E8_TEST_LIST（2K 版 20 场景清单）、E8_EVAL_CKPT（C' 点，单个 ckpt 文件）
# 可选：E8_EVAL_LABEL（json 文件名标签，默认取 ckpt 步数）、E8_LIMIT（先 3 小试）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E8_BASE:-/data/sata/00950754/stage1_e8}"
REPO_2X="${E8_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E8_PY:-/data/00950754/envs/twoxplat/bin/python}"
CFG768="${E8_CFG_SRC:-$FS/configs/stage1/exp768_p8_gpp16_2xplat.yaml}"
CFG448="$FS/configs/stage1/exp448_p8_gpp64_2xplat.yaml"
: "${E8_INIT_CKPT:?❌ 请设置 E8_INIT_CKPT（A' = E3 C80K）}"
: "${E8_TEST_LIST:?❌ 请设置 E8_TEST_LIST（2K 版 20 场景清单）}"
: "${E8_EVAL_CKPT:?❌ 请设置 E8_EVAL_CKPT（C' 点的 ckpt 文件）}"
export E8_INIT_CKPT E8_TEST_LIST E8_EVAL_CKPT
LIMIT="${E8_LIMIT:-0}"
STEP=$(basename "$E8_EVAL_CKPT" | sed -n 's/^ckpt_0*\([0-9]*\)\.pt$/\1/p')
LABEL="${E8_EVAL_LABEL:-${STEP:-custom}}"
export HISI_B200_EXP448_REPO="$REPO_2X"

ok()   { echo "  ✅ $*"; }
die()  { echo "❌ EVAL_FAIL: $*"; exit 1; }

OUTD="$BASE/eval"
mkdir -p "$OUTD/sheets"
echo "🚀 [64] E8 评测 $(date -Is)  job=${SLURM_JOB_ID:-none}"
echo "  HEAD     : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  A'       : $E8_INIT_CKPT @ 448"
echo "  C'       : $E8_EVAL_CKPT @ 768（标签 $LABEL）"
echo "  TEST     : $E8_TEST_LIST（$(grep -c . "$E8_TEST_LIST") 场景）  limit=$LIMIT"
[ -f "$E8_INIT_CKPT" ] && [ -f "$E8_EVAL_CKPT" ] || die "缺 A' 或 C' 权重"
[ -f "$E8_TEST_LIST" ] || die "缺测试清单"
[ "$(grep -c . "$E8_TEST_LIST")" -ge 20 ] || die "测试清单 <20 行"
[ -f "$CFG768" ] && [ -f "$CFG448" ] || die "缺 768 / 448 yaml"
n=0; for p in $(grep -m3 . "$E8_TEST_LIST"); do [ -f "$p" ] && n=$((n + 1)); done
[ "$n" = "3" ] || die "测试清单前 3 条 json 有缺失"
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓"

source /data/conda/etc/profile.d/conda.sh 2>/dev/null || true
conda activate /data/00950754/envs/twoxplat 2>/dev/null || true
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}" WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0
cd "$REPO_2X" || die "cd 仓根失败"
LIM=(); [ "$LIMIT" != "0" ] && LIM=(--limit "$LIMIT")

echo
echo "## A'：E3 C80K @ 448（cfg 448，输入 448，渲染 448）"
"$PY2X" "$FS/70_eval_abc_dl3dv.py" \
    --repo "$REPO_2X" --scenes-file "$E8_TEST_LIST" \
    --ckpt-b "$E8_INIT_CKPT" --only b \
    --cfg-448 "$CFG448" --input-res-bc 448 --render-res 448 \
    --modes self,heldout --out "$OUTD/A_e3c80k_448.json" --sheet-dir "$OUTD/sheets/A_448" "${LIM[@]}" \
    || die "A' 评测失败"

echo
echo "## C'：E8 $LABEL @ 768（cfg 768，输入 768，渲染 768）"
"$PY2X" "$FS/70_eval_abc_dl3dv.py" \
    --repo "$REPO_2X" --scenes-file "$E8_TEST_LIST" \
    --ckpt-c "$E8_EVAL_CKPT" --only c \
    --cfg-448 "$CFG768" --input-res-bc 768 --render-res 768 \
    --modes self,heldout --out "$OUTD/C_${LABEL}_768.json" --sheet-dir "$OUTD/sheets/C_${LABEL}_768" "${LIM[@]}" \
    || die "C' 评测失败"

echo
echo "## 📊 汇总（贴回 EXPERIMENTS.md，标「来源：蓝区 H100 手动执行」）"
"$PY2X" - "$OUTD/A_e3c80k_448.json" "$OUTD/C_${LABEL}_768.json" <<'PY'
import json, sys
for p in sys.argv[1:]:
    d = json.load(open(p, encoding="utf-8"))
    print(f"  {p}")
    summ = d.get("summary") or d.get("aggregate") or {}
    if isinstance(summ, dict) and summ:
        print(json.dumps(summ, ensure_ascii=False, indent=2)[:1500])
    else:
        print("  （无 summary 字段，顶层键：" + ", ".join(list(d.keys())[:12]) + "）")
PY
echo
echo "⚠️  A'@448 与 C'@768 的 PSNR 不可相减；口径①/② 要等 94 号跨分辨率配对脚本。"
echo "🎉 E8_EVAL_DONE"
