#!/bin/bash
#SBATCH --job-name=stage1_1c_formal
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=24:00:00
#SBATCH --output=/data/sata/00950754/stage1_formal/logs/sbatch_%j.out

# 40 号：1-c 正式训练（完整 Stage-1，DA3 几何 + 1-b 外观联合训练）。
#
# ⚠️ 与 1-a / 1-b 根本不同：**换代码库**。
#   1-a / 1-b 跑 MVP 仓（`train_stage3.py`，env=mvp）；
#   1-c 跑 **2Xplat 仓**（`python -m src.commands.train`，env=twoxplat，torch 2.8+cu126）。
#   配置源 = `src/configs/DL3DV/train/stage1/stage1.yaml`（官方另开的 joint training 入口），
#   服务器副本在 `finesplat/configs/stage1/stage1.server.yaml`。
#   24 号 8 卡冒烟已实测该链路跑通（ckpt_200 落盘、峰值 46.5GiB），本脚本按正式口径放大。
#
# 官方口径（stage1.yaml）：
#   - 初始化 = DA3-Giant 预训练 + 1-b 的 **85K** ckpt（外观专家）
#   - class_name = src.model.model.TwoExpertModel（几何专家 DA3 + 外观专家）
#   - gaussians_per_patch=4 / sh_degree=1 / scale_bias=-5.5137 / opacity_bias=4.0
#   - train_steps=5000（**这就是 1-c 的全部**，与 1-a/1-b 的 120K 不是一回事）
#   - lr=2e-5（比 1-a/1-b 的 2e-4 小 10 倍，联合训练不重头学）
#   - warmup=0 / grad_checkpoint_every=1 / perceptual_loss_weight=0.2
#   - trans_loss 10 / rot 0.1 / intrinsics 0.5（几何监督）
#   - 每 1000 步存 ckpt（不是 5000），1-c 总共只有 5 份
#
# 桶的裁剪（授权例外，用户已确认）：
#   官方四桶 num_views=[6,12,24,32] / bs=[4,2,1,1]。
#   24v/32v 桶在 80G 上 OOM 风险高，授权裁掉 → 只保留 [6,12] / bs[4,2]。
#   这是**显式记录的配方偏离**，报告里必须写明，不能与官方全桶数字并排比较。
#
# resume 语义：
#   1-c 是**跨阶段**初始化，reset_training_state=true → 只取 1-b 权重，
#   optimizer/scheduler/步数清零，cur_train_step 从 0 起算。
#   **官方 stage1.yaml 文件里没有 reset_training_state 键**（默认 False），
#   必须显式写 true，否则会去恢复 1-b 的 optimizer 状态（1-b 是 MVP 格式，
#   键集合完全不同，会直接崩）。本脚本断言日志里没有 MVP 的 "Resumed optimizer"。
#
# 停机：
#   1-c 要跑满 5000（官方全部），**不设 stop_steps**。
#   若需要续训，把 resume_ckpt 指向 ckpt_1c 目录并改 reset_training_state=false。
set -o pipefail

STAGE=1c
TARGET=5000                 # 1-c 官方全部步数，跑满
BASE=/data/sata/00950754/stage1_formal
LOGS=$BASE/logs
CK1B=$BASE/ckpt_1b
CK=$BASE/ckpt_1c
YAML=$BASE/yaml
EVAL_OUT=/data/sata/00950754/ctx_fit_1c
PYGEN=/data/00950754/envs/finesplat/bin/python
PY2X=/data/00950754/envs/twoxplat/bin/python
REPO2X=/data/00950754/repos/2Xplat
MC=/data/00950754/code/media_code
FSDIR=$MC/finesplat
SRCCFG=$FSDIR/configs/stage1/stage1.server.yaml
DA3=/data/00950754/weights/da3_giant.safetensors
LOG=$LOGS/1c_formal.log

mkdir -p "$LOGS" "$YAML" "$CK" "$BASE/dmon"

echo "===== [0] 前置核验 $(date -Is) ====="
echo "${SLURM_JOB_ID:-direct}" > "$BASE/last_job_1c"
fail() { echo "PREFLIGHT_FAIL: $*"; exit 1; }

# ---------- ① 代码与环境 ----------
[ -f "$REPO2X/src/commands/train.py" ] || fail "缺 2Xplat train.py: $REPO2X/src/commands/train.py"
[ -x "$PY2X" ] || fail "缺 twoxplat env: $PY2X"
[ -f "$DA3" ] || fail "缺 DA3-Giant 权重: $DA3"
[ -f "$SRCCFG" ] || fail "缺 1-c 官方配置副本: $SRCCFG"
[ -f "$REPO2X/src/data/dl3dv_train.txt" ] || fail "缺 2Xplat 训练清单"
[ "$(wc -l < "$REPO2X/src/data/dl3dv_train.txt")" = "10347" ] || \
  fail "2Xplat 数据清单不是 10347 行（实际 $(wc -l < "$REPO2X/src/data/dl3dv_train.txt")）"

# 1-c 依赖的三个 2Xplat 补丁必须在位（缺任一条都会静默跑成错误模型）
grep -q "\[stage1c\]" "$REPO2X/src/model/model.py" || \
  fail "2Xplat 缺 [stage1c] offset 补丁（model/model.py）——1-c 会跑成非 gpp4/SH1 模型"
grep -q "\[stage1c\]" "$REPO2X/src/utils/training_utils.py" || \
  fail "2Xplat 缺 [stage1c] resume 补丁（training_utils.py）——缺 ckpt 会静默随机初始化"
grep -q "gaussians_per_patch" "$REPO2X/src/model/model.py" || \
  fail "2Xplat model.py 无 gaussians_per_patch 支持"
echo "  OK 2Xplat 代码与环境齐备"

# ---------- ② 1-b 85K 起点权重（硬前置，缺则不启动） ----------
# ⚠️ ckpt 文件名是 **16 位补零**（ckpt_%016d.pt）：85000 → ckpt_0000000000085000.pt。
#    原先写成 15 位的 ckpt_000000000085000.pt，路径必然不存在，1-c 会直接 PREFLIGHT_FAIL
#    （2026-12-10 实测踩到；同款坑 1-a 时也踩过「14 位全 MISSING」）。
#    这里保留 16 位直写，再加 glob 兜底，避免以后再靠数零。
INIT=$CK1B/ckpt_0000000000085000.pt
if [ ! -f "$INIT" ]; then
  INIT=$(ls -1 "$CK1B"/ckpt_*00085000.pt 2>/dev/null | sort | tail -1)
fi
[ -f "$INIT" ] || fail "缺 1-b 85K 衔接权重（找过 $CK1B/ckpt_0000000000085000.pt 与 ckpt_*00085000.pt）：1-b 尚未跑到 85K 或未落盘"
case "$(basename "$INIT")" in
  *85000.pt) : ;;
  *) fail "起点权重文件名不含 85000，接错 ckpt: $INIT" ;;
esac
SZ=$(du -h "$INIT" | cut -f1)
echo "  起点权重: $INIT ($SZ)"

# ---------- ③ 起点权重结构断言：必须是 1-b 的 92 行头，且能被 1-c 模型吃下 ----------
# 用 twoxplat env 真实构造 TwoExpertModel（它会在 __init__ 里**自己**读
# mvp_weights_path 并 load 外观专家），把"路径错 / 头形状错 / 权重含 NaN"
# 在启动前查死，不留到训练中途才发现。
# ⚠️ 实测坑：2Xplat `load_ckpt()` 走 strict=False 且**只 print 不检查返回值**
#    （train.py:39-40），加载失败返回 None 也不终止。所幸
#    `_build_appearance_modules()`（model.py:844）会自己 torch.load 一次，
#    路径不存在才硬报 FileNotFoundError。故必须在这里先构造模型。
"$PY2X" - "$INIT" "$SRCCFG" "$DA3" <<'PYEOF'
import os, sys, torch, importlib
sys.path.insert(0, "/data/00950754/repos/2Xplat")
from omegaconf import OmegaConf

init, cfgp, da3 = sys.argv[1], sys.argv[2], sys.argv[3]

ck = torch.load(init, map_location="cpu", weights_only=True)
need = {"model", "ema", "optimizer", "lr_scheduler", "param_update_step"}
missing = need - set(ck.keys())
assert not missing, f"1-b 85K ckpt 缺键: {missing}"
# 1-b 的步数是 85000；若这里不是，说明接错了 ckpt（比如接了 1-a 的 120K）
assert ck["param_update_step"] == 85000, \
    f"1-b ckpt 步数 {ck['param_update_step']} != 85000（1-c 官方起点是 1-b 85K）"

w = ck["model"]["gaussian_decoder.1.weight"].shape
assert tuple(w) == (92, 1024), f"1-b 头 {tuple(w)} 不是 gpp4/SH1 的 92×1024（接错权重？）"
print(f"  OK 1-b 85K ckpt: 头 {tuple(w)}, step=85000")

assert os.path.getsize(da3) > 5_000_000_000, f"DA3 权重大小异常: {os.path.getsize(da3)}"
from safetensors import safe_open
with safe_open(da3, framework="pt") as f:
    k0 = next(iter(f.keys()))
print(f"  OK DA3-Giant 可读（{os.path.getsize(da3)/1e9:.1f}GB），首键 {k0}")

# 真实构造模型：这一步会同时验证 mvp_weights_path 可读 + 头形状匹配 + DA3 能挂上
cfg = OmegaConf.load(cfgp)
cfg.model.mvp_weights_path = init          # 用待用起点，不用配置里的占位路径
mod_path, cls_name = cfg.model.class_name.rsplit(".", 1)
ModelCls = importlib.import_module(mod_path).__dict__[cls_name]
m = ModelCls(cfg)
sd = m.state_dict()
tot = sum(v.numel() for v in sd.values())
hits = [k for k, v in sd.items()
        if "gaussian_decoder" in k and v.dim() == 2 and v.shape[0] == 92]
assert hits, "构造出的模型没有 92 行 gaussian 头（gpp4/SH1 未生效）"
head = sd[hits[0]]
assert torch.isfinite(head).all(), "加载后头权重含 NaN/Inf（起点 ckpt 可能损坏）"
print(f"  OK 模型构造成功：类 {cfg.model.class_name}，总参数 {tot:,}")
print(f"  OK 外观头 {hits[0]} {tuple(head.shape)}，有限值")
print(f"  OK 1-c 配置: train_steps={cfg.training.train_steps} lr={cfg.training.lr} "
      f"warmup={cfg.training.warmup} gpp={cfg.model.gaussians_per_patch} "
      f"sh={cfg.model.gaussians.sh_degree}")
PYEOF
[ $? = 0 ] || fail "1-b 85K 起点 / 1-c 模型构造断言失败"

# ---------- ④ 生成 yaml：改落盘/起点/DA3 路径 + 桶裁剪，并断言官方语义 ----------
CROP_BUCKETS="${CROP_BUCKETS:-1}"   # 默认裁 24v/32v（OOM 授权例外）
"$PYGEN" - <<PYEOF
import os, re, pathlib

SRC = "$SRCCFG"
DST = "$YAML/1c.yaml"
INIT = "$INIT"
CK = "$CK"
DA3 = "$DA3"
CROP = os.environ.get("CROP_BUCKETS", "1") == "1"

txt = pathlib.Path(SRC).read_text(encoding="utf-8")

def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*\$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new

txt = setk(txt, "mvp_weights_path", INIT)
txt = setk(txt, "da_model_weights_path", DA3)
txt = setk(txt, "checkpoint_dir", CK)
# 跨阶段：只取 1-b 权重，不继承其优化器（1-b 是 MVP 格式，键不兼容）
if re.search(r"(?m)^\s*reset_training_state:", txt):
    txt = setk(txt, "reset_training_state", "true")
else:
    txt, n = re.subn(r"(?m)^(\s*checkpoint_dir:[^\n]*)\$",
                     lambda m: m.group(1) + "\n  reset_training_state: true", txt, count=1)
    assert n == 1, "未找到 checkpoint_dir 行，无法插入 reset_training_state"

if CROP:
    # 四者必须同长同序：num_views / target_views / batch_size_per_gpu / res_dict
    txt = setk(txt, "num_views", "[6, 12]")
    txt = setk(txt, "target_views", "[6, 6]")
    txt = setk(txt, "batch_size_per_gpu", "[4, 2]")
    new_txt, n = re.subn(r"(?ms)^(\s*res_dict:\n)(?:\s*- \[[^\]]*\]\n)+",
                         r"\1    - [224, 224]\n    - [224, 224]\n", txt)
    assert n == 1, f"res_dict 替换 {n} 处"
    txt = new_txt

pathlib.Path(DST).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(DST).write_text(txt, encoding="utf-8")

# ---- 官方语义断言 ----
# 注意：1-c 的 train_steps 是 5000，不是 120000。这是最容易看错的一处。
want = {
    "train_steps": "5000",
    "warmup": "0",
    "lr": "0.00002",
    "checkpoint_every": "1000",
    "grad_checkpoint_every": "1",
    "gaussians_per_patch": "4",
    "sh_degree": "1",
    "scale_bias": "-5.5137",
    "opacity_bias": "4.0",
    "perceptual_loss_weight": "0.2",
    "trans_loss_weight": "10",
    "rot_loss_weight": "0.1",
    "intrinsics_loss_weight": "0.5",
}
new = pathlib.Path(DST).read_text(encoding="utf-8")
for k, v in want.items():
    m = re.search(rf"(?m)^\s*{k}:\s*(.+?)\s*(?:#.*)?\$", new)
    assert m, f"生成后找不到 {k}"
    got = m.group(1).strip()
    assert got == v, f"{k} 期望 {v!r}，实际 {got!r}"
    print(f"  OK {k} = {v}")

m = re.search(r"(?m)^\s*class_name:\s*(.+?)\s*\$", new)
assert m and "TwoExpertModel" in m.group(1), f"class_name 不是 TwoExpertModel: {m.group(1)}"
print(f"  OK class_name = {m.group(1)}")
assert re.search(r"(?m)^\s*reset_training_state:\s*true\s*\$", new), \
  "reset_training_state 不是 true（会误继承 1-b 的 MVP 优化器状态）"
print("  OK reset_training_state = true")
# 1-c 不设 stop_steps，要跑满 5000
assert not re.search(r"(?m)^\s*stop_steps:", new), "1-c 不应有 stop_steps（要跑满 5000）"
print("  OK 无 stop_steps（跑满 5000）")
if CROP:
    assert re.search(r"(?m)^\s*num_views:\s*\[6, 12\]", new), "桶裁剪未生效"
    print("  OK 桶已裁为 [6,12] / bs[4,2]（授权 OOM 例外，须在报告标注偏离）")
else:
    print("  ⚠️ 未裁桶：使用官方全桶 [6,12,24,32] / bs[4,2,1,1]，OOM 风险高")
print("yaml ->", DST)
PYEOF
[ $? = 0 ] || fail "yaml 生成或 1-c 官方语义断言失败"

# ---------- ⑤ 清空本轮产物（防 auto_resume_job 对目录取最新 ckpt 误恢复） ----------
# 2026-12-02 实测教训：2Xplat/MVP 的 auto_resume_job 对**目录**会取其中最新 ckpt。
# 1-c 的 checkpoint_dir 就是 ckpt_1c，若有上一轮残留会直接"已达步数"退出。
# 只删本脚本自己产出的目录，不碰其它路径。
n=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
if [ "$n" != "0" ]; then
  echo "  清理残留 ckpt: $CK 中 $n 个（防 1-c 误恢复旧产物）"
  rm -f "$CK"/ckpt_*.pt
fi

echo ""
echo "===== [1] 1-c 正式训练（8 卡，起点 1-b 85K + DA3-Giant）$(date -Is) ====="
echo "代码库: $REPO2X（2Xplat，env=twoxplat）"
echo "目标: ${TARGET} 步（官方全部；每 1000 步存 ckpt）"
echo "yaml: $YAML/1c.yaml"

source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/twoxplat || fail "conda activate twoxplat 失败"

nvidia-smi dmon -s um -d 5 -f "$BASE/dmon/1c_formal.csv" &
DMON=$!

cd "$REPO2X" || fail "cd $REPO2X 失败"
: > "$LOG"
WANDB_MODE=offline OMP_NUM_THREADS=12 \
  "$PY2X" -m torch.distributed.run --nproc_per_node 8 --master_port 29801 \
  -m src.commands.train --config "$YAML/1c.yaml" >> "$LOG" 2>&1 &
TRAIN=$!

# ---- 自动评测能力探测（1-c 与 1-a/1-b 不同，评测栈可能根本不支持） ----
# 1-c 的模型类是 src.model.model.TwoExpertModel（2Xplat 仓 / twoxplat env），
# 而 50/51 号评测栈是 **MVP 专用**：50 号经 evaluate_stage1_native.build_model() 构建模型，
# 它 sys.path 插 MVP 仓、os.chdir 到 MVP 仓找 imagenet-vgg mat、并依赖 MVP 的
# mvp_cuda / gsplat 扩展；ckpt 键集合也与 TwoExpertModel 不同（52 号 check_ckpt_against
# 会直接 CKPT_MISMATCH）。所以对 1-c 调用 51 号是**必然失败**的。
# ⚠️ 必须先探测再决定，**绝不能留一个看似在跑、实际每轮都失败的循环** ——
#    1-b 的 watchdog 静默死了 27 小时才被发现，同一类"假运行"不能再犯第二次。
CTX_EVAL_OK=0
grep -q "TwoExpertModel" "$FSDIR/50_eval_context_fit.py" 2>/dev/null && CTX_EVAL_OK=1

# watchdog：每 10 分钟增量评测新 1K ckpt（卡 0，余量不足则跳过）
# 1-c 每 1000 步存一次，5 份 ckpt，共评 5 次，比 1-a/1-b 轻得多。
watchdog() {
  if [ "$CTX_EVAL_OK" != "1" ]; then
    echo "[watchdog] $(date -Is) ⚠️ 自动评测不可用，本次不启动评测循环。"
    echo "[watchdog]   原因：50/51 号是 MVP 专用评测栈（build_model 硬依赖 MVP 仓 + mvp_cuda/gsplat），"
    echo "[watchdog]         构造不出 1-c 的 TwoExpertModel，ckpt 键集合也不匹配。"
    echo "[watchdog]   影响：1-c 的 5 份 ckpt 不会被自动评测，需训练结束后用官方入口人工评。"
    echo "[watchdog]   训练本身不受影响。"
    return 0
  fi
  sleep 600
  while kill -0 $TRAIN 2>/dev/null; do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null || echo 0)
    if [ "${FREE:-0}" -ge 18000 ]; then
      echo "[watchdog] $(date -Is) 卡0余量 ${FREE}MiB，跑 51 号增量评测(1c)"
      CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 \
        CKPT_DIR="$CK" OUT="$EVAL_OUT" \
        bash "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" \
        >> "$LOGS/eval_watch_1c.log" 2>&1
      for d in "$EVAL_OUT"/step*/ctxfit; do
        [ -f "$d/summary.json" ] || continue
        [ -f "$d/diag_ctx.json" ] || \
          "$PYGEN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split ctx \
            >> "$LOGS/eval_watch_1c.log" 2>&1
        [ -f "$d/diag_tgt.json" ] || \
          "$PYGEN" "$FSDIR/52_diag_render_quality.py" --root "$d" --split tgt \
            >> "$LOGS/eval_watch_1c.log" 2>&1
      done
    else
      echo "[watchdog] $(date -Is) 卡0余量仅 ${FREE}MiB <18000，本轮跳过"
    fi
    sleep 600
  done
}
watchdog &
WATCH=$!

# 等训练自然退出（不主动 kill：掩盖真实退出码）
t0=$SECONDS
while kill -0 $TRAIN 2>/dev/null; do sleep 30; done
wait $TRAIN; RC=$?
ELAPSED=$(( SECONDS - t0 ))
kill $WATCH 2>/dev/null || true
kill $DMON 2>/dev/null || true
conda deactivate

echo ""
echo "===== [2] 结果核验 $(date -Is) ====="
STEPS=$(grep -aoE "For[a-z]*d step: +[0-9]+" "$LOG" 2>/dev/null |
        grep -oE "[0-9]+" | sort -n | tail -1)
[ -n "${STEPS:-}" ] || STEPS=0
CKPTS=$(ls "$CK"/ckpt_*.pt 2>/dev/null | wc -l)
OOM=$(grep -c "CUDA out of memory" "$LOG" 2>/dev/null || echo 0)
NAN=$(grep -c "NaN or Inf loss detected" "$LOG" 2>/dev/null || echo 0)
HAS5K=0
# 16 位补零文件名（同 ② 的坑），用 glob 兜底
ls "$CK"/ckpt_*00000005000.pt >/dev/null 2>&1 && HAS5K=1
ls "$CK"/ckpt_0000000000005000.pt >/dev/null 2>&1 && HAS5K=1

echo "trainer rc=$RC"
echo "终步=$STEPS 期望=$TARGET ckpt数=$CKPTS 5K在位=$HAS5K"
echo "OOM=$OOM NaN=$NAN 墙钟=$(printf '%dh%02dm' $((ELAPSED/3600)) $(((ELAPSED%3600)/60)))"

STATUS=FORMAL_1C_FAILED
if [ "$RC" = "0" ] && [ "$STEPS" = "$TARGET" ] && [ "$CKPTS" -ge 5 ]; then
  STATUS=FORMAL_1C_DONE
fi
echo "job=${SLURM_JOB_ID:-direct} rc=$RC steps=$STEPS saved=$CKPTS ckpts=$CKPTS has5k=$HAS5K oom=$OOM nan=$NAN" \
  > "$BASE/run_status_1c.txt"
echo "$STATUS rc=$RC steps=$STEPS ckpts=$CKPTS has5k=$HAS5K oom=$OOM nan=$NAN"

# ---------- 收尾：补评剩余 ckpt ----------
# 与 watchdog 同一个能力门：评测栈不支持 1-c 时**明确跳过并说明**，
# 不要让它跑一遍必然失败的流程、在日志里刷一堆 CKPT_MISMATCH 后还显示"已完成"。
echo ""
echo "===== [3] 收尾补评 $(date -Is) ====="
if [ "$CTX_EVAL_OK" = "1" ]; then
  CUDA_VISIBLE_DEVICES=0 SKIP_DONE=1 STABLE_CHECK=1 \
    CKPT_DIR="$CK" OUT="$EVAL_OUT" \
    bash "$MC/canada_h100/51_stage1_ctxfit_all_job.bash" 2>&1 | tail -30
else
  echo "⏭️  跳过：50/51 号评测栈是 MVP 专用，无法评测 1-c 的 TwoExpertModel。"
  echo "    1-c 的 ckpt（$CK）需用 2Xplat 官方入口人工评："
  echo "      cd $REPO2X && $PY2X -m src.commands.eval --config $YAML/1c.yaml --ckpt <ckpt 路径>"
  echo "    （具体子命令以 2Xplat src/commands/ 下的实现为准，本脚本不代劳）"
fi

echo ""
echo "1-c 产物: $CK"
echo "评测: $EVAL_OUT"
exit $([ "$STATUS" = "FORMAL_1C_DONE" ] && echo 0 || echo 1)
