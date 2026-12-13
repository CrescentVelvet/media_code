#!/usr/bin/env bash
# 87 号：1-c 10K 验证 —— 判「1-c 延长步数是否继续涨」，再决定是否投 58 小时跑 40K。
#
# ## 为什么必须从 1-b 85K 重训，不能续训
# 1-c 5K ckpt 的 `_last_lr = [0.0, 0.0]`、`optimizer param_groups lr = 0.0`
# ——官方 `train_steps: 5000` + cosine，**horizon 就是 5000**，跑满时 LR 归零。
# ⇒ 直接 resume 不会学到任何东西。只能从 1-b 85K 起点**重新训**，
#   并把 `train_steps` 改成 10000（horizon 随之变 10000，LR 才会正常退火）。
#
# ## 这次要回答什么
#   10K > 5K（23.3302）明显    → 延长有效，值得投 40K（约 58 小时）
#   10K ≈ 5K                   → 1-c 也饱和了，40K 白跑，省下 58 小时
#
# ## 与已跑 1-c 5K 的差异（必须写清，否则数字不可比）
#   | 项 | 1-c 5K（已有） | 本次 10K |
#   | train_steps | 5000 | **10000** |
#   | cosine horizon | 5000 | **10000** |
#   | 起点 | 1-b 85K | 1-b 85K（相同） |
#   | num_views | [6,12] | [6,12]（相同） |
#   | lr / warmup | 2e-5 / 0 | 相同 |
#   ⇒ **唯一变量是 horizon**。10K 的 LR 曲线与 5K 的前 5000 步不同
#     （5K 版前 5000 步 LR 从 2e-5 退到 0；10K 版前 5000 步 LR 退到 ~1e-5），
#     所以 10K 的 5K 档**不能**与已有 5K 直接比，只能比 10K 的末档 vs 5K 的末档。
#
# ## 成本
# 步速 5.22s/步（8 卡，2 桶）→ 10000 步约 **14.5 小时**。
# ⚠️ 不是我上一轮说的 7 小时——那是按 5000 步估的，10K 要翻倍。
#
# ## 用法
#   bash 87_train_1c_10k.sh
#   STEPS=20000 bash 87_train_1c_10k.sh    # 改步数（horizon 同步变）
set -o pipefail

STEPS="${STEPS:-10000}"
MC=/data/00950754/code/media_code
REPO2X=/data/00950754/repos/2Xplat
PY="${PY:-/data/00950754/envs/twoxplat/bin/python}"
SRC_YAML="${SRC_YAML:-/data/sata/00950754/stage1_formal/yaml/1c.yaml}"
OUT_ROOT="${OUT_ROOT:-/data/sata/00950754/stage1_formal}"
TAG="${TAG:-1c_10k}"
NPROC="${NPROC:-8}"
CKPT_EVERY="${CKPT_EVERY:-1000}"
# ⚠️ 不覆盖已有 1-c 5K 的 ckpt 目录
CKPT_DIR="$OUT_ROOT/ckpt_$TAG"
YAML="$OUT_ROOT/yaml/${TAG}.yaml"
LOG="$OUT_ROOT/logs/${TAG}.log"

for p in "$SRC_YAML" "$PY" "$REPO2X/src/commands/train.py"; do
    [ -e "$p" ] || { echo "❌ 缺 $p"; exit 1; }
done
[ -f "$OUT_ROOT/ckpt_1b/ckpt_0000000000085000.pt" ] || {
    echo "❌ 缺 1-b 85K 起点"; exit 1; }
# 硬门：不能覆盖已有 1-c 5K
[ "$CKPT_DIR" != "$OUT_ROOT/ckpt_1c" ] || {
    echo "❌ CKPT_DIR 会覆盖已有 1-c 5K，拒绝"; exit 1; }

mkdir -p "$CKPT_DIR" "$(dirname "$YAML")" "$(dirname "$LOG")"

echo "🔧 生成 $TAG.yaml（train_steps=$STEPS, horizon=$STEPS）"
"$PY" - "$SRC_YAML" "$YAML" "$STEPS" "$CKPT_DIR" "$CKPT_EVERY" <<'PYEOF'
import re, sys
src, dst, steps, ckdir, ckevery = sys.argv[1:6]
s = open(src, encoding="utf-8").read()
# ⚠️ 行首锚定，否则会误匹配到别的键（曾把 grad_checkpoint_every 改坏）
s = re.sub(r'^(\s*)train_steps: \d+.*$', r'\g<1>train_steps: %s  # 87 号验证' % steps,
           s, flags=re.M)
# 🔴 2026-12-12 踩坑：1c.yaml 的 checkpoint_dir **不带引号**
#   （`checkpoint_dir: /data/...`），原先正则要求 `"..."` → 替换**静默失效**，
#   diff 只剩 train_steps 一项。若不换目录，2Xplat 会按
#   `train.py:259`（`resume_ckpt or checkpoint_dir`）**从已有 5K ckpt 恢复**，
#   变成续训 —— 而 5K 的 LR 已归零，等于白跑 14.5 小时。
#   故正则同时兼容带引号与不带引号两种写法。
s = re.sub(r'^(\s*)checkpoint_dir:\s*"?[^"\s#]*"?',
           r'\g<1>checkpoint_dir: %s' % ckdir, s, flags=re.M)
# 1-c 官方口径是每 1K 存；本次也每 1K 存，方便中途观察
if re.search(r'^\s*checkpoint_every:', s, flags=re.M):
    s = re.sub(r'^(\s*)checkpoint_every: \d+', r'\g<1>checkpoint_every: %s' % ckevery,
               s, flags=re.M)
else:
    s = re.sub(r'^(\s*)train_steps: (.*)$',
               r'\g<1>checkpoint_every: %s\n\g<1>train_steps: \g<2>' % ckevery,
               s, flags=re.M)
open(dst, "w", encoding="utf-8", newline="\n").write(s)

# 🔴 硬门：生成后必须校验关键键（教训：正则静默失效过两次）
txt = open(dst, encoding="utf-8").read()
checks = {
    "train_steps": (r'^\s*train_steps: (\d+)', steps),
    "grad_checkpoint_every": (r'^\s*grad_checkpoint_every: (\d+)', "1"),
    "lr": (r'^\s*lr: ([\d.eE+-]+)', "0.00002"),
    "num_views": (r'^\s*num_views: (\[[^\]]*\])', "[6, 12]"),
    # ⚠️ checkpoint_dir 必须指向新目录，否则会从已有 5K 恢复成续训
    "checkpoint_dir": (r'^\s*checkpoint_dir:\s*"?([^"\s#]+)"?', ckdir),
}
for name, (pat, want) in checks.items():
    m = re.search(pat, txt, flags=re.M)
    if not m:
        sys.exit("❌ %s 缺失，拒绝生成" % name)
    got = m.group(1)
    if got != want:
        sys.exit("❌ %s = %s，应为 %s ——正则串台，拒绝生成" % (name, got, want))
# res_dict 条数必须 == 桶数
nb = len(re.findall(r'\[224, 224\]', txt))
nview = len(re.findall(r'\d+', re.search(r'^\s*num_views: (\[[^\]]*\])', txt,
                                        flags=re.M).group(1)))
if nb != nview:
    sys.exit("❌ res_dict %d 条 != 桶数 %d ——sampler 会抽不到桶" % (nb, nview))
# ⚠️ 硬门：resume_ckpt 不能指向 1-c 5K（否则变续训）
m = re.search(r'^\s*resume_ckpt:\s*"?([^"\s#]+)"?', txt, flags=re.M)
if m and "ckpt_1c" in m.group(1):
    sys.exit("❌ resume_ckpt 指向 %s ——会变成续训 5K（LR 已归零）" % m.group(1))
print("  ✅ 关键键校验通过（train_steps=%s / grad_ckpt=1 / lr=2e-5 / %d 桶）"
      % (steps, nview))
print("  ✅ checkpoint_dir=%s（未指向 ckpt_1c，不会续训）" % ckdir)
PYEOF
[ $? -eq 0 ] || { echo "❌ yaml 生成失败"; exit 1; }

echo
echo "📋 本次配置（与已有 1-c 5K 的差异）"
for k in train_steps checkpoint_every checkpoint_dir num_views lr warmup \
         grad_checkpoint_every mvp_weights_path; do
    printf "  %-22s " "$k"
    grep -oP "^\s*$k: .*" "$YAML" 2>/dev/null | head -1 | sed 's/^\s*//' \
        || echo "(未设)"
done
echo "  ⚠️ 唯一变量是 horizon：$STEPS（已有 5K 版 horizon=5000）"

cd "$REPO2X" || exit 1
echo
echo "🚀 [$TAG] $NPROC 卡跑 $STEPS 步 → $LOG"
echo "   预计 $(python3 -c "print('%.1f' % ($STEPS * 5.22 / 3600))") 小时（5.22s/步）"
echo "   ckpt: $CKPT_DIR（每 $CKPT_EVERY 步）"
echo

# ⚠️ 必须走 torch.distributed.run：init_distributed 直接读 os.environ["RANK"]
# （src/utils/init_utils.py:81），裸跑 python -m 会 KeyError: 'RANK'。
WANDB_MODE=offline OMP_NUM_THREADS=12 \
    "$PY" -m torch.distributed.run --nproc_per_node "$NPROC" \
    --master_port 29821 -m src.commands.train --config "$YAML" \
    > "$LOG" 2>&1
RC=$?

# 🔴 2026-12-13 踩坑：`grep -c` 无匹配时**输出 "0" 但退出码非 0**，
#   `|| echo 0` 会再追加一个 → OOM="0\n0"，与 "0" 字符串比较失败
#   → 训练明明跑满 10000 步、零 OOM、零 Traceback，却被判「失败/OOM」报 rc=1。
#   修法：用 `$(... || true)` + 取首行 + 兜底 0，且只接受纯数字。
OOM=$(grep -ciE "out of memory|CUDA error|device-side assert" "$LOG" 2>/dev/null \
      | head -1 || true)
case "${OOM:-0}" in
    ''|*[!0-9]*) OOM=0 ;;
esac
NTB=$(grep -c "Traceback" "$LOG" 2>/dev/null | head -1 || true)
case "${NTB:-0}" in
    ''|*[!0-9]*) NTB=0 ;;
esac
NSTEP=$(tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+" | tail -1 || true)
echo "  rc=$RC  OOM=$OOM  Traceback=$NTB  末步=[$NSTEP]"

if [ "$RC" -ne 0 ] || [ "$OOM" != "0" ] || [ "$NTB" != "0" ]; then
    echo "  ❌ 失败/OOM，真因："
    grep -E "out of memory|CUDA error|device-side assert|Error|Traceback" "$LOG" \
        | grep -vE "distributed|elastic|launcher|run\.py" | head -6
    exit 1
fi

# 硬门：末步必须真到 $STEPS（防「跑了一半但 rc=0」）
GOT=$(tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+" | tail -1 \
      | grep -oE "[0-9]+" | head -1 || true)
case "${GOT:-0}" in
    ''|*[!0-9]*) GOT=0 ;;
esac
if [ "$GOT" -lt "$STEPS" ]; then
    echo "  ❌ 只跑到 $GOT / $STEPS 步（rc=0 但未跑满）"
    exit 1
fi
echo "  ✅ 跑满 $STEPS 步"

echo
echo "=== 训练曲线（每 1K 窗口）==="
"$PY" - "$LOG" <<'PYEOF'
import re, statistics, sys
PAT = ("Param update step: +([0-9]+)[)] * [|] *Iter [Tt]ime: *([0-9.]+)s * [|] *"
       "LR: *([0-9.eE+-]+) *loss: *([0-9.]+) * [|] *l2_loss: *([0-9.]+) * [|] *"
       "psnr: *([0-9.]+)")
txt = open(sys.argv[1], errors="replace").read().replace("\n", " ")
rows = sorted([(int(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[5]))
               for m in re.findall(PAT, txt)])
if not rows:
    print("  无训练记录"); raise SystemExit(0)
print("  %-12s %10s %10s %10s %10s" % ("窗口", "loss", "psnr", "iter", "LR"))
for lo in range(0, rows[-1][0], 1000):
    seg = [r for r in rows if lo < r[0] <= lo + 1000]
    if not seg:
        continue
    print("  %-12s %10.4f %10.4f %10.2f %10.2e" % (
        "%d-%d" % (lo, lo + 1000),
        statistics.mean(r[3] for r in seg),
        statistics.mean(r[4] for r in seg),
        statistics.mean(r[1] for r in seg),
        statistics.mean(r[2] for r in seg)))
PYEOF

echo
echo "💾 ckpt: $CKPT_DIR"
ls -la "$CKPT_DIR"/*.pt 2>/dev/null | awk '{print "  "$5, $9}' | tail -6
echo
echo "⚠️ 下一步：用 72 号剥 pose_regressor + 73 号评测，才能与官方 26.2314 同口径对比。"
echo "   评测产物不要写进 $OUT_ROOT/ckpt_1c（那是已有 5K 的）。"
