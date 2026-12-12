#!/usr/bin/env bash
# 86 号：1-a 各档（5K~120K）ctx6 口径批量评测 —— 回答「1-a 是一直慢还是中途停」。
#
# ## 为什么需要
# 已确认（12-12）：**1-b 在 70K 饱和、85K 已回落**（ctx6 口径 17 档实测）。
#   分段效率：5K→30K +0.1512 / 30K→60K +0.0509 / **60K→85K −0.0062 dB 每 5K**。
#   而 1-c 换训练方式后 5000 步涨 **+2.2456 dB**（是 1-b 末段的 362 倍）。
#   ⇒ 1-b 不是「训得慢」，是**收敛到了错误的平台**。
#
# 主线仍缺一环：**1-a 是否也饱和？**
#   - 若 1-a 也在 19.92 就饱和 → 问题在 1-a（起点/训练方式）
#   - 若 1-a 还在涨           → 问题在 1-b 的换头/训练方式
#
# ## 口径（与 ctx_fit_1b 严格一致，否则不可比）
# 用同一个 50 号脚本、同 `--views 6`、同 monitor31 场景集、同 EMA 权重。
# ctx_fit_1b 的 85K tgt=21.084569 与 73 号的 21.084504 差 6.4e-05，已证同口径。
#
# ⚠️ **1-a 与 1-b 的 ckpt 结构不同**：
#   1-a = 228 键，`gaussian_decoder.1.weight` (224,1024)  ← gpp16 / SH0
#   1-b = 229 键，`gaussian_decoder.1.weight` (92,1024)   ← gpp4 / SH1
#   故 **config 必须用 1-a 的**（`app_backbone_pretrain.server.yaml`），不能用 1-b 的。
#
# ## 用法
#   bash 86_eval_1a_curve.sh
#   STEPS_LIST="5000,30000,60000" bash 86_eval_1a_curve.sh   # 只跑指定档
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC=/data/00950754/code/media_code
REPO2X=/data/00950754/repos/2Xplat
MVP_REPO=/data/00950754/repos/MVP
FS_REPO=/data/00950754/repos/FineSplat
CKPT_DIR="${CKPT_DIR:-/data/sata/00950754/stage1_formal/ckpt_1a}"
OUT_ROOT="${OUT_ROOT:-/data/sata/00950754/ctx_fit_1a}"
# 1-a 的配置（228 键 / 224 行头）
CONFIG="${CONFIG:-/data/sata/00950754/stage1_formal/yaml/1a.yaml}"
DATA_ROOT="${DATA_ROOT:-/data/sata/00950754/dl3dv/dl3dv_480_fs}"
SCENES_FILE="${SCENES_FILE:-/data/00950754/code/media_code/finesplat/monitor31_scenes.txt}"
PY="${PY:-/data/00950754/envs/mvp/bin/python}"
VIEWS="${VIEWS:-6}"

# ⚠️ 50 号必须用 mvp env（依赖 mvp_cuda），不能用 twoxplat/finesplat env
for p in "$CONFIG" "$CKPT_DIR" "$PY" "$SCENES_FILE"; do
    [ -e "$p" ] || { echo "❌ 缺 $p"; exit 1; }
done
[ -f "$MVP_REPO/model/mvp.py" ] || { echo "❌ MVP 仓不完整: $MVP_REPO"; exit 1; }

# 档位：默认全 25 档（1-a 每 5K 存一份，另有 12K）
if [ -n "${STEPS_LIST:-}" ]; then
    STEPS="$STEPS_LIST"
else
    # ⚠️ 去掉前导零后必须是纯数字；非 ckpt_*.pt 的文件（如 ceiling_probe.json）已被 glob 排除
    STEPS=$(ls "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | sed 's/.*ckpt_//;s/\.pt//;s/^0*//' | grep -E '^[0-9]+$' | sort -n | tr '\n' ' ')
fi
[ -n "$STEPS" ] || { echo "❌ $CKPT_DIR 下无 ckpt"; exit 1; }
# 硬门：**自动提取**时档位数必须等于实际 ckpt 文件数，否则说明提取逻辑漏了。
# ⚠️ STEPS_LIST 显式指定时不校验（只跑指定档是合法用法）。
if [ -z "${STEPS_LIST:-}" ]; then
    NFILE=$(ls "$CKPT_DIR"/ckpt_*.pt 2>/dev/null | wc -l)
    NSTEP=$(echo $STEPS | wc -w)
    [ "$NFILE" = "$NSTEP" ] || { echo "❌ ckpt 文件 $NFILE 份但只提取到 $NSTEP 档"; exit 1; }
fi
# 硬门：每个档位必须能在磁盘上找到对应 ckpt（防命名位数写错却静默跳过）
for _s in $STEPS; do
    _f=$(printf "%s/ckpt_%016d.pt" "$CKPT_DIR" "$_s")
    [ -f "$_f" ] || { echo "❌ step $_s 找不到 ckpt: $_f"; exit 1; }
done
echo "  ✅ $(echo $STEPS | wc -w) 档 ckpt 全部就位"

mkdir -p "$OUT_ROOT"
echo "🚀 [86] 1-a ctx${VIEWS} 口径批量评测"
echo "  📁 ckpt: $CKPT_DIR"
echo "  ⚙️  config: $CONFIG"
echo "  📊 档位: $(echo $STEPS | wc -w) 个"
echo "  💾 输出: $OUT_ROOT"
echo

FAIL=0
for S in $STEPS; do
    # ⚠️ 文件名是 **16 位**零填充（ckpt_0000000000120000.pt），不是 12 位。
    # 2026-12-12 踩坑：先写 printf "%012d" → 拼出 ckpt_000000120000.pt，
    # 所有档位都报「无 ckpt，跳过」却 rc=0，看起来像跑通了其实一档没跑。
    CK=$(printf "%s/ckpt_%016d.pt" "$CKPT_DIR" "$S")
    OUT="$OUT_ROOT/step$(printf '%06d' "$S")"
    if [ ! -f "$CK" ]; then
        echo "  ⚠️ step $S 无 ckpt，跳过"
        continue
    fi
    # 已跑过且结果完整就跳过（summary.json 存在且非空）
    # ⚠️ summary.json 直接在 $OUT 下，不在 $OUT/ctxfit/ —— 那是 ctx_fit_1b 那次
    # 的额外包装层（50 号把 --out 当最终目录）。2026-12-12 踩坑：按 ctxfit/ 找
    # → 明明 31 场景全跑完、tgt=19.922，却判「产物缺失」。
    if [ -s "$OUT/summary.json" ]; then
        echo "  ⏭️  step $S 已评过，跳过"
        continue
    fi
    echo "  🔍 step $S → $OUT"
    rm -rf "$OUT"
    mkdir -p "$OUT"
    # ⚠️ 不写 `model.to(dev).eval()`（50 号内部已处理；MVPModel 覆写 train() 不返回 self）
    if ! FINESPLAT_REPO="$FS_REPO" MVP_REPO="$MVP_REPO" \
        "$PY" "$MC/finesplat/50_eval_context_fit.py" \
        --ckpt "$CK" --config "$CONFIG" --data-root "$DATA_ROOT" \
        --scenes-file "$SCENES_FILE" --out "$OUT" --views "$VIEWS" \
        --finesplat-repo "$FS_REPO" --mvp-repo "$MVP_REPO" \
        > "$OUT/eval.log" 2>&1; then
        echo "     ❌ 失败，真因："
        grep -E "Error|Traceback|assert|FileNotFound|KeyError|not found" "$OUT/eval.log" \
            | grep -vE "^\s*$" | head -4
        FAIL=$((FAIL+1))
        continue
    fi
    # ⚠️ 判完成不能只看 rc：曾出现「文件存在即已完成」把 failed 当成功
    if [ ! -s "$OUT/summary.json" ]; then
        echo "     ❌ 无 summary.json（rc=0 但产物缺失）"
        FAIL=$((FAIL+1))
        continue
    fi
    TGT=$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['tgt_psnr_mean'])" \
          "$OUT/summary.json" 2>/dev/null || echo "NA")
    echo "     ✅ tgt_psnr=$TGT"
done

echo
echo "=== 汇总（ctx${VIEWS} 口径）==="
"$PY" - "$OUT_ROOT" <<'PYEOF'
import glob, json, os, sys
root = sys.argv[1]
rows = []
for d in sorted(glob.glob(os.path.join(root, "step*"))):
    sj = os.path.join(d, "summary.json")
    if not os.path.isfile(sj):
        continue
    try:
        j = json.load(open(sj, encoding="utf-8"))
    except Exception:
        continue
    if "tgt_psnr_mean" not in j:
        continue
    rows.append((int(os.path.basename(d).replace("step", "")), j["tgt_psnr_mean"],
                 j.get("ctx_psnr_mean"), j.get("tgt_gain_over_flat_db")))
rows.sort()
if not rows:
    print("  无有效结果")
    raise SystemExit(0)
print("  %-8s %10s %8s %10s %10s" % ("step", "tgt_psnr", "Δ5K", "ctx_psnr", "增益"))
prev = None
for sp, t, c, g in rows:
    d = "" if prev is None else "%+.4f" % (t - prev)
    print("  %-8d %10.4f %8s %10.4f %10.4f" % (sp, t, d, c or 0, g or 0))
    prev = t
best = max(rows, key=lambda r: r[1])
print()
print("  峰值: step %d = %.4f" % (best[0], best[1]))
print("  末档: step %d = %.4f" % (rows[-1][0], rows[-1][1]))
if rows[-1][1] < best[1]:
    print("  回落 %+.4f dB → 已过拟合饱和" % (rows[-1][1] - best[1]))
else:
    print("  末档仍高于峰值 → 未饱和")
# 分段效率
print()
print("  分段效率（每 5K 增益）：")
for lo, hi in ((5000, 30000), (30000, 60000), (60000, 120000)):
    a = [r for r in rows if r[0] == lo]
    b = [r for r in rows if r[0] == hi]
    if a and b and hi > lo:
        d = b[0][1] - a[0][1]
        print("    %6d→%-6d %+.4f dB  每 5K %+.4f"
              % (lo, hi, d, d / ((hi - lo) / 5000)))
PYEOF

# ⚠️ 硬门：零结果不能 rc=0（否则「全跳过」看起来像成功）
NRES=$(ls "$OUT_ROOT"/step*/summary.json 2>/dev/null | wc -l)
if [ "$NRES" = "0" ]; then
    echo "❌ 零结果：一档都没评成功（可能全被跳过或全失败）"
    exit 1
fi
echo "✅ 有效档位 $NRES 个"

echo
echo "💾 $OUT_ROOT"
echo "⚠️ 判读要写清：1-a 的 ckpt 是 228 键 / 224 行头（gpp16+SH0），"
echo "   与 1-b 的 229 键 / 92 行头（gpp4+SH1）结构不同；"
echo "   本曲线只用于判「1-a 是否饱和」，不能与 1-b 的数值直接相减。"
exit $((FAIL > 0 ? 1 : 0))
