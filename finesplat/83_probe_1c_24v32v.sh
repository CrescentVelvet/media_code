#!/usr/bin/env bash
# 83 号：探 1-c 加回 24v/32v 桶后的显存与步速（**服务器 8 卡**）。
#
# ## 为什么这是主线关键
# 主线目标：按官方配置 + 官方数据集重训，效果与官方一致。
# 官方 1-c（`FineSplat/src/configs/DL3DV/train/stage1/stage1.yaml:59-61`）是 **4 桶**：
#     num_views: [6, 12, 24, 32]   target_views: [6, 6, 6, 1]   batch: [4, 2, 1, 1]
# 我们的 1c.yaml 只有 **2 桶** `[6, 12]` / `[6, 6]` / `[4, 2]`。
# → **24 视角与 32 视角的训练完全缺失**，这是与官方最大的配方差异。
#
# 减桶是**已授权例外**（`STAGE1_REPRO_AUDIT.md:16`「因 OOM 可放弃 24v 和/或 32v 桶」），
# 当时依据是「grad-checkpoint 未生效 → DA3 fp32 全参数 → 68.4GB 必爆」。
# 但 `STAGE1_ALIGNMENT.md:833-853` 记录 **grad-checkpoint 补丁已于 2026-12-02 应用并验收**：
# 真实初始化 + 2 桶零 OOM，显存峰值 42.1/79.2 GiB（grad-ckpt 把 DA3 激活从 68.4G 压到可忽略）。
# ⇒ **24v/32v 是否仍 OOM 尚未在修复后重测**，本脚本就是测这个。
#
# ## 判据
#   24v / 32v 单桶各跑 N 步零 OOM → 减桶前提已失效，应重跑 4 桶 1-c
#   仍 OOM                              → 减桶成立，但需记录「与官方差 2 个桶」这个口径限定
#
# ## 用法
#   bash 83_probe_1c_24v32v.sh
#   STEPS=30 bash 83_probe_1c_24v32v.sh
set -o pipefail

STEPS="${STEPS:-20}"
REPO=/data/00950754/repos/2Xplat
MC=/data/00950754/code/media_code
SRC_YAML="${SRC_YAML:-/data/sata/00950754/stage1_formal/yaml/1c.yaml}"
PY="${PY:-/data/00950754/envs/twoxplat/bin/python}"
OUT_ROOT="${OUT_ROOT:-/data/sata/00950754/probe_1c_buckets}"
NPROC="${NPROC:-8}"
# 只跑某几个变体（逗号分隔）。默认四个全跑。
# 单跑某个用：ARMS=full bash 83_probe_1c_24v32v.sh
# （2026-12-12 曾误用不存在的 ARMS 变量，导致四变体全重跑、白等 30 分钟。）
ARMS="${ARMS:-baseline,b24,b32,full}"

[ -f "$SRC_YAML" ] || { echo "❌ 缺 $SRC_YAML"; exit 1; }
[ -x "$PY" ] || { echo "❌ 缺 python $PY"; exit 1; }
mkdir -p "$OUT_ROOT"

# 三个变体：baseline(6+12) / b24(单 24v) / b32(单 32v) / full(4 桶)
# 单桶变体用 num_views=[24] / target_views=[6] / batch=[1]，与官方该桶取值一致。
gen() {  # gen <tag> <num_views> <target_views> <batch>
    local tag=$1 nv=$2 tv=$3 bs=$4
    local y="$OUT_ROOT/1c_$tag.yaml"
    "$PY" - "$SRC_YAML" "$y" "$nv" "$tv" "$bs" "$STEPS" "$OUT_ROOT/ckpt_$tag" <<'PYEOF'
import re, sys
src, dst, nv, tv, bs, steps, ckdir = sys.argv[1:8]
s = open(src, encoding="utf-8").read()
s = re.sub(r'num_views: \[[^\]]*\]', 'num_views: %s' % nv, s)
s = re.sub(r'target_views: \[[^\]]*\]', 'target_views: %s' % tv, s)
s = re.sub(r'batch_size_per_gpu: \[[^\]]*\]', 'batch_size_per_gpu: %s' % bs, s)
# 🔴 res_dict 条数必须与桶数一致，否则 sampler 抽不到 24/32 桶
#    （`STAGE1_ALIGNMENT.md` 记过 `KeyError:1` 被重试吞掉）。
#    2026-12-12 实测踩坑：这一段写的是 `/n`（**反斜杠被 heredoc 吃掉**）而不是 `\n`，
#    所以替换**从未生效**——四个变体的 res_dict 全是继承来的 2 条，
#    而 full 有 4 个桶 → full 的 sampler 会抽不到 24/32 桶，结果不可信。
#    现在改用 lines 逐行重建，**不依赖正则里的换行转义**，并在生成后硬校验条数。
n = nv.count(",") + 1
lines = s.split("\n")
out, i = [], 0
while i < len(lines):
    if lines[i].rstrip().endswith("res_dict:"):
        out.append(lines[i])
        # 跳过原有的 res_dict 条目（形如 `    - [224, 224]`）
        j = i + 1
        while j < len(lines) and lines[j].strip().startswith("- ["):
            j += 1
        out.extend("    - [224, 224]" for _ in range(n))
        i = j
        continue
    out.append(lines[i])
    i += 1
s = "\n".join(out)
# 硬校验：res_dict 条数必须等于桶数
got = sum(1 for ln in s.split("\n") if ln.strip() == "- [224, 224]")
if got != n:
    sys.exit("❌ res_dict 条数 %d != 桶数 %d —— sampler 会抽不到桶，拒绝生成" % (got, n))
# 🔴 2026-12-12 踩坑：正则必须**行首锚定**（^\s*）。
#    早先写成 `checkpoint_every: \d+` 没锚定 → 匹配到 `grad_checkpoint_every: 1`
#    的后缀，把它改成 20 → 梯度检查点基本关闭 → **四个变体全部 OOM，探针结果全废**。
#    （1-c 正式训练用 grad_checkpoint_every=1 跑满 5000 步零 OOM，
#      而 baseline 变体只改 train_steps/checkpoint_every 却 OOM，就是这个 bug。）
s = re.sub(r'^(\s*)train_steps: \d+', r'\g<1>train_steps: %s' % steps, s, flags=re.M)
# ⚠️ 探针**不存 ckpt**：checkpoint_every 设成极大值。
# 2026-12-12 踩坑：baseline 跑满 20 步后保存 23.46GB ckpt，
# sata 盘 QoS 限流（进程 wchan=rq_qos_wait、Ds 不可中断）→ DDP 保存的 barrier
# 等不到其它 rank → 卡死 19 分钟且 kill -9 无效，还占着 GPU0 的 47GB
# 污染后续变体的 OOM 判定。探针只需显存/步速，**不需要 ckpt**。
s = re.sub(r'^(\s*)checkpoint_every: \d+', r'\g<1>checkpoint_every: 999999999',
           s, flags=re.M)
s = re.sub(r'^(\s*)checkpoint_dir: "[^"]*"',
           r'\g<1>checkpoint_dir: "%s"' % ckdir, s, flags=re.M)
# 硬门：grad_checkpoint_every 必须仍是 1，否则本探针无意义
m = re.search(r'^\s*grad_checkpoint_every: (\d+)', s, flags=re.M)
if not m or m.group(1) != "1":
    sys.exit("❌ grad_checkpoint_every 被改成了 %s（应为 1）——正则串台，拒绝生成"
             % (m.group(1) if m else "缺失"))
open(dst, "w", encoding="utf-8", newline="\n").write(s)
PYEOF
    echo "  $tag -> $y"
}

echo "🔧 生成变体 yaml（ARMS=$ARMS）"
_want() { echo ",$ARMS," | grep -q ",$1,"; }
_want baseline && gen baseline "[6, 12]"       "[6, 6]"    "[4, 2]"
_want b24      && gen b24      "[24]"          "[6]"       "[1]"
_want b32      && gen b32      "[32]"          "[1]"       "[1]"
_want full     && gen full     "[6, 12, 24, 32]" "[6, 6, 6, 1]" "[4, 2, 1, 1]"
# ⚠️ 硬门：ARMS 里的变体必须有 yaml，否则训练会读到旧 yaml 得出错误结论
for _t in $(echo "$ARMS" | tr ',' ' '); do
    [ -f "$OUT_ROOT/1c_$_t.yaml" ] || { echo "❌ 缺 1c_$_t.yaml"; exit 1; }
done

echo
echo "🔍 full 变体与官方逐项核对"
for k in num_views target_views batch_size_per_gpu; do
    printf "  %-20s 官方 " "$k"
    grep -oP "$k: \[[^\]]*\]" /data/00950754/repos/FineSplat/src/configs/DL3DV/train/stage1/stage1.yaml | head -1 | sed "s/$k: //"
    printf "  %-20s full " "$k"
    grep -oP "$k: \[[^\]]*\]" "$OUT_ROOT/1c_full.yaml" | head -1 | sed "s/$k: //"
done

cd "$REPO" || exit 1
FAIL=0
for TAG in $(echo "$ARMS" | tr ',' ' '); do
    Y="$OUT_ROOT/1c_$TAG.yaml"
    LOG="$OUT_ROOT/${TAG}_${STEPS}.log"
    echo
    echo "🚀 [$TAG] $NPROC 卡跑 $STEPS 步 → $LOG"
    rm -rf "$OUT_ROOT/ckpt_$TAG"
    # ⚠️ 必须走 torch.distributed.run：2Xplat 的 init_distributed 直接读 os.environ["RANK"]
    # （`src/utils/init_utils.py:81`），裸跑 python -m 会 KeyError: 'RANK'。
    # 启动方式与 1-c 正式作业一致（`canada_h100/40_stage1_1c_formal_job.bash:271-272`）。
    WANDB_MODE=offline OMP_NUM_THREADS=12 \
        timeout 1800 "$PY" -m torch.distributed.run --nproc_per_node "$NPROC" \
        --master_port 29811 -m src.commands.train --config "$Y" > "$LOG" 2>&1
    RC=$?
    OOM=$(grep -ciE "out of memory|CUDA error|device-side assert" "$LOG" 2>/dev/null || echo 0)
    NSTEP=$(tr "\n" " " < "$LOG" | grep -oE "Param update step: +[0-9]+" | tail -1)
    echo "  rc=$RC  OOM=$OOM  末步=[$NSTEP]"
    # ⚠️ 防御：确认该变体的 rank 全部退出再进下一个。
    # 上一轮正是残留 rank 占用 GPU0 47GB，让 b24/b32 的 OOM 判定失真。
    # ⚠️ 不能用 `pgrep -cf "1c_$TAG.yaml"`：它会**匹配到本脚本自己的命令行**
    #    （脚本参数里就含这个字符串），永远不为 0 → 误判「残留」而中止。
    #    2026-12-12 实测踩到：baseline 明明 rc=0/OOM=0/20 步跑完，却被判中止。
    #    改用「按 rank 进程名精确匹配」：python 进程 + 配置路径同时出现。
    for _i in 1 2 3 4 5 6; do
        LEFT=$(ps -eo pid,cmd --no-headers 2>/dev/null \
               | grep -E "python .*src\.commands\.train" \
               | grep -c "1c_$TAG.yaml" || true)
        [ "${LEFT:-0}" = "0" ] && break
        sleep 5
    done
    LEFT=$(ps -eo pid,cmd --no-headers 2>/dev/null \
           | grep -E "python .*src\.commands\.train" \
           | grep -c "1c_$TAG.yaml" || true)
    if [ "${LEFT:-0}" != "0" ]; then
        echo "  ⛔ $TAG 残留 $LEFT 个 rank 未退出，**中止**（会污染后续变体判定）"
        FAIL=$((FAIL+1))
        break
    fi
    echo "  ✅ rank 全部退出，可进下一个变体"
    if [ "$RC" -ne 0 ] || [ "$OOM" != "0" ]; then
        echo "  ❌ 失败/ OOM，真因："
        grep -E "out of memory|CUDA error|device-side assert|Error|Traceback" "$LOG" \
            | grep -vE "distributed|elastic|launcher|run\.py" | head -5
        FAIL=$((FAIL+1))
    else
        echo "  ✅ 跑通；显存峰值："
        grep -oE "peak[^0-9]{0,12}[0-9.]+ ?GiB|max mem[^0-9]{0,12}[0-9.]+" "$LOG" | tail -2
    fi
done

echo
echo "=== 汇总（$STEPS 步/变体，ARMS=$ARMS）==="
for TAG in $(echo "$ARMS" | tr ',' ' '); do
    LOG="$OUT_ROOT/${TAG}_${STEPS}.log"
    [ -f "$LOG" ] || continue
    RC=$(grep -ciE "out of memory" "$LOG" 2>/dev/null || echo 0)
    echo "  %-9s OOM=%s"  "$TAG" "$RC" 2>/dev/null || echo "  $TAG OOM=$RC"
done
echo
echo "💾 $OUT_ROOT"
echo "⚠️ 结论要写清：即使 24v/32v 跑通，也**不等于**官方 1-c 的 4 桶已被复现——"
echo "   还要确认 sampler 真的抽到了 24/32 桶（看日志的视角数分布，不是只看配置）。"
exit $((FAIL > 0 ? 1 : 0))
