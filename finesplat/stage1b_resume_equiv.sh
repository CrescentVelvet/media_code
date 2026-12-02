#!/usr/bin/env bash
# stage1b_resume_equiv.sh —— 1-b 断点恢复等价性对照（2026-12-02 复审 P1-3 验收）
#
# 对照设计（单卡即可，分钟级）：
#   连续组 A：fresh checkpoint_dir，train_steps=40，checkpoint_every=10
#   中断组 B：B1 fresh dir train_steps=20；B2 经 stage1_resume_wrapper.sh 重启
#             （train_steps=40），从 B1 的 ckpt_20 恢复
#   判定（前 3 条为 pass/fail，逻辑在 compare_resume_ckpts.py）：
#     1. A 的 ckpt_20 与 B1 的 ckpt_20 完全一致（同种子同数据，断点前无发散，容差 2e-4）；
#     2. B2 日志含 "Resumed optimizer and lr_scheduler" 与 "Resumed EMA"，且首个
#        打印步号 > 20（步数已恢复）、LR 与 A 同步一致（scheduler 已恢复）；
#     3. B2 正常训练到 step 40 并以退出码 0 结束（终止条件修复）。
#   已知上游行为（记录非判定）：DynamicBatched sampler 按 epoch 重置 rng，采样进度
#   不恢复，断点后续训的数据序列与连续组不同，权重轨迹必然数值发散——ckpt_40 的
#   逐键比对只做信息展示，不作判定。
#
# 用法（先激活 mvp env、在有 GPU 的节点）：
#   PYBIN=/data/00950754/envs/mvp/bin/python bash stage1b_resume_equiv.sh \
#       /data/00950754/repos/MVP <基准config.yaml> <工作目录>
set -eo pipefail

MVP_ROOT="${1:?用法: stage1b_resume_equiv.sh <MVP_ROOT> <base_config.yaml> <workdir>}"
BASE_CFG="${2:?缺 base_config.yaml}"
WORK="${3:?缺工作目录}"
PYBIN="${PYBIN:-python}"
MEDIA_CODE_FS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WRAPPER="$MEDIA_CODE_FS/stage1_resume_wrapper.sh"

mkdir -p "$WORK"
cd "$MVP_ROOT"

# ---- 再审 W1：恢复**瞬间** EMA 直接探针（不依赖本次训练，秒级）----
# 旧判据 lag(EMA,model)>1e-6 无判别力（覆盖后继续训练会重新落后），改为直接
# 调用真实 auto_resume_job，用人造 model=3.0/EMA=1.0 的 ckpt 逐张量核对；
# 再以 --simulate-bug 重现无条件 decay=0，证明判据能检出错误版本。
echo "===== EMA 恢复瞬间探针 $(date -Is) ====="
"$PYBIN" "$MEDIA_CODE_FS/verify_ema_restore_instant.py" --repo "$MVP_ROOT" \
    --flavor mvp --out "$WORK/restore_probe.json" \
    || echo "⚠️ restore_probe 未通过（判定段会失败，见下）"
"$PYBIN" "$MEDIA_CODE_FS/verify_ema_restore_instant.py" --repo "$MVP_ROOT" \
    --flavor mvp --simulate-bug --out "$WORK/restore_probe_bug.json" \
    || echo "⚠️ restore_probe_bug 未检出错误版本（判定段会失败）"

"$PYBIN" - "$BASE_CFG" "$WORK" <<'EOF'
import sys, pathlib, yaml
base = pathlib.Path(sys.argv[1]); work = pathlib.Path(sys.argv[2])
cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
t = cfg["training"]
t["resume_ckpt"] = ""           # 自包含对照：随机初始化即可验证恢复机制
t["reset_training_state"] = False
t["checkpoint_every"] = 10

t["train_steps"] = 40; t["checkpoint_dir"] = str(work / "ckpt_A")
(work / "resume_A.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
t["train_steps"] = 20; t["checkpoint_dir"] = str(work / "ckpt_B")
(work / "resume_B1.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
t["train_steps"] = 40
(work / "resume_B2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
print("yaml A/B1/B2 ->", work)
EOF

run_train() {  # $1=tag $2=yaml
    echo "===== $1 $(date -Is) ====="
    WANDB_MODE=offline OMP_NUM_THREADS=8 \
        timeout --signal=TERM 1500 \
        "$PYBIN" -m torch.distributed.run --nproc_per_node 1 --standalone \
        train_stage3.py --config "$2" > "$WORK/$1.log" 2>&1
    echo "EXIT=$?" >> "$WORK/$1.log"
    tail -2 "$WORK/$1.log"
}

run_train A   "$WORK/resume_A.yaml"
run_train B1  "$WORK/resume_B1.yaml"
echo "===== B2 via resume wrapper $(date -Is) ====="
# 再审 P1-4：wrapper（exec torchrun）的真实退出码必须落盘 B2.exit 供判定，
# 且不能依赖 set -e 的即时退出——先捕获 rc、写文件，再决定继续或失败。
set +e
PYBIN="$PYBIN" NPROC=1 bash "$WRAPPER" "$MVP_ROOT" train_stage3.py "$WORK/resume_B2.yaml" \
    > "$WORK/B2.log" 2>&1
B2_RC=$?
set -e
echo "$B2_RC" > "$WORK/B2.exit"
grep -E "RESUME from step|FRESH init|REFUSE" "$WORK/B2.log" > "$WORK/B2.resume_mode.txt" 2>/dev/null || true
echo "B2 wrapper rc=$B2_RC (written to B2.exit)"
[ "$B2_RC" = "0" ] || tail -20 "$WORK/B2.log"
tail -2 "$WORK/B2.log"

# 判定段独立成 compare_resume_ckpts.py：
# heredoc 经 SSH 多层转义易坏成 SyntaxError，独立脚本可对已有 ckpt 直接重跑判定。
"$PYBIN" "$MEDIA_CODE_FS/compare_resume_ckpts.py" "$WORK"
