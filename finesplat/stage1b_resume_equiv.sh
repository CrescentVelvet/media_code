#!/usr/bin/env bash
# stage1b_resume_equiv.sh —— 1-b 断点恢复等价性对照（2026-12-02 复审 P1-3 验收）
#
# 对照设计（单卡即可，分钟级）：
#   连续组 A：fresh checkpoint_dir，train_steps=40，checkpoint_every=10
#   中断组 B：B1 fresh dir train_steps=20；B2 经 stage1_resume_wrapper.sh 重启
#             （train_steps=40），从 B1 的 ckpt_20 恢复
#   判定（前 3 条为 pass/fail）：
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
PYBIN="$PYBIN" NPROC=1 bash "$WRAPPER" "$MVP_ROOT" train_stage3.py "$WORK/resume_B2.yaml" \
    > "$WORK/B2.log" 2>&1 || { echo "B2 wrapper failed"; tail -20 "$WORK/B2.log"; exit 1; }
tail -2 "$WORK/B2.log"

"$PYBIN" - "$WORK" <<'EOF'
import re, sys, pathlib, torch
work = pathlib.Path(sys.argv[1])
ok = True

def ckpt(dirn, step):
    return torch.load(work / dirn / f"ckpt_{step:016d}.pt", map_location="cpu")

a20, b20 = ckpt("ckpt_A", 20), ckpt("ckpt_B", 20)
for key in ("fwdbwd_pass_step", "param_update_step"):
    same = a20[key] == b20[key]
    print(f"{'✅' if same else '❌'} ckpt_20 {key}: A={a20[key]} B={b20[key]}")
    ok &= same
for name in ("model", "ema", "optimizer"):
    sa, sb = a20[name], b20[name]
    if set(sa.keys()) != set(sb.keys()):
        print(f"❌ ckpt_20 {name}: key 集合不同"); ok = False; continue
    worst = max(((sa[k].float() - sb[k].float()).abs().max().item(), k) for k in sa)
    good = worst[0] <= 2e-4
    print(f"{'✅' if good else '❌'} ckpt_20 {name}: {len(sa)} 张量, max|diff|={worst[0]:.3e} ({worst[1]})")
    ok &= good

logA = (work / "A.log").read_text(encoding="utf-8", errors="replace")
logB = (work / "B2.log").read_text(encoding="utf-8", errors="replace")
for pat, desc in [(r"Resumed optimizer and lr_scheduler", "optimizer/scheduler 恢复"),
                  (r"Resumed EMA", "EMA 恢复")]:
    hit = re.search(pat, logB) is not None
    print(f"{'✅' if hit else '❌'} B2 日志含 {desc}")
    ok &= hit

steps_b = [int(m) for m in re.findall(r"Forwad step:\s+(\d+)", logB)]
first = steps_b[0] if steps_b else None
good = first is not None and first > 20
print(f"{'✅' if good else '❌'} B2 首个打印步号={first}（应 >20）")
ok &= good

def lr_at(log, step):
    m = re.search(rf"Forwad step:\s+{step}\s.*?\| LR: ([0-9.e-]+)", log)
    return float(m.group(1)) if m else None
la, lb = lr_at(logA, 21), lr_at(logB, 21)
good = la is not None and lb is not None and abs(la - lb) < 1e-12
print(f"{'✅' if good else '❌'} step21 LR: A={la} B={lb}（scheduler 状态恢复）")
ok &= good

good = "EXIT=0" in logB and (steps_b and max(steps_b) == 40)
print(f"{'✅' if good else '❌'} B2 训练到 step40 且退出码 0")
ok &= good

# 信息展示：ckpt_40 数值差（采样进度不恢复导致的发散，非判定项）
try:
    a40, b40 = ckpt("ckpt_A", 40), ckpt("ckpt_B", 40)
    d = max((a40["model"][k].float() - b40["model"][k].float()).abs().max().item() for k in a40["model"])
    print(f"ℹ️  ckpt_40 model max|diff|={d:.3e}（采样序列不同属预期，非判定）")
except Exception as e:
    print(f"ℹ️  ckpt_40 比对跳过: {e}")

print("== 断点恢复等价性: 通过 ==" if ok else "== 断点恢复等价性: 失败 ==")
sys.exit(0 if ok else 1)
EOF
