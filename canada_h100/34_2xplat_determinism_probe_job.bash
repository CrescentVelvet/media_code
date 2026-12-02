#!/bin/bash
#SBATCH --job-name=s1_2xp_det
#SBATCH --partition=h100a011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:8
#SBATCH --mem=600G
#SBATCH --time=00:40:00
#SBATCH --output=/data/00950754/output/stage1_2xp_det/logs/sbatch_%j.out

# 34 号：8 卡 DDP 数值确定性对照（回答 33 号留下的疑问）
#
# 33 号实测：A（连续）与 B1（同样 epoch0、seed777、同配置）在 **step 2** 就出现
# 1e-5 级 loss 差，到 step100 放大到 4e-3。这直接动摇「断点前 A 与 B1 必须逐张量
# 一致」这条判据——单卡能对拍（29 号 16/16），8 卡对不上。
#
# 本作业只回答一个问题：**同样的 8 卡配置连跑两次，ckpt 是否逐张量一致？**
#   D1: 跑 20 步 → ckpt_20
#   D2: 再跑 20 步（同一配置，不同 checkpoint_dir）→ ckpt_20
#   - 若 D1==D2：8 卡可复现 → 33 号的分叉说明恢复路径真有问题，需深挖；
#   - 若 D1!=D2：8 卡本身不可复现（NCCL 归约顺序 / bf16），则「逐张量对拍」
#     在 8 卡下不成立，判据必须改成「同分布容差」或改单卡验证恢复语义。
# 这就是给判据本身做可判性检验，避免把不可复现当恢复失败。
set -o pipefail
BASE=/data/00950754/output/stage1_2xp_det
WORK=$BASE/work
mkdir -p "$WORK/dmon" "$BASE/yaml"
STEPS=20
TWOX=/data/00950754/envs/twoxplat/bin
PYGEN=/data/00950754/envs/finesplat/bin/python

for d in ckpt_D1 ckpt_D2; do
    rm -f "$WORK/$d"/ckpt_*.pt
done

"$PYGEN" - <<'PYEOF'
import re, pathlib

BASE = "/data/00950754/output/stage1_2xp_det"
SRC = "/data/00950754/code/media_code/finesplat/configs/stage1/stage1.server.yaml"
MVP_CKPT = "/data/00950754/output/stage1_8card/ckpt_1b/ckpt_0000000000000200.pt"


def setk(txt, key, val):
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).+$", lambda m: m.group(1) + str(val), txt)
    assert n == 1, f"{key} 期望 1 处，实际 {n}"
    return new


def ensure_key(txt, key, val, after="  checkpoint_every:"):
    if re.search(rf"(?m)^\s*{key}:", txt):
        return setk(txt, key, val)
    new, n = re.subn(rf"(?m)^({after}.*)$",
                     lambda m: m.group(1) + f"\n  {key}: {val}", txt, count=1)
    assert n == 1, f"{key} 插入点未找到"
    return new


def build(dst, ckdir):
    txt = pathlib.Path(SRC).read_text(encoding="utf-8")
    txt, n = re.subn(r"(?m)^(\s*train_steps:[^\n]*)$",
                     lambda m: m.group(1) + "\n  stop_steps: 20", txt, count=1)
    assert n == 1
    txt = setk(txt, "checkpoint_dir", ckdir)
    txt = setk(txt, "checkpoint_every", 20)
    txt = setk(txt, "mvp_weights_path", f'"{MVP_CKPT}"')
    txt = ensure_key(txt, "reset_training_state", "true")
    txt = setk(txt, "num_views", "[6, 12]")
    txt = setk(txt, "target_views", "[6, 6]")
    txt = setk(txt, "batch_size_per_gpu", "[4, 2]")
    txt, n = re.subn(r"(?ms)^(\s*res_dict:\n)(?:\s*- \[[^\]]*\]\n)+",
                     r"\1    - [224, 224]\n    - [224, 224]\n", txt)
    assert n == 1
    pathlib.Path(dst).write_text(txt, encoding="utf-8")
    print("yaml ->", dst)


build(f"{BASE}/yaml/D1.yaml", f"{BASE}/work/ckpt_D1")
build(f"{BASE}/yaml/D2.yaml", f"{BASE}/work/ckpt_D2")
PYEOF

# 前置门：yaml 必须真的生成（heredoc 里的 python 出错时 rc 会被 $? 后面的命令吃掉，
# 曾导致两次作业都白跑在 FileNotFoundError 上——先断言文件存在再往下走）
for t in D1 D2; do
    [ -f "$BASE/yaml/$t.yaml" ] || { echo "❌ 缺 $BASE/yaml/$t.yaml（生成段失败）"; exit 1; }
done
echo "yaml OK: $(ls "$BASE/yaml"/*.yaml | wc -l) 份"

source /data/conda/etc/profile.d/conda.sh
conda activate /data/00950754/envs/twoxplat
cd /data/00950754/repos/2Xplat

run_det() {  # $1=tag
    local tag=$1
    echo ""
    echo "===== RUN $tag (8卡, 20步) $(date -Is) ====="
    nvidia-smi dmon -s um -d 2 -f "$WORK/dmon/$tag.csv" & local dm=$!
    env WANDB_MODE=offline OMP_NUM_THREADS=12 \
        "$TWOX/torchrun" --nproc_per_node 8 --master_port $((29000 + RANDOM % 900)) \
        -m src.commands.train --config "$BASE/yaml/$tag.yaml" > "$WORK/$tag.log" 2>&1
    local rc=$?
    kill "$dm" 2>/dev/null || true
    echo "$tag rc=$rc"
    return $rc
}

run_det D1; RC1=$?
run_det D2; RC2=$?
conda deactivate

echo ""
echo "===== 逐张量比较 D1 vs D2 ====="
"$TWOX/python" - "$WORK" <<'PYEOF'
import sys, pathlib, torch
W = pathlib.Path(sys.argv[1])
a = torch.load(W / "ckpt_D1" / f"ckpt_{20:016d}.pt", map_location="cpu")
b = torch.load(W / "ckpt_D2" / f"ckpt_{20:016d}.pt", map_location="cpu")
for name in ("model", "ema"):
    sa, sb = a[name], b[name]
    worst, wk = 0.0, ""
    for k in sa:
        d = (sa[k].float() - sb[k].float()).abs().max().item()
        if d > worst:
            worst, wk = d, k
    print(f"{name}: {len(sa)} 张量 max|diff|={worst:.3e} ({wk})")
print("步号:", a.get("fwdbwd_pass_step"), b.get("fwdbwd_pass_step"))
print("VERDICT:", "REPRODUCIBLE（8卡逐张量一致）" if worst == 0.0 else "NOT_DETERMINISTIC（同一配置两次跑出不同结果）")
PYEOF

echo ""
echo "D1_RC=$RC1 D2_RC=$RC2 $(date -Is)"
