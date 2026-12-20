#!/bin/bash
#SBATCH --job-name=e8_gate
#SBATCH --partition=uae-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/data/sata/00950754/stage1_e8/logs/gate_%j.out

# 61 号：E8 **起训前四道门**（CPU 作业，不占 GPU）。对应黄区 13 号门 + 方案 §2.4 / §7.1 G0：
#   门 1  起点权重：先 10b 离线转换 E3 C80K（gpp64 头 1472 行）→ gpp16 起点（368 行，官方均值池化），
#         再 01i 真构造模型核加载（同形状、无 [exp448-loadckpt] 形状不符打印、头逐位相同、全有限）
#         ⚠️ 2Xplat 打了 exp448-loadckpt 补丁后没有任何路径会做 64→16 转换，直接拿 E3 原文件会在构造期崩
#   门 2  运行 yaml：finesplat/13b 生成 + 01g 断言（--expect-res 768 --expect-gpp 16）+ opacity_bias +4.0 / scale_bias 锁定
#   门 3  2K 数据清单：行数、首 3 条 json 存在、首帧分辨率与推导 scale/视野
#   门 4  起点权重 sha256（可选，E8_SHA=1）
#
# 必填（sbatch --export=ALL,E8_INIT_CKPT=...,E8_DATA_LIST=...）：
#   E8_E3_CKPT     E3 C80K 原始权重（含 ema 键；黄区 20 号导出的瘦身 pt 或原始 ckpt_0000000000080000.pt）
#   E8_DATA_LIST   2K 版训练清单（每行一个 opencv_cameras.json 绝对路径，23c 产出）
# 可选：E8_REPO_2X / E8_PY / E8_TEST_LIST（给了就顺带查测试清单）
# 产物：$E8_BASE/init/e3c80k_gpp16.pt —— 62/63 号的 E8_INIT_CKPT 默认指向它
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E8_BASE:-/data/sata/00950754/stage1_e8}"
REPO_2X="${E8_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E8_PY:-/data/00950754/envs/twoxplat/bin/python}"
CFG_SRC="${E8_CFG_SRC:-$FS/configs/stage1/exp768_p8_gpp16_2xplat.yaml}"
API_KEYS="${E8_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
: "${E8_E3_CKPT:?❌ 请设置 E8_E3_CKPT（E3 C80K 原始权重路径）}"
: "${E8_DATA_LIST:?❌ 请设置 E8_DATA_LIST（2K 训练清单）}"
export E8_E3_CKPT E8_DATA_LIST
CONV="$BASE/init/e3c80k_gpp16.pt"
export E8_INIT_CKPT="$CONV"

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ GATE_FAIL: $*"; exit 1; }

mkdir -p "$BASE/logs"
echo "🚀 [61] E8 四道门 $(date -Is)  job=${SLURM_JOB_ID:-none}"
echo "  HEAD       : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  E3_CKPT    : $E8_E3_CKPT"
echo "  INIT(gpp16): $CONV"
echo "  DATA_LIST  : $E8_DATA_LIST"
echo "  CFG_SRC    : $CFG_SRC"
[ -f "$CFG_SRC" ] || die "缺实验 yaml $CFG_SRC"
[ -f "$E8_E3_CKPT" ] || die "缺 E3 权重 $E8_E3_CKPT"
[ "$(stat -c %s "$E8_E3_CKPT" 2>/dev/null || echo 0)" -gt 100000000 ] || die "E3 权重 <100MB，不是 E3 C80K"
[ -f "$E8_DATA_LIST" ] || die "缺数据清单 $E8_DATA_LIST"
[ -f "$FS/01i_check_gpp_conversion.py" ] || die "缺 01i"
[ -f "$FS/13b_build_run_yaml.py" ] || die "缺 13b"
[ -x "$PY2X" ] || die "缺 python $PY2X"
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓"

# api_keys.yaml：离线 wandb 的占位（官方只断言文件存在 + wandb 非 None）
if [ ! -f "$API_KEYS" ]; then
    mkdir -p "$(dirname "$API_KEYS")"
    printf 'wandb: offline-placeholder\n' > "$API_KEYS" || die "写不了 $API_KEYS"
    ok "已创建占位 api_keys.yaml"
fi

# ── 门 1a：10b 离线转换（已存在则复用；E8_FORCE_INIT=1 重转）──
echo
echo "## 门 1a：E3 C80K（gpp64）→ gpp16 起点权重（10b，官方均值池化）"
if [ -f "$CONV" ] && [ "${E8_FORCE_INIT:-0}" != "1" ]; then
    ok "已存在 $CONV（E8_FORCE_INIT=1 可重转）"
else
    mkdir -p "$BASE/init"
    "$PY2X" "$FS/10b_migrate_gpp64_to_gpp16.py" --repo "$REPO_2X" --src "$E8_E3_CKPT" \
        --out "$CONV" --gpp-new 16 --patch 8 --sh 1 --opacity-degree 0 --force \
        || die "10b 转换失败"
fi

# ── 门 1b + 门 2 共用一份运行 yaml：checkpoint_dir 指向本作业专属的空目录 ──
PROBE="$BASE/gate/ckpt_probe_${SLURM_JOB_ID:-manual}"
mkdir -p "$PROBE"
YAML_GATE="$BASE/gate/e8_gate_${SLURM_JOB_ID:-manual}.yaml"
echo
echo "## 门 2：运行 yaml + 01g 断言"
"$PY2X" "$FS/13b_build_run_yaml.py" \
    --src "$CFG_SRC" --dst "$YAML_GATE" \
    --data-list "$E8_DATA_LIST" --init-ckpt "$CONV" \
    --ckpt-dir "$PROBE" --api-keys "$API_KEYS" \
    --stop-steps 120000 --ckpt-every 2000 --batch 1 \
    --expect-opacity-bias 4.0 --expect-scale-bias -5.5137 \
    || die "运行 yaml 生成 / 01g 断言失败"

echo
echo "## 门 1b：gpp16 起点 → 模型加载核验（01i，CPU）"
export WANDB_MODE=offline
(cd "$REPO_2X" && "$PY2X" "$FS/01i_check_gpp_conversion.py" \
    --repo "$REPO_2X" --config "$YAML_GATE" --expect-opacity-bias 4.0 \
    --out "$BASE/gate/e8_01i_${SLURM_JOB_ID:-manual}.json") \
    || die "01i 未过 —— 形状 / 加载 / 有限性 / opacity_bias 任一不符"
ok "门 1 通过"
rmdir "$PROBE" 2>/dev/null || true

echo
echo "## 门 3：2K 数据清单"
"$PY2X" - "$E8_DATA_LIST" <<'PY' || die "数据清单检查失败"
import json, os, sys
lst = sys.argv[1]
lines = [l.strip() for l in open(lst, encoding="utf-8") if l.strip()]
print(f"  行数 = {len(lines)}")
if len(lines) < 1000:
    raise SystemExit("清单太少（<1000），疑似没覆盖 E3 的 train 场景集合")
if not lines[0].endswith(".json"):
    raise SystemExit(f"首行不是 .json 路径：{lines[0]}")
bad = [p for p in lines if not os.path.isfile(p)]
if bad:
    raise SystemExit(f"{len(bad)} 条 json 不存在，首条：{bad[0]}")
pre = {}
for p in lines[:50]:
    j = json.load(open(p))
    fr = j["frames"][0]
    key = (j.get("preresize", 0), fr["h"], fr["w"])
    pre[key] = pre.get(key, 0) + 1
print(f"  前 50 个场景的 (preresize, h, w) 分布：{pre}")
if len(pre) != 1:
    raise SystemExit(f"清单内分辨率/预缩档位不统一：{pre}")
(pz, h, w), _ = max(pre.items(), key=lambda kv: kv[1])
if pz:
    # 预缩产物（23 号 --preresize）：json 已是 loader 同款缩放+裁剪后的 768² 与内参
    if pz != 768 or (h, w) != (768, 768):
        raise SystemExit(f"预缩档位 {pz} / 尺寸 {w}×{h} 不是 768²")
    src = json.load(open(lines[0])).get("preresize_source", {})
    print(f"  ✅ 预缩 768² 产物（源 {src.get('images_dir')} scale={src.get('scale')}，"
          f"loader={src.get('loader_repo')}）；横向视野由 23 号按 loader 同款裁剪固定为 56%")
else:
    scale = max(768 / h, 768 / w)
    sw, sh_ = round(w * scale), round(h * scale)
    print(f"  → 原生 {w}×{h}：768 档 scale={scale:.4f} → {sw}×{sh_} → 中心裁 768²，横向视野 {768/sw:.1%}（E3 为 56%）")
    if max(h, w) < 1900:
        raise SystemExit(f"源分辨率 {w}×{h} 不是 2K —— 768 会是上采样（方案 §1.4），拒绝对 960P 跑 E8")
    if abs(768 / sw - 0.562) > 0.02:
        print("  ⚠️  横向视野与 E3（56%）偏差 >2 个百分点，核对 23b 的 --2k / scale")
print("  ✅ 门 3 通过")
PY
if [ -n "${E8_NATIVE_ROOT:-}" ] && [ -n "${E8_PRE_ROOT:-}" ]; then
    echo "  预缩 vs 原生 逐位对拍（23d，抽第 1 个场景 6 帧）…"
    FIRST_ID=$(basename "$(dirname "$(grep -m1 . "$E8_DATA_LIST")")")
    (cd "$REPO_2X" && "$PY2X" "$FS/23d_check_preresize_parity.py" --loader-repo "$REPO_2X" \
        --native-root "$E8_NATIVE_ROOT" --pre-root "$E8_PRE_ROOT" --scene "$FIRST_ID") \
        || die "23d 对拍未过 —— 预缩产物与训练 loader 口径不一致，E8 不能用"
fi
if [ -n "${E8_TEST_LIST:-}" ]; then
    n=$(grep -c . "$E8_TEST_LIST" 2>/dev/null || echo 0)
    [ "$n" -ge 20 ] && ok "测试清单 $E8_TEST_LIST（$n 行）" || warn "测试清单 $E8_TEST_LIST 只有 $n 行（期望 ≥20）"
fi

echo
echo "## 门 4：起点权重指纹"
if [ "${E8_SHA:-0}" = "1" ]; then
    sha256sum "$E8_E3_CKPT" "$CONV" | tee "$BASE/gate/init_ckpt_sha256.txt"
    ok "sha256 已记录"
else
    echo "  $(basename "$E8_E3_CKPT")  $(stat -c %s "$E8_E3_CKPT") 字节  mtime=$(stat -c %y "$E8_E3_CKPT" | cut -d. -f1)" \
        | tee "$BASE/gate/init_ckpt_stat.txt"
    echo "  （E8_SHA=1 可算全量 sha256；5 GB 约 1 分钟）"
fi

echo
echo "🎉 E8_GATE_DONE $(date -Is)"
echo "下一步：sbatch --export=ALL,E8_SMOKE_BATCH=1 canada_h100/62_e8_smoke_job.bash"
