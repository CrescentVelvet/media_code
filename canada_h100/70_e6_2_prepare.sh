#!/usr/bin/env bash
# 70 号：E6-2（分两段深度监督，448²/p8/gpp64）**登录节点**准备 + 门，不占 GPU。
#
# 方案：finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md（v3：A 段几何 60K → B 段产品域外观 60K）。
# 做四件事，可反复跑：
#   ① 复用 60 号：2Xplat 补丁幂等复核（含 E6 深度监督两个补丁）+ VGG19 归位 + env import 自检
#   ② 显式核对两个深度补丁标记（60 号清单里有，这里再钉一次：缺了 depth_mode=on 会静默回退 off）
#   ③ 用 13b 为 A / B 两段各生成一份门用 yaml → 触发 01g（配置断言 + 清单 depth_path 抽查）
#   ④ 核对起点权重：A 段 = E3 C80K（gpp64，无需 10b 转换）；B 段起点由 72 号在 A 段跑完后解析
#
# 用法（登录节点）：
#   E6_2_E3_CKPT=/data/sata/00950754/model/exp448/e3_c80k/<E3 C80K 文件> \
#   E6_2_DATA_LIST_A=<A 段清单> E6_2_DATA_LIST_B=<B 段清单> \
#   bash canada_h100/70_e6_2_prepare.sh
#
# 2Xplat 仓默认复用 /data/00950754/repos/2Xplat_e8（60 号已把 8 个补丁全部打上；gpp 由 yaml 决定，
# 448/gpp64 与 768/gpp16 共用同一份代码）。⚠️ E8 正式作业在跑时不要改这个仓的文件。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"
FS="$MC/finesplat"
BASE="${E6_2_BASE:-/data/sata/00950754/stage1_e6_2}"
REPO_2X="${E6_2_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E6_2_PY:-/data/00950754/envs/twoxplat/bin/python}"
CFG_SRC="${E6_2_CFG_SRC:-$FS/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml}"
# bias 断言必须与起点 ckpt 谱系一致（E8 文档 §12）：r0 从 E8-1-A1 续训时按其训练值设置
EXP_OP="${E6_2_EXPECT_OPACITY_BIAS:-4.0}"
EXP_SC="${E6_2_EXPECT_SCALE_BIAS:--6.9}"
API_KEYS="${E6_2_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
STEPS="${E6_2_STAGE_STEPS:-60000}"          # 每段步数 = horizon = stop
: "${E6_2_E3_CKPT:?❌ 请设置 E6_2_E3_CKPT（起点权重；r0 为 E8-1-A1 768/gpp16 ckpt）}"
: "${E6_2_DATA_LIST_A:?❌ 请设置 E6_2_DATA_LIST_A（A 段清单，92 号多份合并产物）}"
: "${E6_2_DATA_LIST_B:?❌ 请设置 E6_2_DATA_LIST_B（B 段清单）}"
export E6_2_E3_CKPT E6_2_DATA_LIST_A E6_2_DATA_LIST_B
export HISI_B200_EXP448_REPO="$REPO_2X"

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ PREPARE_FAIL: $*"; exit 1; }

mkdir -p "$BASE/logs" "$BASE/gate"
echo "🚀 [70] E6-2 登录节点准备 $(date -Is)"
echo "  HEAD     : $(git -C "$MC" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  REPO_2X  : $REPO_2X"
echo "  E3_CKPT  : $E6_2_E3_CKPT"
echo "  LIST_A   : $E6_2_DATA_LIST_A"
echo "  LIST_B   : $E6_2_DATA_LIST_B"
echo "  CFG_SRC  : $CFG_SRC"
echo "  每段步数 : $STEPS（horizon = stop）"
[ -f "$CFG_SRC" ] || die "缺 $CFG_SRC"
[ -f "$E6_2_E3_CKPT" ] || die "缺 E3 权重 $E6_2_E3_CKPT"
[ "$(stat -c %s "$E6_2_E3_CKPT" 2>/dev/null || echo 0)" -gt 100000000 ] || die "E3 权重 <100MB，不是 E3 C80K"
[ -f "$E6_2_DATA_LIST_A" ] || die "缺 A 段清单"
[ -f "$E6_2_DATA_LIST_B" ] || die "缺 B 段清单"

# ── ① 60 号（补丁 / VGG19 / env）──
E8_REPO_2X="$REPO_2X" E8_PY="$PY2X" bash "$SCRIPT_DIR/60_e8_prepare.sh" || die "60 号未过"

# ── ② 深度补丁标记 ──
for _pair in \
    "src/datasets/dynamic_dataset.py|[exp448-depth] E6 深度监督：仅 data.depth_mode=on|深度加载" \
    "src/datasets/dynamic_dataset.py|[exp448-depth-erosion2] E6 §3.2 第 4 条修订|单侧腐蚀" \
    "src/datasets/dynamic_dataset.py|[exp448-random-view] E6-2 §1.4 ⑤|无序视角采样（BlendedMVS）" \
    "src/commands/train.py|[exp448-depth] E6 深度监督三键透传|三键透传"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _what="${_rest#*|}"
    grep -qF -- "$_m" "$REPO_2X/$_f" || die "2Xplat 仓缺 $_what 标记（$_f: $_m）—— depth_mode=on 会静默回退 off"
done
ok "深度补丁标记齐全（加载 / 单侧腐蚀 / 三键透传）"
[ -f "$FS/12d_register_depth_supervision_model.py" ] || die "缺 12d 注册器"
[ -f "$FS/13_exp448_train.py" ] || die "缺 13_exp448_train.py"

# ── ③ 两段门用 yaml + 01g（E6_2_SKIP_LISTS=1 时跳过 ③/③b：数据转换期间先跑 ①②）──
if [ "${E6_2_SKIP_LISTS:-0}" = "1" ]; then
    echo "⏭️  E6_2_SKIP_LISTS=1：跳过清单门（③ / ③b），只做了补丁 / VGG / env 与深度标记核对"
    echo "🎉 70 号（部分）完成。清单就绪后去掉该变量重跑。"
    exit 0
fi
CLASS="src.commands.exp448_entry.DepthSupervisedTwoExpert"
gen() {  # gen <stage> <list> <lr> <warmup>
    local st="$1" list="$2" lr="$3" warm="$4"
    local dst="$BASE/gate/e6_2${st}_gate.yaml"
    rm -rf "$BASE/gate/ckpt_${st}"
    "$PY2X" "$FS/13b_build_run_yaml.py" \
        --src "$CFG_SRC" --dst "$dst" \
        --data-list "$list" --init-ckpt "$E6_2_E3_CKPT" \
        --ckpt-dir "$BASE/gate/ckpt_${st}" --api-keys "$API_KEYS" \
        --stop-steps "$STEPS" --ckpt-every 2000 --batch 1 --resume 0 \
        --lr "$lr" --warmup "$warm" --train-steps "$STEPS" --depth-w 1000 \
 --class-name "$CLASS" --expect-opacity-bias "$EXP_OP" --expect-scale-bias "$EXP_SC" \
        || die "13b / 01g 未过（段 $st）"
    ok "段 $st 门用 yaml + 01g：$dst"
}
gen A "$E6_2_DATA_LIST_A" 1e-5 2000
gen B "$E6_2_DATA_LIST_B" 5e-6 1000

# ── ③b 清单契约抽查（CPU）：每份清单抽 20 个 json，核 scene_name / frames / depth_path 与 npy 尺寸 ──
#    背景：23g/23h 曾把 scene_name 写成 scene，加载器首样本即 KeyError；这类错误在门上拦最便宜。
for _lst in "$E6_2_DATA_LIST_A" "$E6_2_DATA_LIST_B"; do
    "$PY2X" - "$_lst" <<'PY' || die "清单契约抽查未过（$_lst）"
import json, os, sys, random
import numpy as np
lst = sys.argv[1]
rows = [l.strip() for l in open(lst, encoding="utf-8") if l.strip()]
random.Random(777).shuffle(rows)
bad, n_depth = [], 0
for p in rows[:20]:
    try:
        d = json.load(open(p, encoding="utf-8"))
        assert "scene_name" in d and d["frames"], "缺 scene_name / frames"
        for fr in d["frames"][:3]:
            assert os.path.isfile(fr["file_path"]), f"图不存在 {fr['file_path']}"
            dp = fr.get("depth_path")
            if dp:
                n_depth += 1
                a = np.load(dp, mmap_mode="r")
                assert a.shape == (fr["h"], fr["w"]), f"npy {a.shape} != ({fr['h']},{fr['w']})"
    except Exception as e:
        bad.append((p, f"{type(e).__name__}: {e}"))
for p, e in bad[:5]:
    print(f"  ❌ {p}: {e}")
assert not bad, f"{len(bad)}/20 个 json 不合契约"
print(f"  ✅ {os.path.basename(lst)}：20 个 json 契约通过（含 {n_depth} 个深度 npy 尺寸核对）")
PY
done

echo
echo "🎉 70 号完成。下一步："
echo "   sbatch --export=ALL,E6_2_STAGE=A,E6_2_DATA_LIST_A=...,E6_2_DATA_LIST_B=...,E6_2_E3_CKPT=... canada_h100/71_e6_2_smoke_job.bash"
