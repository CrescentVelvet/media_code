#!/usr/bin/env bash
# 02 号：E6-2（分两段深度监督）**登录节点**准备 + 门，不占 GPU。原 canada_h100/70_e6_2_prepare.sh。
#
# 方案：finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md（v3：A 段几何 60K → B 段产品域外观 60K）。
# 做四件事，可反复跑：
#   ① 01 号：2Xplat 补丁幂等复核（含 E6 深度监督两个补丁）+ VGG19 归位 + env import 自检
#   ② 显式核对深度补丁标记（缺了 depth_mode=on 会静默回退 off）
#   ③ 用 13b 为 A / B 两段各生成一份门用 yaml → 触发 01g（配置断言 + 清单 depth_path 抽查）
#   ④ 清单契约抽查（CPU）：每份清单抽 20 个 json
# B 段起点由 05 号在 A 段跑完后解析。分辨率 / gpp / bias 断言由 _env.sh 的 E6_2_* 决定（默认 r0：768/gpp16）。
#
# 用法（登录节点，清单就绪后）：
#   E6_2_DATA_LIST_A=<A 段清单> E6_2_DATA_LIST_B=<B 段清单> bash dubai_h100/02_e6_2_prepare.sh
#   E6_2_SKIP_LISTS=1 bash dubai_h100/02_e6_2_prepare.sh     # 数据转换期间：只做 ①②
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
FS="$REPO_DIR/finesplat"
BASE="$E6_2_BASE"
REPO_2X="$E6_2_REPO_2X"
PY2X="$E6_2_PY"
CFG_SRC="$E6_2_CFG_SRC"
EXP_OP="$E6_2_EXPECT_OPACITY_BIAS"
EXP_SC="$E6_2_EXPECT_SCALE_BIAS"
API_KEYS="${E6_2_API_KEYS:-$REPO_2X/src/configs/api_keys.yaml}"
STEPS="${E6_2_STAGE_STEPS:-60000}"          # 每段步数 = horizon = stop
: "${E6_2_DATA_LIST_A:?❌ 请设置 E6_2_DATA_LIST_A（A 段清单，92 号多份合并产物）}"
: "${E6_2_DATA_LIST_B:?❌ 请设置 E6_2_DATA_LIST_B（B 段清单）}"
export E6_2_DATA_LIST_A E6_2_DATA_LIST_B
export HISI_B200_EXP448_REPO="$REPO_2X"

mkdir -p "$BASE/logs" "$BASE/gate"
echo "🚀 [02] E6-2 登录节点准备 $(date -Is)"
echo "  HEAD     : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  REPO_2X  : $REPO_2X"
echo "  E3_CKPT  : $E6_2_E3_CKPT"
echo "  LIST_A   : $E6_2_DATA_LIST_A"
echo "  LIST_B   : $E6_2_DATA_LIST_B"
echo "  CFG_SRC  : $CFG_SRC"
echo "  bias 断言: opacity $EXP_OP / scale $EXP_SC    每段步数 $STEPS"
[ -f "$CFG_SRC" ] || die "缺 $CFG_SRC"
[ -f "$E6_2_E3_CKPT" ] || die "缺起点权重 $E6_2_E3_CKPT"
[ "$(stat -c %s "$E6_2_E3_CKPT" 2>/dev/null || echo 0)" -gt 100000000 ] || die "起点权重 <100MB，不是完整 ckpt"
[ -f "$E6_2_DATA_LIST_A" ] || die "缺 A 段清单"
[ -f "$E6_2_DATA_LIST_B" ] || die "缺 B 段清单"

# ── ① 01 号（补丁 / VGG19 / env）──
bash "$SCRIPT_DIR/01_prepare_2xplat.sh" || die "01 号未过"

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

if [ "${E6_2_SKIP_LISTS:-0}" = "1" ]; then
    echo "⏭️  E6_2_SKIP_LISTS=1：跳过清单门（③ / ④），只做了补丁 / VGG / env 与深度标记核对"
    echo "🎉 02 号（部分）完成。清单就绪后去掉该变量重跑。"
    exit 0
fi

# ── ③ 两段门用 yaml + 01g ──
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

# ── ④ 清单契约抽查（CPU）：每份清单抽 20 个 json，核 scene_name / frames / 图片与深度文件可达、深度 npy 为单通道 2D ──
#    23g/23h 曾把 scene_name 写成 scene，加载器首样本即 KeyError；这类错误在门上拦最便宜。
#    口径与加载器一致（2026-12-24 修正）：DL3DV 的 file_path / depth_path 是相对 json 目录的路径；
#    深度 npy 允许与画面不同尺寸（G-Objaverse 存 256²，DL3DV 存裁剪前的 576×768），加载器按自身形状重采样。
for _lst in "$E6_2_DATA_LIST_A" "$E6_2_DATA_LIST_B"; do
    "$PY2X" - "$_lst" <<'PY' || die "清单契约抽查未过（$_lst）"
import json, os, sys, random
import numpy as np
lst = sys.argv[1]
list_dir = os.path.dirname(os.path.abspath(lst))
rows = [os.path.normpath(os.path.join(list_dir, l.strip())) if not os.path.isabs(l.strip()) else l.strip()
        for l in open(lst, encoding="utf-8") if l.strip()]
random.Random(777).shuffle(rows)
bad, n_depth = [], 0
for p in rows[:20]:
    try:
        d = json.load(open(p, encoding="utf-8"))
        assert "scene_name" in d and d["frames"], "缺 scene_name / frames"
        base = os.path.dirname(p)
        for fr in d["frames"][:3]:
            fp = fr["file_path"]
            fp = fp if os.path.isabs(fp) else os.path.join(base, fp)
            assert os.path.isfile(fp), f"图不存在 {fr['file_path']}"
            dp = fr.get("depth_path")
            if dp:
                n_depth += 1
                dp = dp if os.path.isabs(dp) else os.path.join(base, dp)
                a = np.load(dp, mmap_mode="r")
                assert a.ndim == 2, f"深度 npy 不是单通道 2D: {a.shape}"
                for n, m in zip(a.shape, (fr["h"], fr["w"])):
                    assert 1 / 8 <= n / m <= 8, f"深度 npy {a.shape} 与画面 ({fr['h']},{fr['w']}) 比例失衡"
    except Exception as e:
        bad.append((p, f"{type(e).__name__}: {e}"))
for p, e in bad[:5]:
    print(f"  ❌ {p}: {e}")
assert not bad, f"{len(bad)}/20 个 json 不合契约"
print(f"  ✅ {os.path.basename(lst)}：20 个 json 契约通过（含 {n_depth} 个深度 npy 核对）")
PY
done

echo
echo "🎉 02 号完成。下一步：03 号自检 → 04 号冒烟（A2 段）→ 05 号正式；或直接 07 号一键"
