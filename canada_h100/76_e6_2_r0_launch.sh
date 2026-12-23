#!/usr/bin/env bash
# 76 号：E6-2 **r0 一键开训**（登录节点直跑，2026-12-23）。G-Objaverse 转换完成后只需这一条：
#   ① 117 号补键（G-Objaverse / BlendedMVS 幂等）      ② 92 号出 A 段清单（四源配比，Hypersim 用 4 个分片清单）
#   ③ 70 号门（补丁标记 / 门用 yaml+01g / 清单契约抽查） ④ 72 号 A2 正式 60K（nohup 直跑，8 卡）
# 前置：权重已到位（sha256 已对拍）、75 号自检与 71 号冒烟已过（12-23 均已完成）。
# 用法：bash canada_h100/76_e6_2_r0_launch.sh          # 跑 ①②③ 后开训
#       E6_2_LAUNCH_DRY=1 bash canada_h100/76_e6_2_r0_launch.sh   # 只做 ①②③，不开训
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC="$(dirname "$SCRIPT_DIR")"; FS="$MC/finesplat"
export E6_2_BASE="${E6_2_BASE:-/data/sata/00950754/stage1_e6_2_r0}"
REPO_2X="${E6_2_REPO_2X:-/data/00950754/repos/2Xplat_e8}"
PY2X="${E6_2_PY:-/data/00950754/envs/twoxplat/bin/python}"
export E6_2_CFG_SRC="${E6_2_CFG_SRC:-$FS/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
export E6_2_E3_CKPT="${E6_2_E3_CKPT:-/data/00950754/model/exp448/e8_1_a1_50k/stage1_768b_p8g16_step_0050000.pt}"
export E6_2_EXPECT_OPACITY_BIAS=-2.0 E6_2_EXPECT_SCALE_BIAS=-6.9 E6_2_RES=768
DS=/data/sata/00950754/datasets
DL=/data/sata/00950754/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k.txt
mkdir -p "$E6_2_BASE/logs" "$E6_2_BASE/lists"
die() { echo "❌ LAUNCH_FAIL: $*"; exit 1; }
echo "🚀 [76] E6-2 r0 开训 $(date -Is)  HEAD=$(git -C "$MC" rev-parse --short HEAD)"
[ -f "$E6_2_E3_CKPT" ] || die "缺起点 ckpt $E6_2_E3_CKPT"
[ -f "$DL" ] || die "缺 DL3DV 768 清单 $DL"

# ① 补键（幂等）
for root in "$DS/gobjaverse_fs" "$DS/blendedmvs_fs"; do
    [ -d "$root" ] || die "缺 $root（G-Objaverse 未转完？）"
    extra=""; [ "$root" = "$DS/blendedmvs_fs" ] && extra="--random-view"
    "$PY2X" "$FS/117_fix_scene_json_keys.py" --root "$root" $extra | tail -n 2 || die "补键失败 $root"
done
pgrep -f 23h_prepare_gobjaverse >/dev/null && echo "  ⚠️ 23h 仍在运行：新增场景的 json 可能又是旧键，开训前需再跑一次 117 号" 

# ② A 段清单：Hypersim 25 / G-Objaverse 15 / BlendedMVS 10 / DL3DV 20（归一化 35.7/21.4/14.3/28.6）
A="$E6_2_BASE/lists/train_mix_e6_2A.txt"
args=(--part "dl3dv=$DL:0.20" --part "blendedmvs=$DS/blendedmvs_fs/lists/train.txt:0.10")
for p in 0 1 2 3; do args+=(--part "hs$p=$DS/hypersim_fs/part$p/lists/train.txt:0.0625"); done
gl=(); for g in "$DS"/gobjaverse_fs/group*; do [ -f "$g/lists/train.txt" ] && gl+=("$g/lists/train.txt"); done
[ "${#gl[@]}" -gt 0 ] || die "G-Objaverse 没有任何 group*/lists/train.txt"
share=$(awk -v n="${#gl[@]}" 'BEGIN{printf "%.5f", 0.15/n}')
for f in "${gl[@]}"; do args+=(--part "gobj_$(basename "$(dirname "$(dirname "$f")")")=$f:$share"); done
"$PY2X" "$FS/92_build_mix_list.py" "${args[@]}" --out "$A" --check 40 | tail -n 12 || die "92 号失败"
export E6_2_DATA_LIST_A="$A" E6_2_DATA_LIST_B="${E6_2_DATA_LIST_B:-$A}"   # r0 不跑 B，占位

# ③ 门
bash "$SCRIPT_DIR/70_e6_2_prepare.sh" || die "70 号门未过"

# ④ 正式（直跑）
if [ "${E6_2_LAUNCH_DRY:-0}" = "1" ]; then echo "⏭️  DRY：①②③ 完成，未开训"; exit 0; fi
export E6_2_STAGE=A2 E6_2_DIRECT=1
L="$E6_2_BASE/logs/formal_A2_direct_$(date +%Y%m%d_%H%M%S).log"
nohup bash "$SCRIPT_DIR/72_e6_2_formal_job.bash" > "$L" 2>&1 &
echo "🏋️ 72 号 A2 已启动（pid $!）→ $L"
echo "   看进度：tail -f $E6_2_BASE/formal_A2_8gpu_b1/formal_*.log；闸门 1：73 号 E6_2_STAGE=A2 E6_2_CKPTS=20000,40000,60000"
