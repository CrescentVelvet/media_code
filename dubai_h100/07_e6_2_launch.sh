#!/usr/bin/env bash
# 07 号：E6-2 **r0 一键开训**（登录节点）。原 canada_h100/76_e6_2_r0_launch.sh。
#   ① finesplat/117 补键（G-Objaverse / BlendedMVS，幂等）
#   ② finesplat/92 出 A 段清单（四源配比：Hypersim 25 / G-Objaverse 15 / BlendedMVS 10 / DL3DV 20）
#   ③ 02 号门（补丁标记 / 门用 yaml + 01g / 清单契约抽查）
#   ④ 05 号 A2 正式 60K：默认 sbatch（8 卡）；E6_2_DIRECT=1 时登录节点直跑（需 nvidia-smi 可用）
# 前置：03 号自检与 04 号冒烟已过（05 号会核对冒烟状态）。
# 用法：bash dubai_h100/07_e6_2_launch.sh                 # 跑 ①②③ 后提交 ⑤
#       E6_2_LAUNCH_DRY=1 bash dubai_h100/07_e6_2_launch.sh   # 只做 ①②③，不开训
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
export DUBAI_MC="$REPO_DIR" DUBAI_DIR="$SCRIPT_DIR"   # 作业脚本在 spool 里靠这两个变量找回购和本目录
FS="$REPO_DIR/finesplat"
DS="$DATASETS_DIR"
DL="$DL3DV_768_TRAIN_2K"
mkdir -p "$E6_2_BASE/logs" "$E6_2_BASE/lists"
echo "🚀 [07] E6-2 r0 开训 $(date -Is)  HEAD=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo na)"
[ -f "$E6_2_E3_CKPT" ] || die "缺起点 ckpt $E6_2_E3_CKPT"
[ -f "$DL" ] || die "缺 DL3DV 768 清单 $DL"

# ① 补键（幂等）
for root in "$DS/gobjaverse_fs" "$DS/blendedmvs_fs"; do
    [ -d "$root" ] || die "缺 $root（G-Objaverse 未转完？）"
    extra=""; [ "$root" = "$DS/blendedmvs_fs" ] && extra="--random-view"
    "$E6_2_PY" "$FS/117_fix_scene_json_keys.py" --root "$root" $extra | tail -n 2 || die "补键失败 $root"
done
pgrep -f 23h_prepare_gobjaverse >/dev/null && echo "  ⚠️ 23h 仍在运行：新增场景的 json 可能又是旧键，开训前需再跑一次 117 号"

# ② A 段清单：Hypersim 25 / G-Objaverse 15 / BlendedMVS 10 / DL3DV 20
A="$E6_2_BASE/lists/train_mix_e6_2A.txt"
args=(--part "dl3dv=$DL:0.20" --part "blendedmvs=$DS/blendedmvs_fs/lists/train.txt:0.10")
for p in 0 1 2 3; do args+=(--part "hs$p=$DS/hypersim_fs/part$p/lists/train.txt:0.0625"); done
gl=(); for g in "$DS"/gobjaverse_fs/group*; do [ -f "$g/lists/train.txt" ] && gl+=("$g/lists/train.txt"); done
[ "${#gl[@]}" -gt 0 ] || die "G-Objaverse 没有任何 group*/lists/train.txt"
share=$(awk -v n="${#gl[@]}" 'BEGIN{printf "%.5f", 0.15/n}')
for f in "${gl[@]}"; do args+=(--part "gobj_$(basename "$(dirname "$(dirname "$f")")")=$f:$share"); done
"$E6_2_PY" "$FS/92_build_mix_list.py" "${args[@]}" --out "$A" --check 40 | tail -n 12 || die "92 号失败"
export E6_2_DATA_LIST_A="$A" E6_2_DATA_LIST_B="${E6_2_DATA_LIST_B:-$A}"   # r0 不跑 B，占位

# ③ 门
bash "$SCRIPT_DIR/02_e6_2_prepare.sh" || die "02 号门未过"

# ④ 正式
if [ "${E6_2_LAUNCH_DRY:-0}" = "1" ]; then echo "⏭️  DRY：①②③ 完成，未开训"; exit 0; fi
export E6_2_STAGE=A2
if [ "${E6_2_DIRECT:-0}" = "1" ]; then
    # 直跑：bash 边读边执行，先把 05 及其依赖 cp 成快照再 nohup（AGENTS §3）
    nvidia-smi -L >/dev/null 2>&1 || die "登录节点 nvidia-smi 不可用，不能用 E6_2_DIRECT=1；去掉它走 sbatch"
    SNAP="$E6_2_BASE/snapshot_$(date +%Y%m%d_%H%M%S)"
    snapshot_scripts "$SNAP" "$SCRIPT_DIR/_env.sh" "$SCRIPT_DIR/01_prepare_2xplat.sh" "$SCRIPT_DIR/05_e6_2_formal_job.bash" || die "快照失败"
    L="$E6_2_BASE/logs/formal_A2_direct_$(date +%Y%m%d_%H%M%S).log"
    nohup env E6_2_DIRECT=1 DUBAI_MC="$REPO_DIR" bash "$SNAP/05_e6_2_formal_job.bash" > "$L" 2>&1 &
    echo "🏋️ 05 号 A2 已直跑启动（pid $!，快照 $SNAP）→ $L"
else
    # sbatch 自带脚本快照；在 logs 目录下提交，%x_%j.out 就落在那里
    JOB=$(cd "$E6_2_BASE/logs" && sbatch --export=ALL "$SCRIPT_DIR/05_e6_2_formal_job.bash" 2>&1) || die "sbatch 失败：$JOB（先跑 00 号看本账号能否提交）"
    echo "🏋️ 05 号 A2 已提交：$JOB  → 输出 $E6_2_BASE/logs/e6_2_formal_<jobid>.out"
fi
echo "   看进度：ls -t $E6_2_BASE/formal_A2_8gpu_b1/formal_*.log | head -1"
echo "   闸门 1：06 号 E6_2_STAGE=A2 E6_2_CKPTS=20000,40000,60000 E6_2_REF_CKPT_DIR=<起点单档目录>"
