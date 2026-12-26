#!/usr/bin/env bash
# dubai_h100/_env.sh — 迪拜 H100（经 VPS 跳板）共享设置，被本目录所有脚本 source。
#
# 与 canada_h100/_env.sh 的差别：这里没有 conda 激活和代理。conda 环境随账号目录整体迁移过，
# 环境里的 pip / torchrun 入口脚本仍指向旧路径，所以一律用 $E6_2_PY 绝对路径 + `python -m ...`。
#
# 路径只在这一个文件里出现账号名；脚本里一律引用下面的变量，不再写 /data/... 字面量。

# 迪拜各调度节点共享的 NFS 目录（只有它在其它节点可见；本地盘只在 h100a011 上），见 SLURM_RULES.md §3
export SHARE_ROOT="${SHARE_ROOT:-/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4}"
# 2026-12-26 起数据、环境、代码的默认位置改为共享目录（两块本地盘已复制到这里，目录结构不变）。
# 要引用仍只在本地盘上的东西时，显式覆盖：DATA_SSD=/data/hq-gsced-sc/hq_gsced_sc_qm54ret4 DATA_SATA=/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4
export DATA_SSD="${DATA_SSD:-$SHARE_ROOT}"
export DATA_SATA="${DATA_SATA:-$SHARE_ROOT}"

# 远端登录别名（~/.ssh/config：hq_h100，ProxyJump hq_jump）。只在本机发起 ssh 时用到。
export H100_SSH="${H100_SSH:-hq_h100}"

# ── 训练环境与 2Xplat 仓 ──
export E6_2_PY="${E6_2_PY:-$DATA_SSD/envs/twoxplat/bin/python}"
export E6_2_REPO_2X="${E6_2_REPO_2X:-$DATA_SSD/repos/2Xplat_e8}"
export E6_2_REPO_2X_MAIN="${E6_2_REPO_2X_MAIN:-$DATA_SSD/repos/2Xplat}"   # 2Xplat_e8 是它的 worktree
export E8_PY="$E6_2_PY"            # 01 号沿用 E8_* 命名（它原本是 E8 的准备脚本）
export E8_REPO_2X="$E6_2_REPO_2X"
export E8_VGG19_SRC="${E8_VGG19_SRC:-$DATA_SSD/repos/FineSplat/pretrained_weights/imagenet-vgg-verydeep-19.mat}"

# ── 数据清单 ──
export DATASETS_DIR="${DATASETS_DIR:-$DATA_SATA/datasets}"
export DL3DV_768_TRAIN="${DL3DV_768_TRAIN:-$DATA_SATA/dl3dv/dl3dv_2k_fs_768/dl3dv_train.txt}"
export DL3DV_768_TRAIN_2K="${DL3DV_768_TRAIN_2K:-$DATA_SATA/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k.txt}"
export DL3DV_960_TEST="${DL3DV_960_TEST:-$DATA_SATA/dl3dv/dl3dv_960_fs/dl3dv_test.txt}"

# ── E6-2 r0（当前主线：768² / p8 / gpp16，从 E8-1-A1 50K 续训）──
# 448² / gpp64 谱系要跑时显式覆盖 E6_2_BASE / E6_2_CFG_SRC / E6_2_EXPECT_OPACITY_BIAS（=4.0）。
export E6_2_BASE="${E6_2_BASE:-$DATA_SATA/stage1_e6_2_r0}"
export E6_2_E3_CKPT="${E6_2_E3_CKPT:-$DATA_SSD/model/exp448/e8_1_a1_50k/stage1_768b_p8g16_step_0050000.pt}"
export E6_2_CFG_SRC="${E6_2_CFG_SRC:-${REPO_DIR:-$(dirname "${SCRIPT_DIR:-$(pwd)}")}/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml}"
export E6_2_EXPECT_OPACITY_BIAS="${E6_2_EXPECT_OPACITY_BIAS:--2.0}"   # 与起点 ckpt 谱系一致（E8 文档 §12）
export E6_2_EXPECT_SCALE_BIAS="${E6_2_EXPECT_SCALE_BIAS:--6.9}"
export E6_2_RES="${E6_2_RES:-768}"

# ── Slurm ──
export SLURM_PARTITION="${SLURM_PARTITION:-uae-dubai-0}"

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
die()  { echo "❌ 终止: $*" >&2; exit 1; }

# 长跑脚本启动前把脚本快照到独立文件再运行（bash 边读边执行，运行中改源文件会报无关的语法错）。
# 用法：snapshot_scripts <目标目录> <脚本>...   快照后用 bash -n 校验，防止拷到半截。
snapshot_scripts() {
    local dst="$1"; shift
    mkdir -p "$dst" || return 1
    local f
    for f in "$@"; do
        cp "$f" "$dst/$(basename "$f")" && bash -n "$dst/$(basename "$f")" || { echo "❌ 快照失败: $f" >&2; return 1; }
    done
}

# free_gpu_max：打印当前单个节点上最多的空闲 GPU 数（按 scontrol 的 AllocTRES gres/gpu 反推；无空卡输出 0）。
# 可选工具：想在「有空卡的瞬间」提交时用它轮询（13 号 E6_2_A1_WAIT_IDLE / 15 号）。2026-12-25 的作业 FAILED
# 事件已由管理员定位为账号未绑定文件系统（已修复），与本函数无关；排队本身是否允许以管理员答复为准。
free_gpu_max() {
    scontrol show nodes -o 2>/dev/null | awk -v cfg="${SLURM_GPUS_PER_NODE:-8}" '
    {
        alloc = 0
        if (match($0, /AllocTRES=[^ ]*/)) {
            a = substr($0, RSTART, RLENGTH)
            if (match(a, /gres\/gpu=[0-9]+/)) alloc = substr(a, RSTART+9, RLENGTH-9) + 0
        }
        print (alloc < cfg) ? cfg - alloc : 0
    }' | sort -n | tail -n 1
}
