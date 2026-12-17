#!/usr/bin/env bash
# _paths.sh —— 共享：黄区本机的默认路径（免去每次手写 export）
#
# 用法（在脚本里 source，**必须在 : "${VAR:?}" 校验之前**）：
#   source "$SCRIPT_DIR/_paths.sh"
#   # 之后那些 `: "${HISI_B200_CODE_ROOT:?...}"` 就不会因缺变量而停
#
# 为什么需要：10~13 号都要求 CODE_ROOT / MODEL_DIR / CONDA_ENV 三个变量，
#   每次跑都要敲一串 export，麻烦且容易漏。
#   这里给**本机默认路径**，已设置的变量**绝不覆盖**（:${VAR:-默认}）。
#
# ⚠️ 路径按本机实测布局写死（2026-12-11 峰哥确认）：
#     代码根  /srv/kirin_descartes_software/home/y00882697/w00950754/code
#     权重根  /srv/kirin_descartes_software/home/y00882697/w00950754/model
#     手动下载的资源放在  ~/w00950754/dataset  （05_p_stage.sh 的源目录）
#
# ⚠️ 换机器/换用户必须改这里，或用 export 覆盖 —— 这不是通用配置。
# ⚠️ 本文件含机器真实路径，**不要外传、不要贴到公开渠道**。

# ── 根目录（按本机实际布局）──
_HISI_ROOT="${HISI_B200_ROOT:-/srv/kirin_descartes_software/home/y00882697/w00950754}"

# ── 三个必填变量给默认值（已设则不动）──
export HISI_B200_CODE_ROOT="${HISI_B200_CODE_ROOT:-$_HISI_ROOT/code}"
export HISI_B200_MODEL_DIR="${HISI_B200_MODEL_DIR:-$_HISI_ROOT/model}"
# ⚠️ 记下「用户是否显式指定过」，供 10 号区分「没指定」与「显式设成 2xplat」。
#    不用它的话，10 号无法判断该不该把 2xplat 换成 finesplat（2026-12-11 踩坑：
#    `_paths.sh` 已 export，10 号的 `${VAR:-finesplat}` 永远取不到默认值）。
if [ -n "${HISI_B200_CONDA_ENV:-}" ]; then
    export HISI_B200_CONDA_ENV_EXPLICIT=1
else
    export HISI_B200_CONDA_ENV_EXPLICIT=0
fi
# ⚠️ 默认值必须是 **finesplat**，不是 2xplat（2026-12-11 峰哥踩到）：
#    10 号已改为「复用已有 env、**不做 conda create**」，实际用的是 finesplat
#    （08_p_env_probe.sh 实测可复用）。而 11~15 号直接读这个变量去 activate，
#    默认 2xplat **根本不存在** → 11 号报「activate 2xplat 失败，用当前 python」
#    → 后续 loadmat 等依赖全缺（No module named 'scipy'）。
#    10 号里另有 HISI_B200_CONDA_ENV_EXPLICIT 判据：显式 export 过就尊重，
#    否则用 finesplat；这里默认值跟着对齐，避免两处不一致。
export HISI_B200_CONDA_ENV="${HISI_B200_CONDA_ENV:-finesplat}"

# ── 手动资源源目录（05_p_stage.sh 用）──
export HISI_B200_STAGE_SRC="${HISI_B200_STAGE_SRC:-$_HISI_ROOT/dataset}"

# ── gsplat fork 本地源（05_p_stage 归位后 10 号据此从本地装）──
export HISI_B200_GSPLAT_SRC="${HISI_B200_GSPLAT_SRC:-$HISI_B200_CODE_ROOT/_src/gsplat_fork}"

# ── 数据清单（13 号门 3 需要）──────────────────────────────────────
# 13 号要求 HISI_B200_DATA_LIST（相机 json 绝对路径清单，一行一个）。
# 它由 **07_p_convert_dl3dv.sh → finesplat/23c_prepare_dl3dv_dir.py** 产出：
#   23c 第 417 行写 `{out}/dl3dv_{subset}.txt`
#   07 号的 OUT 默认 `$(dirname $HISI_B200_CODE_ROOT)/dl3dv_960_fs`（07 号第 86 行）
#   subset 默认 `train`
# → 所以默认清单 = $(dirname $HISI_B200_CODE_ROOT)/dl3dv_960_fs/dl3dv_train.txt
# ⚠️ 这个文件**必须先跑 07 号才会存在**；13 号会 `[ -f ]` 检查并 die。
# ⚠️ 格式硬要求（13 号门 3）：每行必须以 .json 结尾，且是**绝对路径**
#    （2Xplat dynamic_dataset.py::_load_scene_paths 逐行 readlines，
#     非绝对路径会拼到「清单文件所在目录」下）。
export HISI_B200_DATA_LIST="${HISI_B200_DATA_LIST:-$(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs/dl3dv_train.txt}"

# hq_ensure_vgg19 <2Xplat 仓根> —— VGG19 .mat 落位（11/14/15 号共用）。
#   仓内 pretrained_weights/imagenet-vgg-verydeep-19.mat 完整（>500MB，官方 534,904,783 字节）→ 直接用；
#   否则从**手动下载目录**复制：$HISI_B200_VGG19_SRC 或 $HISI_B200_STAGE_SRC（默认 ~/w00950754/dataset）。
#   2026-12-17 峰哥实测黄区直连 vlfeat.org 极慢，改为手动下载放到 dataset 目录；这里自动归位。
#   两处都没有 → 返回 1，由调用方决定下载/报错。成功时把仓内路径打到 stdout。
hq_ensure_vgg19() {
    local repo="$1"
    local mat="$repo/pretrained_weights/imagenet-vgg-verydeep-19.mat"
    local staged="${HISI_B200_VGG19_SRC:-$HISI_B200_STAGE_SRC/imagenet-vgg-verydeep-19.mat}"
    local sz ssz
    sz=$(stat -c %s "$mat" 2>/dev/null || echo 0)
    # 官方文件 534,904,783 字节；门槛设 534,000,000，差一点视为未下完（半截文件 loadmat 会报 truncated）
    if [ "${sz:-0}" -gt 534000000 ]; then printf '%s\n' "$mat"; return 0; fi
    ssz=$(stat -c %s "$staged" 2>/dev/null || echo 0)
    if [ "${ssz:-0}" -gt 534000000 ]; then
        mkdir -p "$(dirname "$mat")" || return 1
        rm -f "$mat"      # 可能是上次 wget 挂掉留下的坏文件
        cp "$staged" "$mat" || return 1
        printf '%s\n' "$mat"; return 0
    fi
    return 1
}

unset _HISI_ROOT
