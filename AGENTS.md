# AGENTS.md — AI 代码编写规范（复现新论文时参考此文件）

> 本文件给 AI 看。用户让你复现新论文/算法时，按此规范建目录、写脚本、写 README。

## 1. 目录结构

```
<code-dir>/                           # e.g. /data_3d/<uid>/code
├── media_code/                       # 本仓（编排脚本，不含官方代码）
│   ├── AGENTS.md                     # ← 本文件
│   ├── .gitattributes                # 强制 LF（*.sh *.py）
│   ├── .gitignore                    # proxy.env / __pycache__ / *.pyc
│   ├── proxy.env.example             # 代理模板（用户复制为 proxy.env 填密码）
│   ├── README.md                     # 仓级 README（列出所有算法一行摘要）
│   ├── figkit/                       # 出图规格 + 排版库（PPT 配图，见第 14 节）
│   │   ├── SPEC.md                   # ← 规格（画布/栅格/字号/色板/组件/纪律）
│   │   ├── figlib.py                 # 卡片/步骤块/差异表等 PIL 组件
│   │   └── chartlib.py               # 折线/柱状（PIL 手绘）
│   └── <algorithm_name>/             # 每个算法一个子目录
│       ├── _env.sh                   # 共享环境设置（含 conda fallback，兼容 WSL）
│       ├── 00_setup_env.sh           # clone 官方仓 + 装依赖 + 验证（服务器）
│       ├── 00a_setup_env.sh          # WSL 变体（从零建 env，无 doll 依赖）
│       ├── 01_*.sh                   # 下载权重 / 数据集构建
│       ├── 02_run_inference.sh       # 推理
│       ├── *.py                      # Python 脚本（被 .sh 调用）
│       ├── 08_move_output.sh         # WSL 专用：训练完把结果从 Linux fs 搬到 Windows 盘
│       ├── run_all.sh                # 一键全流程
│       ├── README.md                 # 算法级 README（服务器）
│       ├── README_wsl.md             # WSL 复现指南（与 README.md 并列，不删旧的）
│       ├── EXPERIMENTS.md            # （可选）实验结论/消融数据/踩坑归档，按日期倒序追加
│       └── NOTES.md                  # （可选）原理详解/机制说明/排错手册（README 保持精简）
├── <official-repo>/                  # 官方代码（自动 clone，sibling of media_code）
│   ├── 服务器: $REPO_DIR/../<repo>   # 与 media_code 同级
│   └── WSL: ~/repos/<repo>           # Linux fs（编译快，proxy.env 覆盖路径）
├── ../../model/                      # 权重根（各算法共享，在 code-dir 上一级）
│   └── <algorithm>/                  # 各算法子目录
│       ├── 服务器: $REPO_DIR/../../model/
│       └── WSL: ~/model/             # proxy.env 覆盖
└── <algorithm>_results/              # 输出（repo 外）
    ├── 服务器: $REPO_DIR/../<algo>_results
    └── WSL: ~/output/<algo>_results   # proxy.env 覆盖；跑完用 08 搬到 /mnt/d/output/results/
```

### 机器目录 vs 算法目录（2026-11-13 定，2026-11-28 收紧）
跑在某台特定机器上的**运维脚本**放 `<机器名>/`，别塞进算法目录，也别散落仓根：

- `canada_h100/` — 蓝区 H100 集群（ca-uae 迪拜，`ssh 加研H100服务器`）：建环境、体检、保活占卡、显卡监控、存储策略，以及**所有需要在蓝区 H100 上运行的脚本**
- `dubai_h100/` — 蓝区 H100（迪拜，**经温哥华 VPS 跳板**登录 `ssh hq_h100`，账号 `hq_gsced_sc_qm54ret4`）：跳板机与密钥配置、机器与 Slurm 信息，以及**2026-12-24 起这台机器的新脚本**。旧账号 `00950754` 在这台机器上不存在，`canada_h100/` 里写死旧账号与 `/data/00950754` 的脚本不能直接用，见该目录 `README.md`
- `yellow_hisi_b200/` — **黄区 B200 单机**（AI 完全无法接触，单向网络：只能 pull 不能 push）：机器级自检、黄区特有前置检查、黄区运行入口薄壳。**只绑定这一台机器**，见该目录 `README.md` 与 `AGENTS.md` §11.5
- 以后接新机器同样开一个，命名 `地区/项目/型号` 小写下划线（如 `yellow_xxx_b200/`、`xxx_a100/`）。**一个目录一台机器**，不合并——不同机器的路径、驱动、验证状态混在一份文档里必然互相污染

### 环境分区：蓝区 vs 黄区（2026-12-04 峰哥定）

**判据是 AI 的观测能力，不是能否执行**（两边都只由用户 push，AI 都不在服务器改代码）：

| | 蓝区 H100 `canada_h100/` | 黄区 B200 `yellow_hisi_b200/` |
|---|---|---|
| AI 执行 | ⚠️ 可 SSH 到登录节点跑只读命令 | ❌ 完全不可，无地址无凭据 |
| AI 读日志 | ✅ 直接读 | ❌ 只能读用户转述 |
| AI 能否自证跑通 | ✅ | ❌ **永远不能** |
| 网络 | 双向 | **单向**：pull/下载可用，push/上传被阻断 |
| GPU | H100 sm_90 · 80 GB | **B200 sm_100 · 192 GB**（CUDA ≥ 12.4，驱动 ≥ 550） |

写黄区相关代码时的硬约束：

- **不得把 H100 经验平移到 B200**：sm_90 → sm_100 是架构代差，预编译扩展（flash-attn / gsplat）可能无 sm_100 需现场编译；batch/显存数值不可照搬
- **不得出现** `ssh` / `scp` / `rsync` 到主机的命令、主机别名、端口、私钥路径；不得出现 `sbatch` / `squeue` / `scancel` / 分区名；不得出现蓝区绝对路径（`/data/00950754/...`、`/data/sata/...`）
- **不得把 `canada_h100/` 的脚本复制过来改路径**——「换几个路径就当黄区跑」正是要避免的错误
- 路径变量用 `: "${HQ_XXX:?❌ 请设置 HQ_XXX}"` 严格失败，**不用 `:-default` 猜**
- **不要假设黄区断网。** 它能 `git pull` / `pip install` / 下 HF 权重，所以「离线搬迁」不是必需的；**但也绝不写 `git push`/上传**，更不要主动探测上行通道（可能触发保密审计）
- 入口脚本第一件事打印 `git rev-parse HEAD`，否则用户贴回的报错无法对应代码版本
- 黄区结论回填 `EXPERIMENTS.md` 必须标 `来源：黄区手动执行`，与本机/蓝区数据分行，**不并排比较、不混算**；不得写「已验证」，写「用户执行，日志见 <日期>；AI 未复核机器状态」
- ⚠️ **仓库是云端通道**：推到远端的任何东西都会离开保密区。黄区的数据样本、渲染图、日志、checkpoint、可还原数据的真实路径**一律不得提交**，回填文档只写数字与结论。**黄区本身 push 被阻断**（单向网络），所以这条是纵深防御——防的是 `git add -A` 之后、在能 push 的机器上顺手提交，别因为「反正推不上去」就放松

**判断标准（2026-11-28 峰哥定）：换台机器还能不能跑。**
- **通用训练脚本 → 放各自算法目录**（`<algo>/`），算法自带、跨机可跑；与具体集群的队列/分区/sbatch 无关
- **只在蓝区 H100 上运行的脚本 → 放 `canada_h100/`**：sbatch 提交、`squeue`/`scancel`、节点保活、8 卡 DDP 启动、集群路径与队列假设
- 同一个训练既通用又要上 H100 时的分法：训练主体留在算法目录，`canada_h100/` 只放**提交入口 + 集群特化包装**（薄壳，调用算法目录脚本），不复制训练代码
- **既有例外：`canada_h100/10_sa_train.py` 不迁移**（2026-11-28 峰哥定）。它是早期专门为蓝区 H100 写的训练本体（8 卡 DDP + 集群路径焊死），与后来「训练主体进算法目录」的写法不是一回事，就地保留。**此后新写的训练脚本一律进 `<algo>/`**，`canada_h100/` 不再新增训练本体

算法目录里需要这台机器的前置条件时，**写一句指过去**（`见 canada_h100/README.md`），不要复制机器知识。

**脚本内部一律 `SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"` 解析自身目录**，不写 `/data/.../repos` 这类硬编码——仓换了落点（`/data/00950754/code/media_code/` ↔ 本机 `C:\code\media_code`）脚本要照跑。

### 命名规范
- 算法目录名：小写 + 下划线，如 `wan22_rotate`、`sam_3d_body`、`hunyuanvideo_1.5`
- **脚本必须数字编号**：`00_setup_env.sh` → `01_download_models.sh` → `02_run_inference.sh` → `03_build_dataset.sh` → `04_train_lora.sh`。**不要写无编号的 `run_xxx.sh` / `stop_xxx.sh`**（如一键生成、停服务等 wrapper 也要编号：`04_run.sh`、`05_stop.sh`）。类型相似（同一步骤的多个变体）用同一数字编号 + 字母区分：`01_pick_and_segment.sh` / `01b_pick_and_segment.sh` / `01c_pick_and_segment.sh`。**跨平台变体也用字母区分**：`00_setup_env.sh`（服务器） / `00a_setup_env.sh`（WSL 本机）。
- **WSL 专用脚本也编号**：如 `08_move_output.sh`（训练完把结果从 Linux fs 搬到 Windows 盘），不要写无编号的 `move_output.sh`。
- Python 脚本：动词 + 名词，如 `run_inference.py`、`build_dataset.py`、`pick_and_segment.py`
- 官方仓目录名：与 GitHub repo 同名（去掉 `.git`），如 `sam-3d-body`、`DiffSynth-Studio`

## 2. _env.sh 模板

每个算法目录的 `_env.sh` 负责共享设置，被所有 `.sh` 脚本 source。内容：

```bash
REPO_DIR="$(dirname "$SCRIPT_DIR")"

# 1. 代理（从 proxy.env 读）
if [ -f "$REPO_DIR/proxy.env" ]; then
    set -a; source "$REPO_DIR/proxy.env"; set +a
fi
[ -n "${http_proxy:-}" ]  && export HTTP_PROXY="$http_proxy"
[ -n "${https_proxy:-}" ] && export HTTPS_PROXY="$https_proxy"

# 2. CA bundle（公司代理 TLS 拦截）
SYS_CA=/etc/ssl/certs/ca-certificates.crt
USER_CA="$HOME/.ca-bundle.crt"
if [ -f "$USER_CA" ]; then CA_FILE="$USER_CA"
elif [ -f "$SYS_CA" ]; then CA_FILE="$SYS_CA"
else CA_FILE=""; fi
if [ -n "$CA_FILE" ]; then
    : "${REQUESTS_CA_BUNDLE:=$CA_FILE}"
    : "${SSL_CERT_FILE:=$CA_FILE}"
    : "${GIT_SSL_CAINFO:=$CA_FILE}"
    : "${PIP_CERT:=$CA_FILE}"
    export REQUESTS_CA_BUNDLE SSL_CERT_FILE GIT_SSL_CAINFO PIP_CERT
fi
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

# 3. conda env 激活
CONDA_ENV="${CONDA_ENV:-<algorithm_name>}"
export CONDA_ENV
# Fallback: conda 不在 PATH 时自动找常见安装位置（WSL 本机未 conda init 时触发）
# 服务器上 conda 已在 PATH，此块不会执行
if ! command -v conda >/dev/null 2>&1; then
    for _cb in "$HOME/miniconda3" "$HOME/anaconda3" "/opt/conda"; do
        if [ -f "$_cb/etc/profile.d/conda.sh" ]; then
            source "$_cb/etc/profile.d/conda.sh"
            break
        fi
    done
    unset _cb
fi
if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found on PATH (need env '$CONDA_ENV')." >&2
    echo "       Install miniconda or run: source ~/miniconda3/etc/profile.d/conda.sh" >&2
    exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV" 2>/dev/null || true  # env 可能还没建

# 4. GPU 选卡
if [ -n "${GPU:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU"
fi

# 5. 路径（都用 ${VAR:-default} 允许外部覆盖）
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/../../model}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_DIR/../<algorithm>_results}"
export REPO_DIR MODEL_DIR RESULTS_DIR
```

**关键规则：**
- 所有路径变量用 `${VAR:-default}`，允许命令行覆盖
- `conda activate` 加 `|| true`，env 不存在时不中断（00 负责创建）
- 不用 `set -e` / `set -u`（conda activate 会触发未绑定变量导致静默退出）

## 3. .sh 脚本规范

### shebang + set
```bash
#!/usr/bin/env bash
set -o pipefail
```
**不要用 `set -e`（出错静默退出看不到报错）和 `set -u`（conda activate 触发未绑定变量）。**

### ⛔ 长跑脚本运行期间，禁止编辑脚本自身（2026-12-15 实测事故）

bash 执行 `.sh` 是**按字节偏移边读边执行**，不是先整份载入内存。所以一个跑了 6 小时的脚本，
期间只要有人改了同一个文件（哪怕只是加了几行），读指针就会落到字符串中间，报出
`unexpected EOF while looking for matching '"'` 这类**与真实代码无关**的语法错误。

- 实测：`52_ue_upload.sh` 跑了 6h20m，rsync 已 100% 完成、对拍也通过，却在脚本末尾
  报「第 340 行引号未闭合」退出码 2，**整段成果被记成 failed**，而文件此时语法完全正常。
- 规则：**长跑/后台/tmux 里的任务，启动时先 `cp` 一份快照到日志目录，跑快照。**
  因此「AI 在任务运行期间改代码」是安全的前提是快照机制存在，否则必须先等任务结束。
- 快照必须 `cp`（独立 inode），**不能 symlink**（symlink 指向源文件，改动照样穿透）；
  cp 完 `bash -n` 校验，防止拷到半截。
- 参考实现：`canada_h100/52b_run_upload.sh`（同时冻结自身与它调用的 52 号）。

### 结构
```bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"

# 参数（全用 ${VAR:-default}）
export FOO="${FOO:-default}"

# 前置检查（文件存在、import 成功等）
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ ERROR: ..." >&2
    exit 1
fi

# 信息打印（带 emoji）
echo "🚀 [脚本名] 做什么"
echo "  📁 输入: ..."
echo "  💾 输出: ..."

# 执行
python "$SCRIPT_DIR/xxx.py"
if [ $? -ne 0 ]; then
    echo "❌ FAILED" >&2
    exit 1
fi
echo "🎉 Done."
```

### Emoji 用法
| Emoji | 用途 | 示例 |
|---|---|---|
| 🚀 | 脚本启动 | `echo "🚀 [02] 开始生成"` |
| 📦 | 安装/下载 | `echo "📦 installing ..."` |
| 🔍 | 检测/搜索 | `echo "🔍 detecting ..."` |
| ✂️ | 分割 | `echo "✂️ segmenting ..."` |
| 🎯 | 选图/结果 | `echo "🎯 picked: ..."` |
| ✅ | 成功 | `echo "✅ saved: ..."` |
| ❌ | 报错 | `echo "❌ ERROR: ..."` |
| ⚠️ | 警告 | `echo "⚠️ WARNING: ..."` |
| 🎮 | GPU | `echo "🎮 GPU: ..."` |
| 🎬 | 视频 | `echo "🎬 generation done"` |
| 🎉 | 完成 | `echo "🎉 Done."` |
| ⏱️ | 耗时 | `echo "⏱️ 12.3s"` |
| 🖼️ | 图像 | `echo "🖼️ input: ..."` |
| 🏋️ | 模型/权重 | `echo "🏋️ LoRA: ..."` |
| 🤖 | 模型名 | `echo "🤖 Wan2.2-TI2V-5B"` |
| 📐 | 分辨率 | `echo "📐 704x1248"` |
| ⏭️ | 跳过 | `echo "⏭️ skip"` |

## 4. .py 脚本规范

- 从 `os.environ` 读参数（和 .sh 的 export 对应）
- 用 `print()` 带 emoji 输出进度
- 错误用 `sys.exit("❌ ...")`
- **不要吞异常** — `except Exception as e: print(f"⚠️ failed: {e}")`，不要 `except: continue`
- 对未知 API 接口，先 `print(dir(obj))` introspect，贴给用户确认后再写正确调用
- **注释**：允许加**简洁注释**说明非显然逻辑（魔术常数、为何这么取、绕坑的坑点、易错陷阱），但别流水账复述代码做了什么。一行能说清就一行；复杂逻辑可多行。坑点注释要写清「为什么」而非「是什么」

```python
#!/usr/bin/env python3
"""一句话描述脚本做什么。

Env vars:
  VAR1, VAR2, ...
"""
import os, sys, time

VAR1 = os.environ.get("VAR1", "default")

def main():
    if not VAR1:
        sys.exit("❌ VAR1 not set")
    print(f"🚀 doing something with {VAR1}")
    # ...

if __name__ == "__main__":
    main()
```

## 5. README.md 格式

服务器和 WSL 各一个 README，**并列共存，不删旧的**：

```markdown
# 算法名 — 一句话描述

一段话概述：做什么、用什么官方代码、权重在哪。

## 常用命令
> 假设已进入容器；首次跑前先做下方「首次准备」。
> **铁律：每条命令都必须显式写出模型地址、输入路径、输出路径，不能全靠脚本里的默认值。** 用具体路径，不要用 `...` 占位。

\```bash
# 一键
GPU=0 INPUT_DIR=../data/subject_folder \
  WEIGHT_PATH=../../model/<algo>/step-N.safetensors \
  RESULTS_DIR=../../output/<algo>_results \
  bash <algo>/run_all.sh

# 分步
# 1) ...
GPU=0 INPUT_DIR=../data/subject_folder \
  RESULTS_DIR=../../output/<algo>_results \
  bash <algo>/01_xxx.sh
# 2) ...
GPU=0 MODEL_PATH=../../model/<algo>/model.safetensors \
  INPUT=../../output/<algo>_results/input_data \
  RESULTS_DIR=../../output/<algo>_results \
  bash <algo>/02_xxx.sh
\```

## 首次准备
\```bash
# clone 本仓 + proxy.env
cd <code-dir>
git clone ... && cd media_code && cp proxy.env.example proxy.env
# ⚠️ 确认 proxy.env 中 http_proxy / https_proxy 已取消注释

# 建 env + 装依赖
INSTALL_DEPS=1 bash <algo>/00_setup_env.sh

# 下权重
bash <algo>/01_download_models.sh
\```

权重目录布局：
\```
$MODEL_DIR/
  ...
\```

---

以下为详细参考。

## Config (env vars)
| var | default | note |
|---|---|---|
| ... | ... | ... |

## 目录布局
\```
<code-dir>/
├── media_code/<algo>/
├── <official-repo>/
└── <algo>_results/
\```
```

### 三文档分工（README / NOTES / EXPERIMENTS）

**README 只保留项目运行必须查看的内容**：常用命令、首次准备、Config 速查、目录布局、简短 Notes。原理详解、排错手册、实验设计**不要写进 README**——篇幅膨胀后运行信息会被淹没。

| 文档 | 定位 | 内容 |
|---|---|---|
| `README.md`（+`README_wsl.md`） | 运行手册 | 常用命令、首次准备、Config 表、目录布局、关键警告（暖启动勿改等） |
| `NOTES.md`（可选） | 原理与排错 | 流程原理详解、官方代码机制、选型对比、「可能遇到的问题」全量排错手册 |
| `EXPERIMENTS.md`（可选） | 实验归档 | 实验设计（A/B/C/D、扫参）、消融数据、实测结论、修复 bug 记录，按日期倒序追加 |

- 原则：**README 精简，细节下沉**。迁出时在 README 原位留一行链接指引（如「排错见 NOTES.md」）。
- README 内嵌的 Pipeline 详解逐步骤机制说明 → NOTES.md；实验相关内容 → EXPERIMENTS.md。
- `EXPERIMENTS.md` 已有归档：`vggt_human`（位姿 A/B、人脸 finetune 消融、WSL 基线验证、HYPIR 提速）、`hypir`（美颜 A/B/C/D、04d 扫参、去红润诊断）。
- `NOTES.md` 已有归档：`vggt_human`（选型对比、Pipeline 详解、服务器+WSL 排错）、`hypir`（推理/退化/暖启动机制、13 条排错）。

## 目录布局
\```
<code-dir>/
├── media_code/<algo>/
├── <official-repo>/
└── <algo>_results/
\```
```

### README_wsl.md 格式（WSL 本机复现指南）

与 `README.md` 并列，不删旧的。内容侧重 WSL 差异：

```markdown
# 算法名 (WSL Ubuntu 24.04) — 本地复现指南

本文件是 [`README.md`](README.md) 的 WSL 本地复现版。照着做即可从零跑完全流程。

## 与服务器版的核心差异
| | 服务器 | WSL |
|---|---|---|
| conda env | clone doll | conda create from scratch |
| CUDA toolkit | 系统 /usr/local/cuda | conda cuda-nvcc |
| pip 源 | 默认 PyPI | 清华镜像 |
| HF 源 | 直连 huggingface.co | hf-mirror.com 镜像 |
| 仓库位置 | /mnt/c/code/ | ~/repos/ (Linux fs) |

## Windows 路径 → WSL 路径
| Windows | WSL |
|---|---|
| D:\dataset\sample | /mnt/d/dataset/sample |

## 前提条件
（WSL + NVIDIA 驱动 + Miniconda）

## 首次准备
（00a_setup_env.sh → proxy.env 配置 → 权重下载）

## 全流程命令
（用 /mnt/d/ 路径读输入，~/output/ 写输出，08 搬运到 D 盘）

**格式规范**（照此写，可读性最高）：

\```bash
cd /mnt/c/code/media_code

# ── 0) 安装环境（首次，见上方「首次准备」）──

# ── 1) 步骤名（一句话说明做什么，括号补充前提/坑点）──
#    输入：源路径（说明）
#    输出：产物路径（说明）
#    可选开关：FOO=1 含义（默认 0）
GPU=0 \
INPUT_DIR=/mnt/d/dataset/sample/image \
RESULTS_DIR=~/output/<algo>_results \
bash <algo>/01_xxx.sh

# 输出：~/output/<algo>_results/<dir>/
#   file_a      # 说明
#   file_b      # 说明

# ── 2) 下一步（可选）──
#    DENOISER 可选: diffbir（质量高）| swinir（快）| none（跳过）
#    启用的步骤保留注释掉的命令，不要删（方便以后直接取消注释）
# GPU=0 INPUT_DIR=... \
#   bash <algo>/02_xxx.sh
\```

**要点**：
- 开头一条 `cd /mnt/c/code/media_code`，后续命令都是相对路径。
- 每步用 `# ── N) 标题 ──` 分隔（`──` 是 box-drawing 字符，不是 `--`）。标题写中文，括号内补前提或坑点。
- 命令前用注释写清**输入/输出/开关含义**，缩进对齐，一眼看出数据从哪来到哪去。
- 命令**一行一个 `VAR=value \`**，续行对齐；**所有关键路径显式写出**（输入、模型、输出），不靠脚本默认值。
- 命令后紧跟 `# 输出：` 块，逐行列出产物 + `#` 说明，让人不用跑就知道会生成什么。
- 可选步骤标题标「（可选）」，并在注释里列出各选项取值及适用场景。
- 暂时跳过的步骤**保留完整命令但注释掉**，并注明何时恢复。

## 可能遇到的问题（WSL 专属）
（conda not found、pip 慢、HF 连不上、OOM、vhdx 压缩）
```

## 6. 依赖安装踩坑总结

### pip
- **公司代理封 download.pytorch.org（403）**：改用 PyPI 默认源（用户的 pip.conf 通常配了清华 PyPI 镜像）
- **SSL 证书验证失败**：`_env.sh` 设了 `PIP_CERT`，但代理根 CA 可能不在系统 bundle；先 `bash hypir/setup_ca_bundle.sh` 建 `~/.ca-bundle.crt`
- **手动下载 whl → 统一放 `D:\wheel`（WSL: `/mnt/d/wheel`）**：本机网络 PyPI CDN 被限速到 ~8 KB/s，torch/nvidia 等大 wheel（~3GB）必须手动下载。**所有算法共用 `D:\wheel` 这个本地 wheel 缓存**——复现新算法前先查这里有没有现成 wheel，有就别重下。脚本里用 `--find-links /mnt/d/wheel` 让 pip 优先装本地、缺的再从镜像补：
  ```bash
  WHEELS_DIR="${WHEELS_DIR:-/mnt/d/wheel}"
  PIP_FLAGS=(-i https://mirrors.aliyun.com/pypi/simple --find-links "$WHEELS_DIR" --timeout 600)
  pip install "${PIP_FLAGS[@]}" -r requirements.txt
  ```
  下载清单写到 `<algo>/download_urls.md`（阿里源 URL，用户用 IDM/迅雷多线程下）。**清华源（pypi.tuna.tsinghua.edu.cn）会间歇性打不开，改用阿里源（mirrors.aliyun.com/pypi，~840 KB/s 可用）**；华为源（repo.huaweicloud.com）路径不通。wheel 的 `packages/<hash>/` 路径各镜像相同，只换域名即可。torch 的 nvidia-cu12 依赖版本从 `pip download -v torch==x.y` 的输出或 wheel 的 `.whl.metadata` 里拿（`Requires-Dist: nvidia-xxx-cu12==版本`）。
- **模型权重同理放 `D:\wheel`**：HF 在本机连不上（huggingface.co / hf-mirror.com 都不通），用 modelscope.cn 镜像（~230 KB/s 可用）或用户代理手动下。权重下到 `D:\wheel\<algo>_ms\`（按 HF repo 相对路径建子目录），安装脚本再拷到 `$MODEL_DIR`。

### conda
- **`gxx_linux-64` 会把 Python 从 CPython 降级成 GraalPy**：加 `python=3.10` 显式 pin，`--no-update-deps` 不够
  ```bash
  conda install -y -c conda-forge gxx_linux-64=12 python=3.10
  ```
  装完校验：`python -c "import platform; print(platform.python_implementation())"` 必须是 CPython

### git clone
- **`LD_LIBRARY_PATH` 导致系统 git 崩**（conda libffi 和系统 libp11-kit 冲突）：git 命令前加 `LD_LIBRARY_PATH=`
  ```bash
  LD_LIBRARY_PATH= git clone https://github.com/xxx/xxx.git "$DIR" || \
      LD_LIBRARY_PATH= git -c http.sslVerify=false clone ...
  ```
  手动 clone 后再 `pip install -e <local_dir>`，不用 `pip install 'git+https://...'`

### webfetch / curl 下载文件（查文档/源码）
- **webfetch 下载 `raw.githubusercontent.com` 报 `Transport error`**：URL 本身没问题，是公司代理 TLS 拦截导致 webfetch 的 HTTP 客户端连不上。**别反复重试 webfetch**（换 URL/加参数都没用），直接换 curl：
  ```bash
  # curl 默认也会 SSL 失败（代理根 CA 不在系统 bundle），加 --insecure 绕过
  curl.exe -sL --insecure --max-time 120 "https://raw.githubusercontent.com/xxx/xxx.md" -o "$env:TEMP\opencode\doc.md"
  # 然后用 Read 工具分析（别用 bash 的 Get-Content）
  ```
- **PowerShell 里用 `curl.exe` 不是 `curl`**：`curl` 是 `Invoke-WebRequest` 的别名，参数不兼容（`-sL --insecure` 会报错）。显式写 `curl.exe` 调真正的 curl。
- **下载到 `$env:TEMP\opencode\` 再 Read**：这个目录已预批准可访问，Read 工具能直接读。别下到工作区（会污染 git）。
- 临时目录路径：`$env:TEMP\opencode\`（PowerShell 展开），或 `C:\Users\<user>\AppData\Local\Temp\opencode\`（绝对路径，Read 工具用这个）。

### 版本 pin（最后装，覆盖依赖升级）
```bash
# numpy 2.x 和 detectron2 不兼容
pip install --force-reinstall --no-deps numpy==1.26.4
# setuptools>=70 去掉了 pkg_resources（detectron2 用）
pip install --force-reinstall --no-deps "setuptools<70"
```

### detectron2
- 用 `--no-build-isolation --no-deps` 装，避免 pin 冲突
- ViTDet 权重 `model_final_f05665.pkl` 运行时用 urllib 下载（SSL 被拦），预下载到 `$MODEL_DIR/ViTDet/`，设 `DETECTOR_PATH` 指向本地目录

### 模型加载
- **优先用 `ModelConfig(path=...)` 直接指定文件路径**，不走 `model_id` + `DIFFSYNTH_MODEL_BASE_PATH` + `Wan-AI` 符号链接
- 用户手动下载的模型在 `$MODEL_DIR/<model_name>/`，直接指向这个目录

### WSL 本机复现
- **conda ToS（conda 26.x）**：conda create 报 `CondaToSNonInteractiveError`。00a 自动 accept：
  ```bash
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
  ```
- **pip 慢（国内 PyPI）**：用清华镜像 `-i https://pypi.tuna.tsinghua.edu.cn/simple`
- **huggingface.co 连不上**：用 HF 镜像 `export HF_ENDPOINT=https://hf-mirror.com`（在 proxy.env 里设）
- **无 sudo（WSL 本机）**：CUDA toolkit + gcc 全走 conda（`cuda-nvcc` + `gxx_linux-64=12`），不装 `cuda-toolkit` 全包（太大）
  ```bash
  # 精简装 nvcc（~50MB，不装全包 ~2GB）
  conda install -y -c nvidia/label/cuda-12.1.1 cuda-nvcc cuda-cudart-dev cuda-cccl
  ```
- **CUDA 扩展编译必须放 Linux fs**：`/mnt/c` `/mnt/d` 是 drvfs（9p），symlink 会坏、I/O 慢 5-10x。仓库 clone 到 `~/repos/`，通过 `proxy.env` 覆盖路径
- **Windows 路径映射**：`D:\dataset` → `/mnt/d/dataset`（反斜杠改正斜杠），输入用 `/mnt/d/` 路径，输出写 `~/output/`（Linux fs），跑完用 `08_move_output.sh` 搬到 D 盘
- **WSL vhdx 空间有限**：训练完跑 `08_move_output.sh` 把结果剪切到 `/mnt/d/output/`；vhdx 不缩小时在 PowerShell 里 `wsl --shutdown` + `diskpart compact vdisk`
- **pip 优先从 `D:\wheel` 装本地 wheel**：所有算法共用 `/mnt/d/wheel` 这个 wheel 缓存。`00a_setup_env.sh` 的 pip install 必须加 `--find-links /mnt/d/wheel`，让 pip 先查本地、缺的再从清华镜像补。conda 包也缓存在这里（`.tar.bz2` / `.conda`），conda install 加 `--offline` 优先用缓存：
  ```bash
  WHEELS_DIR="${WHEELS_DIR:-/mnt/d/wheel}"
  # pip: 先查本地 wheel，缺的从清华镜像补
  PIP_FLAGS=(-i https://pypi.tuna.tsinghua.edu.cn/simple --find-links "$WHEELS_DIR" --timeout 600 --retries 5)
  pip install "${PIP_FLAGS[@]}" package1 package2 ...
  # conda: 优先用本地缓存的包（~/.cache/conda 或 /mnt/d/wheel 里的 .conda）
  conda install -y --offline -c conda-forge gxx_linux-64=12 python=3.10
  ```
- **pip cache 定期清理**：pip 的 HTTP 缓存存在 `~/.cache/pip`（Linux fs，吃 vhdx 空间）。装完环境后跑 `pip cache purge` 清掉，释放 vhdx 空间。需要保留的 wheel 用 `pip download -d /mnt/d/wheel` 提取到 D 盘再清缓存

## 7. 仓级 README.md

在 `media_code/README.md` 里，每个算法一行摘要：
```markdown
- [`<algo>/`](<algo>/) — 一句话描述。See its [README](<algo>/README.md).
```
新增算法时追加一行。

## 8. commit 规范

### ⛔ 8.0 收尾流程：改完必须 commit，不等用户提醒（2026-12-22 峰哥定）

很多会话改完文件就停，既不 commit 也不写日志，用户得逐个窗口催。**每个逻辑改动完成后，
AI 必须在同一轮里走完下面四步，不要问「要不要 commit」，也不要留到下一轮：**

1. **验**：改动自检通过（脚本 `bash -n` / `py_compile`，文档通读一遍，数字与来源对得上）。
2. **commit 主改动**：只 `git add` 自己改的具体文件，`git diff --staged` 核对后提交
   （工作区里可能有别的会话或用户本人未提交的改动，见 §13 教训）。
3. **写日志并单独提交**：按 §13.1 模板往 `.workbuddy/memory/YYYY-MM-DD.md` 追加一条，
   标题引用第 2 步的 hash，用 `memory: 记录 …` 单独 commit。**先 commit 再写日志**，
   这样日志里能写上 hash；不要为了等 hash 把日志攒到天黑。
4. **回复里报 hash**：最终回复列出本次产生的 commit（`<hash> <标题>`），用户据此决定何时 push。

**不 commit 的情形只有三种**，且必须在回复里说明原因：① 用户明确说先别提交；
② 改动还没验完（此时也不要写「已完成」）；③ 同一文件里混着别人未提交的改动、无法分离
（只提交能分离的部分）。push 永远由用户手动执行（§11）。

以下为 commit message 的格式规范：

- 中文 commit message
- 格式：`<项目名>: <简短描述>`（英文冒号 + 空格，如 `vggt_human: 06e 近景注入+续训脚本正式化`）
  - **项目名前缀必填**（2026-09-05 用户明确要求）：本仓是多项目仓（`vggt_human/`、
    `minimax_h3/`、`deformable_gaussians/`…），不加前缀在 `git log` 里分不清归属。
    一次 commit 只改一个项目时前缀就是该项目目录名；跨项目混改按主改动项目定名，
    并在描述里点出其它项目
  - 描述内可按模块细化：`vggt_human: 06e/注入 — start_ply 补 exposure fallback`
- **默认只写标题行，不写正文**；确有必要时正文最多 1-2 行
- 简洁平实，不要写论文（参考 git log --oneline 的风格）
- 一个逻辑改动一个 commit，不要混合多个不相关改动
- **多行 message 用 `git commit -F -` 接 heredoc**：`-m "标题\n正文"` 里的 `\n`
  不会展开，会原样存成字面量 `\n`

## 9. 路径规范

### 服务器
| 路径 | 默认值 | 说明 |
|---|---|---|
| 代码仓 | `$REPO_DIR` = `media_code/` | 编排脚本在这里 |
| 官方代码 | `$REPO_DIR/../<official-repo>` | clone 到 media_code 的 sibling |
| 权重根 | `$REPO_DIR/../../model` | 在 code-dir 上一级，各算法共享 |
| 输出 | `$REPO_DIR/../<algo>_results` | 在 media_code 的 sibling |
| 训练产物 | `$REPO_DIR/../<algo>_experiments` | checkpoint / 日志 |
| proxy.env | `$REPO_DIR/proxy.env` | 代理密码，gitignored |

### WSL 本机（proxy.env 覆盖默认值）
| 路径 | WSL 路径 | 说明 |
|---|---|---|
| 官方代码 | `~/repos/<repo>` | Linux fs，编译快 |
| 权重根 | `~/model/<algo>` | Linux fs，读大文件快 |
| 输出 | `~/output/<algo>_results` | Linux fs，训练写文件快 |
| 最终结果 | `/mnt/d/output/results/<algo>_results` | Windows 盘，08 搬运后存这里（2026-11-18 起加 `results/` 层） |
| 输入数据 | `/mnt/d/dataset/...` | Windows 盘，只读无所谓慢 |

README 命令示例用**相对路径**（`../../model/...`、`../Reconstruction/...`），不要用绝对路径。WSL README 用 `~/` 和 `/mnt/d/` 路径。

## 10. 注意事项

- **不要在脚本里写死绝对路径**，用 `${VAR:-default}` 允许覆盖
- **不要用 PowerShell 的 Set-Content 改文件**，会破坏 UTF-8 编码；用 `edit` 工具
- **`.gitattributes` 强制 LF**：Windows push 的 .sh / .py 在 Ubuntu 上跑没问题
- **`proxy.env` 不入库**：代理密码只在本地 `proxy.env`，gitignored
- **不复制官方代码**：只写编排脚本，clone 官方仓到外部
- **WSL 与服务器脚本共用**：01-08 的 .sh 和 .py 不区分平台，靠 `_env.sh` + `proxy.env` 覆盖路径。只有 setup 脚本分 `00_setup_env.sh`（服务器）和 `00a_setup_env.sh`（WSL）
- **WSL 路径覆盖写 proxy.env**：`00a_setup_env.sh` 自动生成 `proxy.env`（含 `VGGT_DIR=~/repos/...` 等路径覆盖 + `HF_ENDPOINT` 镜像），脚本 01-08 通过 `_env.sh` source proxy.env 自动继承，不需改脚本
- **`_env.sh` 加 conda fallback**：conda 不在 PATH 时自动找 `~/miniconda3`。服务器上 conda 已在 PATH，fallback 不触发，行为不变

## 11. git 远端与破坏性操作纪律

### 远端：只允许 pull / fetch，禁止 push

- AI **不得**执行 `git push`（含 `--force`）、删远端分支、改远端 tag
- 只允许 `git fetch` / `git pull` / `git ls-remote` 等只读操作
- **push 由用户手动执行**

**理由**：push 是唯一能改动远端状态的 git 操作。让远端始终停在"用户手动确认过的
干净快照"，本地出事时能整库拉回。2026-09-04 本机 `.git/objects/pack` 被中断的
gc 撕掉，533 条历史全靠 `git fetch origin` 从远端恢复，只丢了最后 2 条未推的提交。

**前提（需用户配合）**：这条纪律的恢复能力 = 最后一次 push 的新鲜度。
本地未推的提交一旦对象库损毁就永久丢失。**建议在跑完一个可验证的阶段后及时 push**，
不要攒几天。

### 多落点协作：本机改 → 用户 push → 服务器 pull 后运行（2026-11-28 峰哥定，取代 2026-11-13 版）

代码在两处落点：本机 `C:\code\media_code`、服务器 `/data/00950754/code/media_code`。

- **代码修改只在本机（`C:\code\media_code`）进行**，AI 改文件、commit 都在本机。
- **服务器落点不写代码**：AI 不在服务器上改文件、不在服务器上 commit。服务器只做两件事——用户 `git pull` 下来、然后运行。
- **push 一律由用户手动做**（本机这里），AI 只负责把 commit 做好。
- 用户 push 后，服务器侧由用户手动 `git pull --ff-only`（或 `git pull --rebase`）跟进。
- 若确实发现只能在该集群上验证的差异，**结论回到本机改、本机提交**，再走同一条 push/pull 链；不要两边各改一份——那样必然产生两个内容相同、hash 不同的 commit，`git pull` 报分歧，`reset --hard` 收场。
- 提交前确认 `core.fileMode=false`（两边都要），否则 `chmod +x` 会造出本地没有的 mode change，pull 时假冲突。核对真同步用 `git ls-tree -r HEAD <path> | sha256sum` 两边比。
- **`.workbuddy/memory/` 只在本机写**（2026-11-13 峰哥定，为避免今后冲突）：
  唯一写者是本机 `C:\code\media_code`；服务器落点（及任何其它落点）**只读不写**。
  两边同时 append 同一个 `YYYY-MM-DD.md` 必然冲突——append-only 救不了，冲突粒度是行块。
  服务器侧完成的实质工作，结论**回到本机补记**（或写进 `<algo>/EXPERIMENTS.md`、
  `<algo>/NOTES.md` 这类单点文档），**不在服务器上动 memory 文件**。

### 11.5 黄区保密服务器：更严格的一档（2026-12-04 峰哥定）

黄区与蓝区**共用同一条 push/pull 通道，但信任模型不同**：蓝区我能 SSH 上去读日志、跑只读诊断，黄区我一次都碰不到。因此在上节全部规则之上追加：

1. **不存在"AI 在服务器上操作"这一步**。所有命令由用户执行；我不能要求用户"帮我跑一下再看"以外的任何介入形式。
2. **单轮成本高 → 预检要一次做全**。改任何黄区脚本前，先让用户跑 `yellow_hisi_b200/00_precheck.sh` 并把整段贴回（含 `HQ_PRECHECK_DONE` 标记）。不要分多轮问 GPU/路径/版本。
3. **不许用蓝区经验外推黄区**。Slurm、8 卡 DDP、`/data/sata` 盘位、`00950754` 账号、conda env 名——全部不可假设。实测前写"已知"就是编造。
4. **黄区失败必须留全量日志**。脚本默认 `tee` 到文件；用户只贴尾部时，先问"能从头贴吗"，因为真因常在开头（环境未激活、路径错、权重缺失）。
5. **结论标注绑定执行者**。`EXPERIMENTS.md` 里黄区条目写「来源：黄区手动执行（峰哥），<日期>」，不写"已验证"。
6. **保密红线**：见 §1 环境分区末条——产物与可还原路径不得入库。
7. **网络是单向的，不是断网**（2026-12-04 峰哥澄清，推翻此前"air-gapped"假设）：黄区能 `git pull` / `pip install` / 下权重，**只禁止上传**。因此 ① 不要做不必要的离线搬迁规划；② 不要把"缺包就 pip 装"当成隐患；③ 目录名要写实（`yellow` 黄区 + `hisi` 项目 + `b200` 型号），别用 `airgap`/`huangqu` 这类含糊或错误的代号——名字写错会在下次会话里诱导出错误前提；④ **不要探测上传通道**。
8. **一台机器一个目录**（2026-12-11 峰哥定）。`yellow_hisi_b200/` 只描述这一台 B200，不承担"黄区通用"角色。将来接入别的黄区机器时另开目录，**不要在这里追加通用化描述**——否则路径/驱动/验证状态会互相污染。

### 本地：禁止会被中断撕裂仓库的写操作

- **不要在同一条命令里串多个 git 写操作**，尤其是 `git stash` / `git stash pop` /
  `git commit --amend` / `git reset`。Bash 工具可能被 SIGTERM 打断，
  断在半途会撕裂 `.git/refs/` 或对象库
- **不要顺手用 `git commit --amend`**：确需改上一条 commit message 时，
  先 `git log --oneline -1` 确认 HEAD 是哪条，再单条执行
- **不要执行** `git gc` / `git prune` / `git repack` / `git clean -fd` /
  `git reset --hard`
- git 写操作一律**单条执行**，并加
  `-c gc.auto=0 -c maintenance.auto=false`
  （`git commit` 会自动触发 gc，此时被中断即损坏对象库）
- 动 `.git/` 之前先 `cp -a .git <仓库外的备份路径>`

## 12. 项目文档分工（细节不放本文件，不放 README）

本文件只记录全仓统一规范与纪律；各算法目录下的项目细节按内容类型分流（详见第 5 节「三文档分工」）：

- **实验结论 / 消融数据 / 踩坑记录** → `<algo>/EXPERIMENTS.md`（按日期倒序追加）
- **原理详解 / 机制说明 / 排错手册** → `<algo>/NOTES.md`
- **README.md** 只保留运行必须内容（命令 / 首次准备 / Config / 目录布局），细节迁出时留一行链接指引

已有归档：`vggt_human/EXPERIMENTS.md`（位姿 A/B、人脸 finetune 消融、WSL 基线验证、
HYPIR 提速）、`hypir/EXPERIMENTS.md`（美颜 A/B/C/D、04d 扫参、去红润诊断）；
`vggt_human/NOTES.md`、`hypir/NOTES.md`（机制详解 + 排错手册）。

## 13. 会话记忆（.workbuddy/memory/）

AI 助手（无论哪个工具）完成实质工作后，必须往 `.workbuddy/memory/` 写记录，
让决策与结论跨会话可回溯：

### 13.1 每日日志固定格式（照此写，不要自由发挥）

```markdown
# YYYY-MM-DD

## <主题，一句话>（提交 <hash>）

<一两句背景：用户要什么、为什么要做>

**结论：<一句话，带关键数字>**

- 要点（带数字、路径、口径；读的人不在场也能复述）
- ⚠️ 坑：<现象> → <根因> → <处置>
- 未完成 / 待回填：<项，谁来做>
```

- 文件名 = 当天日期（本机时区），**append-only**，一个主题一个 `##`，不改旧条目。
- **每个实质任务结束时就写**（同一轮内），不攒到会话结束或天黑；当天没有实质工作就不建文件。
- `（提交 <hash>）` 引用主改动的 commit；日志本身用 `memory: 记录 …` 单独提交（§8.0）。
- **有持久价值才记**：决策、结论、选型理由、踩坑处置。不记搜索结果、临时路径、报错原文。
- 当天多条目按时间顺序往下追加；跨日期的项目级约定同时蒸馏进 `MEMORY.md`。

以下为原则（细节以上面模板为准）：

- **每日日志 `.workbuddy/memory/YYYY-MM-DD.md`**（append-only，只追加不覆盖）：
  记录当天做出的决策、实验结论、选型理由、踩过的坑。**有持久价值才记**
  （架构/规范/结论/事故），不记临时信息（搜索结果、临时路径、工具报错原文）。
- **长期笔记 `.workbuddy/memory/MEMORY.md`**：沉淀跨日期的项目级约定
  （路径约定、命名规范、已定口径）。超过 30 天的日志按主题蒸馏进 MEMORY.md 后删除旧日志。
- **写完就提交**：日志跟在主改动之后，用 `memory: 记录 …` **单独 commit**，
  标题里引用主改动 hash（不是等用户提醒，也不是攒着；流程见 §8.0）。
- **动手前先读**：进入新会话，开始实质工作前先读最近的日志和 MEMORY.md 恢复上下文；
  无历史依赖再跳过。
- **用户新约定要同步进 MEMORY.md**（如项目规范更新、新口径），只记日志不够。
- **不存密钥**（除非用户明确要求）。
- **单写者：`.workbuddy/memory/` 只在本机写**（多落点协作见第 11 节），服务器侧只读不写，
  避免两边同时 append 同一日期文件造成冲突。

**教训（2026-11-11）**：本文件常被多个会话并发编辑，commit 前**必须
`git diff --staged` 核对暂存内容**是否只有自己的改动——工作区里可能躺着
其它会话（或用户本人）未提交的编辑。

## 14. 出图与配图（2026-11-13 峰哥定）

汇报用的整页插图（方法对照 / 机制示意 / 读数汇总）走统一规格：

- **规格与库**：`figkit/SPEC.md`（画布 / 栅格 / 字号阶梯 / 色板 / 组件 / 口径纪律 / PIL 坑）
  + `figkit/figlib.py`、`figkit/chartlib.py`（PIL 排版组件，`import figlib` 直接用）。
- **入库边界**：只入库**可复用**的东西。
  - ✅ 入库：figkit 库与规格、`<algo>/FIGURES.md` 出图台账（图清单 + 口径 + 再生成命令）
  - ❌ 不入库：成品图（`.gitignore` 已排除 `*.png *.jpg *.mp4`）、一次性出图脚本
  - 判断标准：**换个内容还能直接用的 → 入库；绑定某一张图的 → 不入库**
  - 一次性脚本放 `D:/ppt/figures/<项目>/_build/`，成品放同目录 `figures/`，旧版存 `_legacy_*/`；
    台账里写清脚本路径，保证"图能从台账重新跑出来"（目录已从 `D:/<项目>_figures/` 收敛，见 §15）
- **唯一例外**（历史遗留）：`minimax_h3/examples/*.jpg` 是官方示例输入，保留。
- **出图纪律**：每张图必须有页脚口径（数据来源 + 不可比之处）；不跨口径比分数；
  机制图标注"机制示意，非实验结果"；按区域裁剪必须逐视角定框；雅黑无 `✓✗` 用 `√×`。
  完整清单见 `figkit/SPEC.md` §6、§8。
- **pptx 原生页（slidep / DSL 直接生成的形状与表格）走另一套规格**：
  `figkit/SPEC.md` **附录 B**（配色 / 层级 / 画布换算 / slidep 坑 / 交付自检）。
  与 §1–§11 的配图 PNG **色板不同源**，别混用（判据：元素能否单独选中）。
  2026-12-24 定，源于 `20261223-E6-2` 的配色返工；基准样板是
  `D:\ppt\20261208-DL3DV数据集与FineSplat训练处理`（峰哥认可版式）。
  ⚠️ 核心一条：**饱和度 × 面积 反相关** —— 高饱和色只给小字/细线/徽章，
  大面积填充一律极浅，一页语义色 ≤ 3 种。

## 15. D 盘落点规范（2026-11-18 峰哥定，先读这一节）

**动 D 盘任何目录前，先读 `D:\ppt\README.md`**（规格源，放在盘上不依赖仓库）。

历史问题：每次做 PPT 就新建一个目录，D 盘根目录堆积 `*_figures`、`*_report_*`、
`ppt_sharp_*` 等 7~8 个平铺目录，杂乱且引用路径互相漂移。2026-11-18 已全部收敛，
并**二次调整**：pptx 全部平铺在 `D:\ppt\` 根，找 PPT 不用再逐层点目录。

| 类型 | 落点 | 例子 |
|---|---|---|
| `.pptx` 成品 | **`D:\ppt\<YYYYMMDD>-<标题>.pptx`**（平铺在根） | `20261116-三图人像重建技术路线汇报.pptx` |
| PPT 源码工程（slides/assets/DESIGN.md） | `D:\ppt\_src\<同名前缀>\` | `20261116-三图人像重建技术路线汇报/` |
| 配图工程（脚本+成品） | `D:\ppt\figures\<项目>\` | `compare_4methods/`、`da3_human/` |
| 实验结果 | `D:\output\results\<algo>_results\` | `output/results/som_human_results/` |
| 备份/废弃 | `D:\output\_backup\<原名>_<日期>\` | `output/_backup/dup_pptx_20261118/` |

**硬规则（违反即返工）**：

1. **D 盘根目录禁止新建** `*_figures`、`*_report_*`、`*_ppt_*`、`*_assets` 目录。
   要建就建在 `D:\ppt\figures\<项目>\`。
2. **`D:\ppt\` 顶层只允许**：`*.pptx` 散文件、`_src\`、`figures\`、`README.md`。
   禁止再建 `decks\`、`reports\`、`2026\` 之类中间层——平铺是刻意的，
   中间层会让"找 PPT"重新变成点目录。
3. pptx 文件名**必须**带 `YYYYMMDD-` 前缀，否则平铺排序会跳到字母区、跳出时间序。
4. PPT 的 `.slide` 里**不写绝对路径**，图片一律 `<Image src='assets/xxx.png'>` 相对引用
   —— 这是源码工程能整体搬迁而不断渲染的技术前提。
5. **PPT 不放 `D:\output`**，实验产物不放 `D:\ppt`。
6. **配图成品与素材分离**：成品图/脚本进 `ppt/figures/`，原始素材（pairs/raw/cloud 等）
   进 `output/results/<项目>_assets/` —— 素材体积大且是可再生输入。
7. 搬 pptx 时**同步搬 `_src` 目录并保持同名**，只搬一边会导致 `slides/` 与 pptx 内容不一致。
8. 删除前先判 `is_symlink()`（§11 红线的延伸）。

**pptx 移出工程目录不影响 slidep**：slidep 各命令都靠显式 `file` 参数定位 pptx
（`upsert-dsl <file> --dsl-file … --page-index …`），不依赖 cwd，所以
`D:\ppt\*.pptx` + `D:\ppt\_src\<deck>\slides\` 这种分离布局可以正常改版。

**当前已迁移**：22 个历史 pptx（原 `D:\工作文档`）+ 2 个新 deck，共 24 个 pptx / 1.2 GB
全部平铺 `D:\ppt\` 根；5 个 slidep 工程进 `_src\`；7 个 figures 工程（原 `D:\` 根）；
63 个 output 平铺目录（→ `results/` 57 项 + `_backup/` 8 项）。迁移时路径引用已批量改写，
改写脚本为一次性脚本（不入库）。

