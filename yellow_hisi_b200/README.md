# 黄区 B200 服务器使用与协作约束

> **本目录只描述黄区 B200 这一台服务器。** 它和蓝区 H100 集群（`canada_h100/`）、本机 WSL（各算法 `README_wsl.md`）是三个互不相通的环境，路径、环境、验证状态**一律不能互相套用**。
>
> 目录名三段的含义：`yellow`（黄区，单向网络）+ `hisi`（项目代号）+ `b200`（NVIDIA B200）。**只服务这一台机器**，不承担"黄区通用"的角色——将来若接入别的黄区机器，另开一个目录（如 `yellow_xxx_<型号>/`），不要把两台机器的知识混进同一份文档。
>
> 🔒 **核心事实：AI 无法接触这台机器。** 不是"没网"，而是**单向网络**（可拉取、禁止上传）+ 无凭据 + AI 不知道地址。所有命令由峰哥本人在服务器上手动执行，所有输出靠峰哥贴回来。本目录的脚本，AI 只能在**本机写好并 commit**，由峰哥 push → 服务器 pull → 手动运行。

> 🆘 **在这台机器上遇到问题，直接输入 `codeagent`，交给黄区本地 AI（DeepSeek-v4.1-Flash）解决。**
> 它跑在黄区内部，能直接读这台机器的实时状态、日志和环境，比"贴回来再由外部 AI 判断"快得多。
> 本目录文档是给人和外部 AI 看的约定，**实时故障排查优先找 `codeagent`**。

## E1命令（常用命令）

```bash
cd ~/w00950754/media_code/yellow_hisi_b200
git pull                     # 拉最新脚本
tmux new -t finesplat        # 创建 tmux
tmux attach -t finesplat     # 进入 tmux

♻️bash 00_p_precheck.sh        # 全量自检 11 段，上机第一件事
♻️bash 01_p_probe.sh           # 紧凑探针，贴回 VERDICT 一行
♻️bash 02_p_probe2.sh          # GPU 可见性 / conda / 可用源
♻️bash 03_p_conda_cuda.sh      # conda 能否装 CUDA ≥ 12.8
♻️bash 04_p_gaps.sh            # pypi / vlfeat / github / gcc 四项
♻️bash 05_p_stage.sh           # 手动资源归位，贴回 STAGE 一行
♻️bash 06_p_transforms.sh      # 判 DL3DV 坐标系口径，贴回 TFM 一行（会写 verdict 文件）
♻️bash 07_p_convert_dl3dv.sh   # 数据转换，贴回CONVERT 汇总，自动读 06 的 verdict
♻️bash 08_p_env_probe.sh       # 探已有 env

♻️bash 10_setup_env_2xplat.sh      # 复用 finesplat env + 补 3 个依赖，不编 gsplat
♻️bash 11_fetch_repos_weights.sh   # 打补丁 + 补权重 + VGG19 校验
♻️bash 12_verify_env.sh            # 真跑 sm_100 kernel + 薄壳注册自检（占 GPU）
♻️bash 13_gate_checks.sh           # 起训前四道硬门（占 GPU，门 4 读真 batch）
🚀bash 14_smoke_200.sh             # 200 步冒烟，测 s/step 与显存峰值 → 定 batch

# 正式 85K 训练 2 卡（有效 batch = 2 × BATCH）
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_BATCH=2 \
HISI_B200_GPUS=4,5 \
bash 15_formal_85k.sh

# 正式 85K 训练 4 卡（有效 batch = 4 × BATCH）
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_BATCH=2 \
HISI_B200_GPUS=3,4,5,6 \
bash 15_formal_85k.sh

🔍bash 16_plot_curve.sh         # 画训练曲线（自动找最新日志；训练中也能跑）
🔍bash 17_eval_abc.sh           # 画重建模型渲染图像对比（默认占用0卡）
🔍bash 18_export_ply.sh         # 导出重建模型ply
```

> ✅ **输出按卡数与 batch 自动隔离**（2026-12-11 补）：
>
> | 产物 | 路径 | 原实现 |
> |---|---|---|
> | ckpt | `$OUT_DIR/{N}gpu_b{B}/ckpt_formal` | 固定 `ckpt_formal` → **静默覆盖** |
> | yaml | `$OUT_DIR/{N}gpu_b{B}/yaml/exp448_formal_{N}gpu_b{B}.yaml` | 固定 `exp448_formal.yaml` → 覆盖后无法回溯配置 |
> | log / dmon | `$OUT_DIR/{N}gpu_b{B}/logs/formal_<时间戳>.log` | 本来就带时间戳 ✅ |
>
> ⚠️ ckpt 目录**不能**加时间戳 —— 官方 `save_checkpoint`（`training_utils.py:241`）
> 写死 `ckpt_{cur_step:016}.pt`，目录名变了断点恢复就找不到；
> 且 `train.py:250` 是 `resume_ckpt or checkpoint_dir`，目录非空会误加载旧模型。
> 所以 ckpt 按**配置**隔离，log/dmon 按**时间**隔离。
>
> ⚠️ 若显式给 `HISI_B200_OUT_DIR`，隔离由你自己负责。
> `nproc` 按 `HISI_B200_GPUS` 自动算，卡号只放这里、不进配置。
> 🎛️ **换卡**（2026-12-14 加）：默认 4,5 被别人占了时用前缀
> `HISI_B200_GPUS=0,1 bash 14_smoke_200.sh`；14/15 号启动前会打全卡占用表、
> 校验卡号存在且无重复，所选卡已占 >5 GiB 给警告。
>
> ⚠️ **断点恢复时卡数与 batch 必须一致**（目录名含 `{N}gpu_b{B}`）。
> 换卡数会指向空目录 → 报「恢复失败，拒绝启动」—— 这是有意的：
> 从 2 卡 ckpt 恢复到 4 卡，有效 batch 变了，optimizer 状态与步数语义都变，静默允许很危险。

> ⛔ **`10b_setup_env_from_scratch.sh` 已废弃**（2026-12-11）—— 它无条件
> `pip install torch torchvision`，会**毁掉** `finesplat` env 里那个已验证的 gsplat
> （torch 一换，`.so` 的 ABI 就崩）。仅保留作从零建的参考。
> ✅ **10 号的核心保障**：装依赖前记录 torch/torchvision/numpy/gsplat 版本 + `.so` 指纹，
> 装完**逐项复核**，被改动就拒绝继续（pip 的依赖解析会"顺手"换 torch）。
>
> ⚠️ **卡号只放 `HISI_B200_GPUS`**，不进脚本/配置（卡号会变）。
> 默认 4,5 被别人占了就换卡：`HISI_B200_GPUS=0,1 bash 14_smoke_200.sh`。
>
> ⚠️ **有效 batch 口径**（官方 `train_update_dynamic.yaml:52-54` 实取）：
>
> ```yaml
> num_views:          [6, 12, 24, 32]
> batch_size_per_gpu: [4,  2,  1,  1]
> ```
>
> 这是**按视角分桶的数组**，**没有 10 视角档**。官方 8 卡有效 batch：
> 6 视角=32 / 12 视角=16 / 24 视角=8 / 32 视角=8。
>
> 本实验是 **10 视角**，**无官方对应档**，最近的是 12 视角档（官方 8 卡 = 16）。
> **不可说「同 85K 步等价」** —— 报告必须写明实际有效 batch。
>
> 🔴 旧文档写的「官方 `batch_size_per_gpu: 8`（8 卡 = 64）」**是错的** ——
> 官方没有 `8` 这个值，最大是 4（6 视角桶）。已纠正。

## E2命令（第二轮对照实验常用命令）

> 方案：`finesplat/ABLATION_448_P8_GPP64_NEXT_ROUND.md`。第一轮 4gpu_b2
> （85K，lr 2e-5 / warmup 0 / ckpt 5000 / uniform target）已跑完且确认 **8K 达最小后一路上升崩盘**。
> 第二轮改「机制变量」：lr / warmup / ckpt 频率（E1），或加 target 采样（E2/E3）。
> **环境、数据、权重、补丁全没变 → 大部分脚本不需要重跑。**

### 重跑判定表

| 脚本 | 重跑？ | 原因 |
|---|---|---|
| `00_p` ~ `08_p` 全部探针 | ❌ | 机器 / conda / CUDA / 数据口径 / env 都没变（换机器才需要） |
| `10_setup_env_2xplat.sh` | ❌ | env 不变，E1/E2/E3 都不需要新依赖 |
| `11_fetch_repos_weights.sh` | ❌ | 补丁已打过且幂等；15 号起训前会复核 8 个补丁标记，缺失会拦 |
| `12_verify_env.sh` | ❌ | env 验证过一次即可 |
| `06_p` / `07_p` | ❌ | 数据已转好，`HISI_B200_DATA_LIST` 清单已产出 |
| `13_gate_checks.sh` | ✅ **必须** | yaml 变了（lr/warmup/ckpt/target），重新过四道门（E2/E3 时门 4 要先改，见下面 checklist） |
| `14_smoke_200.sh` | ✅ **建议** | lr/warmup 变了，200 步验证新配置不崩（成本低）；14 号已支持同通道 override。⚠️ **必须换新 OUT_DIR**（旧 smoke 目录有第一轮产物会误加载，14 号已加空目录防护） |
| `15_formal_85k.sh` | ✅ **必须** | 核心训练；**必须显式给新 `HISI_B200_OUT_DIR`**（见下） |

### ⚠️ OUT_DIR 必须换新（关键，不换会被 15 号拦）

15 号默认 OUT_DIR 是 `exp448/{N}gpu_b{B}`。第二轮若卡数/batch 不变（仍 `4gpu_b2`），
默认会指向**第一轮同目录** → 「首次启动必须空目录」检查拦截（防覆盖，有意设计）。
所以第二轮必须显式给（⚠️ 写字面量路径，别内联 `$HISI_B200_MODEL_DIR`——
执行 shell 里变量为空会展开成半截路径，见 override 通道表后的说明）：

```bash
HISI_B200_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e3      # E3（本轮实际跑）
# 备查：.../exp448/4gpu_b2_e1                              # E1（E3 失败回退用）
```

### 第二轮 override 通道（2026-12-12 新增，14/15 号同通道）

| 变量 | 默认 | 说明 |
|---|---|---|
| `HISI_B200_LR` | 空=基线 `2e-5` | E1 用 `1e-5`（线性缩放推导见方案 §2） |
| `HISI_B200_WARMUP` | 空=基线 `0` | 建议 `2000`（2Xplat 原生支持，`training_utils.py:110-138`，**不需补丁**） |
| `HISI_B200_CKPT_EVERY` | `5000` | E1 用 `2000`（第一轮峰值 6700 被 5000 档漏掉） |
| `HISI_B200_TARGET_SELECT` | 空=基线 `uniform` | E2/E3 用 `random`（⚠️ 需先完成下面 checklist） |
| `HISI_B200_CFG_SRC` | 基线 `exp448_p8_gpp64_2xplat.yaml` | **E4 用 depth3x yaml**（2026-12-14 新增；误配基线 + 80 号产物会把 28 层随机层静默丢弃） |
| `HISI_B200_MIGRATED_CKPT` | `…/exp448/stage1_448_p8_gpp64.pt` | **E4 用 80 号产物** `stage1_448_p8_gpp64_depth3x.pt`（42 层初始 ckpt） |

> ⚠️ **命令示例里的 OUT_DIR 为什么写字面量路径不写 `$HISI_B200_MODEL_DIR/...`**：
> 命令行内联的 `$VAR` 是在**执行命令的 shell** 里展开的——那个 shell 没 source
> `_paths.sh`，变量为空，展开成 `/exp448_smoke_e3` 这种**半截路径**传给脚本，
> mkdir 建根目录下目录直接 Permission denied（2026-12-12 峰哥实测报错）。
> 脚本内部的 `$HISI_B200_MODEL_DIR` 不受影响（脚本自己 source `_paths.sh` 有默认值），
> 坑只在命令示例的内联展开。所以示例统一写 `~/w00950754/model/...` 字面量，
> 与 `HISI_B200_DATA_LIST=~/w00950754/...` 同款风格。**你要自定义 OUT_DIR 时**
> 也照此：写完整字面量路径，别内联 `$HISI_B200_MODEL_DIR`。

### E1（备查：E3 失败后单变量对照才用）

> 📌 **本轮实际决策（2026-12-12）**：诊断判定 R1（R1 命中 2 项：collapse、loss_rise；
> R2 命中 1 项：depth_collapse），规则输出建议 E1；**峰哥人工决策走 E3**——
> depth_collapse 是最直接的几何证据，命中说明作弊几何已实际发生，只改 lr/warmup
> 会保留自重建作弊自由度。**本轮实际跑 E3**（完整命令在下方 checklist 之后），
> E1 完整命令已删避免找错。决策论证留痕见方案文档 §5.3。
>
> E1 备查（E3 失败回退用）：命令与 E3 完全相同、只改两处——**去掉**
> `HISI_B200_TARGET_SELECT=random`（13/14/15 号都去掉），**OUT_DIR 后缀** `_e3` 改
> `_e1`（`exp448_smoke_e1` / `exp448/4gpu_b2_e1`）。13 号门 4 不带 TARGET_SELECT 时
> 默认 uniform 模式，正是 E1 要验证的语义；14 号冒烟注释里「14 号不改 resume_ckpt，
> 旧 smoke 目录有产物会误加载旧模型」的防护说明对 E1/E3 同样适用。

### E2/E3 前置 checklist（target 改 random 前必做）

- [x] `finesplat/01g_check_exp448_2xplat_config.py` 断言 15（原 line 407-408，现「10. 采样语义」段）：
      已放宽为「input 恒 uniform；target ∈ {uniform(E1), random(E2/E3)}，random 打警告」
      （2026-12-12 完成，本机三场景验证：uniform 60/60 过、random 过带警告、非法值拦）
- [x] `yellow_hisi_b200/13_gate_checks.sh` 门 4（line 307 起）：
      已按 `HISI_B200_TARGET_SELECT` 参数化（2026-12-12 完成）。
      uniform 模式保持 `sorted(input)==sorted(target)`；random 模式 override cfg 后断言
      「target ⊆ input 窗口 + 交集 <10 + 交集帧内容一致（无交集 12.7% 概率正常跳过）」。
      断言分支本机单测全对；真 batch 端到端需黄区跑 13 号验证。
- [ ] 改完 push → 黄区 pull → 才能跑 `HISI_B200_TARGET_SELECT=random`（待峰哥执行）

⚠️ **E2/E3 口径变化**：train loss/PSNR 变为「部分 held-out」混合口径，
**与第一轮曲线不可逐点比**。这正是第一轮选 uniform 的理由（推翻的是有意的
历史设计，见方案 §6.3）。

📊 **random target 的 context/target 重叠率**（2026-12-12 蒙特卡洛 1 万次验证，
seed=777，total=400 帧）：random 从候选窗口（补丁内插 `(40,75)`，窗口长
N∈[41,76]）无放回抽 10 帧，与 uniform input 重叠期望 = 100/N ≈ **1.77/10 帧
（17.7%）**，即 **~82.3% target 是未输入的新视角**。分布：0 帧 12.7%、1 帧
31.0%、2 帧 31.1%、3 帧 18.1%、4 帧 5.7%。⚠️ `(40,75)` 是内插设定非官方实测值。
这是预期行为，不是采样 bug。

## E3 命令（本轮实际决策走这个；先完成上面 checklist 再跑）

```bash
cd ~/w00950754/media_code/yellow_hisi_b200
git pull                     # 拉到改完 gate 的最新代码

# ① 四道门（必须重跑；⚠️ 必须带 TARGET_SELECT=random —— 13 号门 4 按它参数化：
#    不带时默认跑 uniform 模式（验证基线 yaml 自重建语义），带了才 override cfg
#    验证 random 真实采样：target ⊆ 窗口 + 交集 <10 + 交集帧内容一致）
♻️HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_TARGET_SELECT=random \
bash 13_gate_checks.sh

# ② 冒烟（建议重跑：lr/warmup/random 三重变化下 200 步验证不崩）
#    ⚠️ 新 OUT_DIR（exp448_smoke_e3），14 号空目录防护会拦旧目录
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_OUT_DIR=~/w00950754/model/exp448_smoke_e3 \
bash 14_smoke_200.sh

# ③ 正式 85K（4 卡，有效 batch = 4×2=8，新 OUT_DIR）
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_BATCH=2 HISI_B200_GPUS=3,4,5,6 \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_CKPT_EVERY=2000 \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e3 \
bash 15_formal_85k.sh

# ④ 曲线与评测
🔍bash 16_plot_curve.sh    # 按 mtime 自动找最新日志（E3 的 logs/ 最新，不用改）

# 17 号默认已指向 E3 目录（4gpu_b2_e3/ckpt_formal，2026-12-14 改），裸跑即评 E3。
# 🔴 2026-12-15 峰哥定：**取消「C 主点」概念**（写死 80K 主点会让训练中途无法评测）。
#   所有 C 类点平权，按 ABC_STEPS 选档位：
#     · 不设          → 自动取目录里**最新且完整**的 ckpt（跳过 0 字节 / 刚落盘 <120s）
#     · ABC_STEPS=…   → 只评这些步数；**不存在的档位跳过并警告，不 die**
#     · ABC_CKPT_C=…  → 指定单个权重文件（兼容旧用法，优先级最高）
#   ⚠️ ABC_MAIN_STEP / ABC_EXTRA_STEPS 已废弃（仍可用但会打警告；max 等价「不设」）。
#   要评第一轮时加 ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2/ckpt_formal
🔍bash 17_eval_abc.sh                              # 自动取最新完整 ckpt
🔍ABC_STEPS=10000,40000,80000 bash 17_eval_abc.sh  # 训练中途看效果：指定档位
```

⚠️ E3 的 train 曲线口径：~82.3% held-out 混合（见上面重叠率），与第一轮自重建
曲线**不可逐点比**；best ckpt 判定须切 eval 指标（方案 §8 风险清单）。

## E4 命令（MVP 加深×3 = 42 层，方案 ABLATION_448_P8_GPP64_DEPTH3X.md）

> E3 已闭合（C80K PSNR 不降 + FLOPs 21%），E4 验证加深几何收益。
> **变量只有层数**：其余配方与 E3 完全一致（lr 1e-5 / warmup 2000 / random / batch 4卡×2）。
> ⏱️ **步数 120K**（2026-12-14 峰哥定：85K→120K 跑满 cosine horizon；train_steps=120000 不动
> → 前 80K 的 lr 曲线与 E3 完全一致，C80K 对照链不丢；200K 否决理由见方案 §2 变更记录）。
> 判定：heldout PSNR ≥ E3 C80K + 0.3dB（方案 §5）。
> 🎛️ **换卡**（2026-12-14 加）：默认 4,5 被别人占了时用 `HISI_B200_GPUS=0,1` 前缀，
> 脚本启动前会打全卡占用表并校验卡号（14/15 号同款）。

```bash
cd ~/w00950754/media_code/yellow_hisi_b200
git pull                     # 拉到 80 号 + depth3x yaml + CFG_SRC override

# ① 产出 42 层初始 ckpt（一次性，CPU 即可，几分钟）
#    三项自检硬门：missing==预期新增集合、源键逐位一致、新增层非零非复制
# ⚠️ 别用 source _conda.sh：它**只定义 hq_* 函数、不执行 ensure**，conda activate
#    这个 shell 函数还不存在 → 必失败（脚本内部走 hq_conda_activate 才没事）。
#    手动步骤按峰哥 2026-12-14 实测写法：
♻️source ~/miniconda3/etc/profile.d/conda.sh && conda activate finesplat
# ⚠️ --repo 是 code 子目录（CODE_ROOT=$_HISI_ROOT/code），不是 ~/w00950754/2Xplat：
♻️python ../finesplat/80_depth3x_init_ckpt.py \
    --repo ~/w00950754/code/2Xplat \
    --cfg ~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml \
    --src ~/w00950754/model/exp448/stage1_448_p8_gpp64.pt \
    --dst ~/w00950754/model/exp448/stage1_448_p8_gpp64_depth3x.pt \
    --seed 777 --verify

# ② 四道门（与 E3 同款；门 4 验 random 采样语义，与层数无关）
♻️HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_TARGET_SELECT=random \
bash 13_gate_checks.sh

# ③ 冒烟（默认 batch 1 探显存：42 层 activation ≈ transformer 部分 ×3）
#    ⚠️ 若 batch 1 也 OOM → 单样本放不下，回报 AI（勿直接降正式 batch 硬跑）
#    ⚠️ MIG_CKPT 指 80 号产物、CFG_SRC 指 depth3x yaml —— 缺一则 28 层随机层静默丢弃
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_GPUS=2,3 \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/stage1_448_p8_gpp64_depth3x.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448_smoke_e4 \
bash 14_smoke_200.sh

# ④ 正式 120K = 跑满 cosine horizon（4 卡，有效 batch = 4×2=8，新 OUT_DIR）
#    ⚠️ 120K → 约 60 个 ckpt（42 层单个比 E3 的 5.0 GB 更大），先 df -h 确认输出盘
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_BATCH=2 HISI_B200_GPUS=0,2,3,6 \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_STOP_STEPS=120000 HISI_B200_CKPT_EVERY=2000 \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/stage1_448_p8_gpp64_depth3x.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e4 \
bash 15_formal_85k.sh

# ⑤ 曲线与评测（17 号 ABC_CKPT_DIR 指 E4 目录；ABC_STEPS 列要看的档位）
🔍bash 16_plot_curve.sh
🔍ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e4/ckpt_formal \
ABC_STEPS=10000,40000,80000,120000 \
bash 17_eval_abc.sh
```

## E5 命令（三级联 CascadeTwoExpert = 3×14 层 P3 特征注入，方案 ABLATION_448_P8_GPP64_CASCADE.md）

> 🔴 E4 已判负归档（B004 −0.1909dB，未达 +0.3dB），E5 走级联路线（§3 全焊死）。
> **新增开关 `HISI_B200_ENTRY=cascade`**：一个 env 同时驱动 13 号注册（12→12b）
> 与 14/15 号 class_name（KC→CascadeTwoExpert）；不设则行为与 E3/E4 完全一致。
> 初始 ckpt 由 81 号生成（m1=E3 C80K 冻结、m2/m3=迁移产物、proj 随机），
> 12b 自检已在本机全过（602 键、6 项冻结集合、注入形状冒烟）。
> 判定：heldout PSNR ≥ E3 C80K + 0.3dB，且与 E4 C80K 并排（方案 §6）。

```bash
cd ~/w00950754/media_code/yellow_hisi_b200
source ~/miniconda3/etc/profile.d/conda.sh && conda activate finesplat

# ① E5 初始 ckpt：三段部分载（m1=E3 C80K、m2/m3=迁移产物、proj 随机）
#    ⚠️ 官方 ckpt 命名是 ckpt_{step:016}.pt（training_utils.py:250），不是 step_*
#    🔴 2026-12-15 维度 bug 修复：proj 输出维度从 dim2(512) 改为 dim3(1024)
#    （x₂ 已被 resize_block2 升维到 dim3，2Xplat model.py:831）——
#    **若你之前已跑过 81 号，旧产物 proj weight 是 (512,1024)，与新 Linear(1024,1024)
#    形状不匹配，必须重跑本步重新生成。**
♻️python ../finesplat/81_cascade_init_ckpt.py \
  --m1-src ~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
  --m23-src ~/w00950754/model/exp448/stage1_448_p8_gpp64.pt \
  --dst ~/w00950754/model/exp448/stage1_448_p8_gpp64_cascade.pt \
  --seed 777 --verify

# ② 13 号门（与 E3/E4 同款，random target 检查走 TARGET_SELECT override）
♻️HISI_B200_TARGET_SELECT=random bash 13_gate_checks.sh

# ③ 冒烟（探 s/step 与显存峰值——三段显存 ≈2× 单模型【推测】，batch 实测定）
#    HISI_B200_ENTRY=cascade 让 13 号注册 12b、class_name 指向 CascadeTwoExpert
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_GPUS=2,3 HISI_B200_ENTRY=cascade \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/stage1_448_p8_gpp64_cascade.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_cascade.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/exp448_smoke_e5 \
bash 14_smoke_200.sh

# ④ 正式 120K = 跑满 cosine horizon（4 卡 batch=2 有效=8，新 OUT_DIR）
#    ⚠️ 三段算力 ≈2.3× s/step【推测】，墙钟 ≈E3×2.3；120K → 约 60 个 ckpt 先 df -h
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_BATCH=2 HISI_B200_GPUS=0,2,3,6 HISI_B200_ENTRY=cascade \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_STOP_STEPS=120000 HISI_B200_CKPT_EVERY=2000 \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/stage1_448_p8_gpp64_cascade.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_cascade.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e5 \
bash 15_formal_85k.sh

# ⑤ 曲线与评测（17 号 ABC_CKPT_DIR 指 E5 目录；主点 C80K + C120K 观察加深收敛形态）
#    🔴 必须带 HISI_B200_ENTRY=cascade：70 号按它选 12b 注册器（Cascade），
#    否则构造 14 层 KC 被 unexpected 硬门拦；A 点（官方 ckpt）恒用 KC 不受影响。
#    ⚠️ B 点地址换成 81 产物（cascade 未训练，方案 §5 的 B 点定义）：
🔍bash 16_plot_curve.sh
🔍HISI_B200_ENTRY=cascade \
ABC_CKPT_B=~/w00950754/model/exp448/stage1_448_p8_gpp64_cascade.pt \
ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e5/ckpt_formal \
ABC_STEPS=10000,40000,80000,120000 \
bash 17_eval_abc.sh
```

## E6 命令（Hypersim 数据转换 + 深度监督训练，方案 ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md）

> 🔵 2026-12-17：数据验收已闭环（21 号 VERDICT WARN 6/7 PASS，depth=RAY_DISTANCE，
> 唯一 WARN=下载缺口已定性），进入转换阶段。
> 数据目录 `~/w00950754/dataset/Hypersim_incomplete`（314 场景残缺版先用；
> 完整版下载中约一周，缺的 143 场景暂不补）。

```bash
cd ~/w00950754/media_code/yellow_hisi_b200
git pull                     # 拉到 finesplat/81、82 + 22 号薄壳

# ① 转换 + 验收（hdf5→npy + json + split_report.csv + scale_report.csv；
#    IO 重活，预计 15-30 分钟；脚本启动时自动 cp 快照到 logs/ 防边读边改）
♻️bash 22_convert_hypersim.sh
# 贴回 82 号的 VERDICT 汇总段（尺度 worst 值 + 视差 med/max + 近静止候选）
#    🔴 82 号主判据（2026-12-17 改）= d_n<1 占比（≥0.9 FAIL / ≥0.5 WARN）；旧 p5/p95 只作参考。
#    黄区首跑实测：位置极差 med 8.9 m（40–75 帧窗口基线 ≈9 m）→ d_n 整体偏低，属 §3.3 已知风险。
#    处置顺序：先按现窗口冒烟看 depth_mae_m 是否下降；不降再缩短窗口：
#      窗口只是训练期采样参数，不影响 81 的 json/npy → 直接用 82 复验（秒级）：
#      python ../finesplat/82_check_scale_alignment.py --out ~/w00950754/dataset/Hypersim_e6_converted \
#        --window-min 10 --window-max 30
#      选定后把同值写进 E6 yaml 的 data.window_min_dist / window_max_dist（取消注释）
#    ✅ 2026-12-17 决定：两种窗口都测过（40–75：d_n 中位 1.53 / 占比 0.20；10–30：2.10 / 0.09 但 p95 冲到
#      1280 > max_dist），**E6 保持 40–75**，不启用 window_* 键；4 条 FAIL 轨迹（<1%）不处理。
#      GT ≥ 0.95·max_dist 的像素已在 loss 中判无效（12d）。

# ② json/report 有改动需重建时用（不重转 npy，秒级）
♻️HISI_B200_CONVERT_REPORT_ONLY=1 bash 22_convert_hypersim.sh

# ③ 重跑 11 号打 E6 数据侧补丁（幂等：已打过会显示「已打过」）
#    补丁 = patches/2xplat_exp448_depth_supervision.patch：dynamic_dataset 深度加载 + train.py 三键透传
#    以 data.depth_mode=on 为开关，E3/E5/E7 的 yaml 不含该键 → 数据路径与原版逐键相同
#    ⚠️ VGG19 .mat（548MB）黄区直连 vlfeat.org 极慢：手动下到 ~/w00950754/dataset/ 后，
#       11/14/15 号会自动复制到 2Xplat/pretrained_weights/（仓内已有完整文件则不动）
#    ⚠️ 若之前在 yellow_hisi_b200/ 目录下误触发过隐式 wget，删掉残留：
#       rm -rf ~/w00950754/media_code/yellow_hisi_b200/pretrained_weights
♻️bash 11_fetch_repos_weights.sh 2>&1 | tee ~/11_e6_$(date +%Y%m%d_%H%M).log
#    ⚠️ 2026-12-18：11 号新增补丁 [exp448-depth-erosion2]（深度边缘单侧腐蚀，默认 1 px，方案 §11.2）。
#       重跑 e6mix 之前**必须**重跑 11 号；14/15 号会检查该标记。
# 贴回补丁段：应看到「2xplat_exp448_depth_supervision.patch 已打过/已打（2/2 个标记）」

# ④ 13 号门：门 2 跑 E6 两键断言（12.6：depth_mode=on 且 weight>0、清单 json 带可读 depth_path）
♻️HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml \
HISI_B200_DATA_LIST=~/w00950754/dataset/Hypersim_e6_converted/lists/train.txt \
HISI_B200_TARGET_SELECT=random \
bash 13_gate_checks.sh

# ⑤ 冒烟（5K 步；ENTRY=depth 注册 12d 薄壳 DepthSupervisedTwoExpert，class_name 自动改写）
#    开训前 14/15 号会跑 12d 自检（dist 反推 / NaN 掩码 / 米制 / 梯度回传），不过就停。
#    🔴 看日志里的 🧪 [E6 grad] 行：ratio = ‖∂depth_loss/∂dist‖ / ‖∂l2_loss/∂dist‖（weight=1 口径）
#       ratio 是 xyz 节点上深度梯度 / RGB 梯度的范数比（weight=1）。取 DEPTH_W ≈ (0.1–0.3)/ratio
#       ——深度梯度为 RGB 的 0.1–0.3 倍即可，同量级会在 grad clip=1.0 下挤占 RGB。记入 EXPERIMENTS.md
#    ✅ 2026-12-17 黄区 200 步短冒烟实测：ratio=1e-4～4e-4 → **DEPTH_W=1000**（深度梯度≈RGB 的 0.1–0.4 倍）
#    ⚠️ 看 step 1 的 lr ≈ 0、step 2000 ≈ 1e-5（方案 §6 验证点；否则 reset_training_state 未生效，停下）
#    ⚠️ opacity_bias 保持 +4（方案 §12）：step 0 的 alpha_mean/alpha_sat 应与 E3 C80K 一致，不一致 = 暖启被扰动
🚀HISI_B200_DATA_LIST=~/w00950754/dataset/Hypersim_e6_converted/lists/train.txt \
HISI_B200_GPUS=4,5 HISI_B200_ENTRY=depth \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_SMOKE_STEPS=5000 \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/exp448_smoke_e6 \
bash 14_smoke_200.sh

# ⑥ 正式 120K = 跑满 cosine horizon（与 E5 同款 schedule；E3 C80K 只载权重、step 从 0）
#    🔴 HISI_B200_DEPTH_W 按 ⑤ 冒烟结果填（不要沿用 1.0）；batch 与 E3 一致 = 2/卡
🚀HISI_B200_DATA_LIST=~/w00950754/dataset/Hypersim_e6_converted/lists/train.txt \
HISI_B200_BATCH=2 HISI_B200_GPUS=0,2,3,6 HISI_B200_ENTRY=depth \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_STOP_STEPS=120000 HISI_B200_CKPT_EVERY=2000 \
HISI_B200_DEPTH_W=1000 \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e6 \
bash 15_formal_85k.sh 2>&1 | tee ~/formal_e6_$(date +%Y%m%d_%H%M).log

# ⑦ TensorBoard（13 号桥默认开，event 落在 OUT_DIR/tb；黄区本机浏览器打开 http://localhost:6006）
🔍tensorboard --logdir ~/w00950754/model/exp448/4gpu_b2_e6/tb --port 6006
#    曲线：train/lr（step1≈0 → step2000≈1e-5）、train/l2_loss、train/psnr、
#          train/depth_loss、train/depth_mae_m（米）、train/depth_delta1、train/depth_valid_frac；
#          冒烟另有 train/depth_grad_norm / train/l2_grad_norm_at_xyz（每 20 步一点）
#    ⚠️ 训练 env 没装 tensorboard → 桥自动跳过（日志 ⚠️）：
#       ~/miniconda3/envs/finesplat/bin/pip install tensorboard   然后重跑

# ⑧ 曲线 + 17 号评测（DL3DV heldout 20 场景；D40K/80K/120K 三点看遗忘；Hypersim test 重建另评）
#    E6 ckpt 与 KC 同构、推理不走 depth 代码 → 17 号**不需要** HISI_B200_ENTRY=depth。
#    B 点显式指 E3 C80K，和 C 点并排就能直接读出「相对起点的遗忘/变化」。
🔍bash 16_plot_curve.sh
🔍ABC_CKPT_B=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e6/ckpt_formal \
ABC_STEPS=40000,80000,120000 \
bash 17_eval_abc.sh

# ⑨ 几何评测（PSNR 对几何不敏感——窗口内插值基线小，深度错了像素几乎不动；这里直接测几何）
#    B 点 = E3 C80K，与 D 各档位并排（ABC_STEPS 复用）
#    90 号 Hypersim test（有 GT）：target 视角渲染深度误差 = 未被监督视角的 3D 一致性（核心证据）
#    91 号 DL3DV test（无 GT）：跨视角 z 深度一致性 + dist 变异系数（几何能否迁移到真实数据）
#    ⚠️ 不需要 HISI_B200_ENTRY=depth（推理路径不碰 depth 代码）；先 GEOM_LIMIT=3 小试再全量
🔍GEOM_LIMIT=3 bash 23_eval_e6_geometry.sh 2>&1 | tee ~/e6_geom_$(date +%Y%m%d_%H%M).log
🔍bash 23_eval_e6_geometry.sh 2>&1 | tee ~/e6_geom_$(date +%Y%m%d_%H%M).log
# 贴回两个汇总表（输入 MAE / target MAE / δ<1.25 / floater / dist cv / PSNR；括号内 = 相对 B 的差）

# -----------------------------------------------------------------------------------

# ⑩ 混合臂 E6-mix → **e6mix2 重跑**（2026-12-18）
#    背景：E6-pure（纯 Hypersim）几何改善[target 深度 −33%、DL3DV 一致性 −32%] 但 DL3DV PSNR −2.6 dB → 转混合；
#    首轮 e6mix 用的是旧的双侧腐蚀（细长物体被整条排除监督），停掉，改单侧腐蚀后重跑为 e6mix2。
#    配方：E3 C80K 暖启 + DL3DV/Hypersim 各半 + 深度 loss（w=1000，只作用于 Hypersim 样本）+ 其余同 ⑥。
#    ⚠️ OUT_DIR 必须是新目录 e6mix2：15 号见旧目录有 ckpt 会自动续跑，不能复用 4gpu_b2_e6mix。
#
# ── 0) 重打补丁（必做：11 号新增 [exp448-depth-erosion2] 单侧腐蚀；14/15 号会检查标记）──
♻️bash 11_fetch_repos_weights.sh 2>&1 | tee ~/11_e6mix2_$(date +%Y%m%d_%H%M).log
#    贴回补丁段：应看到 2xplat_exp448_depth_erosion2.patch「已打（1/1 个标记）」
#
# ── 1) 混合清单（已生成过则跳过；Hypersim 占比 0.5，行数比 = 样本比）──
♻️python ../finesplat/92_build_mix_list.py \
--dl3dv ~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
--hypersim ~/w00950754/dataset/Hypersim_e6_converted/lists/train.txt \
--out ~/w00950754/dataset/Hypersim_e6_converted/lists/train_mix.txt \
--hs-frac 0.5
#    期望输出：DL3DV 7880 行，Hypersim 395 行×20 → 15780 行，Hypersim 占比 0.501
#
# ── 2) 13 号门（CFG_SRC=E6 yaml，DATA_LIST=混合清单；门 2 的 01g 12.6 会找第一个带深度的 json）──
♻️HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml \
HISI_B200_DATA_LIST=~/w00950754/dataset/Hypersim_e6_converted/lists/train_mix.txt \
HISI_B200_TARGET_SELECT=random \
bash 13_gate_checks.sh
#
# ── 3) 短冒烟 200 步（可选但建议：确认四个 depth 键、ratio 量级、s/step；新 OUT_DIR）──
🚀HISI_B200_DATA_LIST=~/w00950754/dataset/Hypersim_e6_converted/lists/train_mix.txt \
HISI_B200_GPUS=0,2,3,6 HISI_B200_ENTRY=depth \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_SMOKE_STEPS=200 HISI_B200_DEPTH_W=1000 \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/exp448_smoke_e6mix2 \
bash 14_smoke_200.sh 2>&1 | tee ~/smoke_e6mix2_$(date +%Y%m%d_%H%M).log
#
# ── 4) 正式 120K（e6mix2；DEPTH_W=1000；depth_erode_px=1 在 yaml 里）──
#    ⚠️ 2026-12-18 重跑用新目录 e6mix2（首轮 e6mix 是双侧腐蚀版；15 号见旧目录有 ckpt 会自动续跑，别复用）
🚀HISI_B200_DATA_LIST=~/w00950754/dataset/Hypersim_e6_converted/lists/train_mix.txt \
HISI_B200_BATCH=2 HISI_B200_GPUS=0,2,3,6 HISI_B200_ENTRY=depth \
HISI_B200_LR=1e-5 HISI_B200_WARMUP=2000 HISI_B200_TARGET_SELECT=random \
HISI_B200_STOP_STEPS=120000 HISI_B200_CKPT_EVERY=2000 \
HISI_B200_DEPTH_W=1000 \
HISI_B200_MIGRATED_CKPT=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
HISI_B200_CFG_SRC=~/w00950754/media_code/finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml \
HISI_B200_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e6mix2 \
nohup bash 15_formal_85k.sh > ~/formal_e6mix2_$(date +%Y%m%d_%H%M).log 2>&1 &
#    TensorBoard：tensorboard --logdir ~/w00950754/model/exp448/4gpu_b2_e6mix2/tb --port 6006
#
# ── 5) 评测（D40K 出来即可先评；通过条件：DL3DV PSNR 回到 E3 C80K ±0.3 dB，且几何改善保持）──
🔍ABC_CKPT_B=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt \
ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e6mix2/ckpt_formal \
ABC_STEPS=40000,80000,120000 bash 17_eval_abc.sh
🔍HISI_B200_E6_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e6mix2 \
ABC_STEPS=40000,80000,120000 bash 23_eval_e6_geometry.sh 2>&1 | tee ~/e6mix2_geom_$(date +%Y%m%d_%H%M).log
🔍HISI_B200_E6_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e6mix2 \
ABC_STEPS=40000,80000,120000 bash 24_vis_depth.sh 2>&1 | tee ~/e6mix2_vis_$(date +%Y%m%d_%H%M).log

# ⑪ 深度可视化（93 号）：挑几个 test 场景，每个窗口一张图——行 = B 与 E6 各档位并排，
#    每 ckpt 两行（输入视角=被监督 / target 视角=未监督），列 = GT 图 | 渲染图 | GT 深度 | 预测深度 | 预测−GT |，默认评 e6mix 目录、前 4 个场景
🔍HISI_B200_E6_OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e6 \
ABC_STEPS=40000 \
HISI_B200_HYPERSIM_TEST=~/w00950754/dataset/Hypersim_e6_converted/lists/test.txt \
VIS_LIMIT=4 \
bash 24_vis_depth.sh 2>&1 | tee ~/e6_vis_$(date +%Y%m%d_%H%M).log
# 图在 $HISI_B200_E6_OUT_DIR/vis_depth/，把 2–3 张 png 拉回本机看
```

> 产物：`~/w00950754/dataset/Hypersim_e6_converted/{lists,jsons,depth,split_report.csv,scale_report.csv}`
> （与原始数据 `Hypersim_incomplete` 并排；2026-12-17 前默认在 `~/hypersim_e6_converted`，旧产物可直接删掉重跑）。
> 三条过滤硬约束已内置（只取 released 帧 / released<41 短轨迹跳过 / 官方场景粒度 split）。
> ⚠️ json 里 file_path/depth_path 是**绝对路径**——数据集挪位置要重转（REPORT_ONLY 秒级）。
> 训练入口复用 14/15 号薄壳（`HISI_B200_ENTRY=depth`），没有新编号脚本；模型侧 = 12d 注册器
> （`DepthSupervisedTwoExpert`，官方 model.py 不改，dist 从 xyz 反推），数据侧 = 11 号补丁。

## E7 命令（随机背景 + alpha_dense_loss，方案 ABLATION_448_P8_GPP64_ALPHA_BG.md）

> 🔵 E5 停训于 C80K 主判定档（2026-12-16 峰哥停），E7 独占卡。基座 = **E3 C80K
> ckpt 续训微调**（21:57 拍板，与 E5 同款策略）：`mvp_weights_path` 指向 E3 存档
> C80K（与 81 号 `--m1-src` 同一个文件），weights-only init、step 0 起 120K 全程
> E7 语义（bg=random + alpha_dense_loss 同开，**无 warmup**——C80K 几何已成熟）。
> **新增开关 `HISI_B200_ENTRY=alpha_bg`**（13 号选 12c 注册器）——14b/15b 内部
> 已强制，**不用手动带**；不设则行为与 E3/E4 完全一致。
> **与 E4/E5 不同：没有初始 ckpt 生成步骤**（无 80/81 号对应物）——state_dict
> 与 KC 完全同构（无新增参数），直接吃 E3 存档 C80K。
> 判定（方案 §4/§12.3）：**不是 PSNR 提升**——DL3DV heldout ≥ E3 C80K **起点**
> −0.1dB（不劣化）+ alpha 分布向 0/1 集中 + ED 多视角自洽（辅助观察）。
> ⚠️ 归因 caveat：微调范式下 heldout 提升无法区分 alpha 机制 vs 多训通用收益，
> **不为 PSNR 提升背书**（对照组 = E3 白背景续训，backlog）。
> ⚠️ lazy 吸引子监控：C80K 时半透明偷懒解已学成 80K 步；启动后前几百~2K 步
> 按方案 §12.2 判读（photometric 跳高回落速度 + alpha_sat 响应），日志贴回 AI。
> **13 号门（四道门）不必重跑**：同机器、同数据清单、同 random target 语义，
> E5 已验证过；14b/15b 内置关键复核（补丁标记/01g/VGG/12c 自检/输入齐）。
> 若补丁复核报警，按脚本提示重跑 `11_fetch_repos_weights.sh`。

```bash
cd ~/w00950754/media_code/yellow_hisi_b200
git pull                     # 拉到 12c + alpha_bg yaml + 14b/15b
source ~/miniconda3/etc/profile.d/conda.sh && conda activate finesplat

# ① 冒烟两档（0.1 主档 + 0.03 下限对照；方案 §7.4 推导已建议 0.1）
#    目的重排（峰哥 22:1x 划掉显存探测：B200 192GB 富裕）——
#    12c 自检硬门（rand→ones 等价，头号坑防线）+ 链路 200 步不崩 +
#    photometric 跳高回落 sanity check + alpha_mean/alpha_sat 日志可见性。
#    ⚠️ 冒烟不指望出 alpha 响应结论（200 步太短），真正判读在 ②开训后前 1–2K 步
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_ALPHA_W=0.1 \
bash 14b_smoke_alpha_bg.sh                      # 主档 0.1
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_ALPHA_W=0.03 \
HISI_B200_OUT_DIR=~/w00950754/model/exp448_smoke_alpha_bg_w003 \
bash 14b_smoke_alpha_bg.sh                      # 下限对照 0.03
#    ⚠️ 第二档必须换 OUT_DIR——14b 有硬门：ckpt 目录已有 .pt 拒绝启动
#       （防 resume 误加载污染语义）
#    判读：主档 photometric 跳高后几百步内回落大半 = 正常，直接定 0.1；
#       回落异常（不回落/持续恶化）才降档 0.03。两档日志贴回给 AI 复核。

# ② 正式 120K（E3 C80K init → 全程 E7 语义；batch 默认 2 焊死）
#    ⚠️ batch 焊死 2（E3 配方，4卡×2=8）：显存富裕**不构成**改 batch 的理由——
#       变量最小原则，拉 batch 会破坏与 E3 C80K 起点曲线的可比性（判据锚点作废）
#    ⚠️ E3 C80K 默认路径已内置（无需带变量，存在性+大小>100MB 检查）：
#      ~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt
#    ⚠️ 启动后前几百~2K 步把日志贴回给 AI（lazy 吸引子判读，方案 §12.2）
🚀HISI_B200_DATA_LIST=~/w00950754/dl3dv_960_fs/dl3dv_train.txt \
HISI_B200_GPUS=0,2,3,6 \
HISI_B200_ALPHA_W=0.1 \
bash 15b_formal_alpha_bg.sh

# ③ 曲线与评测
#    16 号：OUT_DIR 指 15b 输出根（默认 exp448_alpha_bg；含 gpu_bN 子目录兜底搜索）
#    🔴 70 号**不需要** ENTRY（与 E5 不同）：E7 ckpt 与 KC 同构（无新参数），
#    走默认 KC 构造，unexpected 硬门不会触发。
#    PLOT_ALPHA=1 的语义（2026-12-17 二次修订）：只画 alpha_dense_loss 独立栏
#    （log y 轴，偶发 0.05 尖峰不压扁基线波动）；mean/sat 默认不画只打摘要
#    （稳态无波动且信息冗余：mean=1−dense_loss 严格镜像）；PLOT_ALPHA_STAT=1 加回。
🔍HISI_B200_OUT_DIR=~/w00950754/model/exp448_alpha_bg \
PLOT_ALPHA=1 \
bash 16_plot_curve.sh
🔍ABC_CKPT_DIR=~/w00950754/model/exp448_alpha_bg/4gpu_b2/ckpt_formal \
ABC_STEPS=10000,40000,80000,120000 \
bash 17_eval_abc.sh

# ④ 高斯级 σ 分布验证（E7 病灶定位，2026-12-17 新增；方案 §13）
#    背景：60K 后 alpha_mean≈1.0/alpha_sat≈0.5/alpha_dense_loss≈0 三指标全程水平
#    —— 像素级 α（累积覆盖）从 C80K 起点就饱和；但 lazy 解可能藏在**高斯级 σ**
#    （半透明 σ 堆叠同样出饱和 α，像素级监控不可见）。70 号加开关捕获 σ 分布：
🔍ABC_CKPT_DIR=~/w00950754/model/exp448_alpha_bg/4gpu_b2/ckpt_formal \
ABC_STEPS=60000 ABC_OPACITY_HIST=1 \
bash 17_eval_abc.sh
#    再对 E3 C80K ckpt 跑一次——病灶是「起点存量」还是「E7 训出来的」，两边对比：
🔍ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal \
ABC_STEPS=80000 ABC_OPACITY_HIST=1 \
bash 17_eval_abc.sh
#    判定树（输出尾部自动判读）：中间态 <5% → σ 已两极分化、无病灶，E7 归档
#    「机制无可整改对象」负结果；>20% → lazy 解在高斯级坐实，E7 变体应直接推
#    高斯 σ（|1−σ| 或 bimodal 正则，与同事对齐后再改）；5–20% 边界区结合曲线判读。

# ⑤ tensorboard 实时曲线（2026-12-17 新增；13 号自带桥，所有走 13 号的训练通用）
#    机制：13 号 monkey-patch train 模块的 log_to_console/log_to_wandb，叠加
#    SummaryWriter 写本地 event 文件（官方仓零改动；wandb offline 上行阻断，
#    tb 是本地可视化的正确补位）。train/ 下含全部 loss 键（含 E7 alpha 三键、
#    opacity_loss）+ lr / iter_time / grad_norm / param_update_step。
#    ⚠️ tensorboard 必须装到**训练 env**（13 号用训练 env 的 python import）：
#      ~/miniconda3/envs/finesplat/bin/pip install tensorboard
#      （装到 base env 训练进程 import 不到——13 号降级跳过并打印提示，不影响训练）
#    ⚠️ 正在跑的训练加载的是旧版 13 号，无 tb 桥——想给在跑的 E7 加 tb：
#      停掉重跑 15b（resume 从最新 ckpt 续跑，代价仅 DDP 重启）；或等跑完再说。
#    tb 目录 = checkpoint_dir 同级 tb/（自动推导，14b/15b 零改动）：
🔍tensorboard --logdir ~/w00950754/model/exp448_alpha_bg/4gpu_b2/tb --port 6006
#    本地浏览器访问：SSH tunnel 转发（ssh -L 6006:localhost:6006 <黄区登录>）
#    开关：HISI_B200_TB=0 显式关闭（默认 1 开，未装 tensorboard 自动降级）
```

## 导出评测 ckpt（20 号：只留 EMA 的瘦身 pt，下载回本机评测）

训练 ckpt 每个 5.0 GB（model 1.60 + ema 1.60 + optimizer 1.93），下载回本机评测太慢。
20 号（内部调 `finesplat/77_export_eval_ckpt.py`）**只留 EMA → 1.43~1.54 GB（3.25×）**。
等价性已回原文核实：70 号（`70_eval_abc_dl3dv.py:481`）与官方 `load_ckpt`
（model.py:1265）都优先读 `ema`，导出的 state_dict 与原 ckpt **逐字节相同**，不是近似。

```bash
cd ~/w00950754/media_code/yellow_hisi_b200

# 默认：源目录跟随 17 号 E3（4gpu_b2_e3），只导 80K 一档
bash 20_export_eval_ckpt.sh

# 顺带导对照点 C10K/C40K（与 17 号评测同款组合）
EXPORT_STEPS=10000,40000,80000 bash 20_export_eval_ckpt.sh

# 导 E4 的（换源目录；E4 跑到 120K，对照点加 120000；第一轮同理换 4gpu_b2）
EXPORT_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e4/ckpt_formal \
EXPORT_STEPS=10000,40000,80000,120000 bash 20_export_eval_ckpt.sh

# 覆盖已存在的导出文件（默认 0=跳过）
EXPORT_FORCE=1 bash 20_export_eval_ckpt.sh
```

| 变量 | 默认 | 说明 |
|---|---|---|
| `EXPORT_STEPS` | `80000` | 要导的步数，逗号分隔 |
| `EXPORT_CKPT_DIR` | `…/exp448/4gpu_b2_e3/ckpt_formal` | 源 ckpt 目录（跟随 17 号 E3 默认） |
| `EXPORT_OUT_DIR` | `<源目录父目录>/ckpt_eval` | 输出目录；**硬保护：不得等于源目录** |
| `EXPORT_FORCE` | `0` | 1=覆盖已存在导出文件 |

🔴 红线（脚本已硬编码）：**原始 pt 不删、不改、不覆盖**；**不做 fp16/量化**（动了
精度本地评测与服务器就不可比）；导出 pt **不能续训**（缺 optimizer），续训仍用
`ckpt_formal` 原始 ckpt。多轮并存时会列出全部候选目录并明示本次导哪个（与 17 号
同款防静默导错）。下载后 70/71/72/73 号可直接吃（都优先读 ema）。

## 诊断先行提醒（方案 §5）：先跑诊断再决定跑哪个

第二轮跑哪个（E1/E2/E3）应由**阶段 0 诊断**判定（不花训练钱，
用第一轮 5K~46K ckpt 时间轴 + 训练日志）。

| 判定 | 信号 | 建议跑 |
|---|---|---|
| **R1** 优化失稳 | loss 从最小值上升 >50% + psnr 震荡能爬回 + NaN 跳步（grad_norm 不可得，见下） | E1 |
| **R2** 几何退化 | depth 向 near 集中 / scale 坍缩或膨胀 / alpha 覆盖率下降（时间轴首档 vs 末档） | E2 |
| **R3** 叠加 | 两类都命中 ≥2 项 | E3 |
| UNKNOWN | 两类信号都不足 → 数据/口径问题，重新排查 | 不跑训练 |

诊断脚本 `finesplat/71_diag_gaussian_health.py` 状态：**已写（2026-12-12）**，
本机验证 4 个模拟场景判定全对（R1/E1、R2/E2、R3/E3、UNKNOWN）。

📌 **第一轮实跑结果（2026-12-12，黄区执行，峰哥转述）**：R1 命中 2 项
（`collapse` psnr 低于基线占比、`loss_rise` loss 从最小值上升 >50%），
R2 命中 1 项（`depth_collapse` depth 中位数向 near_plane 集中）。
规则输出 R1 → 建议 E1；**峰哥人工决策走 E3**（理由与代价见方案文档 §5.3）。

```bash
# 诊断命令（黄区，占 GPU；约几分钟，不花训练钱）
cd ~/w00950754/media_code/yellow_hisi_b200
bash 19_diag_health.sh        # 全部默认即可：与 13/14/15 号同款，
                              # 内部自己 source _paths.sh/_conda.sh + 激活 finesplat，
                              # 不需要手动 source
# 贴回 VERDICT 一行（如「VERDICT: R2 → 建议跑 E2」）与 DIAG 汇总段
```

默认诊断第一轮 `exp448/4gpu_b2`；要诊断别的训练输出目录（第二轮跑起来后）：

```bash
HISI_B200_DIAG_DIR=~/w00950754/model/exp448/4gpu_b2_e1 bash 19_diag_health.sh
```

其它覆盖变量（都走 export，不改脚本）：`HISI_B200_DIAG_LOG`（日志，
默认在 DIAG_DIR 内自动找最新，限定本目录不跨目录防止误拿第二轮日志）、
`HISI_B200_DIAG_CKPTS`（逗号分隔档位步数，空=全部档位）、
`HISI_B200_DIAG_SCENES`（默认 2）、`HISI_B200_DIAG_OUT`（报告 json 路径）、
`GPU`（段 3 前向选卡）。

> ⚠️ **2026-12-12 踩坑记录**：诊断原先是 README 里的**手动 python** 命令，
> 不会自动 source `_paths.sh`/`_conda.sh`——`CODE_ROOT`/`MODEL_DIR`/`DATA_LIST`
> 默认值全在 `_paths.sh`（line 24-60），空变量展开后 `--data-list ""`（读失败）、
> `--log`/`--ckpt-dir` 展开成 `/exp448/...` 半截路径（不存在）、
> `conda activate ""` 静默返回 1（激活失败）。统一根因就是漏 source `_paths.sh`。
> **已按峰哥要求改成 19 号薄壳**（与 13/14/15 号同款，内部自己 source + 激活），
> 手动 source 不再必要。

⚠️ **grad_norm 不可得**：官方 `log_to_console` 只打 loss_dict，grad_norm 只进
wandb offline（`training_utils.py:319-343`），offline 二进制格式未自动解析。
段 2 标注【可选/不可得】，R1 用段 1 的 psnr 震荡模式兜底（这是 16 号已验证的
判据：升降段数接近且能爬回高位 = 优化不稳，崩了的爬不回来）。

⚠️ **诊断阈值是推导值**（`--depth-drop/--scale-half/--cov-drop` 等），
已按方案 §5.1 设默认；若首档本身就退化（比如 5K 已崩），首档不是健康参考，
时间轴对比会失真 → 报告里会标 ⚠️，此时按段 1 日志信号判。

## 1. 这台机器是什么

| 项         | 内容                                                                       |
| --------- | ------------------------------------------------------------------------ |
| 定位        | 保密黄区训练机（数据不出区）                                                           |
| 显卡        | **NVIDIA B200**（Blackwell，sm_100）—— 与蓝区 H100（sm_90）**不是一回事**，见 §1.1      |
| AI 直连     | ❌ 不可能，且不要尝试（无地址、无凭据）                                                     |
| 网络模型      | **单向**：出向 `git pull` / `pip install` / 权重下载可用；**上行 push / upload 被策略阻断** |
| 代码到达方式    | 本机 commit → 峰哥手动 `git push` → 服务器 `git pull`                             |
| 数据/权重到达方式 | **可自动下载**（pull 方向通）；HF 等境外源是否放行以实测为准                                     |
| 结果回流方式    | 峰哥贴日志/数字 → AI 回填文档。**没有 git 回传通道**（push 被阻断）                             |
| 仓库检出方式    | 整仓 clone（非 sparse）                                                       |
| 训练调度      | 未知（可能裸机多卡、可能容器）。**脚本不得假设 Slurm**，调度细节以实测为准                               |

### 1.1 B200 与蓝区 H100 的硬差异（别把 H100 经验套过来）

> 下表为**厂商规格**（2026-12-11 查证），不是本机实测值。实机以 `00_p_precheck.sh` 第 3 节为准，  
> 显存/算力口径各家不一（192 GB 为官方标称，HGX B200 实配约 180 GB），**对外报数必须标实际测量来源**。

| 维度                    | H100（蓝区）     | B200（本机，厂商规格）                          | 影响                                                      |
| --------------------- | ------------ | -------------------------------------- | ------------------------------------------------------- |
| 架构                    | Hopper sm_90 | **Blackwell sm_100**（compute_cap 10.0） | 预编译 wheel 未必带 sm_100 → 可能需现场编译                          |
| **编译** CUDA Toolkit   | ≥ 11.8       | **≥ 12.8** 才原生支持 sm_100                | nvcc < 12.8 **编不出** sm_100 kernel（12.0–12.7 只是"识别但不完整"） |
| **运行** 驱动             | —            | 驱动需支持 CUDA ≥ 12.4 运行时                  | 驱动 < 550 时 `nvidia-smi` 都认不到卡，是最常见首障                    |
| 显存                    | 80 GB        | **192 GB HBM3e**（HGX 实配 ~180 GB）       | batch 可放大，但**别照搬 H100 的 batch 数值当基准**                   |
| 带宽                    | 3.35 TB/s    | **8 TB/s**                             | 大 batch 吞吐受益，但瓶颈可能转到数据加载                                |
| flash-attn / gsplat 等 | 按 sm_90 编译   | 需 **sm_100** 编译                        | JIT 编译耗时长、易失败，是首要风险点                                    |

> ⚠️ **「编译」和「运行」是两条独立门槛，别混**（2026-12-11 查 NVIDIA 架构矩阵后修正）：
>
> - **编 sm_100 kernel**：CUDA Toolkit **≥ 12.8**（12.8 是首个"完整支持 Blackwell"的版本）
> - **把已编好的程序跑起来**：驱动支持对应 CUDA 运行时即可（B200 上 12.4+ 可用）
>
> 我此前把这两条写成一句"CUDA ≥ 12.4"，是错的——如果 `nvcc` 是 12.4，`TORCH_CUDA_ARCH_LIST=10.0` 会直接编译失败。

**首次上机必须实测四项**，没确认前任何"能跑"都是猜的（`00_p_precheck.sh` 第 3 节已含）：

```bash
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
# 期望 compute_cap 为 10.0；若报错或不显示，多半是驱动 < 550
nvcc --version          # 编 sm_100 需 >= 12.8；仅运行已编好的程序可更低
python -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
# 期望 capability 为 (10, 0)；若是 (9, 0) 说明拿错卡或驱动回退
```

### 1.2 ⚠️ 本仓 clone 会失败：先分清「没权限」还是「超时」

本仓远端是 **SSH 协议**：`git@github.com:CrescentVelvet/media_code.git`。  
SSH 协议要求**黄区那台机器上有你的 SSH key 并已登记到 GitHub**。本机有 key  
**不代表黄区有**——两套环境各自独立，必须在黄区单独配一次。

**先跑这一条判断属于哪种失败**（只做认证，不下载数据，几秒出结果）：

```bash
ssh -T git@github.com
```

| 输出                                                        | 含义                     | 处理                   |
| --------------------------------------------------------- | ---------------------- | -------------------- |
| `Hi CrescentVelvet! You've successfully authenticated...` | ✅ 权限 OK                | 问题是**体积/带宽**，看下面方案 A |
| `Permission denied (publickey).`                          | ❌ **没权限**，key 没配或没登记   | 跳到「配 SSH key」        |
| `Connection timed out` / `Could not resolve hostname`     | ❌ **网络不通**（不是权限问题）     | 调 clone 参数没用，先解决网络   |
| `Repository not found`                                    | ⚠️ key 有效但**无权访问该私有仓** | 需确认该 key 所属账号有仓库权限   |

> 💡 权限问题和超时**报错长得不一样**，别混：权限是「立刻拒绝」（秒级），  
> 超时是「卡很久然后断」。如果你看到的是卡住不动，那大概率是体积问题，不是 key。

### 1.2.1 配 SSH key（若上面报 Permission denied）

> ⚠️ **如果你登录这台服务器用的是别人的账号，`~/.ssh/` 里那把 key 是别人的 —— 不要直接用，新建你自己的。**  
> 这是保密机，凭据归属必须清晰：


> | 用别人的 key                      | 新建自己的 key |
> | ----------------------------- | --------- |
> | 仓库访问算在对方账号下                   | 归属清晰是你本人  |
> | 对方改密/离职/删 key，你立刻失去访问         | 不受影响      |
> | GitHub 审计日志记录的是**对方**的 IP 与行为 | 记录你的，可自证  |
> | 对方能看到你全部 clone 行为             | —         |
> | 对方账号异常会连带影响你                  | 相互独立      |
>
> **关键**：出了访问问题或审计问题，责任归属是糊的——你说不清是谁做的，对方也说不清。  
> 多一把 key 的成本，远低于这种归属不清的风险。
>
> **注意**：用别人的账号**登录服务器**和用**自己的 GitHub 账号**加 key 是两件独立的事，  
> 完全可以并存——key 属于你本人，只是从这台机器发起连接。

在**黄区服务器上**执行（不要在本机做）：

```bash
# 1. 先看现有的 key 属于谁（看注释字段，-C 写入的）
ls -l ~/.ssh/*.pub 2>/dev/null && echo "--- 现有公钥的注释（判断是谁的）---" && \
  for f in ~/.ssh/*.pub; do echo "$f:"; awk '{print "  " $1 " ... " $NF}' "$f"; done

# 2. 生成你自己的（邮箱换成你的 GitHub 邮箱；passphrase 可留空）
ssh-keygen -t ed25519 -C "你的GitHub邮箱" -f ~/.ssh/id_ed25519

# 3. 打印公钥，**整段复制**（含开头 ssh-ed25519 和结尾邮箱）
cat ~/.ssh/id_ed25519.pub
```

1. 浏览器打开 **GitHub → Settings → SSH and GPG keys → New SSH key**，粘贴保存。  
   （**私钥 `id_ed25519`（无 .pub）绝不能外传、不能贴给任何人，包括我。**  
   若日志里不小心带上，立刻告诉我，换一把新的。）

```bash
# 5. 密钥权限必须是 600，否则 ssh 拒绝使用
chmod 700 ~/.ssh && chmod 600 ~/.ssh/id_ed25519 && chmod 644 ~/.ssh/id_ed25519.pub

# 6. 验证（首次会问是否信任 github.com 指纹，输 yes）
ssh -T git@github.com
# 期望：Hi CrescentVelvet! You've successfully authenticated...

# 7. 再 clone
git clone --depth 1 git@github.com:CrescentVelvet/media_code.git
```

> 若 `ssh -T` 通过但仍报 `Permission denied` / `Repository not found`：  
> 说明新 key 没被 GitHub 接受，或该账号**没有本私有仓的访问权**，  
> 需要确认仓库 owner 把你的账号加为 collaborator。

### 1.2.2 不想配 key：改用 HTTPS + Token

```bash
git clone --depth 1 https://github.com/CrescentVelvet/media_code.git
```

私有仓走 HTTPS 需要 **Personal Access Token**（GitHub → Settings → Developer settings →  
Tokens (classic) → 勾 `repo`），密码处**粘贴 token 而不是账号密码**。  
HTTPS 每次 pull 都可能要求输 token，建议用 `git config --global credential.helper store` 缓存  
（**仅限这台保密机，且确认你接受 token 明文落盘**）。

### 1.2.3 体积问题（权限已 OK 时）

**本仓实测规模（2026-12-11）**：`.git` **155 MB**、**1893 次提交**、**1793 个文件**、工作区 393 MB。  
历史里有 **31 个超过 1 MB 的对象**（最大是 `compare_4methods/ppt_assets/video_five_way_arc.mp4` 9.3 MB，  
另有多份 PPT 配图 png），它们**都留在 git 历史里**，完整 clone 必须全部下载。

黄区出向带宽有限时，155 MB 的完整 clone **很容易超时**。按下面顺序处理。

#### 方案 A（推荐）：浅克隆，只要 7 MB

```bash
git clone --depth 1 git@github.com:CrescentVelvet/media_code.git
cd media_code
```

实测对比（同一份代码，本机 file:// 协议实测）：

| 方式          | `.git` 体积  | 说明                |
| ----------- | ---------- | ----------------- |
| 完整 clone    | **155 MB** | 拉全部 1893 次提交历史    |
| `--depth 1` | **7 MB**   | 只当前快照，**约省 22 倍** |

✅ 已实测确认：**浅克隆后 `git pull` 仍能正常 fast-forward 更新**，不需要 `--unshallow`，  
也不会因为 shallow 而拉不到新提交（验证方式：本机加一个提交，浅克隆侧 `git pull` 成功拉到该文件）。

黄区只需要「跑代码」，不需要翻历史，所以方案 A 够用。

#### 方案 B：完整 clone 但放宽超时 + 续传

如果确实需要完整历史（例如要 `git log` 查某行是哪个 commit 引入的）：

```bash
git config --global http.lowSpeedLimit 1000     # 低于 1 KB/s 才算卡死
git config --global http.lowSpeedTime 300       # 连续 300s 低于该速度才判超时
git clone git@github.com:CrescentVelvet/media_code.git
# 中断后不要删目录，进目录续传：
cd media_code && git fetch --unshallow          # 或 git fetch origin
```

#### 方案 C：仍失败时

1. **先分清是网络还是体积**：跑 `00_p_precheck.sh` 看第 8 节 github.com 的延迟。  
   若 github 本身不通，调 clone 参数没用，得先解决网络（代理 / 镜像）。
2. **换协议**：SSH(22) 被封就试 `https://github.com/...`，反之亦然。
3. **本地打包拷过去**（下策）：`git archive` 只导文件不含 `.git`，后续**无法 `git pull` 增量更新**，  
   且贴回日志时**无法对应代码版本**，不推荐。

#### ⚠️ 无论哪种方案，注意这两点

- **clone 完先确认版本**：`git log --oneline -1`，和本机最新 commit 对上再跑。  
  不一致就先 `git pull`，否则预检结果对应的是旧代码，结论不可归因。
- **`.gitignore` 不会减少 clone 体积**：它只决定「哪些文件不被提交」，  
  对历史里已存在的 31 个大对象没有任何作用（它们已经进历史了）。

## 2. 单向网络意味着什么（最容易判错的一条）

| 方向    | 典型动作                             | 是否可用    | 后果                            |
| ----- | -------------------------------- | ------- | ----------------------------- |
| 拉取 ⬇️ | `git pull`、`pip install`、HF 权重下载 | ✅ 预期可用  | **依赖和权重可以自动装，不必手动搬**          |
| 上传 ⬆️ | `git push`、`scp` 上传、HTTP POST    | ❌ 被策略阻断 | 结果无法通过 git 回传；AI 也无法向机器写入任何东西 |

三个由此推出的结论，**都与"完全断网"的直觉相反**：

1. **不需要做离线搬迁规划。** `run_all.sh` 的 `git clone`、`01_download_models.sh` 的 HF 下载、`00_setup_env.sh` 的 pip —— 这些都走 pull 方向，正常情况能直接跑。真正需要人工搬的只剩**不在网络上公开的东西**（如 RetouchFormer 的 `gen_best.pth`，见 `03e_decolor_beauty_dataset.sh:32` 注释：百度网盘手动下，提取码 `reto`）。
2. **"缺包就 pip 兜底"是合理设计，不是缺陷。** 之前把这类兜底当成黄区隐患是错的。
3. **靠 git 泄露数据的风险远低于预期**（push 被阻断），但仍保留 `.gitignore` 拦截作为纵深防御——防的是 `git add -A` 之后、将来某台机器能 push 时的顺手提交。

**不要主动去测试上传通道。** 探测 `curl -X POST` 之类行为在保密机上可能触发安全审计，收益为零（策略已知），风险是给对方添麻烦。`00_p_precheck.sh` 只测拉取方向。


## 3. 三个环境的差别（唯一判据：AI 能观察到什么）

|             | 本机 WSL | 蓝区 H100（`canada_h100/`） | 黄区保密（本目录）             |
| ----------- | ------ | ----------------------- | --------------------- |
| AI 写代码      | ✅ 本机   | ✅ 本机                    | ✅ 本机                  |
| AI 执行       | ✅      | ⚠️ 本机发命令，SSH 落到登录节点跑    | ❌ 只能峰哥手动              |
| AI 读日志      | ✅      | ✅ 直接读                   | ❌ 只能读峰哥转述             |
| AI 能自证「跑通了」 | ✅      | ✅                       | ❌ **永远不能**，只能引用峰哥贴的证据 |
| 结论可信度来源     | 自己实测   | 自己实测                    | 峰哥转述                  |

**注意**：这里的分界不是「能不能执行」——按 `AGENTS.md` §11，蓝区的代码同样只在本机改、由峰哥 push。真正的分界是**观测能力**。黄区任何"已通过"的判断都必须写成「依峰哥执行结果」，不能写成我验证过。

## 4. 硬约束（写脚本前必读）

### 4.1 禁止出现的东西

本目录及所有面向黄区的脚本里，**不得出现**：

- `ssh` / `scp` / `rsync` 到任何主机的命令、主机别名、端口、私钥路径
- `sbatch` / `squeue` / `scancel` / 分区名 / 集群账号
- 蓝区绝对路径（`/data/00950754/...`、`/data/sata/...`）
- `git push`（黄区侧必然失败，且不该出现在流程里）

蓝区专用脚本（`13_rsync_dataset.sh`、`25_dl3dv_test_job.bash` 等）留在 `canada_h100/`，**不要复制过来改路径**——那正是「换个路径就当黄区跑」的错误。

### 4.2 路径一律显式传入，缺失就立刻停

黄区的盘位、环境前缀我一无所知，所以**不用 `:-default` 猜**：

```bash
: "${HISI_B200_MODEL_DIR:?❌ 请设置 HISI_B200_MODEL_DIR（权重根，例：/xxx/model）}"
```

宁可第 3 行报错停下，也不要跑到 `torch.load` 才崩——那样峰哥看到的是无关堆栈，又多一轮往返。

### 4.3 ⚠️ 先检查目录存在，再做 `mkdir`

这是 `hypir/04b_train_paired.sh:36` vs `:100` 踩过的真实坑：`OUTPUT_DIR` 默认在 `$HYPIR_DIR` 下，脚本先 `mkdir -p "$OUTPUT_DIR"` 后 `[ -d "$HYPIR_DIR" ]` 检查。`mkdir -p` 会顺手把不存在的 `$HYPIR_DIR` 建出来，**前置检查永远通过**（实测复现）。后果是路径配错时不报"官方代码目录不存在"，而是一路跑到 `import` 才崩。

新脚本一律：**先校验输入目录/权重 → 再建输出目录**。

### 4.4 未提交的改动传不过去

push/pull 是唯一通道 ⇒ **代码必须先 commit**。入口第一件事打印 `git rev-parse HEAD`，峰哥贴回日志时我能立刻确认对应哪一版。仓库有未提交改动就启动训练，等于服务器上的代码和本机认知不一致。


## 5. 交付契约

写黄区脚本时按这个顺序自检：

1. **头部信息块**：打印 `HEAD` + 分支 + 关键环境变量实际取值 + `nvidia-smi` 摘要
2. **前置检查**：权重存在、数据目录存在、输入目录**先检查后建输出目录**
3. **失败给一句可执行的话**：`❌ 缺 X：请把 Y 放到 $HISI_B200_MODEL_DIR/<file>`，不要只说「not found」
4. **日志默认落文件**：无 tty 会话里进度条刷屏，`tee` 到文件后贴关键段
5. **不要自动删/自动覆盖**：黄区样本难得，检查点只增不删，覆盖前必须问

## 6. 脚本清单与编号规则（2026-12-11 定）

编号分两段，**一眼区分「探针」和「实操」**：

| 段 | 编号 | 性质 | 要不要贴回结果 |
|---|---|---|---|
| **探针类** | `00_p_*` ~ `06_p_*` | 只读探测/搬运，判定环境与数据口径 | ✅ 贴一行 `VERDICT` / `STAGE` / `TFM` 短码 |
| **实操类** | `10_*` ~ `15_*` | 会改环境/占 GPU/起训练 | ⚠️ 出错才贴，正常不用 |

`_p_` = probe，**探针类一律只读**，不建 env、不装包、不写业务文件。

| 脚本 | 作用 | 前置 |
|---|---|---|
| `00_p_precheck.sh` | 全量自检（11 段），上机第一件事 | 无 |
| `01_p_probe.sh` | 紧凑探针，**只回一行** `VERDICT` | 无 |
| `02_p_probe2.sh` | 查 GPU 可见性、conda 路径、可用源 | 无 |
| `03_p_conda_cuda.sh` | 查 conda 能否装 CUDA ≥ 12.8 | 无（自动找 conda） |
| `04_p_gaps.sh` | **建环境前最后一轮**：pypi 镜像 / vlfeat / codeload / gcc+glibc | 无 |
| `05_p_stage.sh` | **手动资源归位**：识别文件→剥目录→复制到落点→校验 | 资源已传到 `~/w00950754/dataset` |
| `06_p_transforms.sh` | **判 `transforms.json` 口径**（换基公式对不对得上） | 数据已在盘上 |
| `07_p_convert_dl3dv.sh` | **数据转换一键**（口径门 + 抽 scene_id + dry + 正式） | 06 确认 `CONV=RAW_OPENGL` |
| `08_p_env_probe.sh` | **探已有 conda env 能否复用**（判 fork / sm_100 / 内参梯度） | 10 号之前跑，省时间 |
| `10_setup_env_2xplat.sh` | **复用已有 env + 补依赖**（不重编 gsplat，装后复核版本未变） | 08 判 `V=CLONE_AND_PIP` |
| ~~`10b_setup_env_from_scratch.sh`~~ | ⛔ **已废弃**（会毁掉已编好的 gsplat），仅保留作参考 | 仅 `V=REBUILD` 时参考 |
| `11_fetch_repos_weights.sh` | 给 2Xplat 打补丁 + 下 Stage-1 权重 | 10 完成 |
| `12_verify_env.sh` | **真跑 sm_100 kernel**（占 GPU）+ 薄壳注册自检 | 11 完成 |
| `13_gate_checks.sh` | 起训前四道硬门 | 12 完成 |
| `14_smoke_200.sh` | **200 步冒烟**：测 s/step 与显存峰值（占 GPU） | 13 全过 |
| `15_formal_85k.sh` | 正式 85K 训练（占 GPU，数小时~数天） | 14 定下 batch |

执行链：`00_p → 01_p → 02_p → 03_p → 04_p`（摸清环境）→ `05_p`（手动资源归位）→ `10 → 11 → 12 → 13`（建环境到可起训）→ `14`（冒烟定 batch）→ `15`（正式）。

**数据线与环境线可并行**（互不依赖）：

```
数据线：06_p_transforms → 07_p_convert_dl3dv ─┐
                                             ├→ 13_gate_checks → 14 → 15
环境线：10 → 11 → 12 ────────────────────────┘
```

- `06_p` / `07_p` **只依赖 `numpy`+`PIL`**，不需要 2xplat env（10 号未跑也能用）
- `13` 号要 `HISI_B200_DATA_LIST`，正是 `07_p` 的产出 —— 所以数据线必须先走完

> ⚠️ `12` / `13` / `14` / `15` 会**占 GPU**，跑之前先确认卡是空闲的。
> ✅ 所有脚本**都不用手动 `source conda.sh`**（经 `_conda.sh` 自动找 conda）。
> ✅ 路径**都不用手动 export**（经 `_paths.sh` 给本机默认值，已设的变量不覆盖）。

### 6.0.1 现在还剩什么要测？（2026-12-11 状态）

> ⚠️ **`GH=NONE` 那一轮是我的探针有盲区**（峰哥指出）：media_code 远端是
> `git@github.com:`（**SSH 22 端口**）且 clone 成功，而探针只测了 HTTPS(443)。
> **SSH 与 HTTPS 可能一个通一个不通**，且 github 时通时断
> （01 轮不含 gh、02 轮 `GH=pytorch-whl` 通）。
> 修法：`04_p_gaps.sh` 改为 **HTTPS/SSH 分开测 + 每源重试 3 次 + 单独探测 22/443 端口**，
> 并用 `git ls-remote`（最接近「真能 clone」的判据）而不是只靠 curl。
> **一次不通不等于不可用**，别据此下结论。
>
> **⚠️ 若看到 `GH=NONE` 且短码里没有 `V=2` → 跑的是旧版，先 `git pull`。**
> 旧版只测 HTTPS，也会输出 `GH=NONE`，无法区分「网络不通」和「跑错版本」。
> 新版短码带 `V=2`，且失败时会把**原因**一起打出来：
>
|  |  |  |  |
| --- | --- | --- | --- |
> | 短码形如 | 含义 | 处置 |
> |---|---|---|
> | `ssh-2xplat` | ✅ SSH 可达 | 10 号可直接 `git clone` |
> | `ssh-2xplat:NET` | 网络层不通（超时/拒连/DNS） | 真是网络问题 |
> | `ssh-2xplat:AUTH` | **端口通但 key 不认** | 这台机器没配 GitHub key（见 §1.2.1） |
> | `ssh-2xplat:REPO` | 仓不存在或无权限 | 三个官方仓已核实存在（HTTP 200），不该出现 |
> | `tcp22` / `tcp443` | 端口 TCP 可达性 | 定位是端口被封还是协议层问题 |

**已查清，不用再测**：

| 项 | 实测 | 结论 |
|---|---|---|
| GPU | `B200x7`，`VIS=none` | ✅ 4/5 号卡可直接用（编号未重排）；7 张够用不再追 |
| 驱动 | 595.71.05 | ✅ 远超 550 |
| conda | 26.9.4，18 个 env（含 `finesplat`） | ✅ 可复用 |
| CUDA 可装 | 12.8.61/12.8.93 + 13.1~13.3 | ✅ 默认用 12.8（与 torch cu128 同档） |
| cu128 wheel | `TW=yes(200)` | ✅ 可达 |
| Slurm / 磁盘 | 无 / 51T | ✅ 用 nohup+torchrun |

**第四轮已测完（2026-12-11）**，结果见 §6.5。四个外部依赖里 **3 个不通**，需人工介入：

| # | 待查 | 为什么必须查 | 不通的后果 |
|---|---|---|---|
| ① | **pypi 镜像** | 实测 `N=net=hf,pt`，**pypi 不通**；`10` 号要装 `requirements.txt` | 依赖装不上，建环境卡在第 5 步 |
| ② | **vlfeat.org** | VGG19 权重 548 MB，`11` 号要下 | **静默失败**：`os.system(wget)` 不抛异常，留个 0 字节文件，到 `loadmat` 才炸 |
| ③ | **codeload.github** | 2Xplat 仓 / gsplat fork / glm 头都要从 github 拿 | `10` 号 clone 失败（脚本有 tarball 回退，但要确认 codeload 通） |
| ④ | **gcc / glibc** | 装 `gxx_linux-64=12` 编 gsplat | glibc < 2.17 装不上或运行报错 |

**实测结果（`V=2`）**：

| # | 项 | 结果 | 处置 |
|---|---|---|---|
| ① | pypi | ✅ `tuna`,`huawei`,`files` 可用 | 装依赖时指定 `HISI_B200_PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple` |
| ② | vlfeat | 🔴 **`VL=NO`** | VGG19 手动下载，见 **§6.5.1** |
| ③ | github | 🔴 **SSH 三仓全 `NET`**，HTTPS 也不通 | 需代理或等；`10` 号会自动试 codeload tarball |
| ④ | 编译链 | ✅ `GCC=11.4.0` `GLIBC=2.35` `GL=ok` | 无需处理 |

另：`EXIST=fp:torch=2.10.0+cu128,gsplat=1.4.0` —— **torch cu128 可复用**，
但 `gsplat=1.4.0` 疑似非 QitaoZhao fork，`12` 号会真验（查 `render_mode`/`rasterize_mode` + 内参可导）。

跑法（若网络恢复后要重测）：

```bash
cd ~/w00950754/media_code
git pull
bash yellow_hisi_b200/04_p_gaps.sh
# 贴 VERDICT4 那一行
```

判读：

| 字段 | 我要看的 |
|---|---|
| `PYPI=` | **必须非 `NONE`**；列出的就是可用镜像（`tuna`/`aliyun`/`tencent`/`huawei` 之一即可） |
| `VL=` | `yes` ✅；`NO` ⚠️ 需改用 HF 镜像或把 `perceptual_loss_weight` 设 0（**那是改配方，要写进报告**） |
| `GH=` | 要有 `codeload2x`（拿 2Xplat）、`codeloadgs`（gsplat fork）、`codeloadglm` |
| `GCC=` / `GLIBC=` / `GL=` | `GL=ok` ✅；`GL=OLD:2.x` ⚠️ 装 gxx 会失败 |
| `PY312=` | 2Xplat 要 python 3.12，要有版本号 |
| `EXIST=` | `finesplat` env 里有没有现成 torch/gsplat —— **有则可能省掉整个建环境** |

---

## 6A. 探针实测记录（按轮次）

### 6.0 全量自检 `00_p_precheck.sh`

它是"先跑一次、把结果贴回来"的入口。只读、不写、不需要 GPU 空闲：

```bash
cd <代码仓>/media_code/yellow_hisi_b200
HISI_B200_MODEL_DIR=/path/model HISI_B200_DATA_DIR=/path/data HISI_B200_OUT_DIR=/path/out \
  bash 00_p_precheck.sh 2>&1 | tee ~/precheck_$(date +%Y%m%d_%H%M).log
```

它会把 `HEAD`、GPU、Python/conda、各下载通道可达性、三个目录可写性、调度方式一次打全。**别挤牙膏**——一次贴全比五轮往返便宜，而黄区每轮都贵。

输出末尾有 `HISI_B200_PRECHECK_DONE` 标记，看不到就说明脚本中途死了，把完整文件贴回来。

### 6.1 紧凑探针 `01_p_probe.sh`（回传信息受限时用）

黄区回传长文本麻烦，所以这个脚本**只在终端打一行 `VERDICT:` 短码**，细节全写本地日志。
**贴那一行就够**，不需要贴日志。

```bash
bash yellow_hisi_b200/01_p_probe.sh
# 终端只会出现一行，形如：
# VERDICT: R=clean@1a2b3c4 G=B200x8 D=drv570.86 NV=ok12.8 T=OK-sm100 C=base,finesplat N=net=gh,py,hf,hm,pt S=NOSLURM K=2.1T
# 细节日志：/tmp/hisi_b200_probe.log
```

判读表（按字段）：

| 字段 | 含义 | 我要看的 |
|---|---|---|
| `R=` | 仓库状态 | `clean@<hash>` ✅；`dirty@…` 表示有未提交改动；`NOGIT` 表示不是 git 仓库 |
| `G=` | GPU | `B200x8` ✅（8 张 B200）；`HOPPERx…` ⚠️ 拿错机器；`CAP<其它>` 机型不符；`NOSMI` 没驱动 |
| `D=` | 驱动 | `drv<版本>`；`DRVOLD:<版本>` 表示 < 550，认不到 B200 |
| `NV=` | nvcc | `ok12.8`/`ok13.0` ✅ 可编 sm_100；`LOW<版本>` ⚠️ < 12.8 编不出；`NONE` 没有 nvcc |
| `T=` | torch 实测 | `OK-sm100` ✅ 真算通了；`OK-HOPPER` 机型不对；`NOCUDA`/`NOTORCH`/`COMPUTEFAIL` 需处理 |
| `C=` | conda env | 已存在的 env 名（决定我让你新建还是复用）；`NOCONDA` 没装 |
| `N=` | 网络 | `net=gh,py,hf,hm,pt` 列出**能通**的；**没列出的就是不通**（只测拉取，不测上传） |
| `S=` | 调度 | `SLURM` 需 sbatch 提交；`NOSLURM` 用 nohup/torchrun |
| `K=` | 仓库盘可用 | 容量够不够放 ckpt |

> 只读、不写业务文件、不占 GPU、**不测上传通道**（保密机探测上行可能触发审计）。
> 需要某段细节时再单独取：`sed -n '/--- nvidia-smi/,/^---/p' /tmp/hisi_b200_probe.log`

### 6.2 第一轮实测结论（2026-12-11，`8138bbd`）

```
VERDICT: R=clean@8138bbd G=B200x7 D=drv595.71.05 NV=LOW12.1 T=NOTORCH
         C=NOCONDA N=net=hf,pt S=NOSLURM K=52T
```

| 项 | 实测 | 判定 |
|---|---|---|
| 仓库 | `clean@8138bbd` | ✅ 与本机 commit 一致 |
| GPU | **B200x7**，物理 8 张 | ⚠️ 少 1 张，见 §6.3 Q1 |
| 驱动 | 595.71.05 | ✅ 远超 550 要求 |
| nvcc | **LOW12.1** | 🔴 **编不出 sm_100**（需 ≥ 12.8） |
| torch / conda | `NOTORCH` / `NOCONDA` | ⚠️ 环境未建，或 conda 在非标准路径 |
| 网络 | 仅 `hf`、`pt` 通 | ⚠️ **github 与 pypi 不通** |
| 调度 / 磁盘 | 无 Slurm / 52T | ✅ 充足 |

**核心约束：系统 CUDA 12.1 距 sm_100 门槛差两代。** 任何需现场编译的扩展（gsplat、flash-attn）
在这台机器上默认会失败。后续装环境必须走 **conda 自带 CUDA Toolkit ≥ 12.8**，不要指望系统 nvcc。

### 6.3 第二轮探针 `02_p_probe2.sh`（查 5 件事，仍只回一行）

```bash
bash yellow_hisi_b200/02_p_probe2.sh
# VERDICT2: GP=… NSMI=… VIS=… CO=… PYT=… CU=… GH=… PIP=…
```

| 字段 | 含义 | 我要看的 |
|---|---|---|
| `GP=` | 可见 GPU 数 | `8of8` ✅；`7of8?` ⚠️ 与物理 8 张不符，**必须查清** |
| `NSMI=` | `nvidia-smi -L` 计数 | 与 `GP` 对照，判断是驱动漏认还是被环境变量限制 |
| `VIS=` | `CUDA_VISIBLE_DEVICES` | `none` = 程序内编号即物理编号；**有值则编号会被重排** |
| `CO=` | conda 安装路径 | `none` = 没装；给路径才能建 env |
| `PYT=` | 带 torch 的 python | 决定复用现有 env 还是新建 |
| `CU=` | conda 能否装 CUDA ≥ 12.8 | `can:12.8.x/…` ✅ 这是绕开系统 12.1 的关键 |
| `GH=` | 可用的代码/包源 | 列出**通的**；github 主站不通时看 `codeload` |
| `PIP=` | pip 位置与源 | 决定 `pip install` 走哪个索引 |

### 6.4 第三轮 `03_p_conda_cuda.sh`（绕开系统 CUDA 12.1）

**不用手动 source**（2026-12-11 起）：脚本经 `_conda.sh` 自动找 conda。

```bash
bash yellow_hisi_b200/03_p_conda_cuda.sh
# VERDICT3: CO=… CV=… ENVS=… CH=… FOUND=… SYSNV=… TW=…
```

> conda 不在常见路径时，设 `HISI_B200_CONDA_HOME=/你的conda前缀` 再跑。
> 全部脚本（`03_p` 与 `10`~`13`）都走 `_conda.sh`，**不再需要手动 source**。

| 字段 | 含义 | 我要看的 |
|---|---|---|
| `CO=` | conda 实际路径 | 确认 `~/miniconda3` |
| `CV=` | conda 版本 | 太老可能不支持新 channel 布局 |
| `ENVS=` | 已有 env | 复用还是新建 |
| `CH=` | 可达的 conda channel | **nvidia 或 conda-forge 必须有一个通**，否则装不了 CUDA |
| `FOUND=` | 可装的 CUDA 版本 | **要有 12.8+**；`NONE` 表示这条路走不通 |
| `SYSNV=` | 系统 nvcc | 对照用（已知 12.1） |
| `TW=` | pytorch cu128 wheel 可达 | `yes` 则预编译路线可行 |

> 只查询不安装，不会改动环境。

#### ⚠️ 用卡编号的头号坑（务必先确认 `VIS`）

你提到用 **4 卡和 5 卡**。如果 `CUDA_VISIBLE_DEVICES` 已被设置（或将来要设），**程序内编号会被重排**：

```bash
CUDA_VISIBLE_DEVICES=4,5 python train.py   # 程序里看到的 device 是 cuda:0 / cuda:1，不是 4/5
```

所以训练脚本里**永远不要写死 `cuda:4`**，一律：

```bash
export CUDA_VISIBLE_DEVICES=4,5    # 物理卡号
# 脚本内只用 cuda:0 / cuda:1，或 torch.cuda.device_count() 自动判断
```

卡号以后会变（你说过），所以**卡号只放在命令行/环境变量里，不进脚本、不进配置文件**。



### 6.5 第四轮 `04_p_gaps.sh`（建环境前最后一轮）

前四轮已摸清 GPU/conda/CUDA，这轮只查**会让 `10` 号中途失败的 4 个外部依赖**。
同样**只回一行**。

```bash
bash yellow_hisi_b200/04_p_gaps.sh
# VERDICT4: V=2 PYPI=… VL=… GH=… GCC=… GLIBC=… GL=… PY312=… EXIST=…
```

| 字段 | 含义 | 我要看的 |
|---|---|---|
| **`V=`** | 脚本版本 | **`V=2`** = 含 SSH 分测与原因分类的新版；没有说明没 `git pull` |
| `PYPI=` | 可用 pypi 镜像 | 必须非 `NONE`；`10` 号装 `requirements.txt` 要用 |
| `VL=` | vlfeat.org 可达性 | `yes` ✅；`NO` → VGG19 权重，见 §6.5.1 |
| `GH=` | github 通道 | `ssh-*` ✅ / `ssh-*:NET` 网络不通 / `ssh-*:AUTH` 没配 key / `https-*` HTTPS |
| `GCC=` `GLIBC=` `GL=` | 编译链 | `GL=ok` ✅（glibc ≥ 2.17 才能装 `gxx_linux-64=12`） |
| `PY312=` | python 3.12 可用版本 | 2Xplat 要求 3.12 |
| `EXIST=` | `finesplat` env 现状 | 有 torch/gsplat 则**可能省掉建环境**；但 `gsplat=1.4.0` 疑似非 fork |

#### 6.5.1 `VL=NO` 时：VGG19 权重手动下载

配置 `perceptual_loss_weight: 0.2` 会让 `LossComputer` 无条件 `os.system("wget ...")`
下 VGG19 权重。**`os.system` 失败不抛异常**——wget 挂了只留个 0 字节/HTML 文件，
到 `scipy.io.loadmat` 才炸，报错离真因很远。所以必须**预先放好并校验**。

**在能上网的机器下载**（本机已实测该链接有效）：

| 项 | 值 |
|---|---|
| 链接 | `https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat` |
| 大小 | **534,904,783 字节**（约 510 MB） |
| 文件头 | `MATLAB 5.0 MAT-file`（已实测前 1KB 确认） |

**传到黄区后的落点必须是仓库根下的 `pretrained_weights/`**：

```bash
# 假设 2Xplat 仓在 $REPO_2X
mkdir -p "$REPO_2X/pretrained_weights"
# 把文件放到这里，文件名必须完全一致：
#   $REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat
```

⚠️ **路径不能改**：`loss.py:107` 写死相对路径 `pretrained_weights/imagenet-vgg-verydeep-19.mat`，
而训练 cwd 就是仓根；放别处不会被识别，运行时又会去 wget。

**传完必须校验**（`11` 号会自动做，手动传时自己跑一遍）：

```bash
# 1. 大小必须精确等于 534904783
stat -c %s "$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"

# 2. scipy 能读且有 layers 键（能抓出 HTML 错误页）
python -c "
import scipy.io
d = scipy.io.loadmat('$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat')
assert 'layers' in d, '缺 layers 键，可能下到了错误页'
print('✅ 校验通过')
"
```

> 若这个权重确实拿不到，唯一的替代是把 `perceptual_loss_weight` 设 0 ——
> 那是**改配方**，与官方 `stage1.yaml`（0.2）不再一致，**报告必须写明，不要悄悄改**。

### 6.6 手动下载清单（黄区电脑下载 → 传服务器）

黄区实测 **github（SSH/HTTPS/codeload）时通时断、vlfeat 不通**，所以把**所有外部资源**
列在这里，能在黄区电脑一次下完传过去，就不用再赌网络。

> ⚠️ **下面的链接我都在本机实测过可达（HTTP 200 / 有效文件头）**；
> **但 codeload 是流式生成、不返回 Content-Length，所以给不出精确字节数** ——
> 传输后**必须用各条给出的校验命令核对**，不要假定"下完了就是对的"。

#### 清单总览

| # | 资源 | 用途 | 落点 | 优先级 |
|---|---|---|---|---|
| A | 2Xplat 官方仓 | 训练主仓 | `$HISI_B200_CODE_ROOT/2Xplat` | 🔴 必需 |
| B | gsplat fork（QitaoZhao） | intrinsic gradient，源码编译 | 装进 env（`pip install` 指向本地目录） | 🔴 必需 |
| C | glm 头 | gsplat 构建时需要（蓝区 16 号踩过） | `$HISI_B200_CODE_ROOT/glm_src` | 🔴 必需 |
| D | VGG19 感知损失权重 | `perceptual_loss_weight: 0.2` 隐式依赖 | `$REPO_2X/pretrained_weights/` | 🔴 必需 |
| E | FineSplat Stage-1 权重 | 本实验起点（**本机已有，无需下载**，见 §6.6 E） | `$HISI_B200_MODEL_DIR/stage1_224res.pt` | 🔴 必需 |
| F | pypi 依赖（wheel 包） | `requirements.txt` | 装进 env | 🟡 有镜像可替代 |

#### A / B / C：三个 GitHub 仓（tarball）

| 资源 | 链接 |
|---|---|
| A 2Xplat | `https://codeload.github.com/HwasikJeong/2Xplat/tar.gz/refs/heads/main` |
| B gsplat fork | `https://codeload.github.com/QitaoZhao/gsplat/tar.gz/refs/heads/main` |
| C glm | `https://codeload.github.com/g-truc/glm/tar.gz/refs/heads/master` |

> **分支名已实测可用**（三个都返回 HTTP 200）。`glm` 用 `master` 而非 `main`——它的默认分支就是 master。

**下载方式：黄区电脑是 Windows，直接复制下面的链接到浏览器即可**（不用敲命令）。
下完把 5 个文件一起传到服务器的 `~/w00950754/dataset`。

| 文件 | 链接 |
|---|---|
| `2Xplat-main.tar.gz` | `https://codeload.github.com/HwasikJeong/2Xplat/tar.gz/refs/heads/main` |
| `gsplat-main.tar.gz` | `https://codeload.github.com/QitaoZhao/gsplat/tar.gz/refs/heads/main` |
| `glm-master.tar.gz` | `https://codeload.github.com/g-truc/glm/tar.gz/refs/heads/master` |
| `imagenet-vgg-verydeep-19.mat` | `https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat` |
| `stage1_224res.pt` | `https://huggingface.co/HyebinKim/FineSplat/resolve/main/train/stage1_224res.pt` |

> ⚠️ **`glm` 用 `master`**：`main` 实测返回 404。
> ⚠️ `stage1_224res.pt` 若 HF 直连慢，换镜像：
> `https://hf-mirror.com/HyebinKim/FineSplat/resolve/main/train/stage1_224res.pt`

**归位不用手动敲命令** —— 跑 `05_p_stage.sh`，它自动识别文件、剥 tarball 目录、复制到正确落点并校验：

```bash
bash yellow_hisi_b200/05_p_stage.sh
# 贴 STAGE 那一行
```

> ✅ **不用写 export**：路径默认值在 `_paths.sh`（本机布局 `.../w00950754/{code,model,dataset}`），
> 10~13 号与 05 号都自动加载。**已设的同名变量不会被覆盖**，临时换路径照旧用 export。

`STAGE` 字段判读：

| 字段 | 含义 | 期望 |
|---|---|---|
| `A=` 2Xplat | `ok` ✅ / `skip` 已在位 / `MISS` 源目录没有 / `INCOMPLETE` 缺关键文件 | `ok` 或 `skip` |
| `B=` gsplat fork | `ok` ✅（含 `render_mode`/`rasterize_mode`）/ `NOTFORK?` ⚠️ 不是 fork | `ok` |
| `C=` glm 头 | `ok` ✅ / `INCOMPLETE` 找不到 `glm/glm.hpp` | `ok` |
| `D=` VGG19 | `ok` ✅ / `BADSIZE` 🔴 **大小不等于 534904783，传输截断，必须重传** | `ok` |
| `E=` Stage-1 权重 | `ok` ✅（**脚本不校验完整性**） | `ok` |

> `05_p_stage.sh` 会**自动探测 tarball 顶层目录名**再剥掉，不硬编码 `2Xplat-main` ——
> 免得目录名与预期不符时静默失败。

**`E=` 必须自己再校验一次**（脚本不查完整性）：

```bash
sha256sum ~/w00950754/dataset/stage1_224res.pt
sha256sum "$HISI_B200_MODEL_DIR/stage1_224res.pt"
# 两个值必须一致。⚠️ sha256_partial 只算大小+首尾 16MB，查不出中间块损坏
```

> **gsplat fork 走本地源**（`10` 号已支持，无需自己敲 pip）：
> ```bash
> export HISI_B200_GSPLAT_SRC=$HISI_B200_CODE_ROOT/_src/gsplat_fork
> ```
> `10` 号会自动从该目录 `pip install --no-build-isolation`，并**钉 `TORCH_CUDA_ARCH_LIST=10.0`**。
> ⚠️ `10` 号会**先卸载 env 里已有的 gsplat**（如 `finesplat` 那种 PyPI 版 1.4.0），
> 否则 pip 可能因版本号更高而跳过覆盖 → fork 没装上，到 `12` 号真跑才报 `no kernel image`。
> 极慢且可能编不出 sm_100。

#### D：VGG19 感知损失权重

| 项 | 值 |
|---|---|
| 链接 | `https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat` |
| 大小 | **534,904,783 字节**（已实测 Content-Length） |
| 文件头 | `MATLAB 5.0 MAT-file`（已实测前 1KB） |
| 落点 | `$HISI_B200_CODE_ROOT/2Xplat/pretrained_weights/imagenet-vgg-verydeep-19.mat` |

⚠️ **文件名和路径都不能改**（`loss.py:107` 写死）。校验见 §6.5.1。

#### E：FineSplat Stage-1 权重

> ✅ **本机已有官方原件，可直接复制，省掉 6.1 GB 下载**（2026-12-11 核实）：
>
> ```
> \\wsl.localhost\Ubuntu2404\home\velvet\model\finesplat\train\stage1_224res.pt
> ```
>
|  |  |  |  |  |
| --- | --- | --- | --- | --- |
> | 判据 | 官方（HF） | 本机 | |
> |---|---|---|---|
> | 大小 | `X-Linked-Size: 6153204103` | `6153204103` | ✅ 一致 |
> | 顶层键 | `{'ema', 'step'}` | `{'ema', 'step'}` | ✅ |
> | **`ema` 键数** | **914**（外观分支） | **914** | ✅ |
> | `step` | — | 5000 | |
>
> **不要用同目录另外两个**（结构不同，2026-12-11 实测）：
>
|  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- |
> | 文件 | 大小 | ema 键数 | step | 为什么不能用 |
> |---|---|---|---|---|
> | `finesplat_224res.pt` | 5.25 GiB | **998** | 10000 | Stage1+Stage2 端到端权重，多 `stage2_conf` |
> | `stage1_from_finesplat_224res.pt` | 5.20 GiB | **848** | 10000 | 从上面**裁出来**的，键数不符（914 才对） |
>
> ⚠️ **914 键是判据**：`11` 号注释写明本实验起点是"外观分支，914 键"。
> 848 / 998 都对不上，用错会让迁移产物 `p4/gpp4 → p8/gpp64` 出问题。
>
> **复制方式**（Windows 侧）：从上面那个 UNC 路径复制出来，**文件名保持
> `stage1_224res.pt`**，传到服务器 `~/w00950754/dataset/`，
> `05_p_stage.sh` 会自动归位到 `$HISI_B200_MODEL_DIR/stage1_224res.pt`。



| 项 | 值 |
|---|---|
| 来源 | HF `HyebinKim/FineSplat`，文件 `train/stage1_224res.pt` |
| 链接 | `https://huggingface.co/HyebinKim/FineSplat/resolve/main/train/stage1_224res.pt` |
| 镜像 | `https://hf-mirror.com/HyebinKim/FineSplat/resolve/main/train/stage1_224res.pt` |
| 落点 | `$HISI_B200_MODEL_DIR/stage1_224res.pt`（**不要保留 `train/` 子目录**） |

> 本机实测 hf-mirror 返回 **HTTP 429（限流）而非 404** → 文件存在，慢一点重试即可。
> `11` 号会用 `huggingface-cli download`；手动模式下直接 `curl -L` 或浏览器下载。

**校验**（`11` 号不校验完整性，**你必须自己查**）：

##### ✅ 官方基准值（2026-12-11 从 HF LFS pointer 实取，可直接目测比对）

```bash
sha256sum "$HISI_B200_MODEL_DIR/stage1_224res.pt"
```

| 项 | 官方值 | 你的实测 |
|---|---|---|
| **sha256** | **`82a6a2ba11df59a9b01482fc0af182198bc308342d7622485cf2ef90a022cfa7`** | ✅ 一致 |
| 大小 | `6153204103` 字节（≈ 5.73 GiB） | ✅ |
| `ema` 键数 | **914** | ✅ |

> **sha256 来源**：`https://hf-mirror.com/api/models/HyebinKim/FineSplat/tree/main/train`
> 返回的 LFS pointer 里的 `lfs.oid`（LFS 的 oid 就是内容的 sha256）。
> ⚠️ **不要用 `xetHash`**（`cc011f66…`）—— 那是 Xet 分块哈希，与 sha256 不是一回事。
>
> **`stage2_224res.pt` 顺带记一笔**（本实验不用，但同目录容易混）：
> sha256 `057175437c6438ac64f1dfd7571d0872a058ea31d1618350b8622b1b55375748`，`55652859` 字节。

**目测口诀**：前 8 位 `82a6a2ba` + 末 4 位 `2cfa7`。只要这两处对上，基本就是官方原件
（碰撞概率可忽略）；不一致就是传输截断或拿错了文件。

```bash
# ⚠️ sha256_partial 只算大小+首尾 16MB，**查不出中间块损坏**
#    （项目踩过：115K 的 corrupted 被当合格，torch.load 才报 PytorchStreamReader failed）
#    所以必须全量 sha256sum，不能只比大小。
python -c "
import torch
sd = torch.load('$HISI_B200_MODEL_DIR/stage1_224res.pt', map_location='cpu', weights_only=False)
print('✅ 能 load，ema 键数', len(sd['ema']))
"
```

> 本实验**只需要这一个权重**。`finesplat_224res.pt`（5.6 GB，Stage1+Stage2 端到端评测）与
> `da3_giant.safetensors`（5.1 GB）**都不用下** —— 见 `11` 号头部注释。

#### F：pypi 依赖（可用镜像，可能不必手动）

黄区实测 **`tuna` / `huawei` / `files.pythonhosted` 可用**，所以优先直接装：

```bash
HISI_B200_PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
```

只有在 `10` 号装 `requirements.txt` 报网络失败时，才需要手动下 wheel：
`pip download -r requirements.txt -d ~/w00950754/dataset/wheels -i https://pypi.tuna.tsinghua.edu.cn/simple`，
然后服务器上 `pip install --no-index --find-links ~/w00950754/dataset/wheels -r requirements.txt`。

#### 6.6.1 手动模式怎么跑 `10` 号

`10` 号默认会自己 clone/download。手动模式下**先把它要的东西放到位**，它检测到已存在就跳过：

```bash
export HISI_B200_CODE_ROOT=/你的代码根
export HISI_B200_MODEL_DIR=/你的权重根
export HISI_B200_CONDA_ENV=2xplat

# 先确认落点都对（10 号会自己查 2Xplat 关键文件）
ls "$HISI_B200_CODE_ROOT/2Xplat/src/model/model.py"
ls "$HISI_B200_CODE_ROOT/glm_src/glm/glm.hpp"
ls "$HISI_B200_CODE_ROOT/2Xplat/pretrained_weights/imagenet-vgg-verydeep-19.mat"
ls "$HISI_B200_MODEL_DIR/stage1_224res.pt"
```

> **gsplat fork 走本地源**（`10` 号已支持，无需自己敲 pip）：
> ```bash
> export HISI_B200_GSPLAT_SRC=$HISI_B200_CODE_ROOT/_src/gsplat_fork
> ```
> `10` 号会自动从该目录 `pip install --no-build-isolation`，并**钉 `TORCH_CUDA_ARCH_LIST=10.0`**。
> 不设这个变量时仍走 `git+https://`（黄区会失败）。

> ⚠️ **10 号会先卸载 env 里已有的 gsplat**（如 `finesplat` 那种 PyPI 版 1.4.0），
> 否则 pip 可能因版本号更高而跳过覆盖 → fork 没装上，到 `12` 号真跑才报 `no kernel image`。

### 6.7 数据口径探针 `06_p_transforms.sh`（**跑 23c 之前必须先跑**）

```bash
bash yellow_hisi_b200/06_p_transforms.sh
# TFM: NS=… M23=… DIFF=… CONV=… BEST=… AT=… SC=… W=…
```

**它回答的问题**：黄区这份 DL3DV 数据**是否已经做过 OpenGL→OpenCV 坐标系转换**？

`finesplat/23c_prepare_dl3dv_dir.py` 的换基公式
`w2c = inv(A4 @ transform_matrix @ C_FLIP)` 里，`A4`/`C_FLIP` 是
**硬编码常量**（`23_prepare_dl3dv.py:73-76`），假设数据是**原生 OpenGL c2w**。
若数据已被预处理成 OpenCV，**多乘一次 C 会把每个相机绕 x 轴翻 180°**：

> 蓝区实测（`finesplat/EXPERIMENTS.md` 2026-12-03，commit `a7c6286`）：
> 漏 C → 朝向差 **180.0000°**，45/45 前景点 z 变负（落到相机背后），
|  |  |  |
| --- | --- | --- |
> 按 `|z|` 兜底像素偏差中位 **550 px** → 图像模糊/重影，**但不报错**。

| `CONV=` | 含义 | 23c 能不能直接用 |
|---|---|---|
| **`RAW_OPENGL`** | 原生 OpenGL c2w（DL3DV 官方格式） | ✅ 直接用（与蓝区 H100 对拍过的口径相同） |
| **`ALREADY_OPENCV`** | **已转 OpenCV** | 🔴 **不能用** —— 会多乘一次 C，相机全反 |


**全部字段**：

| 字段 | 含义 | 我要看的 |
|---|---|---|
| `NS=` | 抽样场景数 | > 0，否则看 `FAIL=` |
| **`CONV=`** | **是否已转 OpenCV** | **`RAW_OPENGL` ✅ / `ALREADY_OPENCV` 🔴** |
| `M23=` | 与 23 号口径**完全一致**的场景数 | 原生 OpenGL + `AT=A4` 时才 > 0 |
| `DIFF=` | 🔴 **致命**场景数（相机全反） | > 0 则**绝对不能转** |
| **`A4ABS=`** | 🟢 **无害**场景数（A4 被归一化吸收） | > 0 **可以转**，只需在报告记一句 |
| **`SEV=`** | 判定级别，一眼可辨 | `OK` ✅ / `HARMLESS` 🟢 / `FATAL` 🔴 / `UNKNOWN` ⚠️ |
| `BEST=` | 判定出的换基 | `A4@T@C` ✅ |
| `AT=` | `applied_transform` 存在性 | `present`（用 A4）/ `absent` |
| `SC=` | `transforms.w` ÷ 实际图片宽 | `23c --scale` 必须显式给这个值 |
| `KIND=` | 判据失效类型（**不是数据有问题**） | `forward_shot` / `ambiguous` |
| `W=` | 警告码 | `CAMERA_FLIPPED`（致命）/ `REFL`（det<0）/ `SCALE_NONINT` / `NO_IMG_DIR` |
| `FAIL=` | 硬失败 | `no_data_root` / `no_transforms` / `parse_error` |

**判定原理**：枚举 4 种换基组合打分，**按拍摄方式选判据**（两者互补）：

| 拍摄方式 | 识别（PCA 第一主成分方差占比） | 判据 |
|---|---|---|
| **前进式**（手持/无人机前进，相机位置近似共线） | **> 0.95** | 朝向 · **首尾全局位移** |
| 环绕/一般 | ≤ 0.95 | 朝向 · **to_center** |

⚠️ **为什么必须分流**：`EXPERIMENTS.md` 记着「`dot(cam_+z, 相机→质心)` 在前进式拍摄
趋近 0，200 场景批量 **57/200 落灰区**」。机制是：相机共线 → 场景中心落在轨迹上 →
前半段 `to_center` 朝前、后半段朝后 → **被平均抵消 ≈ 0**，四种组合全落模糊区。
合成数据实测共线性：严格共线 `1.0000` / 加抖动 `0.9995` / 环绕圆弧 `0.5000`。

`C_FLIP` 就是 OpenGL→OpenCV 翻面，所以**朝内/朝前组里含不含 C 变体**就是判据：

| 数据 | 朝内/朝前组 | `CONV=` | 23c 能不能用 |
|---|---|---|---|
| 原生 OpenGL | `{A4@T@C, T@C}` | `RAW_OPENGL` | ✅ 直接用 |
| **已转 OpenCV** | `{A4@T, T}` | `ALREADY_OPENCV` | 🔴 **会多乘一次 C，相机全反** |

⚠️ **场景中心必须在「该组合自己的世界系」里算** —— `A4` 是世界侧左乘，
会把相机位置一起换基。早期版本用未换基的位置，对**正确**的 `A4@T@C` 算出
−0.4975 而误判 DIFF（2026-12-11 实测踩坑，已修）。

#### ⚠️ A4 缺失/不符是**无害**的（2026-12-11 核实，别被 DIFF 吓到）

若 06 报 `BEST=T@C` 但 `CONV=RAW_OPENGL`（即 `applied_transform` 存在却**不等于** A4），
**可以直接用 23c 转换**。两条独立证据：

| 证据 | 内容 |
|---|---|
| **蓝区实测**（`EXPERIMENTS.md` 2026-12-03 P3） | 漏 A4 → 旋转差 **0.0000°**；漏 C → **180.0000°**，45/45 前景点 z 变负 |
| **复刻官方归一化**（本机 2026-12-11） | 对同一批位姿左乘 A4 后再过 `_normalize_poses_to_input_frame`：旋转最大差 **1.110e-16**、平移比值恒为 **1.000000** |

机制：2Xplat 的 `_build_avg_camera_frame` 用 Gram-Schmidt 把世界系**整个重定到
平均相机系**，任何世界侧正交变换（含 A4）都被完全吸收。

| 情形 | `SEV=` | 23c 能不能用 |
|---|---|---|
| `need_c=True` + `AT=A4` | `OK` | ✅ 完全一致 |
| `need_c=True` + `AT≠A4`/缺失 | **`HARMLESS`** | 🟢 **能用**，报告记一句即可 |
| **`need_c=False`（已转 OpenCV）** | **`FATAL`** | 🔴 **不能用**，会多乘一次 C，相机全反 |

> ⚠️ 早期版本把第二类也算进 `DIFF` 并报 `W=DIFF_FROM_23`，**纯属吓人**——
> 峰哥第一次看到 `DIFF=2` 就以为不能转。已改为 `A4ABS=` + `SEV=HARMLESS`，
> 警告码也改名 `CAMERA_FLIPPED`（只保留给真正致命的情形）。

**`KIND=` 字段**（判据失效时才有，不是数据有问题）：

| `KIND=` | 含义 | 处置 |
|---|---|---|
| `forward_shot` | 前进式拍摄，旧判据必然失效 | 已用新判据，见 `CONV=` |
| `ambiguous` | 两个判据都失效（轨迹退化/帧数太少） | 须逐位对拍 |

详细日志在 `/tmp/hisi_b200_tfm.log`。

> ✅ **合成数据自测四种组合全部判对**（2026-12-11）：
>
|  |  |  |
| --- | --- | --- |
> | 数据 | 结果 |
> |---|---|
> | 原生 OpenGL + 有 AT | `CONV=RAW_OPENGL BEST=A4@T@C M23=1` |
> | 原生 OpenGL + 无 AT | `CONV=RAW_OPENGL BEST=T@C DIFF=1` |
> | 已转 OpenCV + 有 AT | `CONV=ALREADY_OPENCV BEST=A4@T DIFF=1` |
> | 已转 OpenCV + 无 AT | `CONV=ALREADY_OPENCV BEST=T DIFF=1` |
>
> 另测了无数据根 / 空 frames / 非 4×4 矩阵 / det<0 / scale 非整数 / 纯平移轨迹
> 六种边界，均能正确报出（纯平移会报 `OTH=1` 表示判据失效，需人工看日志）。

---

### 6.7.1 数据转换一键脚本 `07_p_convert_dl3dv.sh`

```bash
# ① 先跑 06（它会把 CONV 写到 /tmp/hisi_b200_tfm_verdict.txt）
bash yellow_hisi_b200/06_p_transforms.sh
# TFM: … CONV=RAW_OPENGL …   ← 必须是 RAW_OPENGL

# ② 再转 —— **不用手输任何变量**（06 的 verdict 会被自动读取）
bash yellow_hisi_b200/07_p_convert_dl3dv.sh 2>&1 | tee ~/convert_$(date +%Y%m%d_%H%M).log
```

**口径传递**：06 成功时把 `TFM:` 那行写到
`${HISI_B200_TFM_VERDICT:-/tmp/hisi_b200_tfm_verdict.txt}`，07 自动读它的 `CONV=`。

| 优先级 | 来源 | 说明 |
|---|---|---|
| 1 | `HISI_B200_CONV` 环境变量 | 显式声明，最高优先 |
| 2 | 06 的 verdict 文件 | 免手输；超 24 小时会警告（数据可能换过） |
| 3 | — | **报错退出**，不猜 |

⚠️ **`CONV` 故意不给默认值**。理由：默认值 = 隐式声明「我确认过口径」，而口径没确认
就转的后果是**静默出错** —— 数据若已转 OpenCV，23c 会多乘一次 `C_FLIP`，每个相机
绕 x 轴翻 180°（前景 z 全负、像素偏差中位 550px、模糊重影）但**不抛异常**，
要等训练完看 PSNR 莫名偏低才发现。改成「读 06 的 verdict」既免手输，又不绕过这道门。

> ⚠️ **FAIL 分支不写 verdict**，避免 07 读到上一次的成功结果。

**它做四件事**：① 解释器自检（只要 `numpy`+`PIL`，**不需要 2xplat env**，可与 10 号并行）；
② 把官方清单的**路径格式**自动抽成纯 `scene_id`（官方 `src/data/dl3dv_train.txt` 每行是
`path/to/dl3dv/<id>/opencv_cameras.json`，而 `23c --scenes-file` 要纯 id）；
③ **永远先 dry 3 个**（秒级验 `--scale` 与图像落位）；④ 正式转换 + 抽检 2 个场景。

| 变量 | 默认 | 说明 |
|---|---|---|
| `HISI_B200_DL3DV_ROOT` | 自动探测 | 候选里第一个存在的（`/srv/.../DL3DV/DL3DV-10K` 等）；**前缀是 `/srv` 不是 `/src`**（commit `9bab58c`） |
| **`HISI_B200_CONV`** | **自动读 06 的 verdict** | 只接受 `RAW_OPENGL` / `ALREADY_OPENCV`；**找不到就拒绝转换**（不给默认值） |
| `HISI_B200_TFM_VERDICT` | `/tmp/hisi_b200_tfm_verdict.txt` | 06 与 07 之间的口径传递文件 |
| `HISI_B200_FS_OUT` | `$CODE_ROOT/../dl3dv_960_fs` | 输出根 |
| `HISI_B200_DL3DV_SCALE` | `4.0` | **应等于 06 的 `SC=`**；`23c` 不给默认值，缺了直接退 |
| `HISI_B200_SUBSET` | `train` | `test` 也要转一份（50 号评测读 `test/`） |
| `HISI_B200_LIMIT` | `0`（全量） | 先小试再全量 |
| `HISI_B200_LINK_MODE` | `symlink` | 不占额外磁盘；`copy` 要预留 2.8 TB |
| `HISI_B200_SCENES_FILE` | 2Xplat 仓内官方清单 | 路径格式或纯 id 都行 |
| `HISI_B200_WORKERS` | `2` | |
| `HISI_B200_DRY` | `0` | `1` = 全程不写盘 |

⚠️ **口径门是刻意的**：`HISI_B200_CONV` 不设就拒绝转换 —— 不确认口径就转，
等于把「相机全反 180°」的风险静默带进训练（**不报错**，只让 PSNR 莫名偏低）。

⚠️ **官方清单与蓝区不是同一份**：2Xplat 官方 `dl3dv_train.txt` 是 **9228 行**，
蓝区用的是 **10347 行**。本脚本按你给的清单转；要复现蓝区口径需拿到那份清单。

**产出**：`<out>/dl3dv_train.txt`（相机 json **绝对路径**，一行一个）——
正是 `13` 号要的 `HISI_B200_DATA_LIST`。

```bash
# 汇合到 13 号
HISI_B200_DATA_LIST=<out>/dl3dv_train.txt bash yellow_hisi_b200/13_gate_checks.sh
```

> ✅ **端到端自测**（合成 2 场景，原生 OpenGL + `applied_transform`）：
> dry → 正式 → 抽检全绿，产出清单每行都是 `.json` 路径、w2c 末行 `[0,0,0,1]`、
> 首帧在盘。反向验证：`--scale 8.0` 被 `23c` 正确拒绝
> （「推出 480×270，但 images_4/ 实测 960×540」）。

---

### 6.7.2 ⏱️ 10 号跑很久时，什么能并行做

10 号要 conda 建 env + 编 gsplat（10~40 分钟）。这段时间**不要空等**：

```bash
# ① 10 号在跑（终端 A）
bash yellow_hisi_b200/10_setup_env_2xplat.sh

# ② 同时开终端 B：只打补丁（纯 git apply，不需要 env）
PATCH_ONLY=1 bash yellow_hisi_b200/11_fetch_repos_weights.sh
```

**为什么能并行**（三条依据）：

| 依据 | 内容 |
|---|---|
| 2Xplat 仓已就位 | `05_p_stage.sh` 已归位，10 号的 clone 段会 `⏭️ 跳过` |
| 打补丁不需要 env | 纯 `git apply`，不用 python / conda |
| 写的是不同文件 | 10 号只在仓不存在时 clone；11 号只改 4 个源文件 —— **无竞争** |

⚠️ **权重下载段需要 env**（`hf` CLI / `huggingface_hub`），所以并行时用
`PATCH_ONLY=1` 只跑补丁。10 号完成后重跑 11 号（**幂等**，补丁会跳过，只补权重）：

```bash
bash yellow_hisi_b200/11_fetch_repos_weights.sh   # 补权重 + VGG19 校验
```

**各脚本对 env 的依赖**（决定能不能并行）：

| 脚本 | 需要 2xplat env | 需要 GPU | 能否与 10 号并行 |
|---|---|---|---|
| `06_p_transforms.sh` | ❌ | ❌ | ✅ 已跑完 |
| `07_p_convert_dl3dv.sh` | ❌（只要 numpy+PIL） | ❌ | ✅ 已跑完 |
| `11` 的补丁段 | ❌ | ❌ | ✅ `PATCH_ONLY=1` |
| `11` 的权重段 | ✅（hf CLI） | ❌ | ❌ 等 10 号 |
| `12_verify_env.sh` | ✅ | ✅ | ❌ 等 11 号 |
| `13_gate_checks.sh` | ✅（门 1/门 4 要 torch） | ✅（门 4 读真 batch） | ❌ 等 12 号 |

> ⚠️ **13 号不能提前跑**：门 1 用 `10_migrate_stage1_p4_to_p8.py`（`import torch`）、
> 门 4 要真读一批数据过 `DynamicInputDataset` —— 两者都要 2xplat env。
> 只有门 2（配置断言，纯 stdlib）和门 3（清单格式，只要 numpy）不依赖 env，
> 但它们被写死在同一个脚本里，没有拆开跑的必要。

**13 号之后**：`14_smoke_200.sh`（定 batch）→ `15_formal_85k.sh`（正式），
这两个都必须等前面的全过。

---

### 6.7.3 ⏱️ 已有 `finesplat` conda env 能不能直接用（`08_p_env_probe.sh`）

```bash
bash yellow_hisi_b200/08_p_env_probe.sh
# ENVP: ENV=finesplat V=… T=… TC=… G=… SRC=… SIGMISS=… GPU=… IGRAD=… DEPMISS=… WHY=…
```

**为什么必须探**：`finesplat` env 是**蓝区 FineSplat（MVP）路线**建的，本实验走 **2Xplat**，
两者对 gsplat 的要求**不同**：

| 项 | FineSplat（MVP） | 2Xplat（本实验） |
|---|---|---|
| gsplat | 官方 PyPI 版够用 | **必须 QitaoZhao fork** |
| 内参梯度 | 不需要 | **必须可导**（offset 布局依赖它） |
| arch | sm_90（H100） | **sm_100（B200）** |

⚠️ 04 号只查了版本号（`EXIST=fp:torch=2.10.0+cu128,gsplat=1.4.0`）——
**版本号对 ≠ 是 fork ≠ 为 sm_100 编的**。

🔴 **最阴险的失败模式**：官方 gsplat 也能 `import gsplat` 成功、版本号也显示 `1.4.0`，
但 `Ks.grad is None`（内参不参与 autograd）→ 训练**不报错**，内参永远不动 →
offset 分支学不到东西，表现为 PSNR 莫名偏低，**排查成本极高**。

| 判据 | 含义 |
|---|---|
| `SIGMISS=` | `rasterization` 缺哪些参数（`render_mode`/`rasterize_mode` 是 fork 标志） |
| `GPU=` | 真渲结果：`ok` ✅ / `ARCH` ❌（no kernel image，不是 sm_100）/ `skipped` |
| `IGRAD=` | 内参梯度：`ok` ✅ / `NONE` ❌（不是 intrinsic-gradient fork） |
| `SRC=` | gsplat 来源：`fork` / `pypi` / `local` / `unknown` |
| `TV=` | torchvision 版本 | ⚠️ 10 号要 `0.25.0`；不同则 pip 会**连带换 torch** → 崩 gsplat |
| `NP=` | numpy 版本 | 2Xplat 钉死 `1.26.4` |
| `DEPMISS=` | 缺的依赖（pip 能补，不是重编） |

| `V=` | 含义 | 下一步 |
|---|---|---|
| **`REUSE`** | gsplat 是 fork + sm_100 可跑 + 内参可导 + 依赖齐 | ✅ **跳过 10 号的建 env 与编 gsplat**，直接 `HISI_B200_CONDA_ENV=finesplat bash 12_verify_env.sh` |
| **`CLONE_REBUILD_GSPLAT`** | torch 与依赖可复用，但 gsplat 必须重编 | `conda create --clone finesplat -n 2xplat`（省 torch 3GB）→ 跑 10 号（自动卸 gsplat 重编） |
| **`CLONE_AND_PIP`** | gsplat 与 arch 都没问题，只缺依赖 | 🟢 **别跑 10 号**（见下），直接补依赖 → `12_verify_env.sh` |
| `REBUILD` | env 里没 gsplat | 老实跑 10 号从零建 |

#### ✅ `V=CLONE_AND_PIP` 的最快路径（2026-12-11 实测命中）

**峰哥实测**：`V=CLONE_AND_PIP T=2.10.0+cu128 TV=? G=1.4.0 SRC=local SIGMISS=none GPU=ok IGRAD=ok DEPMISS=datasets cv2 plyfile`

**gsplat 是 fork + sm_100 可跑 + 内参梯度正常**（`SRC=local file:///tmp/gsplat_fork`），
**只有 3 个依赖缺**。⚠️ **不要跑 10 号**：

| 10 号会做什么 | 后果 |
|---|---|
| `pip install torch==2.10.0 torchvision==0.25.0`（`:340-342`，**无条件**） | 若 env 里 torchvision 版本不同 → pip 替换它会**连带拉新 torch** → gsplat 的 `.so` 链着 torch ABI，**torch 一换就崩** |
| `conda create`（若 env 名不存在） | 白建一遍，torch 3GB 重下 |

**正确做法**（补依赖时**必须 `--no-deps`**，不让 pip 顺手升级 numpy / 拉新 torch）：

```bash
conda activate finesplat
pip install --no-deps datasets==2.14.5 plyfile
pip install 'opencv-python==4.7.0.72' 'opencv-python-headless==4.7.0.72'
# ⚠️ 装完必须确认 torch/gsplat 没被动：
python -c "import torch, gsplat; print(torch.__version__, gsplat.__version__)"

# 直接验证（跳过 10 号）
HISI_B200_CONDA_ENV=finesplat bash yellow_hisi_b200/12_verify_env.sh
```

**省下**：conda 建 env + torch 3GB 下载 + gsplat 编译 ≈ **25~55 分钟**。

⚠️ **探针的 torchvision 盲区已补**（2026-12-11）：08 号现在会查 `TV=` 与 `NP=`。
`torchvision` 版本必须确认 —— 它是 `pip install` 时最容易连带换 torch 的那个包。

#### ⚠️ `datasets` **刻意不装**（2026-12-11 实测踩坑）

官方 `requirements.txt` 列了 `datasets==2.14.5`，但装它会炸：

```
ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4
```

| 环节 | 事实 |
|---|---|
| **2Xplat 用不用它** | ❌ **不用** —— 核过 `dynamic_dataset` / `train` / `loss` / `model` / `base_dataset` / `training_utils` / `init_utils` / `dataset_utils` 八个文件，顶层 `import datasets` **一次都没有**（那几处 `datasets` 是它自己的 `src/datasets/` 目录） |
| 为什么炸 | `datasets 2.14.5`（2023-09 发布）依赖 `pyarrow>=8.0.0`，但 env 里的 pyarrow 是新版（链 **numpy 2 ABI**）→ 版本差 1 年多，ABI 不兼容 |
| 为什么不能升 numpy | 2Xplat 钉死 `numpy==1.26.4`；升了 gsplat 的 `.so` 会因 ABI 变化崩，官方代码行为也会变 |

> 项目记忆里早有这条：「`datasets` 冲突但官方代码不 import」（UMVP 搭建四坑）。
> 这次是**同一个坑第二次出现** —— 说明官方 requirements 的冗余项值得逐个核。

**若将来确实需要 `datasets`**：必须**同时**钉 `pyarrow==15.0.0`
（最后一个明确声明 `numpy<2` 的版本；16.0.0 起声明放宽但 18+ 实际链 numpy 2 ABI），
不能只装 `datasets`。

#### ⚠️ `opencv-python` 换 `headless`（同一次实测）

官方 requirements **两个都列了**（`opencv-python==4.7.0.72` 与 `opencv-python-headless==4.7.0.72`），
装前者会炸：

```
cv2: ImportError: libGL.so.1: cannot open shared object file: No such file or directory
```

| 环节 | 事实 |
|---|---|
| 为什么炸 | `opencv-python` 链 GUI 库（`libGL.so.1`），**服务器没有图形环境**；`headless` 版不链 libGL |
| 两者能否共存 | ❌ **不能** —— 它们装同一个 `cv2` 模块，后装的覆盖前面的。官方同时列两个是给不同环境选 |
| 2Xplat 用不用 | ❌ **不用** —— 核过 **19 个非 DA3 源文件（5441 行）**，**`cv2` 引用 0 次**；图像读写实际只用 PIL（`Image.open`） |

> 装 headless 是为了与官方 requirements 对齐（万一将来用到），不影响运行。

**⚠️ 不用手动清理 —— 10 号的 `§2b` 段会自动做**（重跑脚本即可）。

🔴 **顺序坑（2026-12-11 踩过）**：判定「缺哪些依赖」必须在 `§2b` 清理**之后**。
原顺序是「先判定 → 再清理」，于是判定时 opencv-python 还在（cv2 能 import → 不算缺），
清理后第 3 段按旧结果不装 → **headless 永远装不上**。
现已改为 `2b 清理 → 2c 判定 → 3 装 headless`。

两个包**共用同一个 `site-packages/cv2/` 目录**（wheel 名不同但装同一路径），所以：

| 操作 | 后果 |
|---|---|
| 同时装着 | 后装的覆盖前面的，行为不确定 |
| **只卸一个** | pip 按自己的 RECORD 删文件，可能**删掉另一个的共用文件** |
| ✅ 正确 | **两个都卸 → 只装 headless** |

`§2b` 段做三件事：① 两个包都 `pip uninstall`；② 清残留的 `cv2/` 与 `dist-info`
（pip RECORD 不完整时会留文件，否则装 headless 会混入旧文件）；③ 全部用
`$ENV_PREFIX/bin/python -m pip` **绝对路径**。

> ⚠️ **不要用裸 `pip` 命令** —— 在 conda env 外没有 pip（峰哥踩过）。
> 10 号一律用 `$_ENV/bin/python -m pip`，与当前 shell 环境无关。

若要手动（用 env 的绝对路径）：

```bash
/srv/kirin_descartes_software/home/y00882697/miniconda3/envs/finesplat/bin/python -m pip \
  uninstall -y opencv-python opencv-python-headless
/srv/kirin_descartes_software/home/y00882697/miniconda3/envs/finesplat/bin/python -m pip \
  install --no-deps 'opencv-python-headless==4.7.0.72'
```

> ⚠️ **两个冗余项都是官方 requirements 的**：`datasets` 与 `opencv-python`。
> 教训同上一条 —— **见「官方钉了版本」不能照装，先 grep 源码确认真被 import**。

> ✅ **结论逻辑 7 种情况自测全对**（没 gsplat / 官方 gsplat / 跳过真渲 / arch 不匹配 /
> 内参无梯度 / 只缺依赖 / 全通过）。
> ⚠️ **真渲那一节要占 GPU**（判 sm_100 的唯一办法）；`ENVP_SKIP_GPU=1` 可跳过，
> 但那就判不出 arch → 结论会保守地给 `CLONE_REBUILD_GSPLAT`。

---

### 6.7.4 11 号补丁判据的三个坑（2026-12-11 连踩）

审查项 4 修复后，11 号的 `apply_patch` 又连踩三个坑，都已修：

| # | 坑 | 症状 | 修法 |
|---|---|---|---|
| 1 | apply 后用**全局**标记表复核 | 第 1 个补丁 apply 成功后报「缺 7 个标记」—— 那些是后面 4 个补丁的标记，此刻本来就该缺 | 只复核**本补丁自己**的标记（`own_pairs`），删掉全局 `_MARKER_PAIRS` |
| 2 | `own_pairs` 拼接缺换行 | 两个标记对粘成一行，`[stage1c] ...EMAsrc/commands/train.py\|...` | 用真换行分隔 |
| 3 | 标记串用 `grep -q`（BRE） | `if not \(math\.isfinite(grad_norm)` 匹配不到实际文本 `if not (math.isfinite(grad_norm) and ...` → 误判补丁没打上 | 全部改 **`grep -qF`**（固定串） |

⚠️ **标记串一律用 `grep -F`** —— 它们是固定文本，不该按正则解释。

**验证**（干净基线模拟 11 号的 5 次调用）：

| 场景 | 期望 | 结果 |
|---|---|---|
| 干净仓 | 5 补丁全 apply | ✅ `ALL_5_APPLIED`（1/1、1/1、2/2、1/1、3/3） |
| 二次运行 | 全 SKIP | ✅ 幂等 |
| 旧版补丁（只前半） | 拒绝 | ✅ `BAD 只命中 1/2` + 明确指出缺 `train.py: '[stage1c-ema]'` |

---

### 6.8 起训脚本 `14_smoke_200.sh` / `15_formal_85k.sh`（薄壳，调用 `finesplat/13_exp448_train.py`）

两个都是**薄壳**：只做「路径解析 + 生成 yaml + 起 torchrun + 汇总」，
训练本体是 `finesplat/13_exp448_train.py`（算法侧通用入口，换机器也能跑）。

```bash
# 冒烟：测 s/step 与显存峰值（唯一目的就是把方案 §5.3 的宽区间钉死）
HISI_B200_DATA_LIST=/path/list.txt bash yellow_hisi_b200/14_smoke_200.sh

# 🎛️ 指定卡号（2026-12-14 加）：默认 4,5 被人占了就这样换（环境变量前缀）
HISI_B200_DATA_LIST=/path/list.txt HISI_B200_GPUS=0,1 bash yellow_hisi_b200/14_smoke_200.sh

# 正式：batch 必须显式传（不给默认值，防止没跑冒烟就跑 85K）
HISI_B200_DATA_LIST=/path/list.txt HISI_B200_BATCH=2 HISI_B200_GPUS=4,5 \
  bash yellow_hisi_b200/15_formal_85k.sh
```

🎛️ **卡号唯一通道 `HISI_B200_GPUS`**（2026-12-14 加强校验）。
两个脚本启动前都会：① 校验卡号格式/无重复/真实存在；② 打印**全卡占用表**
（index / 已用 MiB / 利用率%）方便挑空闲卡；③ 所选卡已占 > 5 GiB 给警告（不硬拦）。

| 变量 | 默认 | 说明 |
|---|---|---|
| `HISI_B200_DATA_LIST` | ⚠️ 必须 | 相机 json 绝对路径清单（13 号门 3 已验格式） |
| `HISI_B200_GPUS` | `4,5` | **卡号唯一通道**，不进脚本/配置 |
| `HISI_B200_BATCH` | ⚠️ 15 号必须 | 每卡 batch；由 14 号实测决定 |
| `HISI_B200_SMOKE_STEPS` | `200` | 冒烟步数 |
| `HISI_B200_SMOKE_BATCH` | `1` | 冒烟 batch（探显存上限时改 2 再跑一遍） |
| `HISI_B200_STOP_STEPS` | `85000` | 停机点；**`train_steps=120000` 是 cosine horizon，不改** |
| `HISI_B200_RESUME` | `0` | `1` = 断点恢复（`reset_training_state=false`） |
| `HISI_B200_NO_PERCEPTUAL` | `0` | `1` = `perceptual_loss_weight=0`（**改配方，报告必须写明**） |

⚠️ **三个必须写进报告的口径**：

1. **有效 batch = 卡数 × batch**，官方是 8 卡 × `[4,2,1,1]`（单桶 32 视角档 batch 1）。
   本实验是单桶 **10 视角**，口径不同，**不可说「同 85K 步等价」**。
2. **B200 是 sm_100 / 192 GB**，H100 的 batch 与显存数值**不可照搬**
   （1-a 在 H100 上 8 卡 dmon 峰值 58.1 GiB，但那含 stage3 的 32v×6400 token attention；
   本实验是 10v×2000 token 级，两项方向相反，净结果必须实测）。
3. `stop_steps` 与 `train_steps` **必须分离**：混写会让 cosine 曲线形状与 1-b 不同，
   历史对照失效。

---

### 6.9 训练入口的实现障碍（写代码前必须知道）

官方 `src/commands/train.py::load_model` 用**字符串**取模型类：

```python
module_path, class_name = config.model.class_name.rsplit(".", 1)
ModelClass = importlib.import_module(module_path).__dict__[class_name]
```

而 `finesplat/11_known_camera_two_expert.py` 的 `KnownCameraTwoExpert` 是
`_make_class(repo)` **函数内部动态生成**的类 —— 不在任何模块 `__dict__` 里，
`class_name` **无法指向它**（11 号不能用静态子类的原因：官方 `__init__` 第一句是零参
`super().__init__()`，依赖 `__class__` 单元，import 期才拿到父类会抛
`obj must be an instance or subtype of type`）。

**解法**：`finesplat/12_register_known_camera_model.py` 把动态类注册成
`sys.modules["src.commands.exp448_entry"]` 的属性，`class_name` 写
`src.commands.exp448_entry.KnownCameraTwoExpert`。
`finesplat/13_exp448_train.py` 负责「注册 + `WANDB_MODE=offline` + 建 `api_keys.yaml`
占位 + 转调官方 `main()`」。

⚠️ **不能直接跑官方 `-m src.commands.train`** —— 会
`ModuleNotFoundError: src.commands.exp448_entry`。必须经 `13_exp448_train.py` 启动。
`12` 号会自检这条注册路径（不验的话 14/15 号起来就炸）。

---

## 7. 结论记录

- 黄区实测数字回填 `<algo>/EXPERIMENTS.md` 时，必须标注 **`来源：黄区手动执行`**，和本机、蓝区数据分行记录，不并排比较、不混算
- 不能写「已验证」「已通过」，写「峰哥执行，日志见 <日期>；我未复核机器状态」
- 环境细节（GPU 型号、驱动、conda 前缀、各通道是否放行）一旦确认，回填本文第 1 节

## 8. 与蓝区分工（严格同构，2026-12-11 峰哥定）

**和 `canada_h100/` 完全同一个原则**：算法脚本进算法目录，本目录只放「只在这台机器上有意义」的脚本。

| 要做什么 | 放哪 | 例子 |
|---|---|---|
| 通用训练/推理脚本、算法本体 | **`<algo>/`** | `finesplat/`、`hisilicon_bench/`、`mvp/` |
| 本机专属：自检、环境体检、这台机器的调度/batch 入口（**薄壳**，调算法目录脚本） | **本目录** | `00_p_precheck.sh` |
| 路径适配（不同机器的权重/数据根） | 环境变量（`HISI_B200_*`），**不写进算法脚本** | — |
| 蓝区 Slurm / 8 卡 DDP / 集群路径 | `canada_h100/` | 不要拿过来改路径 |

**判断标准同 `AGENTS.md` §1：换台机器还能不能跑。** 能跑 → 算法目录；只有在这台 B200 上才成立 → 本目录。

变量命名也按机器前缀：本机一律 `HISI_B200_*`，不用泛化的 `HQ_*`（将来有第二台黄区机器时，`HQ_` 无法区分归属）。算法目录里的脚本要读这些变量时，写 `: "${HISI_B200_MODEL_DIR:?...}"` 即可，**不要在算法脚本里写死机器路径**。

规则同 `AGENTS.md` §1「机器目录 vs 算法目录」：算法目录引用本机须知时写一句指过来，**不复制机器知识**。
