# 蓝区 H100 集群使用指南（ca-uae / 迪拜）

> 本目录只描述**蓝区 H100 集群**，不是黄区普通服务器的部署说明。SplatAnything 的黄区运行见 `splatanything/README.md`，蓝区 SA 专用落点与 LGTM 小试见 `splatanything/README_H100.md`。
>
> 🔒 **本站脚本一律不要套到黄区保密服务器上。** 黄区那台 AI 无法登录（只能本机写代码 → 用户手动 push → 服务器手动 pull），机器级边界、禁止出现的东西与预检入口见 [`yellow_hisi_b200/README.md`](../yellow_hisi_b200/README.md)。本目录里的 `ssh` / `scp` / `rsync` 目标、Slurm 提交（`sbatch`/`squeue`/`scancel`）、集群路径与账号**全部属于蓝区专有**，复制过去改路径就是错的。

> 账号 `00950754`（2026-12-24 起本机已无法登录本目录对应的机器，见坑 5）· 原登录 `ssh 加研H100服务器` · 实测记录 2026-11-13  
> 新入口 `ssh hq_h100` 登录的是**另一台机器**，用法见 [`dubai_h100/README.md`](../dubai_h100/README.md)
> 节点 8×H100 PCIe 80GB · 192 核 · 1.35T 内存

## ⭐ 最常用命令（先看这里）

### 当前主线：E8（768² / p8 / gpp16，E3 C80K 续训）→ 见 6.8

```bash
# 60 准备 → 61 门 → 62 冒烟 → 63 正式 → 64 评测；Slurm 不可用时用 65 号直跑包装
```

> 1-a / 1-b / 1-c 复现与 448 MVP 路线均已完成并归档结论（`finesplat/EXPERIMENTS.md`、`STAGE1_REPRO_AUDIT.md`），
> 对应的一次性作业脚本已从本目录移除（git 历史可查，见文末「已移除的历史脚本」）。

### 试一下八卡训练脚本能否跑通

```bash
cd /data/00950754/code/media_code/canada_h100

# 入口 1：通过 Slurm 提交 8 卡 / 168h / 全参 / 25 万步
./12_sa_train.sh start

# 入口 2：Slurm 暂停时直接 torchrun（先 dry-run，不启动训练）
./12a_sa_train_noslurm.sh --gpus 0,1,2,3,4,5,6,7 --iters 250000 --dry-run

# 去掉 --dry-run 后前台启动 8 卡训练；Ctrl-C 收尾
./12a_sa_train_noslurm.sh --gpus 0,1,2,3,4,5,6,7 --iters 250000
```

**两个入口二选一，不要同时跑。** 直接入口仅在管理员允许直接训练的节点使用；登录节点没有 GPU。训练日志与 checkpoint 默认落在 `runs/sa_train/run_<时间戳>_<PID>/`。

其余常用：
```bash
# 单卡 100 步冒烟
./12a_sa_train_noslurm.sh --gpus 0 --iters 100 --ckpt-every 100
# 从已有快照续训
./12a_sa_train_noslurm.sh --rundir /data/00950754/runs/sa_train/job_201366403 --resume
```
完整参数与日志说明见 §4.5。

**登录节点直接跑，不用 salloc、不用等队列，随时可跑、可以反复跑。** 一条命令出齐：

| 项 | 内容 |
|---|---|
| 🎯 作业 | 从 `last_job` 取 jobid → `squeue -j` 精确查状态（不走 `-u`，避免非 tty 下只回表头误报"已结束"）；状态带图标 `✅RUNNING / ⏳PENDING / 🏁COMPLETED / ⛔其他`，并带已跑/时限/预计结束 |
| 📈 进度 | 当前步 / 最近保存步（官方每 5K 存一份）+ `✅ OOM=0` / `✅ NaN=0` / `✅ NaN 跳步分支 0 次` 一票否决式自检 + resume 次数 |
| 💾 ckpt | 文件名 + 体积 + mtime，末尾给份数 |
| 📉 曲线 | 调 `finesplat/stage1_curve.py --step-window 5000` 出**按真实步数分箱**的均值，看 trend 不看逐点 |
| 🎯 评测 | 调 `finesplat/stage1_eval_summary.py` 汇总 `ctx_fit_all/curve.json`：ctx/tgt PSNR、ctx-flat 增益、ge_ratio，并自动判停滞与 ctx-tgt 脱钩 |
| 🐕 watchdog | `eval_watch.log` 的成功轮次数（`EXIT_AGG=0`）与失败行数 |
| ⏱️ 步速 | Iter Time 中位/mean/p90 实测，附 2.4s/step、120K≈80h 的参照 |
| 🧭 判读 | 末尾附四条判据 + 从 yaml 读出的真实 `train_steps`/`stop_steps` + **210K 全链边界**（1-a 仅占 57%，不是成品） |

**选哪一轮日志**（2026-12-04 修）：默认按 mtime 自动挑 `logs/1a*.log` 最新的那一份，
标题里显式打印选中的日志路径。也可用 `RUN_TAG=1a_r2` 或 `LOG=/path/x.log` 强制指定。
此前脚本硬编码 `1a_formal.log`，R2 在跑时仍报 R1 的 25,660 步，晨报串段。

**曲线分箱口径**：`--window N` 切的是 **N 条日志记录**（print_every=20，且头 100 步逐步
打印），记录数 ≠ 步数，分段均值会被头段拖偏。按步数分箱必须用 `--step-window`。

**trend 箭头口径（2026-12-07 修）**：`stage1_quick_status.py` 的 📉/📈 一行现在给**两个**箭头
——「末档」（最后两个分箱）和「整段」（首箱→末箱，带总变化百分比），且两者的容差按指标分开：
loss 用相对 `--tol-loss-pct`（默认 1%），psnr 用绝对 `--tol-psnr-db`（默认 0.05 dB）。
以前只有一个箭头、只比末两档、两个指标共用 1% 相对阈值，导致
`loss 0.1917 → 0.0875 → 0.0885`（整段 −54%，末档 +1.1%）被渲染成一个红 ↑，读起来
像"loss 在上升"；同一次里 psnr 末档 −0.168 落在 0.19 dB 阈值内又判成 `=`，两个指标互相打脸。
**emoji 是指标身份（📉loss 越小越好），不是方向**，方向只看箭头。

> 段落用 emoji 做锚点（`🚀 🎯 📈 💾 📉 ⏱️ 🧭`）+ `━` 分隔线，终端里先扫颜色再读数字；
> 重定向到文件也不影响（纯 UTF-8 字符）。

> 它只读 `/data/sata/00950754/stage1_formal` 下的日志和 ckpt，**不写训练目录、不碰显卡**。
> 切到 1-b 时改脚本顶部 `BASE` / `LOG` 即可（当前写死 1-a 的路径）。

### 其余常用

```bash
ssh 加研H100服务器
cd /data/00950754/code/media_code/canada_h100
chmod +x *.sh *.py    # 首次在新 clone 里必做，否则 ./12_sa_train.sh 报 Permission denied（见坑 4）
```

| 我要做什么            | 命令                                                                                                       |
| ---------------- | -------------------------------------------------------------------------------------------------------- |
| **起训练（8 卡 DDP）** | `./12_sa_train.sh start` — 8 卡 / 168h / 全参微调 SplatAnything / 25 万步                                       |
| **无 Slurm 训练** | `python3 12a_sa_train_noslurm.py --gpus 0,1,2,3,4,5,6,7` — 直接 torchrun DDP；仅在管理员允许直接训练的节点使用 |
| **看卡（常驻监控）**     | `python3 11_gpu_monitor.py` — 显存 MEM + 算力 UTIL + 进程表，1s 刷新，**只有 Ctrl-C 能退**                              |
| 看队列 + 显卡快照       | `./12_sa_train.sh stat`                                                                                  |
| 跟训练日志            | `./12_sa_train.sh tail`                                                                                  |
| **逐卡指标汇总**       | `./12_sa_train.sh metrics` — 各 rank 的 loss / 步速 / 显存 / util / 功耗                                         |
| **停止训练**         | `./12_sa_train.sh stop` → **再跑 `./12_sa_train.sh ls` 复查**                                                |
| 关掉某一个作业          | `scancel <JOBID>`；按名批量 `scancel --name=sa_train`                                                         |
| **传数据上来**        | 本机 WSL：`13_rsync_dataset.sh --dry-run` 看清单，去掉 `--dry-run` 正式传（见 6.5 节）                                   |
| **下 DL3DV 数据集**  | 服务器上 tmux 里跑 `./14_download_dl3dv.py --jobs 8` — 480P 755 GiB / 960P 2.7 TiB / 2K 10.3 TiB / 4K 约 40 TB，落 `/data/sata`（见 6.6 节） |
| **看 1-a 训到哪了** | `bash 36_stage1_1a_report.sh` — 只读、不占 GPU，一次给出进度 / OOM / NaN / ckpt 清单 / 曲线分段均值（见上方首节） |
| **FineSplat Stage-1** | [三段执行与周期评测计划](../finesplat/STAGE1_EXECUTION_PLAN.md)（正式入口及评测闭环待验收） |
| FineSplat 历史 Stage-2/e2e | `./17_finesplat_train.sh smoke` / `start stage2` / `start e2e`（见 6.7 节；不用于当前 Stage-1 任务） |

**最省心的用法：监控开一个终端常驻，另一个终端随便折腾。**

```bash
# 终端 1：开着就不管了
python3 11_gpu_monitor.py

# 终端 2：start / stop / sbatch 随便来，终端 1 都不会断
./12_sa_train.sh start
./12_sa_train.sh stop
```

监控会自动跟随「当前占用 GPU 最多的作业」：训练在跑就跟训练，作业全没了就显示「等待中」，来新作业自动接上。**它只在你按 Ctrl-C 时退出。**

训练的常用变体：

```bash
./12_sa_train.sh start                  # 8 卡 / 168h / 全参 / 25 万步
./12_sa_train.sh start 4 12h gshead     # 4 卡 / 12h / 只训解码头（省显存，约 33M 参数）
./12_sa_train.sh scene <场景目录>        # 固定单场景（默认 examples/ 下 6 个按 rank 轮转）
SA_ITERS=30 SA_ROTATE=15 ./12_sa_train.sh start 2 1h   # 2 卡 30 步冒烟
./12_sa_train.sh metrics                # 最近一次运行的逐卡汇总（loss/步速/显存/util/功耗）
```

监控的常用变体：

```bash
python3 11_gpu_monitor.py -i 0.5      # 0.5s 刷新（最小 0.2s）
python3 11_gpu_monitor.py --once      # 只打一次，适合脚本里取数
python3 11_gpu_monitor.py --jobid <ID>  # 锁定某个作业，它没了就干等、不换台
```

> ⚠️ **停止两步走**：`stop` 只 `scancel` 当前作业，跑完一定再 `ls` 复查一次，  
> 若还有 RUNNING 就带 JOBID 再停一遍。详见 §4.4。
>
> ⚠️ **登录节点没有 GPU**，`nvidia-smi` 报 `Failed to initialize NVML` 是正常的。看卡一律用  
> `python3 11_gpu_monitor.py`（它会自己 `srun` 进计算节点采样）。
>
> ⚠️ `stop` **只 `scancel` 作业，不杀任何本地进程**。监控是常驻的，与作业生命周期解耦。

参数细节：训练见 §4，监控见 §4.2。

## 目录约定（2026-11-13 定，2026-11-28 收紧）

**本目录只放「这台机器本身」的脚本**：建环境、体检、训练提交、监控、存储策略。

**通用训练脚本放各自算法目录**（`splatanything/`、`da3_human/`、`vggt_human/` …），按 AGENTS.md 的编号规范写 `00_setup_env.sh` / `01_download_models.sh` / `02_run_inference.sh`。

判断标准：**换台机器还能不能跑**——

- 通用、跨机可跑的训练 / 推理 / 数据处理 → **算法目录**
- `h100a011` 分区、隐藏队列、登录节点无 GPU、`sbatch`/`squeue`/`scancel`、8 卡 DDP 启动、集群路径 → **本目录**
- 两边都要时：训练主体留算法目录，本目录只放**提交入口 + 集群特化包装**（薄壳调用算法目录脚本），不复制训练代码
- **`10_sa_train.py`（原 `12_sa_train.py`）是历史例外，不迁移**——它是早期专门为蓝区 H100 写的训练本体（8 卡 DDP、集群路径焊死），就地保留。**此后新写的训练脚本一律放算法目录**，本目录不再新增训练本体

**代码只在本机改**（`C:\code\media_code`），峰哥手动 `git push`；服务器上 `git pull` 下来再运行，不在服务器上改代码或提交。

服务器上的代码位置：`/data/00950754/code/media_code/canada_h100/`（本仓 clone，跟着 git 走）。  
下面所有 `cd` 都指这里；脚本内部一律用 `$(dirname $0)` 解析自身目录，**不硬编码绝对路径**。

## 快速开始

```bash
ssh 加研H100服务器                          # 已配好别名
source /data/00950754/envs/activate_splatanything.sh
cd /data/00950754/code/media_code/canada_h100
sbatch 01_verify_env.sbatch                 # 环境体检（约 1 分钟）
```

日常训练与监控的命令见页首「最常用命令」速查表。

## 一、环境已建好

| 项        | 值                                                      |
| -------- | ------------------------------------------------------ |
| 路径       | `/data/00950754/envs/splatanything`（7.7 G）             |
| 激活       | `source /data/00950754/envs/activate_splatanything.sh` |
| Python   | 3.11.18                                                |
| PyTorch  | 2.7.1+cu126                                            |
| numpy    | 1.26.4（**必须 <2**，SplatAnything 要求）                     |
| gsplat   | 1.5.2（JIT 编译已验证：81.5 s 首次，之后走缓存 0.5 s）                 |
| CUDA 工具链 | cuda-nvcc 12.6 + conda gcc 12.4（系统只有 gcc 13、无 nvcc）    |

**为什么环境建在 `/data/00950754/envs/` 而不是 `/data/conda/envs/`**：共享 conda 整个目录只读，`conda create -n` 会失败。必须用 `-p <前缀>` 建到自己的目录。

**为什么不用 `set -u`**：conda 的 `activate.d/activate-gcc_linux-64.sh` 引用未定义变量 `SYS_SYSROOT`，`set -u` 下激活即崩。sbatch 脚本里只写 `set -eo pipefail`。

## 二、跑训练的完整模板

```bash
#!/bin/bash
#SBATCH -J my_train
#SBATCH -p h100a011              # 分区（会自动路由到你的隐藏子分区）
#SBATCH --gres=gpu:8             # 8 卡
#SBATCH -c 32                    # CPU 核（dataloader 用）
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH -o /data/00950754/logs/%x_%j.out

set -eo pipefail                 # ⚠️ 不要加 -u
source /data/00950754/envs/activate_splatanything.sh

cd /data/00950754/code/media_code/<algo>     # 算法目录，不是本目录
python train.py --out /data/00950754/runs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
```

提交 / 查看：

```bash
sbatch train.sh
squeue -a -u $(whoami)           # ⚠️ 必须加 -a，见下面「坑 1」
tail -f /data/00950754/logs/<jobname>_<jobid>.out
scancel <JOBID>
```

## 三、三个必须知道的坑

### 坑 1：裸 `squeue` 看不到自己的任务

集群给每个用户 × 每个节点建了一个**隐藏分区**（`Hidden=YES`），名字形如 `h100a011_u_00950754`。`sbatch` 提交后任务被路由到那里，而 `squeue` 默认跳过隐藏分区。

```bash
squeue -u 00950754    # ❌ 空
squeue                # ❌ 空
squeue -a             # ✅ 能看到
squeue -a -u $(whoami)
```

**一律用 `squeue -a`。**

### 坑 2：`sacct` / `sstat` 查不到历史

`slurmdbd` 记账服务未运行，`sacctmgr list assoc` 是 0 条记录。所以：

- 任务结束后**查不到**耗时、退出码、峰值显存
- **对策：日志里自己打全**（时间戳、显存、loss、最终指标）

### 坑 3：登录节点看不到 GPU

登录节点 `nvidia-smi` 报 `Failed to initialize NVML` 是正常的。要看 GPU 必须进计算节点：

```bash
srun -p h100a011 --gres=gpu:1 --pty bash      # 交互式开一台
srun --jobid=<JOBID> --overlap -n1 nvidia-smi # 看正在跑的任务的 GPU
```

另外：`scontrol show job` 显示 RUNNING 但 torch 还在 import 时，GPU 占用是 0，别误判。

### 坑 4：`./11_gpu_monitor.py` 报 Permission denied

`bash: ./11_gpu_monitor.py: Permission denied` = 文件没有执行位。**不是脚本坏了**，  
`python3 11_gpu_monitor.py` 照样能跑。

为什么会出现：本仓两边都设了 `core.fileMode=false`（AGENTS.md §11，避免 `chmod` 造出  
假 mode change 导致 pull 冲突），代价是**执行位不随 git 传播**——从本机 pull 到  
服务器、或在新 clone 里，`100644` 的脚本一律没有 `x`。

```bash
chmod +x *.sh *.py        # 手动补
```

服务器落点（`/data/00950754/code/media_code`）已装 `.git/hooks/fixperm`，由  
`post-checkout` / `post-merge` / `post-rewrite` 三个钩子触发，在 pull / checkout /  
rebase 后自动给 `canada_h100/` 下带 shebang 的 `.sh` / `.py` 补执行位，不用再手工 chmod。  
钩子是 `.git/hooks/` 里的**本地文件，不入库**——换新 clone 要重新装一份：

```bash
cp /data/00950754/code/media_code/.git/hooks/fixperm <新clone>/.git/hooks/
for h in post-checkout post-merge post-rewrite; do
  printf '#!/bin/sh\nexec "$(git rev-parse --git-dir)/hooks/fixperm"\n' > <新clone>/.git/hooks/$h
  chmod +x <新clone>/.git/hooks/$h
done
# post-rewrite 的 stdin 要先吃掉，否则 hook 子进程写 EPIPE：
#   printf '#!/bin/sh\ncat >/dev/null 2>&1\nexec "$(git rev-parse --git-dir)/hooks/fixperm"\n'
```

### 坑 5：`ssh h100` 连不上 / 直连 IP 被拒

**2026-12-24 起本机连不上本目录对应的机器。** 管理员只放行温哥华 VPS `65.49.231.154`
的出口 IP，本机直连 `69.48.159.15:22` 一律 timeout（`ping` 仍通）；旧账号 `00950754` 经 VPS 跳转也被拒
（`Permission denied (publickey)`）。管理员给的新入口是 VPS 跳板 + 账号 `hq_gsced_sc_qm54ret4`，
登录后落在**另一台机器**上（那套 Slurm 里没有 `00950754` 账号，也没有 `/data/00950754`），
用法见 [`dubai_h100/README.md`](../dubai_h100/README.md)。`~/.ssh/config` 里的链路：

| 别名 | 指向 | key |
|---|---|---|
| `hq_jump` | `root@65.49.231.154`（VPS 跳板，加拿大温哥华） | `~/.ssh/id_ed25519` |
| `hq_h100` | `hq_gsced_sc_qm54ret4@69.48.159.15`，`ProxyJump hq_jump` | `~/.ssh/id_ed25519_hq_h100`（管理员发的 key） |
| `加研H100服务器` / `h100` | 旧账号 `00950754`，同样经跳板 | `~/.ssh/id_ed25519_h100`（已被拒，保留备查） |

| 写法 | 结果 | 为什么 |
|---|---|---|
| `ssh hq_h100` | ✅ 可登录，但是**另一台机器** | 命中上表第二行，自动两跳；不是本目录描述的机器 |
| `ssh 加研H100服务器` / `ssh h100` | ❌ `Permission denied (publickey)` | 旧账号公钥被拒（2026-12-24 实测）；账号恢复后可直接用 |
| `ssh 00950754@69.48.159.15` | ❌ `Connection timed out` | 直连不在白名单；且不带 key |

**未同步的旧入口**：`13` / `52` / `57` / `74` 号上传脚本仍写死 `H100_USER=00950754`、直连
`HOST`、`/data/00950754/...` 目标，并在 WSL 侧用自己的 key，**现在都跑不通**。
需要同样的功能时到 `dubai_h100/` 按新机器的账号和路径重写，不要在本目录改路径凑合。

以下为旧记录（2026-11-21 ～ 2026-12-23 期间的做法，保留作对照）：

| 写法 | 结果 | 为什么 |
|---|---|---|
| **`ssh 加研H100服务器`** | ✅ **正解** | 命中 `~/.ssh/config` 里的 `Host 加研H100服务器`，带 `IdentityFile ~/.ssh/id_ed25519_h100` |
| `ssh 00950754@69.48.159.15` | ❌ `Permission denied (publickey)` | 直连 IP **不带密钥路径**，默认拿 `~/.ssh/id_rsa` 去试，而这台机只认专用 key |
| `ssh h100` | ⚠️ 时好时坏 | 见下 |

`ssh h100` 的历史变化，值得单独记一笔：

- 一度**完全不可解析**（`Could not resolve hostname`）——config 里只有中文 Host 名，没有 `h100`
- 后来把 Host 行写成 `Host 加研H100服务器 h100`，**两个别名同时挂上**，`ssh h100` 才跟着能用

所以 `ssh h100` 能用是**中文别名存在**的副产品，不是独立的配置。**用中文名，别用 `h100`** ——
换机器、换 clone、别人接手时，中文名是唯一保证存在的那个。

另外 22 端口在 2026-12-24 之前**偶发 timeout**（出口 IP 白名单 / WiFi 认证所致，见 `2026-11-21` 日志），
当时 `ping 69.48.159.15` 通但 22 超时要先查本机出口 IP 有没有备案；2026-12-24 起直连超时是白名单只留 VPS 的结果。

`IdentityFile` 那条是硬前提：少了它就只能走密码，而集群**已禁用密码登录**。

## 四、训练与监控

两个脚本，配套用：`12_sa_train.sh` 提交训练，`11_gpu_monitor.py` 实时看卡。

### 4.1 训练：`12_sa_train.sh`

作业形态：**单节点 8 卡，torchrun 起 8 个进程，NCCL 数据并行**。每个 rank 读一个真实场景  
（`examples/` 下 `aerial` / `indoor` / `object` / `pano` / `rig` / `street`，8 个 rank 按序轮转），  
每步 `all-reduce` 平均梯度后各自 `optimizer.step()`，快照只在 rank0 写。

```bash
cd /data/00950754/code/media_code/canada_h100
./12_sa_train.sh start                  # 8 卡 / 168h / 全参 / 25 万步（推荐）
./12_sa_train.sh start 4 12h gshead     # 4 卡 / 12h / 只训解码头
./12_sa_train.sh scene /path/to/images  # 固定单场景
./12_sa_train.sh stat                   # 队列 + 显卡，一条命令看全
./12_sa_train.sh ls                     # 我的训练作业
./12_sa_train.sh tail                   # 跟日志
./12_sa_train.sh metrics                # 逐 rank 汇总：loss/步速/显存/util/功耗
./12_sa_train.sh stop                   # 停掉训练作业（之后一定再 ls 复查）
```

`start` 的参数位：`[gpus] [hours] [scope]`，默认 `8 168h all`。

**规模与预算**：全参 9.42 亿参数（encoder + gs_head + 冻结的几何先验），  
每 rank 稳态显存 **18.6 GiB 已用 / 65.9 GiB 预留**，实测 `util 100%`、`约 270~300 W/卡`、  
`1.18 s/step`。8 卡 25 万步约 **82 小时**，落在 168h 时限内自然结束，不续期。

**任务致死只有两种原因**：跑完（退出码 0）或外部 `scancel`。丢卡、OOM 都会直接退出并  
在 `.out` 里留 traceback，不会静默重试。

环境变量（全部 `SA_` 前缀）：

| 变量              | 默认       | 说明                                     |
| --------------- | -------- | -------------------------------------- |
| `SA_SCENE`      | 空        | 单场景 `images/` 目录；给了就 8 卡共用             |
| `SA_SCENES`     | 空        | 逗号分隔多场景；空 = `examples/` 下 6 个按 rank 轮转 |
| `SA_RES`        | `504`    | 分辨率，**必须是 14 的倍数**（patch size）         |
| `SA_NVIEWS`     | `8`      | 每步视角数（场景图多时等间隔均匀抽样到这个数）                |
| `SA_ROTATE`     | `500`    | 每 N 步轮换一次视角窗口                          |
| `SA_ITERS`      | `250000` | 总步数，跑完自然结束                             |
| `SA_LR`         | `1e-5`   | 学习率                                    |
| `SA_SCOPE`      | `all`    | `all` 全参 / `gshead` 只解码头               |
| `SA_CKPT_EVERY` | `20000`  | 快照间隔（写 `<rundir>/ckpt.pt`，覆盖式）         |
| `SA_RESUME`     | `0`      | `1` = 从 `<rundir>/ckpt.pt` 续训          |
| `SA_SEED`       | `1234`   | 随机种子                                   |

### 4.2 监控：`11_gpu_monitor.py`

**监控是常驻独立程序，与任何作业无关。** 开一个终端跑着，然后随便 stop / start / sbatch，它都不会退出，只会自己换台跟。

```bash
python3 11_gpu_monitor.py                    # 常驻监控，1s 刷新，只有 Ctrl-C 能退
python3 11_gpu_monitor.py -i 2               # 2s 一次（最小 0.2s）
python3 11_gpu_monitor.py --jobid 201362394  # 锁定某个作业（它没了就干等，不换台）
python3 11_gpu_monitor.py --once             # 只打一次（无作业时返回码 2）
python3 11_gpu_monitor.py --rescan 5         # 无作业时每 5s 扫一次队列（默认 3s）
python3 11_gpu_monitor.py --no-procs         # 不显示进程表（快一点）
python3 11_gpu_monitor.py --no-bar           # 纯文本（不画进度条，好复制）
python3 11_gpu_monitor.py --log mon.jsonl    # 顺带落盘
```

**跟随规则**（不加 `--jobid` 时）：扫 `squeue` 找一个 **RUNNING 且分到 GPU** 的作业，按 `(GPU 张数, 作业号)` 倒序取第一个。所以：

| 你的操作             | 监控的反应                                    |
| ---------------- | ---------------------------------------- |
| 作业结束 / `scancel` | 采样器报 `STEP CANCELLED` → 转「等待中」，**进程不退出** |
| 提交新作业            | 最多 `--rescan` 秒后自动接上新作业                  |
| `sbatch` 别的作业    | 同样自动接上；同时在跑就跟 GPU 多的那个                   |
| 采样器崩 / 环境失效      | 退避重试（2s→30s 封顶），**进程不退出**                |
| `Ctrl-C`         | 唯一能结束监控的操作                               |

> ⚠️ `--jobid` 是**锁定**语义：那个 ID 不在 RUNNING 就一直等，绝不偷偷换到别的作业。要「跟着当下占 GPU 的作业」就别加这个参数。

输出（三块：合计行 + 每卡表 + 进程表）：

```
[2026-11-14 12:07:22] h100a011 · job=201366403 (sa_train,8卡) @ h100a011 · RUNNING · 刷新 1.0s
数据来源: pynvml @ 计算节点 h100a011

  合计  8 卡 · 显存 534.8G/637.2G (84%) · 平均 UTIL 100% · 功耗 2210W
  ──────────────────────────────────────────────────────────────────────────
  GPU  型号/状态      UTIL  算力占用             MEM%  显存占用            显存GiB      温度  功耗
  ──────────────────────────────────────────────────────────────────────────
  0    H100 80G        100% ██████████████        84%  ████████████░        68.5/79.6    68C   288/350W
  1    H100 80G        100% ██████████████        84%  ████████████░        68.5/79.6    69C   286/350W
  ...

  PROCS  8 个进程
  ──────────────────────────────────────────────────────────────────────────
  GPU  PID       USER        进程名                            显存
  0    3964906   00950754    python                            68.5G
```

无作业时的样子：

```
[2026-11-14 12:09:59] h100a011 · 无占用 GPU 的作业 · 每 2s 重扫队列

  作业 201366403 已结束/被取消，等待新作业…

  监控常驻：执行 start / stop / sbatch 都不影响本面板，
  检测到占 GPU 的作业会自动接上。Ctrl-C 退出监控。
```

> `MEM%` 是**真实占用率**（已用/总量）。NVML 另有一个 `memory util`（显存控制器忙闲）字段，和占用率是两回事、并排看极易混淆，所以**表格里不显示**了，但 `--log` 的 jsonl 里仍保留 `mem_util`，需要时自己取。


**为什么不用 nvitop**：nvitop 的本体（`cli.py` / `tui/`）是 **GPL-3.0**，抄进仓库会传染整个项目；它的 API 层（`nvitop/api/`）虽是 Apache-2.0，但它依赖 `nvmlInit()` 直连 NVML，而**本集群登录节点没有 NVML**（`nvmlInit()` 报 `NVMLError_Unknown`）。两个理由一起决定了：**学它的原理，不抄它的代码**。

**架构：远端常驻采样器 + 本地渲染。**

```
登录节点                                             计算节点（作业内）
  python3 11_gpu_monitor.py
        │
        └─ srun --jobid=<ID> --overlap -n1 bash -c "source <env>; python -c 'exec(stdin)'"
                │  源码经 stdin 喂过去，只握手一次
                ▼
           常驻循环：pynvml 采样 → 每帧一行 JSON → stdout
                │
        ◄───────┘
   本地读管道 → 渲染表格 → 清屏重绘
```

**关键性能数字**：`pynvml`（`nvidia-ml-py`）进程内直连 NVML，实测 50 次（util+mem+temp+power）共 **4.7 ms ≈ 0.094 ms/次**；`nvidia-smi` 单次 **0.62~1.61 s**，相差约**一万倍**。这是能把刷新率压到 1s（甚至 0.2s）的唯一原因——旧版 5s 一次是因为每次都要付 `nvidia-smi` 的启动税。

⚠️ **计算节点的非交互 shell 没有 `python`**（`which python` → exit 127）。远端命令串必须先 `source` 环境脚本，默认 `/data/00950754/envs/activate_splatanything.sh`，可用 `--env-script` 改。改了环境路径没同步会看到「远端采样器已退出」，脚本会把远端 stderr 最后 3 行拼进提示。

**取数路径**（自动选）：

1. 已在计算节点（有 `SLURM_JOB_ID`）→ 直接本地 `pynvml`
2. 在登录节点 → `srun --jobid=<ID> --overlap -n1` 起远端采样器（借用已有作业的资源切片，不重新排队）
3. 加 `--native` → 退回 `nvidia-smi -lms` 流式模式（无 pynvml 时的兜底，8 卡相邻行间隔约 2 ms，全程 CPU 占用极低）

### 4.3 提交与停止的操作手册

**启动**（一条命令，默认 8 卡 / 168h / 全参 / 25 万步）：

```bash
cd /data/00950754/code/media_code/canada_h100
./12_sa_train.sh start
```

看到 `Submitted batch job <JOBID>` 就是提交成功。等 30~60 秒（8 个进程要各自加载 1322 个  
张量），然后：

```bash
./12_sa_train.sh ls          # 确认 RUNNING
./12_sa_train.sh tail        # 看是否出现 "[rank0/gpu0] 开始训练"
./12_sa_train.sh metrics     # 各 rank 的 loss / 步速 / 显存 / util
```

**停止**：

```bash
# ① 停掉作业
./12_sa_train.sh stop

# ② 立刻复查——scancel 后作业会先进 COMPLETING，还会在 squeue 里挂一会儿
./12_sa_train.sh ls

# ③ 若还有 RUNNING/PENDING，带 JOBID 再停一次
./12_sa_train.sh stop <JOBID>
```

**手动兜底**（`12_sa_train.sh` 本身出问题时）：

```bash
squeue -a -u $USER                       # ⚠️ 必须加 -a，见 §3 坑 1
scancel <JOBID>                          # 停单个
scancel --name=sa_train                  # 按作业名批量停（sbatch 里的 -J 名）
scontrol show job <JOBID> | grep -i time # 确认到期时间
```

**确认真的停了**：`squeue -a -u $USER` 输出为**空**，且 `./12_sa_train.sh stat` 的显卡那段  
回落到 `0% / 个位数 W / 0 GiB`。两个条件都满足才算停干净（GPU 显存释放有几十秒延迟，别急）。

### 4.4 DDP 实现要点（改脚本前必读）

**1. 只用 6 个真实场景给 8 个 rank 分**，`scene_path = scenes[rank % len(scenes)]`。  
所以 rank0 与 rank6、rank1 与 rank7 读同一个场景——日志里这两对 loss 会完全相同，  
这是**梯度同步生效的证据**，不是 bug。

**2. 梯度按 128 MB 分桶 all-reduce**，不能一次性 `all_reduce` 全参梯度（9.4 亿参数 ≈ 7.5 GiB  
的梯度缓冲），否则显存峰值会顶穿。实现用 `torch._utils._flatten_dense_tensors` /  
`_unflatten_dense_tensors` 做桶内拍平与还原，每桶 `all_reduce(SUM)` 后 `div_(world_size)`  
取平均。

**3. NCCL 句柄必须用物理卡号，不能用 local_rank**。`CUDA_VISIBLE_DEVICES` 只影响 torch，  
**NVML / `nvidia-smi` 完全不认它**（实测 CVD=1 时 `--query-gpu` 仍输出全部 8 行，且  
`out[0]` 恒为物理卡 0）。所以日志里的 util/功耗要走 `phys_gpu(local_rank)` 映射回物理号再取句柄。  
这条坑在旧版一卡一进程时曾让 8 卡日志全线读到卡 0 的数。

**4. 快照只在 rank0 写，并且前后各一道 `dist.barrier()`**。`ckpt.pt` 是覆盖式的（全参  
1 份约 11.3 GB），`--resume` 从它恢复；所有 rank 的 optimizer 状态由 DDP 保证一致，  
只存 rank0 即可。

**5. 每步顺序不能改**：

```
zero_grad → forward → gsplat 渲染 → MSE 光度 loss → backward
        → sync_grads（NCCL all-reduce 平均）→ clip_grad_norm → opt.step
```

`sync_grads` 必须在 `opt.step()` 之前、`clip_grad_norm` 之前，否则各 rank 会用不同的  
梯度走下去，几百步后模型就发散。

**6. 启动方式固定为 `torchrun --standalone --nnodes=1 --nproc_per_node=$NGPU`**，  
`NGPU` 取自 `SLURM_GPUS_ON_NODE`。不要改回 `python 10_sa_train.py`——单进程模式下  
`init_process_group` 会退化成 world_size=1，8 张卡只有一张真正在算。

## 4.5 训练内容：`10_sa_train.py`

### Slurm 暂停时：直接启动（`12a_sa_train_noslurm.py`）

仅在管理员允许直接运行训练的节点使用。该启动器复用同一训练主体与真实损失，不调用
`sbatch`，不自动重启，也不包含后台保活逻辑：

```bash
cd /data/00950754/code/media_code/canada_h100
# 先打印完整配置，不启动训练
python3 12a_sa_train_noslurm.py --gpus 0,1,2,3,4,5,6,7 --iters 250000 --dry-run
# 在允许直接训练的节点前台启动 8 卡 DDP；Ctrl-C 收尾
./12a_sa_train_noslurm.sh --gpus 0,1,2,3,4,5,6,7 --iters 250000
# 单卡 100 步冒烟
./12a_sa_train_noslurm.sh --gpus 0 --iters 100 --ckpt-every 100
# 已有快照续训
./12a_sa_train_noslurm.sh --rundir /data/00950754/runs/sa_train/job_201366403 --resume
```

缺省激活 `/data/00950754/envs/activate_splatanything.sh`，在 `runs/sa_train/run_<时间戳>_<PID>/`
新建输出目录，`console.log` 与终端同步记录真实训练输出，`metrics_rank*.jsonl` 和
`ckpt.pt` 与原入口兼容。`--max-hours` 可设置主动收尾时限；`--iters 0` 没有调度器兜底，
仅限有人看守的短测试。**直接运行是否合规由集群当前管理策略决定，不要用本入口绕过 Slurm 限制。**

### 跑的是什么

```
8 视角图像 → encoder(RoPE ViT) → gs_head 出高斯参数 → 体素合并
          → gsplat 可导光栅化 → 渲染 RGB → MSE 光度 loss → backward
          → NCCL all-reduce 平均梯度 → AdamW
```

学生网络 `GaussianWorldMirror`（全参 9.42 亿）+ 冻结的几何先验 `GeometryWorldMirror`。  
数据是 `SplatAnything/examples/` 下 6 个真实场景的图片，**不需要额外准备数据集**。

固定 **25 万步**（约 1.18 s/step → 约 82 小时）后自然结束。

### 实测数据（2026-11-14，8×H100 PCIe，DDP）

| 项         | 8 卡 DDP 全参               | 2 卡 DDP 全参      | 1 卡全参（旧一卡一进程） |
| --------- | ------------------------ | --------------- | ------------- |
| 可训参数      | 942,046,860              | 同               | 同             |
| 显存（已用/预留） | 18.6 / 65.9 GiB          | 18.6 / 65.9 GiB | 63.6 峰值       |
| NVML 单卡占用 | 68.5 / 81.5 GiB          | —               | 63.6 GiB      |
| util      | **100%**（8 卡全满）          | 100%            | 100%          |
| 功耗        | 235~301 W/卡              | 321~323 W/卡     | —             |
| 步速        | 1184~1187 ms/step        | 1000 ms/step    | 963 ms        |
| loss      | 0.0080 → 0.00364（30 步短测） | → 0.0024        | → 0.00637     |

`gshead` 范围（只训解码头，≈33M 参数）更快更省：426 ms/step。

### 视角窗口是怎么定的

`build_views` 会读**全部**图片（object 23 张、rig 150 张），但全参训练时 encoder 激活随  
视角数线性涨，23 视角就能把 80G 卡撑爆。所以 `--n-views` 对真实场景也生效：按等间隔  
**均匀抽帧**，既保住 360° 覆盖又把激活压回预算。日志会打 `视角抽样 23 → 8`。

视角窗口每 `--rotate-every`（默认 500）步在场景内换一组，窗口起始位按 `n_all // n_views`  
步进，保证 360° 都被覆盖到。

### 日志长什么样

```
[rank0/gpu0] 场景 aerial：100 视角，504x504
[rank0/gpu0] 可训 942,046,860 参数（all）｜场景 aerial｜100 视角
[rank0/gpu0] 开始训练：iters=250000 lr=1e-05 world=8
[rank0/gpu0] 视角窗口 #1（8 视角）
[rank0/gpu0] step     20/250000｜loss 0.003378（EMA 0.005037，best 0.003378）｜1184 ms/step｜0.84 it/s｜剩 249980 步 / 约 82.2 h｜显存 18.6/65.9 GiB｜util 100%｜  235W｜α 0.973
```

每行都带 `util` 和功耗是**故意的**：外部 `nvidia-smi` 看到的是一回事，训练日志里逐步打印  
util/功耗是另一回事 —— 后者是「这个 rank 此刻真在算」的直接证据，且按物理卡号取值，  
不会被 `CUDA_VISIBLE_DEVICES` 骗。

### 为什么现在用 DDP

一卡一进程（8 份互不相关的副本）原来是为了「每张卡都有负载」。但那本质上是 8 个独立实验，  
不是一次训练。改成 DDP 后：

- 8 个 rank 共享同一份模型状态，等效 batch 是单卡的 8 倍，梯度是真平均过的；
- 每步多出一次梯度 all-reduce（本机 PCIe 互联，实测 22.8 GB/s，见 §5），8 卡实测  
  1184 ms/step vs 2 卡 1000 ms，**额外开销约 18%**，换来的是真正的一次训练而不是八次；
- 容错变差（一个 rank 挂全组退出），但换来的是可复现、可续训、指标有意义的单条训练曲线。

## 五、GPU 拓扑（影响多卡策略）

8×H100 **PCIe**，不是 NVSwitch 全互联：

- 只有 GPU 对（0-1、2-3、4-6、5-7）走 `NV12` NVLink
- 跨对全部走 PCIe
- NCCL all-reduce 实测 **22.8 GB/s** @256MB（全 NVSwitch 的 H100 能到 300+）

**结论**：8 卡训练用 **FSDP / ZeRO**，不要用纯 DDP（DDP 每步都要 all-reduce 梯度，PCIe 是瓶颈）。

## 六、存储

详见 `STORAGE.md`。一句话：

- **正在训的数据集 → `/data/00950754/datasets/`**（SSD 2.0 GB/s）
- **原始/归档 → `/data/sata/00950754/`**（HDD 179 MB/s，107 T）
- **家目录只有 51 G，不放数据**

上传数据用 `13_rsync_dataset.sh`（见下节）。

## 6.5 上传数据集：`13_rsync_dataset.sh`

Windows 侧没有 `rsync`，脚本必须**在 WSL 里跑**（首次会自动把  
`C:\Users\wangyufeng\.ssh\id_ed25519_h100` 拷进 WSL 并 `chmod 600`，  
因为 `/mnt/c` 上的私钥权限是 0777，ssh 会直接拒用）。

```bash
# 1. 先看清单，不传
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/13_rsync_dataset.sh --dry-run

# 2. 正式传（Ctrl-C 或断电后重跑同一条命令即续传）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/13_rsync_dataset.sh

# 3. VPN 额度紧张时限速 64 Mbps
... 13_rsync_dataset.sh --bwlimit=8000

# 4. 传完对拍（应报「无待传文件」）
... 13_rsync_dataset.sh --verify

# 5. 关键文件（权重等）传完后做两端全量 sha256 对拍（大小/mtime 一致 ≠ 内容一致）
... 13_rsync_dataset.sh --src "<本机目录>/" --dest "<远端目录>/" --no-compress --sha256
```

默认源 `D:\dataset\训练数据\UE-20261208-91组`（91 case，1 空 → 90 有效），  
默认落点 `/data/00950754/datasets/ue_20261208_91/`（SSD）。**别改到家目录**——只有 51 G，  
塞满会连 ssh 都登不上。

> ⚠️ **2026-12-14 变更**：默认路径从 `ue53_portrait`（第一批UE渲染数据-53组）改为 91 组。
> 53 资产是头肩特写口径，**已废弃**，见 `finesplat/ADAPT_UE_PORTRAIT_448.md` §2.7。
> 需要旧数据时用 `--src` / `--dest` 显式指定。

**断点续传**：rsync 跳过「大小 + mtime 一致」的已完成文件；`--partial-dir=.rsync-partial`
把半截文件留在远端隐藏目录，重跑时对单个大文件做块级续传。脚本外层还有重试循环
（默认 5 次，退避 20/40/60…s），网络抖动不用人盯。

**传一半终端断了怎么办**：rsync 是本机 WSL 里跑的进程，终端关了就跟着终止——
**不用找回现场，重跑第 2 条命令即可**，它自己会跳过已传完的文件接着传。
想查「断之前传到哪了 / 还剩多少」，跑 `--verify` 对拍，它会列出未同步条目数。
要彻底防这个场景，在 WSL 里开 tmux 再跑（会话独立于终端，断开不杀进程）：

```bash
tmux new -s rsync                  # WSL 里建会话，在里面跑第 2 条命令
# Ctrl-B 松手再按 D                # 主动脱离（进程继续跑）
tmux ls                            # 列出会话
tmux attach -t rsync               # 重开终端后找回：回到实时进度条画面
```

tmux 更多用法见「tmux 速查」（§6.6，同一套命令，服务器侧长任务也用它）。

**退出码**：0 成功｜2 参数/环境错｜3 远端空间不足｜4 重试耗尽或连不上｜5 对拍仍有未同步条目。

## 6.6 下载 DL3DV-ALL 数据集（480P / 960P / 2K / 4K）：`14_download_dl3dv.py`

**在服务器上下，不要在本机下。** 2026-11-30 实测同一 HF 公开文件：

长任务放 tmux 里跑，ssh 断连不影响下载（用法见下方「tmux 速查」）。

| 环节             | 本机                           | H100          |
| -------------- | ---------------------------- | ------------- |
| HF 下载（单流 30 s） | 0.49 MB/s（10808）；直连完全不通      | **29.9 MB/s** |
| HF 下载（4 并发）    | —                            | **~120 MB/s** |
| 本机 → H100 上传   | **1.0 MB/s**（200 MB 传 103 s） | —             |

四套分辨率都是 11 个分卷 `1K…11K`、10,581 个 zip：

| 数据集              | 总量                      | H100 @120 MB/s    | 落点                            |
| ---------------- | ----------------------- | ----------------- | ----------------------------- |
| `DL3DV-ALL-480P` | 810.8 GB（755.1 GiB）     | 约 1.9 h（单流 7.5 h） | `/data/sata/…/DL3DV-ALL-480P` |
| `DL3DV-ALL-960P` | 3,015.0 GB（2,807.9 GiB） | 约 7 h（单流 28 h）    | `/data/sata/…/DL3DV-ALL-960P` |
| `DL3DV-ALL-2K`   | 11,347.4 GB（10,568.1 GiB） | 约 26 h（单流 105 h） | `/data/sata/…/DL3DV-ALL-2K`   |
| `DL3DV-ALL-4K`   | 约 40 TB（`--list` 实测 39.9 TiB） | 约 90 h+       | `/data/sata/…/DL3DV-ALL-4K`   |

本机要 7–19 天，而且下完再传上来还要 9.4 天——"本机下完再传"这条路不成立。

> ⚠️ **各分辨率的 zip 文件名完全相同**（场景 hash，如 `1K/001dccbc….zip`），只有内容不同  
> （同一场景 56.5 MB vs 210.5 MB）。**绝不能放同一目录**。脚本已把输出目录按 repo 名自动推导，  
> 且目标目录 `_manifest.json` 记录的 repo 不一致时直接拒跑。

数据集是 **gated(auto)**，**每个 repo 要分别点一次 Agree**（2K 在点之前 resolve 返回 403）。
token 配一次就通用：

```bash
export HF_TOKEN=hf_xxxxxx          # 或 echo -n hf_xxx > ~/.cache/huggingface/token
cd /data/00950754/code/media_code/canada_h100
chmod +x 14_download_dl3dv.py      # 新 clone 里必做

./14_download_dl3dv.py --list                # 480P（默认）
./14_download_dl3dv.py --repo 960P --list    # 960P
./14_download_dl3dv.py --repo 2K --list      # 2K

./14_download_dl3dv.py --repo 2K --limit 3   # 冒烟：先 3 个文件确认 token 和链路
./14_download_dl3dv.py --repo 2K --jobs 8    # 2K 全量（10.3 TiB）
```

`--repo` 接受分辨率短名（`480P` / `960P` / `2K` / `4K`）或完整 repo id（`DL3DV/DL3DV-ALL-2K`），省略即 480P。

- **默认落点 `/data/sata/00950754/dl3dv/<repo名>`**（HDD，107 T）。`/data` 只剩 733 GiB，  
  连 480P 都装不下，更别说 960P/2K/4K。HDD 写 179 MB/s 不是瓶颈，下载才是。
- 断点：`<name>.zip.part` + `Range` 续传，Ctrl-C / 断网 / 关机后重跑同一条命令即可；  
  清单缓存 `_manifest.json`（按 repo 隔离），上游更新才需要 `--refresh`。
- 收尾核对：`--dry-run` 打印「已完成 X，还需 Y」，X + Y 等于该数据集总量就是齐了，  
  且不会多下一个字节。
- `--jobs` 从 8 起；进度条速率掉到 30 MB/s 以下说明被上游限流，调回 4 再观察。

### tmux 速查（长任务防断连）

ssh 断连不影响 tmux 里的进程，重连后 attach 回原会话即可看到实时进度条：

```bash
tmux new -s dl3dv        # 建会话，在里面跑下载命令
# Ctrl-B 松手再按 D      # 脱离（进程继续跑）
tmux ls                  # 列出所有会话
tmux attach -t dl3dv     # 断连重登后找回：回到上次的画面
tmux kill-session -t dl3dv   # 用完关掉
exit                     # 会话里退出命令也行
```

- 会话名随意（`-s dl3dv`），不用 tmux 直接挂后台也行：`nohup ./14_download_dl3dv.py --jobs 8 > /tmp/dl3dv.log 2>&1 &`，看进度 `tail -f /tmp/dl3dv.log`（`--plain` 单行输出更适合重定向）。
- 找不到会话、或想确认"断连这段时间有没有在跑"：直接 `./14_download_dl3dv.py --repo 960P --dry-run`——它按磁盘上的 zip + `.part` 算进度，与进程状态无关，是最可靠的对账方式。

## 6.7 FineSplat 训练测试：`16_setup_finesplat_env.sh` + `17_finesplat_train.sh`

> **当前目标为 Stage-1 重训**：本节 17/22 入口仅支持历史 Stage-2/e2e，不能用于
> Stage-1 验收或估时。执行总入口为 [Stage-1 执行计划](../finesplat/STAGE1_EXECUTION_PLAN.md)，
> 含 1-a/b 每 5K、1-c 每 1K 保存与评测、阶段衔接和恢复验收。跨仓源码核验见
> [Stage-1 训练审计](../finesplat/STAGE1_REPRO_AUDIT.md)。最新要求为打通从零训练能力，
> 数据/配置与官方对齐；仅允许因OOM放弃24v和/或32v桶，差异单列。

FineSplat 的算法代码在 `../finesplat/`（复现与自检脚本 18~23 号），本目录只放蓝区薄壳。
数据路线已定案（2026-12-01，Range 拉官方 `HwasikJeong/FineSplat_Datasets` dl3dv_480 tar
头部对拍）：**直接用 6.6 下好的 DL3DV-ALL-480P 原始 zip**，不下官方 805GB 处理包——
`images_8/*.png` 逐字节 md5 一致；`w2c = inv(A4 @ transform_matrix @ diag(1,-1,-1))`、
内参整除 8，转换脚本 `finesplat/23_prepare_dl3dv.py --verify` 用 fixture 钉死（0 误差）。
原始 11 卷已下载；旧转换脚本默认仅选 1K/4K/8K 三卷共 3037 zip。
下面是 **三卷子集** 的转换口径，非官方全量（官方清单 10350 场景）：
3037 → 83 个官方清单外空壳/坏 zip 转不出（见下「要点」）→ 成功 2954 →
**38 个是官方 test 集场景**（38/38 命中 `test_scenes.txt`，混入训练会污染评测，已从
`train_scenes.txt` 剔除）→ 再剔 1 个 19 帧的 `186b5645…`（**复现阶段保桶剔场景**，保证
`[6,12,24,32]` 与官方逐键一致）→ **最终 2915 场景**（2916 train∩zip 全成功、du ≈ 212G）。
上述保四桶为早期 Stage-2 决策；Stage-1 允许因OOM放弃24v和/或32v桶，保留桶须按官方配置实测。
三卷子集约为官方清单的 28.2%，不能以此承诺官方全量训练效果。

### 完整操作顺序（登录节点 tmux 里，首次全套约 1~2 h）

```bash
# 0) 本机 push 后，服务器拉代码
cd /data/00950754/code/media_code && git pull
cd canada_h100 && chmod +x *.sh *.py

# 1) 建环境（~15-30 分钟；python3.11 + torch 2.8.0+cu126 + nvcc12.6 + gsplat）
bash 16_setup_finesplat_env.sh
source /data/00950754/envs/activate_finesplat.sh

# 2) 训练资源（train/stage1_224res.pt 6.15GB + stage2 + VGG .mat 535MB；迪拜直连 ~4 分钟）
cd ../finesplat && bash 18_prepare_train_assets.sh

# 3) DL3DV 数据转换（已完成，产物 212G 落 /data/sata/00950754/dl3dv/dl3dv_480_fs）
python 23_prepare_dl3dv.py --verify              # 必须打印「✅ verify 通过」
#    ⚠️ _verify/ 有残留会走断点续跑直接 skip、不打对拍数值 —— 重跑前先 rm -rf <out>/_verify
#    ⚠️ 必须用 conda env 的 python（系统 python3 无 numpy）
#    全量转换（已跑完，2026-12-01）：python 23_prepare_dl3dv.py --workers 8
#    断点续跑，Ctrl-C 后重跑同一条即可
#    对账（实测值，不是估算）：du -sh ... ≈ 212G（不是 320G）；
#      train/ 目录 2954 个，train_scenes.txt 2915 行（去重 2915，最短 70 帧，四桶全可用）；
#      2916 = 3037 − 83（失败全在官方清单外）；38 test 已剔；累计 1,015,380 帧；
#      11 分卷 10581 zip 全部 size 与 _manifest.json 逐条相等、0 个 .part
#    盘上结构与 json 字段说明见 finesplat/TRAINING_REVIEW.md §1.6

# 4) 冒烟（2 卡 / 2h / SMOKE 单桶 bs1 / ~500 步，验 DDP + sampler + ckpt 落点；
#    2h 里含 gsplat 首编 ~15 分钟，见坑表末条）
cd ../canada_h100
./17_finesplat_train.sh smoke
./17_finesplat_train.sh tail                     # 跟日志（日志在 /data/00950754/logs/fs_*_*.out）
#    ⚠️ smoke 是强制降级配置（FS_SMOKE=1 → 单桶 6v / bs1 / 不写 ckpt），
#    它的 s/step 只能验链路通，**不能折算正式桶墙钟**（见下）

# 5) 测正式桶步速（估耗时用，跑 300 步就停，非正式训练）
FS_STEPS=300 ./17_finesplat_train.sh start stage2 1h 4   # 官方 stage2 口径：4 卡 + bs[4,2,1,1] 四桶混采
./17_finesplat_train.sh tail
#    日志按桶分段取均值（6v/12v/24v/32v 步速不同，log_every=1），
#    再按桶采样占比折算 20K 步墙钟 → 回填 finesplat/TRAINING_REVIEW.md §4【待实测】
#    到点没停就 ./17_finesplat_train.sh stop

# 6) 正式训练（8 卡；ckpt 默认落 /data/sata/00950754/finesplat/analysis/train/<run>/）
./17_finesplat_train.sh start stage2             # Stage-2 精修段，20000 步
./17_finesplat_train.sh start e2e                # 端到端热启动，10000 步（80G 显存宽裕）
./17_finesplat_train.sh ls | stop | stat         # 队列 / 停止 / 汇总
```

### 要点与坑

- **SBATCH 顺序已修复**（2026-12-01）：job 文件曾将 `set -eo pipefail` 放在 `#SBATCH` 前，
  Slurm 遇首条 shell 命令就停止读取后续指令，故分区/CPU/内存/日志参数失效。
  这符合 [Slurm 标准规则](https://slurm.schedmd.com/sbatch.html#SECTION_DESCRIPTION)，
  不是已证实的集群策略变化。现已将指令移到 shell 命令前，入口显式参数保留。
  `10_sa_train_job.bash` 指令本就在最前，无需因本问题修改 SA 入口。
  分区是每用户隐藏分区 `h100a011_u_00950754`
  的父分区，`squeue` 看不到自己作业要 `squeue -a`（历史坑，见 11-13 日志）。
- **数据落点三处要对齐**（已内置，改路径需同步改）：`23_prepare_dl3dv.py` 默认
  `--out /data/sata/00950754/dl3dv/dl3dv_480_fs` = `17_finesplat_job.bash` 的
  `FINESPLAT_TRAIN_DATA` = `17_finesplat_train.sh` 前置检查的 scene_list 路径。
  不一致时 22_train.sh 会静默退回本机自有数据 `$HOME/datasets/finesplat_human_tr`。
- **ckpt 必须重定向 sata**：`/data` 只剩 ~722G，e2e 全量 ckpt 22.5GB/次。薄壳靠
  `TRAIN_EXPERIMENTS` → 配置 `train.out_dir`（官方 `eval_paths.py:85` 原生支持）。
- **登录节点禁重 CPU**：全量转换放 tmux、workers 别超 8~12；大任务优先 sbatch。
- DL3DV 场景 384 帧 → 官方全集桶 `[6,12,24,32]` 可用（自有 32 帧数据只有 `[2,6,12,24]`，
  别拿本机冒烟结论套服务器配置）；`20_selftest_train.py` 在 DRY 阶段自动按最短场景裁桶。
  实测不必盲信 384：2915 场景里 **最短 70 帧、最长 450 帧、p50 = 343**，四桶都能撑住；
  被剔除的 `186b5645…` 只有 19 帧。
- **DL3DV 数据完整性 = size 级全绿，但无 sha256**（2026-12-01 实测）：11 分卷 10581 zip，
  盘上字节数与 `_manifest.json` **逐条相等 10581/10581**、0 个 `.part`、11 分卷各抽 1 例
  `zipfile.testzip()` 全 OK。**manifest 里没有 sha256 字段**，所以只能说"size + zip CRC 级完整"。
- **转换 fail 不等于下载缺**：3037 个三卷 zip 有 83 个转不出来（0 张 png，或只有 1 个
  `transforms.json`），逐条查 size 与 manifest **完全一致** → 上游 HF 原样如此，不是截断。
  这 83 个全部落在"3037 − 官方 10350 清单 = 121 个"里（官方清单本来就是筛过的）；
  `23_prepare_dl3dv.py` 会打印具体失败原因（`no transforms.json` / `N png missing`）。
- 环境版本口径与 WSL 对齐：python 3.11 / torch 2.8.0（服务器 cu126 vs WSL cu128，
  nvcc 同档 12.6）；gsplat 1.5.3 缺 API 时 16 号自动改装 QitaoZhao fork；
  glm 头复用 SA 的 `repos/glm_src`。
- e2e 冒烟在 3090 上显存顶满（~130 s/step），H100 80G 正常——e2e 只在服务器测。
- **gsplat 首跑必 JIT，多 rank 并发会互删 build 目录**（2026-12-01 冒烟 201392679 实测）：
  gsplat 1.5.3 wheel **不带预编译 .so**（`site-packages/gsplat/cuda/build` 不存在），第一次
  光栅化才 lazy JIT。torchrun 多 rank 同时进 cpp_extension 编译路径，互相删/重建同一个
  build 目录 → 编译中的 rank 报 `sh: 0: getcwd() failed` + `nvcc fatal: Could not open
  output file ProjectionEWA3DGSPacked.cuda.o.d`（挂在训练第一个 step，~1 分钟）。
  排障特征：`stat repos/FineSplat` 时间不变（**不是** 16 号把仓重建了）、`squeue` 无并发作业、
  `cuda/build` 不存在。修法已内置：17 号 job 壳在 torchrun 前先单进程
  `from gsplat.cuda._backend import _C` 把扩展编出来落缓存（首编 5~15 分钟），后续 rank 全命中缓存；
  同时 smoke 补上了与 start 同款的 fs_* 并发守卫，冒烟 WALL 放宽到 2h。
- wandb：`build_train_config.py` 在无 `src/configs/api_keys.yaml` 时整段去掉 train.wandb
  （`init_wandb` 见 conf 无 project 即跳过），指标走 stdout 日志；要传曲线就放 api_keys.yaml
  或显式 `WANDB=auto` 之外再配 key，强制关用 `WANDB=off`。
- **顺序闸门（2026-12-01 定，详见 `../finesplat/TRAINING_REVIEW.md` §6）**：DL3DV 复现 =
  本仓两段重训（stage2 20K @4 卡 → e2e 10K @8 卡）。每次 22_train.sh 内部自动过
  「build_train_config 硬断言 + 20 号七段自检」＝ **S3 配置对齐**（架构键零改动才有此断言通过）；
  训练后 loss 轨迹 / 留出 PSNR 再与官方 `train/stage2_224res.pt` 对拍 ＝ **S6 收敛对齐**。
  **复现报告过 GATE 才开 UE 增训**（G0 基线表 → G1；`PHASE=s1_adapt` 届时再写）；
  任何一关不过先停下来定位，不带病进 UE。



**服务器在迪拜。** 国内镜像反而慢（清华 12 s 超时），用官方源：

```bash
pip install -i https://pypi.org/simple <pkg>
pip install --index-url https://download.pytorch.org/whl/cu126 torch
```

HF 直连可用（0.069 s），**不需要镜像**。GitHub 直连 0.034 s。

HF **下载**实测（2026-11-30）：单流 29.9 MB/s、4 并发合计 ~120 MB/s；`hf-mirror.com` 26.6 MB/s 单流，  
跟直连一个水平但没有任何优势，直接下官方源即可。

## 6.8 E8：768² / p8 / gpp16，E3 C80K 续训 120K（DL3DV-2K）—— 60–64 号

方案：[`finesplat/ABLATION_768_P8_GPP16.md`](../finesplat/ABLATION_768_P8_GPP16.md)。与黄区 E6/E7 同一条链
（2Xplat + 补丁 + `finesplat/13_exp448_train.py`），只是换成 Slurm 提交。分工按 AGENTS.md：
训练主体 / yaml 生成 / 门在 `finesplat/`，本目录只放提交薄壳。

### 起训前三样东西必须先在 H100 上就位

| 东西 | 落点 | 怎么来 | 核验 |
|---|---|---|---|
| **E3 C80K 权重**（含 `ema` 键） | `/data/sata/00950754/model/exp448/e3_c80k/ckpt_0000000000080000.pt` | 本机 `D:\dataset\测试数据\前馈重建训练结果\B003-ABLATION_448_P8_GPP64_e3\` 用 **13 号 `--sha256`** 传上去（4.66 GiB，约 1–1.5 h）。**不用同事在 H100 训的 448 版本** | 13 号两端 sha256 对拍；61 号门 1：10b 转成 gpp16 起点 + 01i 同形状加载核验 |
| **2Xplat 仓 + 全部补丁** | `/data/00950754/repos/2Xplat_e8`（**干净 worktree @ 40e7a22**，2026-12-20 已建） | 共享仓 `/data/00950754/repos/2Xplat` 带 1-c 时代的 4 处改动，exp448 的 stop / resume / nan_guard 补丁在它上面 `git apply --check` **失败**（锚点对不上 train.py）；8 个补丁在干净 40e7a22 上已实测按序全部可打、标记齐全、py_compile 通过。60 号默认指向 worktree，只需跑一次把补丁打上 | 60 号输出「已打 2xplat_*.patch」×8；复跑应显示「已打过 n/n」 |
| **DL3DV-2K 训练清单（预缩 768²）** | `/data/sata/00950754/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k.txt`（每行一个 `opencv_cameras.json` 绝对路径） | 23b `--2k --preresize 768`（训练 env 的 python），见下 | 61 号门 3：json `preresize=768`、h/w=768；可选 23d 与原生逐位对拍 |
| **DL3DV-2K 测试清单（原生）** | `/data/sata/00950754/dl3dv/dl3dv_2k_fs/dl3dv_test_2k.txt` | 23b `--2k --subset test`，**保持原生 1920×1080**（A'=E3@448 要从原生缩放评测） | 同上 |

```bash
# ── 2K 数据（10.3 TiB zip 落 SATA；下载见 6.6 的 14 号；转换 = 23b --2k）──
#    2K 实测：zip 内 images_2/、PNG 1920×1080、transforms 声明 3840×2160 → scale=2.0；场景 ID 与 960P 完全一致
#    🔴 train 用 --preresize 768：转换时直接按训练 loader 的同款函数缩放+中心裁成 768²，
#       写盘量 1/4（10 TB → 2.4 TB）、训练期解码开销 1/4；与 loader 现场缩放逐位等价（23d 对拍，61 号门可自动跑）
#       ⚠️ 必须用训练 env 的 python（twoxplat，PIL 10.0.1）跑，否则 PIL 版本不同就不再逐位等价
#    🔴 test 保持原生 1920×1080：A'=E3@448 要从原生图缩放评测，和 E3 口径一致
#    ⚠️ 下载没完也能转：23 号只认已改名的 *.zip，.part 自动忽略；下载完再跑一遍补齐（已完成场景自动 skip）
#    ⚠️ 2026-12-20 实测修正：昨天「w16 12.5 场景/min」是**页缓存假值**（计时用的 zip 刚下完还在内存里）。
#       冷数据实测：w4 4.6、w8/w16 ≈ 5 场景/min，worker CPU 仅 20%——瓶颈是 HDD 多路并发读
#       （read_ahead_kb=128，8 路交错顺序流互相寻道，总带宽 ~80 MB/s），与 worker 数无关，改 readahead 需 root。
#       SSD 中转（单流拷到 /data 再转）在主作业并行时也失效（拷贝 <70 MB/s）。→ 接受 ~5 场景/min，
#       全量 10347 ≈ 35 h；--workers 8 即可（留 CPU），不要再用 w32。
cd /data/00950754/code/media_code/finesplat
PY2X=/data/00950754/envs/twoxplat/bin/python   # 预缩用（训练 env）
PYGEN=/data/00950754/envs/mvp/bin/python       # 原生 test 用（系统 python3 没有 numpy）
TEST_IDS=/data/00950754/repos/FineSplat/src/data/DL3DV/test_scenes.txt
TRAIN_IDS=/data/sata/00950754/dl3dv/dl3dv_960_fs/train_scenes.txt     # 10347 = E3 的训练集合

# 1) test 140 场景，原生（约 1 小时）
$PYGEN 23b_prepare_dl3dv_960.py --2k --subset test --scenes-file $TEST_IDS --workers 2
# 2) train 预缩 768，全量（w8；中断/下载未完时重跑同一条补齐，已完成的自动 skip）
$PY2X 23b_prepare_dl3dv_960.py --2k --subset train --preresize 768 --scenes-file $TRAIN_IDS --workers 8
head -1 $TRAIN_IDS > /tmp/e8_s1.txt                  # ⚠️ --scenes-file 要真实文件，进程替换 <(...) 传不到子进程
# 3) 预缩 vs 原生逐位对拍（把 1 个 train 场景按原生也转一份到临时目录，再对拍）
$PYGEN 23b_prepare_dl3dv_960.py --2k --subset train --scenes-file /tmp/e8_s1.txt \
    --out /data/sata/00950754/dl3dv/_native_probe --workers 1
$PY2X 23d_check_preresize_parity.py --loader-repo /data/00950754/repos/2Xplat \
    --native-root /data/sata/00950754/dl3dv/_native_probe/train \
    --pre-root /data/sata/00950754/dl3dv/dl3dv_2k_fs_768/train --scene $(head -1 $TRAIN_IDS)
# 4) 生成 json 路径清单（只收 json 真实存在的场景；不要用 sed 拼——路径里的 / 和 # 会把表达式搞坏）
FS2K=/data/sata/00950754/dl3dv/dl3dv_2k_fs; FS768=/data/sata/00950754/dl3dv/dl3dv_2k_fs_768
: > $FS768/dl3dv_train_2k.txt; while read s; do [ -f "$FS768/train/$s/opencv_cameras.json" ] && echo "$FS768/train/$s/opencv_cameras.json" >> $FS768/dl3dv_train_2k.txt; done < $TRAIN_IDS
: > $FS2K/dl3dv_test_2k.txt;    while read s; do [ -f "$FS2K/test/$s/opencv_cameras.json" ]    && echo "$FS2K/test/$s/opencv_cameras.json"    >> $FS2K/dl3dv_test_2k.txt; done < $TEST_IDS
# 输出（2026-12-22 实测）：train 10340 行（10347 − 7 个官方 2K 坏包）、test 134 行（140 − 6 个坏包）
#   坏包 = HF 清单里大小就是 148 B～462 MB 的残件（正常约 1 GB），重下无用；960P 包里同名场景正常。
#   train 少 7 个（0.07%）按方案 §4.2「缺的列出来，不用别的补」接受；test 清单给 70 号时按需再裁到 20 个。
```

### 执行顺序（登录节点）

> ℹ️ **本节点 Slurm 常常不可用**（`sbatch` 报 `DNS SRV lookup failed / Could not establish a configuration source`），
> SplatAnything 就是在节点上 nohup 直跑的。E8 同理：把下文的 `sbatch --export=ALL[,VAR=…] canada_h100/6X_….bash`
> 换成 `VAR=… bash canada_h100/65_e8_direct.sh gate|smoke|formal`，脚本本体不变（65 号只是 nohup 包装，
> 日志落 `$E8_BASE/logs/direct_<stage>_*.log`；63 号直跑模式下超时/中断用 nohup 自动续跑）。

```bash
cd /data/00950754/code/media_code && git pull --ff-only
export E8_E3_CKPT=/data/sata/00950754/model/exp448/e3_c80k/ckpt_0000000000080000.pt
export E8_DATA_LIST=/data/sata/00950754/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k.txt
export E8_TEST_LIST=/data/sata/00950754/dl3dv/dl3dv_2k_fs/dl3dv_test_2k.txt

# ⓪ 传 E3 权重（在本机 WSL 跑，不在 H100 上；断线重跑同一条即续传，--sha256 传完两端全量对拍）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/13_rsync_dataset.sh --dry-run \
    --src "/mnt/d/dataset/测试数据/前馈重建训练结果/B003-ABLATION_448_P8_GPP64_e3/" \
    --dest /data/sata/00950754/model/exp448/e3_c80k/ --no-compress --sha256     # 先看清单
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/13_rsync_dataset.sh \
    --src "/mnt/d/dataset/测试数据/前馈重建训练结果/B003-ABLATION_448_P8_GPP64_e3/" \
    --dest /data/sata/00950754/model/exp448/e3_c80k/ --no-compress --sha256     # 正式传，约 1–1.5 h

# ① 准备（不占 GPU）：补丁幂等复核 + VGG19 归位 + env import 自检
#    ⚠️ 首次会把 8 个补丁全部打上（不是「已打过」）；复跑应全部显示「已打过 n/n」
🔧bash canada_h100/60_e8_prepare.sh
# 贴回：8 个「已打」、VGG19 534904783 字节、import 全 ✅
# ✅ 2026-12-20 10:02 已在 /data/00950754/repos/2Xplat_e8 上完成：8 个补丁全部打上，复跑全部「已打过 n/n」

# ② 四道门（CPU 作业，~10 分钟）：10b 把 E3 头 1472 行均值池化成 gpp16 的 368 行 → 01i 真构造模型核加载
#    / 01g 断言 / 2K 清单 / 权重指纹。产物：/data/sata/00950754/stage1_e8/init/e3c80k_gpp16.pt（62/63 号的起点）
🔍sbatch --export=ALL canada_h100/61_e8_gate_job.bash
# 日志：/data/sata/00950754/stage1_e8/logs/gate_<jobid>.out
# 必须看到：10b 的 Converted pretrained ... 64 -> 16、01i「模型头 (368, 1024) 与起点逐位相同」、opacity_bias=4.0、E8_GATE_DONE
# ✅ 2026-12-20 已在登录节点手动预跑过这一段（占位清单）：10b 产出 init/e3c80k_gpp16.pt（1.53 GB，
#    head sha256[:16]=236175e7bb5bb821）、01g 62/62、01i 通过。61 号会复用该起点文件，只重跑门 2–4。
# ✅ 2026-12-20 10:08 直跑 61 号（临时清单 1037 个已预缩场景）：四道门全过，E8_GATE_DONE。
# 可选：E8_NATIVE_ROOT=/data/sata/00950754/dl3dv/_native_probe/train E8_PRE_ROOT=/data/sata/00950754/dl3dv/dl3dv_2k_fs_768/train → 门 3 加跑 23d 逐位对拍

# ③ 冒烟 200 步（8 卡，≤2h）：测显存峰值与 s/step；不产出权重
🚀sbatch --export=ALL,E8_SMOKE_BATCH=1 canada_h100/62_e8_smoke_job.bash
# 产出：/data/sata/00950754/stage1_e8/smoke_b1_<jobid>/run_status_smoke.txt（status=ok 才能提 ④）
# ⚠️ 有效 batch = 8 卡 × 1 = 8，与 E3（4 卡 × 2）对齐。不要为了用满 80GB 把 batch 拉到 2

# ④ 正式 120K（8 卡，96h 一段；到点自动以 RESUME=1 续提，直到跑满）
🏋️sbatch --export=ALL canada_h100/63_e8_formal_job.bash
# 产物：/data/sata/00950754/stage1_e8/formal_8gpu_b1/ckpt_formal/ckpt_%016d.pt（每 2000 步，约 60 档 × ~5 GB）
# 看进度：tail -f /data/sata/00950754/stage1_e8/formal_8gpu_b1/formal_*.log；squeue -u $USER
# 断了手动续：sbatch --export=ALL,E8_RESUME=1 canada_h100/63_e8_formal_job.bash
# tb 曲线：twoxplat env 已装 tensorboard 2.22（2026-12-20）；节点上已常驻一个实例（见下方「本机看曲线」）

# ⑤ 评测（1 卡）：A' = E3 C80K@448，C' = E8 某档@768；先 E8_LIMIT=3 小试
🔍E8_EVAL_CKPT=/data/sata/00950754/stage1_e8/formal_8gpu_b1/ckpt_formal/ckpt_0000000000010000.pt \
sbatch --export=ALL,E8_LIMIT=3 canada_h100/64_e8_eval_job.bash
# 输出：/data/sata/00950754/stage1_e8/eval/A_e3c80k_448.json、C_10000_768.json（self + heldout）
```

### 中途取 ckpt 回本机评测（70 号导出 + 65 号下载）

```bash
# 节点上：只留 EMA 的评测版（4.98 GB → 1.43 GB，逐字节等价；不能续训）
EXPORT_STEPS=40000 bash canada_h100/70_export_eval_ckpt.sh
# 输出：/data/sata/00950754/stage1_e8/formal_8gpu_b1/ckpt_eval/ckpt_0000000000040000.pt + sha256_40000.txt
```
```powershell
# 本机 WSL：分块下载（脚本末尾会打印同款命令），下完用 certutil -hashfile 核对 sha256
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/65_pull_ckpt.sh `
  /data/sata/00950754/stage1_e8/formal_8gpu_b1/ckpt_eval/ckpt_0000000000040000.pt `
  ckpt_0000000000040000_ema.pt 2097152 48 "/mnt/d/dataset/测试数据/前馈重建训练结果/B005-ABLATION_768_P8_GPP16_E8-1-A2_40k"
```

### 本机看 loss 曲线（端口转发）

节点上 tensorboard 已作为常驻进程跑着（`--logdir /data/sata/00950754/stage1_e8 --host 127.0.0.1 --port 6006`，
每 30 s 重扫，起训练后自动出现 `formal_8gpu_b1/tb` 的曲线；日志 `$E8_BASE/logs/tensorboard.log`）。
它只监听节点本机，本机要看就用 ssh 把 6006 映射过来（PowerShell，窗口保持开着）：

```powershell
ssh -N -L 6006:localhost:6006 加研H100服务器
# 另开窗口/浏览器：http://localhost:6006
```

若节点上没在跑（重启后），在节点上重新拉起：
`nohup /data/00950754/envs/twoxplat/bin/tensorboard serve --logdir /data/sata/00950754/stage1_e8 --host 127.0.0.1 --port 6006 --reload_interval 30 > /data/sata/00950754/stage1_e8/logs/tensorboard.log 2>&1 &`
（tensorboard 2.22 的 CLI 是 `tensorboard serve --host …`，老写法 `--bind` 会报错。）

### 要点与坑

- 🔴 **`opacity_bias` 必须 +4.0**（E3 训练值，续训谱系不改）。61/62/63 号都带 `--expect-opacity-bias 4.0`，
  yaml 被改成 -2 会直接拒跑。-2.0 只属于从零训练。`scale_bias` 同理锁 -5.5137（stride 2 的几何值）。
- 🔴 **起点必须先经 10b 转换**：2Xplat 打了 `exp448-loadckpt` 补丁后没有任何路径会做 64→16 转换，
  直接把 E3 原文件填进 `mvp_weights_path` 会在构造期 shape 不匹配崩掉。62/63 号见到 `[exp448-loadckpt] head`
  打印会直接判失败。
- 🔴 **跨分辨率不能直接比 PSNR**：64 号产出的 A'@448 与 C'@768 不可相减。方案 §6.2 的口径①②需要 94 号
  跨分辨率配对脚本（**未编写**），在那之前 G2/G3 的口径①判定做不了。
- ⚠️ 63 号的 `sbatch` 会快照脚本本体，运行期间改 `.bash` 不影响在跑作业；但 `finesplat/13_exp448_train.py`
  与 yaml 是运行时读取的，训练期间**不要改** `finesplat/` 里的训练入口。
- ⚠️ **不要把 `E8_REPO_2X` 指回共享仓 `/data/00950754/repos/2Xplat`**：它有 1-c 时代的改动，exp448 补丁打不上。
  E8 用干净 worktree `/data/00950754/repos/2Xplat_e8`（`git -C /data/00950754/repos/2Xplat worktree add --detach ../2Xplat_e8 40e7a22` 建的）。
- ⚠️ **2K train 预缩实测进度（2026-12-20 09:52）**：06:41 启动的 w16 转换已到 1002/8955，约 5.3 场景/min
  （与 SplatAnything 训练抢盘，低于无争抢时的 12.5/min）→ 全量约 28 h；且 **9K 分卷目录尚不存在**，
  `train_scenes.txt` 10347 个里只有 8955 个在转；失败率约 2%（19/950）。下载完成后**重跑同一条 23b 命令**：
  已完成场景自动 skip，补齐 9K 与失败场景（7344b3d 已修掉多余 PNG 的 KeyError）。
- ⚠️ **GPU 占用**：SplatAnything 8 卡训练在跑，2026-12-20 09:52 时 226.6K/250K 步，约 7.7 h 后结束；
  62/63 号要 8 卡，须等它结束。
- ℹ️ train 集已预缩到 768²（§6.8 数据步骤 2），训练期解码开销与 960P 同量级，`num_workers 4` 维持 E3 配方；
  冒烟仍看 GPU 利用率。<80% 再考虑提 workers（回填方案 §4.3）。
- ⚠️ 所有脚本默认路径可被 `E8_REPO_2X / E8_PY / E8_BASE / E8_CFG_SRC` 覆盖；路径写法与黄区不同（Slurm +
  `/data/sata/00950754/stage1_e8`），**不要**把黄区 14/15 号拷过来改路径。

## 6.9 E6-2：分两段深度监督（448² / p8 / gpp64）—— 70–73 号

方案：`finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md`（v3）。A 段 60K 多源深度学几何 →
B 段 60K 产品域学外观 + 30% 深度样本（UE 15% + 锚 15%）。与黄区 E6-1 的区别：**在蓝区 H100 跑**，薄壳全部在本目录，
不要把 `yellow_hisi_b200/14/15` 号拷过来改路径。

| 复用 | 说明 |
|---|---|
| 2Xplat 仓 | `/data/00950754/repos/2Xplat_e8`（60 号已把 8 个补丁全打上，**含 E6 深度监督两个**；gpp 由 yaml 决定，448/gpp64 与 768/gpp16 共用代码）。E8 作业在跑时不要改这个仓 |
| 训练入口 | `finesplat/13_exp448_train.py` + `13b_build_run_yaml.py`（本次给 13b 加了 `--train-steps` / `--depth-w` 两个可选覆写，默认空 = 行为不变） |
| 深度模型 | `HISI_B200_ENTRY=depth` → 12d 注册 `DepthSupervisedTwoExpert`（变量名沿用黄区） |
| 配置源 | `finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml`（data.depth_mode=on、单侧腐蚀 1 px、max_dist 500、scale_bias −6.9） |

### 执行顺序

```bash
# 公共变量（每条 sbatch 都要 --export=ALL 带上）
export E6_2_E3_CKPT=/data/sata/00950754/model/exp448/e3_c80k/<E3 C80K 文件>   # 先 ls 确认文件名
export E6_2_DATA_LIST_A=</A 段清单（92 号多份合并）>
export E6_2_DATA_LIST_B=</B 段清单>

# ① 准备 + 门（登录节点，CPU）：复用 60 号补丁/VGG/env，核对深度补丁标记，
#    为 A/B 各生成门用 yaml 并跑 01g（含清单 depth_path 抽查）
bash canada_h100/70_e6_2_prepare.sh

# ② A 段冒烟（8 卡，200 步）：12d 自检硬门、s/step、显存、深度/RGB 梯度比（w=1 口径，E6-1 为 1e-4～4e-4）
sbatch --export=ALL,E6_2_STAGE=A canada_h100/71_e6_2_smoke_job.bash
# 产出：/data/sata/00950754/stage1_e6_2/smoke_A_b1_<jobid>/run_status_smoke.txt（status=ok）

# ③ A 段正式（8 卡，60K = horizon，每 2000 步一档；到时限自动 RESUME 续提）
sbatch --export=ALL,E6_2_STAGE=A canada_h100/72_e6_2_formal_job.bash
# 产物：/data/sata/00950754/stage1_e6_2/formal_A_8gpu_b1/ckpt_formal/ckpt_%016d.pt

# ④ 闸门 1（1 卡）：A 段 ckpt 的 71 号 dist 直方图，对照 E3 C80K（ref 目录放 E3 单档）
E6_2_REF_CKPT_DIR=/data/sata/00950754/model/exp448/e3_c80k \
sbatch --export=ALL,E6_2_STAGE=A,E6_2_CKPTS=40000,60000 canada_h100/73_e6_2_monitor_job.bash
# 判读：输入 dist 分布应明显离开 E3 的坍缩分布；另在 Hypersim test 上跑 23 号几何（test 集就位后）

# ⑤ B 段：冒烟（默认起点 = A 段 60K ckpt）→ 正式
sbatch --export=ALL,E6_2_STAGE=B canada_h100/71_e6_2_smoke_job.bash
sbatch --export=ALL,E6_2_STAGE=B canada_h100/72_e6_2_formal_job.bash

# ⑥ 闸门 2：B 段每出一档就跑一次 73 号（B20/40/60K），分布不得向 E3 坍缩分布退
sbatch --export=ALL,E6_2_STAGE=B,E6_2_CKPTS=20000,40000,60000 canada_h100/73_e6_2_monitor_job.bash
```

### 要点与坑

**分轮**（2026-12-23）：四源先行版 **r0** 用 `E6_2_BASE=/data/sata/00950754/stage1_e6_2_r0` 隔离整轮产物
（A1 = `E6_2_STAGE=A`，A2 = `A2`），六源版 **E6-2-A3** 用默认目录 + `E6_2_STAGE=A3`（设置同 A，OUT_DIR `formal_A3_*`，
B 段 `E6_2_B_FROM=A3`）。r0 的 B 段没有 UE，只作管线验证，不作产品判据。

**r0 的实际规格（2026-12-23 峰哥定）**：先跑 **A2（depth-only）**，从 **E8-1-A1**（768²/p8/gpp16，
`stage1_768b_p8g16_step_0050000.pt`）续训 60K，四源清单（DL3DV 用 `dl3dv_2k_fs_768`）。与默认脚本的差异全靠环境变量：

```bash
export E6_2_BASE=/data/sata/00950754/stage1_e6_2_r0
export E6_2_CFG_SRC=$MC/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml   # E8 配置 + 深度三键
export E6_2_E3_CKPT=<E8-1-A1 的 stage1_768b_p8g16_step_0050000.pt 在 H100 的路径>   # 变量名沿用，含义是「起点 ckpt」
# bias 断言与起点谱系一致（E8-1-A1 = 12-19 黄区起训：scale −6.9 / opacity −2.0，yaml 已按此定稿）
export E6_2_EXPECT_OPACITY_BIAS=-2.0
export E6_2_EXPECT_SCALE_BIAS=-6.9
export E6_2_RES=768                                                                  # 73 号诊断分辨率
# 之后：70 号 → 71 号 E6_2_STAGE=A2 → 72 号 E6_2_STAGE=A2 → 73 号 E6_2_STAGE=A2
```

12d 已做成 stride 感知（gpp16 下 GT 按 2×2 cell 中心降采样），自检含该用例；768² 下 `DEPTH_W` 的梯度比
由 71 号冒烟重新打印，正式值按 §1.8 的口径确认。

**数据转换期间就能做的事**（按顺序，都不依赖完整清单）：

> **G-Objaverse 转换完成后一键开训**（直跑）：`bash canada_h100/76_e6_2_r0_launch.sh`
> （117 号补键 → 92 号出四源 A 清单 → 70 号门 → nohup 启动 72 号 A2 正式 60K；先加 `E6_2_LAUNCH_DRY=1` 可只做前三步）。
> **自动衔接**：77 号在登录节点后台等 G-Objaverse 转换完成（8 份日志 Done + 产物数 = ok+warn + fail=0 三条件），再自动调 76 号；
> 状态看 `/data/sata/00950754/stage1_e6_2_r0/logs/watcher_status.txt`（WAITING → CONVERT_DONE → LAUNCHING → LAUNCHED）。
> ⚠️ 12-23 把 76 / 117 / 77 与新版 72 直接放进了 H100 仓的工作区（未提交），下次 `git pull` 前先 `git checkout -- canada_h100/72_e6_2_formal_job.bash`，否则 pull 会因本地改动拒绝。
> ⚠️ Hypersim 的 `hypersim_fs/lists/all.txt` 合并把分片相对路径拼错（解析到不存在的 `hypersim_fs/jsons/`），
> 76 号改用 4 个 `part*/lists/train.txt`；正式清单不要用 `all.txt`，除非转换侧重写它。

| # | 做什么 | 命令 | 看什么 |
|---|---|---|---|
| 1 | 补丁 / VGG / env 核对（含 random-view） | `bash canada_h100/60_e8_prepare.sh` | 9 个补丁全部「已打过」；缺 random-view 说明仓还没打新补丁 |
| 2 | **开训前自检**（1 卡） | `sbatch --export=ALL[,E6_2_E3_CKPT=<起点 ckpt>] canada_h100/75_e6_2_selfcheck_job.bash` | 12d 自检过；`depth_only=off` 的护栏按预期拒绝；给了起点 ckpt 就有 step-0 的 dist / opacity 基线 json（A2 对照用） |
| 3 | **纯 DL3DV 冒烟**（8 卡，现在就能跑） | `E6_2_DATA_LIST_A=<dl3dv_2k_fs_768 清单> E6_2_DATA_LIST_B=<同> sbatch --export=ALL,E6_2_STAGE=A2 canada_h100/71_e6_2_smoke_job.bash` | 768² 配置 + bias 断言 + 起点 ckpt 载入 + DDP + 显存峰值 + s/step + `depth_only=1`；此时深度路径没有有效像素，只验链路 |
| 4 | **带深度的冒烟**（任一深度源转出 ≥20 个场景后） | 用 92 号把那 ≥20 个 json 拼成小清单，重复第 3 步 | 768² 下的梯度比日志（`ratio=`，w=1 口径）、`depth_mae_m` 是否下降、无 NaN——这才真正走到 stride 2 的深度路径 |
| 5 | **已转场景的契约修补（必须在 70 号之前）** | `python finesplat/117_fix_scene_json_keys.py --root <blendedmvs_fs> --random-view --dry` 看数量，去掉 `--dry` 写入；G-Objaverse 同理不加 `--random-view` | BlendedMVS / G-Objaverse 的全量转换在改键之前启动，落盘 json 是旧键 `scene`（DATASETS §6e）；不补键 70 号会按预期 die，跳过 70 直接训则首样本 KeyError |
| 6 | 逐源尺度验收 | 82 号 `--out <源转换目录>` | d_n 分位、`d_n<1` 占比；G-Objaverse 预期 d_n≈0.45（低斜率区），看它是否属实 |
| 7 | 配置源与起点的 gpp 对拍（自动） | 13b 在生成 yaml 时读起点 ckpt 的解码器行数（= gpp×23）与 yaml 比对，不一致直接拒跑 | 防止漏 export `E6_2_CFG_SRC` 导致「448/gpp64 配置 + 768/gpp16 起点」；分辨率错配仍靠 01g 的 `--expect-res` 与人工核对 CFG_SRC |
| 8 | 盘与配额 | `df -h /data/sata`；有 root 则 `dmesg`/`smartctl` 看 sata 读错误 | ≥ 400 GB 空闲；训练 ckpt 不要落在报错盘上还不知道 |

- 🔴 `E6_2_STAGE=A|A2|A3|B` 必填：决定清单 / lr（A 系 1e-5、B 5e-6）/ warmup（2000 / 1000）/ 起点与 OUT_DIR。
  B 段默认要求 A 段 `run_status_formal.txt` 里 `finished=1`，用中间档要显式 `E6_2_INIT_CKPT`。
- 🔴 深度补丁缺标记时 70/71/72 直接拒跑：`data.depth_mode=on` 在没补丁的仓里会**静默回退 off**，
  训练看似正常但深度 loss 永不生效（E6 §13 2026-12-17 P0）。
- 🔴 `opacity_bias` 锁 4.0、`scale_bias` 锁 −6.9（gpp64 / stride 1 的几何值；E8 的 −5.5137 是 stride 2 的，别混）。
- 🔴 **多实验共用一个 2Xplat 仓的规则（2026-12-22 定）**：flag 放在**配置层**（`data.depth_mode`、`HISI_B200_ENTRY`、
  `class_name`；缺键 / off 时与原版逐键相同），**补丁层不切换**。补丁集是叠加的超集（`2Xplat_e8` 的 8 个同时服务
  E8 与 E6-2）；补丁集要分叉时另开 worktree（`git worktree add --detach ../2Xplat_<名> <commit>`），不在原仓上
  又打又撤。有作业（含等待自动续提的）指向某个 worktree 时，该 worktree 视为只读——续提的新进程会重新 import。
  71/72 号的 `run_status_*.txt` 记 `repo_fp=<HEAD>/<diff sha256 前 16 位>`，同一实验各次运行应一致，变了先查仓。
- ⚠️ 有效 batch = 8 卡 × 1 = 8（E3 为 4 × 2）；不要为用满 80 GB 把 batch 拉到 2。
- ⚠️ 73 号诊断走 KC 前向（`70_eval_abc_dl3dv.build_model` 只注册 KC / cascade），与 E3 当初的诊断口径一致；
  深度子类只改 loss 路径，前向同构。
- ⚠️ 数据清单由 92 号在 H100 上生成（`--part name=list:frac` 多份合并）；深度源清单行需带 `depth_path`，
  Hypersim / WildRGB-D 的转换产物就位前 A 段可用「Hypersim 退路」配比（方案 §1.1）。
- ⚠️ 训练期间不要改 `finesplat/13_exp448_train.py`、`12d` 与 yaml；`.bash` 本体由 sbatch 快照。
- ⚠️ **对照臂 E6-2-A2**（A 段 depth-only）：`E6_2_STAGE=A2`，与 A 同清单 / lr / 起点 / `DEPTH_W`，12d 由
  `HISI_B200_DEPTH_ONLY=1` 把 RGB / perceptual / opacity 正则剔出总损失（仍渲染，保留日志键）。A2 判据通过后才从它起 B 段：
  `E6_2_STAGE=B E6_2_B_FROM=A2`。71 / 72 号在非 A2 分支显式 unset 该变量，`--export=ALL` 不会串到 A / B。

## 八、文件清单

| 文件                     | 用途                                                               |
| ---------------------- | ---------------------------------------------------------------- |
| `00_setup_env.sh`      | 建 conda 环境（可改 `ENV_NAME` / `PY_VER` / `TORCH_VER` 复用）            |
| `activate_env.sh`      | 环境激活脚本（含 gcc 别名、glm、arch 设置）                                     |
| `01_verify_env.py`     | 环境体检：GPU / gsplat JIT / 渲染 / 反传                                  |
| `01_verify_env.sbatch` | 体检的提交脚本                                                          |
| `11_gpu_monitor.py`    | 显卡监控（算力 / 显存 / 温度 / 功耗 / 进程表，远端 pynvml 采样）                       |
| `10_sa_train.py`       | **SplatAnything 全参训练**（8 卡 NCCL 数据并行，25 万步）                      |
| `10_sa_train_job.bash` | 训练的 Slurm 作业脚本（由 `12_sa_train.sh` 提交，torchrun 起 N 进程；旧名 `12_sa_train.sbatch` → `12_sa_train_job.bash`） |
| `12_sa_train.sh`       | 训练的登录节点入口（start / scene / ls / stat / metrics / stop / tail）     |
| `12a_sa_train_noslurm.py` | 无 Slurm 的直接 torchrun 启动器（参数检查、真实 DDP 训练、前台日志、续训） |
| `12a_sa_train_noslurm.sh` | 无 Slurm 入口薄壳；须获节点使用许可，不复制训练逻辑 |
| `13_rsync_dataset.sh`  | **本机→H100 数据集上传**（WSL 里跑，进度条、断点续传、自动重试）                          |
| `14_download_dl3dv.py` | **H100 上直接下 DL3DV-ALL 数据集**（480P/960P/2K/4K，HF gated，断点续传 + 进度条，见 6.6）；`--repo-type model --include <正则>` 可下任意 HF 仓（WildRGB-D、FineSplat_Datasets），见 DATASETS.md |
| `16_setup_finesplat_env.sh` | **FineSplat 建环境**（-p 到 /data/00950754/envs/finesplat，torch cu126 + nvcc 12.6 + gsplat，见 6.7） |
| `17_finesplat_train.sh`  | **FineSplat 训练入口**（smoke / start stage2\|e2e / ls / tail / stop，薄壳调 `../finesplat/22_train.sh`） |
| `17_finesplat_job.bash`  | FineSplat 的 Slurm 作业本体（由 17_finesplat_train.sh 提交，别直接 sbatch）        |
| `60_e8_prepare.sh`     | **E8 登录节点准备**：2Xplat 补丁幂等复核 + VGG19 归位 + env import 自检（见 6.8）        |
| `61_e8_gate_job.bash`  | **E8 四道门**（CPU 作业）：01i 转换核验 / 01g 断言 / 2K 清单 / 权重指纹                  |
| `62_e8_smoke_job.bash` | **E8 冒烟**（8 卡 200 步）：显存峰值 + s/step → `run_status_smoke.txt`                   |
| `63_e8_formal_job.bash`| **E8 正式 120K**（8 卡，96h 一段，自动续提）；收尾 P1/P1b/P3 硬门                        |
| `64_e8_eval_job.bash`  | **E8 评测**（1 卡）：A'=E3@448、C'=E8@768 两份原生 json（跨分辨率配对待 94 号）              |
| `65_e8_direct.sh`      | **Slurm 不可用时的 nohup 直跑包装**：`65_e8_direct.sh gate\|smoke\|formal`，脚本本体不改          |
| `70_export_eval_ckpt.sh` | **导出仅评测 ckpt（只留 EMA）**：`EXPORT_STEPS=… ` 调 `finesplat/77_export_eval_ckpt.py`，附 sha256 与下载命令 |
| `70_e6_2_prepare.sh`   | **E6-2 登录节点准备 + 门**：复用 60 号补丁/VGG/env，核对深度补丁标记，A/B 两段门用 yaml + 01g（见 6.9） |
| `71_e6_2_smoke_job.bash` | **E6-2 冒烟**（8 卡 200 步，`E6_2_STAGE=A\|B`）：12d 自检硬门、s/step、显存、深度/RGB 梯度比 → `run_status_smoke.txt` |
| `72_e6_2_formal_job.bash` | **E6-2 正式 60K / 段**（8 卡，`E6_2_STAGE=A\|B`，自动续提）；收尾 P1/P1b/P3 硬门 |
| `73_e6_2_monitor_job.bash` | **E6-2 几何监控**（1 卡）：71 号 dist 直方图，闸门 1（A vs E3）/ 闸门 2（B 段回塌）共用 |
| `75_e6_2_selfcheck_job.bash` | **E6-2 开训前自检**（1 卡，不依赖训练清单）：60 号补丁核对 → 12d 自检 → A2 护栏（depth_only 关着必须拒绝）→ 可选起点 ckpt 基线诊断 |
| `15_download_bedlam.py` | H100 上直接下 BEDLAM 数据集（同 14 号的断点续传框架）                              |
| `server_precheck.sh`   | 登录节点只读预检（连接 / 配额 / 工具）                                              |
| `STORAGE.md`           | 存储策略详解                                                           |
| `DATASETS.md`          | **数据集清单**：位置 / 格式 / 数量 / 分辨率 / 位姿内参 / 产出脚本 / 待核实项   |
| `67_hypersim_download.sh` | **Hypersim 公开 zip → H100**：并行续传 + python 解压，457 场景 ~1.9 TB（见 DATASETS.md §4） |
| `68_wildrgbd_extract.sh` | **WildRGB-D 分卷 zip 拼接 + python 解压**（节点无 zip/unzip），配合 14 号 `--repo-type model` 下载（见 DATASETS.md §6） |
| `README.md`            | 本文件                                                              |

### 已移除的历史作业脚本（2026-12-21 整理）

原则：本目录只放**现在还会执行**的薄壳；算法逻辑在 `finesplat/`，跑完的一次性作业脚本不堆在这里。
下面这些已从工作区删除，需要时用 `git show 82c1fa4:canada_h100/<文件名>` 取回（提交号取删除前的任一版本）。
历史文档里若写 `canada_h100/<n>_…`，对应下表。

| 编号 | 用途 | 结论 / 替代 |
|---|---|---|
| 18–23 | Stage-1 复现前的步速 / 显存 / 初始化 / 扩卷探针 | `finesplat/STAGE1_REPRO_AUDIT.md` |
| 24（+ `parse_8card_smoke.py` / `stat_8card_times.py`） | 1-a 8 卡冒烟与分桶步速 | `finesplat/TRAINING_REVIEW.md` §4 |
| 25–26 | 960P test 转换 / Stage-1 原生评测旧入口 | `finesplat/23b` + `70_eval_abc_dl3dv.py` |
| 27 | gsplat fork 编译与 GPU 冒烟 | `16_setup_finesplat_env.sh` 已内置 |
| 28–32 | 停步补丁 / 续训等价 / 三阶段链路 / 冻结重建 | `finesplat/STAGE1_EXECUTION_PLAN.md` |
| 33–34 | 2Xplat 8 卡恢复验收 / 确定性探针 | `finesplat/compare_2xplat_8card_resume.py` |
| 35–37 | 1-a 正式 120K / 报表 / 续训 / 原生评测 | 1-a 已完成；`finesplat/stage1_curve.py` |
| 38–39 | 1-b 正式与报表 | 1-b 已完成 |
| 40–41 | 1-c 正式与报表 | 1-c 已完成 |
| 43–46 | 448²/p8 **MVP 路线**（`train_stage3.py`）冒烟 / 正式 / 报表 / 评测 | 路线弃用；E 系列走 `finesplat/13_exp448_train.py` |
| 47 / 51 / 53 | 下载后自动转换守护 / ctx-fit 全量作业 / MVP env 体检 | 23b 手动流程 / `finesplat/50_eval_context_fit.py` / `01_verify_env.py` |
| 65 | E3 权重上传薄壳 | 并入 13 号 `--sha256` |
| `check_test_coverage.bash` / `verify_ema_patch.sh` | 旧测试覆盖 / EMA 补丁标记检查 | 已并入 61 号门 |

仍在目录里、但属于一次性任务的脚本：`52_ue_upload.sh` / `52b_run_upload.sh`（UE 417 组待传，见 `finesplat/ADAPT_UE_PORTRAIT_448.md`）、
`57_finesplat_b001_upload.sh`（B001 权重上传）——任务完成后一并删除。
