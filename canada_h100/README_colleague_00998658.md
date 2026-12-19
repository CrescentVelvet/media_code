# SplatAnything 训练 —— 同事使用说明

> 账号 `00998658` · 2026-12-19 开通权限
> 只读权限由 `00950754` 通过 ACL 授予，**可随时撤销**。
> 配套文档：`HANDOVER_448_P8_GPP64_H100.md`（FineSplat 448/p8/gpp64 Stage-1 交接，与本文无关但同目录）

## 🔴 开工前必读：当前**跑不了训练**

2026-12-19 实测两个阻塞，**都与权限无关**：

| 阻塞 | 状态 | 详见 |
|---|---|---|
| **Slurm 已关闭** | `sinfo` / `squeue` 全部报错，`12_sa_train.sh start` 失效 | §3 |
| **8 张卡全被占满** | 每张 68.5/81.5 GB、利用率 92–99%（`00950754` 的训练已跑 2 天 9 小时） | §3.1 |

**现在能做的**：读代码、改脚本、配环境、看监控（`11_gpu_monitor.py --once` 实测可用）、`--dry-run` 验参数。
**要正式训练**：等 Slurm 恢复 **且** 有空闲卡。

---

## 0. 先跑这三条确认权限通了

```bash
ls -la /data/00950754/handover/                                    # 交接文档 + 监控脚本
ls    /data/00950754/code/media_code/canada_h100/12_sa_train.sh    # 训练入口
ls -la /data/00950754/models/splatanything/                        # 权重（11 GB + 5 GB）
```

`ls /data/00950754/` 现在**可以正常列出**（2026-12-19 已从 `--x` 改为 `r-x`）。
**但列出来不代表能进** —— 下面这些目录**你进不去**（`other::---`，无 ACL）：

```
logs  runs  model  weights  datasets  output  tmp  conda_pkgs  .ssh  .torch_extensions_fs
```

进去会 `Permission denied`，这是**故意的**（别人的实验产物 / 密钥 / 备份）。
你能访问的路径见 §1。

---

## 1. 你的权限范围

| 路径 | 权限 | 说明 |
|---|---|---|
| `/data/00950754/colleague_00998658/` | **rwx** | **你的工作区**，`logs/` `runs/` 已建好 |
| `/data/00950754/handover/` | r-x | 交接文档 + 监控脚本 |
| `/data/00950754/code/media_code/canada_h100/` | r-x | 训练脚本（递归） |
| `/data/00950754/repos/SplatAnything/` | r-x | 官方仓 798 MB（递归，含 382 MB examples） |
| `/data/00950754/repos/glm_src/` | r-x | CPATH 编译头（30 MB） |
| `/data/00950754/models/splatanything/` | r-x | 权重（递归） |
| `/data/00950754/envs/` | r-x | conda env（递归，40359 文件） |
| `/data/00950754/.pip_cache` `.torch_extensions` | **rwx** | 缓存，需要写 |
| `/data/00950754/` 本身 | **r-x** | 可列目录、可穿透；**但未授权的子目录仍进不去** |

**只读区域不要试图写入**（会 Permission denied，且会污染别人的实验产物）。

> ⚠️ 注意 `model`（单数）和 `models`（复数）是**两个不同目录**：
> 训练用的是 **`models/splatanything`**（已授权），`model/`（单数）是旧目录，你进不去。

---

## 2. ⚠️ 开工前必须改两处路径（否则产物写进别人目录）

`12_sa_train.sh` 和 `10_sa_train_job.bash` 里**写死了别人的目录**，且**没有环境变量覆盖通道**。
复制一份到你的工作区再改：

```bash
cp /data/00950754/code/media_code/canada_h100/{12_sa_train.sh,10_sa_train_job.bash,10_sa_train.py,12a_sa_train_noslurm.sh,11_gpu_monitor.py} \
   /data/00950754/colleague_00998658/
cd /data/00950754/colleague_00998658/

# ① 12_sa_train.sh:18-19 —— 日志与运行目录
#    LOGD=/data/00950754/logs
#    RUNS=/data/00950754/runs/sa_train
sed -i 's#^LOGD=.*#LOGD=/data/00950754/colleague_00998658/logs#' 12_sa_train.sh
sed -i 's#^RUNS=.*#RUNS=/data/00950754/colleague_00998658/runs#' 12_sa_train.sh

# ② 10_sa_train_job.bash:8 —— sbatch 输出（Slurm 在提交者身份下写）
#    #SBATCH -o /data/00950754/logs/sa_train_%j.out
#    ⚠️ 行首是 #，sed 用 | 作分隔符（用 # 会报 "unknown option to `s'"）
sed -i 's|^#SBATCH -o /data/00950754/logs/|#SBATCH -o /data/00950754/colleague_00998658/logs/|' 10_sa_train_job.bash
```

改完核对（**必须确认没有残留**）：
```bash
grep -n "00950754/logs\|00950754/runs" 12_sa_train.sh 10_sa_train_job.bash
# 期望：只剩 colleague_00998658 的路径
```

> 💡 `SA_RUNDIR` **有**环境变量通道（`10_sa_train_job.bash:38`），但 `LOGD` 和
> `#SBATCH -o` **没有** —— 这两处只能改源码。

---

## 3. 🔴 Slurm 已关闭 —— 当前**无法提交训练作业**

**管理员已关闭 Slurm**（2026-12-19 确认）。`12_sa_train.sh:31 slurm_ok()` 用 `timeout 15 sinfo` 探测，
实测报错：

```
sinfo: error: resolve_ctls_from_dns_srv: res_nsearch error: Unknown host
sinfo: error: fetch_config: DNS SRV lookup failed
sinfo: fatal: Could not establish a configuration source
```

**影响**：`12_sa_train.sh start` / `ls` / `stop` / `tail` / `metrics` **全部失效**（都依赖 slurm）。
`start` 会自动降级（`12_sa_train.sh:74-75`）到 `12a_sa_train_noslurm.sh` 直接 torchrun。

### 3.1 🔴 降级路径当前也跑不了：8 张卡全被占满

实测（2026-12-19）登录节点 `nvidia-smi`：

| 卡 | 已用 / 总量 | 利用率 |
|---|---|---|
| 0–7（全部） | **68.5 GB / 81.5 GB** | **92–99%** |

8 个进程全部属于 `00950754`，是**已跑了 2 天 9 小时的 SplatAnything 全参训练**
（`10_sa_train.py --res 504 --n-views 8 --rotate-every 500`）。

→ **即使 Slurm 恢复或有空闲卡，也要先等这批训练结束或腾出卡。**
冒烟可以先做（`--gpus 0 --iters 100`），但需要至少 1 张空闲卡。

### 3.2 开工前先确认这两件事

```bash
sinfo                                  # 有输出 = Slurm 恢复；报错 = 仍关闭
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
                                       # 找空闲卡（memory.used 接近 0 的）
```

**不要在别人占满的卡上叠加启动** —— 68.5/81.5 GB 只剩 13 GB，11 GB 的权重加载会 OOM。

### 3.3 Slurm 恢复前能做什么

| 能做 | 不能做 |
|---|---|
| 读代码 / 改脚本 / 配环境 | `12_sa_train.sh start`（slurm 挂） |
| `python3 11_gpu_monitor.py` 看卡 | 正式训练（无空闲卡） |
| 准备数据 / 核对权重 | `12_sa_train.sh ls` / `stop` / `tail`（全依赖 slurm） |
| `--dry-run` 验参数（`12a_sa_train_noslurm.sh --dry-run`） | |

---

## 4. 常用命令

> 🔴 **当前 Slurm 已关闭 + 8 卡全被占**（见 §3）——下面带 `start` / `ls` / `stop` 的命令**暂时都跑不了**，
> 只有监控和 `--dry-run` 可用。

```bash
cd /data/00950754/colleague_00998658/    # 改好的脚本副本

# ⛔ 以下依赖 Slurm，关闭期间全部失效：
./12_sa_train.sh start                  # 8 卡 / 168h / 全参 / 25 万步
./12_sa_train.sh start 4 168h           # 4 卡
./12_sa_train.sh start 8 168h gshead    # 只训解码头（冒烟）
./12_sa_train.sh scene <场景目录>        # 指定单场景（默认轮转 examples/ 下 6 个）
./12_sa_train.sh ls                     # 我的训练任务
./12_sa_train.sh tail [JOBID]           # 跟日志
./12_sa_train.sh metrics [RUNDIR]       # 汇总各 rank 指标
./12_sa_train.sh stop [JOBID]           # 停止（不给 ID 就停全部）

# ✅ 监控：实测可用（2026-12-19 实跑通过）
python3 11_gpu_monitor.py               # 常驻，Ctrl-C 是唯一退出方式
python3 11_gpu_monitor.py --once        # 单帧，立刻出结果
python3 11_gpu_monitor.py --no-dcgm     # DCGM 拉不到时降级到纯 srun 采样

# ✅ 无 Slurm 入口（需要空闲卡 + 允许直接训练的节点）
./12a_sa_train_noslurm.sh --gpus 0,1 --iters 100 --dry-run   # 只验参数，不启动
```

### 4.1 监控脚本实测状态（2026-12-19 跑通）

```
[2026-12-19 15:21:31] h100a011 · 无作业（GPU 表照常刷新）
数据来源: dcgm-exporter @ h100a011
合计  8 卡 · 显存 535.3G/633.4G (85%) · 平均 UTIL 99% · 功耗 2317W
  0    H100 80G   98%  84%  66.9/79.2 GiB  60C  287W
  ...
```

- ✅ **DCGM 可达**：`curl http://localhost:9835/metrics` 实测 `HTTP 200`，不用加 `--no-dcgm`
- ✅ **NVML 可用**：`pynvml.nvmlInit()` 实测成功（8 卡）
  > ⚠️ 脚本头部注释写「登录节点没有 NVML」是**旧环境结论，现在不成立**。
  > 但 `PROCS` 进程表为空是正常的——DCGM 没有 PID 级指标，进程表走 `srun` 采样，
  > **Slurm 关闭时进程表自然留空**，GPU 表照常刷新。
- ⚠️ 用 `splatanything` env 里的 python（`/data/00950754/envs/splatanything/bin/python3`），
  里面装了 `pynvml`。系统 python 可能没装。

**环境变量**（`10_sa_train_job.bash:19-27` 有完整列表）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `SA_RUNDIR` | 按作业号新建 | 输出目录 |
| `SA_ITERS` | 250000 | 总步数；0 = 不限 |
| `SA_SCOPE` | `all` | `all` 全参微调 / `gshead` 只训解码头 |
| `SA_RES` | 504 | 训练分辨率长边（14 的倍数） |
| `SA_NVIEWS` | 8 | 每步视角数 |
| `SA_LR` | 1e-5 | 学习率 |
| `SA_RESUME` | 0 | 1 = 从 `<rundir>/ckpt.pt` 续训 |

---

## 5. 依赖链（出问题先查这里）

```
12_sa_train.sh start
├── 10_sa_train_job.bash   → source /data/00950754/envs/activate_splatanything.sh
├── 10_sa_train.py          → repos/SplatAnything（798 MB）
│                            → models/splatanything/SplatAnything.ckpt（11 GB）
├── 12a_sa_train_noslurm.sh ← Slurm 挂掉时的降级入口
├── 11_gpu_monitor.py
└── 写盘：LOGD / RUNS / #SBATCH -o（见 §2，必须改）
```

`10_sa_train_job.bash` 会检查权重存在，缺了直接 `exit 1`：
```bash
if [ ! -f /data/00950754/models/splatanything/SplatAnything.ckpt ]; then
    echo "❌ 权重缺失，先跑 00_setup_env.sh 下载"
```

---

## 6. 撤销权限（对方随时可执行）

```bash
U=00998658
# 递归撤销
setfacl -R -x u:$U /data/00950754/repos/SplatAnything
setfacl -R -x u:$U /data/00950754/repos/glm_src
setfacl -R -x u:$U /data/00950754/models/splatanything
setfacl -R -x u:$U /data/00950754/envs
setfacl -R -x u:$U /data/00950754/code/media_code/canada_h100
setfacl -R -x u:$U /data/00950754/handover
# 单层撤销（含根目录 —— 撤销后他连 ls 都不行）
setfacl -x u:$U /data/00950754/code /data/00950754/code/media_code \
  /data/00950754/repos /data/00950754/models /data/00950754/handover \
  /data/00950754/.pip_cache /data/00950754/.torch_extensions \
  /data/00950754/colleague_$U /data/00950754

# 验证已撤干净（应无任何 user:00998658 行）
getfacl /data/00950754 | grep $U
```

> ⚠️ **只撤根目录不够**：`handover/` 等子目录有自己的 ACL 条目，必须 `-R` 递归撤销。
> 撤销后 `colleague_00998658/` 目录**本身仍存在**（只是他进不去），要彻底清掉用 `rm -rf`。
