# 蓝区 H100（迪拜）— 经温哥华 VPS 跳板的连接与使用

> 账号 `hq_gsced_sc_qm54ret4` · 登录 `ssh hq_h100` · 实测记录 2026-12-24
> 这台机器**从 2026-12-24 起的新脚本都放本目录**。旧的 [`canada_h100/`](../canada_h100/) 对应旧账号
> `00950754`，那套直连入口和 `/data/00950754/...` 路径已经失效，见文末「与 canada_h100/ 的关系」。

## 1. 拓扑

```
本机 (Windows, ~/.ssh/config)
  │  ssh  user root            key ~/.ssh/id_ed25519
  ▼
hq_jump   65.49.231.154        VPS 跳板机（加拿大温哥华）
  │  ssh  user hq_gsced_sc_qm54ret4   key ~/.ssh/id_ed25519_hq_h100
  ▼
hq_h100   69.48.159.15:22      迪拜 H100 登录节点 h100a011（Slurm 分区 uae-dubai-0）
```

H100 只放行 VPS 的出口 IP。本机直连 `69.48.159.15:22` 会 `Connection timed out`（`ping` 仍通），
这是白名单的预期结果，不用排查本机网络。

## 2. 本机一次性配置

### 2.1 密钥

| 用途 | 本机文件 | 来源 |
|---|---|---|
| 登录 VPS `hq_jump` | `~/.ssh/id_ed25519`（+ `.pub`） | 本机原有密钥；公钥已装入 VPS 的 `root` authorized_keys |
| 登录 H100 `hq_h100` | `~/.ssh/id_ed25519_hq_h100`（+ `.pub`） | 管理员发的 key，原件在 `D:\dataset\测试数据\前馈重建训练结果\hq_gsced_sc_qm54ret4.key` |

H100 公钥指纹 `SHA256:Jot7v0u2Jq+2UWfhs+Rrl0GmUcFgqMLqnZZZKd0Uljo`，可与管理员核对。

⚠️ 私钥必须放在 `~/.ssh/` 并只允许本人读取。放在 D 盘时权限过开，ssh 会报
`UNPROTECTED PRIVATE KEY FILE ... bad permissions` 并拒绝使用。复制后执行：

```powershell
icacls "$env:USERPROFILE\.ssh\id_ed25519_hq_h100" /inheritance:r /grant:r "$($env:USERNAME):(R)"
```

### 2.2 `~/.ssh/config`

```
Host hq_jump
    HostName 65.49.231.154
    User root
    Port 22
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes

Host hq_h100
    HostName 69.48.159.15
    User hq_gsced_sc_qm54ret4
    Port 22
    IdentityFile ~/.ssh/id_ed25519_hq_h100
    IdentitiesOnly yes
    ProxyJump hq_jump
    ServerAliveInterval 30
    ServerAliveCountMax 6
    ConnectTimeout 20
    StrictHostKeyChecking accept-new
```

（本机实际配置里 `hq_h100` 还挂了中文别名 `HQ_H100服务器`，两者等价。）

### 2.3 验证

```powershell
ssh hq_jump  hostname      # 期望 active-gig-4.localdomain
ssh hq_h100  hostname      # 期望 h100a011
```

VPS 账号是 `root`，支持密码登录；密码不入库、不写进脚本。本机公钥装好后不再需要密码。
换机器需要重装时，在新机器上执行一次（手输 VPS 密码）：

```powershell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh root@65.49.231.154 "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

## 3. 日常使用

### 3.1 执行命令与传文件

```powershell
# 执行一条命令
ssh hq_h100 'squeue -u $USER'

# 上传 / 下载（scp 走同一套 config，自动经跳板）
scp .\local_file hq_h100:~/
scp hq_h100:~/remote_file .
```

`rsync -e ssh ... hq_h100:path` 同样会读 `~/.ssh/config`，不需要额外加 `-J`。
**WSL 里的 ssh 不读 Windows 的 config 和密钥**，要在 WSL 跑 rsync 时，须先把两把私钥和 config 复制进 WSL 的
`~/.ssh/`（权限 600），这一步尚未配置。

### 3.2 机器与调度（2026-12-24 实测）

| 项目 | 实测 |
|---|---|
| 系统 | Ubuntu 24.04.4 LTS，192 核，约 1.35 TB 内存 |
| Slurm 分区 | `uae-dubai-0`（默认），时限 30 天 |
| 节点 | 9 台：`h100a[003,008-011,013,048,057,059]`，当天全部处于占用状态 |
| 命令 | `sbatch` / `srun` / `squeue` / `scancel` / `sinfo` / `sacct` 均在 `/usr/local/bin`；`rsync` 已装 |
| home | `/home/hq_gsced_sc_qm54ret4`，所在盘 3.5 TB（已用 7%） |
| `/data` | 3.5 TB，**已用 93%**，往里写大文件前先看剩余空间 |
| 登录节点 GPU | `nvidia-smi` 报 `Failed to initialize NVML: Unknown Error`；GPU 作业走 `srun`/`sbatch`（尚未实测） |
| conda | 非交互 shell 的 PATH 里没有 `conda`；环境记录在 `~/.conda/environments.txt`，用前先 `bash -l` 或手动激活 |
| 账号配额 | `sacctmgr show assoc user=$USER` 没有输出，QoS / 作业数上限未确认，需要时问管理员 |

常用：

```bash
sinfo -s                         # 分区与节点
squeue -u $USER                  # 我的作业
srun -p uae-dubai-0 --gres=gpu:1 --pty bash   # 交互式开一张卡
sacct -u $USER -S $(date +%F) -X -o JobID,JobName%30,State,Elapsed   # 今日作业历史
```

### 3.3 写脚本的规定

沿用仓根 `AGENTS.md`：脚本数字编号、`SCRIPT_DIR` 自解析、路径用 `${VAR:?}` 严格失败、长跑脚本先 `cp` 快照再运行。
本目录额外约定：

- 远端一律用别名 `hq_h100`，不在脚本里写 IP、用户名或 `-J`，这些都在 `~/.ssh/config` 里。
- 远端路径不写死账号名，用 `$USER` 或 `~` 展开。
- 提交作业前先 `git rev-parse HEAD` 打印版本，日志里才能对应代码。

### 3.4 数据目录（2026-12-23 由管理员从旧账号迁入）

旧账号的 `/data/00950754` 与 `/data/sata/00950754` 已整体搬到下面两个目录，目录结构不变：

| 新路径 | 盘 | 放什么 |
|---|---|---|
| `/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/` | SSD（`/data`，3.5 TB，已用 93%） | `code/`（media_code 仓）、`repos/`、`envs/`（conda 环境）、`model/`、`runs/`、`output/`、`logs/`、`weights/` |
| `/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/` | SATA（`/data/sata`，110 TB，已用 26%） | `datasets/`、`dl3dv/`、`stage1_*/` 训练输出、`ctx_fit_*/`、`model/` |

脚本里用变量引用，不要写死：

```bash
DATA_SSD="${DATA_SSD:?请设置，例如 /data/hq-gsced-sc/hq_gsced_sc_qm54ret4}"
DATA_SATA="${DATA_SATA:?请设置，例如 /data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4}"
```

⚠️ **迁移后旧路径失效，重启任何旧脚本前先处理这一点。** 实测（2026-12-24）：

- 服务器上 media_code 仓里 107 个 `.sh` / `.py` / `.yaml` 仍写着 `/data/00950754/...` 或 `/data/sata/00950754/...`；
  已产出的 `run_status_*.txt`、yaml、日志里记录的也是旧路径。
- conda 环境随目录一起搬了：`envs/*/bin/python` 能启动（`twoxplat`、`finesplat`、`mvp` 三个环境 import torch 正常），
  但 `pip`、`torchrun` 等入口脚本的 shebang 仍指向 `/data/00950754/envs/...`，直接运行会报找不到解释器。
- 最省事的修法是请管理员建两个软链接（`/data` 归 root，本人建不了）：
  `/data/00950754 -> /data/hq-gsced-sc/hq_gsced_sc_qm54ret4`、`/data/sata/00950754 -> /data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4`。
  建好前，旧脚本一律不要重跑；需要新跑的任务在本目录用新路径重写。

## 4. 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `ssh hq_h100` 卡在第一跳后超时 | VPS 不可达或 VPS 到 H100 的链路断了 | `ssh hq_jump hostname` 单独测第一跳；两跳分别通了再看第二跳 |
| `hq_h100: Permission denied (publickey)` | key 路径错或权限过开 | `ssh -G hq_h100 \| findstr identityfile`，再按 2.1 修权限 |
| `ssh 69.48.159.15` 超时 | 直连不在白名单 | 用 `ssh hq_h100` |
| `ssh h100` / `ssh 加研H100服务器` 报 `Permission denied (publickey)` | 旧账号 `00950754` 已停用 | 改用 `hq_h100` |
| `ssh hq_jump` 要密码 | VPS 上没有本机公钥 | 按 2.3 末尾的命令重装 |
| `ssh` 提示 `UNPROTECTED PRIVATE KEY FILE` | 私钥权限过开 | 按 2.1 执行 `icacls` |

## 5. 与 `canada_h100/` 的关系

- `canada_h100/` 记录的是旧账号 `00950754` 那台机器的用法。2026-12-24 实测：在这台机器上
  `sacct -u 00950754` 报 `Invalid user id`，`/home/00950754`、`/data/00950754` 均不存在。
- 因此 `canada_h100/13`、`52`、`57`、`74` 号上传脚本（写死旧账号、直连地址、`/data/00950754/...` 目标）**不能直接用**。
  需要它们的功能时，在本目录按新路径重写，不要在旧目录里改路径凑合。
- 旧账号的数据与权重已于 2026-12-23 迁到本机（见 3.4）；迁移时正在运行的进程已被终止，
  旧脚本需按 3.4 处理路径后才能续跑。
