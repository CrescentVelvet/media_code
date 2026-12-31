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

> 调度规则、共享目录、查任务命令与排错对照表、B300 限制、提交示例、双周额度与 FairShare、抢占与恢复、回填、紧急任务、
> JDS 空闲检测，以及我们按规则核对脚本与数据目录的结果，见 [SLURM_RULES.md](SLURM_RULES.md)（管理员 2026-12-24/25 提供）。
> 提交作业前先看它的第 2 节（参数规则）和第 11 节（本机核对）；训练被中断时看第 7 节（抢占与恢复）。

### 3.1 执行命令与传文件

```powershell
# 执行一条命令
ssh hq_h100 'squeue -u $USER'

# 上传 / 下载（scp 走同一套 config，自动经跳板）
scp .\local_file hq_h100:~/
scp hq_h100:~/remote_file .
```

`rsync -e ssh ... hq_h100:path` 同样会读 `~/.ssh/config`，不需要额外加 `-J`。
**训练权重下载到本机的固定位置（2026-12-28 峰哥定）：`D:\dataset\模型结果\<实验编号>-<规格>\`**（如 `E6-2-B4-ABLATION_768_P8_GPP16\`），目录里放仅评测用的 pt、`README.txt`（来源作业、配方、sha256）和 `SHA256SUMS`；旧的 `D:\dataset\测试数据\前馈重建训练结果\` 已停用（内容已复制过去）。大文件（>1 GB）不要用单流 `scp` / `ssh cat`：经温哥华跳板只有 0.3～1.7 MB/s，且跳板机会周期性关闭 SSH 连接（放行约 25 min、拦截 25～30 min），单流会卡死、多路并发会互相截断同一文件。可靠做法：服务器端先 `sha256sum` 出校验文件，本机按 256 MB 分块 `ssh hq_h100 "tail -c +<off> <file> | head -c <len>"` 逐块校验长度后追加，失败每 2 min 重试并断点续传，完成后比对 sha256。Windows 版 `scp` 不能直接写带中文的目标路径。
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
squeue -h -t R,PD -o "%i|%u|%j|%T|%M|%N|%r" | grep -E "00950754|hq_gsced"   # 我的作业（两个用户名都要查，见 §4.1）
sinfo -N -o "%N %T %C %m"                      # 节点状态
srun -p uae-dubai-0 --gres=gpu:1 --pty bash   # 交互式开一张卡
sacct -u 00950754 -S $(date +%F) -X -o JobID,JobName%30,State,Elapsed; sacct -u hq_gsced_sc_qm54ret4 -S $(date +%F) -X -o JobID,JobName%30,State,Elapsed   # 今日作业历史（sacct 一次只认一个名字）
```

### 3.3 写脚本的规定

沿用仓根 `AGENTS.md`：脚本数字编号、`SCRIPT_DIR` 自解析、路径用 `${VAR:?}` 严格失败、长跑脚本先 `cp` 快照再运行。
本目录额外约定：

- 远端一律用别名 `hq_h100`，不在脚本里写 IP、用户名或 `-J`，这些都在 `~/.ssh/config` 里。
- 远端路径一律取自 `_env.sh` 的变量（`DATA_SSD` / `DATA_SATA` / `E6_2_*`），脚本里不写 `/data/...` 字面量，也不写账号名。
- 提交作业前先 `git rev-parse HEAD` 打印版本，日志里才能对应代码。

### 3.4 数据目录（2026-12-23 由管理员从旧账号迁入）

旧账号的 `/data/00950754` 与 `/data/sata/00950754` 已整体搬到下面两个目录，目录结构不变：

| 新路径 | 盘 | 放什么 |
|---|---|---|
| `/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/` | SSD（`/data`，3.5 TB，已用 93%） | `code/`（media_code 仓）、`repos/`、`envs/`（conda 环境）、`model/`、`runs/`、`output/`、`logs/`、`weights/` |
| `/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/` | SATA（`/data/sata`，110 TB，已用 26%） | `datasets/`、`dl3dv/`、`stage1_*/` 训练输出、`ctx_fit_*/`、`model/` |

🔴 **这两块盘是节点本地存储，不是共享存储**（管理员 2026-12-25 确认）。Slurm 不会在节点间同步代码、Python 环境、
模型、数据和输出。上面的目录只存在于登录节点 **h100a011** 的本地盘上，所以：

- 只有落在 h100a011 的作业能找到 `_env.sh` / Python / 数据并写出日志（A2 正式 `134239455`、A1 冒烟 `134241030` 都在 a011）；
  落到其他节点的作业表现为「`_env.sh: No such file`、`mkdir /formal_…: Permission denied`」或「连 `.out` 都没有」
  （`134241039 / 058 / 060`、1 卡探针、闸门 1 都是）。这曾被误判为「排队即 FAILED」和「环境变量没传」，均不对。
- 普通账号**不能指定或排除节点**：`--nodelist=h100a011` 被提交插件拒绝（「Request a node count, not a node list or
  exclusions」），`--exclude` 同理。节点准入由管理员的 `hi-region.lua` 按账号配置（`region.excluded`）。
- **当前可行做法**：等 h100a011 有空卡时提交（1 卡作业可直接排，8 卡作业要等整节点空闲）；作业脚本把定位变量
  写进脚本内部（`stage1_e6_2_r0/logs/job_wrappers/*.sh`，shebang + `#SBATCH` 头 + `export DUBAI_*` + `exec`），
  不依赖 `--export=ALL` 的环境继承。
- **根治**：请管理员二选一——① 把本账号的节点准入限定为 h100a011（有数据的那台）；② 提供共享存储路径与配额，
  把 `code/ envs/ model/ datasets/` 迁过去（管理员提醒：训练 I/O 走共享存储会有瓶颈，输出仍应写节点本地盘）。
- ⚠️ `/data` 已用 95%（剩 192 GB），env / code / model 都在上面，再放大文件前先清。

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

### 3.5 脚本一览（E6-2 主线，2026-12-24 从 `canada_h100/` 迁入并重新编号）

算法本体都在 `finesplat/`（`13_exp448_train.py`、`13b`、`12d`、`71_diag`、`92`、`117`），本目录只放调用它们的
服务器脚本。所有路径来自 `_env.sh`，脚本里不出现 `/data/...` 字面量；`.bash` 是 Slurm 作业，`.sh` 在登录节点跑。

| 新编号 | 原编号（canada_h100） | 在哪跑 | 作用 |
|---|---|---|---|
| `_env.sh` | — | 被 source | 两个数据盘、训练 env、2Xplat 仓、清单、E6-2 r0 默认值、Slurm 分区、`ok/warn/die`、快照函数 |
| `00_check_env.sh` | — | 登录节点 | 体检：路径、env import、2Xplat 仓与 worktree 链接、VGG19、Slurm 账号与分区、磁盘 |
| `01_prepare_2xplat.sh` | 60 | 登录节点 | 2Xplat 补丁幂等复核、VGG19 归位、env import；先拦 worktree 链接失效 |
| `02_e6_2_prepare.sh` | 70 | 登录节点 | 门：深度补丁标记、两段门用 yaml + 01g、清单契约抽查（`E6_2_SKIP_LISTS=1` 只做前两项） |
| `03_e6_2_selfcheck_job.bash` | 75 | 1 卡作业 | 12d 自检、A2 护栏、起点 ckpt 基线诊断 |
| `04_e6_2_smoke_job.bash` | 71 | 8 卡作业 | 冒烟 200 步：显存 / 步速 / 梯度比 / 起点载入链路，产出 `run_status_smoke.txt` |
| `05_e6_2_formal_job.bash` | 72 | 8 卡作业 | 正式 60K：按 `E6_2_STAGE` 分段，收尾硬门，未跑满自动续提 |
| `06_e6_2_monitor_job.bash` | 73 | 1 卡作业 | 几何监控：对若干档 ckpt 跑 71 号 dist 直方图（闸门 1 / 2） |
| `07_e6_2_launch.sh` | 76 | 登录节点 | 一键：117 补键 → 92 出 A 段清单 → 02 门 → 提交 05（A2 段） |
| `08_e6_2_wait_convert_launch.sh` | 77 | 登录节点后台 | 等 G-Objaverse 转换完成并核对产物后调 07 |
| `13_e6_2_a1_launch.sh` | — | 登录节点后台 | **A1 对照臂**（全 loss 正常，与 A2 同清单 / 起点 / 步数）：提 04 冒烟 `e6_2_A1_smoke` → 轮询 ok → 提 05 正式 `e6_2_A1_formal`；作业号记 `logs/runs_index.txt` |
| `09_fix_migrated_paths.py` | — | 登录节点 | 一次性运维：把数据 json / 清单 / yaml 里迁移前的旧绝对路径批量改为新目录（默认 dry-run，`--apply` 前自动备份原件） |
| `10_tensorboard.sh` | — | 登录节点 | 后台启动 TensorBoard（127.0.0.1:6006，默认最新一次 formal 运行）并打印本机端口转发命令 |
| `11_cluster_monitor.ps1` | 11_gpu_monitor.py | **本机 PowerShell** | 置顶我的运行作业、进度与排队原因，显示节点分配。用 `-Watch` 持续刷新，`-Full` 展开明细（见 §4.1） |
| `11_ue_depths_upload.ps1` | 52 / 74 | **本机 PowerShell 7.4+** | UE 417 组 depths（79,796 张 ≈109 GiB）上传：按 case 用 `tar \| ssh.exe` 流式传（WSL 的 ssh 当前不通），每 case 传完核对张数并打 `_UPLOAD_DONE` 标记，重跑按 case 续传；实测 0.94 MB/s ≈33 h。`-Plan` / `-Verify` / `-MaxCases N` |
| `12_scannetpp_download.ps1` | 66～70（未迁） | **本机 PowerShell** | ScanNet++ 下载薄壳：`Upload`（token 从环境变量 `SCANNETPP_TOKEN` 经 stdin 写入服务器 yml，600 权限，不入库）/ `Run`（服务器 nohup + ionice -c3，日志把 token 过滤成 `<TOKEN>`）/ `Status`。只下 nvs_dslr + iphone，三个 nvs 划分 |
| `14_ue_convert.sh` | 23i | 登录节点 | UE 417 组（含 24-bit 深度）→ E6-2 训练契约：`run`（6 archive × `UE_SHARDS`=2 份并行 nohup，自带 `--skip-existing`，重跑只补失败 case）/ `status` / `merge`（全部 Done 后合并清单到 `ue_417_fs/lists/train.txt`，写 `_PREP_DONE`）。产物口径见 `canada_h100/DATASETS.md` §3 |
| `15_mvhumannet_download.sh` | 66（未迁） | 登录节点 | MVHumanNet++ 下载薄壳（ModelScope，接替 66 号）：**默认单文件串行**（`run` → nohup `run-serial`；一次只下一个文件、`--max-workers 1`、关闭 SDK 慢速判定、强制单连接；失败只重试当前文件，接 `.incomplete` 续传）。`MVH_SETS` 选 main/depth/normal，`MVH_FILE_RETRIES`/`MVH_RETRY_SLEEP`；`status` / `list`。旧并发模式（8 路）会触发 `_DownloadTooSlowError`/预算耗尽，已弃用。⚠️ 直接调 `envs/msenv/bin/modelscope` 会因旧 shebang 失败，脚本用 `$MS_PY -c …run_cmd()` 绕开 |
| `16_wildrgbd_download.sh` | 14 / 68（未迁） | 登录节点 | WildRGB-D 下载薄壳：复用 `canada_h100/14_download_dl3dv.py`（Range 续传 + 校验），`run`（nohup，默认 `WR_INCLUDE='^(?!razor)'` 排除已下类别，`WR_JOBS` 并发）/ `status`。用系统 `python3`（twoxplat env 缺 CA）。解压仍用 68 号 |
| `17_wildrgbd_extract.sh` | 68 / 68b（未迁） | 登录节点 | WildRGB-D 分卷 zip 解压薄壳：复用 `canada_h100/68_wildrgbd_extract.sh`（拼接 + python zipfile 逐文件 CRC，成功后删分卷），`run`（WR_WORKERS=4 个 nohup worker 按类别并行）/ `status`。⚠️ `<cat>-full.zip` 是 68 的中间文件，不是类别 |
| `18_wildrgbd_convert.sh` | 23j | 登录节点 | WildRGB-D → E6-2 契约（两种解压布局都兼容）：`run`（WR_SHARDS=16 份 nohup，自带 skip-existing，只转已解压类别）/ `status` / `merge`（合并 lists/{train,val,unlisted}_*.txt → *.txt，写 `_PREP_DONE`）。划分只认 `nvs_list.json` 显式 train/val；未列入进 `unlisted` 独立审计。口径见 `23j` 头注释与 `DATASETS.md` §6 |
| `19_scannetpp_convert.sh` | 23f | 登录节点 | ScanNet++（iPhone RGB + LiDAR depth）→ E6-2 契约：`run`（SP_SHARDS=16 份 nohup + ionice -c3 + 快照；默认 stride=10、erode=1 px、rgb_width=1024、max_dist=10）/ `status` / `merge`（合并 lists/{train,val,test}_*.txt，写 `_PREP_DONE`）。口径见 `finesplat/23f_prepare_scannetpp.py` 头注释与 `DATASETS.md` §5 |
| `20_e6_5_1_eval.sh` | — | 登录节点提交 + 1 卡作业 | E6-5-1 双前向几何/颜色交叉评测：快照 140/70/90/91/71/11/12/12d + config，提交 1 卡（80G / 4 h），自动从 `paired-b4` 加 B4_8K / B4_12K 单模型参照；输出 `summary.md/json`、`acceptance/`、`figures/`、`per_scene/`、`ply/`、`timing.json`，完成标记 `E6_5_1_DUAL_FORWARD_DONE`。见下方段落 |
| 21_e6_5_2_short.sh | — | 登录节点提交 + 8 卡作业 | E6-5-2 双前向颜色适配：preflight（step0 / 完整双路径 / 单批次对照 / 8 卡同步）→ 200 步短测（12K 调度只停 200）→ 独立重载与恢复验收；默认 short，E6_5_2_MODE=formal 为正式 12K 入口（已完成） |
| 22_e6_5_2_eval.sh | — | 登录节点提交 + 1 卡作业 | E6-5-2 正式 36 场景选档与配对评测（2026-12-28 作业 134244095 已完成）：143 读取 validation.jsonl 自动选档，仅评选中档/12K 末档，复用 E6-5-1 参照并硬验收几何冻结；输出 selection/paired/summary/acceptance/timing |
| 26_e6_5_2_diagnostics.sh | — | 登录节点提交 + 1 卡作业 | E6-5-2 §4.5 免训练诊断（2026-12-29 作业 134245516 已完成）：同进程重算 A1/B4 8K + A/B/C/D 交叉消融 + 覆盖分区 + dev/train_fit + 4 帧裁图；`E6_5_2_DIAG_MODE=smoke|full`；快照 151/143/141/142/140/70/90/91/71/11/12/12d + config/train/val；输出 summary / paired / coverage_partitions / numeric_control / per_scene / figures，完成标记 `E6_5_2_DIAG_DONE` |
| 29_e6_5_3_short.sh | — | 登录节点提交 + 8 卡作业 | E6-5-3 双前向颜色适配（C 侧 refinenet1 + 末卷积 + SH 行，48,437,248 参数）：默认 short（preflight → 200 步 12K 调度 → 154 独立重载）；`E6_5_3_MODE=formal` 为正式 12K 入口（2026-12-30 作业 134250668 已完成，选 step 10000） |
| 30_e6_5_3_eval.sh | — | 登录节点提交 + 1 卡作业 | E6-5-3 正式选档 + 36 场景配对 + §5.1 报告（2026-12-30 作业 134254066 已完成）：155 号评 A1/B4_8K/E6-5-2 8K·12K/E6-5-3 选中·12K/E8，含 self−heldout 增益、分区稳健性（LOO / ai_015_010） |
| `22_e6_2_a4.sh` | — | 登录节点提交 + 8 卡作业 | E6-2-A4 五源深度训练：默认 short（preflight → 200 步 60K 调度 → 独立重载/200→201 恢复）；`E6_2_A4_MODE=formal` 仅在短测 acceptance + calibration 存在时提交 60K，从原 E8 50K EMA 独立启动。缺 UE 掩码/WildRGB-D 或 manifest 不通过时拒绝提交，不自动启动颜色训练 |
| `23_e6_2_a4_eval.sh` | — | 登录节点提交 + 1 卡作业 | E6-2-A4 开发/最终评测：UE 人脸覆盖、深度、前后分向、F 逐贡献、鼻/眼/嘴/轮廓，Hypersim/WildRGB-D 与 DL3DV 遗忘；权重显式传 `A4_EVAL_CKPTS='E8_50K=...;A1_60K=...;A2_60K=...'` |
| `27_pull_h100_file.ps1` | — | **本机 PowerShell** | 从 `hq_h100` 拉单个文件：每文件只维持一条 ssh 连接，远端 `tail -c +N` 从本地已有字节续传，断线按 15→30→60…300 s 退避重连，末尾校验 sha256。替代 `$env:TEMP\dl_*.ps1` 的 256 MB 分块（每块新建 ssh、重试 120 s、3 路并行一天 1000+ 次登录，会叠触发跳板机来源惩罚） |
| `28_fix_path_mtu.ps1` | — | **本机 PowerShell**（`-Apply` 需管理员） | 检查路径 MTU 与 `WLAN 2` 是否已持久化 1400：不带参数只读（探测 1372/1373 + Active/Persistent 值）；`-Apply` 执行 `netsh … store=persistent` 并复核。持久化丢失后重启会回 1500，导致握手超时 → 来源惩罚 |
| `31_ue_3dgs_upload.sh` | — | **本机 WSL**（Windows 侧用 Start-Process 后台拉起） | UE_3DGS_Render_002（`D:\dataset\训练数据\UE_3DGS_Render_002`，25 zip / 450.3 GiB）→ H100 共享盘 `datasets/ue_3dgs_render_002/parts`：WSL `rsync --append-verify --partial` 经 `hq_jump`，单流断点续传（`*.part`，可重跑），按体积升序，22 B 空包跳过，完成后写 `../_UPLOAD_DONE`。实测 ~1.1–1.4 MB/s（首个 172 MiB zip 161 s；本地 Wi-Fi 上行 ~1.7 MB/s 封顶），450.3 GiB 约 4–5 天 |
| `33_mvhumannet_extract.sh` | — | 登录节点 | MVHumanNet++ 分卷 tar.gz 解压：run 默认 main+depth 两条流；解压到登录节点本地盘（MVH_OUT=/data/sata/.../mvh_local/extracted，NFS 小文件 ~200/s vs 本地 ~4600/s）；main 只抽 images/masks/cameras（--wildcards 跳过 openpose/smplx）；status 看已解出 id/日志 |
| `34_mvhumannet_convert.sh` | 23k | 登录节点 | MVHumanNet++ → E6-2 契约：快照 + 16 分片 ionice -c3；按 (id,frame) 单时间点 16 机位建场景（frame_window_mode=random）；源在本地盘、产物写共享盘（RGB 预缩 768² JPEG + 深度 768² float16 射线距离）；run/status/merge，MVH_SPLITS=train 默认 |
| `35_e6_5_5_short.sh` | 170–172 | 登录节点提交 | [E6-5-5](../finesplat/E6_5_5_DPT_S3.md) 的 `short` 只跑 8 卡 200 步及独立重载，`diagnostic` 单卡检查两源梯度冲突，分别写入新目录 |

`canada_h100/` 里的 13 / 52 / 57 / 74（上传）、10～12（SA 训练）、66～69（数据下载）、60～65（E8）**没有迁**，
用到时再按同样方式在本目录重写。

开训顺序：

```bash
cd /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code && git pull   # 服务器代码只从这里更新
bash dubai_h100/00_check_env.sh            # 先体检，❌ / ⚠️ 项清掉再往下
bash dubai_h100/07_e6_2_launch.sh          # 一键：补键 → 清单 → 门 → 提交 05 号 A2 段
E6_2_LAUNCH_DRY=1 bash dubai_h100/07_e6_2_launch.sh   # 只做前三步，不开训
```

05 号提交前会核对本段 04 号冒烟 `status=ok`；冒烟没有就先单独提交 04 号：

```bash
cd "$E6_2_BASE/logs" && sbatch --export=ALL,E6_2_STAGE=A2,E6_2_DATA_LIST_A=<A 段清单>,E6_2_DATA_LIST_B=<B 段清单> \
  "$REPO_DIR/dubai_h100/04_e6_2_smoke_job.bash"
```

作业输出 `%x_%j.out` 落在提交时所在目录，所以统一在 `$E6_2_BASE/logs` 下提交。

**A1 对照臂**（2026-12-24 加）：A2 是 depth-only，A1 是全部 loss 正常，两臂同清单 / 同起点 / 同 lr / 同 `DEPTH_W`，
唯一变量 RGB 开关。提交用 13 号（冒烟 ok 后自动提正式；冒烟已提交可用 `E6_2_A1_SMOKE_JOB=<id>` 只等结果）：

```bash
cd /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code && git pull --ff-only
DUBAI_DIR=$PWD/dubai_h100 nohup bash dubai_h100/13_e6_2_a1_launch.sh >/dev/null 2>&1 &
```

两臂的区分：作业名后缀 `_A1_` / A2 沿用 `e6_2_formal`；输出目录 `formal_A1_8gpu_b1` vs `formal_A2_8gpu_b1`；
`run_status_formal.txt` 的 `stage=A1 depth_only=0` vs `stage=A2 depth_only=1`；`logs/runs_index.txt` 记所有作业号。
⚠️ 本账号 `sacct` 无记录，查作业只能用 `squeue`（见 §4.1）；冒烟可能因 8 卡资源排队，13 号默认最多等 48 h。
**B 段（外观，60K，lr 5e-6）：B1 = 从 A1 起，B2 = 从 A2 起**（2026-12-25 加）。两臂都开 V1（渲染侧 xyz detach，
`HISI_B200_RENDER_XYZ_DETACH=1`）；只有 B2 开颜色列零初始化（`HISI_B200_COLOR_ZERO_INIT=1`）。04 / 05 / 06 号按
`E6_2_B_FROM` 分目录与冒烟产物（B1 = `formal_B_A1_8gpu_b1` / `smoke_B_A1_b1_<jobid>`，B2 = `formal_B_A2_8gpu_b1` / `smoke_B_A2_b1_<jobid>`），
`E6_2_B_FROM` 对 B 段是必填，不给直接退出：

```bash
cd "$E6_2_BASE/logs"
# B2 冒烟 → 正式（B1 把 B_FROM=A2 换成 B_FROM=A1，job-name 的 B2 换成 B1；两臂的 B 清单同一份）
# ⚠️ 本集群 --export=ALL,VAR=val 混合写法会被 Held（§4.2 / §3.4①）：一律先 export，再纯 --export=ALL。
# ⚠️ 05 号要求本段 04 号冒烟 status=ok：等冒烟跑完看 run_status_smoke.txt 再提正式。
export DUBAI_MC="$REPO_DIR" DUBAI_DIR="$REPO_DIR/dubai_h100"
export E6_2_STAGE=B E6_2_B_FROM=A2 E6_2_DATA_LIST_B="$E6_2_BASE/lists/train_mix_e6_2B.txt"
sbatch --job-name=e6_2_B2_smoke  --export=ALL "$DUBAI_DIR/04_e6_2_smoke_job.bash"
# 等冒烟 status=ok 后：
sbatch --job-name=e6_2_B2_formal --export=ALL "$DUBAI_DIR/05_e6_2_formal_job.bash"
# 闸门 2（1 卡）：export E6_2_STAGE=B E6_2_B_FROM=A2 E6_2_CKPTS=20000,40000,60000 && sbatch --export=ALL "$DUBAI_DIR/06_e6_2_monitor_job.bash"
```

冒烟日志里核两件事：`🧪 [E6-2 V1]` 与（B2）`[E6-2-B2] 颜色列零初始化：清零 192 行` 已打印；梯度日志出现 `V1=OK`。

要**监控 A1**，在本机运行 `.\dubai_h100\11_cluster_monitor.ps1 -Full` 查看「A1 启动器（13 号）」的进程数和
`logs/a1_launch_status.txt` 最近状态。启动器存活时默认也显示这一行。冒烟和正式作业在「我的作业」中显示为 `e6_2_A1_smoke` 和 `e6_2_A1_formal`。
⚠️ **同一时间只保留一个 13 号启动器**：每个启动器都会在看到冒烟 `status=ok` 后提交一次正式作业，开两个就会提交两个 A1 正式训练。
启动新的之前先 `pgrep -fa 13_e6_2_a1_launch`，把旧的（包括早期放在 `/tmp` 下的副本）停掉。

<a id="b3"></a>

**18 号 · E6-2-B3 颜色训练 + 成功后自动单卡配对评测**（[方案与判据](../finesplat/E6_2_B3_COLOR_ONLY.md)）。在共享盘 media_code 仓根运行，默认读取 A2-60K、原 B2 两源清单和 DL3DV test，创建独立输出目录。每次提交用全新目录，避免重复提交。

```bash
source dubai_h100/_env.sh
# 输入 $E6_2_BASE/formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt
# 清单 $E6_2_BASE/lists/train_mix_e6_2B.txt 与 $DL3DV_960_TEST
export B3_OUT="$E6_2_BASE/formal_B3_color_$(date +%Y%m%d_%H%M%S)"
B3_STEPS=12000 B3_LR=0.0001 B3_EVAL=1 bash dubai_h100/18_e6_2_b3_color.sh
# 作业开始后查看
tail -n 15 "$B3_OUT"/train_*.log
```

B3 保留起点（A2）的颜色行，不做清零；颜色清零只有 B2（04 / 05 的 `HISI_B200_COLOR_ZERO_INIT`）。

训练日志看 `geometry_max_abs=0`、`remaining_h` 和 `B3_DONE`。输出目录含 `snapshot/`、`validation.jsonl`、`resume.pt`、`ckpt_*.pt`。默认评测作业依赖训练成功，耗时另计，完成看 `eval_*.log` 的 `B3_EVAL_DONE` 及 `paired.json`。仅训练可设 `B3_EVAL=0`。重排复用原快照和恢复文件，手动重跑入口会新建实验。

**B1（从 A1 60K 起，V1，主干可训，lr 5e-6，60K）**：`DUBAI_DIR=<仓>/dubai_h100 nohup bash dubai_h100/19_e6_2_b1_launch.sh >/dev/null 2>&1 &`，冒烟 `e6_2_B1_smoke` → 正式 `e6_2_B1_formal` → `formal_B_A1_8gpu_b1`，状态 `logs/b1_launch_status.txt`。

**B4（从 A1 60K 起，同配方）**：同一入口加三个变量即可，输出目录与作业名自动改为 B4：

```bash
source dubai_h100/_env.sh
export B3_INIT="$E6_2_BASE/formal_A1_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt" B3_INIT_LABEL=A1_init
export B3_REF_EXTRA="B3_10K=$E6_2_BASE/formal_B3_color_20261227_175203/ckpt_0000000000010000.pt"
B3_TAG=B4 B3_STEPS=12000 B3_LR=0.0001 B3_EVAL=1 bash dubai_h100/18_e6_2_b3_color.sh
```

评测完成后 DL3DV test 清单若再报缺帧，先用 17 号 `--list $DL3DV_960_TEST --apply` 剔除再只重提评测。

<a id="e6-5-1"></a>

**20 号 · E6-5-1 双前向几何/颜色交叉组合评测**（[方案 §3](../finesplat/E6_5_DUAL_FORWARD.md)，2026-12-28 已跑，作业 134243781）。无训练，1 卡 H100 约 8 分钟（36 场景 × 6 组合 + 2 个 B4 单模型参照）。默认读 `$E6_2_BASE/formal_B4_color_20261228_022640/paired.json`（B4）与 `formal_B3_color_20261227_175203/paired.json`（B3），权重按其中 `source` 路径；B4_8K / B4_12K 自动从 paired-b4 的 `B4_val` / `B4_last` 加入作为单模型参照。每次提交新建输出目录（`e6_5_1_dual_forward_<时间>`）：

```bash
cd <仓根> && source dubai_h100/_env.sh
bash dubai_h100/20_e6_5_1_eval.sh
# 可选覆盖：E6_5_1_DOMAINS=dl3dv,hypersim  E6_5_1_PLY_SCENES=2
#           E6_5_1_PLY_COMBOS="E8/E8,A1/E8,ref:B4_12K"  E6_5_1_OUT=<新目录>
# 看进度：tail -f <输出目录>/eval_<jobid>.log；完成标记 E6_5_1_DUAL_FORWARD_DONE
```

输出目录必须有 `summary.md` / `summary.json` / `acceptance/geometry_freeze.{md,json}` / `figures/`（每场景 4 张：输入+留出各 7 联图与误差图）/ `per_scene/`（每场景 6 组合 + 参照各 1 份 JSON）/ `ply/`（每域 2 个代表场景 × `E8/E8,A1/E8,ref:B4_12K`）/ `timing.json`。首次运行时若 Hypersim 有深度空桶，汇总会整列剔除该次级指标并在 `metrics_dropped_nonfinite` 记录（作业 134243765 因此被验收拦下后修复重提）。结果与本机交付见 [EXPERIMENTS 2026-12-28 条目](../finesplat/EXPERIMENTS.md)、`D:\dataset\实验结果\E6-5-1-双前向几何颜色交叉组合评测\`。本机 WSL 海思 34 例入口是 `hisilicon_bench/80_batch_e6_5_1.sh`（遗留全量）。

<a id="e6-5-2"></a>

**21 号 · E6-5-2 双前向颜色适配（短测/正式 12K 入口）**（[方案](../finesplat/E6_5_DUAL_FORWARD.md) §3.5/§4/§5）。从 A1 60K EMA 独立启动；G 全部冻结，共享到 refinenet1 输出，C 侧独立 output_conv1（lr 5e-6）和 192 行 SH（lr 1e-4），合计 9,634,816 可训练参数。默认提交 8 卡短测，必须先跑 preflight，再用 12K 调度只停 200 步，最后新进程重载 EMA 与恢复一步： **2026-12-28 短测已通过：作业 134243934（COMPLETED，23 分 20 秒，h100a011），输出 stage1_e6_2_r0/e6_5_2_short_20261228_120136/；正式 12K 已完成：作业 134243963（COMPLETED，02:49:41，exit 0），输出 stage1_e6_2_r0/e6_5_2_formal_20261228_125854/，开发集选中 step 8000；36 场景正式选档评测已完成：作业 134244095（COMPLETED，2 分 35 秒，h100a048），72 组几何/alpha/ED 全 0，但相对 B4_8K 的 DL3DV/Hypersim 留出仅 +0.0030/+0.0018 dB，未达 0.10 dB 建议门槛。**

~~~bash
cd /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code && git pull --ff-only
source dubai_h100/_env.sh
bash dubai_h100/21_e6_5_2_short.sh
# 输出目录默认：$E6_2_BASE/e6_5_2_short_<时间戳>/
# 完成标记：E6_5_2_DONE；核心报告：short_test_report.md / reload_report.json
~~~

正式 12K 训练入口（本轮已完成，不必重跑）：

~~~bash
E6_5_2_MODE=formal E6_5_2_STOP_STEPS=12000 bash dubai_h100/21_e6_5_2_short.sh
~~~

正式 36 场景选档/配对评测（用户 push 后在服务器执行）：

~~~bash
bash dubai_h100/22_e6_5_2_eval.sh
# 默认读 e6_5_2_formal_20261228_125854/ 与 e6_5_1_dual_forward_20261228_082827/
# 检查：selection.json / summary.md / paired.json / acceptance/geometry_freeze.md
# 完成标记：E6_5_2_EVAL_DONE
~~~

**22 号结果（2026-12-28，作业 134244095，COMPLETED，2 分 35 秒，h100a048）**：输出 `stage1_e6_2_r0/e6_5_2_eval_20261228_172127/`（summary / selection / paired / acceptance / per_scene / timing）。72 组冻结验收全 0，G 与同进程原始 A1 72/72 逐位；选中 step 8000，8K−B4_8K DL3DV 留出 +0.0030 dB（19/24）、Hypersim 留出 +0.0018 dB（7/12），H100 门槛 false；详见 `summary.md` / [E6_5_DUAL_FORWARD.md](../finesplat/E6_5_DUAL_FORWARD.md) §4.3。

**26 号结果（2026-12-29，作业 134245516，COMPLETED，60 任务 343.6 s）**：输出 `stage1_e6_2_r0/e6_5_2_diag_full_20261229_092054/`（smoke 134245451 先验通过；首次 full 134245460 缺 dev，修 `ebf0e6f0` 后重跑补上）。60 任务冻结 0/0/0/0、replay 0/0；同进程重算 D−B4 heldout DL3DV +0.0030 / Hypersim +0.0019（旧 +0.0030 / +0.0018）；消融：8K 卷积净贡献（D−B）DL3DV +0.0105 / HS −0.0024，8K SH 行净贡献（D−C）DL3DV +0.0044 / HS +0.0107，交互项 +0.0071 / +0.0001。详见 [E6_5_DUAL_FORWARD.md](../finesplat/E6_5_DUAL_FORWARD.md) §4.5。

迁移遗留（2026-12-24 已处理，记在这里备查）：

- **数据文件里的旧绝对路径**：转换产物的 json（`file_path` / `depth_path` / `bg_path`）、训练清单、yaml 里写的是
  `/data/[sata/]00950754/...`，加载器按绝对路径读文件会报不存在。已用 `09` 号改写 G-Objaverse、DL3DV、Hypersim、
  BlendedMVS 共约 2.2 万个文本文件，原件备份在 `$DATA_SATA/_path_fix_backup_20261224/`。以后若有迁移前的旧产物
  （旧 yaml、旧清单）要复用，先对它所在目录跑一遍 09 号（先 dry-run 看数字）。
- **迁到 `/share_data` 后要再改一遍（2026-12-26 实测踩坑）**：复制到共享目录的是 12-24 改写后的副本，但 ① `datasets/hypersim_raw/views/part*/<scene>`
  是软链接，复制后仍指向 h100a011 本地盘 `/data/sata/...`（457 个，已改指 `$SHARE_ROOT/datasets/hypersim_raw/scenes/<scene>`）；
  ② 共享副本里 G-Objaverse / BlendedMVS / Hypersim / DL3DV-768 的 json 仍含 `/data/...` 路径（上次 09 号改在登录节点本地副本上），
  已用 `09 --map "/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/=$SHARE_ROOT/" --map "/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/=$SHARE_ROOT/"` 改写，
  备份在 `$SHARE_ROOT/_path_fix_backup_share/`。**登录节点至今仍能读到 `/data/sata` 旧副本，在登录节点抽查「文件存在 / 路径正确」会误判通过**，
  迁移后的核对一律看共享路径本身（`readlink`、json 里的字串），最终以计算节点上的冒烟 `sample load failed = 0` 为准。
  另：对 `$SHARE_ROOT/dl3dv` 整棵跑 09 号会遍历 `DL3DV-ALL-*` 原始数据（几十万张图，十几分钟不出结果），只对 `dl3dv_*_fs*` 转换产物目录跑。
  **12-27 补漏**：`dl3dv_960_fs/dl3dv_test.txt`（B3 / 06 号用的 DL3DV test 清单）当时仍是旧路径，导致 B3 首次提交在验证场景加载时退出；已改写。
  开训前对每个要读的清单做一次 `grep -c '/data/'`，应为 0。
- **2Xplat_e8 worktree 链接**：目录迁移后 `repos/2Xplat_e8/.git` 与主仓 `.git/worktrees/2Xplat_e8/gitdir` 互相指向旧路径，
  已改成当前路径。`01` 号开头会检查这一对链接，再失效时按它打印的两行修。
- **服务器拉代码**：`~/.ssh/config` 里 GitHub 私钥指向旧路径，已改为 `~/.ssh/id_ed25519_github`。
  流程：本机 push → 服务器 `cd /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code && git pull --ff-only`。
- **提交作业必须带 `--time`**：不带会被拒。本目录的 `.bash` 都写了 `#SBATCH --time`；临时手写 sbatch 脚本时别忘了。
  `sbatch --test-only` 在这个集群上会误报 `Unable to contact slurm controller (connect failure)`，不要拿它判断能否提交。

### 3.6 数据下载与转换现状（2026-12-24 核对）

| 数据集 | 原始数据 | 转换产物 | 状态 |
|---|---|---|---|
| DL3DV-2K 768 | 齐 | `dl3dv/dl3dv_2k_fs_768/`，清单 `dl3dv_train_2k.txt` | ✅ 路径已改写 |
| DL3DV 960P | 齐 | `dl3dv/dl3dv_960_fs/`（test 清单供 06 号诊断） | ✅ |
| Hypersim | 457 场景 | `datasets/hypersim_fs/part0..3`，四份清单 139/143/161/162 条 | ✅ 路径已改写；758/769 轨迹（11 条短轨迹跳过） |
| BlendedMVS | 齐 | `datasets/blendedmvs_fs/`，清单 194 条 | ✅ 路径已改写，契约键已补 |
| G-Objaverse Human-Shape | 10324 物体、152 分片 | `datasets/gobjaverse_fs/group0..7` | 🟡 7 组完成；group2（分片 1,5,26,34,42,57,64,71,79,86,93,106,113,120,129,136,143,150,158）停在被终止时的 1327/1352，**剩 25 个物体** |
| UE / WildRGBD / MVHumanNet | 齐 | 已有产物 | ✅ 无旧路径 |

G-Objaverse 补跑（`23h` 的 `--skip-existing` 只处理剩余物体，约 20 s/个）：

```bash
cd /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code
B=/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4
nohup /data/hq-gsced-sc/hq_gsced_sc_qm54ret4/envs/twoxplat/bin/python finesplat/23h_prepare_gobjaverse.py \
  --src "$B/datasets/gobjaverse/data" --out "$B/datasets/gobjaverse_fs/group2" \
  --shards 1,5,26,34,42,57,64,71,79,86,93,106,113,120,129,136,143,150,158 \
  --bg-root "$B/dl3dv/dl3dv_960_fs/train" --bg-count 300 --depth-size 256 --skip-existing \
  > "$B/datasets/_convert_tmp/23h_group2.log" 2>&1 &
```

补完后 `08` 号的三个条件（8 份日志都有 Done、无 fail、产物数 = ok+warn）才成立；之后 07 号开训。

### 3.7 原始数据集补下（2026-12-27，全部写入共享盘）

迁移到共享盘后，未下完的原始数据统一补到 `$SHARE_ROOT/datasets` / `$SHARE_ROOT/dl3dv`，都在登录节点后台跑
（`ionice -c3`，让位给训练 IO）。四个任务 12-27 17:30 起同时在跑；**迁移 12-27 19:54 全部结束后已拉满**（WildRGB-D 当晚下完；4K 24 路 656 MB/s、ETA ≈15 h；MVHumanNet++ 12 路；ScanNet++ 按训练集 4 块 + val/test 共 5 路并行，yml 为 `_tools/chunk_*.yml`；整机入站实测 712 MB/s）：

| 数据集 | 落点 | 起法 | 12-27 起点与实测 | 预计 |
|---|---|---|---|---|
| **ScanNet++**（nvs_dslr + iphone，956 场景） | `datasets/scannetpp_raw/data` | 12 号 Run 的服务器段（官方脚本 + `_tools/download_scannetpp.local.yml`，`data_root` 已是共享盘） | 迁入 64 场景；TUM 单连接约 15–20 s/资产 | 体积【待实测】，官方默认包 1.5 TB |
| **MVHumanNet++**（main 续传 + depth + normal） | `datasets/mvhumannet_pp/raw` | `MVH_SETS="main depth normal" MVH_JOBS=4 bash dubai_h100/15_mvhumannet_download.sh run`，令牌读 `$HOME/.ms_token` | main 24 卷只有 0.36 TB（应为 1.11 TB），续传；单文件 40–78 MB/s | 剩余 ≈1.5 TB，约 6–10 h |
| **WildRGB-D**（剩余 10 类） | `datasets/wildrgbd/parts` | `WR_JOBS=4 bash dubai_h100/16_wildrgbd_download.sh run` | 36/46 类已齐，2.2/3.3 TB；实测 123 MB/s | ETA ≈ 2.5 h |
| **DL3DV-ALL-4K**（原始 zip，10,581 个） | `dl3dv/DL3DV-ALL-4K` | `14_download_dl3dv.py --repo 4K --out … --jobs 8`，外层 30 次重试（日志 `dl3dv/_logs/dl4k_*.log`） | HF 令牌在 `~/.cache/huggingface/token`，4K 仓已 Agree；39.9 TB | 按 120 MB/s ≈ 4 天 |

查进度：ScanNet++ 看 `datasets/scannetpp_logs/` 最新日志尾部与 `ls datasets/scannetpp_raw/data | wc -l`；
MVHumanNet++ `bash dubai_h100/15_mvhumannet_download.sh status`；WildRGB-D `bash dubai_h100/16_wildrgbd_download.sh status`；
4K 看日志里的 `[总]` 进度行。下完后的解压：MVHumanNet++ 分卷 `cat` 后 tarfile 解压（脚本待写），
WildRGB-D 用 `canada_h100/68` 号（`zip -s 0`，`envs/zipenv`），4K 若要转 768 预缩用 `finesplat/23b --2k` 同款路径（4K 档脚本待改）。

⚠️ **两个坑（12-27 实测）**：

- **后台进程会继承 ssh 的 stdin**：经 `ssh hq_h100 'bash -s'` 启动的脚本，若里面的下载命令用 `nohup … &` 起且没接管 stdin，
  子进程会把**脚本剩下的内容当输入吃掉**——MVHumanNet++ 起来后，同一脚本后面的 WildRGB-D / 4K 两段根本没执行，ssh 还挂着不返回。
  后台命令一律 `</dev/null`（需要喂 y 的用 `bash -c "echo y | exec …"` 包一层）。
- **半截 zip 不会被官方脚本重下**：ScanNet++ 官方脚本按文件名判断「已存在」就跳过，迁入的
  `data/1a8e0d78c0/iphone/depth.zip`（150 MB，有 `PK` 头但没有中央目录）直接让 `zipfile` 报 `File is not a zip file`。
  处置：删掉坏文件重跑；以后迁移中断的下载目录，先用 `zipfile.ZipFile(p).testzip()` 抽检。

### 3.8 ScanNet++ 转换（2026-12-29，`19_scannetpp_convert.sh` + `finesplat/23f_prepare_scannetpp.py`）

原始 956 场景已下齐（`datasets/scannetpp_raw/data/<scene_id>/iphone/`）。iPhone 的 `rgb.mkv`（1920×1440 @60fps）、
`rgb_mask.mkv`、`depth.bin`（256×192 LiDAR，4 字节长度 + LZ4 block）和 `pose_intrinsic_imu.json`（`aligned_pose`
c2w/OpenCV/米制 + 每帧 `intrinsic`）转成 E6-2 契约，产物 `datasets/scannetpp_fs`（口径见 `DATASETS.md` §5 与 `23f` 头注释）。
默认 `--frame-stride 10`（1,011 帧/场景）、`--rgb-width 1024`（预缩 1024×768）、`--erode-px 1`（256×192 网格）、
`--max-dist 10` m；深度 npy 保持原生 256×192 float16 射线距离。`nvs_test` 的 50 个场景官方无 `depth.bin`，
自动降级为 RGB-only（`depth_path=""`，只进 `test.txt`）；train/val 906 个场景全部有深度。
⚠️ **RGB 落盘规格（重要）**：默认 `--rgb-width 1024` → **1024×768**（4:3，JPEG q95），是为 768² 训练预缩的产物，
`opencv_cameras.json` 的 `w/h/fx/fy/cx/cy` 也按 1024×768 缩放。源 `iphone/rgb.mkv` 最高 **1920×1440**（不到 2K）。
以后训练 2K / 更高分辨率模型必须重导 RGB：`--rgb-width 1920`（或 `0`）+ **新的 `--out` 目录**（如 `datasets/scannetpp_fs_1920`），
不要复用现有 1024×768 的 `scannetpp_fs`（`--skip-existing` 会跳过）；重跑会同时重写 json 并按 `--rgb-width/1920` 重算 K。
深度 `depth/*.npy` 是 LiDAR 原生 256×192，与 RGB 预缩无关。详见 `canada_h100/DATASETS.md` §5。

```bash
# 单场景冒烟（~60 s / 场景）
SP_SHARDS=1 SP_LIMIT=1 bash dubai_h100/19_scannetpp_convert.sh run
tail -3 "$DATASETS_DIR/scannetpp_fs/_convert_tmp/23f_s0.log"
bash dubai_h100/19_scannetpp_convert.sh status

# 全量（16 分片、ionice -c3、后台；全部 Done 后 merge）
bash dubai_h100/19_scannetpp_convert.sh run
bash dubai_h100/19_scannetpp_convert.sh merge

# 已转换产物的一致性抽检（跨帧重投影，射线距离）
"$E6_2_PY" finesplat/23f_prepare_scannetpp.py --src "$DATASETS_DIR/scannetpp_raw/data" \
    --out "$DATASETS_DIR/scannetpp_fs" --audit 3
```

⚠️ 若服务器上的 `dubai_h100/_env.sh` 还是旧版（`DATA_SATA` 指 `/data/sata/...`、无 `SHARE_ROOT`），`19` 会误读本地盘上的
旧 64 场景副本；先核对 `grep SHARE_ROOT dubai_h100/_env.sh`（最新版默认 `/share_data`，2026-12-29 已在服务器同步）。
### 3.9 UE_3DGS_Render_002 上传（2026-12-30，`31_ue_3dgs_upload.sh`）

`D:\dataset\训练数据\UE_3DGS_Render_002`（原 `F:` 移动盘，12-30 移入；25 个 zip，**450.3 GiB**；24 个非空 + 1 个 22 B 空 zip `D65A5780_20261214_archive.zip`）直接传到
H100 共享盘 `datasets/ue_3dgs_render_002/parts/`。跳板机只是 SSH ProxyJump 转发，**不落盘，也不经过 v2rayN 代理（不耗 VPN 流量）**。
本机实测端到端约 **1.1–1.4 MB/s**（首个 172 MiB zip 用时 161 s；`Huawei-Guest` Wi-Fi 上行约 1.7 MB/s 封顶；4 路并发总 1.43 MB/s，无收益），
450 GiB 约需 **4–5 天**。脚本在 WSL 里跑单流 rsync（`--append-verify --partial`；按体积升序；空包跳过；`*.part` 可续传）。

```powershell
# 后台启动（Windows PowerShell，wsl.exe 常驻；日志在 dubai_h100/logs/，已被 .gitignore 的 *.log 忽略）
Start-Process wsl.exe -ArgumentList @('-e','bash','/mnt/c/code/media_code/dubai_h100/31_ue_3dgs_upload.sh') `
  -WindowStyle Hidden -RedirectStandardOutput 'C:\code\media_code\dubai_h100\logs\ue_3dgs_upload.out.log' `
  -RedirectStandardError 'C:\code\media_code\dubai_h100\logs\ue_3dgs_upload.err.log'

# 看进度（本机日志）
Get-Content C:\code\media_code\dubai_h100\logs\ue_3dgs_upload.out.log -Tail 20 -Encoding UTF8
# 看远端 .part 增长
wsl -e bash -lc 'ssh hq_h100 "ls -lh /share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4/datasets/ue_3dgs_render_002/parts | tail"'
```

> ⚠️ 日志是 UTF-8 无 BOM：Windows PowerShell 5.1 的 `Get-Content` 默认按 ANSI/GBK 读会显示乱码，加 `-Encoding UTF8`（或用 PowerShell 7 / VSCode 打开）即可；不是日志/数据坏了。
> 源目录 `D:\dataset\训练数据\UE_3DGS_Render_002`（原 `F:` 移动盘掉了，12-30 复制到 D:）：若源文件不见了，脚本会报「源文件不见了」并退出，已传的 `*.part` 保留；路径变了用 `UE_SRC=<新路径>` 重跑即可续传。
>
断线或关机后重跑同一条 `wsl -e bash .../31_ue_3dgs_upload.sh` 会自动从 `.part` 续传；脚本结束时逐个复核远端大小=本地大小后才写（启动时会先删旧标记）
`ue_3dgs_render_002/_UPLOAD_DONE`。数据为 1,636 case / 314,771 帧、2048² OPENCV、depth PNG 8-bit RGB（24-bit 打包）；
之后要训练可复用 `23i` / `14_ue_convert.sh`，但注意本批只有 33,885 帧带 `masks`（其余 `mask_path` 为空）。
### 3.10 MVHumanNet++ 解压与转换（2026-12-31，33/34 号 + finesplat/23k_prepare_mvhumannet.py）

下载 39/39 卷完成后，解压改为写登录节点本地盘 /data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/mvh_local/extracted
（NFS 实测 ~200 文件/s，本地盘 ~4600 文件/s ≈23×；源在本地盘，训练用的 RGB 由转换器落共享盘）。

    LOCAL=/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/mvh_local/extracted
    MVH_OUT=$LOCAL bash dubai_h100/33_mvhumannet_extract.sh run
    MVH_OUT=$LOCAL bash dubai_h100/33_mvhumannet_extract.sh status
    MVH_EXTRACT_DIR=$LOCAL MVH_SPLITS=train bash dubai_h100/34_mvhumannet_convert.sh run
    MVH_EXTRACT_DIR=$LOCAL MVH_SPLITS=train bash dubai_h100/34_mvhumannet_convert.sh merge

口径：每个 (id, frame) 时间点 = 一个场景（16 机位 16 帧，json frame_window_mode=random）；不能把整个 id 的 976 帧塞一个视频窗口
（窗口跨时间点姿态不一致）。RGB 默认 --rgb-size 768（1024² 预缩、K 同比缩放；2K 训练需从源重导）；深度默认 --depth-size 768
（1024² exr z → 射线距离，NEAREST 768）。实测：extrinsic=OpenCV world→camera、深度=平面 z（相邻机位重投影中位相对误差 0.0011–0.0035、88–96% <2%；
ray 0.005–0.006、c2w 0.017–0.070）→ 默认 --depth-semantics z。全量自动流水线：33 解压完成后 watcher 自动启动 34 run，16 分片结束自动 merge。
## 4. 训练注意事项（都是 2026-12-24 实际踩过的坑）

### 4.1 查作业：用户名不是登录名，作业在隐藏分区

- **在本机 PowerShell 运行 `.\dubai_h100\11_cluster_monitor.ps1`**。个人运行和排队作业置顶，接着显示全部可识别的训练历史、近期已结束的作业、其他可见作业和节点分配。
  - `-Watch -Interval 30` 用一条 SSH 连接每 30 秒刷新（默认 60 秒）。内容超过窗口高度时，用 **← / →** 或 **PageUp / PageDown** 翻页，**Home** 回首页。翻页只读本帧数据。
  - 默认查询最近 3 小时的 `sacct` 作业记录。用 `-History 24` 看一天，`-History 0` 关闭记账查询。训练目录的历史进度条不受这个时间范围限制。
  - `-Full` 展开权重、日志更新时间及其他排队作业。训练条表示已跑步数，颜色对应结果。没有训练步数的运行作业单独标注「时限已用」。
  - 运行状态来自 `squeue`。按作业号匹配到训练日志后显示步数和预计剩余时间。日志 10 分钟未更新时暂停估算。「未确认」表示缺少最终结果，跑到目标步数后仍可能在验收时失败。
  - 节点按每台 8 卡统计，停用节点不计入空闲整机。预计释放时间只参考可见作业的步速或时限，实际调度还取决于优先级和依赖。

  不需要在 WSL 里运行。Windows 自带的 PowerShell 默认禁止运行本地脚本，第一次会报「在此系统上禁止运行脚本」。
  执行一次下面这条即可（只对当前用户生效）：

  ```powershell
  Set-ExecutionPolicy -Scope CurrentUser Bypass            # 一次即可；之后 .\dubai_h100\11_cluster_monitor.ps1 直接运行
  ```

  ⚠️ 这里不能用 `RemoteSigned`：本机把 `C:\code\media_code` 这个目录判成了 Internet 区域（同级其它目录正常，原因未查明，
  注册表和文件标记里都没找到对应条目），`RemoteSigned` 会要求该目录下的脚本有数字签名，报「未对文件进行数字签名」。
  临时放行而不改设置的写法：`powershell -ExecutionPolicy Bypass -File .\dubai_h100\11_cluster_monitor.ps1`。
  ⚠️ 本目录的 `.ps1` 必须带 UTF-8 BOM 保存：Windows PowerShell 5.1 读无 BOM 的 UTF-8 会按本地编码解析，
  中文注释被读乱后直接报语法错误（PowerShell 7 不受影响，所以容易漏测）。
- **手动查时的两个坑**：① 本账号的作业在 Slurm 里**可能显示为 `00950754`，也可能显示为 `hq_gsced_sc_qm54ret4`**
  （12-24 两个名字都出现过），所以两个都要查；② 作业在隐藏分区，`squeue -j <作业号>` 会报
  `Invalid job id specified`，这不代表作业结束；`sacctmgr` 对新名字也查不到。要看自己的作业：

  ```bash
  squeue -h -t R,PD -o "%i|%u|%j|%T|%M|%l|%b|%N|%r" | grep -E "00950754|hq_gsced"   # 我的运行 + 排队作业
  squeue -u 00950754 -o "%.10i %.14j %.3t %.10M %.10l %R"; squeue -u hq_gsced_sc_qm54ret4 -o "%.10i %.14j %.3t %.10M %.10l %R"
  for u in 00950754 hq_gsced_sc_qm54ret4; do sacct -u $u -S $(date +%F) -X -o JobID,JobName%20,State,Elapsed,ExitCode; done   # sacct 一次只认一个名字
  ```

- 判断作业是否活着，看作业输出文件是否在更新、训练进程是否存在：

  ```bash
  ls -t $E6_2_BASE/logs/e6_2_formal_*.out | head -1 | xargs tail -3
  pgrep -fc 13_exp448_train.py
  ```

### 4.2 提交作业

- **一律经 `07` 号提交**，或手动提交前先 `export` 两个定位变量，否则作业脚本在 Slurm 的 spool 副本里找不到
  `_env.sh`，`ok / warn / die` 三个函数未定义（日志出现 `ok: command not found`，出错时不会停）。
  ⚠️ 变量只能在 shell 里 `export`、`sbatch` 用纯 `--export=ALL`；`--export=ALL,DUBAI_DIR=...` 这种写法在本集群
  会被 Held（见下方 ①）：

  ```bash
  cd "$E6_2_BASE/logs" && export DUBAI_MC=/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code DUBAI_DIR=/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/code/media_code/dubai_h100 \
    && sbatch --export=ALL "$DUBAI_DIR/05_e6_2_formal_job.bash"
  ```

- **必须带 `--time`**（本目录 `.bash` 都已写好），不带会被拒。`sbatch --test-only` 在这个集群固定误报
  `Unable to contact slurm controller`，不能用它判断能否提交。
- 作业输出 `%x_%j.out` 落在**提交时所在目录**，所以在 `$E6_2_BASE/logs` 下提交。
- 🔴 **2026-12-25 作业 FAILED 事件，根因见 §3.4：`/data` 与 `/data/sata` 是节点本地盘，作业落到 h100a011 以外的
  节点就找不到代码 / Python / 数据、写不出日志。** 当天的探针、A1 正式、闸门 1 全因此失败；落在 a011 的
  A2 正式与 A1 冒烟正常。此前两种解释（「排队即 FAILED」、「环境变量没传」）都是误判，已删除。
  保留的纪律：
  ① 作业脚本自带定位变量（`stage1_e6_2_r0/logs/job_wrappers/*.sh`：shebang + `#SBATCH` 头 + `export DUBAI_*` + `exec`），
  不依赖 `--export=ALL` 的环境继承；`--export=ALL,VAR=val` 与 `--export=NONE` 在本集群会被 Held，不要用。
  ② 普通账号不能 `--nodelist` / `--exclude`（插件拒绝）；在共享存储到位前，只能在 h100a011 有空卡时提交。
  ③ a059 节点 2026-12-25 因数据盘硬件故障排空（供应商处理中）。
  `free_gpu_max`（`_env.sh`）与 `13` 号的 `E6_2_A1_WAIT_IDLE=1`、`15` 号是「等空卡再提交」的可选工具，默认不用。

### 4.3 训练进行中

- **不要改** `finesplat/13_exp448_train.py`、`12d`、训练用的 yaml，以及本目录脚本。sbatch 用的是提交时的副本，
  改了不影响当前作业，但会让自动续提的下一段用上不同的代码；`repo_fp` 变化就是这种信号。
- 日志：`$E6_2_BASE/formal_<段>_8gpu_b<BATCH>/formal_<时间>.log`；权重每 2000 步一档在同级 `ckpt_formal/`。
  作业脚本每 30 分钟打印一次最新 step，日志超过 15 分钟没更新会给出警告。
- 作业未跑满且以正常方式中断（到时限、被 `scancel`）时，脚本会自动以 `E6_2_RESUME=1` 续提。手动续跑：

  ```bash
  cd "$E6_2_BASE/logs" && sbatch --export=ALL,E6_2_STAGE=A2,E6_2_RESUME=1,DUBAI_MC=...,DUBAI_DIR=... "$DUBAI_DIR/05_e6_2_formal_job.bash"
  ```

  续跑前先看 `formal_*/run_status_formal.txt` 里的 `finished` 和 `latest`。
- 登录节点 `nvidia-smi` 不可用，**不要用 `E6_2_DIRECT=1`**（登录节点直跑模式），07 号会直接拒绝。
- 连接：跳板机对来源 IP 有惩罚机制，几次握手超时后会被拒约 10 分钟。盯训练用 `nohup … &` 加隔段时间查日志，
  不要高频新建 ssh 连接。

### 4.4 用 TensorBoard 看曲线

训练把事件写在 `$E6_2_BASE/formal_<段>_8gpu_b<BATCH>/tb/`。环境里的 `tensorboard` 启动脚本指向迁移前的路径，
要用环境的 python 直接运行它（服务器上只监听本机回环地址，再从本机转发端口）：

最省事的做法是在服务器上运行 `bash dubai_h100/10_tensorboard.sh`（`TB_DIR=` / `PORT=` 可改），它会在后台启动并打印
本机要执行的转发命令。手动步骤如下：

```bash
# ① 服务器上启动（登录节点，后台）
E=/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/envs/twoxplat
O=/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/stage1_e6_2_r0/formal_A2_8gpu_b1
nohup $E/bin/python $E/bin/tensorboard --logdir "$O/tb" --host 127.0.0.1 --port 6006 \
  > /data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/stage1_e6_2_r0/logs/tensorboard_6006.log 2>&1 &
```

```powershell
# ② 本机 PowerShell：经 hq_h100（自动走跳板）把本机 6006 转到服务器 6006，窗口保持运行
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L 6006:127.0.0.1:6006 hq_h100
```

然后浏览器打开 `http://127.0.0.1:6006`。看完后 Ctrl+C 关掉本机的转发，并在服务器上 `pkill -f "tensorboard.*6006"`。

### 4.5 读日志时注意

- A2 段是 depth-only 对照臂，日志里 `loss` 的构成与 A 段不同，不要跨段直接比总损失。
- 四源清单里 G-Objaverse 的深度是规范化尺度、Hypersim / DL3DV 是米制，`depth_mae_m` 可能混合了两种口径
  （12-24 A2 日志约 5.27，而只含 DL3DV 的冒烟为 0）。**这个解释尚未核实**，用该指标下结论前先确认统计方式。
- 复用迁移前的旧产物（旧 yaml、旧清单、旧 json）前，先对它所在目录跑一遍 `09` 号，否则里面的绝对路径找不到文件。

## 5. 排错

| 现象 | 原因 | 处理 |
|---|---|---|
| `ssh hq_h100` 卡在第一跳后超时 | VPS 不可达或 VPS 到 H100 的链路断了 | `ssh hq_jump hostname` 单独测第一跳；两跳分别通了再看第二跳 |
| `hq_h100: Permission denied (publickey)` | key 路径错或权限过开 | `ssh -G hq_h100 \| findstr identityfile`，再按 2.1 修权限 |
| `ssh 69.48.159.15` 超时 | 直连不在白名单 | 用 `ssh hq_h100` |
| `ssh h100` / `ssh 加研H100服务器` 报 `Permission denied (publickey)` | 旧账号 `00950754` 已停用 | 改用 `hq_h100` |
| `ssh hq_jump` 要密码 | VPS 上没有本机公钥 | 按 2.3 末尾的命令重装 |
| `ssh` 提示 `UNPROTECTED PRIVATE KEY FILE` | 私钥权限过开 | 按 2.1 执行 `icacls` |
| `ssh hq_jump` / `ssh hq_h100` 报 `Not allowed at this time` 或握手阶段 `Connection closed` | 跳板机 sshd 9.9 默认开启来源惩罚（PerSourcePenalties）：本机出口 IP 有过「超过登录宽限时间」的连接后被临时拒绝，上限约 10 分钟 | 等几分钟再连，期间不要连续重试；长任务用 `nohup … &` 启动后隔段时间查日志，减少新建连接 |
| `ssh -v` 显示 `SSH2_MSG_KEXINIT sent` 后 `Connection timed out`，`ping` 正常 | 本机到跳板机的路径 MTU 变小（2026-12-29 复核：1372+28 字节能通、1373+28 字节报「需要拆分数据包」，即路径 MTU=1400；1500 字节被丢），跳板机发回的握手大包过不去。会连带触发上一条的来源惩罚 | 先跑 `.\dubai_h100\28_fix_path_mtu.ps1` 看生效值与是否持久化；未持久化就用管理员 PowerShell 执行 `netsh interface ipv4 set subinterface "WLAN 2" mtu=1400 store=persistent`（或 `28_fix_path_mtu.ps1 -Apply`）。⚠️ 2026-12-29 实测：12-26 那次只写进了 ActiveStore，PersistentStore 为空，重启后会回 1500，所以必须确认脚本报「已生效且已持久化」。换网络或网卡后先 `ping -f -l 1372 65.49.231.154` 和 `-l 1373 …` 对比确认，再等惩罚期过后重连 |
| `squeue -u $USER` 为空，但作业明明在跑 | 作业在 Slurm 里显示的用户名可能是 `00950754` 或 `hq_gsced_sc_qm54ret4` | 用 11 号监控脚本，或两个名字都查一遍 |
| `squeue -j <作业号>` 报 `Invalid job id specified` | 作业在隐藏分区里，按作业号查不到，不代表作业已结束 | 以作业输出文件（`$E6_2_BASE/logs/*.out`）和训练进程为准 |

## 6. 与 `canada_h100/` 的关系

- `canada_h100/` 记录的是旧账号 `00950754` 那台机器的用法。2026-12-24 实测：在这台机器上
  `sacct -u 00950754` 报 `Invalid user id`，`/home/00950754`、`/data/00950754` 均不存在。
- 因此 `canada_h100/13`、`52`、`57`、`74` 号上传脚本（写死旧账号、直连地址、`/data/00950754/...` 目标）**不能直接用**。
  需要它们的功能时，在本目录按新路径重写，不要在旧目录里改路径凑合。
- 旧账号的数据与权重已于 2026-12-23 迁到本机（见 3.4）；迁移时正在运行的进程已被终止，
  旧脚本需按 3.4 处理路径后才能续跑。
