# SplatAnything 训练 —— 同事使用说明

> 账号 `00998658` · 2026-12-19 开通权限
> 只读权限由 `00950754` 通过 ACL 授予，**可随时撤销**。
> 配套文档：`HANDOVER_448_P8_GPP64_H100.md`（FineSplat 448/p8/gpp64 Stage-1 交接，与本文无关但同目录）

---

## 0. 先跑这三条确认权限通了

```bash
ls -la /data/00950754/handover/                                    # 交接文档 + 监控脚本
ls    /data/00950754/code/media_code/canada_h100/12_sa_train.sh    # 训练入口
ls -la /data/00950754/models/splatanything/                        # 权重（11 GB + 5 GB）
```

`ls /data/00950754/` 会 **Permission denied** —— 这是**故意的**，根目录只给了穿透权限（`--x`），
列不出里面有什么。你能访问的路径见 §1。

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
| `/data/00950754/` 本身 | **--x** | 只能穿透，**不能列目录** |

**只读区域不要试图写入**（会 Permission denied，且会污染别人的实验产物）。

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

## 3. ⚠️ Slurm 当前不可用（实测）

`12_sa_train.sh:31 slurm_ok()` 用 `timeout 15 sinfo` 探测。**2026-12-19 实测 Slurm 不可用**：

```
squeue: error: resolve_ctls_from_dns_srv: res_nsearch error: Unknown host
squeue: fatal: Could not establish a configuration source
```

脚本会**自动降级**（`12_sa_train.sh:74-75`）到 `12a_sa_train_noslurm.sh` 直接 torchrun。
但那条路要求**在管理员允许直接训练的节点上**——登录节点没有 GPU。

**开工前先确认**：
```bash
sinfo                      # 有输出 = Slurm 恢复
nvidia-smi                 # 登录节点能看到卡吗
```

---

## 4. 常用命令

```bash
cd /data/00950754/colleague_00998658/    # 改好的脚本副本

./12_sa_train.sh start                  # 8 卡 / 168h / 全参 / 25 万步
./12_sa_train.sh start 4 168h           # 4 卡
./12_sa_train.sh start 8 168h gshead    # 只训解码头（冒烟）
./12_sa_train.sh scene <场景目录>        # 指定单场景（默认轮转 examples/ 下 6 个）
./12_sa_train.sh ls                     # 我的训练任务
./12_sa_train.sh tail [JOBID]           # 跟日志
./12_sa_train.sh metrics [RUNDIR]       # 汇总各 rank 指标
./12_sa_train.sh stop [JOBID]           # 停止（不给 ID 就停全部）

# 监控（DCGM 主源）
python3 11_gpu_monitor.py               # 常驻，Ctrl-C 是唯一退出方式
python3 11_gpu_monitor.py --no-dcgm     # DCGM 拉不到时降级到纯 srun 采样
python3 11_gpu_monitor.py --once        # 单帧
```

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
setfacl -R -x u:$U /data/00950754/repos/SplatAnything
setfacl -R -x u:$U /data/00950754/repos/glm_src
setfacl -R -x u:$U /data/00950754/models/splatanything
setfacl -R -x u:$U /data/00950754/envs
setfacl -R -x u:$U /data/00950754/code/media_code/canada_h100
setfacl -x u:$U /data/00950754/code /data/00950754/code/media_code \
  /data/00950754/repos /data/00950754/models /data/00950754/handover \
  /data/00950754/.pip_cache /data/00950754/.torch_extensions \
  /data/00950754/colleague_$U /data/00950754
```
