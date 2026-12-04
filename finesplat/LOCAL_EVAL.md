# 本机评测环境（WSL2 / RTX 3090）

> 目的：把 FineSplat Stage-1 的原生评测搬到本机，做到**随时能跑、不排集群队**。
> 建立日期 2026-12-03。环境状态见本文件末尾「验收记录」。

## 为什么必须单独建 env

| 原因 | 说明 |
|---|---|
| torch 版本冲突 | 官方 MVP `requirements.txt` 钉 `torch==2.4.1+cu121`；本机 `finesplat` env 是 `2.8.0+cu128`。CUDA ABI 与 torch C++ ABI 不同，混装后已编译 kernel 直接崩。 |
| gsplat 包名冲突 | MVP 的 `rendering_cuda` 装出来**也叫 `gsplat`**（`1.5.3+hb`），会覆盖 PyPI 的 `gsplat 1.5.3`。而 `finesplat` env 正靠 PyPI 那个跑 Stage-2 / e2e 推理，覆盖掉会静默破坏另一个可用环境。 |

所以：**`mvp` env 独立建，`finesplat` env 一个字不动。**

## 与服务器的对齐目标（2026-12-03 实测）

| 项 | 服务器 `/data/00950754/envs/mvp` | 本机目标 | 状态 |
|---|---|---|---|
| Python | 3.11.18 | 3.11.18 | ✅ |
| torch | 2.4.1+cu121 | 2.4.1+cu121 | 待验证 |
| torchvision | 0.19.1+cu121 | 0.19.1+cu121 | 待验证 |
| gsplat | 1.5.3+hb（`direct_url` → `MVP/rendering_cuda`） | 同 | 待编译 |
| mvp_cuda | 0.1.0（`MVP/sh_cuda`） | 同 | 待编译 |
| MVP 源码 | commit `a2030d43cd40` | `a2030d43cd40` | ✅ 已一致 |
| FineSplat `metric_utils.py` | sha256 `29c4fd9c…` | 同 | ✅ 已一致 |
| FineSplat `dataset_utils.py` | sha256 `5c6ba5ae…` | 同 | ✅ 已一致 |
| GPU 算力 | sm_90（H100） | sm_86（3090） | ⚠️ 不同，见下方风险 |

## 一键搭建

```bash
# 全流程（幂等，可重复跑）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/40_setup_local_eval_env.sh

# 分阶段
wsl -d Ubuntu2404 -- bash .../40_setup_local_eval_env.sh --stage env     # 建 env + gcc + nvcc
wsl -d Ubuntu2404 -- bash .../40_setup_local_eval_env.sh --stage deps    # torch + requirements
wsl -d Ubuntu2404 -- bash .../40_setup_local_eval_env.sh --stage kernel  # 编 rendering_cuda + sh_cuda
wsl -d Ubuntu2404 -- bash .../40_setup_local_eval_env.sh --stage verify  # 探针 + smoke + 负例回归
```

### 两个绕不开的本机坑

1. **系统没有 gcc**。`/usr/bin/gcc`、`cc`、`make` 全都不存在，且 `sudo` 需要密码。
   解法：用 conda-forge 的 `gcc_linux-64=12` / `gxx_linux-64=12`，并显式设
   `CC` / `CXX` / `CUDAHOSTCXX` 指向 `x86_64-conda-linux-gnu-gcc`。
2. **不要装完整 `cuda-toolkit`**。实测 `conda install cuda-toolkit=12.1` 卡在求解
   12 分钟无进展（要拉 Nsight / cuBLAS / cuFFT 等一堆无关包，2GB+）。
   只装编译真正需要的四个：`cuda-nvcc cuda-cudart-dev cuda-crt cuda-nvtx`，
   几十秒完成。装完 nvcc 在 `envs/mvp/bin/nvcc`（12.1.66），头文件在
   `envs/mvp/include/`（注意**不是** `targets/x86_64-linux/include/`，与 12.8 布局不同）。

## 拉数据与权重

```bash
### ⚠️ 链路实测（2026-12-03，决定了拉取策略）

| 事实 | 数值 |
|---|---|
| WSL → h100 RTT | 147 ms |
| 丢包率 | 33% |
| 大块单流（`dd` 50MB） | ~17 MB/s ← 链路本身不慢 |
| rsync 单流传 1.53GB ckpt | **36 KB/s**（12 分钟只走 26MB） |
| 逐场景逐文件 tar | 1 小时只走 87MB |
| **分块并行 32 流** | **~1 MB/s**（比单流快 28 倍） |

**结论：瓶颈是「连接数 × RTT × 丢包」，不是带宽。** 单条 TCP 流在 33% 丢包下拥塞
窗口涨不上去，但多条流并行能把损失摊开。所有批量传输必须走分块并行。

### 场景数据

```bash
# 推荐：远端打包成整块 tar 再传（抗高 RTT）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/47_pull_scenes_blocks.sh

# 断点续传：直接重跑同一命令，已完成的场景会跳过
```

落点 `/home/velvet/datasets/dl3dv_480_fs/test/<sid>/{opencv_cameras.json, images_8/}`。
只取 `opencv_cameras.json` + `images_8/`，不含 `depth/`、`sparse/`。

31 场景合计约 2.5GB，`47_pull_scenes_blocks.sh` 会远端打包成整块 tar 再传，并做
场景级幂等（重跑跳过已完成的）。

> 曾试过两种更差的方案，记录以免重复踩坑：
> 逐场景 rsync（每次新建 SSH 连接，31 次握手）跑 1 小时一个场景都没落完；
> 单条 tar 长连接跑 1 小时走了 87MB 后整条流被丢包打断。
> 原因是 147ms RTT 下每次小文件往返的成本被放大，而长连接在 33% 丢包下会被重置。

### 权重：**先瘦身再拉**

完整 ckpt 4.98GB/份，但评测器只读 `ck['ema']` 与 `param_update_step`。实测构成：

| 字段 | 大小 | 评测是否使用 |
|---|---|---|
| `model` | 1.593 GB | ❌ |
| `ema` | 1.593 GB | ✅ |
| `optimizer` | 极小（本配置状态在 model 内） | ❌ |
| `lr_scheduler` / step | 忽略不计 | step ✅ |

```bash
# 1) 服务器上导出精简版（4.98GB → 1.53GB，省 69%）
scp finesplat/45_export_eval_ckpt.py h100:/tmp/
ssh h100 '/data/00950754/envs/mvp/bin/python /tmp/45_export_eval_ckpt.py \
  --src /data/sata/00950754/stage1_formal/ckpt_1a/ckpt_0000000000012000.pt \
  --out /data/sata/00950754/stage1_formal/ckpt_1a_ema/ckpt_0000000000012000_ema.pt'

# 2) 分块并行拉到本机（自动 sha256 对拍）
REMOTE=/data/sata/00950754/stage1_formal/ckpt_1a_ema/ckpt_0000000000012000_ema.pt \
DEST_DIR=/home/velvet/ckpt/stage1_1a_ema PARTS=32 JOBS=32 \
  bash /mnt/c/code/media_code/finesplat/46_parallel_pull.sh
```

**精简版已过自一致门**（2026-12-03 服务器 CPU 侧实测：`ckpt.ema` 228 键与
`model.state_dict()` 逐键同形，PASS）。

### ⚠️ 精简版的身份链

导出改写了文件字节，**hash 必然与原 ckpt 不同**。精简文件里的 `_export` 字段记录了
源文件的路径、大小、`sha256_partial`（与评测器同算法）与被丢弃字段。任何引用本机
数字的报告都必须同时带上这个源 hash，否则无法回溯到训练产物。

---

## 跑评测

```bash
wsl -d Ubuntu2404 -- bash -lc '
source ~/miniconda3/etc/profile.d/conda.sh && conda activate mvp
cd /mnt/c/code/media_code/finesplat
python evaluate_stage1_native.py \
  --repo /mnt/c/code/MVP \
  --fs-repo /home/velvet/repos/FineSplat \
  --config configs/stage1/app_backbone_pretrain.server.yaml \
  --ckpt /home/velvet/ckpt/stage1_1a_ema/ckpt_0000000000012000_ema.pt \
  --data-root /home/velvet/datasets/dl3dv_480_fs \
  --scene-set monitor31 --views 6 --strict \
  --out-base /home/velvet/output/stage1_eval_local
'
```

首次先跑 2 场景冒烟（不要 `--strict`，否则 2/31 会直接判失败，这是设计如此）：

```bash
... --limit 2 --out-base /home/velvet/output/stage1_eval_smoke
```

判据看 `report.json` 的 `status`、`complete_protocol`、`aggregate`。

## ⚠️ 交叉验证（不可跳过）

### 已完成的单场景对拍（2026-12-03，决定性）

同一份 5K 精简 ckpt、同一场景 `032dee9fb0a8bc1b…`：

| | 服务器 H100（sm_90） | 本机 3090（sm_86） |
|---|---|---|
| PSNR | **14.286502838134766** | **14.286** |

**三位小数完全吻合。** 这排除了最核心的担忧：sm_90 与 sm_86 的 gsplat kernel 数值
行为一致，本机能复现服务器数字。全量 31 场景跑完后需重做一次完整对拍。

### 全量对拍判据

| ckpt | 服务器 PSNR（`stage1_eval_native_v2/6v`） |
|---|---|
| 5K | 13.978 |
| 10K | 14.628 |
| 12K | 15.055 |

通过判据（三条同时满足）：
1. 每个 ckpt 的 mean PSNR 差 `< 0.05 dB`
2. 31 个场景里 **≥29 个**的单场景差值符号与服务器一致
3. `flat_baseline_psnr` 与 `grad_energy_ratio` 也在同量级（不是只看 PSNR）

不通过 → 本机数字只能做**同机内部**的 ckpt 相对比较，**禁止**与服务器表格混用。
这条与 `STAGE1_EXECUTION_PLAN.md` 的 W2 同源：测试必须能检出错误版本。

### ⚠️ 一个容易误判的现象

单场景对拍时 PSNR 14.286 **低于** flat 基线 15.549。这不是本机 bug —— 服务器同一
场景同样是 14.2865，说明这是 5K 权重的真实状态（渲染还不如"填平均色"）。报告里的
`[WARN render near-flat]` 就是这个意思，不能据此判断环境有问题。

## 验收记录

- [x] `mvp` env 建成，python 3.11.18
- [x] torch 2.4.1+cu121，`cuda.is_available()` True（RTX 3090, cap 8.6）
- [x] `rendering_cuda` 编译通过（gsplat 1.5.3+hb, fork f4c0fab），`sh_degree_opacity` 在签名里
- [x] `sh_cuda` 编译通过，`spherical_harmonics_opacity` 可 import 并能算出有限值
- [x] `27_gsplat_gpu_smoke.py` 输出 `GS_SMOKE_OK`（真 render + backward）
- [x] `test_eval_native.py` **49/49** 通过
- [x] 模型与服务器同构：params `382,942,760`、state_dict **228** 键、
      prope grid **stage2 (28,28) / stage3 (14,14)**
- [x] 应用服务器 `[stage1-repro]` 补丁（Prope 网格参数化），否则网格为硬编码
      480×256 的 (30,16)/(15,8)，与 224 输入不匹配
- [x] 1 场景真实出数，与服务器同场景吻合到 3 位小数
- [ ] 31 场景数据到位
- [ ] 3 份 ckpt 到位
- [ ] 31 场景 × 3 ckpt 完整交叉验证通过

## 脚本清单

| 编号 | 用途 |
|---|---|
| `40_setup_local_eval_env.sh` | 一键建 env（分 env/deps/kernel/verify 四阶段，幂等） |
| `41_probe_local_env.py` | 能力探针：gsplat fork / sh_cuda / 模型构建 |
| `42_build_kernels_local.sh` | 编译 `rendering_cuda` + `sh_cuda` |
| `43_install_deps_local.sh` | 装 MVP 剩余依赖（跳过已装 torch） |
| `44_verify_local_env.sh` | 探针 + GPU smoke + 负例回归三连 |
| `45_export_eval_ckpt.py` | 服务器侧导出精简 ckpt（只留 ema） |
| `46_parallel_pull.sh` | 分块并行拉文件（sha256 对拍） |
| `47_pull_scenes_blocks.sh` | 拉场景（远端打包整块） |
| `48_patch_and_concat.sh` | 补齐缺失块 → 拼接 → 校验 |
| `49_rescue_part.sh` | 单块反复失败时细粒度重传（再切 12 子块） |

## 已踩的坑（按环境/链路/工具分类）

**环境**
- 系统无 `gcc`/`cc`/`make`，`sudo` 要密码 → 用 conda `gcc_linux-64=12`，显式设
  `CC`/`CXX`/`CUDAHOSTCXX`，否则 torch 报 `which /bin/x86_64-conda-linux-gnu-g++`
  找不到（路径被拼成 `/bin/...`）。
- 完整 `cuda-toolkit=12.1` 求解 12 分钟无进展（要拉 Nsight/cuBLAS 全套 2GB+）。
  只装 `cuda-nvcc cuda-cudart-dev cuda-crt cuda-nvtx` 几十秒完成。
- `sh_cuda` 编译报 `cusparse.h: No such file` —— torch 的 `CUDAContextLight.h` 需要
  数学库头文件。补 `libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev
  libcufft-dev`。
- 12.1 的头文件在 `envs/mvp/include/`（**不是** 12.8 的
  `targets/x86_64-linux/include/`），布局不同，别照抄旧笔记。

**链路**
- RTT 147ms、丢包 33%。**瓶颈是连接数×RTT，不是带宽**（`dd` 50MB 只需 3s）。
- 单流 rsync 传 ckpt 只有 36 KB/s；32 流并行约 1 MB/s（快 28 倍）。
- 偶发某一块反复失败（实测 part.002 整块 8 分钟只走 1MB），改切 12 个子块并行。

**工具**
- `wsl -d Ubuntu2404 -- bash -lc '<多行脚本>'` 里 `$var` 会被吞成空值
  （`$E`/`$s`/`$HOME` 都遇到过）→ 多行逻辑一律写成 `.sh` 文件再 `bash` 执行。
- `pkill -f "字串"` 会匹配到调用它的脚本自身（命令行含同一字串），把人自己杀掉。
- Git Bash 会把 `REMOTE=/data/...` 当成本地路径前缀 → 通过写死的 `.sh` 里
  `export` 传参，别在命令行直接赋 `/data/...`。

---

## ✅ 交叉验证完成（2026-12-03，5K 全量 31 场景）

用同一份 5K 精简 ckpt、同一 fixture、同 31 场景，本机与服务器逐项对拍：

| 指标 | 本机 3090 | 服务器 H100 | 差异 |
|---|---|---|---|
| PSNR mean | 13.977745 | 13.977747 | **−0.0000014** |
| SSIM mean | 0.344976 | 0.344976 | 0.000000 |
| LPIPS mean | 0.842743 | 0.842745 | −0.000002 |
| flat 基线 PSNR | 13.453801 | 13.453801 | 0.000000 |
| render-vs-GT corr | 0.442765 | 0.442766 | −0.000001 |
| grad energy ratio | 0.042596 | 0.042596 | 0.000000 |
| raw min / max | 0.117095 / 0.959667 | 0.117095 / 0.959668 | ~1e-6 |
| **逐场景 max PSNR 差** | | | **0.00002003** |
| **逐场景 mean PSNR 差** | | | **0.00000698** |
| 符号一致 | | | **31 / 31** |
| 推理耗时 | 20.8 s | 20.8 s | 一致 |

三条判据全 PASS。结论：**本机可以出正式数字**，sm_86 与 sm_90 的 gsplat 差异仅
在 1e-5 dB 的浮点舍入量级，不构成测量学差异。

对拍脚本 `56_compare_reports.py`（返回码 0=通过），报告来自
`stage1_eval_native_v2/6v/ckpt_*_/run_*/report.json`。

## 本机与服务器的一致性来源

三者缺一不可，缺任何一个都会导致数字不可比：

1. **MVP 源码补丁**：服务器的 `[stage1-repro]` 补丁把 Prope 网格参数化。不打补丁
   公开版是硬编码 480×256 的 (30,16)/(15,8)，与 224 输入不匹配。
2. **gsplat 来源**：必须是 `MVP/rendering_cuda`（Gynjn fork, commit f4c0fab,
   包名 `gsplat 1.5.3+hb`），不是 PyPI 版、不是 QitaoZhao fork。
3. **FineSplat utils**：`metric_utils.py` / `dataset_utils.py` 与服务器 sha256 一致
   （`29c4fd9c…` / `5c6ba5ae…`）。

## 日常用法（环境已就绪）

```bash
# 单份 ckpt，31 场景，约 20 秒
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/55_eval_local_31.sh

# 指定别的 ckpt
CKPT=/home/velvet/ckpt/stage1_1a_ema/ckpt_0000000000012000_ema.pt \
LABEL=ckpt_12000_ema \
  wsl -d Ubuntu2404 -- bash .../55_eval_local_31.sh

# 与服务器对拍
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/_run_compare.sh
```

输出落 `/home/velvet/output/stage1_eval_local/6v/<label>/run_*/`，含 `report.json`、
逐场景 `metrics.json` / `diagnostics.json` / `rendering/*.png` / `target/*.png`。

---

## Context 数量扫描（2026-12-04，判收敛）

### 为什么做

6v 全量 PSNR 上升只能说明"同样输入下更好"，不能区分两件事：
1. 模型先验/几何理解变强（真收敛方向）；
2. 只是更会吃额外视角（可能是拟合）。

用不同数量的 context 渲染**同一批 target**（8 帧不裁），若少视角也同步改善，
就是先验在变强；若只有 6 视角改善，则要警惕。

### 约束

- `mvp.py:408` 用 `g = v // self.group_size`，`group_size=2`，**ctx 必须为偶数**。
- 只取 2/4/6；ctx 从 `eval_ctx6_tgt8.json` 的 context 顺序里取前 N 个，
  target 始终完整 8 帧，因此不同 N 的 PSNR 可直接相减。
- 复用 `eval_one_scene`，与正式评测同一条数值路径（已用 ctx6 = 13.977745
  与正式报告**逐位相同**验证过）。

### 结果（31 场景全量）

| ctx | 5K | 10K | 12K | 10K−5K | 12K−10K |
|---|---|---|---|---|---|
| 2 | 11.9668 | 12.2443 | 12.4552 | **+0.2776** | **+0.2108** |
| 4 | 13.9048 | 14.2841 | 14.6934 | **+0.3794** | **+0.4093** |
| 6 | 13.9777 | 14.6279 | 15.0545 | **+0.6501** | **+0.4266** |

边际增益（饱和判断）：

| | ctx2→ctx4 | ctx4→ctx6 |
|---|---|---|
| 5K | +1.9380 | **+0.0730** |
| 10K | +2.0398 | **+0.3437** |
| 12K | +2.2382 | +0.3611 |

逐场景配对差（有多少场景上升 / 下降）：

| 区间 | ctx2 | ctx4 | ctx6 |
|---|---|---|---|
| 5K→10K | 20↑ 11↓ | 23↑ 8↓ | 26↑ 5↓ |
| 10K→12K | 23↑ 8↓ | **29↑ 2↓** | **29↑ 2↓** |

### 判读

- **ctx2 每一段都在涨**（5K→10K +0.278，10K→12K +0.211）→ 不是只靠更多视角，
  像素/几何先验在变强。这是收敛的正面证据。
- 5K 的 ctx4→ctx6 几乎为零（+0.073），10K/12K 稳定在 +0.34~0.36 →
  5K 时第三个视角对几乎无增量（先验太弱，多给视角也无用）；
  10K 起能把额外视角用起来，说明表征能力提升。
- **10K→12K 的改善变"平权"**：ctx2 +0.21、ctx4 +0.41、ctx6 +0.43，三档同步；
  且 ctx4/ctx6 各 29/31 场景上升、仅 2 个下降（5K→10K 时还是 23↑8↓/26↑5↓）。
  说明这一段的提升不是靠个别场景或单一视角数拉动，是整体质量上移。
  少视角/多视角增益比从 0.43 升到 0.49，先验占比在增大，方向健康。
- 绝对质量仍低但改善明确：ctx6 相对 flat 基线的增益从 5K 的 −0.09（**仍低于基线**）
  → 10K +1.17 → 12K +1.60。near-flat 场景数 7 → 7 → **1**。
  不过 12K 的 PSNR 15.05 对 224px 图像而言仍属偏低，谈"收敛"只能是
  **趋势层面**，不是"已训好"；且最终判据仍是同协议对比官方权重。

### 脚本

- `58_ctx_scan.py`：扫描主体（复用 `build_model`/`load_ema_weights`/`eval_one_scene`）
- `59_compare_ctxscan.py`：两 ckpt 对比 + 逐场景配对差 + 判读提示
- 输出 `~/output/stage1_eval_local/ctxscan/<label>/{ctx2,ctx4,ctx6}/<scene>/`

---

## 收敛判据的正确定义（重要，防止把 PSNR 上升当"收敛"）

PSNR 上升只说明渲染更像 GT，**不等于训练收敛**，更不等于"训好了能用"。
本机现在能提供的是第 1 条，第 2/3 条需要服务器侧日志，不能凭空断。

| 判据 | 现在有什么 | 结论 |
|---|---|---|
| ① 效果随步数单调改善，且改善来源是"先验变强"而非"吃更多视角" | 5K/10K/12K 的 ctx2/4/6 扫描，三点 | ✅ 改善成立；10K→12K 变"平权"（三档同步、29/31 场景升） |
| ② 训练损失/指标进入平台，学习率衰减到接近 0 | 只有 `curve.csv` 训练侧 psnr（25.66K 步 15.66），**未做平台判定** | ⚠️ 待判定 |
| ③ 与官方 `train/stage1_224res.pt` 同协议对比 | 官方权重未在本机评过 | ⚠️ 待做 |

### 当前训练实况（2026-12-04 02:20 北京时间 / 18:20 UTC）

- 正跑 `canada_h100/37_stage1_1a_resume_120k_job.bash` 的 r2 轮：
  `yaml/1a_r2_120k.yaml`，`train_steps=120000`、`stop_steps=120000`、
  `checkpoint_every=5000`。
- 实时到 **26,980 步**，日志 `logs/1a_r2.log` 仍在写入（`squeue` 为空是这集群的
  已知假象，判断存活看日志 mtime / `/proc/*/fd`，不要看 `squeue`）。
- 已有 ckpt：5K/10K/12K/15K/20K/25K（完整版），其中 5K/10K/12K/15K/20K/25K
  均已导出 ema 精简版在 `ckpt_1a_ema/`。

### 后续计划（拉一份评一份，不必等 120K）

按 5000 步间隔，每份精简 ckpt 约 1.5GB、链路约 45~60 分钟。建议节奏：

| ckpt | 价值 |
|---|---|
| 30K | 观察 25K→30K 是否延续 +0.4 dB/5K 步的增速 |
| 40K/50K | 判断增速是否衰减（真收敛应显著放缓） |
| 100K/120K | 与官方权重对比的终点 |

判"收敛"的信号应该是：**ctx6 的 5K 步增量从 +0.4 掉到 +0.05 量级，同时 ctx2 增量
先归零**（先验到顶），且 `curve.csv` 训练 psnr 曲线走平。如果 ctx6 还在涨但 ctx2
不动，那是在拟合训练视角分布，不是收敛。

### 汇报材料生成（60_make_showcase.py，2026-12-04）

领导展示用的一站式产物，输出到 `D:\output\results\finesplat_results\<日期>_stage1_showcase\`：

```
60_make_showcase.py --out <目录> --n-scenes-detail 0 --n-frames 3
```

| 产物 | 内容 |
|---|---|
| `index.html` | 单页汇报：KPI 卡 → 5 张图表 → 31 场景明细表 → 31 张单场景对照图 |
| `metrics_summary.csv` | 31 场景 × 各 ckpt 的 PSNR/SSIM/LPIPS（含 MEAN 行） |
| `figures/fig1` | PSNR 随步数曲线，带无内容基线与最优标记，15K 回落附原因说明 |
| `figures/fig2` | 逐场景分组柱状（最差/最好各 10 个） |
| `figures/fig3` | ctx2/4/6 收敛曲线 + 每 2 视角边际收益 |
| `figures/fig4` | 31 场景总览网格（GT 与各阶段并排） |
| `figures/fig5` | 增益分布直方图 |
| `figures/scenes/` | 每场景首/中/尾三帧 × (GT|各阶段|差值热图) |

**只读不重算**：所有图上数字直接取 `metrics.json` / `report.json`，与 CSV 同源，
避免"图上一个数、表里另一个数"。`--n-frames` 控制单场景取几帧（默认 3），
`--n-scenes-detail 0` 表示 31 个场景全出。

踩坑记录：
- `report.json` 的 `per_scene` 键是**纯 hash**，落盘目录名是 `000001_<hash>`，
  两套键直接互查会 KeyError；统一按 hash 建索引、序号另存。
- matplotlib 在 WSL 下要显式注册 `/mnt/c/Windows/Fonts/msyh.ttc`，否则中文全方块，
  且不会报错——出图前必须用 `FT2Font.get_char_index` 验字形，别只看"图生成了"。
- 三帧图行高不一致会让 `np.array_split` 对齐失败，切分后取最小行高再比较。

---

## ⚠️ 25K 是 r1 末次检查点的不稳定高点（2026-12-04 查证）

### 现象

8 份 ckpt 的 6v 全量 PSNR：

| step | 5K | 10K | 12K | 15K | 20K | 25K | 30K | 35K | 40K |
|---|---|---|---|---|---|---|---|---|---|
| PSNR | 13.98 | 14.63 | 15.05 | 14.38 | 15.88 | **17.23** | 15.06 | 15.84 | **18.17** |

25K 比相邻的 20K 高 1.35 dB、比 30K 高 2.17 dB，且 25K→30K 是 **31/31 场景全部下降**。
（40K 后来居上到 18.17，是 r2 的真实收敛结果，与 25K 性质不同，见下节结论。）

### 已排除的可能

| 假设 | 验证方法与结果 | 结论 |
|---|---|---|
| 评测脚本/环境出错 | 25K 重跑 → 17.230，与首次逐位一致（run hash 同为 `b70d3d92`） | ❌ 排除 |
| 权重文件拿错或损坏 | 按 `sha256_partial`(size+16MB 首尾) 比对，25K/30K/35K 三份 `_export.src_sha256_partial` 与服务器源文件**全 OK**；228 键齐全，`param_update_step` 正确 | ❌ 排除 |
| 学习率跳变 | ckpt 内 `optimizer.lr`：25K=1.83e-4 → 30K=1.75e-4 → 35K=1.65e-4；反推 cosine horizon 一致约 120K | ❌ 排除 |
| EMA 恢复失败 | `train_stage3.py:135` 有 `cur_train_step > 0` 保护，日志有 `resumed: keep EMA restored by auto_resume_job` | ❌ 排除 |
| 权重变动异常大 | 25K→30K 相对变化 0.127，**比 20K→25K 的 0.149 还小**；EMA 与 model 相对差稳定在 0.035~0.045 | ❌ 排除 |

> 注：第一次比对报 MISMATCH 是**我的比对代码写错**——把 `HEAD` 当成 1MB，实际
> `45_export_eval_ckpt.py:44` 是 `HEAD = 16 << 20`。按正确算法重跑全部 OK。

### 训练侧证据（决定性）

从 `logs/1a_formal.log`(r1) 与 `logs/1a_r2.log`(r2) 提取逐 step 训练 psnr：

| 区间 | 24.5K | 25.0K | 25.5K | 26.0K | 29.0K |
|---|---|---|---|---|---|
| 训练侧 psnr | 15.84 | 16.00 | **14.76**（r1 末尾） | 13.57（r2） | 14.89（r2） |

**r1 自己在 25.5K 就开始掉了**，不是 r2 resume 引入的。r2 从 25,001 起步，
到 25,257 骤降（16.14 → 13.81），此后缓慢回升到 14.9 量级。

### 结论与口径（2026-12-04 更新：40K 已出，r2 确认反超）

- 25K 是「LR 仍高（1.83e-4）、模型恰好处在较好状态」的采样运气，**不可作效果代表**。
- **40K 出来后结论明确反转**：r2 一路爬升，40K 达 **18.17 dB**，已超过 r1 稳定段
  末点 20K 的 15.88（+2.29 dB），也超过 25K 那个孤立高点的 17.23。
  逐场景 40K 优于 25K 是 **30/31**，优于 35K 是 **31/31**。
- 训练侧同步印证（r2 日志 2500 步分箱 psnr）：

| 区间 | 25–27.5K | 27.5–30K | 30–32.5K | 32.5–35K | 35–37.5K | 37.5–40K | 40–42.5K | 42.5–45K |
|---|---|---|---|---|---|---|---|---|
| 训练 psnr | 15.32 | 14.64 | 15.31 | 15.32 | 16.28 | 16.74 | 17.16 | 17.51 |

  从 35K 起单调抬升，与评测侧 35K→40K 的 +2.33 dB 同向，**不是评测口径漂移**。

- **35K→40K 的 +2.33 dB 与 25K 的跳幅接近，但性质相反**，判定依据是多个独立
  维度是否同向：corr 0.658→0.807、SSIM 0.372→0.448、LPIPS 0.712→0.607 三者同时
  改善；原始像素层面 MAE 0.123→0.089、梯度幅值 0.0077→0.0135（GT 为 0.0465，
  锐度从 GT 的 16.5% 提到 29.1%）；30/31 场景同时满足 corr↑ 且 MAE↓。
  而 25K 那次是孤立高点、随后 31/31 全降。**40K 是真实进步，25K 不是。**

- `60_make_showcase.py` 的 `SUSPECT_STEPS={25000}` 仍然保留——25K 依然不可作
  效果代表（它是 r1 末尾，续训即失去）。"稳定最优"现在自然落在 40K。
- 曲线说明里的判据已写成**自动判定**：跳幅 >1.5 dB 时检查 corr/SSIM/LPIPS 三项
  是否同向，只有 3/3 才措辞为"真实进步"，否则标"证据不足，按待核实处理"。
  这样以后新增检查点时不会重复把跳变当结论。

---

## 权重与增量更新（2026-12-04）

### 权重落点：`D:\output\model\finesplat\`

9 份 EMA 精简 ckpt（5K/10K/12K/15K/20K/25K/30K/35K/40K），每份 1.53GB，共 12.8GB。
从 WSL 侧路径是 `/mnt/d/output/model/finesplat/`，`torch.load` 一份约 3.8s，
与放在 Linux fs 上无实质差别（实测 D 盘顺序读 404MB/s），**不再占 C 盘/WSL 空间**。

迁移脚本 `_move_ckpt_to_d.sh`：先校验源文件大小精确匹配才动手，`cp` 到 `.part`
→ 校验 → `mv` 改名 → 删源。跨文件系统直接 `mv` 中途断掉会留下半截文件
（本次就踩到：D 盘留下 1.1GB 残缺 35K），所以必须走 cp+校验。

### 新增检查点后的更新流程（64_refresh_showcase.sh）

```bash
bash 64_refresh_showcase.sh                  # 只重画图表，约 11s
bash 64_refresh_showcase.sh --eval 45000     # 先评测 45K 再重画
```

**为什么不再每次重画全部图**：单场景大图 31 张 × (GT + 9 阶段 + 差值) 是全流程
最慢的环节（约 4–5 分钟），但它只跟"有哪些阶段"和"渲染 PNG"有关。所以：

- **轻图每次刷新**（11s 全流程）：曲线、逐场景柱状、ctx 收敛、增益分布、总览网格
- **单场景大图按需重建**：文件名改为**只由场景 hash 决定**（`scene_<hash8>.png`），
  不再带排名。排名会随新增检查点变化，写进文件名会导致每次更新全部重命名，
  既无法复用也无法增量清理。排名只进图内标题和 HTML 文案。
- `--only charts` 复用已有场景图；`--only all`（默认）全量重画。

**⚠️ 复用必须校验阶段清单**：文件名只由 hash 决定，意味着新增检查点后文件名照样
能命中，但旧图里少画了新阶段——正文数字变 12 个、图里只有 10 列，读者会以为图在
支持正文，其实对不上。所以重画时写 `figures/scenes/_stages.json` 记录当时的阶段列表，
增量模式发现不一致就**自动升级为全量重画**并打印 `[warn]`。这个坑 2026-12-05 实际
踩到过（HTML chips 已有 50K/55K，图内还是到 45K），不是假设。

全量重画实测约 **90 秒**（31 场景 × 3 帧 × 12 列），比早期估计的 4–5 分钟快得多，
因为 `--only charts` 之外的重活只有 `fig_overview` 一张拼图。

---

## 45K 评测结果（2026-12-04 17:10）

| step | 5K | 10K | 12K | 15K | 20K | 25K | 30K | 35K | 40K | 45K |
|---|---|---|---|---|---|---|---|---|---|---|
| PSNR | 13.98 | 14.63 | 15.05 | 14.38 | 15.88 | 17.23⚠️ | 15.06 | 15.84 | 18.17 | **18.89** |
| SSIM | 0.345 | 0.353 | 0.356 | 0.328 | 0.373 | 0.401 | 0.366 | 0.372 | 0.448 | **0.488** |
| LPIPS | 0.843 | 0.820 | 0.819 | 0.781 | 0.797 | 0.712 | 0.769 | 0.712 | 0.607 | **0.524** |
| corr | 0.443 | 0.578 | 0.578 | 0.527 | 0.667 | 0.760 | 0.620 | 0.658 | 0.807 | **0.837** |
| grad | 0.043 | 0.068 | 0.080 | 0.314 | 0.103 | 0.169 | 0.108 | 0.203 | 0.272 | **0.342** |

**45K 是全阶段最优，五个质量维度同时改善**：PSNR +0.72、SSIM +0.041、LPIPS −0.084、
corr +0.030、锐度 0.272→0.342（GT 为 0.0465，锐度从 GT 的 29.1% 提到 36.6%）。
逐场景 **31/31 全部上升**（最差 +0.03，最好 +1.71），原始像素层面 26/31 场景
同时 corr↑ 且 MAE↓（0.089→0.083），无异常画面。

**增速已明显放缓，是趋向平台的信号**：35K→40K 为 +2.33，40K→45K 只有 +0.72。
训练侧同步印证——r2 日志 2500 步分箱 psnr：

| 区间 | 40–42.5K | 42.5–45K | 45–47.5K | 47.5–50K |
|---|---|---|---|---|
| 训练 psnr | 17.16 | 17.51 | 17.76 | 17.92 |

增量从 +0.35 降到 +0.25 再降到 +0.16，与评测侧同向衰减。

**但 ctx2 几乎没有提升**：13.00（40K）→ 13.32（45K），仍低于无内容基线 13.45。
增益全部来自多视角融合（4→6 视角从 +1.04 扩到 +1.26）。这说明**模型对单视角
先验的改善有限，能力主要体现在跨视角一致性上**——这是判断"是否收敛"和"端侧
单目能不能用"时必须分开的两件事，汇报时不要混为一谈。

**口径**：45K 是稳定段最高（"稳定最优"），25K 仍是 `SUSPECT_STEPS` 里的不稳定高点。
导出精简版时源 ckpt `sha256_partial` = `bc5c6765…`，导出后 = `026cdbc6…`，
下载完成校验一致。

**ctx 增益口径（重要）**：`66_diag_steps.py` 输出的 `gain_over_flat` 是相对
"GT 画面均值填充"基线的差值。45K 的三档为 ctx2 = −0.13、ctx4 = +4.18、ctx6 = +5.44，
**2 视角下始终为负**，说明单视角先验本身不足以战胜平均色填充；模型价值集中在
多视角一致性上。汇报"整体收敛"时必须与这一条分开讲。

---

## 50K / 55K 导出记录（2026-12-04 23:22）

服务器端用 `45_export_eval_ckpt.py` 逐个导出，两轮均正常（228 keys / 398,247,528 params）：

| step | 源 ckpt `sha256_partial` | 精简版 `sha256_partial` | 大小 |
|---|---|---|---|
| 50000 | `16848e86…` | `731025e8…` | 1,531,859,806 |
| 55000 | `4b547f2f…` | `ff40ce7f…` | 1,531,859,806 |

⚠️ 这两个哈希在下载完成后都要逐份核对，2026-12-04 那轮出现过 `scp` 静默截断
（4.96MB vs 20.57MB 源文件），**大文件不能只看"文件存在"就当成完整**。

下载实测：50K 用 44 分钟（约 554 KB/s），55K 用 47 分钟（约 520 KB/s），
16.7% 丢包下 48 并发 + 2MB 分块。两份下载完成后 `sha256_partial` 均与上表一致。

---

## 50K / 55K 评测结果（2026-12-05 01:00）

| step | 5K | 10K | 15K | 20K | 25K | 30K | 35K | 40K | 45K | 50K | 55K |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PSNR | 13.98 | 14.63 | 14.38 | 15.88 | 17.23⚠️ | 15.06 | 15.84 | 18.17 | 18.89 | 19.29 | **19.46** |
| SSIM | 0.345 | 0.353 | 0.328 | 0.373 | 0.401 | 0.366 | 0.372 | 0.448 | 0.488 | 0.510 | **0.520** |
| LPIPS | 0.843 | 0.820 | 0.781 | 0.797 | 0.712 | 0.769 | 0.712 | 0.607 | 0.524 | 0.480 | **0.458** |
| corr | 0.443 | 0.578 | 0.527 | 0.667 | 0.760 | 0.620 | 0.658 | 0.807 | 0.837 | 0.852 | **0.857** |
| grad | 0.043 | 0.068 | 0.314 | 0.103 | 0.169 | 0.108 | 0.203 | 0.271 | 0.342 | 0.407 | **0.432** |

**55K 仍是全阶段最优，五个维度继续同向改善**，但**增益在快速收窄**：

| 区间 | 35→40K | 40→45K | 45→50K | 50→55K |
|---|---|---|---|---|
| ΔPSNR | +2.33 | +0.72 | +0.40 | **+0.17** |
| 逐场景上升 | 31/31 | 31/31 | 30/31 | **25/31** |
| 逐场景区间 | +0.70~+4.12 | +0.03~+1.71 | −0.20~+1.01 | **−0.46~+0.71** |

这是最关键的变化：**50K→55K 首次出现 6 个场景下降**（此前 45K→50K 已有 1 个），
且下降幅度（−0.46）比上升幅度（+0.71）接近。逐场景方向从"全胜"变成"多数胜"，
说明**已经进入平台期**，继续训练的边际收益很低。

像素层面复核（首帧，31 场景）：55K 相对 50K **27/31 MAE 下降**、
**24/31 同时 MAE↓ 且 corr↑**，无全黑/全白/纯噪声，增益真实但微小（MAE 中位 −0.0025）。

**训练侧同步印证**（r2 日志 2500 步分箱 psnr）：

| 区间 | 47.5–50K | 50–52.5K | 52.5–55K | 55–57.5K |
|---|---|---|---|---|
| 训练 psnr | 17.90 | 18.30 | 18.35 | 18.52 |
| 增量 | +0.13 | +0.40 | +0.05 | +0.17 |

训练侧同样趋于平坦（+0.40 → +0.05 → +0.17 震荡），与评测侧一致。

**ctx 三档（相对"GT 均值填充"基线的增益）**：

| step | ctx2 | ctx4 | ctx6 |
|---|---|---|---|
| 40K | 13.00 (−0.46) | 17.13 (+3.67) | 18.17 (+4.72) |
| 45K | 13.32 (−0.13) | 17.63 (+4.18) | 18.89 (+5.44) |
| 50K | 13.09 (−0.37) | 17.83 (+4.38) | 19.29 (+5.84) |
| 55K | 12.90 (−0.55) | 17.99 (+4.54) | 19.46 (+6.01) |

**ctx2 从 40K 起就停在 13 附近震荡（13.00 / 13.32 / 13.09 / 12.90），17K 步训练毫无提升**，
且四档全部低于 13.45 的均值填充基线。三档增益之比从 40K 的 (0 : 3.67 : 4.72)
变成 55K 的 (0 : 4.54 : 6.01)——**全部收益都在多视角融合上，单视角先验没有变好**。
这个现象必须单独报：模型学的是"跨视角一致性求解"，不是"单图先验变强"。
若产品只能给单目输入，55K 相对 40K 的进步不成立。

⚠️ **口径坑**：`ctxscan/ctxscan_probe` 是 3 场景的探针（n=3、flat 基线 13.26），
不能与 31 场景的目录放在一起比大小。31 场景口径下 ctx2 全阶段最低是 **20K 的 11.84**，
不是 55K；55K 的 12.90 属于偏低位但不是最低。断言"最低/最高"前必须核 `n_scenes`。

**口径**：55K 为"稳定最优"，25K 仍是不稳定高点。**"已收敛"可以说**（增量 +0.17、
逐场景首现多数下降、训练侧同步平坦），但不应说"完全收敛"——50K→55K 仍是净上升，
需要 60K/65K 确认是否真正触底。


---

## 高丢包链路下载（2026-12-04 修订）

到 H100 的链路会随时间恶化，`_pull_chunked.sh` 的 16 并发在 62.5% 丢包下只有
**91 KB/s**，1461MB 要 4.4 小时。实测结论与之前一致：**瓶颈是连接数 × RTT × 丢包，
不是带宽**，所以并发越高越快，且近似线性：

| 并发 | 1 | 16 | 32 | 48 | 64 |
|---|---|---|---|---|---|
| 吞吐 | 2 KB/s | 155 KB/s | 156 KB/s | 366 KB/s | 401 KB/s |

（同一时段实测，链路 RTT 175ms、丢包 62.5%）

改用 `65_pull_ckpt.sh`：**48 并发 + 2MB 分块 + 12 次重试 + 断点续传**，实测
**440 KB/s**，约 55 分钟拉完。分块不能太小（256KB 时单块开销占比过高），
也不宜太大（6MB 块在 62.5% 丢包下单块很难一次传完、重试成本高）。

### 踩坑：漏写主机名会被 ssh 当成 hostname

```bash
# ❌ 错：没有主机名，ssh 把 "dd if=..." 整个当成了目标主机
ssh -n -o BatchMode=yes "dd if=$SRC bs=64k skip=100 count=50 2>/dev/null"
# → hostname contains invalid characters，rc=255，输出 0 字节

# ✅ 对
ssh -n -o BatchMode=yes h100 "dd if=$SRC bs=64k skip=100 count=50 2>/dev/null"
```

这个报错**很容易被误判成链路或并发问题**：现象是"后台并发全部 0 字节、耗时 0s"，
看起来像连接数超限。排查时先跑一次前台单连接并打印 stderr，比反复调并发数快得多。

另外 `dd skip` 用的是 64KB 块号，必须以 `文件大小 / 65536` 为上界（本文件 23375 块）；
`skip=70004` 已在文件末尾之外，会静默返回 0 字节，同样伪装成"链路失败"。




