# InstantGS 复现（WSL 本机）

> 手机端开发和构建见 [InstantGS Studio](InstantGS-Studio/README.md)，合入历史见 [逐项提交索引](InstantGS-Studio/MIGRATION.md)。本页记录 PC 端复现。

> 论文：*InstantGS: Redesigning 3D Gaussian Splatting for Subsecond Training*
> arXiv [2612.29510](https://arxiv.org/abs/2612.29510) · SNU（Jongyoon Kim, Jungdam Won）· 2026-12-17
> 官方仓：<https://github.com/jonggul2/InstantGS>（Apache-2.0）· 项目页 <https://jonggul2.github.io/instantgs/>

## ⚠️ 先说清定位：它不是 FineSplat 的替代品

| | FineSplat | InstantGS |
|---|---|---|
| 范式 | **前馈**，一次前向出高斯 | **逐场景优化**（明确不用预训练重建模型） |
| 预训练权重 | 必需 | 无 |
| 输入 | 10 视角、无位姿 | **COLMAP 位姿 + 稀疏点云** |
| 输出规模 | 256² PRoPE、8 段（端侧） | 0.8–1.5M 高斯 |
| 落地形态 | Kirin 9050 NPU 已跑通 | 纯手写 CUDA kernel，x86 Linux |

所以它**不解决** FineSplat 的痛点（10 视角稀疏、端侧算力），也走不了 Kirin 路线。
端侧可行性、工作量与耗时量级的评估见 [ONDEVICE_FEASIBILITY.md](ONDEVICE_FEASIBILITY.md)（2026-12-29），Kirin 9050 手机端实现与实测见 [APP_CHANGES_k9050.md](APP_CHANGES_k9050.md)。
它的真实价值：COLMAP 之后**秒级**出高斯（原版 3DGS 几十分钟）。适合当快速基线，或
放在数字人链路里替代"原版 3DGS 慢速优化"这一环。

## 官方数字（RTX 5090，本机 3090 必然不同）

| 方法 | 数据集 | 时间 (s) | PSNR | SSIM | LPIPS | FPS | N |
|---|---|---|---|---|---|---|---|
| InstantGS | Mip-NeRF360 | 0.60 | 27.32 | 0.822 | 0.217 | 6765 | 1.5M |
| | Tanks&Temples | 0.53 | 23.58 | 0.857 | 0.172 | 6810 | 0.8M |
| | Deep Blending | 0.31 | 30.22 | 0.910 | 0.252 | 11214 | 0.8M |
| InstantGS (Quality) | Mip-NeRF360 | 2.41 | 28.17 | 0.834 | 0.195 | 3683 | 3.3M |
| | Tanks&Temples | 1.91 | 24.66 | 0.874 | 0.146 | 3671 | 1.8M |
| | Deep Blending | 1.07 | 30.45 | 0.914 | 0.233 | 7567 | 1.6M |

⚠️ 引用口径三条：
1. 全部数字来自 **RTX 5090**，作者 Limitations 明写 "evaluation is limited to a single GPU platform"。
2. 训练时间**不含** structure tensor 预计算（`train.py` 单独报 `structure_tensor_time_sec`）。
3. 默认档（1000 步）在 Mip-NeRF360 / T&T 上 **PSNR 低于原版 3DGS**，只是 SSIM 最好；
   Quality 档（1600 步）才三项全优，但已不是亚秒。

## 本机环境（已核查满足官方硬约束）

| 项 | 官方要求 | 本机实测 | |
|---|---|---|---|
| OS | Linux | WSL2 Ubuntu 2404（6.18.33） | ✅ |
| compute capability | ≥ 8.0（Ampere+） | RTX 3090 = **8.6** | ✅ |
| 驱动 | ≥ 575 | **595.95** | ✅ |
| CUDA / PyTorch | 12.9 / 2.8 | conda env 自带，**无需系统 toolkit** | ✅ |
| Blackwell 专有指令 | — | grep 未见 `sm_100`/`tcgen05`/`wgmma`；`e4m3` 是自实现量化（`quantization.cuh` 自己 packExponent），非硬件 MXFP8 指令 | ✅ |

env 名 `instantgs`，**不要 clone 其它 env**：cuda-12.9 + torch 2.8 与 finesplat/mvp/umvp 的 ABI 不兼容。

## 脚本

| 脚本 | 作用 |
|---|---|
| `_env.sh` | 共享环境（代理/CA/conda/路径） |
| `00a_setup_env.sh` | WSL 从零建 env + 编译 CUDA 扩展与 viewer，含驱动/算力自检 |
| `01_download_data.sh` | 官方基准数据（`minimal` = tandt_db 682MB；`full` = 全量 17GB） |
| `03_convert_capture.sh` / `.py` | **自有 Remy 采集包 → InstantGS COLMAP 场景** |
| `02_train_single.sh` | 单场景训练 + 渲染，官方基准参数；`custom` 走自有数据 |
| `04_sweep_iters.sh` | 扫迭代数（定位收敛点用） |
| `05_convert_hisi.py` | **海思端侧数据 → InstantGS 场景**（OPENCV→PINHOLE + COLMAP 稀疏点） |
| `06_batch_hisi.sh` | 海思 34 case 批量，同时算 train/test 双口径 |

## ✅ 已跑通（2026-12-25，RTX 3090 / sm_86）

编译通过（`_instantgs` + `instantgs` 均可导入），**手写 kernel 在 sm_86 上无 Blackwell 依赖**。

### Remy 自有人像数据（40 帧，1439×1919）

| 指标 | 值 |
|---|---|
| test PSNR | **24.077 dB**（逐视角 24.13/26.78/24.59/21.81/23.07） |
| SSIM / LPIPS | 0.7731 / 0.1551 |
| train_time_sec | 2.972 s（不含 structure tensor 0.026 s） |
| 高斯数 / 显存 | 1,056,524 / 3.01 GiB |

### 海思端侧数据 v2（COLMAP 位姿，10 张 704²）

早先 `06_batch_hisi.sh` 跑的 32 例（只排除 case5/6）均值：**train 40.671 / test 14.777 dB**
（train_time 0.798 s，高斯 108K–784K）。其中含 5 例 COLMAP 位姿与采集位姿对不上
（case12/18/19/24/31），严格自检后的 26 例子集为 train 39.79 / test 15.77 dB。

**核心结论：train 40 dB / test 15–16 dB，差 24–26 dB —— 严重过拟合，零泛化。**
8 张训练视角能过拟合到 40 dB，留出视角只有 15–16 dB。
**逐场景优化在 10 视角稀疏输入下没有泛化能力**，这是方法范式决定的，调参救不了。

### ⚠️ 对比口径（不写清会误判）

三路同口径（8/2 切分、白底 704²、整图 PSNR）的 26 例配对结果见 [NOTES.md](NOTES.md) §6：

| 方法 | 输入视角 | 留出视角 |
|---|---|---|
| B005（8 视角重建，采集端位姿） | 25.42 | 20.70 |
| InstantGS（COLMAP 位姿） | 39.79 | 15.77 |
| B005 完整初始化 + InstantGS 精修 | 37.67 | 19.54 |

**即使给 InstantGS 真值位姿，它在留出视角上仍远不如前馈的 B005。**
→ **InstantGS 不适合 10 视角稀疏场景**，它的战场是 COLMAP 之后有充分覆盖的场景。
（早先把 InstantGS 的留出分 14.78 与 FineSplat 的输入自重建分 26–30 放在一起比，口径不对，已按上表更正。）

点云口径：**只用 COLMAP 自己的稀疏点**，不用 `*_stage1_recentered.ply`（307MB，
那是 FineSplat Stage-1 产物，拿它初始化等于让 InstantGS 吃对手的几何先验）。

## ⛔ 自伤事故：`rotmat2qvec` 只有对角项（2026-12-25）

**症状**：Remy 数据 PSNR 仅 15.89 dB，渲染糊成一片；加步数（1000→15000）**无效**。

**根因**：`rotmat2qvec` 的特征向量矩阵 K **只填了对角项，缺 6 个非对角项** →
`np.linalg.eigh` 拿到退化矩阵 → 所有非单位旋转都算成轴对齐伪四元数
（`images.txt` 里全是 `(0,0,0,1)`）。t 完全正确，只有 q 坏了，所以早期自检看不出来。

**⚠️ 这个 bug 源自 `som_human/01_convert_capture.py:41-52`，那份脚本有同样问题，
som_human 的 COLMAP 位姿产物需要复核。**

**修复后**：投影覆盖率 0–5% → 80–90%；PSNR **15.89 → 24.08 dB（+8.19）**。

**教训**：转换器的自检必须**从下游实际读取的产物回读**，不能用脚本自己的中间变量。
原自检用脚本自己的 w2c 矩阵算投影，位姿写错也照样 "depth>0 1.000" 全过 —— 这类自检是假的。
`03_convert_capture.py` / `05_convert_hisi.py` 已改为用 InstantGS 自己的
`read_extrinsics_binary` + `qvec2rotmat` 回读，并加四元数退化检测。

## 用自有数据（推荐路径，不下 13GB 官方集）

采集包（Remy 标准包）→ `03_convert_capture.sh`：

```
RAW_DIR/{transforms.json, image/*.heic, pcd.ply}
```

**为什么不能直接用 `som_human/01_convert_capture.py`**：那个输出 COLMAP **txt**
（D-3DGS 读 txt），而 InstantGS 的 `utils/colmap.py` **只有 `read_*_binary`**，
且 `sparse_directory()` 明确找 `sparse/0/images.bin`（`utils/colmap.py:27-30`）。
所以 `03_convert_capture.py` 沿用同一套去畸变/位姿逻辑，末尾多一步
`colmap model_converter --output_type BIN`。

位姿约定（沿用 2026-10-13 实测判定）：`transform_matrix` = **c2w，OpenGL 相机系**
→ OpenCV w2c = `inv(M @ diag(1,-1,-1,1))`，COLMAP 存的正是这个 w2c。

```bash
# 1) 转换（HEIC→去畸变 PNG + COLMAP 二进制）
bash instantgs/03_convert_capture.sh \
  "/mnt/d/dataset/测试数据/稠密重建人像测试数据-含佳佳-55组/<case>" \
  remy_case1 40

# 2) 训练（默认 1000 步）
CUSTOM_SCENE=~/data/instantgs/custom/remy_case1 \
  bash instantgs/02_train_single.sh custom

# 3) Quality 档（1600 步）
PRESET=quality CUSTOM_SCENE=~/data/instantgs/custom/remy_case1 \
  bash instantgs/02_train_single.sh custom
```

InstantGS 对输入的额外硬约束（已写进脚本校验）：
- 相机只支持 **PINHOLE / SIMPLE_PINHOLE**（`utils/colmap.py:39-40` 显式报错）→ 脚本去畸变后写 PINHOLE
- 图像名必须是**纯文件名**，不能带子目录（`check_flat_image_name`）
- image stem 必须唯一
- 每 8 张留 1 张做测试（`dataset_readers.py` 的 `rows[::8]`）→ **至少 9 帧**

## 网络坑（2026-12-25 实测）

- `repo-sam.inria.fr` **直连仅 12 KB/s**，走 v2rayN `10808` 代理 **226 KB/s**（快 18 倍）
  → `01_download_data.sh` 里 tandt_db 强制走代理
- `storage.googleapis.com` 直连正常；`360_v2.zip` 12.5GB / `360_extra_scenes.zip` 4.5GB
  （HEAD 无响应，要用 range GET 探测）
- 10809 不监听，只有 10808（与 2026-10-28 结论一致）
- conda 拉 3.5GB 包时有 `ConnectionResetError` 重试，但能自恢复

## 已知风险

1. **速度数字不可平移**：全部来自 RTX 5090。第三方 KIRI 在 4090 上测到 0.7 s（1000 步）。
   3090 预期 1–2 s 量级属【推测】，无实测依据。
2. **仓库极新**：2026-12-22 initial commit，至今 3 个 commit，最后一次（`e2a14b9`）
   还在改 SH 内存布局。编译/运行踩坑概率高。
3. 手写 kernel 未在 sm_86 上验证过，**编译是第一道关**。

## ⚠️ PLY 不是标准 3DGS 格式（SuperSplat 打不开）

峰哥 2026-12-25 实测：SuperSplat 打开是**彩色雪花**。原因（已回官方源码核对）：

| | 标准 3DGS | InstantGS |
|---|---|---|
| `f_rest_0..44` | `float` | **`char`（int8 量化码）** |
| `f_rest_exponent` element | 无 | **有**（每 32 个高斯一块的 SH 块指数） |

SuperSplat 按 float 读 char 字段 → **字节错位** → 颜色/协方差全乱。

**解决**：`09_ply_to_standard.sh` 转成标准 PLY（原文件保留不动）：

```bash
bash instantgs/09_ply_to_standard.sh hisi/case1_nopose_recentered   # 单个
bash instantgs/09_ply_to_standard.sh all                            # 全部
```

产物：`point_cloud/iteration_1000/point_cloud_standard.ply`（约 2.3× 原大小）。

**反量化公式**（`09_ply_to_standard.py` 文件头有完整推导）：
- `value = int8_code × 2^exponent`，高斯 `g` 用第 `g // 32` 块的 exponent
- 依据：`gaussian_model.cpp:66-68`（exponent 的 45 列 = `[channel=3, coefficient=15]` 展平）、
  `quantization.cuh:146-152`（量化 `code = floor(value × 2^(-e))`）、
  `formats.h:29`（`kExponentBlockGaussians = 32`）
- 验证：case1 `f_rest_exponent count = 3399 = ceil(108758/32)` ✅；
  反量化后 f_rest mean|v| = 0.057，与 f_dc（-2.1~2.9）同阶 ✅

**顺带**：官方自带 Vulkan viewer `instantgs-viewer -m <模型目录>` 可直接看（读私有格式）。

## 表面粗糙 / floaters 调参（2026-12-25，峰哥目检后提出）

**⚠️ 前提**：海思每 case 只有 10 张图（8 训练 / 2 测试）+ COLMAP 604~2728 稀疏点，
train 40 dB / test 15–16 dB —— **这是过拟合，不是欠拟合**。粗糙与 floaters 是过拟合的
典型表现，所以这些参数**只改善观感，不提升泛化**。

### `prune_max_scale` 的阈值陷阱（踩过）

阈值 = `prune_max_scale × extent`（`arguments/schedule.py:35`），而 `extent` =
`get_scene_radius()`（相机中心到均值中心最大距离 ×1.1）。

海思 case1 实测：**extent = 4.86 m**，但高斯尺寸 `exp(scale)` 分布是
`p50=0.072 / p90=0.334 / p99=1.030 / max=9.185`（米）。

| `prune_max_scale` | 实际阈值 | 剪掉比例 | 结果 |
|---|---|---|---|
| 0.001 | 0.0049 m | 99.97% | ❌ 剪到 0 个，直接抛 `kept Gaussians must be at least 1, got 0` |
| 0.005 | 0.0243 m | 92.07% | ❌ 剪过头 |
| 0.01 | 0.0486 m | 68.04% | ❌ 只剩 39 个高斯 |
| **0.25** | **1.215 m** | ~p99 以上 | ✅ 只剪巨型 floater |

**教训**：官方默认 `0.0`（关闭），不能照搬官方场景的数值 —— 官方 Mip-NeRF360 场景
extent 3~6 且高斯尺度分布完全不同。**必须先统计自己场景的 `exp(scale)` 分布再定阈值。**

### 6 变体对照（hisi/case1，1000 步）

| 变体 | 参数 | 高斯数 | train | test | >1.2m 占比 | 最大尺寸 | 半透明占比 |
|---|---|---|---|---|---|---|---|
| **A** | 基线 | 108769 | 46.51 | **16.24** | 0.89% | 6.26 m | 0.74% |
| B | +`prune_max_scale 0.25` | 105263 | 46.75 | 14.98 | **0.00%** | 2.19 m | 0.85% |
| C | B+`prune_min_opacity 0.1` | 83959 | 45.70 | 15.35 | 0.00% | 3.92 m | 0.03% |
| D | C+`optimizer_prune 0.4`+熵 0.05 | 73742 | 44.63 | 14.85 | 0.01% | 1.62 m | 0.02% |
| **E** | D+`lambda_scale_reg 1e-05` | 86523 | 45.79 | 14.83 | **0.00%** | **0.99 m** | **0.03%** |
| F | 仅 `lambda_scale_reg 1e-05` | 116220 | 46.71 | **16.02** | 0.03% | 8.13 m | 0.36% |

**结论（与直觉相反）**：
1. **Floaters 确实清掉了**：E 变体巨型高斯占比 0.89% → 0.00%，最大尺寸 6.26 m → 0.99 m，
   半透明占比 0.74% → 0.03%。
2. **但所有剪枝变体的 test PSNR 都下降**（16.24 → 14.83~15.35）。只有 F（不剪枝、只加
   尺度正则）基本持平。
3. 原因：**在 8 视角过拟合的场景下，测试视角的 PSNR 主要靠「记住训练视角的细节」撑着**，
   剪掉 floaters 的同时会连带损伤对测试视角的补偿。这是过拟合的副作用，不是剪枝写错了。

**选择建议**：
- 要**干净观感**（给人看 / 录 demo）→ **E**（floaters 清得最彻底，最大尺寸压到 1 m 内）
- 要**数字好看**（报指标）→ **A** 或 **F**，但要清楚 test PSNR 是过拟合撑起来的
- 两者不可兼得，这是 8 视角的固有限制，不是参数没调好

复现：`bash instantgs/07_tune_floaters.sh hisi/case1_nopose_recentered`
（`VARIANTS="A E"` 可只跑指定变体）
