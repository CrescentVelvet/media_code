# EXPERIMENTS — FineSplat 复现记录

按日期倒序。所有数字都标了口径；**没跑过的就写「未跑」，不填估计值**。

## 2026-11-30 · 环境、静态审计、数据适配

### 环境实况（WSL2 + RTX 3090 24 GB）

| 项 | 官方目标 | 本机实测 | 影响 |
|---|---|---|---|
| Python | 3.12 | 3.11（clone `zipsplat` env） | 无 API 差异 |
| torch | 2.10.0+cu130 | 2.8.0+cu128 | 未触发 `compile`/新 API |
| gsplat | QitaoZhao fork 源码 | 1.5.3（PyPI） | `render_mode`/`rasterize_mode`/`sh_degree=None` 均在，无需改装 |
| spconv | 官方 requirements **未写** | 2.3.8（`spconv-cu126`，无 cu128 轮子） | 仅 import 与关闭态；xCPE 默认关闭（`PTV3_SPCONV_ALGO=native`） |
| GPU | B200（训练） | 3090 24 GB，driver 595.95 / CUDA 13.2 | 只跑推理 |

> 版本差意味着本机 PSNR **不能**直接与论文表 1 对表；本目录用于验证链路与架构认知，
> 论文数字一律引用原文。

### 官方 requirements 漏项（实测撞到）

1. `spconv` —— `src/model/ptv3/ptv3.py:14` 是硬 `import spconv.pytorch`，缺了连
   `src.model.stage2` 都导入不了（`00a_setup_env.sh` 自检第一步就挂）。
2. `pyyaml` / `plyfile` —— 代码实际用到但不在 requirements 里。

两条已写进 `00a_setup_env.sh` / `00_setup_env.sh`。

### 静态审计（`04_audit_repro.py`，30 项全过）

把论文与调研笔记里的关键数字逐条对回官方 yaml / 源码，主要结论：

- patch 4 / 每 patch 4 高斯 → 每视角 `56×56×4 = 12,544`；6v/12v/24v = 75,264 / 150,528 / 301,056
  （与论文表 1 的 75K / 151K / 301K 一致）；剪枝预算 10,368/视角 → 62,208 ≈ 「62K」。
- `scale_bias = -5.5137 = -6.9 + ln 4`，`scale_max = -1.2`，`opacity_bias = 4.0`，`max_dist = 500`。
- Stage 2：窗口 `network.patch_size = 8`（但代码 `default_conf` 写 **1024**，读源码不读 yaml 必踩）；
  `attn_channels=256 / num_heads=16` → head dim **16**（不是论文 A.1 那句 64）；体素 384³；ε=0.15。
- 误差图渲染 `with_grad=False, render_mode="RGB+ED"`，同 step 另开一次可微渲染（双渲染）。
- 官方数据集按 `max|t|` 归一化位姿（`dataset_utils.py:188`）→ 位姿-free 的自有数据必须绕过，
  这正是 `ext_dataset.py` 存在的理由。

#### 一处数字纠错：每高斯 23 维，不是 27 维

调研笔记 §3.1 写「SH degree 1 → 16 维」「每高斯 27 维 = 1+2+16+3+4+1」。源码：
`color_dim = 3 * (sh_degree + 1) ** 2`（`stage1.py`），degree 1 → 每通道 4 系数 × 3 通道 = **12**，
每高斯 = 1(深度) + 2(偏移) + 12(颜色) + 3(尺度) + 4(四元数) + 1(不透明度) = **23**。
`05_inspect_ckpt.py` 的高斯头维度断言按 23 写，跑权重时会再复核一次。

### 数据适配自检（`06_selftest_dataset.py`，12 条全过）

用随机小图验证 `PoseFreeDataset` 的契约：先 context 后 target 的拼接顺序、占位单位位姿、
自然序（frame2 在 frame10 前）、视角数超限报错。改适配层后先跑它，不用上 GPU。

### 权重下载

- `huggingface.co` 本机直连 **000**（不通）；`hf-mirror.com` 通，但单连接 ~0.5 MB/s。
- `finesplat_224res.pt` = 5,634,106,639 B（5.63 GB，`full_state`，含 DA3-Giant + Stage 1 + Stage 2）。
- 改用 `01a_hf_chunk_download.py --workers 20 --chunk-mb 16`：起始 ~1.5 MB/s，末段 ~3.5 MB/s，
  5.63 GB 一次拉完，可断点续传。单连接 0.5 MB/s 要 3 小时，这么拉是十几到几十分钟量级。
- 镜像踩坑：`Content-Length` 在 307 那一跳是重定向桩的短长度（README.md 报 238 / 真值 1455），
  真值在 `X-Linked-Size`；`Range: bytes=0-0` 在小文件上会退回 200 整份返回。

### 单场景推理 / 剪枝 / 留出视角（实测）

数据同一段：`da3_portrait_batch_v2/3a8b3cc7…/images`（218 帧，224² 中心方裁 + Lanczos，
`scene_scale=1.0`）；权重 `finesplat_224res.pt`（EMA / `full_state`，step 10000）；
位姿全部来自 DA3-Giant（位姿-free，`camera_mode=pred_pose_pred_intr`）。
A 与 B 的 `context c2w` 在 `cameras.json` 里**逐位相同**，差别只在 target 与后处理。

口径：`summary.csv` / `metrics.json` 的列序是 **psnr, lpips, ssim**；日志那行 `Average: 26.787,…`
没有表头，按 `psnr,ssim,lpips` 读就会把 0.895 当成 LPIPS。下表统一 PSNR↑ / SSIM↑ / LPIPS↓。

| 组 | target | 高斯数 | PSNR↑ | SSIM↑ | LPIPS↓ | WALL | 峰值 RSS |
|---|---|---|---|---|---|---|---|
| A 自一致（6v） | = context 自身 6 视角 | 75,264 | **26.787** | 0.8952 | 0.0986 | 19.50 s | 6.24 GiB |
| A′ A + 贡献度剪枝 | 同上 | 62,208 | 26.722 | 0.8906 | 0.1230 | 17.47 s | 6.24 GiB |
| B 留出视角（6v→8v） | 8 张未进 context 的帧 | 75,264 | **21.998** | 0.7754 | 0.1992 | 19.00 s | 6.24 GiB |
| B′ B + 剪枝 | 同上 | 62,208 | 21.997 | 0.7752 | 0.2148 | 17.65 s | 6.24 GiB |
| B″ B + EPA（200 步） | 同上 | 75,264 | 23.825 | 0.8104 | 0.2012 | 24.27 s | 6.24 GiB |

- `WALL` 是 `/usr/bin/time` 的整进程时间，含 Python 启动 + 5.63 GB 权重加载；峰值 RSS 同理，
  大头是权重而不是高斯，**不能当显存/算力占用读**。单次测量，没做 warm-up 与多次取中位。
- 复现性：A / A′ / B 各重跑一次，指标**逐位相同**（`26.7871150970459` / `26.721797943115234` /
  `21.998279571533203`）——推理确定性（bf16、无 dropout、EPA 关）够了，可以直接当回归基线。
- PLY 7.5 MB（75,264 高斯，23 维/高斯）；`gs_count.json` =
  `{"num_gaussians": 62208, "num_gaussians_unpruned": 75264, "mode": "contribution", "level": 10368}`。
- Stage 2 只吃 context 的 token：`flat PTv3 (token): 18816 points/scene`（`6×3136`），
  `attention window 8, 4 step(s)`，另有 `tokens visible in 2.67 views on average` ——
  6 个视角的可见重叠本来就很稀，这是下面留出视角掉分的前提。

#### 这张表能得出的三件事

1. **剪枝几乎免费。** 自一致 PSNR −0.065（LPIPS +0.024），留出视角 −0.001 dB。62K 与 75K
   在同一水平线上，官方「62K 对齐 ZipSplat」的预算不是靠牺牲质量换的（至少在这个场景成立）。
2. **留出视角的主要误差是位姿，不是高斯预算。** EPA 只优化 target 位姿（200 步 Adam，lr 1e-4）
   就把 21.998 → 23.825（+1.83 dB，SSIM +0.035）；而同一步剪枝是 0 损失。两个方向正交，
   不能把 22 dB 记到「高斯不够」头上。
3. **22 vs 26.8 不是数据差异。** A 与 B 的 context 位姿逐位相同，只换了 target；
   这 4.8 dB 就是「同批图自一致」→「没进过网络的帧」的落差。报数必须成对给出。

#### 逐视角：一个孤立失败点

B 的 8 个 target。列标题是 `metrics.json` 里的 `view` 序号，括号内是该 target 在原序列的帧号：

| view（原帧） | 6 (1) | 7 (31) | 8 (61) | 9 (91) | 10 (123) | 11 (153) | 12 (183) | 13 (216) |
|---|---|---|---|---|---|---|---|---|
| PSNR | 26.68 | 20.94 | **13.20** | 22.10 | 24.92 | 21.20 | 22.64 | 24.31 |
| PSNR + EPA | 29.16 | 21.66 | **15.30** | 24.42 | 26.55 | 21.59 | 23.74 | 28.18 |
| LPIPS + EPA | 0.092 | 0.275 | 0.512 | 0.153 | 0.110 | 0.172 | 0.166 | 0.127 |

- 去掉 view 8：B 均值 23.26，B″ 均值 25.04 —— 8 个视角里 1 个坏点就吃掉 1.3 dB。
- view 8（frame 61）的现象：渲染相对 target 整体**偏小且上移**，左侧背景大面积黑色涂抹，
  头部几乎不可辨；该视角预测相机 `|C| = 1.163` 是 target 组第二远（组内 0.54–1.19），
  与前一 target 朝向差 59.5°。EPA 只把它抬到 15.30，且 LPIPS 反向变差（0.406 → 0.512，
  PSNR 变好但更「歪」）。**判为预测位姿/尺度误差为主，叠加背光与暗背景；没有 GT 相机，
  未定位到单一原因**，也不写成「覆盖不足」—— 那个方向上没有证据。
- 其余 7 个 target 上 EPA 增益 +0.4～+3.9 dB（中位 +1.6），说明「错位/重影」主要是位姿配准问题，与
  `NOTES.md` §5 的判据一致（错位 = 位姿；糊但不偏 = 尺度/数量）。

#### 目检（224²）

- 近 context 的视角（如 view 6）：人体轮廓、衣物褶皱、书架/灯/地上线缆都重建出来了，
  位置关系正确，不是「糊成一团」。
- 但**五官明显发虚，眼睛与嘴不可分辨，头发成团块**；暖光/背光侧更明显。
- 这与论文设置不同：论文在 224² 上评 DL3DV / RE10K 这类大场景，人像的脸在 224² 里只占几十像素，
  再叠加 SH degree 1 与「无逐场景优化」，本来就没有高频。**不作为复现失败的证据**；
  要评人脸得换分辨率或接后处理，那是另一条线。

#### 本组实验的边界

- 单场景、单次采集、单卡 3090；未跑 12v/24v、未改 252²、未与论文表 1 对表
  （版本、数据、分辨率都不同，对表没有意义）。
- 没有 GT 位姿/GT 点云：位姿误差只能用 EPA 的增益**间接**推断，给不出绝对角误差或平移误差。
- 剪枝预算只跑了官方 10,368/视角，没扫 4K/8K/16K 的曲线。
