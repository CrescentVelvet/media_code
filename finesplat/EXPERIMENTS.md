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
- 改用 `01a_hf_chunk_download.py` 8 并发分块：~1.7 MB/s，可断点续传。单连接要 3 小时，分块约 1 小时。
- 镜像踩坑：`Content-Length` 在 307 那一跳是重定向桩的短长度（README.md 报 238 / 真值 1455），
  真值在 `X-Linked-Size`；`Range: bytes=0-0` 在小文件上会退回 200 整份返回。

### 单场景推理与剪枝

**未跑**：本次会话内权重下载未完成（5.63 GB @ ~1.7 MB/s），GPU 推理与剪枝指标留待下一次。
预期入口已就绪：`02_run_inference.sh` → `03_eval_prune.sh`，输出与指标字段见 README。
