# iLRM 实验记录（按日期倒序）

## 2026-11-28 首次复现（WSL / RTX 3090 24G）

### 环境与版本

| 项 | 官方 | 本机实际 | 影响 |
|---|---|---|---|
| Python | 3.10(main)/3.11(wide) | 3.11.17 | 无 |
| torch | 2.4.1+cu118 | 2.8.0+cu128 | 已适配（见下） |
| xformers | 0.0.28 | 0.0.32.post2 + **卸载 flash_attn** | 必要，否则 xops 整体不可用 |
| gsplat | git HEAD | 1.5.3（base env 自带） | JIT 可编译 |

两处非显然的坑（都已在脚本里固化）：

1. **xformers × flash_attn 版本三元约束**。base env（zipsplat）带 `flash_attn 2.8.3.post2`，
   而 `xformers 0.0.32` 允许的范围是 `>=2.7.1,<=2.8.2`。`xformers/ops/fmha/flash.py:82`
   在 import 期直接 `raise ImportError`，导致 `import xformers.ops` 失败（不只是 flash 后端不可用）。
   `pip uninstall flash_attn` 后 xformers 用自带 bundled kernel，`xops.fmha.flash.FwOp` 恢复可用。
   实测：`(1, 32640, 12, 64)` bf16 self-attn fwd = 0.05 s / 0.11 GB。
2. **gsplat JIT 需要 CUDA 头路径**。conda env 的 nvcc 在 `targets/x86_64-linux`，不塞 `CPATH`
   会报 `cuda_runtime_api.h: No such file or directory`，ninja build 失败。

### 权重

| 文件 | 大小 | 用途 |
|---|---|---|
| `ilrm_undistort_dl3dv_16view.pt` | 710 MB | wide 16 视图（主用） |
| `ilrm_undistort_dl3dv.pt` | 710 MB | wide 32 视图 |
| `re10k_2view.ckpt` | 待下（本机网络限制） | main 2 视图基线 |

网络实测（2026-11-28，本机）：`huggingface.co` HEAD 0/5 成功（TLS reset）、
`hf-mirror.com` 5/5 成功、proxy.env 的代理超时。故 01 默认走镜像 + 8 线程分段（`01b_fetch.py`），
实测 ~2.5 MB/s。

### 自有场景前向（非论文协议）

数据：`_captures/jiajia_baozhen`（16 张 1439×1919 竖图，室内人物 + 抱枕，位姿来自 DA3 单目估计）。
处理：等比缩放 + 中心裁切到 544×960（官方 `resize_h=540` 会 round 到 544），相机归一化复刻官方
`dataset.py` 逻辑（对齐平均位姿、最大相机距离缩放到 1）。

命令：
```bash
CAP_DIR=~/output/zipsplat_results/_captures/jiajia_baozhen SCENE_PREFIX=jiajia \
  bash ilrm/03_ablation_views.sh
```

| 场景 | ckpt | in/tgt | crop | 高斯数 | PSNR | PSNR(输入自洽) | SSIM | LPIPS | 峰值显存 |
|---|---|---|---|---|---|---|---|---|---|
| jiajia_12v_center | wide 16view | 12/4 | center | 1,566,720 | 19.37 | 21.95 | 0.510 | 0.454 | 3.97 GB |
| jiajia_12v_stretch | wide 16view | 12/4 | stretch | 1,566,720 | 19.42 | 21.40 | 0.520 | 0.427 | 3.91 GB |
| jiajia_15v_center | wide 16view | 15/1 | center | 1,958,400 | **20.53** | **22.00** | 0.585 | 0.393 | 5.27 GB |
| jiajia_15v_stretch | wide 16view | 15/1 | stretch | 1,958,400 | 19.11 | 21.62 | 0.497 | 0.434 | 5.21 GB |
| jiajia_15v_w32v | wide 32view | 15/1 | center | 1,958,400 | 19.93 | 21.43 | 0.564 | 0.422 | 4.98 GB |

前向耗时 0.89–0.96 s（12–15 视图，544×960，3090，bf16 autocast）；参数 185.9 M，与论文 185 M 吻合。

### 结论（三条，按证据强度排序）

1. **"输入视角自洽 PSNR" 只有 21.4–22.0 dB，与留出视角只差 1–2.5 dB。** 这条最关键：
   即使把输入视图本身作为目标渲染，模型也无法拟合到高 PSNR，说明瓶颈在**表示能力/域差距**，
   不是新视角外推。对照论文 DL3DV 32 视图 24.30 dB（那是在训练分布内 + 官方 undistort 数据）。
2. **中心裁切不是主因。** center 与 stretch 差 0.05–1.4 dB 且方向不一致（12v: +0.05，
   15v: −1.42），说明"竖图被裁掉 57% 视野"不足以解释低分；stretch 引入了横纵比畸变，15v 反而更差。
3. **权重与输入视图数匹配时更好。** 相同 15 视图下，16view ckpt 比 32view ckpt 高 0.6 dB
   （target）/ 0.57 dB（自洽），与官方"换视图数建议 finetune"的说法一致 → pipeline 对输入是响应的，
   不是死水。

点云目检（`04_plot_ply.py`，opacity>0.3 过滤后采样）：结构沿相机轨迹呈片状分布，远端有雾状散点，
不像完整房间几何。这与"每视点沿自己射线定深度、多视点深度不一致"的机制一致，也印证结论 1。

### 未做的部分（诚实边界）

- **官方 RE10K 28.65 dB 未复现**：pixelSplat 预处理版 RE10K 在本机不可得
  （`dcharatan/re10k` HF 已 404；RE10K 原始 TFRecord 需自行预处理，量级数百 GB）。
- **DL3DV 官方协议未跑**：`DL3DV/DL3DV-Benchmark` 是 gated（1.34 TB 总量），
  下载 + Long-LRM undistort 预处理成本超出本轮范围。
- **训练未跑**：论文 (4,H,F) 配置要 8×4090；本机单卡 3090 只能做 smoke，不具备复现价值。
- **mini-batch cross-attention 未复现**：官方两个分支都没开源该模块（grep 无命中）。
