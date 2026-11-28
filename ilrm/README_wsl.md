# iLRM (WSL Ubuntu 24.04) — 官方两分支推理复现

RTX 3090 24G 上跑 iLRM 的自有场景前向（高斯 PLY + 留出视角渲染 + PSNR/SSIM/LPIPS）。
**不是论文协议的复现**：官方 RE10K / DL3DV 数据本机不可得，指标不可与论文表直接对比，
理由与实测数字见 `EXPERIMENTS.md`。

## 与官方的版本差异

官方 wide 分支 pin `torch 2.4.1 + cu118 / xformers 0.0.28`；本机复用已验证的
`torch 2.8.0+cu128 + gsplat 1.5.3` 栈，配 `xformers 0.0.32.post2`，并**卸载 base env 的
flash_attn 2.8.3.post2**（超出 xformers 允许的 `<=2.8.2`，会让 `xformers.ops` 整体 import 失败）。
`_env.sh` 另做了两件事：把 conda 的 CUDA include 塞进 `CPATH`（gsplat JIT 需要）、
`TORCH_CUDA_ARCH_LIST=8.6`。

## 常用命令

```bash
cd /mnt/c/code/media_code

# 0) 建独立 env（clone zipsplat 的 torch/gsplat 栈）
bash ilrm/00a_setup_env.sh

# 1) 权重（hf-mirror + 8 线程分段；直连 HF 本机会被 reset）
bash ilrm/01_download_models.sh                  # 三个文件全下
TARGETS=16view bash ilrm/01_download_models.sh   # 只要 16 视图

# 2) 自有 capture 前向（需要 cameras.npz: c2w(OpenCV) + intrinsics(3x3) + names）
CAP_DIR=~/output/zipsplat_results/_captures/jiajia_baozhen \
  SCENE_NAME=jiajia_12v N_INPUT=12 bash ilrm/02_run_inference.sh

# 3) 对照实验（裁剪方式 × 输入视图数）
CAP_DIR=<capture> SCENE_PREFIX=jiajia bash ilrm/03_ablation_views.sh

# 4) 点云目检 / 指标汇总
python ilrm/04_plot_ply.py $RESULTS_DIR/jiajia_12v/gaussians.ply /tmp/ply.png
python ilrm/05_summary.py
```

## 输出

`$RESULTS_DIR/<scene>/`（默认 `~/output/ilrm_results`）：

| 文件 | 内容 |
|---|---|
| `gaussians.ply` | 3DGS PLY（SH 0 阶，坐标是归一化世界系：最大相机间距 = 1） |
| `gt_top_pred_bottom.png` | 上排 GT 留出视角 / 下排渲染 |
| `input_view_recon.png` | 输入视角 GT vs 渲染（判断"表示能力"与"外推能力"的分界） |
| `metrics.json` | PSNR / SSIM / LPIPS（目标视角 + 输入自洽）、高斯数、峰值显存 |

## 输入约定（复刻官方，别改）

- 图像：`[0,1]`，尺寸需被 `patch_size × viewpoint_factor = 16` 整除（官方 540 → round 成 544）。
- 相机：`c2w` 为 **OpenCV** 约定（x 右 / y 下 / z 前），K 用像素单位，内部按 `fxfycxcy` 传。
- 归一化：对齐输入相机的平均位姿，再把最大相机位移缩放到 1（官方 `dataset.py` 同款），
  深度上限 500 因此是"归一化尺度下相机间距的 500 倍"。
- 不留 position embedding —— 视点 token 只由 Plücker 射线初始化。

## 已知坑

- 官方 `model.render()` 返回 `(B,V,H,W,3)`，`forward()` 内部才 permute 成 `(B,V,3,H,W)`；
  自己调 render 漏掉 permute 会"能跑但指标全错"。
- wide 的 `dataset.py` 硬读 `data/dl3dv_fold_8_kmeans_input_idx.json`（相对 cwd，连 uniform 采样也读），
  所以本目录不走官方 dataset，直接用 `02_run_inference.py`。
- wsl.exe 会预展开命令行里的 `$var` / `$?`，多组循环变量必须写进 .sh 文件再执行，
  否则所有组会跑成同一配置（本轮踩过，`/tmp/ilrm__.log` 是残骸）。

## 实测（摘要，详见 EXPERIMENTS.md）

| 配置 | PSNR | PSNR(输入自洽) | 显存 |
|---|---|---|---|
| 15 视图 / wide-16view ckpt / center | 20.53 | 22.00 | 5.27 GB |
| 12 视图 / wide-16view ckpt / center | 19.37 | 21.95 | 3.97 GB |
| 15 视图 / wide-32view ckpt / center | 19.93 | 21.43 | 4.98 GB |

前向 0.89–0.96 s（3090, bf16）；185.9 M 参数与论文 185 M 一致。
