# iLRM — 迭代式前馈高斯重建（视点 token 与图像分辨率解耦）

复现 [iLRM: An Iterative Large 3D Reconstruction Model](https://arxiv.org/abs/2507.23277)（arXiv 2507.23277）。
官方仓 `Gynjn/iLRM` 分**两个互不兼容的分支**，本目录两套都跑：

| 分支 | 落点 | 定位 | 权重 |
|---|---|---|---|
| `main` | `~/repos/iLRM` | 2 视图 256² 像素对齐基线（PyTorch Lightning + Hydra） | `re10k_2view.ckpt` (28.65 dB RE10K) |
| `wide` | `~/repos/iLRM-wide` | 32/16 视图 540×960 宽覆盖，含 token uplifting + 亚像素 offset | `ilrm_undistort_dl3dv{,_16view}.pt` |

核心机制（详见 `../media_paper/3D-20250731-iLRM.html`）：把场景压成只由相机射线决定的紧凑
viewpoint token（半分辨率），每层先做**逐视图 cross-attn**（读全分辨率图像 token）+ **视点间
self-attn**（在紧凑空间做全局交换），12 个 update layer 相当于 12 次"证据条件化的梯度步"，
最后一次解码成高斯。复杂度由 `O(N²(hw)²)` 降到 `O(N(hw)²/4 + N²(hw)²/16)`。

## 常用命令

```bash
cd /mnt/c/code/media_code

# 0) WSL 环境（clone 两分支 + 独立 env）
bash ilrm/00a_setup_env.sh

# 1) 权重（约 2.1 GB；hf-mirror + 多线程分段）
bash ilrm/01_download_models.sh

# 2) 自有 capture（cameras.npz + images/）前向 → PLY / 渲染 / PSNR
CAP_DIR=~/output/zipsplat_results/_captures/jiajia_baozhen \
  SCENE_NAME=jiajia_12v N_INPUT=12 bash ilrm/02_run_inference.sh

# 3) 人物场景：先测人脸框，再按"保头"裁切，否则竖图裁成 16:9 会把脸整段切掉
CAP_DIR=~/output/zipsplat_results/_captures/jiajia_baozhen \
  VIS_DIR=/mnt/d/output/results/ilrm_results/_facevis python ilrm/06_face_roi.py

CAP_DIR=~/output/zipsplat_results/_captures/jiajia_baozhen \
  SCENE_NAME=jiajia_15v_top N_INPUT=15 \
  CROP_MODE=anchor CROP_ANCHOR_Y=0 bash ilrm/02_run_inference.sh
```

输出：`$RESULTS_DIR/<scene>/{gaussians.ply, gt_top_pred_bottom.png, input_view_recon.png, face_roi_recon.png, metrics.json}`

人物场景必看 `face_roi_recon.png`（上 GT / 下 渲染，人脸裁切放大）与 `metrics.json` 里的
`face_roi_psnr_input_views`；**全图 PSNR 在裁剪方式改变时不可跨配置比较**。

## 官方评测（需 RE10K / DL3DV 数据，本机未跑）

```bash
cd ~/repos/iLRM   # main 分支
CUDA_VISIBLE_DEVICES=0 python -m src.main +experiment=re10k \
  dataset/view_sampler=evaluation \
  dataset.view_sampler.index_path=assets/evaluation_index_re10k.json
```

## 已知坑

1. **xformers 版本三元约束**：官方 pin `torch 2.4.1 + xformers 0.0.28`。本机用 `torch 2.8.0+cu128`，
   必须配 `xformers==0.0.32.post2`，且**卸掉 flash_attn**（base env 自带的 2.8.3.post2 超出
   xformers 允许的 `<=2.8.2`，会让 `xformers.ops.fmha.flash` 在 import 期就 raise，整个 xops 不可用）。
   卸载后 xformers 走自带 bundled flash kernel，sm86 实测可用（32k 序列 fwd 0.05 s）。
2. **gsplat JIT 需要 CUDA 头**：conda env 的 nvcc 头在 `targets/x86_64-linux/include`，不塞进
   `CPATH` 会报 `cuda_runtime_api.h: No such file`（`_env.sh` 已处理）。
3. **官方 `model.render()` 返回 `(B,V,H,W,3)`**，而 `forward()` 内部会 permute 成 `(B,V,3,H,W)`；
   自己调 render 时漏掉 permute 会得到"看起来能跑但指标全错"的结果。
4. **wide 分支 `dataset.py` 硬依赖 `data/dl3dv_fold_8_kmeans_input_idx.json`**（连 uniform 采样也会读），
   且路径相对 cwd。本目录因此不走官方 dataset，直接用 `02_run_inference.py` 复刻其输入约定。
5. `mini-batch cross-attention`（论文 §3.2 Table 6）**两个分支都没开源**，MC 行无法复现。
6. **竖图必须显式选裁切锚点**：1439×1919 转 960×544 时中心裁切只保留原图 y ∈ [28.7%, 71.2%]，
   人物头部（y≈22%）会被整段切掉，渲染图"没有脸"完全是预处理造成的（`CROP_ANCHOR_Y=0` 修正）。
7. **人脸检测别用 Haar**：本数据上 `haarcascade` 把地板上的鞋、货架玩偶框成大脸。
   `06_face_roi.py` 用 YuNet + 纵向/面积一致性过滤，16 帧可稳出 10 帧。

## 结论档

实测数字、对照组与域差距分析见 `README_wsl.md` 与 `EXPERIMENTS.md`。
