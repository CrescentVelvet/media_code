# umvp — U-MVP 前馈重建复现

复现 [U-MVP](https://yang-gwon2.github.io/UMVP/)（*Encode Locally, Decode Globally for
Feed-Forward 3D Gaussian Splatting*, NeurIPS 2026, Yonsei University）在本机 WSL（RTX 3090）
上的推理链路，并为后续在海思端侧 34 case 上做同口径评测做准备。

- 官方仓（本机）：`~/repos/UMVP`（WSL），commit `fbff465`
- 权重：`D:\wheel\umvp\umvp_960x540.pt`（HF `skyang0/UMVP`，717,391,362 B ≈ 684 MiB）
- conda env：**`umvp`**（python 3.11 + torch 2.9.1+cu130 + conda CUDA 13.0 nvcc）

## 为什么必须是独立 env（不能 clone mvp）

UMVP 与 MVP 是同一 lab 的先后工作，`rendering_cuda` submodule 都指向 `Gynjn/gsplat`
（版本号都写 `1.5.3+hb`，都带非官方的 `sh_degree_opacity` 参数）。但：

| | torch | CUDA 运行时 | gsplat |
|---|---|---|---|
| `mvp` env | 2.4.1+cu121 | 12.1 | 1.5.3+hb（旧 fork 快照） |
| **`umvp` env** | **2.9.1+cu130** | **13.0** | **1.5.3+hb（新 fork 快照）** |

CUDA 扩展按 torch ABI 编译，跨版本不可复用；`quick_diff` 源码目录也有 1660 处文件差异
（fork 本身在演进）。所以 `umvp` 从零建，不 clone 任何现有 env。

## 本机环境的三处硬约束（都是实测，不是推测）

| 约束 | 实测现象 | 处理 |
|---|---|---|
| **WSL 无系统级工具链** | `gcc/g++/cmake/make/nvcc` 全部 `command not found`；`/usr/local/cuda*` 不存在；`sudo` 需密码 | 全部走 conda env：`gcc_linux-64=12` + `cuda-nvcc=13.0` |
| **GitHub 直连不通** | `curl https://github.com` → `000`；经 `192.168.80.1:10808` → `200` | clone/submodule 强制走代理 |
| **下载通道严重分化** | pytorch 官方源 1.7 MB/s；阿里云镜像 0.22 MB/s；hf-mirror 0.66 MB/s；HF 直连 `000` | 按源分流 + `pget.py` 8 线程分块（≈1.2 MB/s） |

## 常用命令

```bash
# 一键搭建（env + 依赖 + 编译 + 自检）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/00a_setup_env.sh

# 分步（推荐首次排查用）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/00a_setup_env.sh    # env+clone
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/03_install_deps.sh  # requirements
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/04_link_cuda_headers.sh  # 补 CUDA 头软链
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/02_build_kernels.sh # CUDA 扩展

# 权重（→ D:\wheel\umvp，软链到官方仓根）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/01_download_models.sh

# 环境自检（6 项，失败点明确）
wsl -d Ubuntu2404 -- bash -lc '~/miniconda3/envs/umvp/bin/python /mnt/c/code/media_code/umvp/05_check_env.py'

# 单 case 推理（自重建 / 留出 2 视角）
wsl -d Ubuntu2404 -- bash -lc 'cd ~/repos/UMVP && PYTHONPATH=$PWD \
  ~/miniconda3/envs/umvp/bin/python /mnt/c/code/media_code/umvp/11_infer_case.py \
  --case-dir "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case10_nopose_recentered" \
  --frames-json ~/output/umvp_results/prepared/case10_nopose_recentered.json \
  --n-in 16 --holdout 2'

# 批量（全部 case）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/02_run_inference.sh
HOLD=2 PREP=stretch wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/umvp/02_run_inference.sh
```

## 首轮实测数字（RTX 3090，case10，详见 EXPERIMENTS.md）

| 配置 | PSNR 有效区 | 耗时 | 显存 |
|---|---|---|---|
| 官方 stretch + OpenGL | 17.83（全图） | — | — |
| 官方 stretch + OpenCV | 23.35 | 0.9s | 4.36 GiB |
| **letterbox + OpenCV** | **27.97** | 0.9s | 4.34 GiB |
| 留出 2 视角（8 真实+8 补帧） | 19.23 | 0.81s | 4.32 GiB |

**⚠️ 海思每 case 仅 10 帧，低于模型下界 16，必须补帧，指标不代表 16 视角性能。**

## 脚本

| 脚本 | 作用 |
|---|---|
| `00_setup_env.sh` | 服务器版一键：clone + env + 依赖 + 编译 |
| `00a_setup_env.sh` | WSL 版一键（带工具链与代理处理） |
| `01_download_models.sh` | 下载 `umvp_960x540.pt` → `D:\wheel\umvp`，软链到官方仓根 |
| `02_build_kernels.sh` | 单独编译 `rendering_cuda` + `sh_cuda` |
| `03_install_deps.sh` | 单独装 `requirements.txt`（torch 除外） |
| `04_link_cuda_headers.sh` | 把 pip 装的 CUDA 13 头软链进 conda `include/`（修 `cusparse.h` 缺失） |
| `05_check_env.py` | 6 项环境自检（torch/gpu/gsplat/隔离/mvp_cuda/文件） |
| `06_inspect_ckpt.py` | 校验 ckpt 结构（读 `ema`，与 `load_ckpt` 一致） |
| `10_convert_hisilicon_cameras.py` | 海思相机 → UMVP `frames` json（含 OpenGL→OpenCV 与朝向自检） |
| `11_infer_case.py` | 单 case 推理：固定帧、可留出、letterbox 预处理 |
| `02_run_inference.sh` | 批量推理（34 case） |
| `12_summarize.py` | 汇总 PSNR/SSIM/LPIPS，可与其它方法对比 |
| `13_diag_prep.py` | 预处理方式（stretch/letterbox/centercrop）对 PSNR 的影响诊断 |
| `_orbit_traj.py` | 四方法共用轨迹数学（PCA 排序 / Catmull-Rom / SLERP / ping-pong），保证四格逐帧同步 |
| `14_render_orbit_ply.py` | PLY 类方法（海思 / FineSplat）内插轨迹渲染 → `orbit.mp4` |
| `15_audit_orbit_render.py` | PLY 渲染器零误差对拍（回渲输入相机原位，实测 Δ=0.00000） |
| `16_render_orbit_mvp.py` | MVP 内插渲染（不导 PLY，同实例换相机重渲） |
| `17_audit_orbit_nn.py` | MVP 渲染器对拍（发现存盘 psnr.json 是旧版遗留） |
| `18_render_orbit_umvp.py` | U-MVP 内插渲染（letterbox 内参按内容区 544 换算） |
| `20_audit_orbit_umvp.py` | U-MVP 渲染器对拍（Δ=0.011 = bf16 抖动） |
| `21_render_orbit_batch.sh` | 34 case × 4 方法批量内插渲染 |
| `22_make_fourway.py` | 四宫格同步对比视频（1x4 或 2x2） |
| `23_eval_umvp_batch.py` | ⚠️ 已废弃，报 960×544 原生口径（仅留档 27.288 dB） |
| `24_summarize_four.py` | ⚠️ 已废弃，同上 |
| `27_eval_fair_704.py` | **公平口径主脚本**：统一「渲染 704² vs 原图 704²」，`--methods` 分段跑 |
| `28_merge_fair.py` | 合并 umvp env / mvp env 两段结果 → `fair_704_final.json` |
| `29_make_charts.py` | 4 张图（曲线 / 均值柱 / 胜率矩阵 / U-MVP vs MVP 差） |
| `30_make_posters.py` | 从四宫格视频抽第 108 帧作 PPT 海报 |
| `31_probe_input_views.py` | 视角数/gs 扫查：补帧有没有害、改 gs 能不能少补（16 例实测） |
| `32_check_dup_gaussians.py` | 重复高斯审计：补帧副本是否产出逐位相同的高斯 |
| `pget.py` | 多线程分块下载器（大文件慢速场景） |

> 内插视频与四方对比的完整用法见 **`ORBIT_VIDEO.md`**。

## 三个硬约束（违反会直接报错，不是风格问题）

1. **输入视角数 v 必须是 16 的倍数**（`group_size*4`）。
   `model/umvp.py:407-419` 的 `g=v//group_size` 与 `g=v//(group_size*4)`、
   `build_perm()` 的 `assert V % group_size == 0`。官方论文只报 16～256。
2. **分辨率必须是 16 的倍数**（`patch_size*patch_factor = 8*2`）。
   官方 yaml 写 540，靠 `dataset.py:110-112` 修正成 544；直接传 540 会
   在 image_tokenizer 的 rearrange 上炸（`can't divide axis of length 540 in chunks of 8`）。
3. **相机必须翻成 OpenCV 手性。** 实测差 5.4 dB（见 EXPERIMENTS.md）。

## 已知的官方数据格式陷阱

1. **`frames[*]["w2c"]` 字段名与内容不符。** 官方 `dataset.py:120-121` 读进来就
   `np.linalg.inv(...)` 当 c2w 用；随后又把其 `[:, :3, 2]` 当 forward、`[:, :3, 1]` 当 down
   （OpenGL 轴语义）。所以这个字段里**存的是 c2w，不要重复求逆**。
2. **不要自己做场景归一化。** `dataset.py:245-269` 对读到的相机无条件做平移居中 +
   Gram-Schmidt + 尺度归一（`scene_scale`），喂原始相机即可，重复归一化会二次缩放。
3. **`file_path` 相对 frames json 所在目录**（`image_base_dir = data_path.rsplit('/',1)[0]`）。

## 数据

官方评测用 DL3DV-Benchmark（需先跑 Long-LRM 的 `prosess_dl3dv.py` 去畸变），
另有 RayZer 的预处理版可直接下。本仓当前聚焦海思端侧数据，见
`10_convert_hisilicon_cameras.py`。DL3DV 复现命令待补（见 `EXPERIMENTS.md`）。
