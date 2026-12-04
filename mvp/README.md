# mvp — MVP 前馈重建在海思端侧数据上的评测

复现 MVP（Multi-view Pyramid Transformer, arXiv:2512.07806）在海思端侧 34 case 上的重建质量，与海思竞品 stage-1、FineSplat Stage-1 同口径对比。

- 官方仓（本机）：`C:\code\MVP`（WSL: `/mnt/c/code/MVP`），commit `a2030d43`
- 权重：`~/model/mvp/mvp.pt`（HF `Gynjn/MVP`，964,969,616 B，241 M 参数）
- conda env：**`mvp`**（唯一带 MVP 定制 gsplat 的环境）

## 为什么必须用 mvp env

MVP 的 `rendering_cuda` 编译出来**也叫 `gsplat`**（1.5.3+hb），比 PyPI 版多一个
`sh_degree_opacity` 参数。本机只有 `mvp` env 的 gsplat 是这个定制版：

```
$ ~/miniconda3/envs/mvp/bin/python -c "from gsplat import rasterization; import inspect; print('sh_degree_opacity' in inspect.signature(rasterization).parameters)"
True
```

其它 env（finesplat / vggt_human / splatanything / structsplat）的 gsplat 都**没有**
这个参数，且 torch 版本不同（2.5～2.8 + cu126/cu128），硬装会破坏它们。故 `_env.sh`
把 `CONDA_ENV` 固定成 `mvp`，不要改。

## 四处相对官方配置的偏离（重要）

| 项 | 官方 | 本轮 | 原因 |
|---|---|---|---|
| **group_size** | 4 | **2** | 10 视角不能被 4 整除，`model/mvp.py:398` 的 rearrange 直接抛 EinopsError。**只改注意力分组、不改权重形状**，load_state_dict 仍 0 missing |
| 前向分辨率 | 544×960 | 544×960 | `mvp.py:244-254` 在 inference_mode 把 PROPE 网格硬编码为 patches 34×60；704² 的 token 44×44=1936≠2040，过不了 `prope_custom.py:223` 断言 |
| 渲染分辨率 | 544×960 | **704×704** | 与海思 / FineSplat 主榜同口径；内参按 960→704、544→704 分别缩放 |
| **预缩放重采样核** | `cv2.resize` INTER_LINEAR | **PIL LANCZOS** | 见下节：这一项是**主动选择的质量提升**，不是等价实现 |

另外**不导出 PLY**：MVP 的 opacity 是视角相关球谐（`opacity_degree=2`，每高斯 9 系数，
渲染时 `sigmoid(sh_eval(dir))`），不是标准 3DGS 的单 logit，压成标量会丢视角依赖。
所以走同一模型实例原地渲染，避免「存盘再读回」这层误差。

## 提升点：官方 cv2 双线性 → LANCZOS（+0.30 dB）

官方 `dataset.py:21` 用 `cv2.resize(image, (target_width, target_height))`，**默认
`INTER_LINEAR`**，把 704² 方图一步拉伸到 960×544。本轮改用 PIL LANCZOS，全量实测：

| 重采样核 | 34 例均值 | 对海思 | 胜率 |
|---|---|---|---|
| `cv2` INTER_LINEAR（官方口径） | 25.090 | +0.498 | 24/34 |
| **PIL LANCZOS（本仓库默认）** | **25.394** | **+0.802** | 23/34 |

单例 704→960×544→704 往返：case1 44.03 vs 45.59、case6 32.44 vs 34.62、
case33 37.83 vs 39.38 dB（LANCZOS 高 1.5～2.2 dB，像素均值差 0.3～1.3/255）。

**这说明官方预处理留有质量空间**：MVP 只在这一步做一次性各向异性拉伸，
下游 PROPE / DPT 均未针对该插值核做适配。换成 LANCZOS 不需要重训、不改权重、
不改任何超参，属「白拿」的提升。反向也成立——若要严格对齐官方口径复现，应用
`RESAMPLE=cv2`，此时数值为 25.090。

注意：两种口径的**胜负判定会变**（24/34 → 23/34，因为 case1 从 +0.18 变 +0.37 附近
的边际样本会翻转），对外引用必须写明用的是哪一种核。CV2 口径的完整结果归档在
`~/output/mvp_results/mvp_cv2/`。

## 常用命令

```bash
# 全量 34 case（约 5~6 分钟，单卡 3090）
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/mvp/11_run_inference.sh

# 只跑指定 case / 强制重跑
ONLY=1,6,33 FORCE=1 wsl -d Ubuntu2404 -- bash .../11_run_inference.sh

# 出图（PPT 用）
wsl -d Ubuntu2404 -- bash -lc 'export OUT=/mnt/d/output/results/mvp_results/figures; \
  ~/miniconda3/envs/mvp/bin/python /mnt/c/code/media_code/mvp/13_make_case_pages.py'
wsl -d Ubuntu2404 -- bash -lc '~/miniconda3/envs/mvp/bin/python /mnt/c/code/media_code/mvp/14_psnr_curve.py'
wsl -d Ubuntu2404 -- bash -lc '~/miniconda3/envs/mvp/bin/python /mnt/c/code/media_code/mvp/15_make_hero_cmp.py'
```

## 脚本

| 脚本 | 作用 |
|---|---|
| `10_convert_hisilicon_cameras.py` | 海思 `*_stage1_cameras.json` → MVP `opencv_cameras.json`（含 OpenGL→OpenCV 翻轴 + 朝向自检） |
| `11_infer_case.py` | 单 case 推理 + 704 渲染 + PSNR；含与官方 forward 的等价性自检 |
| `11_run_inference.sh` | 34 case 批量 |
| `12_summarize.py` | 汇总 CSV，与海思 / s1_p 并排打印 |
| `13_make_case_pages.py` | 逐样例图（4 列 × 3 视角 + 侧面板，2400×1200） |
| `14_psnr_curve.py` | 三线逐 case 曲线 |
| `15_make_hero_cmp.py` | case1 放大对比图 |

## 结果（34/34 例）

| 模型 | mean | median | min | max | alpha | 高斯 |
|---|---|---|---|---|---|---|
| 海思 | 24.592 | 24.895 | 17.594 | 30.477 | 0.9998 | 124 万 |
| FineSplat s1_p | 22.058 | 22.481 | 16.990 | 26.809 | 0.9539 | 12.5 万 |
| **MVP** | **25.394** | 25.290 | 18.216 | 31.693 | 0.9941 | 522 万 |

- MVP − 海思 +0.802（胜 23/34），剔除 case6 后 +1.198
- MVP − s1_p +3.336（胜 33/34）

## 失效边界

11 个落后样本中，**case6（−12.26）与 case5（−1.98）是近零基线**：两者 10 视角的光轴
夹角中位数分别只有 **0.5° / 0.7°**（case1 是 24.4°），几乎同机位连拍，不具备三角化
条件。MVP 靠前馈视差推断，基线塌陷即失效；海思则靠逐帧拟合同机位拿到高分。

case6 同时是 SfM 只注册 2/10 帧的样本，可交叉印证。

结论：MVP 的胜负由「数据有没有基线」决定，不是模型全面更强。
