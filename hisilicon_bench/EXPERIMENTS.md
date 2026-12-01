# EXPERIMENTS.md — hisilicon_bench 实验归档（按日期倒序）

## 2026-12-01 基准管线打通 + 竞品 stage1 PLY 全量评估

### 结论

- ✅ benchmark 管线可用：`hisilicon_bench/01_render_case.py` + gsplat 1.5.3（`vggt_human` env）+ 端侧 stage1 相机，34 case 全量跑通。
- ⚠️ 竞品（海思）stage1 PLY 输入视角整图 PSNR ≈ **13.5 dB（case1，704²）**，远低于正常拟合水平（25+ dB）。定位结论：**近处主体（玩偶）渲染正确且清晰，误差主要来自模型自带的远处背景壳**（|xyz|≥10 的高斯约占 16%，渲染为过曝模糊团块）。主体区域 PSNR 也只有 ~14.7 dB，被半透明壳的"白纱"拖累。

### 关键定位过程（按排查顺序）

| 假设 | 结果 |
|---|---|
| `prior_camera.json` 的 w2c 直接渲染 | ❌ 渲染为空（其 `[R·D\|t]` 约定与 PLY 不兼容，点大量投影出画） |
| 正确约定 | ✅ `w2c = [D·Rᵀ·D \| −D·Rᵀ·t]`（D=diag(1,-1,-1)，由 `*_stage1_cameras.json` 的 rotation3x3/position 构造）。近处点 10 视角 Z>0≈100%、图像内 80~97%；渲染与 GT 像素级对齐（搜索 ±15px 平移无改善） |
| 白平衡/伽马/3×3 颜色矩阵 | ❌ 全局 3×3+偏置只 +3 dB（13.5→16.5），非色彩空间问题 |
| opacity logit 偏置（参照 FineSplat opacity_bias=4） | ❌ bias 1 仅 +0.3 dB，bias≥2 反而崩；标准 sigmoid 正确 |
| 分辨率/模糊 | ❌ 704→112 都 ~13.5 dB，误差是低频场，不是高频细节 |
| 近/远高斯拆分 | ✅ 仅近处渲染主体清晰、颜色正确；仅远处渲染 = 过曝模糊团块 |

### 待解问题

- 远处背景壳（半径 ±670 单位，壳上高斯 scale 巨大）是模型原生内容还是 recenter 导出缺陷，无法从 PLY 本身判定；其 SH 直流色偏白、几何过粗，无法用常规渲染约定修正。
- 若后续拿到竞品在其自带 viewer 中的截图/视频，可对照确认该壳在原管线中的显示效果。
- 二期接入其他算法 PLY（splatanything / zipsplat / depthanything3，原生世界坐标）时，先用同一套 `[D·Rᵀ·D\|−D·Rᵀ·t]` 约定 + 包围盒/对拍图校验对齐。

### 环境坑

- `splatanything`/`zipsplat`/`querysplat`/`structsplat` env 的 gsplat 无法 JIT 编译（`_jit_compile` 签名与 torch 2.7/2.8 不兼容，或缺 `cuda_runtime_api.h`/`glm` 头）。`vggt_human`（gsplat 1.5.3 + torch 2.5.1+cu121）可用，csrc 已缓存于 `~/.cache/torch_extensions`。
