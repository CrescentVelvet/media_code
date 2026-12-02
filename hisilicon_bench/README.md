# hisilicon_bench — 海思端侧重建数据 benchmark

对 `D:\dataset\测试数据\海思端侧重建拍摄数据v2`（34 个 case，每个 10 张 704×704 输入图 + 环绕相机位姿 + 各算法重建 PLY）做统一口径的渲染评估。

## 评估口径（2026-12-02 修正）

| 项 | 约定 |
|---|---|
| 指标 | 输入视角整图 PSNR（10 个输入位姿渲染 vs 10 张输入图），逐视角算后取算术平均 |
| 背景 | alpha 合成白底 `rgb + (1-alpha)*1.0`（**不用** gsplat `backgrounds` 参数） |
| 分辨率 | 704×704，原生光栅化，不做 224 放大 |
| 轨迹 | 暂不涉及（插值帧无 GT，只能出定性视频，二期再做） |
| 渲染器 | gsplat 1.5.3 rasterization，SH degree 3 |
| SH 约定 | ⚠️ 这批 PLY 的 `f_dc/f_rest` 存**原始 SH 系数**，不做 `0.5 + C0·x` 变换；`opacity` 是普通 logit |
| 环境 | WSL `vggt_human` conda env（gsplat 1.5.3 + torch 2.5.1+cu121，csrc 已 JIT 缓存），RTX 3090 |
| 相机 | 由 `*_stage1_cameras.json` 构造 `w2c = [D·Rᵀ·D \| −D·Rᵀ·t]`（D=diag(1,-1,-1)）。⚠️ `prior_camera.json` 与本批 PLY 不兼容，渲染全空 |

**可复现性**：本口径在 224² 下复现 FineSplat 官方自评 `28.094852` → 28.095（差 0.0001 dB），无位姿版 `26.373` → 26.373（差 0.000 dB）。

## 数据约定（每个 case）

- `caseX_nopose_stage1_recentered.ply` — 竞品（海思）stage1 模型，3DGS 格式，已 recenter 到 stage1 相机坐标系
- `images/view_XX_source_YYY.png` — 10 张输入图（文件名与 prior_camera 的 camera_id 对应）
- `prior_camera.json` / `*_stage1_cameras.json` — 相机
- ⚠️ `splatanything.ply` / `zipsplat.ply` / `depthanything3.ply` 等是各算法**原生世界坐标**，未 recentered，**暂不可与本相机直接渲染**，对齐校验后另行接入

## 结果（34 case 全量，2026-12-02）

| 模型 | mean | median | min | max | alpha 均值 | 高斯数 |
|---|---|---|---|---|---|---|
| 海思竞品 stage1 | **24.592** | 24.896 | 17.594 | 30.477 | 0.9998 | 1,240,064 |
| FineSplat s1_p（有位姿） | **22.058** | 22.481 | 16.990 | 26.809 | 0.9539 | 125,440 |
| FineSplat s1_np（无位姿） | **20.794** | 20.981 | 13.825 | 25.273 | 0.9541 | 125,440 |

海思对 s1_p 33/34 胜出（+2.534 dB 均值），对 s1_np 34/34 全胜（+3.799 dB）。详见 `EXPERIMENTS.md`。

## 常用命令

```bash
# 冒烟：单 case 渲染 10 视角 + PSNR + 对比图（MODEL=hisi|fs_s1_p|fs_s1_np）
CASE_DIR=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered bash 01_render_case.sh

# 全量 34 case（MODEL 环境变量选择模型）
MODEL=hisi bash 02_run_batch.sh

# 生成 PPT 素材：单 case 对比图 / 全 case 总览 / 三线曲线
python 03_make_figures.py
OUT=.../figures/psnr_curves.png python 04_psnr_curve.py
```

## 输出

`/mnt/d/output/results/hisilicon_bench/<tag>/<case>/`：`render/` 渲染图、`compare/` 渲染|GT 对比、`psnr.json`；
汇总 `summary_<tag>.csv`（per-case mean/min PSNR）。

## Roadmap

1. ✅ 输入视角 PSNR benchmark（海思 + FineSplat s1_p / s1_np，34 case 全量）
2. ⬜ mask 内 PSNR：用 GT 前景 mask / alpha 交集剔除背景，得纯主体精度（当前整图口径含 4.6% 白底惩罚）
3. ⬜ 对齐校验器：第三方 PLY（splatanything/zipsplat/depthanything3）坐标系验证后接入
4. ⬜ 插值轨迹定性视频（固定帧数、输入视角间插值、704×704）
5. ⬜ held-out 新视角口径（8 训 2 测，需竞品用统一子集重跑）
6. ⬜ case6 / case24 单例复盘（各代表一类极端失败模式）
