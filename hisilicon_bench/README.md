# hisilicon_bench — 海思端侧重建数据 benchmark

对 `D:\dataset\测试数据\海思端侧重建拍摄数据v2`（34 个 case，每个 10 张 704×704 输入图 + 环绕相机位姿 + 各算法重建 PLY）做统一口径的渲染评估。

## 评估口径（2026-12-01 峰哥定）

| 项 | 约定 |
|---|---|
| 指标 | 输入视角整图 PSNR（10 个输入位姿渲染 vs 10 张输入图） |
| 背景 | 不 mask，整图计算（模型均含背景，背景算质量） |
| 分辨率 | 704×704（与输入图一致） |
| 轨迹 | 暂不涉及（插值帧无 GT，只能出定性视频，二期再做） |
| 渲染器 | gsplat 1.5.2 rasterization，SH degree 3，背景黑色 |
| 环境 | WSL `vggt_human` conda env（gsplat 1.5.3 + torch 2.5.1+cu121，csrc 已 JIT 缓存），RTX 3090 |
| 相机 | `prior_camera.json`（w2c，+z 朝前，OpenCV 约定），内参加 `*_stage1_cameras.json` |

## 数据约定（每个 case）

- `caseX_nopose_stage1_recentered.ply` — 竞品（海思）stage1 模型，3DGS 格式，已 recenter 到 stage1 相机坐标系
- `images/view_XX_source_YYY.png` — 10 张输入图（文件名与 prior_camera 的 camera_id 对应）
- `prior_camera.json` / `*_stage1_cameras.json` — 相机
- ⚠️ `splatanything.ply` / `zipsplat.ply` / `depthanything3.ply` 等是各算法**原生世界坐标**，未 recentered，**暂不可与本相机直接渲染**，对齐校验后另行接入

## 常用命令

```bash
# 冒烟：单 case 渲染 10 视角 + PSNR + 对比图
CASE_DIR=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered bash 01_render_case.sh

# 全量 34 case
bash 02_run_batch.sh
```

## 输出

`/mnt/d/output/results/hisilicon_bench/<tag>/<case>/`：`render/` 渲染图、`compare/` 渲染|GT 对比、`psnr.json`；
汇总 `summary_<tag>.csv`（per-case mean/min PSNR）。

## Roadmap

1. ✅ 输入视角 PSNR benchmark（竞品 stage1 PLY）
2. ⬜ 对齐校验器：第三方 PLY（splatanything/zipsplat/depthanything3）坐标系验证后接入
3. ⬜ 插值轨迹定性视频（固定帧数、输入视角间插值、704×704）
4. ⬜ held-out 新视角口径（8 训 2 测，需竞品用统一子集重跑）
