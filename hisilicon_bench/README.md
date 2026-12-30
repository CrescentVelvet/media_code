# hisilicon_bench — 海思端侧重建数据 benchmark

对 `D:\dataset\测试数据\海思端侧重建拍摄数据v2`（34 个 case，每个 10 张 704×704 输入图 + 环绕相机位姿 + 各算法重建 PLY）做统一口径的渲染评估。

> 📘 **要新接一个算法进 benchmark，先读 [`BENCHMARK_PLAYBOOK.md`](BENCHMARK_PLAYBOOK.md)** —— 三条铁律（渲染分辨率统一/位姿口径/只跑 Stage-1）、坐标系陷阱、接新算法的检查清单。
> 本文件是**当前结果的快照**，`EXPERIMENTS.md` 是**历史归档**，`BENCHMARK_PLAYBOOK.md` 是**操作手册**。
> 📘 **768² E6-2 系（A1/A2/B1–B4/A5）权重的海思 v2 标准评测流程（34 例重建 → 91/71 几何闸门 → 75 号汇总登记）**：见 [`BENCHMARK_PLAYBOOK.md` §9](BENCHMARK_PLAYBOOK.md#9-e6-2-系768p8gpp16权重在海思-v2-上的标准评测流程2026-12-30-补)。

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

## FineSplat 三档位姿来源

FineSplat stage-1 可以吃三种不同来源的输入位姿，对应三次独立推理（`finesplat/CAMERA_MODE` + `POSES_JSON`）：

| 标签 | 位姿来源 | 推理目录 | 数据侧入口 |
|---|---|---|---|
| `s1_p` | **竞品位姿** | `finesplat/s1_p/` | `11_convert_hisilicon_cameras.py` → `*_hisilicon_cameras.json` |
| `s1_np` | **DA3 自预测** | `finesplat/s1_np/` | 不需要位姿文件，`CAMERA_MODE=pred_pose_pred_intr` |
| `s1_sfm` | **COLMAP SfM** | `finesplat/s1_sfm/` | `11a_convert_sfm_cameras.py` ← `colmap_sfm_results/cameras.npz` |

三个变体的 backbone、权重（`stage1_from_finesplat_224res.pt`）、`RESIZE=224`、高斯数与评测口径完全一致，**只差输入位姿**，因此差值可直接归因于位姿质量。

SfM 位姿的转换有三处必须与竞品位姿转换器区别处理，否则图像会整体翻转：

- `cameras.npz` 的 `c2w` **已是 OpenCV 约定**（`convention` 字段自证），**不能再套 `diag(1,-1,-1)` 翻轴**
- 不做 `max|C|` 归一（SfM 尺度本就任意，归一化会与训练侧场景归一化打架）
- 不套「光轴必须背离世界原点」的断言（SfM 世界原点任意，该判据无意义）

SfM 覆盖率（34 case）：**32 例 10/10 全注册**，`case14` 9/10、`case6` 2/10。后两例按 `PosedDataset` 的严格等量约束无法喂入（相机数必须等于图片数），故 `s1_sfm` 在这两例上**缺位**，统计时按缺位处理而非 0。

## 数据约定（每个 case）

- `caseX_nopose_stage1_recentered.ply` — 竞品（海思）stage1 模型，3DGS 格式，已 recenter 到 stage1 相机坐标系
- `images/view_XX_source_YYY.png` — 10 张输入图（文件名与 prior_camera 的 camera_id 对应）
- `prior_camera.json` / `*_stage1_cameras.json` — 相机
- ⚠️ `splatanything.ply` / `zipsplat.ply` / `depthanything3.ply` 等是各算法**原生世界坐标**，未 recentered，**暂不可与本相机直接渲染**，对齐校验后另行接入

## 结果（四模型，2026-12-02 定稿；2026-12-10 增补 448 增训档；2026-12-12 增补 896 增训档）

| 模型 | n | mean | median | min | max | alpha 均值 | 高斯数 |
|---|---|---|---|---|---|---|---|
| 海思竞品 stage1 | 34 | **24.592** | 24.895 | 17.594 | 30.477 | 0.9998 | 1,240,064 |
| FineSplat s1_p（竞品位姿） | 34 | **22.058** | 22.481 | 16.990 | 26.809 | 0.9539 | 125,440 |
| FineSplat s1_sfm（SfM 位姿） | **32** | **21.679** | **22.592** | 16.411 | 26.461 | 0.9567 | 125,440 |
| FineSplat s1_np（DA3 位姿） | 34 | **20.794** | 20.981 | 13.825 | 25.273 | 0.9541 | 125,440 |

### 2026-12-10 增补：FineSplat-448 高分辨率增训（三方对比主口径）

同事基于官方 FineSplat 用 448² 高分辨率数据增训的权重（`D:\wheel\finesplat\finesplat_448res_hr_stage1_B001.pt`）。**输入分辨率各模型原生、渲染统一 704²**，与上表同一评测口径，可直接同列比较：

| 模型 | 输入分辨率 | PSNR@704 | 高斯数 | alpha 均值 |
|---|---|---|---|---|
| 海思竞品 | 704 | **24.592** | 1,240,064 | 0.9998 |
| FineSplat 原版 s1_p | 224 | **22.058** | 125,440 | 0.9539 |
| **FineSplat-448 增训** | **448** | **23.776** | 501,760 | **0.9813** |

- 448 − 原版 **+1.718 dB**（32/34 胜，95%CI [+1.26,+2.28]，t=6.48）
- 448 − 海思 **−0.816 dB**（2/34 胜，CI [−1.14,−0.56]，t=−5.38）；差距从 +2.534 收窄到 +0.816，但仍显著
- 退化仅 2 例：case16 −0.47、case31 −0.93
- ⚠️ **501,760 = 125,440 × 4** 是 `(448/224)²` 的 patch 倍数，**不是额外加密** —— 引用时必须写明，否则会被读成靠加高斯刷分
- ⚠️ 448 的 alpha 0.9813 高于原版 0.9539，说明增益不只是"分辨率高"，还包含"高斯更少落空"
- case6 的 +8.88 dB 是**覆盖塌陷的修复**（原版 alpha 0.7920 → 0.9361），不是细节增益
- 跑法：`RESIZE=448` 会在 stage-2 崩溃，须配 `STAGE2_STEPS=0`（`stage2.py:822` 纯 Stage-1 出口，已实测与默认 4 步逐位等价）。见 `finesplat/71_batch_s1_448.sh`

海思对三档位姿分别 33/34（+2.534）、**32/32（+2.691）**、34/34（+3.799）胜出，无翻车样本。

### 2026-12-12 增补：FineSplat-896 高分辨率增训（B002，四方对比主口径）

新一批 PLY 在 `D:\dataset\测试数据\前馈重建训练结果\ply_448_896_B001_46k`
（`case<N>_nopose_recentered_hr896.ply`），纯 PLY 无 cameras.json，**与 448 同处 FineSplat 归一化系**，
相机复用 `fs448` 的 `cameras.json`。命名上 **B001 = 448、B002 = 896**。

| 模型 | 输入分辨率 | PSNR@704 | 高斯数 | alpha 均值 |
|---|---|---|---|---|
| 海思竞品 | 704 | **24.5923** | 1,240,064 | 0.9998 |
| FineSplat 原版 s1_p | 224 | **22.0583** | 125,440 | 0.9539 |
| FineSplat-448 增训（B001） | 448 | **23.7765** | 501,760 | 0.9813 |
| **FineSplat-896 增训（B002）** | **896** | **24.2129** | 2,007,040 | **0.9827** |

- 896 − 448 **+0.4364**（**32/34** 胜，t=3.75）—— 是稳定改进，不是噪声
- 896 − 原版 **+2.1546**（32/34 胜）
- 896 − 海思 **−0.3795**（**9/34** 胜）—— 差距从 448 的 −0.816 **收窄约一半**，但仍显著为负
- 剔除 case31 后（n=33）：896−448 仍 **+0.4964**、896−海思 **−0.2503** —— **结论方向不依赖单例**
- ⚠️ **2,007,040 = 125,440 × 16** 是 `(896/224)²` 的 patch 倍数，**不是额外加密**，与 448 同理
- 🔴 **case31 是 896 特有的显著退例**（必须单列）：15.5395 dB，相对 448 −1.55、相对 224 −2.47，
  静态帧可见**沿画面方向拉伸的条纹拖影**（人物左侧与地面最明显），448 只是模糊、无此模式。
  - 已排除：不是 PLY 错配（896 与 448 的点云中心 `(+1.28,-0.36,+0.27)` vs `(+1.21,-0.37,+0.30)`、
    `r50` 1.511 vs 1.452，同一物体同一尺度）、不是覆盖塌陷（alpha 0.9746 正常）、
    不是相机错位（同 case 10 个视角同幅退化）。
  - ⚠️ 高斯尺度诊断**暂不可信**：`scale_*` 取 exp 后各向异性中位数达 10³ 量级
    （正常 3DGS 应为个位到几十），说明这批 PLY 的 scale/rot 编码与标准 3DGS 不同或有额外退化，
    **下结论前需要先确认字段语义**。机制未查清。
- 跑法：`SAVE_RENDER=1 python 36_render_b002_704.py`（相机取 `fs448`）
- 视频 / PPT：`bash 37_render_fourway_videos.sh` → `39_make_fourway_figures.py` →
  `41_make_fourway_case_strip.py` → `42_build_fourway_ppt.sh`

海思对三档位姿分别 33/34（+2.534）、**32/32（+2.691）**、34/34（+3.799）胜出，无翻车样本。

**位姿净贡献**（唯一变量是相机）：竞品位姿 − DA3 **+1.265**（27/34）、SfM − DA3 **+0.613**（23/32）、竞品位姿 − SfM **+0.471**（25/32）。

两条读图注意：

- **SfM 有 median 倒挂**：中位 22.592 高于竞品位姿 22.481，均值却低 0.471——差距来自 case12（−4.60）等少数尾部退化样本，不是整体水平更差。
- **单视角崩溃三档共有**：`gap = 次差视角 − 最差视角 > 3 dB` 的 case 数 s1_p 4、s1_sfm 5、s1_np 4；SfM 只是幅度最极端（case19 gap 12.94 dB、单视角 10.33）。剔除每 case 最差视角后 s1_sfm 22.387 反超 s1_p 21.953（口径敏感性注记，不替代主口径）。

详见 `EXPERIMENTS.md`。

## 常用命令

```bash
# 冒烟：单 case 渲染 10 视角 + PSNR + 对比图
# MODEL=hisi|fs_s1_p|fs_s1_np|fs_s1_sfm
CASE_DIR=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered bash 01_render_case.sh

# 全量 34 case（MODEL 环境变量选择模型）
MODEL=hisi bash 02_run_batch.sh
MODEL=fs_s1_sfm bash 02_run_batch.sh     # 走 s1_sfm 的 PLY + s1_sfm 的 cameras.json

# 生成 PPT 素材：单 case 对比图 / 全 case 总览 / 多线曲线
python 03_make_figures.py
OUT=.../figures/psnr_curves.png python 04_psnr_curve.py

# 定性对比：每 case 一张 3 视角 x 5 列对比图 + 一页 slide DSL
python 07_make_case_pages.py     # -> figures/pcase_<case>.jpg（2400x1200，34 张）
python 08_gen_case_slides.py     # -> D:\ppt\_src\...\slides\p01..p34.slide

# 定量台账：34 case x 四模型逐例 PSNR 总表（双表 + 底条统计）
python 09_gen_allnum_slide.py    # -> slides/12.slide（PPT 第 8 页）

# 视角数消融的 704 口径复测（把 v6/v10 两臂 PLY 按主榜口径渲到 704，重算 PSNR）
# 推理本身由 finesplat/19_ablation_viewcount.sh 产 PLY（那是 224 口径）
CASE=case1 ARM=both python 20_render_ablation_704.py
python 21_summarize_704.py       # -> vcount_ablation/vcount_704_summary.md（含配对 t 检验）

# 视角数消融的逐 case 定性页（GT | 10 图 | 6 图，2 视角 = 弧段两端）
VIEWS=0,5 python 23_make_vcount_case_pages.py   # -> case_pages/vcase_<case>.jpg（2400x1590）
python 24_gen_vcount_case_slides.py             # -> slides/v01..v10.slide（PPT P47-P56）

# 三方轨迹视频（26 出 mp4 → 28 折线/平均图 → 29 构建 PPT）
python 26_render_threeway_video.py --case case1 --size 704 --fps 24 --frames-per-seg 12
python 28_make_threeway_figures.py --csv threeway.csv --out-dir <assets>
python 29_build_threeway_ppt.py --csv threeway.csv --fig-dir <assets> --vid-root <vid_root> --out xxx.pptx

# 视频重编码（已有 frames/*.png 时用，不重跑 3D 渲染；8 分钟处理 102 个）
CRF=20 python 30_reencode_videos.py             # 全量；--cases case1,case2 指定
```

> **`23` 的 `VIEWS` 是 6 个评估视角里的下标**（不是 source 帧号）：`0,5` = view 00（src 000）与
> view 09（src 029），即弧段两端。别用 `0,2,5`（三行版）：三行时 `tile` 与 `row_h` 不等会互相压盖，
> 且宽高比只有 1.02，PPT 里每格被压到 175px，比两行版的 264px 小一半。

> **704 渲染需要 `vggt_human` env 且要显式给 CUDA_HOME**。`bash -lc` 不激活 conda 时
> `nvcc`/`gcc` 都不在 PATH，gsplat 会报 `No CUDA toolkit found` 并把 `_C` 置成 None，
> 最终表现为 `AttributeError: 'NoneType' has no attribute 'CameraModelType'`。修法：
> `export CUDA_HOME=$HOME/miniconda3/envs/vggt_human`，`CC`/`CXX` 指向该 env 的
> `x86_64-conda-linux-gnu-gcc/g++`（**系统没装 gcc，sudo 要密码**），PATH 去掉 Windows 段。

`04_psnr_curve.py` 的 x 轴是 **case 编号自然序（1..34）**，不是按海思 PSNR 降序——这样能看见真实样例顺序上的分数分布（哪些 case 是难度尖峰、哪几例位姿收益大）。纵轴固定 2 dB 刻度，缺位的 s1_sfm 断线且均值单独标 n。

**配色与线型（全篇统一，勿单改曲线）**：海思红 `#D9534F` 实线圆点、s1_p 深蓝 `#1E4FA8` 实线方点、s1_np 绿 `#1E965A` 虚线三角、s1_sfm 紫 `#7A4AA8` 点线菱形。除颜色外另用**线型 + 标记形状**做第二重区分，因为蓝/紫 CIELAB 色差只有 24，曲线靠拢时光靠颜色会看混。s1_np 曾误用中蓝 `#3D7BD9`（与 s1_p 色差仅 17.8，几乎不可分辨），2026-12-03 已统一为绿色，与 `03_make_figures.py`、`07_make_case_pages.py` 及 34 张逐样例页一致。

`07_make_case_pages.py` 的 `VIEWS` 默认 `0,4,8`，`CASES` 可指定单个 case 重出图；图内已带右侧 PSNR 面板（每模型一条 + Δ vs 海思），PPT 里只摆图不写长文。

`02_run_batch.py` 的 `status` 列区分三种情况：`ok` 正常、`missing` 该模型没有这个 case 的 PLY（如 case6 无 SfM）、`failed` 有 PLY 但渲染失败（真 bug）。

`09_gen_allnum_slide.py` 把 `summary_*.csv` 直接渲染成 PPT 表格页，**不手抄数字**。表内 Δ 口径是 `海思 − 该 case 最佳 FineSplat 变体`（不是固定减 s1_p），所以 case3/12/18/31 的 Δ 只有 +0.07 之类——那几例是 SfM 或 DA3 反超位姿变体；case16 是唯一负值 −0.018。字号 12 时表格需 `top:130 / height:498` 才过 `child-containment`（18 行 × 12px）；底条极差标的是**海思列**，因为全表最低 13.825（s1_np case6）与海思 17.594 不是同一件事。

## 输出

`/mnt/d/output/results/hisilicon_bench/<tag>/<case>/`：`render/` 渲染图、`compare/` 渲染|GT 对比、`psnr.json`；
汇总 `summary_<tag>.csv`（per-case mean/min PSNR）。

`figures/` 下的 PPT 素材：`cmp_<case>.png`（5 列横向对比）、`grid_*.png`（全 case 首视角总览）、
`psnr_curves.png`（四线逐 case 曲线）、`pcase_<case>.jpg`（**逐样例页用**，3 视角 × 5 列 + PSNR 面板）。

## Roadmap

1. ✅ 输入视角 PSNR benchmark（海思 + FineSplat s1_p / s1_sfm / s1_np，34 case 全量，s1_sfm 32 例）
2. ⬜ mask 内 PSNR：用 GT 前景 mask / alpha 交集剔除背景，得纯主体精度（当前整图口径含 4.6% 白底惩罚）
3. ⬜ 对齐校验器：第三方 PLY（splatanything/zipsplat/depthanything3）坐标系验证后接入
4. ✅ 插值轨迹定性视频（开链 Catmull-Rom + SLERP、704×704、24 fps、34 case × 3 arm，2026-12-10 完成）
5. ⬜ held-out 新视角口径（8 训 2 测，需竞品用统一子集重跑）
6. ⬜ 尾部退化复盘：case12（SfM −4.60）、case19（单视角塌陷 10.33）、case6（近纯旋转 SfM 仅注册 2/10）
7. ⬜ **`~/repos/FineSplat` 无 `.git` 且 `stage2.py` 含 `FS_RENDER_MIX` 本地补丁**（2026-12-10 发现），重跑前需 clone 干净版 + 整理 patch
