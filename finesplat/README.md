# FineSplat — 4×4 细 patch + 双分组局部性的前馈 3DGS

官方仓：<https://github.com/hyebinny/FineSplat>（MIT，commit `886513c`，2026-11-02）·
论文：<https://arxiv.org/abs/2610.25011> · 权重：`hf.co/HyebinKim/FineSplat`。
本目录只放编排、自有数据适配、静态审计与评测脚本，**不复制官方代码**；官方仓 clone 到
sibling（服务器 `../FineSplat`，WSL `~/repos/FineSplat`）。

> **当前任务：Stage-1 从零训练（1-a→1-b→1-c）**。执行顺序、每 5K checkpoint/评测、
> 1-c 每 1K 验收、恢复与成果归档统一见 [Stage-1 执行计划](STAGE1_EXECUTION_PLAN.md)。
> 修复状态见 [对齐记录](STAGE1_ALIGNMENT.md)。下方 18～22 与 H100 17 号训练命令为
> 历史 Stage-2/e2e 流程，不用于本次长训；自动周期评测尚待实现与验收。
> 本次官方基线使用 `train/stage1_224res.pt`，不能用从 e2e 成品抽取的 Stage-1 代替。
>
> **代码怎么读**：[训练代码整体分析](TRAINING_OVERVIEW.md)（主线：目标→入口→配置→网络→
> 优化器→调度→损失→训练流程→推理，含 MVP / 2Xplat / FineSplat 三仓相同点与不同点）→
> [细节附录](TRAINING_CODE_ANALYSIS.md)（逐条坑位推导与 `file:line` 索引）。**先看前者**。
>
> **端侧部署（Kirin 9050 / HarmonyOS）**：自训 B005 拆 8 段 .omc 在 Mate 90 Pro Max 上跑通，
> 导出 / 编译 / 装机 / 对拍全流程与 NPU 硬约束见 [README_k9050_deploy.md](README_k9050_deploy.md)，
> 结果见 [EXPERIMENTS.md](EXPERIMENTS.md) 2026-12-22。

一句话：把 patch 从 14×14 缩到 4×4、每 patch 出 4 个有界子像素高斯，再用「Stage 1 视角分组 +
Stage 2 三维空间序列化分组」两级局部性把注意力成本压回来，并靠渲染误差图迭代 4 步。
224² / 6 视角下每视角 12,544 个高斯（`56×56×4`），剪枝到 10,368/视角时与 ZipSplat 同预算（62K）。

## 常用命令

```bash
# 0) 环境（WSL；服务器用 00_setup_env.sh）
bash finesplat/00a_setup_env.sh

# 1) 权重（只下 finesplat_224res.pt，里面已含 DA3 位姿分支；5.63 GB）
HF_ENDPOINT=https://hf-mirror.com bash finesplat/01_download_models.sh
#    直连/镜像太慢时改用分块并发（可断点续传）：
#    python finesplat/01a_hf_chunk_download.py \
#      https://hf-mirror.com/HyebinKim/FineSplat/resolve/main/finesplat_224res.pt \
#      ~/model/finesplat/finesplat_224res.pt --workers 8

# 2) 自有图片 → 高斯（位姿-free，target 缺省用 context 自身做自一致检查）
IMAGES_DIR=~/output/da3_portrait_batch_v2/<scene>/images  NUM_VIEWS=6 \
  SCENE_NAME=portrait6v  bash finesplat/02_run_inference.sh

# 2b) 留出视角：另给 TARGET_DIR（DA3 会预测 target 位姿并按 Sim(3) 对齐到 context 基准）
IMAGES_DIR=.../ctx  TARGET_DIR=.../holdout  NUM_VIEWS=6 NUM_TARGET=8 \
  bash finesplat/02_run_inference.sh

# 2c) 只用 Stage 1（纯前馈，无 4 步精修）——官方控制组，先抽一份 Stage-1 权重
python finesplat/09_make_stage1_ckpt.py --ckpt "$WEIGHT_PATH" \
  --out ~/model/finesplat/stage1_from_finesplat_224res.pt
IMAGES_DIR=... STAGE1_ONLY=1 STAGE1_CKPT=~/model/finesplat/stage1_from_finesplat_224res.pt \
  bash finesplat/02_run_inference.sh

# 2d) 位姿给定（跳过 DA3）：喂上一次运行导出的 cameras.json
IMAGES_DIR=... CAMERA_MODE=gt_pose_gt_intr POSES_JSON=.../000001_<scene>/cameras.json \
  bash finesplat/02_run_inference.sh

# 2e) 三轴消融一把跑完（Stage-2 步数 × 位姿来源/扰动 × EPA）
CTX=.../ctx TGT=.../tgt POSES=.../cameras.json \
  STAGE1_CKPT=~/model/finesplat/stage1_from_finesplat_224res.pt \
  bash finesplat/10_ablation_matrix.sh

# 2f) 端侧样例：把 stage1_cameras.json 转成 FineSplat 格式（内含 OpenGL→CV 翻转 + max|t| 归一）
python finesplat/11_convert_hisilicon_cameras.py \
  --json  "<case>/case1_nopose_stage1_cameras.json" \
  --images "<case>/images" \
  --out   ~/output/fs_case1/case1_cameras.json
#     之后按 2c × 2d 组合即四模式：STAGE1_ONLY=1/0 × POSES_JSON=有/无
#     ⚠️ 给定位姿的规范系由 PosedDataset 调用官方 _shared_scene_normalization 补齐
#        （2026-11-30 修：之前漏掉这一步，给定位姿凭空低 4～6 dB，见 EXPERIMENTS.md）

# 2g) 外部样例四模式一把跑完（转换 → s1/s2 × 有位姿/无位姿 → 汇总），产物落样例自己的目录
CASE_DIR="<样例目录>" bash finesplat/13_case_quad.sh
#     → <case>/finesplat/{s1_np,s2_np,s1_p,s2_p}/ + logs/ + quad_summary.{md,csv}
#     已存在 metrics.json 的会跳过，FORCE=1 可重跑；OUT_ROOT 可改落点

# 2h) 整集批量：逐例跑 2g，再把 4 份 PLY 定名导出 + 渲 4 段轨迹视频
bash finesplat/16_batch_quad_cases.sh              # 全部 case*；ONLY=3,7 只跑指定编号
#     → <case>/finesplat/ply/<case>_<mode>.ply、orbit_<mode>/orbit.mp4
#     环境变量：RENDER_SIZE(352) BITRATE(2M) FPS(12) FRAMES_PER_SEG(8) FORCE

# 3) 贡献度剪枝重渲染（官方预算 10,368/视角）
OUT_DIR=~/output/finesplat_results/portrait6v/unposed bash finesplat/03_eval_prune.sh

# 3b) 沿输入相机轨迹内插重渲（PLY + cameras.json → 144 帧环视 mp4）
python finesplat/07_render_path.py \
  --ply   ~/output/finesplat_results/portrait6v/unposed/000001_portrait6v/point_cloud.ply \
  --cameras ~/output/finesplat_results/portrait6v/unposed/000001_portrait6v/cameras.json \
  --out   ~/output/finesplat_results/portrait6v/orbit --frames-per-seg 24 --size 448

# 3c) 多份同轨迹渲染拼成网格视频（同轨迹横评不同模型/口径）
python finesplat/12_grid_video.py \
  --tile s1_np=.../orbit_s1_np/frames --tile s2_np=.../orbit_s2_np/frames \
  --labels "Stage-1" "Stage-1+2" --notes "26.37 dB" "27.82 dB" \
  --cols 2 --out .../quad.mp4

# 4) 静态审计：论文数字 ↔ 代码配置逐条对表（不占 GPU，不起模型）
bash -c 'source finesplat/_env.sh && python finesplat/04_audit_repro.py'

# 4b) 位姿口径审计：两套相机差多少 + 逐视角 PSNR 差 + 锐度比（判「给不给位姿」该看什么）
python finesplat/14_audit_pose_choice.py --run-a <无位姿 run> --run-b <给位姿 run>

# 4c) 相机口径审计：把渲染绕主点缩放扫一遍，判差值是不是焦距/尺度（同一 PLY 换相机差 4 dB 时用）
python finesplat/15_probe_camera_scale.py \
  --render-a <run_i>/rendering --render-b <run_t>/rendering --target <run_t>/target

# 5) checkpoint 结构自检（EMA/full_state、Stage-2 参数、高斯头维度）
python finesplat/05_inspect_ckpt.py --ckpt "$WEIGHT_PATH"
```

历史 Stage-2 / 端到端训练命令（不属于当前 Stage-1 任务）：

```bash
# 6) 训练（本仓 Stage-2 / 端到端两段；前置=18/19/20 全绿）
bash finesplat/18_prepare_train_assets.sh          # train 权重 + VGG19 .mat
python finesplat/19_convert_train_data.py --batch ~/output/da3_portrait_batch_v2 \
  --out-root ~/datasets/finesplat_human_tr --split train \
  --scene-list-out ~/datasets/finesplat_human_tr/train_scenes.txt
#    （单场景用 --scene <dir>；官方 DL3DV 数据见 canada_h100/README §6.7 的 23_prepare_dl3dv.py）
#    ⚠️ 2026-12-14：23a_prepare_ue.py 原为「53 资产（头肩特写）」写的，该批数据已废弃。
#    当前 UE 人像增训用 UE-20261208-91组（单人全身环绕），走 mvp/40_convert_ue_cameras.py，
#    方案见 finesplat/ADAPT_UE_PORTRAIT_448.md。
#    23a 的两条通用结论已合入该文档 §2.7：① 448² 像素预算 = 人体占比 × 448（本批 p25=70% → 人体 314px、头部 ~42px）；
#    ② 任何裁剪必须固定窗，逐帧裁会让主点漂移、破坏静态针孔相机假设。
#    build_train_config.py 无需手动跑：22_train.sh（含 21 冒烟）生成配置时内部调用，
#    env 变量见该脚本文件头；只裁桶不改架构
FINESPLAT_REPO=~/repos/FineSplat python finesplat/20_selftest_train.py \
  --config ~/repos/FineSplat/src/configs/DL3DV/train/stage2/stage2_human.yaml --require-assets
bash finesplat/21_train_smoke.sh                   # 20 步真跑（Stage-2 链）；E2E=1 验端到端
DRY=1 PHASE=stage2 bash finesplat/22_train.sh      # 正式训练（先 DRY 过一遍检查+自检）
```

官方数据集评测（DL3DV / RE10K / ScanNet++ / Mip-NeRF 360，需自备转换好的数据）直接走官方命令，
本目录不重写：

```bash
cd ~/repos/FineSplat
python -m src.commands.inference_finesplat --config src/configs/DL3DV/eval/6v/posed.yaml
python -m src.commands.eval_prune src/configs/DL3DV/eval/6v/posed.yaml
```

## 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `CONDA_ENV` | `finesplat` | 独立 env；WSL 从 `BASE_ENV=zipsplat` clone |
| `FINESPLAT_REPO` | `~/repos/FineSplat` | 官方代码（`00_setup_env.sh` 用 sibling `../FineSplat`） |
| `WEIGHT_PATH` | `~/model/finesplat/finesplat_224res.pt` | 官方端到端权重，软链到 `pretrained_weights/` |
| `RESULTS_DIR` | `~/output/finesplat_results` | Linux fs 输出 |
| `NUM_VIEWS` | `6` | context 视角数；图更多时按等间隔取。**必须是偶数**——Stage 1 的 `group_size=2` 会在 `rearrange` 里除不尽（3 视角需 `model.group_size=1`，非官方口径） |
| `NUM_TARGET` | `0` | 留出视角数，0 = 全取 |
| `TARGET_DIR` | 空 | 空 = 用 context 图自身（自一致，不是 NVS） |
| `POSE_OPT` | `0` | 1 = 评测时 EPA（200 步 Adam 只优化 target 位姿） |
| `EPA_STEPS` | `200` | EPA 步数，仅 `POSE_OPT=1` 时写进配置 |
| `CAMERA_MODE` | `pred_pose_pred_intr` | `gt_pose_gt_intr` 完全跳过 DA3；`pred_pose_gt_intr` 只借内参 |
| `POSES_JSON` | 空 | 给了就走 `PosedDataset`（位姿来自该 cameras.json，需配 `gt_pose_gt_intr`） |
| `STAGE2_STEPS` | 官方 `4` | Stage-2 精修步数；1/2 是消融点，0 不存在（官方会越界） |
| `STAGE1_ONLY` | `0` | 1 = 空 Stage-2 头（零初始化）+ `STAGE1_CKPT`，等价「只用 Stage 1」 |
| `STAGE1_CKPT` | 空 | `09_make_stage1_ckpt.py` 产出的 Stage-1-only 权重 |
| `POSE_NOISE_DEG` | `0` | 给 context 相机加的旋转扰动（度），只对 `POSES_JSON` 生效 |
| `RESIZE` | `224` | 官方训练/评测口径，**不要当清晰度旋钮**：同一份权重跑 336/448/616 掉到 17.3/16.2/15.1 dB，且 >224 时 Stage-2 的 `ErrorLifter` 会越界。换分辨率 = 重训，见 EXPERIMENTS「分辨率不是旋钮」 |
| `KEEP_PER_VIEW` | `10368` | 剪枝预算；官方值对齐 ZipSplat 62K@6v |

## 三种口径怎么选（本机实测见 EXPERIMENTS §5）

| 你要什么 | 用哪个 | 代价 |
|---|---|---|
| 产品里自由视角渲染（没有 target 真图） | `CAMERA_MODE=pred_pose_pred_intr`，Stage-2 保持 4 步，**EPA 关** | 位姿误差无法在推理期修，只能靠 DA3 |
| 评测/有 target 实拍，想把最后一点位姿误差吃掉 | 同上 + `POSE_OPT=1`（官方 unposed 口径） | +5.7 s；**用了 target 图本身**，不是纯泛化 |
| 已经有可信位姿（误差 ≲0.1°） | `CAMERA_MODE=gt_pose_gt_intr` + `POSES_JSON` | 省掉 DA3；位姿差 1° 就比预测更差 |

历史单样例 Stage-1-only 对照比完整模型低 0.33 dB，旧包装路径耗时为 20.1 s vs 19.4 s；
这不是本次从零训练的验收基线，也不是纯 Stage-1 端侧性能结论。当前目标只部署 Stage-1。

**外部位姿要先过一道格式关**：端侧管线的 `*_stage1_cameras.json` 里 `rotation3x3` 是
**OpenGL 约定的 c2w**（相机 +z 朝后），直接喂会给 15 dB 级结果、`tokens visible` 从 5.7 掉到 1.7
（点云被渲到相机背后）。`11_convert_hisilicon_cameras.py` 负责翻到 OpenCV 并按 `max|t|` 归一，
自检判据是 `dot(R[:,2], C/|C|)` 必须为负。以端侧 case1 实测：给它的位姿得 23.81 dB，
换成 DA3 自己的预测是 27.82 dB——**同一批图、同一模型，差的全是位姿精度**（相对旋转平均差 0.38°）。

## 输出（`02` 之后）

```
$OUT_DIR/run_config.yaml                 本次实际配置（含权重路径、视角数、EPA 开关）
$OUT_DIR/000001_<scene>/point_cloud.ply  高斯（参考布局，可直接进 3DGS 查看器）
$OUT_DIR/000001_<scene>/cameras.json     归一化坐标下的 context/target 相机（可直接回灌成 `POSES_JSON`）
$OUT_DIR/000001_<scene>/{target,rendering}/*.png   真值 vs 渲染
$OUT_DIR/000001_<scene>/metrics.json     PSNR / SSIM / LPIPS
$OUT_DIR/prune/step4_prune/...           03 的剪枝结果与 gs_count.json
```

## 复现边界（先说清，避免过度解读）

- 推理链已验证（官方发布权重 × 本机数据）；训练链的**代码编排与自检**由
  `build_train_config.py` + `18/19/20/21/22` 提供——归一化口径经 `06b` 数值钉死、
  数据契约经官方 `DynamicInputDataset` 实读验证、ckpt/loss/lr/EMA 语义经 `20` 对拍。
  上述 18～22 覆盖 FineSplat 仓内的 Stage-2 与 end_to_end 两段。当前 Stage-1 另有
  MVP（1-a/b）与 2Xplat（1-c）适配及三段冒烟记录，正式放行以
  [Stage-1 执行计划](STAGE1_EXECUTION_PLAN.md)及对齐复验为准。
- `TARGET_DIR` 缺省时得到的是**重渲染自一致**指标（同一批图既是 context 又是 target，
  位姿由 DA3 预测），不能当新视角泛化数字用。
- 位姿-free 的数值依赖 DA3 预测质量；论文 `posed` 与 `unposed` 两栏不可混报。
- 许可：官方仓 MIT；HuggingFace 模型卡 `cardData.license` 同为 **mit**。单个 ckpt
  `finesplat_224res.pt` 为 5.63 GB（`full_state`，含 DA3-Giant 位姿分支 + Stage 1 + Stage 2）。

## 实验记录

- [`EXPERIMENTS.md`](EXPERIMENTS.md) — 本机实测：自一致 6v **26.79 dB**、剪枝 10,368/视角 26.72、
  留出 8v **22.00**、再开 EPA 23.83、12v/24v 28.55/27.56；口径消融（Stage-2 步数 0/1/2/4 ×
  位姿给定/扰动 × EPA）见 §5（RTX 3090 / 224² / 单场景）
- [`NOTES.md`](NOTES.md) — 数据流、关键 `file:line`、排错手册、指标口径
- [`README_wsl.md`](README_wsl.md) — WSL / 3090 落地细节
