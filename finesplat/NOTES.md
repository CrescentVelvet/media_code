# FineSplat 原理与排错

调研笔记在 `media_paper/3D-20261018-FineSplat.html`（18 节）。这里只留「复现时手要碰到的部分」：
数据流、代码落点、会让人白跑几小时的坑。行号对应官方仓 commit `886513c`。

## 1. 数据流（一次前向）

```
context images V×3×224×224
   ├─ DA3-Giant（predict 位姿/内参）→ c_n, R_n, f_n  ──┐
   └─ Plücker raymap: [ray_o, ray_d, o×d, rgb] = 12ch ─┤
                                                       ▼
        Stage 1（MVP 骨架，patch 4 / stride 4）
          L1: 2×(frame-wise attn, dim256, head64)
          L2: 2×(frame-wise + view-group[G=2], dim512)
          L3: 4×(frame-wise + global, dim1024)
          DPT head 融合三层 → 56×56×1024
          gaussian_decoder: LayerNorm(1024) → Linear(1024 → 4×23)
        → K = V·56·56·4 = 12,544/视角
                                                       ▼
        误差反馈（每个 step 都做，共 4 步）
          无梯度渲染 RGB+ED → E=Î−I；ResNet-18(conv1/l1/l2) 特征差 256ch
          + Stage 1 最细特征 F¹ → 误差图 V×3136×256
          token→点云（voxel 384³，4 条空间填充曲线）→ 4×序列化注意力（窗口 8, 16 heads）
          → 残差加回 token → 重新解码高斯（数量不变）→ 可微渲染 → RGB 监督
```

## 2. 代码地图

| 文件 | 作用 | 关键位置 |
|---|---|---|
| `src/model/stage1.py` | DA3 位姿 + MVP 外观骨干 + 高斯解码 + EPA | `GeometryBackbone.predict_cameras` L120；`_select_cameras` L297；`Stage1Model.__init__` L691；高斯头 L806-813；`_expand_gaussian_head` L1094；`pose_optimization` L1040 |
| `src/model/stage2.py` | 误差图 + 点云序列化注意力 + 4 步迭代 | `default_conf` L28-55（`num_steps=4`）；步循环 L752；双渲染 `_render_views(..., with_grad=False, render_mode="RGB+ED")` L756 与 "separate differentiable render" L759 |
| `src/commands/train_finesplat.py` | `build_finesplat`：按 `stage2.arch` 建 Stage 2（`ptv3` / `resplat`） | L79-93 |
| `src/model/ptv3/` | Point Transformer V3 的序列化实现 | `serialization/{z_order,hilbert}.py` |
| `src/commands/inference_finesplat.py` | 评测主入口；`inference.save_gaussians` 导出 PLY + cameras | `save_gaussians` 分支 L145-152 |
| `src/commands/eval_prune.py` | 贡献度剪枝（一次 backward） | `contribution_scores` L43-62；预算 tag L88 |
| `src/utils/dataset_utils.py` | 读图/内参缩放/位姿归一化 | `_normalize_poses_to_input_frame` L163-192 |
| `src/utils/eval_paths.py` | 输出目录规则 | `resolve_out_dir` L93 |

## 3. 十六个坑（每个都能白跑半天）

1. **`stage2.py` 默认窗口是 1024，不是 8。** `default_conf` 里 `"patch_size": 1024`（L33，
   注释 `window = min(points per scene, patch_size)`），所有 yaml 覆盖成 8。只读源码会得出
   「本文用全局注意力」的错误结论。
2. **位姿归一化会除零。** 官方数据集用 `1/(max|t|)` 归一化（`dataset_utils.py:188`）。位姿-free
   自有数据只能给占位单位矩阵，`max|t|=0` → `inf` → 载入即 `ValueError: NaN or Inf in poses`。
   本仓的 `ext_dataset.py` 正是为了绕过这一步（`camera_mode=pred_pose_pred_intr` 下占位值不被使用，
   `stage1.py:313`）。
3. **误差图渲染必须 `with_grad=False`。** 若让它带梯度，网络会去优化误差图本身：loss 掉得很漂亮，
   图像不变好（`stage2.py:756-759` 注释明写 "the error-map render above must stay detached"）。
4. **`scale_bias` 训练/推理必须一致。** `-5.5137 = -6.9 + ln 4`（每 token 4 个高斯，面积 1/4，
   log 尺度补 `ln4`）。改一个数，高斯整体大/小 2 倍，画面直接糊。
5. **每 patch 高斯数必须是完全平方且能整除 patch。** `gaussians_per_patch ∈ {1,4,9,16}`，
   否则 `stage1.py` 的两条 assert 直接崩（论文没提）。
6. **剪枝是评测时后处理。** 只跑 `inference_finesplat` 拿到 12,544/视角；要对齐论文表 1 的
   `Ours_prune` 行必须再跑 `eval_prune`（10,368/视角）。顺序也有讲究：先剪枝、再 EPA。
7. **PLY 与 cameras.json 同一坐标系，可以直接重渲。** `src/utils/ply_io.py` 头注释写明两者都在
   归一化场景帧里，所以 `gaussians_from_ply` 读回的场 + `cameras.json` 的 c2w 不需要任何 Sim(3)
   换算（`07_render_path.py` 就是靠这点只做插值、不做配准）。但两处细节必须照官方写法：
   opacity 要 `(N, D, 1)` 且先过 `_spherical_harmonics(0, ...)` 再进 `render`；内参别用 numpy 标量
   直接 `torch.tensor`（会变 float64，gsplat 只收 float32）。
8. **`stage2.num_steps` 只能改嵌套键，不能整段替换。** eval yaml 的 `stage2:` 段里
   `network.patch_size: 8` 与 `error.image_embed: mvp_s1` 都绑着权重形状；用
   `cfg.stage2 = {num_steps: N}` 整段覆盖会让 `image_embed` 退回默认 `gt_rgb`，
   加载时 `error.img_proj.0.weight` 从 `[128, 256]` 变 `[128, 48]`，直接
   `RuntimeError: size mismatch`。改 `cfg.stage2.num_steps` 才对。
9. **视角数必须是偶数。** `stage1.py:454` 是
   `rearrange("(b g v) l d -> (b g)(v l) d", g=v // self.group_size, v=group_size)`，
   `group_size=2`；v=3 时 g=1，张量总量 3 无法按 2 分组 → `EinopsError`。
   3 视角只能 `model.group_size=1`（改了训练口径，只能内部横比）。
10. **「只用 Stage 1」既不是 `num_steps=0`，也不是把官方 ckpt 直接喂 `load_ckpt`。**
    0 步会卡在 `renders[-1]` 越界；`Stage1Model.load_ckpt` 读 `checkpoint["ema"]` 但要求键名
    无前缀，官方 release 的键全带 `model.`，`strict=False` 会**静默一个都不加载**（随机权重）。
    正确路径是：`inference.checkpoint.ckpt_path=""`（Stage-2 头零初始化 → 残差恒 0，
    `stage2.py:494` 注释 "zero-init -> step 0 reproduces the frozen model"）+ 剥了前缀的
    Stage-1 权重（`09_make_stage1_ckpt.py`）。

11. **外部位姿是 OpenGL 约定，直接喂会整体反 180°。** 端侧 `*_stage1_cameras.json` 的
    `rotation3x3` 是 c2w 的旋转，但**相机 +z 朝后**（OpenGL）；FineSplat/DA3 全链路要 OpenCV
    （+z 朝前）。判据只有一行：`dot(R[:,2], C/|C|)` —— 相机在物体外侧，判据为负才是 OpenCV。
    实测端侧原样为 **+0.96～+1.00**、官方 `cameras.json` 为 **−0.71～−0.96**，差一个
    `diag(1,-1,-1)`（右乘翻相机局部轴，平移不变）。
    **症状极具迷惑性**：PSNR 掉到 15 dB（并非崩到个位数），`tokens visible` 从 5.7 掉到 1.7
    （点云被渲到相机背后），第一反应会怀疑"模型不适合这个场景"。`11_convert_hisilicon_cameras.py`
    已内置翻转 + 断言。
    配套的还有第二关（**2026-11-30 实测踩过，见第 17 条**）：位姿给定分支
    （`stage1.py:131-138`，`gt_pose_*`）**跳过整个 `_shared_scene_normalization`**——不只是
    「除以 max|t|」这一步，还有「按 context 均值位置平移 + 转到平均相机朝向」两步。只补
    缩放仍然与位姿-free 分支不同系，指标不可比。现在 `PosedDataset` 直接调用官方静态方法补齐。

12. **别用 PSNR 裁决「位姿好不好」，也别直接比两套相机中心。** ⚠️ **本条前半段的
    「case1 掉 4.01 dB / case2 +0.42」是第 17 条那个 bug 下的数，已作废**（修复后见
    `EXPERIMENTS.md` 的更正表）；仍然成立的是后半段：LPIPS 比 PSNR 稳、要逐视角报、
    两套 world frame 差约 180° 必须先用 Umeyama 对齐再比。
    另外**端侧管线的 world frame 与 DA3 差约 180°**：这对渲染无害（高斯与相机同帧），但直接
    比较相机中心差向量会得到 94° 这种无意义的数，必须先用 Umeyama Sim(3) 对齐再看残差
    （`EXPERIMENTS.md` 的 case2 一节有对照表）。

13. **`RESIZE` 不是「提高清晰度」的旋钮。** 默认 224 就是官方训练/评测口径，端侧 704² 原图
    进来先被 Lanczos 裁到 224——所以「改成 224」等于现状。往上抬更不是免费午餐：同一份
    224 权重跑 336/448/616，PSNR 从 23.40 掉到 17.31/16.15/15.11，高斯数从 12.5 万涨到
    94.9 万。三处硬绑定：高斯头的 `scale_bias=-5.5137` 与 `patch_size=4` 绑在像素尺度上；
    DA3 骨干要求边长是 **14 的倍数**（704 就不是，直接 CUDA assert）；Stage-2 的
    `self.side = image_size // patch` 在构造时绑死，>224 时 `ErrorLifter` 稀疏采样越界。
    换分辨率 = 重训，不是改 yaml。

14. **`stage2.num_steps=0` 官方跑不起来，要打两行补丁。** 0 步时 `n_vis` 是 `None`
    （lifter 只在循环里调用）→ 日志 `n_vis.mean()` 抛 AttributeError；紧接着
    `renders` 为空 → 返回处 `renders[-1]` 抛 IndexError。补丁与验证见
    `finesplat/patches/stage2_numsteps0.md`。补丁里的兜底渲染沿用了最终渲染那条
    `with_grad=True` 分支，保证同实现。
    ⚠️ **这里曾把「27.47 对 23.40」记成两个渲染分支的差，是错的**：那 4 dB 是相机差
    （坑 15/16），与 `with_grad` 无关——同一份 PLY、同一批 target，只换渲染用的相机就
    能差 4 dB。核不掉的差异先怀疑口径，别急着怀疑实现分支。

15. **自一致评测里，「target 相机」和「context 相机」不是同一套，差 4 dB。** 同一份高斯
    （PLY md5 相同）用 `pred_t_*` 渲是 23.40，用 `pred_i_*` 渲是 27.47。原因是 DA3 对同一批
    图的两路预测本身就不同：`fx` 差 2.50 px（1.16%）、旋转差 0.335°（max 1.324°）、平移
    0.52%，`cx/cy` 完全一致。拆开看**内参 3.30 dB + 外参 0.77 dB**。官方正常用法
    （target 是留出视角）没问题，但在自一致口径下，任何模型侧改进都在跟这 1.16% 的焦距
    误差赛跑。**报自一致数字必须注明用的是哪一路相机**，否则跨实验不可比。

16. **相机口径没锁死之前，小数点后一位的 PSNR 排序没有意义。** 两份渲染用**同一个 PLY**、
    同一批 target，只把渲染相机从 `pred_i`（context 那路）换成 `pred_t`，PSNR 就从 27.46
    掉到 23.40；而这只是 1.16% 的焦距差。判据做法：把渲染图**绕主点缩放 s** 扫一遍
    （`finesplat/15_probe_camera_scale.py`），最佳 s=0.988、与 `fx_ctx/fx_tgt=0.9885` 对上，
    缩放后 26.46（+3.06）——说明那 4 dB 是「整体大了一号」，靠平移（2 px → 19.86）救不回来。
    画面上几乎看不出（人像只是偏大一圈），所以**别用肉眼或 PSNR 单指标裁决口径**：
    先确认两边的 fx/外参是不是同一套，再谈模型好坏。

17. **【2026-11-30 修掉的真 bug】给定位姿必须走官方那套规范系，否则位姿分支凭空掉 5～6 dB。**
    `gt_pose_*` 在 `stage1.py:131-138` 直接早退，**整套 `_shared_scene_normalization` 都不做**；
    而位姿-free 分支对 DA3 预测位姿做了三步（`stage1.py:236-258`）：
    ① 按 context 相机中心的**均值**平移；② 转到「平均 forward / 平均 down / cross」构成的
    平均相机系；③ 再除以 `max|t|`。我之前只在转换脚本里补了第 ③ 步，① ② 没做——
    端侧 JSON 的原点是**物体中心**（`recenterOffset` 已应用到位置上），DA3 的原点是相机阵附近，
    两者世界朝向也差约 180°。于是模型收到的绝对相机位置在训练分布之外。
    - 症状：**不偏，只糊**。绕主点缩放扫描最佳 s=1.000（`15_probe_camera_scale.py`），
      平移 3 px 更差，拉普拉斯方差 0.80×，LPIPS 0.085→0.289；PSNR 掉 4～6.5 dB。
      错位型失败会是最佳 s≠1 或平移能救，这个不是。
    - 交叉实验（case3，同一模型同一图，只改相机）：DA3位姿+DA3内参 28.12 / DA3位姿+JSON内参 26.54
      / JSON位姿+DA3内参 21.41 / JSON位姿+JSON内参 21.65 → **外参主导，内参只值 1.6 dB**。
    - 修法：`PosedDataset` 里直接调用官方 `GeometryBackbone._shared_scene_normalization`
      （不自己重写，避免再走样）。修后 case3 从 21.65 → **26.98**，与位姿-free 的 28.12 只差 1.14 dB。
    - 教训：**两条分支的相机系是不是同一个，要用上游代码验证，不能靠「我归一化过了」自证。**
      判据：把同一批 GT 位姿喂进去，若结果比实测噪声敏感度曲线预期的差一个量级，先查规范系。
    - 顺带确认：Umeyama 对齐显示两套相机是同一几何（中心残差 0.9% 场景尺寸，逐对相对旋转差
      1.03° 均值 / 3.03° 最大，且最优解是纯旋转、无镜像），所以「反 180°」只是世界系不同，
      不是转换写错。

## 3b. 谁在「迭代」、谁在「优化」（这三档常被混为一谈）

- **Stage 2 是网络，不是优化器。** `num_steps=4` 是同一次 forward 里展开 4 步：
  渲 context → 误差图 → PTv3 → token 残差 → 重解码。测试期没有梯度、没有逐场景拟合，
  步数只是「展开深度」，改它不需要重训（但改了就不是官方口径）。
- **推理期唯一的梯度优化是 EPA**（`stage1.py:1040`）：200 步 Adam、lr 1e-4，
  `xyz/feature/scale/rotation/opacity` 全部 `detach()`，只优化 target 的
  `quats/trans`。所以它**不是**「高斯迭代优化」，而且它的 loss 是
  `MSE(render, target_image)` —— **用了 target 图像本身**，没有参考图就没有这个开关。
- **位姿来源三档**（`stage1.py:297-318`）：`gt_pose_gt_intr` 在
  `predict_cameras` 处直接早退，连 DA3 都不跑（省一次前向）；`pred_pose_gt_intr`
  只借 GT 内参；`pred_pose_pred_intr` 全预测。位姿-free 分支的 target 位姿来自
  第二次 DA3 前向 + 到 context 基准的 Sim(3)（`GeometryBackbone._run_da3_and_normalize`）。

## 4. 与调研笔记的关系

- 本目录的架构参数（patch 4 / 4 高斯 / dims / head 64 / nlayer 2-4-8 / G=2 / SH1 / opacity0 /
  scale_bias / 窗口 8 / ε=0.15 / 10368）全部由 `04_audit_repro.py` **从官方 yaml 与源码里读出来再断言**，
  不靠笔记转述。
- 笔记里「Stage 2 head dim 是 16 不是 64」「双渲染」「`_image_offset_version` 让 MVP 权重可复用」
  这几条，本仓在审计脚本里只固化了前两条（可从 yaml/源码字符串判定），第三条是加载时的行为，
  靠 `05_inspect_ckpt.py` 打印 `_image_offset_version` 观察。
- 笔记给的训练三/四阶段（MVP 仓 → 2Xplat 仓 → 本仓 stage2 → end_to_end）本目录**未编排**：
  跨仓训练不在本次范围，且需要 4~8 卡。

## 5. 排错顺序

1. `04_audit_repro.py` 先跑一遍 —— 配置/源码漂移会在这里暴露，而不是在 GPU 上跑 10 分钟后。
2. `05_inspect_ckpt.py` 看三类键是否齐：`model.pose_regressor.*`（DA3）、`stage1*`、`stage2*`。
   缺 DA3 就只能在 `gt_pose_gt_intr` 下跑，位姿-free 会静默用随机初始化的位姿分支。
3. 显存：224²/6v 未剪枝 75K 高斯 + 4 步双渲染，24 GB 够用；视角数上到 24 时先把
   `NUM_VIEWS` 降回来定位是不是 OOM。
4. 图像质量差时先看 `rendering/` 与 `target/` 是否错位：错位 = 位姿问题（DA3 或归一化），
   糊但不偏 = 高斯尺度/数量问题（`scale_bias`、剪枝预算）。

## 6. 指标口径（读日志前先看这段）

- `summary.csv` / `metrics.json` 的列序是 **`psnr, lpips, ssim`**。脚本日志那行
  `Average: 26.787,0.0986,0.8952` 没有表头，按 `psnr, ssim, lpips` 读就会把 SSIM 当成 LPIPS
  （0.89 这种数当 LPIPS 明显不对，但很容易在顺手 `tail` 的时候看漏）。
- **`TARGET_DIR` 缺省 = 自一致**（同批图既 context 又 target），给了 `TARGET_DIR` 才是 NVS。
  两组数字必须成对报，否则别人无法判断是不是在复述自己的输入。
- 剪枝与 EPA 是两条正交的后处理：剪枝改高斯预算（`03`），EPA 只优化 **target** 位姿（`POSE_OPT=1`）。
  本机实测前者几乎无损、后者在留出视角上 +1.8 dB（见 `EXPERIMENTS.md`）——
  所以留出视角掉分先怀疑位姿，别先怀疑高斯数量。
- `cameras.json` 同时给了 context 与 target 的 c2w，是唯一能自查位姿的地方：同一段采集里
  相机到场景中心距离 `|C|` 若波动数倍、相邻帧朝向差又很大，就该怀疑 DA3 的基线/尺度，
  而不是继续调渲染参数。

## 7. 训练链路审计（2026-11-30 晚，file:line 级；编排 = 18/19/20/21/22 + build_train_config.py）

> 前提事实：本地 WSL 官方仓 `~/repos/FineSplat` 与 GitHub `886513c` tarball 逐文件 md5
> 一致（100 个 src 文件零差异），以下行号对该 commit 有效。

1. **两套归一化实现是同一件事，已数值钉死。** 训练数据集走
   `dataset_utils.py:163 _normalize_poses_to_input_frame`（平移到均值相机系 → 转平均朝向 →
   除 max|t|，只缩放平移列）；推理 PosedDataset/Stage1 走 `stage1.py:227
   _shared_scene_normalization`。`06b_audit_train_norm.py` 200 组随机相机对拍最大逐元素差
   = **0.000e+00**。这正是上次 `gt_pose_*` 掉 4～6 dB 教训的反向保险：给定位姿补的那步
   == 训练时数据集做的那步。
2. **训练配置必须带 `inference:` 段**（train/stage2.yaml、end_to_end.yaml 都有）。
   `stage1.py:728-731`：`inference_mode = hasattr(config,"inference")` 为真 `camera_mode` 才生效；
   同时 `inference.ckpt_path` 是 `load_model`（inference_finesplat.py:58-61）加载冻结
   Stage-1 底座的唯一入口，且 `load_ckpt` 只读 checkpoint 的 **`"ema"` 键**（stage1.py:1182）。
   我们的 `09_make_stage1_ckpt.py` 产物正是 `{"ema": ...}`，可直接兜底冒烟。
3. **stage2 训练吃数据集位姿、DA3 全程不跑**：`camera_mode=gt_pose_gt_intr` 在
   `stage1.py:131` 早退。e2e 训练（`pred_pose_pred_intr`）时 DA3 走**训练分支**——
   input+target **单次联合 pass**（`_forward_and_normalize`），不是推理的 context-only +
   Sim(3) 两次 pass。混用两者会得到不同尺度，评测复现不能用训练前向代替。
4. **`LossComputer` 在训练链根本不构建**：`Stage1Model.__init__` 只在
   `not inference_mode` 时建它。train_finesplat 的两份配置都带 `inference:` 段 →
   训练 loss 全在 `train_finesplat.py:425-465` 主循环里手算（mse/l1 + PerceptualLoss +
   可选 lpips），每步渲染都监督、按步数平均；`training.*_loss_weight`（2Xplat stage1.yaml
   那套）与本仓训练无关。
5. **`.mat` 权重是相对路径硬编码**：`loss.py:107 Path("pretrained_weights/imagenet-vgg-verydeep-19.mat")`
   ——**以 cwd 为基准**，训练必须 `cd` 到仓根跑（22_train.sh 已保证）。VGG19 是 MatConvNet
   版（max→avg pooling、缩放 2.6/4.8/3.7/5.6、/255），与 torchvision VGG 权重不通用。
6. **视角桶有隐性帧数门槛**（`dynamic_dataset.py:24-40,105-112`）：
   `_FRAME_DIST_BY_NUM_INPUTS = {2:(30,50),6:(30,50),12:(50,100),24:(100,150),32:(150,200)}`，
   其它视角数直接 `NotImplementedError`；且 `min_dist=min(dist_lo, n_frames-1)` 必须
   ≥ `nv+tv-1`（target_has_input=false）。**自有 DA3 场景 32 帧 → 32 桶不可用**（32+1-1=32>31），
   只能用 [6,12,24]。`build_train_config.py` 按 scene_list 最短帧数自动裁桶，
   `20_selftest_train.py` S3 全场景交叉复核。
7. **训练数据契约 ≠ 推理数据契约**：训练 json 存 **w2c**（`_w2c_stack_to_c2w` 求逆）+
   **磁盘原图分辨率**内参 + `file_path` 相对场景目录（`scene_lists.py` 拼
   `<root>/<split>/<id>/<scene_file>`）；推理 `ext_dataset` 存 c2w + `image_size` 基准内参。
   `19_convert_train_data.py` 按 08 号的取图口径（glob 三类整体 sorted + `view_indices`）
   对齐相机↔图片，并把 504p 内参还原回原图（`scale_factor` 是世界尺度、与内参无关）。
8. **`np.random` 没播种**：`train.seed` 只喂 `torch.manual_seed`（train_finesplat.py:223）。
   帧窗口/`reverse_input_prob`/`shuffle` 全走 `np.random` → batch 组成**不可跨进程复现**。
   这是官方行为，别"顺手修"——修了就和官方基线不同分布了。
9. **EMA 只 rank0、只遍历 `named_parameters`**（train_finesplat.py:242-250、
   training_utils.py:251-256）：buffer（BN running_mean 等）不更新。S6 已钉死该行为。
   ckpt 里 `ema` 段与 `state` 并存；`checkpoint_state(use_ema=True)` 优先 ema，
   legacy `refiner.*` 键自动映射 `stage2.*`（checkpoints.py）。
10. **ckpt 落点 = 仓根同级的 `analysis/train/<train.run>/`**（eval_paths.py:
    `EXPERIMENTS = REPO_ROOT.parent / "analysis"`），除非显式 `train.out_dir`。
    stage2 训练只存 `stage2_state_dict`（剔 `model.*`）；e2e 存全量。续训靠
    `train.resume=true` 拾 `finesplat_last.pt`（含 step/epoch/batch_in_epoch/optimizer）。
11. **`error.stem/rest/layer2` 键名不得改**（stage2.py:105 注释明写"checkpoints store the
    frozen backbone under error.stem/rest/layer2 - do not rename"）。
12. **lr 细节**：`lr_at` 手工实现（train_finesplat.py:228-245），warmup<1 时按总步数比例；
    wsd 平台段在 `total - 0.2*total` 前恒峰、之后 cosine 到 0；`stage2_lr` 会给非 `model.*`
    参数单独分组（peak_lr 覆盖）。AdamW 的 wd 只上 2D+ 参数，1D/`_no_weight_decay` 零衰减
    （training_utils.py:create_optimizer）。S5 全部对拍过。
13. **requirements 缺 scipy**：`loss.py` 用 `scipy.io.loadmat` 读 .mat 但官方
    requirements.txt 没列 scipy（本机 finesplat env 已装 1.16.3，新环境记得补）。
14. **冒烟兜底链**：`21_train_smoke.sh` 缺 `train/stage1_224res.pt` 时用
    `09_make_stage1_ckpt.py` 从 `finesplat_224res.pt` 剥离（语义等价：load_ckpt 只认
    ema 键）；缺 .mat 时退化为纯 MSE。**正式训练必须用官方 train 权重 + .mat**
    （22_train.sh 硬检查，不给兜底）。

## 8. H100 集群执行期踩坑录（2026-12-01/02，STAGE1 执行计划阶段）

> 按「现象 → 根因 → 修法/避坑」记录，全部是本轮从零重训打通过程中真实烧掉的作业轮次。
> 作业号可在 `canada_h100/` 薄壳与 `/data/00950754/logs/` 回查。

### 8a. 训练与环境

1. **1-c 真实 DA3 权重下仍 OOM（两轮返工）**。现象：18 号测速用随机初始化跑通、21 号
   换真实 DA3 权重就爆。第一反应是 DA3 权重激活更大或显存碎片——`expandable_segments`
   加了无效（碎片实测 <5G），方向全错。**根因**：2Xplat 把 FineSplat 的
   `grad_checkpoint_every` 机制注释成了死代码（vt 文件整段被摘），配置里写多少都无效；
   18 号"跑通"是随机初始化下激活分布不同掩盖了它。**修法**：补回 checkpoint 接线
   （`patches/2xplat_da3_grad_ckpt.patch`，锚点插入后 `diff -u` 回生成规范补丁），
   `grad_checkpoint_every: 1` 后 full=[4,2] 峰值 42.1GiB 零 OOM。
   **教训**：单变量改动（权重来源）引发 OOM 时，先 diff 两条代码路径的激活规模，
   别在显存分配器旋钮上试错。
2. **`KeyError: 1` 被数据加载重试吞成 "Failed to load valid sample"**。现象：21 号
   round3 全桶报"样本加载失败"，看起来像数据坏了。**根因**：res_dict 硬编码恒写一条，
   两桶配置下索引越界；`base_dataset` 的 except-retry 把真异常名吞掉。**修法**：
   monkeypatch 探针把原始 traceback 打出来才定位。**教训**：集群上任何"随机换样本"
   式容错都要先临时禁用再看第一现场；错误消息与怀疑对象对不上时，堵重试、放裸异常。
3. **8 卡短跑结论要按口径分栏**。现象：8 rank 到步、loss 有限、ckpt 落盘全过，但预算表
   差点直接拿它当"1-c 长训 210K 步"的依据。**根因**：衔接源 ckpt 是测速短程产物
   （180 步/3 步），非训成的 120K/85K 权重——机制与数值健康已验，效果不可外推。
   **避坑**：验收清单里把"链路健康"与"效果达标"分两栏打勾，防一条 ✅ 掩盖另一条。

### 8b. 数据

4. **扩转作业被 sata 坏区 EIO 崩掉，且盘点漏判残缺目录**。现象：作业失败退出，
   但"目录存在即算转换"的盘点脚本报全部就绪。**根因**：`convert_one` 里
   `fu.result()` 无 try/except，单目录 Errno 5 逃逸崩整个进程池，尾部清单重建也没跑；
   两个残缺目录（半成品）目录名在、内容不齐。**修法**：worker 记失败不阻塞
   （commit e2f903b）；残缺目录改名 `.bad_eio` 留底、HF 重下 zip 重转。
   **教训**：盘点判据必须是"契约文件齐"（如 `opencv_cameras.json` 在场），不是"目录在"。
5. **清单重建可能抹掉全量**。现象：23 号脚本部分运行后 `dl3dv_train.txt` 只剩本次子集。
   **修法**：官方清单在场时改为「磁盘重建 ∩ 官方清单」交集写入。
   **另**：清单行是 `opencv_cameras.json` 路径，比对覆盖要取上级目录名，直接比行会假缺。
6. **预算口径算错 ~3 倍（自查发现）**。现象：文档写"全链 ~439h/19 天"。**根因**：把
   210K/245K 这个**三段加总步数**记成 1-c 单段步数去乘 1-c 步速。**修法**：分段步数
   一律回官方 YAML 的 `max_steps` 核对（1-a 120K / 1-b 85K 衔接 / 1-c 5K），全链 8 卡
   ≈ 142h。官方 README 的 "two steps" 只指外观骨干两段，1-c 入口在 2Xplat 仓、易漏数。

### 8c. 集群与 SSH 操作

7. **SSH 多层转义必坏内联脚本（本轮踩 ≥4 次，同一坑）**。`ssh host "bash -lc '...'"`
   里嵌 heredoc、`$s`、内联 python 引号，经 Git Bash → ssh → bash -lc → python 四层，
   引号/变量必被吃（症状：`SyntaxError`、`while read` 空转、正则变成 `116` 这类残片）。
   **铁律：凡是要在服务器跑的 python/带变量脚本，本地写好 → scp → 远程只执行文件路径。**
8. **`#SBATCH` 必须位于任何 shell 命令之前**，否则该行起全部 SBATCH 被静默忽略
   （资源/日志参数没生效，别误记成"集群忽略文件指令"）。
9. **登录节点无 GPU**（NVML 未初始化）：任何推理/评测必须 sbatch 到计算节点，
   登录节点只做 scontrol/squeue/文件操作。
10. **22 端口间歇 timeout/连接重置**：ping 通但 22 断是已知抖动，等 30~60s 重试即通，
    别在脚本里写紧循环重试。
11. **服务器 git 与本机对齐**：我 scp 过二进制/脚本到代码目录会造成
    "Changes not staged for commit" 阻塞 pull——那些是本机 commit 的**副本**，
    直接 checkout/reset 丢弃即可。纪律：代码只本机 commit，服务器只 pull + 运行；
    作业运行中会 cp 仓库脚本的，先确认目标版本再覆盖（25 号作业改成 PROT 缺失才复制）。

### 8d. 评测闭环（gsplat 连环雷，26/27 号作业）

12. **finesplat env 的 gsplat 装错了来源**。现象：官方推理报 `No CUDA toolkit found.
    gsplat will be disabled`，随后 rasterization 全挂。**根因**：FineSplat README 第 4 步
    要求 `pip install git+https://github.com/QitaoZhao/gsplat.git`（作者 fork，commit
    daad91d，基于 1.4.0），我们装的是 PyPI 1.5.3。**符号归因更正（再审 P2 实证）**：
    此前"fork 一定有 `projection_ewa_3dgs_fused_fwd`、PyPI 没有"写反了方向——拉 fork
    ext.cpp 确认其导出 25 个符号、**没有** ewa 家族（ewa 是 PyPI 1.5.x 引入的），fork
    的入口是 `fully_fused_projection_fwd/bwd`。用 ewa 符号做探针会把**成功的构建判成假
    失败**（27 号作业 SYMBOL_EXIT=1 即此坑，构建实际已完成）。跨版本拷 `.so` 仍不可取：
    Python 侧 `rasterization()` 与 C 符号家族必须同版本配套。
13. **计算节点编译 fork 的三连坑**（同一个 27 号作业修了三轮）：
    ① `CUDA_HOME` 未设 → setup.py `CUDAExtension` 在 **metadata 阶段**就抛
    （不是编译阶段，`pip -v | tail -15` 还会把 traceback 截掉——排错先手动
    `python setup.py egg_info` 复现）；② conda cuda-toolkit 的 CUDA 头在
    `targets/x86_64-linux/include`，env 根 `include/` 是别的包的实体目录，
    torch 找不到 `cuda_runtime.h` → 用软链合并视图目录当 CUDA_HOME（不动 env 实体）；
    ③ `git clone --depth 1` 不带 submodule，glm 头缺失 → nvcc `fatal error:
    glm/glm.hpp`，需 `git submodule update --init --depth 1 .../third_party/glm`。
14. **官方评测通路两处静默坑**（执行计划要点，`evaluate_stage1.py` 已把关）：
    `load_ckpt` 失败只 `print(None)` 不退出（随机权重照跑）；dataset 读某场景失败会
    **随机替换成别的场景**（指标看着正常但身份全错）。必须包装层做 ema 键集对拍 +
    输出场景 ID 逐一致核对。另：`prune_mode` 只在 `eval_prune.py` 生效，主推理入口
    传了等于没传。
15. **官方 140 test 场景有 6 个上游 zip 本身不可用**，HF 重下也补不了。
    **2026-12-02 逐层实测纠偏**（此前笼统记成"5 缺 transforms.json、1 缺 319 png"）：
    典型样本 `1de58be5…` 的真实情况是 **zip 里 `transforms.json` 完好（283KB/319 帧/
    内参+c2w 全有），但 `images_8/` 是空目录、图像文件数 0**，所以整个 zip 只有
    **45002 字节**（正常场景 68–104 MB）；480P/960P 两个包同为 44K。
    **关键判据**：HF tree API 查到的 `size=45002 / lfs.size=45002` 与本地逐字节一致
    → **本地下载没问题，是上游样本本身残缺**，重下无意义（别再花时间试）。
    查法：`curl -s "https://huggingface.co/api/datasets/DL3DV/DL3DV-ALL-480P/tree/main/8K"`
    里按 path 找该 id 看 size；或 `python3 -c "import zipfile;..."` 数 `namelist` 里
    的真实图像条目（`endswith('.png')`），**不要只数目录条目**——空目录在 `-l` 里也占一行。
    评测按 134/140 口径报，逐场景列表可回查 `test_raw_coverage.json`。
    32→31 的协议处置见 `finesplat/protocols/monitor31.md`。

### 8e. 日志解析

16. **训练日志三处格式陷阱**：tqdm 折行（`Forward step: 21 |` 后 LR 换行、
    `Iter time:` 与数值之间换行）——regex 必须 `[Tt]ime:\s*\n?\s*([0-9.]+)s` 跨行；
    MVP 两段日志拼写是 `Forwad`、2Xplat 是 `Forward`（`For(?:wa|wo)rd` 兼容）；
    dmon CSV 表头以 `#` 注释起、fb 在第 8 列。脚本见 `canada_h100/parse_8card_smoke.py`、
    `stat_8card_times.py`。
    **⚠️ 上面这个 `For(?:wa|wo)rd` 写法只管 Forward、**漏了 MVP 的 `Forwad`**（见 8f-18）：
    它展开是 `For`+`wa`+`rd`，能匹配 2Xplat 的 `Forward`，但 MVP 的 `Forwad` 在 `wa` 后
    直接要 `d`、没有 `r`，不匹配。实测：`For(?:wa|wo)rd step` 对 `Forwad` = False、
    对 `Forward` = True；`For[a-z]*d step` 两者皆 True。改判据务必在**真实日志**上
    各跑一次再收工。

### 8f. 判定逻辑自身失效（2026-12-02，最贵的一类坑）

> 这一节全是「检查程序写错了 / 判据选错观测面」，共同特征是：**训练本身没问题，
> 是值守脚本给了错的结论**——要么把成功的判成失败（假失败，白等一轮），
> 要么把失败的判成成功（伪成功，最危险）。凡改判定逻辑，必须准备**能检出错误
> 版本的负例**，只跑正例等于没验证。

17. **⚠️ 旧 ckpt 残留让 1-a 阶段「瞬间成功」，rc=0 伪成功**（作业 201393948，最危险）。
    现象：作业 2 分钟「跑完」，`nvidia-smi dmon` 全零、GPU 从未升载，但 sbatch 日志
    干干净净没有报错，`launch_and_watch` 拿到 rc=0。**根因**：`BASE/ckpt_1a/` 里留着
    上一轮（201393235）的 `ckpt_...0200.pt`，而 MVP 的 `auto_resume_job` 对
    `checkpoint_dir` **会取目录内最新 ckpt 自动恢复**；恢复出 step=200 后
    「已达 train_steps」判定成立 → 直接退出。日志里的铁证是
    `Loaded model from .../ckpt_1a/ckpt_0000000000000200.pt`（1-a 本该随机初始化）。
    **修法**（`24_stage1_8card_smoke_job.bash`，双保险）：
    ① 开跑前清空三个自产 ckpt 目录里本作业的旧 ckpt（打印 `清理旧产物: … 中 N 个`）；
    ② 1-a 加**随机初始化断言**——`fresh_only=1` 且日志出现 `Loaded model from` 直接
    判失败。**排查判据**：任何「跑得异常快 + rc=0」的段，先查 dmon 是否真的升过载，
    再 grep `Loaded model from`，不要只看 exit code。
18. **MVP 不打印逐步步数，旧解析器恒空 → 成功被判失败**（同一轮的第二层坑）。
    现象：1-a 明明存下了 `ckpt_...0200.pt`（398M 参数），`check_log` 却报「终步=0 →
    FAILED」。**根因**：MVP **只有** `Saved checkpoint at step N` 这一处带步数，
    从不打印 `step: N (Param update step: …)`（那是 2Xplat 的格式），而旧解析器只认
    后者。**修法**：三路来源取最大——① `Saved checkpoint at step N`；②
    `For[a-z]*d step: N`；③ ckpt 文件名的数字。第二条的正则要写成 `For[a-z]*d`：
    MVP 日志把 Forward 拼成 **`Forwad`**（少一个 r），`For(?:wa|wo)rd` 这种写法匹配不了
    两种（`w` 后紧跟 `a` 又要求 `d`，遇 `r` 失败）。**通用教训**：解析日志前先在真实
    日志上 `grep` 一次确认格式，别照抄别的仓的格式。
19. **拿测速 yaml 当短跑基准 = 偷偷压缩 LR horizon**（违反 W4/W5）。
    现象：24 号旧版以 `stage1_speedtest/yaml/*_full.yaml` 为源，那些文件的
    `train_steps` 是测速时的缩短值（180/140/120）。**后果**：短跑虽短，但 warmup 与
    cosine 的 horizon 一起被压缩到 180，**短跑看到的 LR 轨迹不代表正式配置**，
    用它验「早停不改 horizon」等于自证。**修法**：改以官方 `finesplat/configs/stage1/
    *.server.yaml` 为源（120000/120000/5000，warmup 3000/3000/0），**只加
    `stop_steps`、不动 `train_steps`，也不动 `checkpoint_every`**（保留官方值，
    这样 `ckpt_200` 只能由 stop_cap 的末步保存产生，顺带验证该机制在 8 卡生效）。
    **注意**：1-c 的 `train_steps` 行带行尾注释（`train_steps: 5000 # 8 GPUs`），
    插入正则要用 `^(\\s*train_steps:[^\\n]*)$` 而不是 `\\d+$`。
20. **lpips 是 1/8192 量化值，按 1e-4 核「summary == 逐帧均值」会把真实结果全判死**
    （评测闭环伪失败，最典型的「判据过紧」）。现象：新加的聚合核对让 4 组真实评测
    全失败（25/21/28/29 个场景）。**根因**：lpips 逐帧值全是 **1/8192 的整数倍**
    （如 0.0859375 = 704/8192，低精度量化），`summary` 是低精度下算的均值再量化一次，
    两边天然差 1 个以上台阶；实测固有差 **2.4e-4 ~ 1.95e-3**，而容差设了 1e-4。
    **修法**：绝对 + 相对**双判据**（两者都超才判不合格）——
    `AGG_TOL = {psnr:1e-4, ssim:1e-4, lpips:2e-3}`、
    `AGG_REL_TOL = {psnr:1e-3, ssim:2e-3, lpips:5e-3}`。实测真实最坏值
    dv=1.95e-3 但 rel 仅 0.27% → 通过；负例注入 +1.0（rel 4.8%）→ 仍判失败。
    **教训**：核「聚合是否官方口径」时，容差必须按**该指标的真实数值精度**定，
    凭空拍一个 1e-4 会把正确结果判死；改完必须用**已有真实产物**复判
    （`finesplat/recheck_existing_eval.py`，不做推理、只重跑判定，秒级）。
21. **`per_view` 先转 `set` 再比集合，重复帧被折叠查不出**。现象：负例 N13 注入
    重复 target 帧，旧逻辑 `set(views) == set(tgt)` 依然成立 → rc=0 错误成功。
    **修法**：先比**长度**（`len(views) == len(tgt)`，不等即报「疑帧重复/缺失」），
    再比集合内容，最后才 `per_view_ok`。**通用**：任何「集合相同」的校验都要先问
    一句「重复元素会不会被吃掉」。
22. **`if sname and sname != dir_scene` 放过缺失 `scene_name`**。现象：负例 N14 删掉
    `summary.scene_name`，旧逻辑因为 falsy 直接跳过 → 身份核对形同虚设。
    **修法**：`scene_name` 必须存在且非空（缺失/空串即 issue），再做相等比较。
    判据要写成「必须满足」，不是「不满足才报错」。
23. **补丁脚本的 AST 校验函数写好了但没被调用**（`fix_ema_resume.py`）。现象：文档
    宣称「AST 静态核验通过」，实际 `ast_check()` 从未在 `main()` 里调用，且函数体用了
    `re` 却没 `import re`——一旦真调用会 NameError。**修法**：main 对两仓文件逐个调
    `ast_check`，补 `import re`，并加 `--selftest` 用**正例+反例**两条路径自检
    （反例 = 无 `if cur_step` 包裹的 `update_ema(decay=0)`，必须被判失败）。
    **通用**：凡是「静态校验/断言函数」，必须有自检证明它**能失败**；只跑通过路径
    等于没有校验。
24. **作业引用的脚本路径 ≠ 我上传的路径，同一份代码两处都要放**（作业 201393895）。
    现象：29 号作业首跑 `PROBE_FAILED`，但脚本在 `eval_prototype/` 里明明存在。
    **根因**：作业里写的是 **仓内路径**（`/data/00950754/code/media_code/finesplat/…`），
    我只 base64 推到了 `eval_prototype/`。**修法**：部署清单里两处都同步
    （`eval_prototype/` 供手工调用、仓内 `finesplat/` 供作业引用）；作业脚本对
    依赖文件先 `[ -f ]` 检查并在缺失时**立刻失败**，不要让它跑到中途才炸。
25. **「跑完」和「跑对」必须分开验，rc=0 什么都证明不了**。汇总本轮所有伪成功：
    旧 ckpt 误恢复（rc=0）、判据过松放过重复帧（rc=0）、`ALL_EVAL_DONE` 无条件成功
    （作业 26 号旧版）。**统一原则**（已落到各脚本）：① 退出码必须来自
    `wait "$pid"` 的真实值，超时用 124 区分、不许 kill 后 `return 0`；② 每段还要断言
    **期望终步**、**ckpt 可读且步号匹配**、**初始化方式**；③ 多任务循环聚合失败数，
    任一失败整个 job 非零退出；④ 判据本身要有负例证明能失败。
26. **MVP 的 `Loaded model from` 会换行，单行 grep 只能拿到空尾巴**（本轮第三次
    栽在"日志格式假设"上）。现象：`grep -oE "Loaded model from .+"` 明明第 64 行有
    这条，却匹配不到内容或整条为空。**根因**：MVP 打印是
    `Loaded model from \n<path>, the status \nis <All keys matched successfully>`
    —— **路径在下一行**（也印证 8e-16 那条"tqdm 折行"的普适性）。
    **修法**：先 `tr '\n' ' ' < log` 压平再匹配，或用 `grep -A1` 取下一行。
    **判据用途**：1-a 该行为空（必须随机初始化）、1-b 该行必须指向 `ckpt_1a`
    （衔接成功）、1-c 走 2Xplat 的 `mvp_weights_path` **根本不打印这条**——
    三段日志格式不同，不能用一个判据套三段。脚本见
    `canada_h100/30_stage1_chain_verify.sh`。

### 8g. 「干净副本重建」关（2026-12-02，W0 最后一项）

> 目标不是再写一份清单，而是**用清单重建一次并证明结果相同**。判据是逐文件
> SHA256 对拍，不是「部署脚本 rc=0」。脚本 `finesplat/freeze_rebuild_verify.py`，
> 集群入口 `canada_h100/32_freeze_rebuild.sh`。

27. **⚠️ 上游自带的数据清单不是正式清单，直接沿用会训错数据**（本轮最实质的发现）。
    clone 干净 MVP 后，`git show HEAD:data/dl3dv_train.txt` 是 **9995 行**，且路径前缀
    是 **`dl3dv_undistort_hr/`**（去畸变版本！）——而正式训练用的是
    `dl3dv_480_fs/train/<id>/opencv_cameras.json` 的 **10347 行**未去畸变清单
    （去畸变口径已在「同帧数据对拍」项钉死为"官方未去畸变 images_8"）。
    2Xplat 上游清单则是 **10350 行 + `path/to/dl3dv/` 占位前缀**（拷不到数据）。
    **后果**：按 setup 原逻辑从干净上游部署，1-a/1-b 会吃到去畸变子集，
    与已验证的 10347 行口径不一致，而**哈希对拍也照不出这个问题**（两边都错）。
    **修法**：`stage1_deploy.py` 增 `--scene-json-list/--scene-json-dir` 与
    `--require-data-rebuild`，由 `train_scenes.txt` 确定性生成清单；
    `stage1ab_setup.py --only-data` 独立成一步，`--check` 比对**内容**（不只行数）。
    重建后两仓清单 sha256 一致（`8655942182d1`）、10347 行，与现网逐字节相同。
28. **「哈希一致」不等于「补丁在位」——两边可能一起漏**。第一版对拍只比文件哈希，
    如果部署链少打一个补丁、而现网也恰好没打，哈希就一致了。**修法**：重建副本还要
    独立过一遍 `stage1_deploy.py --check`（9 项标记 + AST）和
    `verify_ema_restore_instant.py` 的**正例+反例**。实测重建副本：MVP/2Xplat 两
    flavor 探针均 4/4 PASS，`--simulate-bug` 都能检出（说明是同一份真代码）。
29. **`.bak_stage1` 是部署产物、`*.bak_ckpt` 是手工残留，分类错了判据就漏**。
    第一版把所有 `.bak*` 都归为「历史残留、允许差异」，结果 4 个 `*.bak_stage1`
    被放过。**但它们是 setup 幂等备份，内容=上游原文件**，一旦上游 commit 漂移，
    这里就会先暴露。**修法**：`ARTIFACT_PAT` 只留手工产物
    （`*.bak_ckpt` / `*_smoke.txt` / `_probe_scene/`），`.bak_stage1` 归入**必须复现**。
    改分类后 15 个部署产物全部 SAM，反向检查确认重建副本**不多出任何脏文件**
    （`git status -uall` 差集为空）。
30. **对拍器必须有判别力自检，否则「全部 SAME」可能只是比较函数恒真**。
    `freeze_rebuild_verify.py --selftest` 覆盖 6 类：同文件→SAME、改一字节→DIFF、
    **只差 CRLF→DIFF**（防 Windows 写回污染被当等价）、副本缺文件→FRESH_MISSING、
    ARTIFACT 分类正反例、`.bak_stage1` 必须判"需复现"。本机与服务器各跑一次均全 PASS。
31. **冻结清单的路径写死会让「对拍」无法进行**。旧 `collect_freeze_manifest.py` 把
    `MEDIA_CODE`/三仓路径写成常量，只能采现网，没法采重建副本。
    **修法**：全部参数化（`--mvp-root/--twoxplat-root/--finesplat-root/--media-code`）
    并加 `--label live|fresh`；新增 `data_lists`（行数+SHA）、`finesplat_sources`
    （FineSplat 非 git 解压部署，靠 10 个关键文件 SHA 冻结）。
    **清单条目也要查漏**：`2xplat_da3_grad_ckpt.patch`（决定 1-c 官方 batch 是否 OOM）
    此前根本没进清单，本轮补入；现 23 条 patches 全部有 SHA、无 missing。

### 8h. 2Xplat 8 卡长程恢复（2026-12-02，最后一个关卡）

> 单卡 40 步那次（29 号作业 16/16）证明不了 8 卡：ckpt 只由 rank0 存，8 个 rank
> 各自 `load_state_dict`，任一 rank 失败会撞 NCCL。判据
> `finesplat/compare_2xplat_8card_resume.py`，作业 `canada_h100/33_*`，
> 判别力自检 `finesplat/test_2xplat_resume_negatives.py`（10/10）。

32. **⚠️ 8 卡 DDP 不能逐位复现，「逐张量对拍」这条判据在 8 卡下根本不成立**
    （本轮最贵的教训，浪费两次作业）。现象：33 号首跑 A（连续）与 B1（同配置、
    同 epoch0、同 seed777）到 step2 就出现 1e-5 的 loss 差，到 step120 的 ckpt
    差 1.461e-03，被 2e-4 阈值判 FAIL。**验证方式**：专门跑 34 号确定性对照——
    同一配置、同样 8 卡、**连跑两次只有 20 步**，ckpt 就差了 model 2.689e-04 /
    ema 3.338e-06。结论：这是 NCCL allreduce 归约顺序 + bf16 autocast 的固有
    非确定性，**不是恢复 bug**（单卡能逐位对拍，8 卡不能）。
    **修法**：8 卡判据改「同分布容差 1e-2 + 恢复点连续性」，不判逐张量相等。
    **通用**：任何"两次应完全相同"的判据，先在**目标硬件**上做一次"同配置重复跑"
    对照，确认它本就可复现，否则判据一定误杀。
33. **判「恢复是否连续」不能拿 loss 的逐步相对差 <1% 卡**。现象：改成看 A/B1
    loss 轨迹后仍 FAIL——最大相对差 16.5%（step 58）。**查真相**：loss 本身逐
    batch 波动极大，A 的**相邻步相对跳变中位就有 15.5%、最大 130%**；用 1% 卡它
    必然失败，那是判据脱离指标精度。**修法**：把 B2 恢复点跳变（B1 的 step120 →
    B2 的 step121，跨进程相接，因 B2 日志没有 120 这一步）与**同进程常规步跳变
    分布**比：实测恢复点 3.19e-02 ≪ 常规中位 1.55e-01，说明恢复连续、没有突跳；
    再补一条「两进程跳变分布同阶（比值 0.3~3）」防整体数值异常。若 optimizer/EMA
    没恢复，恢复点会出现远超常规分布的突跳。
34. **heredoc 里的 python 出错会被 `$?` 后面的命令吃掉，作业白跑到 FileNotFoundError**
    （34 号连踩两次）。现象：`"$PYGEN" - <<'PYEOF' ... PYEOF` 里生成器抛
    NameError/SyntaxError，但紧接着的 `echo`/`grep` 把退出码覆盖，作业一路跑到
    torchrun 才报 `FileNotFoundError: .../D1.yaml`，看日志像训练启动失败，实则
    yaml 从未生成。**修法**：① heredoc 后**紧跟硬断言** `[ -f ... ] || exit 1`；
    ② 关键字段再断言（如 `train_steps == 5000`）；③ 提交前用
    `python -c "compile(heredoc)"` 本地校验内嵌脚本（本次已做）。
    **附带坑**：heredoc 用带引号形式（`<<'PYEOF'`）时**不展开 shell 变量**，
    里面写 `$WORK` 会 NameError——改用 python 侧重新拼 `BASE + "/work"`。
35. **`print_rank0` 会把 `[stage1c] ` 前缀和内容拆成两行**。现象：判据要求
    `\[stage1c\] resumed: keep EMA restored`，实际日志是
    ` resumed: keep EMA restored by auto_resume_job`（前缀行尾被截断）。
    **修法**：只匹配内容本体 `resumed: keep EMA restored`，不要求行首标记。
    这是本会话第 3 次栽在"日志换行"上（8e-16 tqdm 折行、8f-26 `Loaded model from`
    路径在下一行），**凡按日志判据，先 `cat -A` 看一眼真实分行**。
36. **判据必须有判别力自检，否则「全 PASS」可能只是恒真**。本关补
    `test_2xplat_resume_negatives.py`：基线（真实产物未注入）必须 rc=0，再注入
    10 类错误——删 B2.exit / B2.exit=1 / 抹 Resumed EMA / 抹 keep EMA restored /
    删 restore_probe / bug_detected=false / 步号伪重跑 / 删 ckpt_240 / dmon 只留
    4 卡 / 注入 OOM——**10/10 全部被检出**。**性能坑**：首版用软链真实 23GB ckpt，
    每个用例 torch.load 读满 23GB，跑到第 7 个就超时；改合成 4×4 小张量（判据只
    用 model/ema/两个 step 键）后 10 个用例秒级跑完。
37. **`stop_steps` 在 2Xplat 的接线必须核对「只影响停止/保存，不影响调度」**。
    实测源码：`total_forward_steps` 只用于 ① 循环退出 ② 末步累积边界 ③ 末步保存，
    而 `create_lr_scheduler(optimizer, param_update_steps, ...)` 用的是
    `param_update_steps = train_steps = 5000`。故本关 `stop_steps=240` 下 LR 仍
    恒为 2e-5（warmup=0 的 cosine 才起步），三段日志 LR 完全相同——这既证明
    horizon 未被压缩，也说明 **warmup=0 时短程内 LR 没有区分度**，不能只靠它判
    调度恢复，还要看 scheduler state 恢复日志 + 恢复点连续性。
38. **`stage1_deploy.py --check` 曾真的会写文件**（GPT 复审指出，已修并实证）。
    根因：`--check` 只传给了 setup 两步，`fix_ema_resume.py` / `patch_stop_cap.py`
    仍是"无条件执行"——于是"只审计"的调用实际改写了工作副本，而我又拿它去审计
    重建副本，等于污染了刚对拍干净的产物。**修法**：两个子脚本各加 `--check`
    （只核标记 + AST，不写盘），`stage1_deploy` 把 `--check` 透传下去。
    **实证**：重建副本 `--check` 前后 `find -printf %T@` 对拍 mtime 完全未变；
    负例目录（四个文件都是 `x=1`）两脚本 `--check` 均 rc=1 且 md5 未变。
    **教训**：写"只读"模式时，要把**每个** downstream 步骤都串上，漏一个就等于没只读。
39. **NaN 判据只查 "NaN or Inf loss" 会漏掉"指标自己写成 nan"**（GPT 复审指出）。
    2Xplat 有两种表现：① 显式打印 `NaN or Inf loss at step N`（跳过该次更新）；
    ② 指标本身是 `loss: nan` / `psnr: -inf`。只查 ① 时 ② 会静默通过。
    **修法**：两条都查——`NaN or Inf loss` 计数 + `(?:loss|*_loss|psnr):\s*(-?nan|-?inf)`
    计数，任一非零即失败。负例 N11（往 B2 日志追加 `loss: nan`）验证能检出。
40. **⚠️ 用 NaN 做比较会「静默通过」——这是判据里最阴的一类**（GPT 第三轮复核 P1）。
    现象：`d = (a - b).abs().max().item(); if d > worst: worst = d`。当 `d` 是
    `nan` 时，`nan > worst` **恒为 False**，于是 `worst` 停在初值 0.0 ——
    两个 ckpt 里只要有一侧是 NaN，判据就报告「零差异，完全一致」。
    Inf 同样会污染（`inf - inf = nan`）。**修法**：比差之前先
    `torch.isfinite(x).all()` 校验两侧，不有限直接返回 `inf`（判失败）。
    `optimizer` 的 `exp_avg`（Adam 二阶矩）是 NaN 高发区，也要同样处理。
    **通用**：凡「取最大/最小再比较」的判据，先想清楚 NaN 会走到哪个分支；
    默认 `if x > best` 这种写法对 NaN 是**静默跳过**，不是报错。
41. **dmon 解析必须读表头，且要逐组验证**（GPT 复核 P1，两个独立问题）。
    ① **列号不能硬编码**：`-s um` 是 `# gpu sm mem enc dec jpg ofa fb bar1 ccpm`，
    但加 `-t` 后前面多一列 `#Time`，硬编码 `parts[0]/parts[7]` 立刻错位。
    正确做法是从 `#` 行里 `index("gpu")` / `index("fb")`。
    ② **不能合并三组日志判 8 卡**：A/B1/B2 三份 csv 合并只能证明"某组用过 8 卡"，
    不能证明 B2（恢复组）也参与。要逐组各判「升载 GPU 恰好是 0~7 这 8 个身份」。
    负例 N17（带时间戳）/N18（B2 缺 1 卡）验证两种错法都能被检出。
42. **「只读审计」入口要把只读串到每一步，否则等于没只读**（GPT 复核 P2）。
    `stage1_deploy.py --check` 原来只把 `--check` 传给 setup 两步，
    `fix_ema_resume.py` / `patch_stop_cap.py` 仍无条件执行 → 拿它审计重建副本时
    **实际改写了刚对拍干净的文件**。修法：两子脚本各加 `--check`（只核标记+AST），
    主入口透传。另一处：`--stage ab` 原来也传 `--twoxplat-root <mvp_root>`，
    等于拿 MVP 目录当 2Xplat 改；现按 stage 只给对应仓。
    **实证**：三种 stage 在重建副本上 `--check` 均 rc=0 且 mtime 前后不变；
    缺补丁副本三种 stage 均 rc=1 且 md5 不变；前序步骤失败即停止后续（`_chain`）。
43. **对拍里 live/fresh 传同一个配置路径 = 只证明重复读了同一份文件**（GPT 复核 P2）。
    原 `freeze_rebuild_verify.py` 两侧都用 `--media-code-finesplat <现网路径>`，
    两份 manifest 的 `configs[].path` 指向同一物理文件，哈希相等毫无信息量。
    修法：fresh 侧另建 `finesplat_copy/`（复制 configs/patches/protocols +
    收集器本体），让重建侧读自己的副本；并把「反向差集为空」从口头观察改成
    **程序断言**（`fresh 脏文件集合 - live 脏文件集合 == 空`，逐仓 PASS/FAIL）。
    重跑：RC=0、15/15 复现、反向断言两边 PASS（MVP live=10 fresh=10、2Xplat 5/5）。


44. **"声称修了四项"不等于复核的四项都修了——要逐条回读原文核状态**（本轮回读自查）。
    GPT 第三轮复核共 4 项 P1/P2，上一轮我在对齐记录里给了 4 行"修法/证据"表，
    但回读代码才发现其中**两项当时根本没做**：① 26 号评测入口仍指
    `output/eval_prototype/evaluate_stage1.py`（手工副本 md5 `d2c57607`、
    `grep -c monitor31`=**0**），与仓内受版本管理的 `7b993bac`（12 处 monitor31）
    不是同一份代码，且协议还是 `monitor32` 不传 `--strict`；② 冻结清单 `configs`
    段只有 3 份**源模板**，24/33 号运行时**生成的实际启动 YAML**
    （`1a/1b/1c/A/B1/B2`，含 stop_steps 覆盖）根本没入清单。
    **教训**：写"应审查修复"表时，每一行都要有当轮新增的实测输出对应；
    否则容易把"我知道该怎么修"记成"已修"。检查方法：对每行证据去跑一次能失败的负例。

45. **源模板哈希一致 ≠ 训练用的是那份配置**（GPT P2，容易漏的"配置身份"层）。
    训练作业普遍是"读官方模板 → 运行时改几个键 → 写 `output/*/yaml/*.yaml` 再启动"。
    只冻结模板时，改键的那一步完全在证据之外：模板哈希相同仍可能跑的是
    `train_steps=180` 的测速配置（本仓真出过这个事故，见 8c）。
    **修法**：清单加 `run_configs` 段，记每份启动 YAML 的 SHA + 相对源模板的
    标量键覆盖差异（changed/added/removed + 模板路径），并让对拍脚本把它纳入逐项
    SAME/DIFF；`--run-yaml-dir` 可重复传多个作业目录。
    **实测**：6 份启动 YAML 全 SAME，覆盖差异如实记录——`1a` changed=1、
    `1b`=2、`1c`=5 且都只 `+stop_steps`；`A/B1/B2` 各 changed=6 且
    `+reset_training_state +stop_steps`。这样"哪份配置被跑过"有据可查。

46. **DL3DV 的位姿换算里，最不能省的是 `C_FLIP` 而不是 `applied_transform`**
    （2026-12-03，`24_audit_dl3dv_pose.py`，经同日独立复审修订两轮后的**当前结论**）。
    **前提事实（已多次复核）**：原始 DL3DV 的 `transform_matrix` 是 **OpenGL c2w**；
    23 号转成 `w2c = inv(A4 @ T @ C_FLIP)`；现网产物、以及**正式训练实际读的
    10347 条清单指向的 json**，抽样逐位等于这个式子（24 号 P2 12/12；直接扫训练
    清单另抽 20/20，`withC` 误差 0.0、漏 C 式误差 6～17）。
    **两个因子的作用不同，这是本条要留的核心**：
    - `A4`（世界侧左乘）：被 per-scene `_normalize_poses_to_input_frame` 消去。
      真实场景实测平移差 1.2e-07、旋转差 1.2e-07（float32 噪声级）。写错不报错。
    - `C_FLIP`（相机侧右乘）：**相机中心逐位不变**（C 无平移），但
      `w2c_bad = C @ w2c_ok`，等价于每个相机绕 x 轴 180°。实测同一像素的世界
      射线夹角：**中心像素恒为 180.000°**，四角 143.44°。也就是正确相机系下
      z>0 的点在错误相机系下全部 z<0（落到相机背后）。
      相对旋转会变成 `C·R_rel·C`（实测残差 0.00e+00 与该式吻合）。
    **不要写"相对位姿不变"**——第一版曾这么写，实测真实场景相对旋转差 2.75～20.3，
    是错的；正确说法是"相机中心不变、相对旋转被 C 共轭、射线方向整体反"。
    **通用教训**：位姿换基要区分两类方向——**世界侧左乘会被 per-scene 归一化吃掉；
    相机侧右乘不会，它改的是逐相机轴定义**。判据别用"归一化后旋转差多少度"：
    那依赖平均相机系是否合法（六相机等角圆环会让 forward 均值退化为 ~1e-16，
    旋转块 det≈4e-10、正交误差 1.0，此时算出的角度是浮点噪声）；
    也不必用"相对位姿变化"（会被误当成发现不了）。可靠判据是 P2 的逐位对拍 +
    P3b 的像素射线夹角。
    **边界**：以上只证明"转换正确、漏 C 会毁监督"，**不证明 12K 模糊由位姿引起**
    —— 训练数据本身是对的，见 `STAGE1_ALIGNMENT.md` 同日复审。
    审计落在 `finesplat/24_audit_dl3dv_pose.py`（P1/P2/P3 三段，默认 10～15 场景抽样，
    `--scan-only` 可大样本扫产物），换数据集时照它改 fixture 即可复用。

47. **`output/` 下手工副本会静默变成"实际执行代码"**（26 号入口事故的模式）。
    作业脚本里写绝对路径 `output/eval_prototype/xxx.py` 时，那份副本一旦落后于仓内，
    作业跑的就不是经过测试/评审的版本，而日志里看不出任何异常（照常 rc=0 出报告）。
    本仓已有两次：29 号探针（NOTES 8f 记过）、26 号评测（本轮）。
    **修法两条一起上**：① 入口改指**仓内受 git 管理**的路径；
    ② 加**版本前置门**——`grep` 关键分支不存在就 `exit`，并把 md5 + git commit
    落盘（`eval_script_md5.txt`）。只做 ① 不够：下次有人"临时改一下"又会漂。

48. **960P 转换的「硬件上限」结论是错的，真因是 workers 过多 + 单盘 linear LVM**
    （2026-12-10，四轮实测推翻旧结论）。

    **旧结论错在哪**（三处口径缺陷，可复现）：
    ① 用 `327MB / 301s` 推算"写盘 1.1MB/s"，但计时含 `os.sync()`——它同步**整个系统**
       所有挂载点的脏页。实测本机有 tmux server 累计写过 2.97TB、某 bash 写过 596GB，
       这些排队时间被算到了本任务头上。
    ② 把 `r_await=636ms` 当寻道耗时。`await` 含**排队**时间，高并发自身就会抬高它，
       不能用来推算单文件带宽。
    ③ 「26.8h」与「总吞吐 6.3MB/s」对不上账：2.8TB @ 6.3MB/s 需要 123h。
       **两个数字里必有一个是错的**——事实上两个都错（见下）。

    **实测硬件真相**（全部有命令可复现）：
    | 项目 | 实测 | 依据 |
    |---|---|---|
    | `/data/sata` 布局 | **linear LVM，不是 stripe** | 写 10GB，`sdd` +10.00GB，其余 5 盘 +0.00 |
    | 单盘顺序写 | 112 MB/s | `dd bs=1M count=10240 oflag=direct` → 95.8s |
    | 单盘顺序读 | 106 MB/s | `dd bs=1M iflag=direct` 210MB → 1.99s |
    | 源 zip 与产物 | **同一 LVM、同一组盘** | 两者 `df` 都是 `satavg-satalv` |
    | 脏页阈值 | `dirty_background_ratio=10%` = **151GB** | `/proc/sys/vm/*`，内存 1512GB |

    **关键：短窗口测速在本机全部无效。** 151GB 脏页阈值意味着写 1~2GB 完全被内存吸收，
    测出的是内存速度。首轮 bench 用 6 个 zip（1.6GB）跑出 459/742 MB/s 全是假值；
    第二轮 1.3GB 跑出 290/463 MB/s 同样是假值。**必须跨过阈值、看 `Dirty` 是否稳定。**

    **唯一可信的对照（各组 ≥8 分钟，Dirty 全程稳定在 0.2~5GB）**：
    | workers | 场景/分钟 | MB/s | 说明 |
    |---|---|---|---|
    | 1 | 5.23 | 27.2 | 43 场景 / 13.3GB / 8.2min |
    | **2** | **6.34** | **34.4** | **最快**，52 场景 / 16.9GB / 8.2min |
    | 3 | 5.2 | ~21 | 原生产配置（1127 场景 mtime 时间序列） |
    | 4 | 2.33 | 9.5 | 比 w1 还慢 2.2 倍 |

    → **worker 越多越慢**（w4 只有 w2 的 37%）。多个进程在**同一块盘**上交替读源 zip
    和写目标文件，机械盘寻道被彻底打乱。这与「并发能提速」的直觉相反，但符合
    "读写共用一块盘"的物理事实：单盘同时读+写的上限约 55MB/s，w2 的 34MB/s 已用到 62%，
    w4 因队列拥堵反而跌到 9.5。

    **被证伪的两个"优化"**（都试过，别重试）：
    ① **按 zip 物理顺序读**（`header_offset` 递增）代替 `sorted(names)`：
       寻道跨度确实从 24537MB 降到 200MB（**放大 117~135 倍**，9 个样本一致），
       但 O_DIRECT 实测耗时只快 **1.13x**，两个样本还更慢。
       **「寻道跨度」是个会骗人的指标**——它算的是磁头移动距离，不是实际代价。
    ② **整包读进内存再解压**：反而慢 32%（中位 0.68x，4 个样本全更慢），
       多一次完整内存拷贝 + 一份峰值内存占用，抵消了顺序读的收益。

    **正确结论**：当前 21~34 MB/s 已逼近「单盘读写共享」的实际上限，
    **调 workers 是唯一有效杠杆**（w3→w2 约 +21%），改代码读法无收益。
    若要把转换时间再砍一半，**唯一办法是换盘**：把源 zip 或产物之一放到独立的
    SSD/NVMe（`/data` 有 309G 空闲，容量不够全量，但可做分批暂存）。

    **ETA 口径（按 w2 实测重算）**：待转 10347-1252 = **9095 场景**，均 265MB/场景
    = 2.36TB。按 w2 的 6.34 场景/分钟 → **23.9 小时**；按实测 34.4MB/s → 20.0 小时。
    取保守值 **约 24 小时**（旧结论 26.8h 的数字碰巧接近，但**推导是错的**，
    不能因为"结果差不多"就认为过程对）。

    **本机测速的三条铁律**（换机器/换任务都适用）：
    - 禁用 `os.sync()` 计时，改读 `/proc/self/io:write_bytes`（只算本进程真实落盘）
    - 禁用 `<10 分钟` 的窗口，必须先看 `Dirty` 是否稳定在阈值以下
    - 禁用单 worker 耗时 × 场景数，必须多组**不相交**场景并行对照（否则 page cache 让后组虚高）
