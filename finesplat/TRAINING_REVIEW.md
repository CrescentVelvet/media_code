# FineSplat 训练复现评审 — 数据 / 结构 / 耗时 / 增训路线

> 写给：领导汇报 + 自己备忘。生成日期 2026-12-01。
> 数字来源标注约定：**[yaml]** = 官方仓 `886513c` 配置文件原文（WSL `~/repos/FineSplat`，与 GitHub tarball 逐文件 md5 一致）；**[A.x]** = 论文附录；**[实测]** = 本机 3090 / EXPERIMENTS.md；**【待核实】** = 未钉死，汇报前需补。
> 代码落点见 `NOTES.md` §2/§7，本文不重复。

## 0. 结论摘要（先给判断）

1. **数据**：官方全程只用 **DL3DV-ALL-480P**（我们手上 2916 个可用场景 × 平均数百帧，≈320 GB）。训练监督是**纯 RGB**——没有 depth、没有 mask、没有 3D GT；相机位姿/内参是数据集自带的 COLMAP 级 GT（经 `23_prepare_dl3dv.py` 对拍转换，与官方处理包逐字段 <1e-9）。
2. **结构**：三段合成一个网络——DA3-Giant（位姿/内参）+ MVP 式外观骨干（Stage 1，4×4 patch → 4 子像素高斯）+ PTv3 误差反馈精修（Stage 2，13.2M）。与 2Xplat/MVP 的区别见 §3.3，一句话：**Stage 1 是「MVP 骨架 + 2Xplat 的 DA3 几何专家 + 更细的 patch 头」，Stage 2 是 FineSplat 全新引入的**。
3. **耗时**：论文 A.2 给了卡数×步数（120K+120K[用85K]+5K+20K+10K），**不给墙钟**。我们只覆盖最后两段（本仓），前两段跨仓未编排。墙钟必须用 H100 smoke 实测 s/step 折算，本文给公式和锚点，不给编造数。
4. **「放弃 Stage-2、只增训 Stage 1」——可行，且顺序本来就对**（官方就是先 Stage 1 全部定稿，才在上面训 Stage 2）。但有三个硬前提（§5.2）：增训段选 1-b/1-c 要定、自有数据必须凑得出 ≥6 图序列、热启动从官方 `train/stage1_224res.pt` 剥 `model.*`。风险也要讲清：Stage 2 的误差反馈对细结构（鼻翼、发丝）是独立贡献源，放弃它 = 天花板降低，需要拿 Stage-1-only 对照数字说话。

---

## 1. 训练数据详解

### 1.1 官方口径：DL3DV-ALL-480P 一个数据集打天下

- 论文 A.1 Setup：**只用 DL3DV 训练，零 dataset-specific 微调**，同一权重直接测 DL3DV / RE10K / ScanNet++ / Mip-NeRF 360。这是它泛化主张的核心，也是我们增训决策的参照系（增训 = 主动放弃"零微调"卖点，换人物域质量）。
- 场景数：论文**未给**【待核实，可查 HF 官方处理包目录数】。我们本地实测口径：DL3DV-ALL-480P zip 3037 个，与官方 `train_scenes.txt` 交集 **2916**；官方处理包 fixture 场景（`e883bd3e…`）为 **384 帧**。
- 体量：单场景 ≈110 MB（images_8 PNG + json），全量 ≈ **320 GB**，落 `/data/sata/00950754/dl3dv/dl3dv_480_fs/`。

### 1.2 单个训练样本长什么样（`opencv_cameras.json`，逐字段）

```jsonc
{
  "scene_name": "e883bd3e…",          // 384 帧
  "frames": [{
    "file_path": "images_8/frame_00001.png",  // 磁盘原图 480×270
    "w2c":  [[4×4 嵌套 list]],                // OpenCV 约定（+z 朝前）
    "w": 480, "h": 270,                       // 内参基准 = 磁盘原图分辨率
    "fx": 205.647, "fy": 206.037, "cx": 240.0, "cy": 135.0
  }, ...]
}
```

四个要点，每个都钉死过（`23_prepare_dl3dv.py` docstring + fixture 对拍）：

1. **图像**：原样复制 zip 内 `images_8/*.png` 字节（与官方处理包逐字节 md5 一致）。480P 版 zip 的 `images_8` 是 3840×2160 的 /8 → **480×270**。DL3DV 原视频是移动拍摄、有畸变，但**官方处理包不去畸变**，k1..p2 直接丢弃——我们照抄。
2. **内参**：`fl_x/8, fl_y/8, cx/8, cy/8`，与图分辨率配套（fx 205.647 与官方分毫不差）。`cx=240.0/w=480` 恰好主点居中——这是 DL3DV 处理管线性质，别的数据集不保证。
3. **位姿**：`w2c = inv(A4 @ transform_matrix @ diag(1,-1,-1,1))`，其中 A4 是 transforms.json 顶层 `applied_transform=[[0,1,0],[1,0,0],[0,0,-1]]` 扩 4×4。这个式子是 **6 帧 × 全组合枚举后唯一旋转+平移误差同时为 0 的解**，不是猜的。
4. **没有 depth、没有 mask**。深度在训练里连"读出来"都不是——`x = sigmoid(d)·max_dist·ray + C`（式 3），d 只是高斯位置的一个参数化通道，全靠渲染梯度反推。这也是它数据准备便宜的根本原因：**任何能给出（图, w2c, 内参）三元组的数据集就能喂**。

### 1.3 训练时一个 step 吃多少图

数据集按桶采样（`dynamic_dataset.py`，四桶参数 **[yaml]**）：

| 桶 | context 视角 | target 视角 | 每样本图数 | batch/GPU | 帧窗口 min_dist–max_dist |
|---|---|---|---|---|---|
| 6v | 6 | 6（不与 input 重叠） | 12 | 4 | 30–50 |
| 12v | 12 | 6 | 18 | 2 | 50–100 |
| 24v | 24 | 6 | 30 | 1 | 100–150 |
| 32v | 32 | 1 | 33 | 1 | 150–200 |

- **处理分辨率**：一律 resize 到 **224×224**（`square_crop: true`，`resize_h/w: 224` **[yaml]**）。480×270 是存储分辨率，不是计算分辨率。
- 一次 step 的全局样本数 = batch/GPU × 卡数（stage2 4 卡 × 6v 桶 = 16 样本 = 192 张 224² 图）。
- 序列选择：context 在窗口内 `uniform` 等间隔取，target `random`，`target_has_input: false`（本仓两段训练 **[yaml]**）；`reverse_input_prob: 0.5` 随机反序输入。
- 帧数门槛（坑）：`min_dist = min(dist_lo, n_frames-1)` 必须 ≥ `nv+tv-1`（target 不重叠时）。**自有 DA3 场景 32 帧 → 32 桶不可用**（33 > 31），只能进 [6,12,24]；`build_train_config.py` 按 scene_list 最短帧数自动裁桶。

### 1.4 官方处理包细节与对拍链

- HF 包：`HwasikJeong/FineSplat_Datasets`（作者处理好的四数据集训练/评测格式）。我们的 `23_prepare_dl3dv.py` 用它做 **fixture 全量对拍**：帧序 == transforms.json 原序（已验）、键序一致、4×4 嵌套 list、数值 atol 旋转/平移 1e-9、内参 1e-6。`--verify` 可随时重跑。
- 为什么要自己转而不下处理包：迪拜机房拉 320 GB 处理包不如本地 3037 个原始 zip（已下）转一遍（stdlib+numpy，16 并发，断点续跑）。**转换正确性由对拍背书，两条路径等价**。

### 1.5 换其它数据集怎么办（通用适配手册）

训练数据契约极小：**（PNG 原图, w2c, 磁盘分辨率内参）+ 每场景一个 json**。换数据集 = 过五道检查，每道都有踩坑记录：

1. **位姿约定**：必须是 **OpenCV w2c**（+z 朝前）。判据一行：`dot(R[:,2], C/|C|) < 0`（相机在物体外侧）。COLMAP 导出是 w2c/OpenCV 可直接用；Blender/UE/端侧管线多为 OpenGL c2w，需右乘 `diag(1,-1,-1)` 翻轴再求逆（端侧 180° 坑 → NOTES 坑 11）。NeRF 式 transforms.json（c2w/OpenGL）用 DL3DV 同款 `inv(A4 @ T @ C)`，**但 A4 以该数据集 `applied_transform` 字段为准，逐数据集枚举验证**，不能照抄。
2. **内参与图配套**：fx/fy/cx/cy 必须对应 `w/h` 声明的那个分辨率；存 1080p 就写 1080p 内参。数据集若提供多档缩放图（images_2/4/8），选哪档都行，内参跟着除。**先去畸变**（DL3DV 官方没做，是他们口径；我们自有针孔采集不用管；手机/运动相机必须离线 undistort 后再导内参）。
3. **帧数与基线**：序列帧数要撑得起目标桶（6v 桶最低要能摆下 min_dist 窗口；32 帧短序列只能 [6,12,24] 且窗口被裁）。相机轨迹要有足够基线——`_FRAME_DIST` 的 min_dist 下限（6v 要 ≥30 帧跨度）意味着**三脚架小转盘式采集可能凑不出合法窗口**。
4. **单位尺度无关**：数据集侧会做 `_normalize_poses_to_input_frame`（平移到均值相机系 → 转平均朝向 → 除 max|t|，`dataset_utils.py:163`，与推理侧 `_shared_scene_normalization` 已 200 组对拍差 0），米制/任意单位都行，**只要同场景内一致**。
5. **内容域**：论文全部是纹理丰富的室内外视频。人物特写（纹理少、对称、弱基线）是训练分布外，增训正是为此——但【推测】无文档依据，需自有评测说话。

自有数据通路已建好：`19_convert_train_data.py`（DA3 批次 npz extrinsics 即 w2c → 同契约，内参按 1440/378 还原回原图分辨率，55 场景全过）。新数据集照 §1.2 的 schema 写个转换器 + `--verify` 式 fixture 对拍即可，训练侧零改动。

---

## 2. 训练配置参数（复现一张表）

官方完整链是**五个子阶段、跨三个仓**（README 明说；论文 A.2 只写三段，漏了 2Xplat 联合段——笔记 §10.1 已勘误）：

| # | 阶段 | 仓库 | 步数 | lr / schedule | 关键口径 | GPU（论文） | 我们编排？ |
|---|---|---|---|---|---|---|---|
| 1-a | appearance pretrain | MVP | 120,000 | 2e-4 / warmup 3000 | pixel-aligned、SH0、`scale_bias=-6.9`、bs[32,16,8,8] | 8×B200 | ❌ 未编排 |
| 1-b | appearance finetune | MVP | 120,000（**发布 ckpt 取自该 run 的 85K 步**，yaml:5 注释；论文 A.2 却写 80K） | 2e-4 / warmup 3000 | 4×4 patch 头、SH1、`scale_bias=-5.5137`、bs 同上 | 8×B200 | ❌ 未编排 |
| 1-c | 几何+外观联合 | 2Xplat | 5,000 | 2e-5 | `TwoExpertModel`、**唯一有 camera loss**（trans 10 / rot 0.1 / intr 0.5）、`target_has_input: true`；论文 A.2 未提此段（只说 "follows Jeong et al."） | 8×B200 | ❌ 未编排 |
| 2 | **Stage-2 精修** | FineSplat | 20,000 | 1e-4 / wsd(decay 0.2) / warmup 200 | Stage-1 全冻结、`gt_pose_gt_intr`（DA3 不跑）、bs[4,2,1,1] | 4×B200 | ✅ `22_train.sh PHASE=stage2` |
| 3 | **端到端** | FineSplat | 10,000 | 2e-5 / cosine | 全放开（1407.75M trainable **[实测]**）、`pred_pose_pred_intr`、`init_stage2_ckpt` 热启动、grad_ckpt、EMA 默认开 | 8×B200 | ✅ `PHASE=e2e` |

公共超参（三段一致 **[yaml]**）：AdamW β=(0.9, 0.95)、wd 0.05（1D 参数零衰减）、grad_clip 1.0、bf16 AMP、seed：train=1 / data=777。

损失（本仓两段）：`L = mean over steps [ L2 + 0.2·VGG19-perceptual + 0·LPIPS ]`，**每步渲染都监督、按步数平均**（式 15，`train_finesplat.py:425-465` 主循环手算，`LossComputer` 训练链根本不构建）。感知损失是 MatConvNet VGG19 `.mat`（预处理 `[0,1]×255 − [123.68,116.779,103.939]`，**不是** torchvision 那套；`.mat` 路径以 cwd 为基准 → 训练必须 cd 仓根）。

复现纪律（不照做就不是官方口径）：

- **架构键一律继承，绝不整段重写**——`stage2:` 段的 `patch_size: 8 / image_embed: mvp_s1 / stride: 4` 与权重形状绑定，整段替换 → `img_proj 256→48` size mismatch（`build_train_config.py` 末尾有硬断言）。
- **`np.random` 不播种是官方行为**（`train.seed` 只喂 torch），batch 组成不可跨进程复现——别"顺手修"，修了与官方基线不同分布。
- ckpt 落点默认仓 sibling `analysis/train/<run>/`，服务器用 `TRAIN_EXPERIMENTS` 重定向到 sata（e2e 全量 ckpt 22.5 GB/次 **[实测]**）。
- 续训 `train.resume=true` 自动拾 `finesplat_last.pt`（含 step/optimizer）。

---

## 3. 模型结构详解

### 3.1 一次前向（224² / 6v）

```
context 6×3×224×224
 ├─ DA3-Giant → c_n, R_n, f_n（内参预测 fx,fy,cx,cy，与 2Xplat 一致）
 └─ Plücker raymap 12ch [ray_o, ray_d, o×d, rgb]
        ▼
Stage 1 · 外观骨干（MVP 骨架，12ch 输入）
  L1: 2×(frame-wise attn, d=256, head_dim=64)
  L2: 2×(frame-wise + 视角分组 G=2, d=512)      ← Stage-1 侧的"局部性"第一半
  L3: 4×(frame-wise + global, d=1024)
  DPT 融合 → 56×56 token，每 token 解 4 高斯（4×4 patch 的 2×2 子像素网格，stride 2px）
  gaussian_decoder: LayerNorm(1024) → Linear(1024 → 4×23)
  每高斯 23 维 = xyz(3)+f(32→SH1 打包)+scale(3)+rot(4)+opacity(1)…（SH1 + view-independent opacity）
  → 12,544 高斯/视角（6v = 75,264）
        ▼
Stage 2 · 误差反馈精修 ×4 步（同一 forward 展开，测试期无梯度）
  无梯度渲 RGB+ED → E=Î−I；ResNet-18 特征差 + Stage-1 最细特征 F¹ → 误差图 3136×256
  token→点云（voxel 384³，4 条空间填充曲线）→ PTv3 序列化窗口注意力（窗口 8, 16 heads）
                                        ← "局部性"第二半：三维空间分组
  → token 残差 → 重解码高斯（数量不变）→ 可微渲染 → RGB 监督
        ▼
（评测后处理）贡献度剪枝 → 10,368/视角（62K@6v，对齐 ZipSplat 预算）
```

参数量：Stage-2 可训 **13.22M [实测]**（ckpt 161 MB）；e2e 全量 **1407.75M [实测]**（其中 DA3-Giant 位姿分支 `model.pose_regressor` 占 1155.40M）；`train/stage1_224res.pt` 6.15 GB、`finesplat_224res.pt` 5.63 GB（ema+full_state 口径差异）。

绑死不可动的数（改一个画面直接坏）：`scale_bias=-5.5137 = -6.9+ln4`（4 高斯/patch 的面积补偿，训练/推理必须一致）；`gaussians_per_patch ∈ {1,4,9,16}` 完全平方且整除 patch；视角数偶数（G=2 分组）；`RESIZE=224` 不是清晰度旋钮（>224 时 ErrorLifter 越界，336/448/616 掉到 17.3/16.2/15.1 dB **[实测]**）。

### 3.2 与 MVP、2Xplat 的血缘

三个仓各是什么：

- **MVP**（Gynjn/MVP）：像素对齐前馈 3DGS 基线（CVPR'24 系），patch 14×14 ViT 骨干 + 每像素 1 高斯。**FineSplat 的 Stage-1 外观骨干骨架就是 MVP 的**（`mvp_weights_path` 直接加载其产物；Stage-2 误差图也复用它的特征 `image_embed: mvp_s1`）。
- **2Xplat**（HwasikJeong/2Xplat，`TwoExpertModel`）：双专家——DA3 几何专家 + MVP 外观专家联合训练，像素对齐、SH1、**view-dependent opacity**。
- **FineSplat 仓**：在 2Xplat 产物之上加 Stage-2 误差反馈 + 端到端两段。

### 3.3 异同逐条（对照笔记 §2/5/12 与三份 yaml 原文）

| 维度 | MVP | 2Xplat | FineSplat |
|---|---|---|---|
| 高斯表示 | 像素对齐，1/px | 像素对齐，1/px（24v = 1.2M 高斯） | **4×4 patch → 4 子像素高斯**（24v = 301K，**4× 更省**，省的是存储不是算力） |
| 骨干 dims/层数 | 256/512/1024，2-4-8，head 64 | 同左 | **完全继承**（三份 yaml 逐键相同） |
| 视角分组 G=2 | 有 | 有 | **有**（Stage-1 侧局部性照抄） |
| 三维空间分组 | 无 | 无 | **新增**（Stage-2 PTv3 序列化注意力） |
| 误差反馈迭代 | 无 | 无 | **新增**（4 步，双渲染 detached） |
| 几何来源 | 无独立几何分支 | DA3 几何专家（联合训练） | DA3-Giant 内置（1-c 联合、之后冻结或 e2e 放开） |
| opacity | view-independent | **view-dependent** | **view-independent**（`opacity_degree: 0`，为了公平对比论文还特意选 2Xplat 的 view-independent 变体比数字） |
| SH | 1-a 段 SH0 → 1-b 起 SH1 | SH1 | SH1 |
| patch_size | 4（骨干相同） | 4 | 4 |
| 推理输出 | 每像素 1 | 每像素 1 | **每 4×4 块 4 个**（等效 stride 2px，介于像素对齐与 14 粗 patch 之间） |

一句话总结差异的**动机链**：2Xplat 像素对齐 → token 太贵、高斯太多（1.2M）；MVP 的 14×14 大 patch 又太粗丢细节；FineSplat 取中间——**patch 缩到 4×4 换细节，靠两级分组（视角 G=2 + 空间序列化）把注意力的账付回来，再靠 Stage-2 误差反馈补一次前馈一枪打不准的残差**。24v posed 27.23 dB vs 2Xplat 24.35 dB（+2.9 dB 且高斯 1/4）。

---

## 4. 耗时估算（步数 × 卡数能推什么、不能推什么）

论文 A.2 给的是**卡数×步数预算表**，不给墙钟，且卡是 B200——**绝对墙钟无法从论文推，只能实测折算**。能钉的是：

1. **总迭代量**：全链按 yaml 原文是 120K + 120K（发布取 85K）+ 5K + 20K + 10K ≈ **275K 步**；论文 A.2 表述为 "120K + 80K + 20K + 10K"——80K 与 finetune yaml 的 `train_steps: 120000`/85K 注释**本身就有出入**（笔记 §11.5 第 2 条已录），5K 联合段论文干脆没写。本仓两段只占 **30K 步（约 11%）**。这就是"复现 FineSplat 仓内两段容易、复现整模要跨三仓"的量化理由。
2. **折算公式**（墙钟 T）：`T = steps × s_per_step(bs, nv, N) / N`，s/step 必须自己测。可用锚点：
   - 3090 单卡、6v 桶 bs1、纯 MSE、Stage-2-only：**0.65 s/step [实测]**；
   - 3090 单卡、e2e + grad_ckpt：**123–134 s/step、显存顶满 24242/24576 MiB [实测]**（3090 跑不了正式 e2e，只作上限参考）；
   - H100 8 卡正式口径（6v bs4）：**未测**。`./17_finesplat_train.sh smoke`（2 卡/1h/500 步）就是为拿这个数设计的——跑完把 `~X s/step` 填进本表再报领导。
3. **量级参考**（区间估算，非承诺）【待核实】：H100 bf16 dense 算力约为 B200 的 45%，但这类注意力+光栅化混合负载不吃满 FLOPS，按 50–70% 效率折，**Stage-2 20K 步 @4 卡 ≈ 2–4 天、e2e 10K 步 @8 卡 ≈ 3–6 天量级**。smoke 实测前不要对外报绝对值，报"预算表 + 折算方法"。
4. **数据准备耗时**（常被漏报）：2916 场景转换 16 并发 ≈ 登录节点 tmux 一晚上（zip IO bound，已断点续跑设计）；权重下载 `stage1+stage2+.mat` ≈ 6.7 GB，迪拜直连分钟级。

---

## 5. 增训路线：只动 Stage 1，放弃 Stage 2 行不行？

### 5.1 判断：**可行，顺序正确，但要认账一个天花板**

支持它的证据：

- **官方链本来就是 Stage-1 定稿 → 才训 Stage-2**（Stage-2 吃的误差图特征 `image_embed: mvp_s1` 来自 Stage-1 最细层特征图，token 布局 `56×56×4` 绑死）。先做域适应、后考虑精修模块，与官方依赖方向完全一致——**如果反过来先域适应 Stage-2，Stage-1 特征分布一变，现成 Stage-2 权重就废了**。
- Stage-1-only 是官方支持的推理形态：`09_make_stage1_ckpt.py` 剥出的 Stage-1 权重在 6v 留出上只比完整模型低 **0.33 dB**，且耗时几乎相同（20.1 vs 19.4 s **[实测]**）——说明在我们的人像评测口径下，Stage-2 当前贡献本来就不大，砍掉它做快速迭代是有数据依据的。
- 运维便宜：不用 e2e 的 22.5 GB ckpt / 1407M 可训参数 / grad_checkpoint；冻结 DA3 后单卡可训；数据契约是纯 RGB+位姿，**不需要为 Stage-2 准备任何额外东西**（误差图是训练时在线渲染算的）。

要认的账（汇报时主动说）：

- Stage-2 的设计初衷就是补"前馈一枪打不准"的细结构残差（论文卖点）。人物域最难的恰是鼻翼/发丝/唇线这类高频细节——**放弃 Stage-2 = 放弃论文里针对该问题的那一半答案**。若后续评测显示细结构是主要失分点，再回头训 Stage-2（20K 步 @ 4 卡，成本仍是各段里最低的）。
- 若放弃，评测数字**只能与 Stage-1-only 档（22.00 dB 留出）比**，不能对标论文 27.8/22.38 完整口径，表里要分栏写清。

### 5.2 三个硬前提

1. **增训哪一段要定**：
   - **方案 A（推荐先做）**：热启动 `finesplat_224res.pt` 剥出的 Stage-1（含 DA3 + 外观骨干 + 高斯头），**冻结 `model.pose_regressor.*`（DA3）**，只调外观骨干 + 高斯头。本质是 1-b/1-c 之后的轻量域适应，lr 取 1-c 档（2e-5 / cosine），5K–20K 步。三图采集的位姿由 DA3 预测，位姿分支域偏移是另一条独立线（P0-Pipe 历史教训），别混进这一臂。
   - 方案 B（完整但重）：走 2Xplat 仓 stage1.yaml 联合训练（带 camera loss）——需要 clone 2Xplat、且其数据契约是 `target_has_input: true`，编排工作未做。人物域弱基线场景 camera loss 的 trans/rot 权重需要重调，坑多，不建议第一轮碰。
   - **落地缺口**：本仓 `build_train_config.py` 目前只派生 stage2/e2e 两份配置，方案 A 需要新写一个 "stage1 域适应" 配置模板（冻结 DA3 + 剥出的 Stage-1 底座 + 自有数据桶 [6,12,24]），工作量在编排不在算法。
2. **自有数据必须 ≥6 图序列**：产品口径是三图，但 `group_size=2` 要求视角数为偶数（3 视角 → `EinopsError`），且 6v 桶帧窗口要 ≥11 帧跨度。55 个 DA3 场景是 32 帧连续采集，够 [6,12,24] 桶；**三图样例只能当评测集，不能进训练桶**。增训数据按身份切分（30–50 身份训练 + 5 验证 + 10 测试身份判别，沿 splatanything 已评审口径）。
3. **`.mat` + 硬检查链照走**：18 → 19（新数据）→ build_train_config → `20 --require-assets` → 21 冒烟 → 22 正式。人物数据分辨率/长宽比与 DL3DV 480×270 不同（自有 1440×504 类），square_crop 224 后的取景要目检（`06_selftest_dataset.py` 有这活）。

### 5.3 建议的增量实验矩阵（对齐 splatanything 评审模板）

| 臂 | 初始化 | 可训参数 | 步数（估） | 数据 | 判据 |
|---|---|---|---|---|---|
| G0 基线 | 官方权重，不动 | — | — | 10 测试身份 | 三图/五图留出 PSNR/LPIPS + 鼻部 ROI |
| G1 域适应 | 方案 A 剥出底座 | 外观骨干+头（≈252M，剔 DA3 1155M） | 5K 冒烟 → 20K | 30–50 身份 × [6,12,24] 桶 | 严格 ≥G0；通用集不回退（留 200 场景 DL3DV 抽查） |
| G2（条件触发） | G1 + 官方 Stage-2 | Stage-2 13.22M | 20K | 同上 | 仅当 G1 后细结构仍是主要失分点 |

预算：G1 20K 步若按 stage2 冒烟 0.65 s/step（6v bs1）线性外推、H100 8 卡 bs4×8，**天级以内**——比原计划"stage2→e2e 全链"省一个数量级。绝对值等 smoke 实测再填。

---

## 6. 未钉死清单（汇报前补）

| 项 | 状态 | 补法 |
|---|---|---|
| H100 正式桶 s/step | 【待核实】 | `./17_finesplat_train.sh smoke`（2 卡 1h）跑完回填 §4 |
| 论文 A.2 "80K" vs finetune yaml `train_steps:120000`（注释 85K 发布） | 差异已确认存在（笔记 §11.5#2），**增训该以哪个步数为参照未定** | 若走完整复现：以 yaml 为准（120K 上限、85K 即官方发布点） |
| 官方 DL3DV 训练场景总数 | 【待核实】（我们交集 2916） | 数官方处理包目录 / 论文附录 |
| MVP/2Xplat 两仓的权重是否公开可热启动 | 未查 | HF `HyebinKim/FineSplat` 文件列表（已知有 `train/stage1_224res.pt`，即 1-a~1-c 合成产物，方案 A 够用） |
| 方案 A 冻结 DA3 的配置模板 | 未写 | `build_train_config.py` 加 `PHASE=s1_adapt` 分支 |
| 人物域评测主口径 | 已定框架 | 10 测试身份三图/五图留出 + 鼻部 ROI p90，沿 splatanything 判据 |
