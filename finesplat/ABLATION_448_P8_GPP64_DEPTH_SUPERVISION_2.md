# ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md — E6-2：分两段训练——A 段几何（多源深度）→ B 段产品域外观（方案，2026-12-22）

> 编号：**E6-1** = 已跑的混合臂（DL3DV + Hypersim 各半，`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md`）；
> **E6-2** = 本文。承接 E6-1 的结论：几何改善真实（target 深度 −33%、DL3DV 一致性 −32%），但海思 34 例
> 自一致 PSNR −1.01 dB，归因以数据域偏移为主（E6-1 §7）。E6-2 的目标是**把掉点压回基线附近，同时保住几何收益**。
> 状态：方案阶段，未跑。
> **2026-12-22 晚 v2**：峰哥提议加入开源多视角数据集，参考同事配比（DL3DV 36 / MVHumanNet++ 20 /
> G-Objaverse 18 / WildRGB-D 12 / Hypersim 8 / BlendedMVS 6）混训。动机见 E6 主文档 §7.1：E6 几何仍在
> 米级，未达渲染所需厘米级，需要更多带真实深度的多视角数据。
> **2026-12-22 深夜 v3（当前方案）**：峰哥决定不做「混训 vs 分步」对照（没有时间跑两次），**直接分两段**：
> A 段 60K 用深度密集配比学几何，B 段 60K 用产品域配比学外观并带深度锚。§1.1 / §1.3 为 v3 配方与阶段，
> §1.5 记录训练方式的取舍与风险，§1.0 保留 v1 记录。
> **2026-12-22 深夜（v3 补）**：原 E6-3（3D 最近邻 Chamfer 匹配）不再单独做消融臂——由 5K 冒烟判定，
> 有利则直接并入本方案两段（§1.6 判据，附录 A 实现要点）。原 `…_DEPTH_SUPERVISION_3_CHAMFER.md` 已删除、
> 内容整合至此；编号 E6-3 在 `EXPERIMENTS.md` 索引中保留并标「并入」。

## 1. 改什么（v3：分两段 + 多数据集；相对 E6-1 只改清单、分段与数据转换，不改模型与 loss）

### 1.0 v1 配方记录（2026-12-22 下午，已被取代）

| 项 | E6-1 | E6-2 | 依据 |
|---|---|---|---|
| DL3DV（真实，无深度） | 50% 样本 | 50% | 保持真实域主体 |
| Hypersim（合成，有米制 GT） | 50% | 25% | 域偏移随占比近似线性（纯 100% 掉 2.6 dB，50% 掉 1.0 dB）→ 25% 预期掉 ≈0.5 dB |
| UE 人像（`ue_20261208_91` + `ue_20261214_417`，真实感渲染） | 0 | 25%（RGB-only） | 产品目标域是人像 |

v2（混训）曾把 Hypersim 降到 8%、加入 WildRGB-D 12% / BlendedMVS 6%；v3 改为分两段（§1.1）：
A 段深度密集、B 段产品域并带 15% 深度锚。

### 1.1 v3 配方：分两段——A 段几何、B 段产品域外观

同事配比（峰哥转述，2026-12-22）是 6 个数据集的**场景抽样权重**：DL3DV 36% / MVHumanNet++ 20% /
G-Objaverse 18% / WildRGB-D 12% / Hypersim 8% / BlendedMVS 6%。E6-2 是从 E3 C80K 暖启的续训
（batch 8，共 120K 步 ≈ 96 万样本），产品榜是海思 34 例（室内/人像真实拍摄）。偏离同事配比的原则：
**拿不到的数据集，其份额由产品域最近的已到位数据集暂代，到位后接替**；**深度密集的数据集放 A 段，
产品域数据集放 B 段**。

| 数据集 | 角色 | 深度监督 | 同事配比 | **A 段**（几何，60K） | A 段退路（WildRGB-D 未到位） | **B 段**（外观，60K） |
|---|---|---|---|---|---|---|
| DL3DV | 真实场景，产品主域（17 号 / 海思 34 例同族） | ❌ | 36% | **30%** | 30% | **60%** |
| UE 人像 | 产品目标域，替代 MVHumanNet++ 的人像份额 | ❌（8-bit 彩色化深度，§2） | —（MVHumanNet++ 20%） | **15%** | 20% | **25%** |
| WildRGB-D | 物体级 360° RGB-D，真实 LiDAR 深度 | ✅ 米制（uint16 mm） | 12% | **25%** | 0 | **7.5%**（深度锚） |
| Hypersim | 合成室内，精确米制 GT | ✅ | 8% | **20%** | 40% | **7.5%**（深度锚） |
| BlendedMVS | 多视角 MVS，CC BY 4.0 可商用 | ❌（深度尺度【待核实】，§1.2） | 6% | **10%** | 10% | 0 |
| ScanNet++ | 真实室内，iPhone LiDAR 深度 | ⚠️ 仅 iPhone（§1.2） | — | 0（审核中）；到位后入 A 段，接替 Hypersim 的一部分 | — | 0 |
| G-Objaverse | 物体渲染，40 视角/对象 | 渲染深度【待核实】 | 18% | 0（不在 H100）；到位后入 A 段 | — | 0 |
| MVHumanNet++ | 人体多视角视频 | ❌ | 20% | 0（不在 H100） | — | 到位后与 UE 分摊 25% |

- **深度样本占比**：A 段 45%（退路 40%），B 段 15%（合成仅 7.5%）。
- **A 段合成 / LiDAR 占比高不产生域代价**：最终分布由 B 段决定；B 段合成 7.5% 按 E6-1 剂量关系
  （100% → −2.6 dB、50% → −1.0 dB）外推，域代价预期 ≈ **−0.2 dB**【外推值，关系非线性，仅作量级参考】。
- **深度曝光步数（诚实口径）**：A 段 60K × 45% ≈ 27K 步深度样本，B 段 60K × 15% ≈ 9K，合计 ≈ 36K，
  **少于 E6-1 的 120K × 50% = 60K**。分步换来的是干净的最终分布，代价是深度曝光减少；依据是深度项
  收敛快（E6-pure D40K 即达 target −33%，训练 MAE 0.1 m），27K 是否够由 §5 闸门 1 判定。
- BlendedMVS 的无序视角采样未实现（§1.4 ⑤）时，A 段按 0% 跑，其 10% 并入 DL3DV（40%）。

### 1.2 数据现状与深度可用性（来源：`canada_h100/DATASETS.md`、`FEEDFORWARD_HUMAN_DATASETS.md`，2026-12-22）

| 数据集 | H100 现状 | 规模 / 下载 | 深度格式 | 入训要点 |
|---|---|---|---|---|
| DL3DV | ✅ `dl3dv_960_fs` 10347 train | 已转 | 无 | 沿用 |
| Hypersim | 黄区 `Hypersim_incomplete` 已转（81 号）；蓝区 raw 排队中 | 461 场景 | 米制 GT，已接 12d | 沿用 |
| UE | ✅ `ue_20261208_91` / `ue_20261214_417` | 508 case | 8-bit 彩色化、无米制 | RGB-only，23c 同款转换（§2） |
| BlendedMVS | ❌ 未下载 | 113 场景 / ~17K 图，低清 27.5 GB，直下 | MVSNet 格式，**疑非米制**【待核实：抽 3 场景读 depth 与 mesh 尺度对拍】 | RGB-only；**COLMAP 无序视角**，不能用帧窗口（§1.4 ⑤） |
| WildRGB-D | ❌ 下载未开始 | 46 类 / 8.5K 段，3.37 TB（下载 ≈8 h，解压 ≈10–15 h） | `depth/<frame>.png` uint16 **mm**，OpenCV c2w，带 mask | 14 号 `--repo-type model` + 68 号解压；物体级 360° 环绕 |
| ScanNet++ | ⏳ 申请审核中（12-21 提交） | 1006 场景，DSLR+元数据 ≈400 GB | **仅 iPhone 有 LiDAR 深度**，DSLR 需 mesh 渲染 | 入训用 iPhone RGB + iPhone 深度（同设备），不用 DSLR；23f 待写 |
| G-Objaverse / MVHumanNet++ | ❌ 不在 H100 | G-Objaverse 渲染包整包 ~6.5 TB【待核实】 | — | 向同事取；到位前按 §1.1 暂代 |

许可：BlendedMVS CC BY 4.0 可商用；Hypersim CC BY-SA 3.0（传染性，只作训练不作再分发）；
ScanNet++ / MVHumanNet++ / WildRGB-D 的商用条款【待核实】，见 `FEEDFORWARD_HUMAN_DATASETS.md` 许可红线。

### 1.3 两段的训练配方与启动条件

| 段 | 起点 | 清单 | lr / 步数 | 目的 |
|---|---|---|---|---|
| **A（几何）** | E3 C80K，只载 model（`reset_training_state: true` + `MIG_CKPT`） | §1.1「A 段」列（WildRGB-D 未到位用退路列） | 1e-5，warmup 2000，cosine 60K 归零；与 E5/E6 同款曲线，horizon 改 60K | 深度密集训练几何；DL3DV 30% + UE 15% 防止外观遗忘过多 |
| **B（外观）** | A 段 60K ckpt，只载 model，重新 warmup | §1.1「B 段」列 | **5e-6**，warmup 1000，cosine 60K 归零 | 外观在最终几何上适应产品域；15% 深度锚拉住几何 |

- **B 段 lr 取 5e-6 的理由**：E3 用 1e-5 纯 RGB 训 80K 导致 dist 坍缩（71 号）；B 段的目标是「外观适应、
  几何少漂」，低一档更稳。A 段保持 1e-5 以与 E5/E6 可比。
- **B 段深度锚**：`DEPTH_W` 保持 1000，只减样本占比（少一个变量）；锚由 WildRGB-D（真实传感器）与
  Hypersim（精确室内 GT）各半构成。
- **启动条件**：WildRGB-D 下载解压转换（≈1.5–2 天，与 2K 转换 / Hypersim 同盘需排队）+ BlendedMVS
  下载转换（27.5 GB，需 random-view 补丁）。排期不及则 A 段用退路配比先开跑。
- ScanNet++ / G-Objaverse / MVHumanNet++ 到位后不另立阶段：前两者进 A 段清单（下一次 A 段重跑时），
  MVHumanNet++ 进 B 段与 UE 分摊。

### 1.4 新增深度源需要的转换侧改动（加载器与 12d 不改）

| # | 项 | 做法 | 原因 |
|---|---|---|---|
| ① | 深度语义：z 深度 → 射线距离 | WildRGB-D / ScanNet++ 的 LiDAR 深度是沿光轴的 z【待核实：用 83 号平面性检验逐源确认】；转换时逐像素 `dist = z·√(1 + x² + y²)`，`x=(u−cx)/fx`、`y=(v−cy)/fy` | E6 的 GT 口径是沿射线的 `dist`（E6 §3.2），Hypersim 由 81 号按 RAY_DISTANCE 处理；新源若直接当 dist 用，会引入随视场边缘增大的系统偏差 |
| ② | 腐蚀在转换阶段做 | LiDAR 深度分辨率低（WildRGB-D 256×192【待核实】→ 448² NEAREST 放大 ≈1.75×），输出网格上的 1 px 单侧腐蚀不足 1 个 LiDAR 像素。转换时在 LiDAR 原分辨率上做单侧腐蚀 ≥1 px，与 `depth>0`、前景 mask 合成 valid 写入 npy | 加载器 `data.depth_erode_px` 是全局值，对 Hypersim 保持 1；LiDAR 源若也用 1，边缘混合像素基本没被剔除（E6 §11.2 的语义错配在 LiDAR 上更宽） |
| ③ | valid 判据 | `depth>0 & isfinite & fg_mask（WildRGB-D）& gt<0.95·max_dist`；NaN 处理沿用 `nan_to_num` | 物体级场景的背景常超出 LiDAR 量程，深度不可靠；12d 已对 `gt<0.95·max_dist` 判无效 |
| ④ | 噪声与权重 | LiDAR 误差量级 ≈1% 距离【待核实】（1–2 m 处 1–2 cm），与 E6 §7.1 的渲染精度门槛同量级，可用；`DEPTH_W` 先沿用 1000，冒烟按梯度范数复核 | 噪声比 Hypersim 大，但 E6 loss 已按 valid 像素归一化，单样本噪声不改变量级；是否按源降权留作 §7 开放项 |
| ⑤ | 视角采样 | BlendedMVS 为无序视角：补丁给 `_pick_frame_window` 加 random-view 模式（按清单标记）；WildRGB-D 单段帧数【待核实】，不足 40 帧的段按实际帧数取窗口 | 2Xplat 加载器默认按视频帧距 (40,75) 取窗口，对无序 / 短序列会取空 |
| ⑥ | 尺度验收 | 每个新深度源跑 82 号：d_n 分位与 `d_n<1` 占比 | WildRGB-D 物体环绕基线 ≈1 m、深度 1–2 m → d_n≈1–2，落在 sigmoid 中段（优于 Hypersim）；ScanNet++ 室内与 Hypersim 同类。以实测为准 |

**相对 E6-1 不变**：E3 C80K 暖启、lr 1e-5 / warmup 2000 / cosine 120K、batch 8、opacity_bias +4、
距离 L1 + w=1000、Hypersim 单侧腐蚀 1 px、12d 模型子类。差异只来自清单、分两段与数据转换。

### 1.5 训练方式：为什么分两段，以及不做混训对照的代价（2026-12-22 峰哥定）

**问题**：多数据集是按比例混训 120K，还是先用深度数据训几何、再用产品域数据训外观？
分步能否避免几何与纹理相互影响？

**先澄清「相互影响」是什么**（E6-1 证据）：

| 现象 | E6-1 证据 | 性质 |
|---|---|---|
| 深度梯度挤占外观学习 | Hypersim 域内 target PSNR +0.09，同时深度 −33% | 域内几乎不存在 |
| 外观适应合成图统计 | DL3DV −2.6 dB（纯）→ −1.0 dB（50%），随占比线性 | **域偏移，是主因** |
| 几何变了外观要重新适应 | E3 的 RGB 是在坍缩几何上学出来的 | 真实存在，但是双向耦合 |

**结论**：分步**不能**让几何和纹理互不影响——高斯颜色挂在位置上，RGB loss 总在推几何、深度 loss
总在影响渲染，这是结构性的。分步能做的是**重排影响的发生时机**：A 段在产品榜不测量的阶段集中学
几何，B 段让外观在最终几何上适应产品域。它的真正收益是**训练结束时合成数据不在最终分布里**
（E6-1 掉点的原因 A），而不是隔离梯度。

**分步的结构性风险：B 段会把几何训回去。** E3 从 224 迁移 ckpt 出发、纯 RGB、lr 1e-5、80K 步，
几何坍缩。深度不是独立分支，而是同一 token 过线性层展开的 64 个输出之一，冻结解码器的 depth 列
也挡不住（backbone 一变 token 就变），所以只能靠**深度锚 + 低 lr**，并靠 71 号直方图监控（§5 闸门 2）。

**不做混训对照臂**（峰哥决定：没有时间跑两次）：

| 失去 | 剩下（足够做配方决策） |
---|---|
| 不能说「分步优于混训」，以后也补不回来 | A-60K vs E3 C80K：几何是否学进去 |
| — | B-120K vs A-60K：B 段回收了多少 PSNR、退了多少几何 |
| — | B-120K vs **E6-1**（同起点、同 120K 的混训，配比不同；若 Chamfer 并入再多一项差异）：只作量级参照，不再是「两项都优即成立」的依据 |
| — | 配方成立的依据是 §5 的四项通过条件本身，不需要相对 E6-1 的优势 |

**与「高分辨率」的关系**：448² 下 DL3DV 960P 与 Hypersim 1024×768 都被重采样到同尺寸，B 段在 448²
没有分辨率优势。若日后 B 段改为 768² 续训（E8 配置），则与 FineSplat 谱系 stage 1（低分辩几何）→
stage 2（高分辨率续训）同构，且深度留在 448² 做更划算（768² 高斯数 2.94×）；本轮不做。

### 1.6 深度匹配方式：Chamfer 并入条件与 5K 判据（2026-12-22 峰哥定）

**问题**：原 E6-3 计划以 E6-2 的数据配方为底，单独跑一个 120K 臂比较「逐像素 L1 + 单侧腐蚀」与
「3D 最近邻 L1-Chamfer + 去掩码」。峰哥决定：**若确认有利，直接并入 E6-2 两段，不另立消融臂**
——E6-2 已不做归因（无混训对照、各段内多数据集），再花一整轮训练只换来「匹配方式」单项归因不值。

**「确认有利」从哪来**：E6-3 此前未实现、未跑过，不跑消融就只能靠短冒烟。路径（几小时，与数据准备
并行；只需黄区已转好的 Hypersim，不依赖 WildRGB-D）：

1. 12d 加 `depth_match_mode: pixel_l1 | chamfer_3d`（附录 A.4），CPU 自检：单高斯解析用例、GT 点云与
   `recover_dist_map` 口径对拍、NaN 处理；
2. 黄区 200 步：Chamfer 梯度与 RGB 梯度范数之比定 `depth_chamfer_weight`（不沿用 1000，匹配方式变了
   量级不同），记录 s/step 与峰值显存；
3. 同一份清单、同一起点（E3 C80K），`pixel_l1` 与 `chamfer_3d` 各跑 **5K 步**，比较下表指标。

5K 足以分辨：深度项在前几 K 步明显下降（E6-pure），边缘/细结构差异在该尺度已可见；它不是完整验证，
只做「并入 / 不并入」的决定。

| 指标（5K 冒烟） | 并入要求 |
|---|---|
| 输入视角 dist MAE | Chamfer ≤ pixel L1 × 1.05（不能更差） |
| target 渲染深度 MAE | Chamfer **优于** pixel L1（换匹配方式的全部目的） |
| floater 占比 / 背景侧边缘误差（24/93 号可视化） | 不劣于 pixel L1 |
| s/step 增量、显存、NaN | s/step +≤15%，显存增量可忽略，无 NaN |

**A 段起点的特殊问题与处理**：邻域匹配（附录 A.3）隐含「暖启后的高斯离正确位置只有几个像素」。
A 段起点 E3 C80K 是 depth_collapse 状态，高斯可能离 GT 表面很远，局部窗口早期会匹配到错误的点，只剩
全局下采样候选起作用。处理：**A 段前 2K 步用 pixel L1 把高斯拉到表面附近，再切 Chamfer**
（`depth_chamfer_switch_step: 2000`）；切换点前后 target 深度 MAE 的斜率在 5K 冒烟里一并看。
B 段从 A 段 ckpt 暖启，几何已在表面附近，直接用 Chamfer。

**结果处置**：

- 四项全过 → E6-2 两段都用 `chamfer_3d`，`depth_erode_px: 0`（A 段前 2K 步除外）；闸门 1（§5）同时检验
  分步与 Chamfer，不过时无法区分是哪一项的问题——这是并入的代价，接受。
- 任一项不过 → E6-2 保持 pixel L1 + 单侧腐蚀，5K 数据记入本节，Chamfer 路线按数据关闭或留待
  E6 §7.1 的「厘米级几何」条件成立后再议。

**并入后 E6-2 与 E6-1 的参照关系变松**：差异从「分步」一项变成「分步 + 匹配方式」两项，§1.5 已改口径。

## 2. UE 数据事实（2026-12-22 蓝区只读核实）

| 项 | 实测 |
|---|---|
| 位置 | H100 `/data/sata/00950754/datasets/ue_20261214_417`（6 个 archive → 417 case）、`ue_20261208_91`（90 有效） |
| 结构 | `case/{images/rgb_XXX.jpg, depths/depth_XXX.png, cameras.json, info.json}`，2048²，单例 270 帧 |
| 相机 | `cameras.json`：OPENCV 模型，`fl_x=fl_y=1884.16`，每帧 `rgb_path/depth_path/w2c`，与 2Xplat `opencv_cameras.json` 同族（需加 `fx/fy/cx/cy` 字段，23c 同款） |
| **depth** | **8-bit 三通道彩色化深度图**（32,913 色落在一条色带，R 256 / G 153 / B 2 级）：只有相对远近，无米制尺度，且已量化。原始 exr **未上传**（DATASETS.md「不含 exr」） |
| 结论 | E6-2 中 UE **只做 RGB**，不参与深度 loss；若渲染端能补导出 16-bit / exr 米制深度，再把 UE 纳入深度监督（UE 的 GT 是渲染 z 深度，入训前按 §1.4 ① 转射线距离） |

## 3. 为什么加 UE（以及它带来的混淆）

- **产品对准**：海思 34 例多为人物/室内，E6-1 掉点主要来自外观域偏移；UE 是真实感渲染的人像，纹理/光照比
  Hypersim 更接近真实拍摄，预期能把一部分外观先验拉回来。
- **⚠️ 混淆**：各段内部仍是多数据集（A 段 5 份、B 段 4 份），PSNR 若回升，无法区分是哪个数据集的
  功劳。本轮目的是**产品配方**（找到不掉点且保几何的配比），不做逐数据集归因；本方案唯一的内部
  对照是 B-120K vs A-60K（§1.5）。如需归因，再补单数据集剔除臂。
- **UE 清单口径**：沿用 `ADAPT_UE_PORTRAIT_448.md` v3.1 的筛选（417 全量 + 91 筛后 41 = 457 case），
  需先用 23c 同款转换为 2Xplat 格式（`cameras.json` → `opencv_cameras.json`，448² cover-resize 由 loader 做）。
  帧窗口：UE 单例 270 帧环绕，用与 DL3DV 相同的 (40,75) 窗口与 10 输入 / random target。

## 4. 清单构建

E6-1 用 `92_build_mix_list.py` 合并两份清单；E6-2 每段 4–5 份，扩展为「多份清单 + 各自占比」
（重复采样较小一方、固定种子打乱，逻辑同 92 号）。两段各出一份清单：

```bash
# A 段（黄区路径示例；蓝区按 DATASETS.md 实际位置替换）
python finesplat/92_build_mix_list.py \
  --part dl3dv=dl3dv_960_fs/dl3dv_train.txt:0.30 \
  --part ue=ue_20261214_417/lists/train.txt:0.15 \
  --part hypersim=Hypersim_e6_converted/lists/train.txt:0.20 \
  --part blendedmvs=blendedmvs_fs/lists/train.txt:0.10 \
  --part wildrgbd=wildrgbd_fs/lists/train.txt:0.25 \
  --out lists/train_mix_e6_2A.txt

# B 段（从 A 段 60K ckpt 暖启）
python finesplat/92_build_mix_list.py \
  --part dl3dv=dl3dv_960_fs/dl3dv_train.txt:0.60 \
  --part ue=ue_20261214_417/lists/train.txt:0.25 \
  --part hypersim=Hypersim_e6_converted/lists/train.txt:0.075 \
  --part wildrgbd=wildrgbd_fs/lists/train.txt:0.075 \
  --out lists/train_mix_e6_2B.txt
```

两段用不同 `OUT_DIR`（15 号会从旧 OUT_DIR 自动续跑，不能复用目录）；B 段开训前跑 12d 自检并打印
α 直方图，应与 A 段 60K 一致（暖启未受扰动）。深度 loss 对无 `depth_path` 的样本（DL3DV / UE / BlendedMVS）自动为 0；WildRGB-D / Hypersim 清单行带
`depth_path`。各清单由对应转换脚本产出：DL3DV 现成、UE 23c、Hypersim 81、BlendedMVS 与 WildRGB-D
**待写编号脚本**（建议 `23g_prepare_blendedmvs.py` / `23h_prepare_wildrgbd.py`，均按 §1.4 ①②③ 处理深度，
BlendedMVS 不产深度）。01g 的「清单首行必须有 depth_path」检查改为「任一行有」。

## 5. 评测与通过条件

**执行环境：蓝区 H100**（与 E6-1 的黄区 B200 不同）。薄壳在 `canada_h100/`，流程见其 README §6.9：
70 号准备 + 门（登录节点）→ 71 号冒烟（`E6_2_STAGE=A|B`）→ 72 号正式（同参数，一段一作业，自动续提）
→ 73 号几何监控（71 号 dist 直方图，闸门 1 / 闸门 2 共用）。2Xplat 仓复用 `/data/00950754/repos/2Xplat_e8`
（补丁已全，含 E6 深度两个）；`13b` 新增 `--train-steps` / `--depth-w` 覆写用于分段 horizon 与深度权重。

| 评测 | 口径 | 通过条件 |
|---|---|---|
| 海思 34 例（43/44/62b，本机） | 704² · 10 输入视角自一致 | **E6-2 ≥ B003 − 0.3 dB**（E6-1 为 −1.01） |
| 17 号 DL3DV（黄区，self/heldout 分开） | 960P test 20 场景 | heldout 不劣于 B003 −0.3 dB；self/heldout 差值同时用于 E6-1 的归因补证 |
| 23 号几何（黄区） | Hypersim test（有 GT）+ DL3DV 一致性 | target 深度 MAE 与一致性相对 B003 的改善**保留 ≥ 一半**（E6-1 为 −33% / −32%） |
| 24/73c 可视化 | 细长物体 / floater | 定性：细长物体仍立在预测深度与点云里 |

**两道闸门（都不需要额外训练）**：

| 闸门 | 时点 | 看什么 | 判据 / 处置 |
|---|---|---|---|
| **1 · 几何是否学进去** | A-60K | 23 号几何（Hypersim target 深度、DL3DV 一致性）+ 71 号 DL3DV test dist 直方图 | 相对 E3 C80K 明显改善 → 进 B 段；未改善 → 45% 深度曝光仍推不动，问题在精度上限而非剂量（E6 §7.1），B 段照跑但 E6 路线按 §1.6 / E6 §7.1 重新评估。此点 PSNR 预期掉，不作判据 |
| **2 · B 段几何是否回塌** | B20K / B40K / B60K 每个 ckpt | **71 号 DL3DV test dist 直方图**（推理级开销，训练机顺手跑） | 分布停留在 A-60K 附近、不向 E3 坍缩分布退 → 继续；B40 起回退 → 只能提前在 B20/B40 收手（用该 ckpt，PSNR 换几何）或接受退化。没有重跑时间，闸门 2 的价值是**尽早知道** |

最终评测在 B-120K 上做（上表四项 + 94 号外推）；A-60K 同口径评一遍作为段间对照。

## 6. 决策树

- 四项全过 → E6-2 作为「含深度监督的产品配方」候选，进入与 E7/E8 的合并讨论；A-60K 作为几何优先的
  副产物保留。
- 闸门 1 不过 → 几何没学进去，B 段照跑完，但 E6 路线按 E6 §7.1 重新评估精度上限；若本轮未启用
  Chamfer，再用 §1.6 的 5K 冒烟补测匹配方式是否是瓶颈。
- 闸门 2 回塌 → 取 B20/B40 ckpt 评测，按「PSNR vs 几何」由峰哥定取舍；下一轮 B 段 lr 5e-6→3e-6 或锚 15%→25%。
- PSNR 回到基线但几何收益 < 一半 → 锚拉不住或 A 段曝光不够（27K < E6-1 的 60K），下一轮 A 段深度占比升到 55%
  或 A 段延长到 80K（B 段相应缩短）。
- PSNR 仍掉 ≈1 dB → B 段已是产品域 85%，掉点不是合成占比造成的，重点转向原因 B（自一致 PSNR 与正确几何
  的冲突），讨论 KPI 而非继续调配方。

## 7. 开放问题

后续：原 E6-3（3D 最近邻 Chamfer 匹配）已并入本方案（§1.6 判据、附录 A 实现），不另立臂。

1. UE 原始 exr / 16-bit 深度能否从渲染端补导出？能则 UE 可纳入深度监督（UE 的 GT 是渲染 z 深度，入训前按 §1.4 ① 转射线距离）。
2. E6-1 的 17 号 self/heldout 两栏尚未跑（本机无 DL3DV 测试集）——黄区一条命令或蓝区 H100 评测，二选一。
3. UE 的 448² 预处理：2048² → cover-resize 448²（缩 4.57×），人物占比小的 case 细节损失大，是否先裁人物 ROI 待定。
4. BlendedMVS 深度是否米制：抽 3 场景把 depth 反投影与 mesh / COLMAP 稀疏点尺度对拍；是米制则可纳入深度监督（补 z→dist 转换）。
5. LiDAR 深度是否按源降权（Hypersim 1.0 / LiDAR 0.5）：需 12d 支持逐样本权重，先看冒烟时两类源的梯度范数与训练 MAE 是否失衡。
6. ScanNet++ 入训用 iPhone 还是 DSLR：iPhone RGB+深度同设备最省事；DSLR 画质高但要 mesh 渲染深度（132 GB mesh + 渲染脚本）。
7. 物体级 360° 数据（WildRGB-D / UE）能否改善外推：外推评测（94 号）的 DL3DV 轨迹是部分弧线，训练分布里出现完整环绕后外推行为可能改变——B-120K 用 94 号复评，作为「数据覆盖 vs 几何精度」哪个更关键的旁证。
8. A 段深度曝光 ≈27K 步，少于 E6-1 的 60K：是否够由闸门 1 定；不够时优先加 A 段占比而非延长总步数。
9. B 段若日后改为 768² 续训（E8 配置），锚样本的深度需在 768² 网格上重做腐蚀（§1.4 ②），且 2M→5.9M 高斯下显存需重新核算；本轮不做。

## 8. 修订记录

| 日期 | 改动 | 原因 |
|---|---|---|
| 2026-12-22 深夜（补） | 新增 §1.6「Chamfer 并入条件与 5K 判据」与附录 A（整合自原 E6-3 文档）；删除 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_3_CHAMFER.md`；§1.5 / §6 / §7 的 E6-3 引用改向 | 峰哥决定：Chamfer 若确认有利直接并入 E6-2，不单独做 120K 消融。确认方式 = 200 步梯度标定 + 5K 步 pixel L1 vs Chamfer 对照（四项判据）；A 段前 2K 步保留 pixel L1 以应对坍缩起点 |
| 2026-12-22 深夜 | **v3：改为分两段训练**。§1.1 配比表改为 A 段 / 退路 / B 段三列；§1.3 改为两段训练配方（A 1e-5/60K，B 5e-6/60K，B 带 15% 深度锚）；新增 §1.5 训练方式取舍；§3 混淆、§4 两份清单命令、§5 两道闸门、§6 决策树、§7 开放问题同步；标题同步 | 峰哥评估「混训 vs 分步」后决定：没有时间跑两次，直接分步。分步的收益是最终分布落在产品域、合成数据被 B 段洗掉；风险是 B 段几何回塌，靠锚 + 低 lr + 71 号监控 |
| 2026-12-22 晚 | §1 改为 v2 多数据集混训（§1.0 保留 v1；新增 §1.1 配比表、§1.2 数据现状、§1.3 分阶段、§1.4 转换侧改动）；§3 混淆说明、§4 清单命令、§6 决策树、§7 开放问题同步 | 峰哥提议参考同事配比（DL3DV 36 / MVHumanNet++ 20 / G-Objaverse 18 / WildRGB-D 12 / Hypersim 8 / BlendedMVS 6）加入开源数据集；按 H100 数据可得性分阶段，拿不到的份额由 DL3DV 暂代 |
| 2026-12-22 | 初版 v1（DL3DV 50 / Hypersim 25 / UE 25） | E6-1 掉点归因于合成域，降占比并补人像域 |

---

## 附录 A · Chamfer 匹配实现要点（整合自原 E6-3 方案，2026-12-22；启动条件见 §1.6）

> 来源：WorkBuddy 2026-12-22 对 PM-Loss（arXiv 2506.05327v1，3DV 2026）的调研 + codex 评审更正；
> 文献综述见 E6 主文档 §11.3 B 类。

### A.1 机制：为什么 3D 最近邻能绕开掩码

逐像素 L1 要求「像素 (u,v) 的 dist = 像素 (u,v) 的 GT 深度」。RGB 用 LANCZOS 缩放（混合多个源像素）、
深度用 NEAREST（取单一源像素），边缘像素的 RGB 是混合色、深度标签只对应其中一种成分——语义错配，
只能靠腐蚀剔除，这是 E6 §11.2 细长物体问题的根源。3D 最近邻只要求「高斯中心离 GT 表面点云最近」：
边缘像素的高斯匹配到隔壁像素的 GT 点完全合法，**不需要判断像素该不该掩**，`depth_erode_px` 可置 0。

**不搬的部分**：PM-Loss 的点图伪真值与 Umeyama 对齐在 E6 上都是降级或无用（E6 有米制 GT、位姿同源）；
唯一有价值的是「3D 最近邻重新匹配」机制。

### A.2 三条口径更正（源码核实）

1. **不存在 target 视角高斯。** `predict_gaussians` 只在 10 个输入视角上运行一次，每个输入像素一个高斯
   （10 × 200,704 ≈ 201 万），target 视角用同一批高斯渲染。Chamfer 的跨视角增量是：GT 点云由**全部输入
   视角**的 GT 深度反投影而成，视角 j 的高斯可匹配到视角 k 的 GT 点——逐像素 L1 做不到。
2. **Chamfer 不解决 sigmoid 低斜率区。** 梯度仍经 `xyz = ray_o + dist·ray_d`，`∂dist/∂logit = 500·σ′`
   原样存在（E6 §3.3）；量级由 weight 处理，冒烟重标。
3. **细长物体收益相对现状有限。** E6-mix2 已是单侧 1 px 腐蚀，细长物体已保留。Chamfer 的边际收益 =
   去掉背景侧 1 px 与腐蚀超参、获得跨视角匹配；判据是「背景侧边缘与跨视角一致性是否优于 pixel L1」。

### A.3 GT 点云与匹配实现（成本控制的关键）

对每个样本的每个输入视角 j、每个有效像素 (u,v)：`p = o_j + d_j,u,v · r_j,u,v`，d = GT 深度 × scale_f
（归一化场景单位），o_j 为归一化后的光心，r 为单位射线——**必须与模型 `_compute_offset_rays`
（model.py:580-621）同源**（同一内参缩放、同一 sub-cell 网格）。有效点判据沿用 E6：
`depth_valid & gt>0 & isfinite & gt<0.95·max_dist`；`nan_to_num` 保留。去掉腐蚀。

全量 Chamfer 201 万 × 201 万不可行；PM-Loss 45.9 万点单向 Chamfer 为 64.1 ms/step，线性外推约 280 ms【待实测】。
利用暖启后的先验（高斯通常离正确位置几个像素内）：

- 每个高斯只在**本视角 ±k 像素（k=4–8）邻域内的 GT 点**里找最近邻——细长物体的 GT 点就在邻域里；
- 再加 **5k 个全局下采样 GT 点**作候选，兜住远离表面的 floater；
- 代价从数百毫秒降到毫秒级；显存增量可忽略（不引入点图模型）。

⚠️ A 段起点是 depth_collapse，该先验在最初几 K 步不成立——处理见 §1.6（前 2K 步 pixel L1）。

### A.4 损失与改动清单（沿用 E6 分工：官方仓只改数据路径，模型侧走 finesplat 子类）

**L1 形式的单向 Chamfer**：`L = (1/N) Σ_μ min_p ‖μ − p‖ / max_dist`，μ 遍历预测高斯中心，p 遍历候选
GT 点；除以 `max_dist` 一次，保持与 E6 的 weight 框架可比。

- 为什么 L1 而不是 PM-Loss 的平方 L2：平方 L2 的梯度随距离线性增长，离群高斯（floater、暖启初期的
  错位高斯）会主导梯度；E6 的 weight 体系基于 L1。平方 L2 作为后续可选消融。
- 为什么单向（预测 → GT）：双向会给「GT 点附近没有高斯」加约束，可能与 RGB loss 的 opacity 需求打架；
  第一轮只做单向。
- weight 不沿用 1000：匹配方式变了梯度量级不同，按 200 步冒烟的梯度范数重标（Chamfer 梯度 ≈ RGB 的 0.1–0.4 倍）。

| 层 | 文件 | 改动 |
|---|---|---|
| 模型 | `finesplat/12d_register_depth_supervision_model.py` | 新增 `chamfer_depth_supervision()`；`recover_dist_map` 保留（评测仍需 dist MAE）；`depth_match_mode` 开关，默认 `pixel_l1`；`depth_chamfer_switch_step`（A 段前 N 步用 pixel L1） |
| 配置 | `configs/stage1/exp448_p8_gpp64_depth_supervision.yaml` | `data.depth_match_mode: pixel_l1 \| chamfer_3d`；chamfer 模式下 `depth_erode_px: 0`；`training.depth_chamfer_weight`、`training.depth_chamfer_switch_step` |
| 自检 | 12d 自检 | 单高斯解析用例（已知偏移 → 最近邻距离精确）、GT 点云与 `recover_dist_map` 口径对拍、NaN 处理、切换步前后 loss 有限 |
| 断言 | `01g_check_exp448_2xplat_config.py` | 新键成对断言（12.6 同款） |
| 数据补丁 | — | **无需改动**（GT 点云由已有 `input_depth` + 位姿现算） |

### A.5 失败形态与退路

| 失败形态 | 诊断 | 退路 |
|---|---|---|
| target 深度 MAE 与 pixel L1 持平 | 跨视角匹配无额外收益 | Chamfer 路线关闭，E6-2 保持 pixel L1 |
| 输入 MAE 降、target 不降 | 仍学成逐视角回归 | 检查全局候选是否生效；试双向 Chamfer |
| 梯度失控 / NaN | 离群高斯、NaN 点 | 全局候选截断、`ignore_large_loss` |
| s/step 增量不可接受 | 邻域窗口过大 | 缩小 k；下采样预测点 |
| DL3DV PSNR 明显掉 | 遗忘 | B 段已是产品域 85%，若仍掉则降 weight |

### A.6 论文数字速查（PM-Loss）

| 项 | 值 | 出处 |
|---|---|---|
| 外推增益 | DepthSplat +2.31 / +2.05 dB（DL3DV / RE10K） | Table 1 |
| 内插增益 | DepthSplat +0.81 / MVSplat +0.22 dB | 附录 Table A |
| 3D NN vs 2D（DTU 2-view） | 0.106 vs 0.114；Acc 0.232 vs 0.254 | Table 3 |
| 耗时 @458,752 点 | Chamfer 64.1 ms + Umeyama 0.9 ms | Table 5 |
| 对齐 | Umeyama 0.9 ms vs ICP 238.3 ms（265×） | Table 6 |
| 显存 | 在线 VGGT +6.09 GB；离线点图 +0.96 GB | Table 7 / B |
| λ_PM | 0.005 | `config/loss/pcd.yaml` |

订正旧口径：E6 主文档 §11.3 曾写「PM-Loss 显存 51.79→57.88 GB，E6 推理 22 GB 在 3090 上直接 OOM」——
那是拿 PM-Loss 训练显存与 E6 推理显存相比，口径不同；E6 训练在 B200（峰值 131.6 GiB，余量约 60 GB），
且 Chamfer 不引入点图模型，「OOM」推论不成立。
