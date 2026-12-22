# ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md — E6-2：多数据集混训（降合成占比 + 真实 RGB-D + UE 人像域；方案，2026-12-22）

> 编号：**E6-1** = 已跑的混合臂（DL3DV + Hypersim 各半，`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md`）；
> **E6-2** = 本文。承接 E6-1 的结论：几何改善真实（target 深度 −33%、DL3DV 一致性 −32%），但海思 34 例
> 自一致 PSNR −1.01 dB，归因以数据域偏移为主（E6-1 §7）。E6-2 的目标是**把掉点压回基线附近，同时保住几何收益**。
> 状态：方案阶段，未跑。
> **2026-12-22 晚更新（v2）**：峰哥提议加入开源多视角数据集混训，参考同事配比（DL3DV 36 / MVHumanNet++ 20 /
> G-Objaverse 18 / WildRGB-D 12 / Hypersim 8 / BlendedMVS 6）。§1 为 v2 配方，§1.0 保留 v1 记录。
> 动机补充见 E6 主文档 §7.1：E6 几何仍在米级，未达渲染所需厘米级；单一合成源 + 短序列不足以把几何
> 推进一个量级，需要更多带真实深度的多视角数据，同时用真实 RGB-D 替代合成深度以压低域代价。

## 1. 改什么（v2：多数据集混训；相对 E6-1 只改清单与数据转换，不改模型与 loss）

### 1.0 v1 配方记录（2026-12-22 下午，已被 v2 取代）

| 项 | E6-1 | E6-2 | 依据 |
|---|---|---|---|
| DL3DV（真实，无深度） | 50% 样本 | 50% | 保持真实域主体 |
| Hypersim（合成，有米制 GT） | 50% | 25% | 域偏移随占比近似线性（纯 100% 掉 2.6 dB，50% 掉 1.0 dB）→ 25% 预期掉 ≈0.5 dB |
| UE 人像（`ue_20261208_91` + `ue_20261214_417`，真实感渲染） | 0 | 25%（RGB-only） | 产品目标域是人像 |

v2 把 Hypersim 进一步降到 8%，空出的份额由带米制深度的真实 RGB-D（WildRGB-D）与多视角 MVS
（BlendedMVS）填充：**合成占比下降的同时，深度监督样本从 50% 降到 20%，但其中 12% 是真实传感器深度**。

### 1.1 v2 配方：参考同事配比，按数据可得性分阶段

同事配比（峰哥转述，2026-12-22）是 6 个数据集的**场景抽样权重**：DL3DV 36% / MVHumanNet++ 20% /
G-Objaverse 18% / WildRGB-D 12% / Hypersim 8% / BlendedMVS 6%。E6-2 是从 E3 C80K 暖启的续训
（lr 1e-5、120K 步、batch 8 ≈ 96 万样本），产品榜是海思 34 例（室内/人像真实拍摄），所以偏离
同事配比的原则只有一条：**拿不到的数据集，其份额先由产品域最近的已到位数据集暂代，到位后接替**。

| 数据集 | 角色 | 深度监督 | 同事配比 | **阶段 2a**（当前可得） | **阶段 2b**（ScanNet++ 到位） | 拿到同事数据后 |
|---|---|---|---|---|---|---|
| DL3DV | 真实场景，产品主域（17 号 / 海思 34 例同族） | ❌ | 36% | **54%**（暂代 G-Objaverse） | 36% | 36% |
| UE 人像 | 产品目标域，替代 MVHumanNet++ 的人像份额 | ❌（8-bit 彩色化深度，§2） | —（MVHumanNet++ 20%） | **20%** | 20% | 20%（或 MVHumanNet++ 20%） |
| WildRGB-D | 物体级 360° RGB-D，真实 LiDAR 深度 | ✅ 米制（uint16 mm） | 12% | **12%** | 12% | 12% |
| Hypersim | 合成室内，精确米制 GT | ✅ | 8% | **8%** | 8% | 8% |
| BlendedMVS | 多视角 MVS，CC BY 4.0 可商用 | ❌（深度尺度【待核实】，§1.2） | 6% | **6%** | 6% | 6% |
| ScanNet++ | 真实室内，iPhone 视角贴手机拍人 | ⚠️ 仅 iPhone LiDAR（§1.2） | — | 0（申请审核中） | **18%**（接替 G-Objaverse 份额） | 与 G-Objaverse 分摊或退出 |
| G-Objaverse | 物体渲染，40 视角/对象 | 渲染深度【待核实】 | 18% | 0（不在 H100） | 0 | 18% |
| MVHumanNet++ | 人体多视角视频 | ❌ | 20% | 0（不在 H100） | 0 | 20% |

深度监督样本占比：阶段 2a = Hypersim 8% + WildRGB-D 12% = **20%**（E6-1 为 50%）。合成占比 8%
按 E6-1 的剂量关系（100% → −2.6 dB、50% → −1.0 dB）外推，域代价预期 ≈ **−0.2 dB**【外推值，
关系非线性，仅作量级参考】。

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

### 1.3 分阶段执行（每阶段独立评测，同一口径）

| 阶段 | 清单 | 启动条件 | 目的 |
|---|---|---|---|
| **2a** | DL3DV 54 / UE 20 / Hypersim 8 / BlendedMVS 6 / WildRGB-D 12 | BlendedMVS 下载转换 + WildRGB-D 下载解压转换完成（≈1.5–2 天；与 2K 转换 / Hypersim 同盘，需排队） | 主臂：验证多源配方能否把掉点压到 −0.3 dB 内并保住几何 |
| 2a′（可选，提前开跑） | 上表去掉 WildRGB-D，其 12% 并入 DL3DV（66%） | BlendedMVS 就位即可 | WildRGB-D 排期长时先拿「Hypersim 8% + UE + BlendedMVS」的读数；2a − 2a′ = WildRGB-D 的贡献 |
| **2b** | DL3DV 36 / ScanNet++ 18 / UE 20 / Hypersim 8 / BlendedMVS 6 / WildRGB-D 12 | ScanNet++ 审核通过并转换 | 回到同事配比的结构（真实室内 18%） |
| 2c | 同事原配比（含 G-Objaverse 18 / MVHumanNet++ 20） | 向同事拿到两套数据 | 与同事配方对齐，便于横向比较 |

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
距离 L1 + w=1000、Hypersim 单侧腐蚀 1 px、12d 模型子类。差异只来自清单与数据转换。

## 2. UE 数据事实（2026-12-22 蓝区只读核实）

| 项 | 实测 |
|---|---|
| 位置 | H100 `/data/sata/00950754/datasets/ue_20261214_417`（6 个 archive → 417 case）、`ue_20261208_91`（90 有效） |
| 结构 | `case/{images/rgb_XXX.jpg, depths/depth_XXX.png, cameras.json, info.json}`，2048²，单例 270 帧 |
| 相机 | `cameras.json`：OPENCV 模型，`fl_x=fl_y=1884.16`，每帧 `rgb_path/depth_path/w2c`，与 2Xplat `opencv_cameras.json` 同族（需加 `fx/fy/cx/cy` 字段，23c 同款） |
| **depth** | **8-bit 三通道彩色化深度图**（32,913 色落在一条色带，R 256 / G 153 / B 2 级）：只有相对远近，无米制尺度，且已量化。原始 exr **未上传**（DATASETS.md「不含 exr」） |
| 结论 | E6-2 中 UE **只做 RGB**，不参与深度 loss；若渲染端能补导出 16-bit / exr 米制深度，再立 E6-3 把 UE 纳入深度监督 |

## 3. 为什么加 UE（以及它带来的混淆）

- **产品对准**：海思 34 例多为人物/室内，E6-1 掉点主要来自外观域偏移；UE 是真实感渲染的人像，纹理/光照比
  Hypersim 更接近真实拍摄，预期能把一部分外观先验拉回来。
- **⚠️ 混淆**：v1 相对 E6-1 同时改两件事（Hypersim 50→25%、新增 UE）；v2 改得更多（Hypersim 8%、新增
  UE / WildRGB-D / BlendedMVS，ScanNet++ 阶段再加一个域）。PSNR 若回升，无法区分是哪个数据集的功劳。
  本轮目的是**产品配方**（找到不掉点且保几何的配比），不做逐数据集归因；分阶段（§1.3）只提供
  「加一个数据集前后」的差值。如需归因，再补单数据集剔除臂。
- **UE 清单口径**：沿用 `ADAPT_UE_PORTRAIT_448.md` v3.1 的筛选（417 全量 + 91 筛后 41 = 457 case），
  需先用 23c 同款转换为 2Xplat 格式（`cameras.json` → `opencv_cameras.json`，448² cover-resize 由 loader 做）。
  帧窗口：UE 单例 270 帧环绕，用与 DL3DV 相同的 (40,75) 窗口与 10 输入 / random target。

## 4. 清单构建

E6-1 用 `92_build_mix_list.py` 合并两份清单；E6-2 v2 是 5–6 份，扩展为「多份清单 + 各自占比」
（重复采样较小一方、固定种子打乱，逻辑同 92 号）：

```bash
# 阶段 2a（黄区路径示例；蓝区按 DATASETS.md 实际位置替换）
python finesplat/92_build_mix_list.py \
  --part dl3dv=dl3dv_960_fs/dl3dv_train.txt:0.54 \
  --part ue=ue_20261214_417/lists/train.txt:0.20 \
  --part hypersim=Hypersim_e6_converted/lists/train.txt:0.08 \
  --part blendedmvs=blendedmvs_fs/lists/train.txt:0.06 \
  --part wildrgbd=wildrgbd_fs/lists/train.txt:0.12 \
  --out lists/train_mix_e6_2.txt
```

深度 loss 对无 `depth_path` 的样本（DL3DV / UE / BlendedMVS）自动为 0；WildRGB-D / Hypersim 清单行带
`depth_path`。各清单由对应转换脚本产出：DL3DV 现成、UE 23c、Hypersim 81、BlendedMVS 与 WildRGB-D
**待写编号脚本**（建议 `23g_prepare_blendedmvs.py` / `23h_prepare_wildrgbd.py`，均按 §1.4 ①②③ 处理深度，
BlendedMVS 不产深度）。01g 的「清单首行必须有 depth_path」检查改为「任一行有」。

## 5. 评测与通过条件

| 评测 | 口径 | 通过条件 |
|---|---|---|
| 海思 34 例（43/44/62b，本机） | 704² · 10 输入视角自一致 | **E6-2 ≥ B003 − 0.3 dB**（E6-1 为 −1.01） |
| 17 号 DL3DV（黄区，self/heldout 分开） | 960P test 20 场景 | heldout 不劣于 B003 −0.3 dB；self/heldout 差值同时用于 E6-1 的归因补证 |
| 23 号几何（黄区） | Hypersim test（有 GT）+ DL3DV 一致性 | target 深度 MAE 与一致性相对 B003 的改善**保留 ≥ 一半**（E6-1 为 −33% / −32%） |
| 24/73c 可视化 | 细长物体 / floater | 定性：细长物体仍立在预测深度与点云里 |

## 6. 决策树

- 四项全过 → E6-2 作为「含深度监督的产品配方」候选，进入与 E7/E8 的合并讨论。
- PSNR 回到基线但几何收益 < 一半 → 深度信号被稀释（深度样本 50%→20%），考虑 w 升到 2000，或
  Hypersim 回到 15%（域代价预期 +0.15 dB 量级）。
- PSNR 仍掉 ≈1 dB → 掉点不是 Hypersim 占比造成的，重点转向原因 B（自一致 PSNR 与正确几何的冲突），
  讨论 KPI 而非继续调配方。

## 7. 开放问题

后续：E6-2 完成后，几何方向的下一步是 **E6-3（3D 最近邻 Chamfer 匹配）**，见
`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_3_CHAMFER.md`——以 E6-2 的数据配方为底，只换匹配方式。

1. UE 原始 exr / 16-bit 深度能否从渲染端补导出？能则 UE 可纳入深度监督（E6-3）。
2. E6-1 的 17 号 self/heldout 两栏尚未跑（本机无 DL3DV 测试集）——黄区一条命令或蓝区 H100 评测，二选一。
3. UE 的 448² 预处理：2048² → cover-resize 448²（缩 4.57×），人物占比小的 case 细节损失大，是否先裁人物 ROI 待定。
4. BlendedMVS 深度是否米制：抽 3 场景把 depth 反投影与 mesh / COLMAP 稀疏点尺度对拍；是米制则可纳入深度监督（补 z→dist 转换）。
5. LiDAR 深度是否按源降权（Hypersim 1.0 / LiDAR 0.5）：需 12d 支持逐样本权重，先看冒烟时两类源的梯度范数与训练 MAE 是否失衡。
6. ScanNet++ 入训用 iPhone 还是 DSLR：iPhone RGB+深度同设备最省事；DSLR 画质高但要 mesh 渲染深度（132 GB mesh + 渲染脚本）。
7. 物体级 360° 数据（WildRGB-D / UE）能否改善外推：外推评测（94 号）的 DL3DV 轨迹是部分弧线，训练分布里出现完整环绕后外推行为可能改变——2a 跑完后用 94 号复评，作为「数据覆盖 vs 几何精度」哪个更关键的旁证。

## 8. 修订记录

| 日期 | 改动 | 原因 |
|---|---|---|
| 2026-12-22 晚 | §1 改为 v2 多数据集混训（§1.0 保留 v1；新增 §1.1 配比表、§1.2 数据现状、§1.3 分阶段、§1.4 转换侧改动）；§3 混淆说明、§4 清单命令、§6 决策树、§7 开放问题同步 | 峰哥提议参考同事配比（DL3DV 36 / MVHumanNet++ 20 / G-Objaverse 18 / WildRGB-D 12 / Hypersim 8 / BlendedMVS 6）加入开源数据集；按 H100 数据可得性分阶段，拿不到的份额由 DL3DV 暂代 |
| 2026-12-22 | 初版 v1（DL3DV 50 / Hypersim 25 / UE 25） | E6-1 掉点归因于合成域，降占比并补人像域 |
