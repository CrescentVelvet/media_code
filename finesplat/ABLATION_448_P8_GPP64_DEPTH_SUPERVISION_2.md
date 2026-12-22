# ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md — E6-2：降合成占比 + UE 人像域（方案，2026-12-22）

> 编号：**E6-1** = 已跑的混合臂（DL3DV + Hypersim 各半，`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md`）；
> **E6-2** = 本文。承接 E6-1 的结论：几何改善真实（target 深度 −33%、DL3DV 一致性 −32%），但海思 34 例
> 自一致 PSNR −1.01 dB，归因以数据域偏移为主（E6-1 §7）。E6-2 的目标是**把掉点压回基线附近，同时保住几何收益**。
> 状态：方案阶段，未跑。

## 1. 改什么（相对 E6-1 只改清单，不改模型与 loss）

| 项 | E6-1 | E6-2 | 依据 |
|---|---|---|---|
| DL3DV（真实，无深度） | 50% 样本 | **50%** | 保持真实域主体 |
| Hypersim（合成，有米制 GT） | 50% | **25%** | 域偏移随占比近似线性（纯 100% 掉 2.6 dB，50% 掉 1.0 dB）→ 25% 预期掉 ≈0.5 dB |
| UE 人像（`ue_20261208_91` + `ue_20261214_417`，真实感渲染） | 0 | **25%（RGB-only）** | 产品目标域是人像；补真实感渲染的人像域，直接对准海思/人像场景的外观统计 |
| 深度 loss | Hypersim 输入视角，距离 L1，w=1000，单侧腐蚀 1 px | **不变** | 已验证有效，不叠加变量 |
| 其余（E3 C80K 暖启、lr 1e-5 / warmup 2000 / cosine 120K、batch 8、opacity_bias +4） | — | **不变** | 与 E6-1 同口径，差异只来自清单 |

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
- **⚠️ 混淆**：E6-2 相对 E6-1 同时改了两件事——Hypersim 占比（50→25%）与新增 UE 域。PSNR 若回升，
  无法区分是「合成数据少了」还是「UE 域帮了忙」。本轮目的是**产品配方**（找到不掉点且保几何的配比），
  不做归因；如需归因，再补「DL3DV+Hypersim 25% 无 UE」一臂。
- **UE 清单口径**：沿用 `ADAPT_UE_PORTRAIT_448.md` v3.1 的筛选（417 全量 + 91 筛后 41 = 457 case），
  需先用 23c 同款转换为 2Xplat 格式（`cameras.json` → `opencv_cameras.json`，448² cover-resize 由 loader 做）。
  帧窗口：UE 单例 270 帧环绕，用与 DL3DV 相同的 (40,75) 窗口与 10 输入 / random target。

## 4. 清单构建

E6-1 用 `92_build_mix_list.py` 合并两份清单；E6-2 是三份，扩展为「多份清单 + 各自占比」：
`--part dl3dv=<list>:0.5 --part hypersim=<list>:0.25 --part ue=<list>:0.25`，较小一方重复采样，
输出 `train_mix_e6_2.txt`。深度 loss 对 DL3DV/UE 样本自动为 0（无 `depth_path`）。

## 5. 评测与通过条件

| 评测 | 口径 | 通过条件 |
|---|---|---|
| 海思 34 例（43/44/62b，本机） | 704² · 10 输入视角自一致 | **E6-2 ≥ B003 − 0.3 dB**（E6-1 为 −1.01） |
| 17 号 DL3DV（黄区，self/heldout 分开） | 960P test 20 场景 | heldout 不劣于 B003 −0.3 dB；self/heldout 差值同时用于 E6-1 的归因补证 |
| 23 号几何（黄区） | Hypersim test（有 GT）+ DL3DV 一致性 | target 深度 MAE 与一致性相对 B003 的改善**保留 ≥ 一半**（E6-1 为 −33% / −32%） |
| 24/73c 可视化 | 细长物体 / floater | 定性：细长物体仍立在预测深度与点云里 |

## 6. 决策树

- 四项全过 → E6-2 作为「含深度监督的产品配方」候选，进入与 E7/E8 的合并讨论。
- PSNR 回到基线但几何收益 < 一半 → 深度信号被稀释，考虑 w 升到 2000 或 Hypersim 回到 35%。
- PSNR 仍掉 ≈1 dB → 掉点不是 Hypersim 占比造成的，重点转向原因 B（自一致 PSNR 与正确几何的冲突），
  讨论 KPI 而非继续调配方。

## 7. 开放问题

后续：E6-2 完成后，几何方向的下一步是 **E6-3（3D 最近邻 Chamfer 匹配）**，见
`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_3_CHAMFER.md`——以 E6-2 的数据配方为底，只换匹配方式。

1. UE 原始 exr / 16-bit 深度能否从渲染端补导出？能则 UE 可纳入深度监督（E6-3）。
2. E6-1 的 17 号 self/heldout 两栏尚未跑（本机无 DL3DV 测试集）——黄区一条命令或蓝区 H100 评测，二选一。
3. UE 的 448² 预处理：2048² → cover-resize 448²（缩 4.57×），人物占比小的 case 细节损失大，是否先裁人物 ROI 待定。
