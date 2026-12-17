# MVP 深度监督实验设计（BEDLAM GT 深度 · 半监督）

> ⚠️ **2026-12-14 状态更新：本文档已归档为「机制原型」，现行方案在
> `finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md`（E6，原名「深度注入」）**。机制设计（dist 挂点、
> 半监督掩码、像素置换、混合采样）已平移到 2Xplat 并逐条核实源码；本文保留作为
> MVP 架构下的历史推导档案（尺度推导、BEDLAM 视差统计），**不再更新**。
> 三臂命名 B1/B2/B3 在 E6 中已改名 D1/D2/D3（避免与 17 号评测 A/B/C 混淆）。
>
> 更新：2026-12-08 v2。状态：**设计已定，代码未动**。
> v2 相对 v1 的**实质变更**：放弃「深度拼进输入（concat / add 旁路）」，改为**训练期深度损失 + 半监督掩码**；推理路径完全不变，`mvp.pt` 权重结构零改动。
>
> 官方仓 `/data/00950754/repos/MVP`（蓝区）/ `C:/code/MVP`（本机），commit `a2030d4`，两边一致。
> 数据：`/data/sata/00950754/bedlam/{BEDLAM2, BEDLAM2-depth}/20240806_1_250_ai1101_vcam`（105 G + 345 G，已下完）。

## 0. 一句话结论

深度**不进输入、不进网络结构**，只在训练期作为一项损失作用在已有变量 `dist`（`model/mvp.py:469`）上；无深度的样本用掩码跳过。因此：

- **推理零成本**：端侧拿不到深度也不影响，海思 34 例照跑；
- **可复用现有模块**：`mvp.pt` 直接暖启，无新增参数、无形状变化，第 0 步与基线**自动逐位等价**；
- **代价**：不改前向信息量，上限低于真正的深度输入；且必须靠混合采样防止灾难性遗忘。

---

## 1. 为什么改（v1 方案被否的依据）

用户明确的三条约束：

1. **推理时拿不到准确深度** → 深度输入方案（concat / add 旁路）部署不可行；
2. **人像数据量不足以支撑全量重训** → 只能 finetune，不能从 stage-1 重来；
3. **必须复用之前的模块** → 不能改 `image_tokenizer`、不能改渲染 fork。

v1 的 concat / add 旁路方案在这三条上全部碰壁：

- concat 破冻结层（`mvp.py:284`）→ 必须全量重训 → 违反 2；
- add 旁路虽能只训 stage-3，但**推理必须喂深度** → 违反 1。

**v2 把深度限制在训练期**，三条同时满足。

---

## 2. 关键修正：`dist` 与 GT 深度逐像素一一对应

v1 曾判断「高斯与像素多对一，模型可靠 patch 内平移绕过 `dist` 监督」，**这个判断是错的**，v2 撤回。

依据 `model/mvp.py:447-453`：

```python
gaussians = rearrange(gaussians,
    "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d",
    v=v, hh=h//patch_size, ww=w//patch_size, ph=patch_size, pw=patch_size)
```

输入 `(b, v*L, 31)` → 输出 `(b, v*h*w, 31)`。**每个像素恰好一个高斯**。同一行的 `rayo_gs, rayd_gs`（`mvp.py:461-462`）也是逐像素 `(b, v*h*w, 3)`。

因此 `dist`（`mvp.py:469`）reshape 成 `(b, v, h, w)` 后，**与 GT 深度逐像素一一对应**，不存在多对一的绕过空间。深度监督因此可以做得极简：

```python
dist = xyz.mean(dim=-1, keepdim=True).sigmoid() * max_dist   # mvp.py:469，已存在
dist_map = rearrange(dist.squeeze(-1), "b (v h w) -> b v h w", v=v, h=h, w=w)
depth_loss = (torch.abs(dist_map - gt_depth) * valid).sum() / valid.sum().clamp(min=1)
```

### 2.1 为什么罚 `dist` 而不是渲染深度（撤回 v1 的 A2）

| | **A1：罚 `dist`（本方案）** | A2：罚渲染 `ED`（v1 推荐） |
|---|---|---|
| 改动文件 | `model/loss.py` 一处 + `mvp.py` 取 `dist` 一行 | 还要改 `render_mode`、4 通道缓冲、`GaussianRenderer.forward/backward` |
| 违反「复用模块」 | ❌ 不违反 | ✅ 违反（要动渲染 fork 调用） |
| 监督视角 | **输入视角**，与 GT 天然对齐 | target 视角 |
| 几何换算 | 若 GT 是径向距离则**零换算**（§3.3） | 必须 径向→z |
| 数值稳定 | 无风险 | 空区 `0/1e-10`，需额外掩码 |
| target 无深度时 | 不受影响 | **无法计算**（target 是留出视角，通常无深度） |

最后一行是决定性的：本方案用**输入视角**监督，输入视角一定有 GT 深度；A2 罚的是 target 渲染，而 target 是留出视角，多数据集混合时**几乎都没有深度**。

---

## 3. 数据实测（蓝区只读，2026-12-08）

### 3.1 已下载内容

| 路径 | 内容 | 体积 |
|---|---|---|
| `BEDLAM2/20240806_1_250_ai1101_vcam/png/` | RGB PNG 10 个 tar，1280×720 | 105 G |
| `BEDLAM2/.../ground_truth/` | `_gt_centersubframe_exr_meta(.csv).tar.gz` | 35 M |
| `BEDLAM2-depth/.../exr_depth/` | 深度 EXR 10 个 tar | 345 G |
| `BEDLAM2-depth/.../ground_truth/` | `_gt_centersubframe_exr_depth_meta(.csv).tar.gz` | 24 M |

序列数 **250**，帧数 **78,165**；帧数分布 min 117 / p10 133 / p50 293 / p90 477 / max 477，**<16 帧的 0 个**，全部 ≥32 帧。

### 3.2 相机几乎静止——从「阻塞」降级为「限定用途」

对 250 序列逐帧读 `unreal/camera/curPos/*` 与 `curRot/yaw`，取**解包裹后的全帧极差**（不是首末帧差，避免来回摆动被抵消）：

| 指标 | min | p50 | p90 | max |
|---|---|---|---|---|
| yaw 极差 (°) | 0.4 | **3.2** | 11.0 | **18.1** |
| 位置极差 (cm) | 1.2 | **5.7** | 39.3 | **62.7** |

- yaw > 30° 的序列：**0 / 250**；位置 > 100 cm 的序列：**0 / 250**

**单位判定**（三证，1 单位 = 1 cm）：
- `be_seq.csv` 第 1 行 `camera_height_min=50; camera_height_max=250`（离地 0.5–2.5 m）
- 同处 `ground_height_world = cameraroot_z = -139.99`
- 首帧 `unreal/camera/curPos/z = 12.98` → 离地 `12.98 − (−139.99) = 153` cm = 1.53 m ✓ 落在 [50,250]

**图像交叉验证**（seq_000000 第 0 帧 vs 第 63 帧，`cv2.phaseCorrelate`）：全局位移 4.12 px / 1280（focal 548 px）≈ **0.43°**，与 meta 中 yaw `69.86 → 70.29`（Δ=0.43°）逐位吻合。

#### 对 v2 的影响（与 v1 不同）

| 用途 | 是否可行 |
|---|---|
| 多视角 RGB 重建训练 | ❌ 视差不足，会退化成单视角复制 |
| **深度监督** | ✅ **完全可行**——深度约束的是「每像素沿射线的表面距离」，与相机是否移动无关 |

所以这批数据在 v2 里**不再是阻塞项**，但**只能承担深度监督**，RGB 侧必须靠 DL3DV 提供视差（§5.1）。

⚠️ 同时必须承认一个新风险：**若只在零视差数据上训 RGB，B1 基线会严重过拟合单视角，B2 的深度增益会虚高**（变成「防过拟合」而非「提升几何」）。混合 DL3DV 是规避这个归因错误的手段，不是可选项。

### 3.3 深度语义（部分确认）

解出 `seq_000000_0000.exr`：

| 项 | 实测 |
|---|---|
| 尺寸 / 压缩 | 1280×720，ZIP(3) |
| 通道 | 头部声明 **20**，实际写入 **12**（`A/B/G/R` + 4×`WorldDepth` + 4×`ActorHitProxyMask00/01/02`） |
| 取值通道 | **`FinalImageMovieRenderQueue_WorldDepth.R`**，HALF 16 bit |
| 数值范围 | 86.4 – 3084.0，p50 **295.5**（cm） |
| 异常值 | NaN 0 / 0 值 0 / inf 0（**本帧干净，不能外推其他目录**） |
| mask | `ActorHitProxyMask00.R` >0.5 共 827,970 px（占 90%） |

**必须按通道名取，不能按位置索引**（声明 20 写入 12，按位置会拿到 `A`）。

**径向 vs Z 深度：【待核实】**。本轮两个判据都不足：
- 中心行左右 = 421.0 / 91.1 / 115.3，**不对称**（有遮挡），不能靠中心行判径向；
- 局部平坦性检验判别力不足：120×120 patch 内 `r` 只变 ±0.05，`d` 与 `d/r` 的 CV 差 <0.03，落在噪声内。

**干净解法**：三维平面满足 `1/z` 与像素 `(u,v)` 严格线性；若存的是径向距离 `d`，则 `1/d` 不线性。取 mask 内明显平面拟合 `1/x ~ (u,v)` 比 R²。

**对 v2 的意义（额外红利）**：`dist` 是沿射线距离（`xyz = dist*ray_d + ray_o`，`ray_d` 已归一化，`mvp.py:470`）。若 GT 也是径向距离，**两者量纲天然同构，零换算**。若 GT 是 Z 深度，则需 §4.2 的换算。

### 3.4 数据侧待办

1. 拉 BEDLAM2-depth 的 25 个有深度目录的 GT meta（MB 级），按 §3.2 方法复核 yaw/span —— **对 v2 只影响 RGB 侧可用性，不阻塞深度监督**；
2. `2026-12-08.md:20-21` 记录的 orbit / tracking 目录当时判为「242–423 m / 169–306 m」，**那也是按米读的**，按 cm 修正后为 2.4–4.2 m / 1.7–3.1 m，可能反而可用，但**未下载未实测，标【待核实】**；
3. 其他目录的深度异常值必须逐帧检查（本帧干净不代表全部）。

---

## 4. 四条口径必须做对

### 4.1 外参归一化（用户明确要求记录）

`dataset.py:204-224`，训练与推理同路径，**每个 sample 无条件执行**：

```python
# 204-216：平移到输入相机位置均值 + 旋转到平均朝向系（Gram-Schmidt）
position_avg = input_c2ws[:, :3, 3].mean(0)
forward_avg  = input_c2ws[:, :3, 2].mean(0)
down_avg     = input_c2ws[:, :3, 1].mean(0)
forward_avg  = F.normalize(forward_avg, dim=0)
down_avg     = F.normalize(down_avg - down_avg.dot(forward_avg)*forward_avg, dim=0)
right_avg    = torch.cross(down_avg, forward_avg)
pos_avg      = torch.stack([right_avg, down_avg, forward_avg, position_avg], dim=1)
pos_avg_inv  = torch.inverse(pos_avg)
input_c2ws   = torch.matmul(pos_avg_inv.unsqueeze(0), input_c2ws)
target_c2ws  = torch.matmul(pos_avg_inv.unsqueeze(0), target_c2ws)   # ⚠️ 同一个变换

# 219-224：尺度归一化（只用 input 算）
position_max = input_c2ws[:, :3, 3].abs().max()
scene_scale  = self.config.data.get("scene_scale", 1.0) * position_max
scene_scale  = 1.0 / scene_scale
input_c2ws[:, :3, 3]  *= scene_scale
target_c2ws[:, :3, 3] *= scene_scale
```

要点：
- **只对 `input` 求均值/尺度，target 用同一组参数**（不是各自算）；
- 是**刚体变换 + 各向同性缩放**，所以深度只受 `scene_scale` 影响、不受旋转影响；
- **推理时也走这条路**，喂原始 `w2c` 即可，不要自己先归一化（否则二次缩放）——`mvp/10_convert_hisilicon_cameras.py:20-28` 已记录同一坑。

### 4.2 尺度对齐（★ 本方案唯一的技术风险点）

`dist = sigmoid(x) * max_dist`，`max_dist=500`（`configs/train_stage3.yaml:30`），输出域 (0, 500)。
GT 深度归一化后 = `d_m × scene_scale`，其中 `scene_scale = 1/max|t|`。

⚠️ **`scene_scale` 由相机的绝对位置量级决定，与视差大小无关**：

- BEDLAM 首帧 `pos ≈ (−1159, −2140, 13)` cm，模约 24 m → 转米后 `max|t| ≈ 2.4e3` → `scene_scale ≈ 4e-4`
- 深度归一化后约 **0.03–1.2**
- 要 `dist` 取到 0.03，需 `sigmoid → 6e-5`，即 logit ≈ **−9.7**

~~官方 `scale_bias: -6.9` 暗示初始 logit 在 −6.9 附近（`sigmoid(−6.9)=0.001` → `dist≈0.5`）。~~
**【2026-12-17 勘误】此推导作废**：`scale_bias` 只加在高斯 scale 上，depth 通道是 `bias=False`
的线性输出，没有 −6.9 初值；且 2Xplat 加载器已以输入相机为中心，归一化深度 = 深度/输入基线。
正确的尺度分析见 `finesplat/ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md` §3.3。

**解法（已定 S1）**：转换阶段把 BEDLAM 平移为**以输入相机质心为原点**，让 `max|t|` 由相机间距决定（约 0.5 m 量级）→ `scene_scale ≈ 2` → 深度落到 **1–30**，与 `dist` 的可用区间重合。

- 只改数据，**不碰模型、不碰权重、不碰 `max_dist`**；
- 与 `dataset.py:204-216` 的意图一致（那里已在做平移+旋转，只是平移**量级**被绝对坐标主导了）；
- 备选 S2（改 `max_dist` 500→50）**不采用**：`dist` 语义变了，`mvp.pt` 的位置先验不再兼容，等于破坏暖启。

**验收**：转换后必须打印每序列的 `max(abs(t))`、`scene_scale`、归一化深度 p5/p50/p95，写 `split_report.csv`，确认 p95 < 100 且 p5 > 0.2。

### 4.3 半监督掩码语义

```python
valid = depth_valid & (gt_depth > 0) & torch.isfinite(gt_depth)      # 逐像素
depth_loss = (torch.abs(dist_map - gt_depth) * valid).sum() / valid.sum().clamp(min=1)
```

三条必须写死：

1. **归一化到「有深度样本的平均」而不是全体平均**——否则 1:1 混合时等效 λ 掉一半，两组实验的 λ 不可比；
2. **无深度样本 `valid` 全 0**，`depth_loss` 贡献为 0（`clamp(min=1)` 防除零），不影响 RGB 主损失；
3. **不做 ROI 加权**（与 `loss.py:163-172` 的 RGB loss 一致，少一个变量）；但**报告时必须单独量化人物 ROI 的 depth MAE**——这是测量不是训练改动，用来回答「背景主导梯度是否牺牲了人身上的精度」。

### 4.4 分辨率与 PROPE 网格（已逐行核算，不用改）

`dataset.py:69-71`：

```python
resize_w = int(resize_h / 540 * 960)
resize_h = int(round(resize_h / patch_size)) * patch_size   # patch_size = 8*2 = 16
resize_w = int(round(resize_w / patch_size)) * patch_size
```

代入 `resize_h=544` 实算：`resize_w=960`，两次取整后仍是 **960×544**。

token 网格：`960/8/2 = 60`、`544/8/2 = 34` → `attention2` 的 `patches_x=60, patches_y=34` ✓（`mvp.py:241-244`）；`attention3`：`30` / `17` ✓（`mvp.py:246-249`）

**结论：不动分辨率、不动 PROPE 网格、不改 `resize_h`。** BEDLAM 原生 1280×720（16:9）缩到 960×544（1.765），畸变 0.7%。

---

## 5. 实验设计

### 5.1 训练数据：DL3DV + BEDLAM 1:1 混合

| 数据集 | 规模 | 有深度 | 有视差 | 作用 |
|---|---|---|---|---|
| **DL3DV** | 9,995 场景（`data/dl3dv_train.txt`） | ❌ | ✅ | 保住原域先验、提供多视角几何信号 |
| **BEDLAM2 vcam** | 250 序列 / 78,165 帧 | ✅ | ❌ | 提供深度监督信号 |

**为什么必须混合（两条都不是理论风险）**：

1. **灾难性遗忘**：评测基准是海思 34 例（MVP 现为 25.394）。只用 BEDLAM（UE5 合成、HFOV 98.9°、250 序列）续训 stage-3，很可能覆盖掉 DL3DV 学到的先验，海思榜掉点；
2. **零视差过拟合**：当前 BEDLAM 目录 yaw 极差 max 18.1°、>30° 的 0/250。只用它训 RGB 会退化成单视角复制，B2 的增益会变成「防过拟合」而非「提升几何」，**归因失真**。

混合后深度 loss 只作用在 50% 样本上——**这才是真正的半监督**（同一 batch 内部分有标签）。

> ⚠️ 术语澄清：仅用 BEDLAM 续训是「预训练 + 全监督微调」，`valid` 掩码永远全 1，半监督分支等于没写。必须混合才让掩码真正起作用。

### 5.2 三臂消融

| 组 | 训练数据 | 深度 loss | 目的 |
|---|---|---|---|
| **B1** | DL3DV + BEDLAM 1:1 | ❌ | 基线：混合采样本身的增益（域适应） |
| **B2** | DL3DV + BEDLAM 1:1 | ✅ | 深度监督**净增益** = B2 − B1 |
| **B3** | 同 B2 | ✅ 但 GT 做**像素置换** | 分离「深度信息」与「额外梯度约束」 |

**B3 必须有**：深度监督会改变梯度分布，B2>B1 可能只是「多了个约束让优化更稳」。B3 用**像素置换**（保持直方图与边缘分布、破坏空间结构），不用高斯白噪声——白噪声统计完全不同，模型会走另一条路，比较不公平。

**B3 判据（提前约定，否则必然误读）**：

| 观测 | 解释 |
|---|---|
| B3 ≈ B1 | ✅ B2 的增益来自**深度信息本身** —— 想要的结论 |
| B3 > B1 | ⚠️ 增益来自「额外梯度约束/正则」，B2 解释力下降 |
| B3 < B1 | ⚠️ 噪声有害，模型对输入质量敏感，需检查尺度对齐（§4.2） |

### 5.3 起点与等价性

- 三臂都从 `mvp.pt` 暖启，只 finetune stage-3（`freeze_prev: true`，`configs/train_stage3.yaml:19`）；
- **无新增参数、无形状变化** → 三臂**第 0 步自动逐位等价**，不需要额外验证（相对 v1 旁路方案的一大简化：v1 要靠零初始化，且必须实测）；
- 仍建议一个 sanity check：同一 batch 同一 seed，B2 在 `depth_loss_weight=0` 时 loss 与 B1 **完全相同**（验证代码路径无副作用）。

### 5.4 视角数与 group_size

- **训练 16 输入 + 6 target**：官方 `configs/train_stage3.yaml:60` 的 `num_views: [16,32,64,128]` 已含 16 桶，`batch_size_per_gpu` 对应 16v 用 4；16 可被 `group_size=4` 整除（`mvp.py:398`）；
- **推理 10 视角**（海思主榜口径），用 `group_size=2`（10 不能被 4 整除，`mvp/README.md:26-27` 已定论）；
- 训练/推理视角数不一致是**已知且有先例**的（`mvp/README.md:70` 记录 8 视角 gs2→gs4 与 10 视角高度一致），但报告里必须写明「训练 16 / 推理 10（gs=2）」；
- 连带收益：`dataset.py:128-134` 的断言从 `min_frame_dist >= 31` 放宽到 `>= 15`，BEDLAM 250 序列（全部 ≥117 帧）与 DL3DV（p50 332 帧）都满足。

### 5.5 评测口径（三榜并列，缺一不可）

| 榜单 | 数据 | 报什么 | 作用 |
|---|---|---|---|
| **海思 34 例** | 现有 benchmark | PSNR（对 25.394） | 验域偏移、判可落地性 |
| **BEDLAM held-out** | 留出 20% 序列 | PSNR + depth MAE + δ<1.25 | 自证深度监督效果 |
| **DL3DV held-out** | 现有 benchmark | PSNR | 验遗忘 |

⚠️ **三个数字必须分开报、不许合并**：BEDLAM 是 UE5 合成、HFOV 98.9°；海思是真实端侧；DL3DV 是原训练域。任一单榜都会给出误导性结论。

**门槛（建议）**：B1/B2 在海思 34 例上若掉 >0.5 dB，判域偏移过重，回头改配方（冻结更多层 / 降 BEDLAM 比例 / 只训 DPT head）。

### 5.6 规模与 `depth_loss_weight`

- 第一轮冒烟：20–30 场景 × 5K 步，B1/B2/B3 各一遍。判据：loss 下降、depth MAE 收敛、无 NaN、B2 的 RGB loss 不显著劣化；
- `depth_loss_weight` 初值建议 **0.05–0.1**（相对 `l2_loss_weight: 1.0`）。深度与 RGB 量纲不同，需按 §4.2 验收后的实际深度分布调；第一轮先固定一个值跑通，再扫。

---

## 6. 需要修改的文件（相对 MVP 仓）

仓库根：蓝区 `/data/00950754/repos/MVP`，本机 `C:/code/MVP`。
新代码与 patch 放 `C:/code/media_code/mvp/`（编排层，`AGENTS.md` §1 要求不含官方代码）。

### 6.0 ⚠️ 先分清两份 dataset.py（改错文件会白干）

| 路径 | 是否生效 | 依据 |
|---|---|---|
| **`dataset.py`（仓根）** | ✅ **生效** | `configs/train_stage3.yaml:76` 与 `configs/inference.yaml:49` 都写 `dataset_name: dataset.Dataset`；`train.py:71-74` 用 `importlib.import_module("dataset")` |
| `data/dataset.py` | ❌ 不生效 | `class Dataset(BaseDataset)`（`data/dataset.py:42`），`process_frames(..., resolution)` 签名不同；无任何配置指向 |

两份的 `process_frames` / `ret_dict` 结构也不同，改错文件表现为「改了没反应」。**下文所有行号均指仓根 `dataset.py`。**

### 6.1 必须改（官方文件，共 3 个）

| 文件 | 行号 | 改动 |
|---|---|---|
| **`dataset.py`（仓根）** | `15-36` `resize_and_crop` | 增深度分支：深度走 **NEAREST**（RGB 保持原样），内参缩放逻辑复用 |
| **`dataset.py`（仓根）** | `59-102` `process_frames` | 读深度、同一 `random_crop_ratio` 同步作用（`90-100` 的 magnify+crop 必须同时作用于深度，否则深度与 RGB 错位） |
| **`dataset.py`（仓根）** | `240-248` `ret_dict` | 增 `"depth"` 键，形状 `(N,1,resize_h,resize_w)`；**无深度的场景返回 `torch.zeros` + `torch.tensor(0.)` 有效位** |
| **`model/mvp.py`** | `469` 附近 | 把 `dist` 存入 `gaussians` 字典（现只有 `xyz/feature/scale/rotation/opacity`，`478-485`），或在 `501` 调用 `loss_computer` 时一并传入 |
| **`model/mvp.py`** | `501-519` | 将 `dist_map` / `gt_depth` / `valid` 传给 `loss_computer`；`loss_metrics["loss"]` 已含 `opacity_loss`，深度项同样加进去 |
| **`model/loss.py`** | `147-203` `LossComputer.forward` | 接受可选 `render_depth` / `gt_depth` / `valid`；`edict` 增 `depth_loss`、`depth_mae`、`depth_delta1` |

**只改 3 个文件、6 处**。不改 `image_tokenizer`、不改渲染 fork、不改 `in_channels`、不改 `render_mode`。

### 6.2 新增（编排层，`C:/code/media_code/mvp/`）

| 脚本 | 作用 |
|---|---|
| `30_convert_bedlam.py` | BEDLAM meta → MVP `opencv_cameras.json`；**S1 预平移**（以输入相机质心为原点）；打印 `max(abs(t))` / `scene_scale` / 深度分位 |
| `31_extract_bedlam_frames.py` | 流式解 tar（stream 模式逐帧读取）→ PNG + 深度 `.npy` + meta；不要整体解包（345 G 深度解完约 683 G） |
| `32_build_mixed_split.py` | DL3DV + BEDLAM 1:1 混合清单、按 §3.2 指标筛序列、切 train/val |
| `33_probe_depth_semantics.py` | §3.3 的平面性检验（`1/z` 与 `1/d` 拟合 R² 对比），判定径向距离还是 Z 深度 |
| `34_check_scale_alignment.py` | §4.2 验收：统计归一化深度的 p5/p50/p95 与 `scene_scale` 分布 |

### 6.3 绝对不能动

| 位置 | 原因 |
|---|---|
| `model/mvp.py:305-330`（`_init_tokenizers` / `_create_tokenizer`，`in_channels*64` 在 `327`）、`391` | `in_channels` 保持 12；改了 `mvp.pt` 无法直接加载 |
| `model/mvp.py:284` `requires_grad(self.image_tokenizer, False)` | 冻结边界，finetune 只训 stage-3 |
| `model/mvp.py:398` `group_size` 整除 | v 非 4 倍数直接 EinopsError（训练 16 可整除） |
| `dataset.py:204-224` 场景归一化 | 深度必须用同一 `scene_scale`，重复归一化会二次缩放 |
| `configs/train_stage3.yaml:20` `patch_size: 8` | 改它会让 PROPE 网格与 `in_channels*64` 同时失效 |
| `model/mvp.py:94-104` / `345-355` 渲染调用 | 本方案不碰渲染，保持 `render_mode="RGB"` |

### 6.4 关键配置

| 项 | 官方 stage3 | 本实验 | 理由 |
|---|---|---|---|
| `num_input_frames` | 32 | **16**（训练）/ **10**（推理） | §5.4 |
| `num_target_frames` | 6 | 6 | 不变 |
| `resize_h` | 544 | 544 | 已核算，960×544 ✓ |
| `group_size` | 4 | 4（训练）/ 2（推理 10 视角） | §5.4 |
| `in_channels` | 12 | **12（不变）** | 深度不进输入 |
| `freeze_prev` | true | true | 复用 `mvp.pt` |
| `max_dist` | 500 | **500（不变）** | 改数据不改模型（§4.2 S1） |
| 新增 `depth_loss_weight` | — | 0.05–0.1 起步 | §4.3 |
| 新增 `depth_mode` | — | `{off, on, permute}` | 对应 B1 / B2 / B3 |

### 6.5 ⚠️ 一个极易混淆的同名参数

**`training.train_stage` 不是「训练第几段」**，而是 **PROPE 网格档位**，只有 1 / 2 两个合法值：

```python
# model/mvp.py:217-252
if config.training.train_stage == 1:   # 按 data.resize_h/resize_w 动态算网格
elif config.training.train_stage == 2: # 硬编码 960x544：patches_x=60, patches_y=34
else: raise NotImplementedError
```

`configs/train_stage3.yaml:74` 写 `train_stage: 2` **是正确的**——第三段训练同样需要 960×544 网格。文件名的 "stage3" 指三段式训练的第 3 段，与该参数**同名但语义无关**。不要把 `train_stage` 改成 3（会 `NotImplementedError`）。

---

## 7. 数据管线：BEDLAM → MVP 格式

### 7.1 目录与命名（实测）

```
20240806_1_250_ai1101_vcam/
├── exr_depth/seq_000000/seq_000000_0000.exr        # 1280x720，4.66 MB/帧
├── png/seq_000000/seq_000000_0000.png              # 1280x720，1.38 MB/帧
└── ground_truth/meta_exr/seq_000000/seq_000000_0000_meta.json
```

- 深度、RGB、meta 用**同一套 `seq_XXXXXX_NNNN` 命名**，按 basename 直接对齐，无需帧号映射；
- meta JSON 的键是扁平字符串 `"unreal/camera/curPos/x"`（**不是嵌套 dict**），约 90 个键，多数与重建无关；
- 位姿取 `unreal/camera/curPos/{x,y,z}`（cm）与 `unreal/camera/curRot/{pitch,roll,yaw}`（度）；
- 内参：`unreal/camera/FinalImage/fov` = 98.86°、`focalLength` = 15.412641 mm、`sensorWidth` = 36 mm →
  `focal_px = 15.412641 / 36 * 1280 = 548.01`，`cx = 640`、`cy = 360`；
- ⚠️ `subframe_3` / `subframe_6` 是子帧版本，**本次不用**；只取 `curPos` / `curRot`（= resampled center subframe，见 `unreal/camera/bedlam` 字段）。

### 7.2 必须做的转换

| 步 | 做什么 | 坑 |
|---|---|---|
| 1 | 读 meta → `w2c` | UE 是**左手系 + 度 + cm**；MVP 要 **OpenCV 右手系 + 米制**。`mvp/10_convert_hisilicon_cameras.py:78-82` 的 `FLIP_GL2CV = diag(1,-1,-1)` 只适用 OpenGL→OpenCV 的**手性翻转**，UE 轴序不同，**不能直接套用**，必须按 UE→OpenCV 标准换轴重写并验证 |
| 2 | 位置 cm → m | 除以 100 |
| 3 | **S1 预平移** | 减去输入相机质心，使 `max(abs(t))` 由相机间距决定（§4.2）；**必须在求 `scene_scale` 之前完成** |
| 4 | 深度 EXR → npy | 按**通道名**取 `FinalImageMovieRenderQueue_WorldDepth.R`；⚠️ `cv2` 读多层 EXR 只返回 RGBA，**必须用 `OpenEXR`**（蓝区 `mvp` env 已装） |
| 5 | 写 `opencv_cameras.json` | 格式见 `dataset.py:104-113`；`file_path` **相对 scene 目录** |
| 6 | 深度落盘 | 与 RGB 同 basename 的 `.npy`（float32，**存 m 不存归一化值**——`scene_scale` 是每 sample 现算的，落盘归一化会锁死） |
| 7 | 打印诊断 | 每序列 `max(abs(t))`、`scene_scale`、yaw 极差、位置极差、深度 p5/p50/p95 → `split_report.csv` |

### 7.3 解包策略

10 个 RGB tar（10–12 GB）+ 10 个深度 tar（33–41 GB），**都不自动解包**。
用流式 `tarfile.open(..., 'r|')` 边读边写，已实测可只取指定帧（`/tmp/_bfr2`、`/tmp/_bexr`）。不要整体解包——345 G 深度解完约 683 G（4.66 MB × 78,165 帧）。

---

## 8. 执行顺序

1. **深度语义判别**（§3.3 平面性检验）——决定 §4.2 要不要做 径向→z 换算；
2. 拉 25 个有深度目录的 GT meta，按 §3.2 复核视差（**不阻塞主流程**，只为判断能否额外用作 RGB 训练）；
3. 写 `31_extract_bedlam_frames.py`，解 20–30 序列成小样本集；
4. 写 `30_convert_bedlam.py`（含 S1 预平移）+ `34_check_scale_alignment.py`，**先验收尺度**再往下；
5. 改 `dataset.py` / `mvp.py` / `loss.py`（§6.1 的 6 处）；
6. 跑 **B1**（`depth_mode=off`）确认管线没坏，且与 `mvp.pt` 原推理结果一致；
7. 跑 sanity check（`depth_loss_weight=0` 时 B2 与 B1 loss 完全相同）；
8. **B2** → **B3**；
9. 三榜汇总，再决定是否扩到完整子集。

---

## 9. 风险与退路

| 风险 | 触发条件 | 退路 |
|---|---|---|
| **尺度不匹配**（§4.2） | 归一化深度 p95 > 100 或 p5 < 0.2 | 调 S1 的预平移基准；最后手段才是改 `max_dist`（会破坏暖启） |
| **域偏移伤害海思榜** | B1/B2 掉 >0.5 dB | 降 BEDLAM 比例 / 冻结更多层 / 只训 DPT head |
| **零视差导致归因失真** | B2 增益全部来自「抑制单视角过拟合」 | 看 B3 是否也涨；若 B3≈B2，说明增益是正则效应而非深度信息 |
| **BEDLAM 深度语义判错** | 平面性检验失败 | 用「反投影后 3D 点应落在同一平面」直接拟合，比通道名更可靠 |
| **深度增益本来就小** | B2−B1 < 0.1 dB | 这是**合理结论**：深度只作正则、不改前向信息量，上限本就低。此时应转向「深度输入」方案，但需先解决部署问题 |

---

## 10. 与既有记录的冲突（必须同步修正）

`../.workbuddy/memory/2026-12-08.md:18-25` 记录：

> 「`20240806_1_250_ai1101_vcam` | vcam | 250/250 有平移，**3–5 m**（相邻帧 4–5cm）」

**本次实测推翻**：该目录 250 序列位置极差 p50 = 5.7 **cm**、max 62.7 **cm**，yaw 极差 max 18.1°。当时把 meta 的 cm 当成 m，**量级差 100 倍**。

orbit / tracking 两条（242–423 m、169–306 m）若同比例修正，即 **2.42–4.23 m** 与 **1.69–3.06 m** —— 那是**可用的**视差量级。但这两个目录**未下载、未实测**，【待核实】，不能据此排进训练池；也不能反过来断言不可用。**「哪个目录能用」需全部按 cm 重算。**
