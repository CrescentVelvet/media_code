# MVP 深度输入实验设计（BEDLAM GT 深度）

> 更新：2026-12-08。状态：**设计已定，代码未动**。
> 官方仓 `/data/00950754/repos/MVP`（蓝区）/ `C:\code\MVP`（本机），commit `a2030d4`，与本机一致。
> 数据：`/data/sata/00950754/bedlam/{BEDLAM2, BEDLAM2-depth}/20240806_1_250_ai1101_vcam`（105 G + 345 G，已下完）。

## 0. 一句话结论

MVP 的输入是 12 通道拼接（`model/mvp.py:375`），深度**只有一个干净注入点**；但注入方式与训练起点在技术上**绑死**——concat 必然破冻结层、只能从头训，add 旁路才能只训 stage-3。因此「两种方式都试」**不够**，必须补一格 add+全量重训才能归因。

⚠️ **前置阻塞：目前唯一下载的 BEDLAM 目录几乎无视差，不能直接作为多视角训练数据。** 详见 §1。

---

## 1. 数据实测（2026-12-08，蓝区只读）

### 1.1 已下载内容

| 路径 | 内容 | 体积 |
|---|---|---|
| `BEDLAM2/20240806_1_250_ai1101_vcam/png/` | RGB PNG 10 个 tar，1280×720 | 105 G |
| `BEDLAM2/.../ground_truth/` | `_gt_centersubframe_exr_meta(.csv).tar.gz` | 35 M |
| `BEDLAM2-depth/.../exr_depth/` | 深度 EXR 10 个 tar | 345 G |
| `BEDLAM2-depth/.../ground_truth/` | `_gt_centersubframe_exr_depth_meta(.csv).tar.gz` | 24 M |

序列数 **250**，帧数 **78,165**；帧数分布 min 117 / p10 133 / p50 293 / p90 477 / max 477，**<16 帧的序列 0 个**，全部 ≥32 帧。所以 §6.4 的 16 视角配方在帧数上完全够用。

### 1.2 ⚠️ 相机几近静止——这是本轮最重要的发现

对 250 个序列逐帧读 `unreal/camera/curPos/*` 与 `curRot/yaw`，取**解包裹后的全帧极差**（不是首末帧差，避免来回摆动被抵消）：

| 指标 | min | p50 | p90 | max |
|---|---|---|---|---|
| yaw 极差 (°) | 0.4 | **3.2** | 11.0 | **18.1** |
| 位置极差 (cm) | 1.2 | **5.7** | 39.3 | **62.7** |

- yaw > 30° 的序列：**0 / 250**；> 10° 的只有 29 / 250
- 位置 > 100 cm 的序列：**0 / 250**；> 50 cm 的只有 14 / 250
- 双条件（yaw>30° 且 span>50 cm）：**0 / 250**

**单位判定依据**（三者互相印证，1 单位 = 1 cm）：
- `be_seq.csv` 第 1 行 `camera_height_min=50; camera_height_max=250`（相机离地 0.5–2.5 m）
- 同处 `ground_height_world = cameraroot_z = -139.99`（地面在 −140）
- 首帧 `unreal/camera/curPos/z = 12.98` → 离地 `12.98 − (−139.99) = 153` cm = 1.53 m ✓ 落在 [50,250]

若按米解释：相机离地 153 m、场景半径 200 m，与单人 vcam 语义矛盾。

**图像侧交叉验证**（seq_000000 第 0 帧 vs 第 63 帧，`cv2.phaseCorrelate`）：全局位移 **4.12 px / 1280**（focal 548 px）≈ **0.43°**，与 meta 中 yaw 从 `69.86` 变到 `70.29`（Δ=0.43°）**逐位吻合**。

**结论**：`20240806_1_250_ai1101_vcam` 是**机位近乎固定**的序列，与 `2026-12-08.md` 记录的「vcam 250/250 有平移、3–5 m」**相反**——当时把 meta 数值按米读了，实际是 cm，跨度是 3–5 **cm**。

### 1.3 现有榜单对照组（判断这批数据够不够）

`mvp/README.md:167-171` 的记录：case6 光轴夹角中位数 **0.5°**，MVP 落后海思 **−12.26 dB**；case1 是 **24.4°**，MVP 领先。

本目录最大 yaw 18.1°、p50 3.2°，**介于崩盘线与满分线之间且偏下**。按此推断：多数序列会落在「基线塌陷、前馈模型失效」区间。

### 1.4 深度语义（部分确认）

解出 `seq_000000_0000.exr`。EXR 规格与真实数值：

| 项 | 实测 |
|---|---|
| 尺寸 / 压缩 | 1280×720，ZIP(3) |
| 通道 | 头部声明 **20**，实际写入 **12**（`A/B/G/R` + 4×`WorldDepth` + 4×`ActorHitProxyMask00/01/02`） |
| 取值通道 | **`FinalImageMovieRenderQueue_WorldDepth.R`**，HALF 16 bit |
| 数值范围 | 86.4 – 3084.0，p50 **295.5**（cm） |
| 异常值 | NaN 0 / 0 值 0 / inf 0（**本帧干净，不能外推其他目录**） |
| mask | `ActorHitProxyMask00.R` >0.5 共 827,970 px（占 90%） |

**必须按通道名取，不能按位置索引**（声明 20 写入 12）。

**径向 vs Z 深度：【待核实】**。本轮两个判据都不能定性：
- 中心行左右 = 421.0 / 91.1 / 115.3，**不对称**（有遮挡物），不能靠中心行判径向；
- 地面行 700 = 419.4 / 1443.3 / 214.9 / 120.2，峰值未必是地面；
- 局部平坦性检验（3 个 120×120 patch 比较 `d` 与 `d/r` 的 CV）判别力不足，patch 内 `r` 变化仅约 ±0.05，两者 CV 差 <0.03，落在噪声内。

**干净解法（下一步执行）**：对任意三维平面，`1/z` 与像素坐标 `(u,v)` 严格线性；若通道存的是径向距离 `d`，则 `1/d` 不线性。取 mask 内一块明显平面（墙/地），拟合 `1/x ~ (u,v)` 比 R²。R²(`1/d`) 显著低于 R²(`1/(d/r)`) 即证明是径向距离。

### 1.5 数据侧待办（阻塞训练池）

1. 25 个有深度的目录里，**是否还有别的目录 yaw 跨度更大**——本机无法判断，需 `./canada_h100/15_download_bedlam.py --list --both` 后逐个拉 GT（MB 级）核算；
2. 若全部目录都是「近乎静止」，则**前馈多视角路线在 BEDLAM 上不成立**，只能退化为单目深度监督（此时 MVP 与单目方法不可比，需重新定义实验意义）；
3. `2026-12-08.md:20-21` 记录的 orbit / tracking 目录（`20241211_5-10_250_rome_orbit_zoom`、`20241213_1_250_rome_tracking`）当时判为有平移，但**那也是按米读的**，同样需要重新按 cm 复核。

---

## 2. 架构分析：深度只有一个干净注入点

### 2.1 输入拼接（唯一入口）

`model/mvp.py:363-376`：

```python
ray_o, ray_d = compute_plucmap(i_fxfycxcy, i_c2w, h, w)   # 各 (b,v,3,h,w)
o_cross_d = torch.cross(ray_o, ray_d, dim=2)               # (b,v,3,h,w)
i_normalized_image = input_data_dict["image"] * 2.0 - 1.0  # (b,v,3,h,w)
i_raymap_images = torch.concat([ray_o, ray_d, o_cross_d, i_normalized_image], dim=2)
```

4 组 × 3 通道 = **12**，对应 `configs/*.yaml` 的 `in_channels: 12`。

### 2.2 之后全部只吃 token

`mvp.py:391-395` → `_create_tokenizer`（`mvp.py:320-330`）：

```
Rearrange("b v c (hh ph)(ww pw) -> b (v hh ww)(ph pw c)", ph=pw=8)
Linear(in_channels * 64, dim1=256, bias=False)     # 768 → 256
LayerNorm(256, bias=False)
```

**这是全模型唯一读 `in_channels` 的地方**。stage1/2/3、DPT head、PROPE、高斯头都只处理 `(b, L, 256→1024)` 的 token，与输入通道数无关。

所以注入深度**只有两种可能**：改这层输入宽度（concat），或在 token 上加一路（旁路）。

### 2.3 内部已有深度变量（关键巧合）

`mvp.py:469-470`：

```python
dist = xyz.mean(dim=-1, keepdim=True).sigmoid() * max_dist   # max_dist = 500
xyz  = dist * rayd_gs + rayo_gs
```

高斯位置本来就是**沿射线的一维标量深度**，量纲是 `dataset.py:219-224` 归一化后的场景单位（输入相机 `max|t| = 1`）。

两点后果：
1. 深度监督可以零成本作用在 `dist` 上，推理仍纯 RGB；
2. `dist` 是**沿射线距离**，若 BEDLAM 通道也是径向距离（§1.4 待核实），两者量纲天然同构——**若判为径向，A1 路线不需要任何几何换算**。

### 2.4 冻结边界（决定 concat/add 的耦合）

`configs/train_stage3.yaml:19` 是 `freeze_prev: true`，`mvp.py:282-290` 冻结：

```python
register_token_init, image_tokenizer, stage1, stage2,
merge_block1, resize_block1, merge_block2, resize_block2
```

`image_tokenizer` 在冻结清单里。由此：

| 注入方式 | 对 `image_tokenizer` 的影响 | 能否只训 stage-3 |
|---|---|---|
| **concat 13ch** | `Linear(768→256)` 变 `Linear(832→256)`，**形状变化** | ❌ 冻结层无法改形状，必须解冻 → 必须从头训 |
| **add 旁路** | 完全不动 | ✅ 可以 |

**这就是「拼接↔从头训、旁路↔stage3」的成因**——不是设计选择，是形状约束。

---

## 3. 几何换算：三条口径必须一起做对

深度进 loss 之前必须过三步，任何一步漏掉都会「loss 在降但深度全错」，且**看图看不出来**。

### 3.1 尺度与单位

BEDLAM 深度单位是 **UE 厘米**（§1.2 已证）。换算链：

```
d_m = d_cm / 100                     # cm → m
d_norm = d_m * scene_scale           # 与相机同一归一化，见下
```

`scene_scale` 来自 `dataset.py:219-224`：

```python
position_max = input_c2ws[:, :3, 3].abs().max()
scene_scale = config.data.get("scene_scale", 1.0) * position_max
scene_scale = 1.0 / scene_scale
input_c2ws[:, :3, 3] *= scene_scale
```

⚠️ **深度必须乘同一个 `scene_scale`**，否则「米」被硬编码进模型；且 `scene_scale` 由**输入相机**决定，target 相机用同一个值（`dataset.py:223-224` 两条都乘同一个变量）。

### 3.2 径向距离 → Z 深度（仅当 §1.4 判为径向）

gsplat 的 `ED` 是 **z-depth**（`rendering_cuda/gsplat/rendering.py:877-886`：`render_colors[...,-1:] / render_alphas`，其中 z 取自透视投影的相机系 z 分量）。

若 GT 存径向距离，边界处差异不可忽略：本目录 HFOV = 98.86°（`unreal/camera/FinalImage/fov`），r 范围 1.000–1.671（focal 548 px 实测），**边缘 `d_radial / z` 可达 1.67，即 67% 系统性高估**。

换算（与 `model/utils.py:64-70` 的 ray 方向定义严格一致）：

```python
x = (u + 0.5 - cx) / fx
y = (v + 0.5 - cy) / fy
z = d_radial / sqrt(x*x + y*y + 1)
```

### 3.3 验证方式（不靠肉眼）

反投影往返自检：用 GT 的 `(d, K, w2c)` 反投影到 3D，再投影回同一像素，要求误差 **< 1e-6 px**。这一步能同时抓住「单位错」「径向当 z」「fx/fy 与 cx/cy 装反」三类错误。

### 3.4 与 MVP 尺度范围的兼容性

归一化后深度大约 0.5–30（依 §1.2 的 cm 解释）。而高斯位置 `dist = sigmoid(x) * 500`：

| 目标 dist | 需要的 sigmoid | 对应 logit |
|---|---|---|
| 0.5 | 0.001 | −6.9 |
| 5 | 0.010 | −4.6 |
| 30 | 0.060 | −2.75 |

⚠️ 全部落在 sigmoid **左端低梯度区**，与官方 `scale_bias: -6.9`（`configs/train_stage3.yaml:26`）量级一致，属设计内。但若 R2 发现 depth MAE 降不下去，**第一个该查的就是 `max_dist`（`mvp.py:469`）是否随数据尺度调整**——这是数据尺度问题，不是配方问题。

### 3.5 无效值

`valid = (d > 0) & torch.isfinite(d)`。本帧实测无异常（§1.4），但**其他目录必须逐帧检查**：合成数据天空/未命中像素可能是 0 或极大值。掩码不进 ROI 权重（§4.3），只排除 NaN 来源。

---

## 4. 训练配方层面必须处理的四件事

### 4.1 外参归一化（用户明确要求记录）

`data/dataset.py:203-224` 在**每个 batch 每个 sample** 上无条件执行，训练与推理同路径：

```python
position_avg = input_c2ws[:, :3, 3].mean(0)          # 输入相机位置均值
forward_avg  = input_c2ws[:, :3, 2].mean(0)          # 输入相机 +z 均值
down_avg     = input_c2ws[:, :3, 1].mean(0)
forward_avg  = F.normalize(forward_avg, dim=0)
down_avg     = F.normalize(down_avg - down_avg.dot(forward_avg)*forward_avg, dim=0)  # Gram-Schmidt
right_avg    = torch.cross(down_avg, forward_avg)
pos_avg      = stack([right_avg, down_avg, forward_avg, position_avg], dim=1)  # (4,4)
pos_avg_inv  = torch.inverse(pos_avg)
input_c2ws   = pos_avg_inv @ input_c2ws              # 平移到均值 + 旋转到平均朝向系
target_c2ws  = pos_avg_inv @ target_c2ws             # ⚠️ 同一个变换

position_max = input_c2ws[:, :3, 3].abs().max()
scene_scale  = 1.0 / position_max                    # 尺度归一化
input_c2ws[:, :3, 3]  *= scene_scale
target_c2ws[:, :3, 3] *= scene_scale
```

要点：
- **只对 `input` 求均值/尺度，target 用同一组参数**（不是各自算）；
- 这是**刚体变换 + 各向同性缩放**，因此深度只受 `scene_scale` 影响，不受旋转影响；
- **推理时也走这条路**，所以喂原始 w2c 即可，不要自己先归一化（否则二次缩放）——`mvp/10_convert_hisilicon_cameras.py:20-28` 已记录同一坑。

⚠️ **与 BEDLAM 的结构性冲突（新发现）**：`scene_scale = 1/max|t|`，而 BEDLAM 的 `max|t|` 取决于场景原点多远，不是相机间距。

- 若相机绝对位置量级大（如 seq_000000 的 `pos ≈ (-1159, -2140, 13)` cm，模约 24 m），`max|t| ≈ 2.4e3`（cm 归一化后），`scene_scale ≈ 4e-4`。此时深度乘完只有 0.03–1.2，**比 MVP 训练分布小一个数量级以上**。
- 而这个值**与视差大小无关**：一个相机完全不动、但离世界原点 100 m 的序列，`scene_scale` 仍会很小，导致整个场景被压成一个点，`dist` 落在 sigmoid 极左端。

**这不是可以忽略的细节**：它意味着 BEDLAM 必须先做「以输入相机质心为原点」的预平移，或者接受 `max_dist` 需要按数据集重标定。建议在转换脚本里**显式打印 `max|t|` 与 `scene_scale` 的分布**，先看量级再决定是否改 `max_dist`。

### 4.2 视角数与 group_size

- `mvp.py:398` 的 `rearrange(..., g=v // self.group_size)` 要求 **v 能被 `group_size=4` 整除**，否则 EinopsError。
- 官方 stage3 是 32 输入 + 6 target（`configs/train_stage3.yaml:44-46,52`）。**本实验改用 16 输入 + 6 target**（用户定：32v 在 FineSplat 上爆显存，且用不了这么多视角）。
- 连带收益：`dataset.py:128-134` 的断言从 `min_frame_dist >= 31` 放宽到 `>= 15`，可用序列更多。本目录 250 序列全部 ≥117 帧（§1.1），两条都满足。

### 4.3 深度 loss 的口径

- **全图**，不做 ROI 加权（与 `model/loss.py:163-172` 的 RGB loss 一致，少一个变量）；
- 但**报告时必须单独量化人物 ROI 的 depth MAE**——这是测量而非训练改动，用来回答「背景主导梯度是否牺牲了人身上的精度」；
- `ED` 在 alpha≈0 处会 `0/1e-10`，必须乘 `(alpha > 1e-3)` 掩码。

### 4.4 分辨率与 PROPE 网格（已逐行核算，不用改）

`data/dataset.py:69-71`：

```python
resize_w = int(resize_h / 540 * 960)
resize_h = int(round(resize_h / patch_size)) * patch_size   # patch_size = 8*2 = 16
resize_w = int(round(resize_w / patch_size)) * patch_size
```

代入 `resize_h=544` 实算：`resize_w=960`，两次取整后仍是 **960×544**。

token 网格：`960/8/2 = 60`、`544/8/2 = 34` → `attention2` 的 `patches_x=60, patches_y=34` ✓（`mvp.py:241-244`）
`attention3`：`60/2=30`、`34/2=17` ✓（`mvp.py:246-249`）

BEDLAM 原生 1280×720（16:9 = 1.778）缩到 960×544（1.765），**畸变仅 0.7%**，PROPE 断言（`model/prope_custom.py:223`）成立。

**结论：不动分辨率、不动 PROPE 网格、不改 `resize_h`。** 把 BEDLAM 的 1280×720 当普通输入源喂进去即可。

---

## 5. 实验矩阵：4 组主表 + 1 组去混淆

用户的直觉「两种方式都得试」成立，但**仅这两种的对比是混淆的**，因为 §2.4 已证明「注入方式」与「训练起点」绑死。补一格即可分离。

| 组 | 注入 | 起点 | 深度可用 | 目的 |
|---|---|---|---|---|
| **R0** | 无 | stage-3 续训（`mvp.pt`） | — | 基线：BEDLAM 域上纯 RGB 的天花板 |
| **R1** | add 旁路 | stage-3 续训 | ❌ 只用在 loss | 深度监督是否有效（推理仍纯 RGB） |
| **R2** | add 旁路 | stage-3 续训 | ✅ 输入 + loss | 深度**输入**是否有额外增益（GT 深度，oracle 上界） |
| **R3** | add 旁路 | stage-3 续训 | ✅ 但为**像素置换噪声** | 分离「深度信息」与「多一路可训练参数」 |
| **R4** | **concat 13ch** | **从头训**（stage1→2→3） | ✅ 输入 + loss | 融合方式的代价/收益（必须全量重训） |
| **R5** | add 旁路 | **从头训** | ✅ 输入 + loss | ⭐ **去混淆对照**：与 R4 仅差注入方式 |

### 5.1 为什么必须有 R5

R4 vs R2 的差异同时包含「融合方式」和「训练起点」两个变量，无法归因。
R4 vs R5 只差注入方式，**才能真正回答「concat 比 add 好在哪」**。

代价：R5 要做一次完整三阶段重训，是这组实验里最贵的一格。若不打算回答「融合方式哪个好」，可以砍掉 R4/R5，只保留 R0–R3（此时结论只覆盖 add 旁路，需在文档里写明）。

### 5.2 R3 的判据（必须提前约定，否则必然误读）

| 观测 | 解释 |
|---|---|
| R3 ≈ R0 | ✅ R2 的增益来自**深度信息本身** —— 想要的结论 |
| R3 > R0 | ⚠️ 增益来自「多一路旁路 + 可训练参数」，R2 的解释力下降 |
| R3 < R0 | ⚠️ 噪声有害，说明模型对输入质量敏感，需检查归一化 |

**噪声必须是像素置换（permute），不是高斯白噪声**：置换保持直方图与边缘分布、只破坏空间结构，与真深度同分布；白噪声统计完全不同，模型会走另一条路，比较不公平。

### 5.3 起点与暖启等价性

- R1/R2/R3 从 `mvp.pt` 加载，`depth_tokenizer` 的 `Linear` 权重**初始化为 0**（`nn.init.zeros_`），保证**第 0 步与 R0 逐位等价**。这个等价性必须实测验证：同一 batch、同一 seed，R0 与 R1 的首步 loss 应完全相同（float32 下 bitwise，bf16 下 ≤1e-6 相对误差）。
- R4 的 concat 版本若要暖启，做法是把 `mvp.pt` 的 `(256,768)` 拷进 `(256,832)` 的**前 768 列**、新增 64 列置零。但 `freeze_prev=true` 用不了，**必须 `freeze_prev=false` 从头训**，所以这一步只对 stage1 有意义——实际建议直接随机初始化。

### 5.4 评测口径（双榜并列，缺一不可）

| 榜单 | 数据 | 报什么 | 作用 |
|---|---|---|---|
| **BEDLAM held-out** | 留出 20% 序列 | PSNR + depth MAE + δ<1.25 | 自证深度监督效果 |
| **海思 34 例** | 现有 benchmark | PSNR（对 25.394） | 验域偏移 |

⚠️ **两个数字可能相反**，必须分开报、不许合并：
- BEDLAM 是 UE5 合成、HFOV 98.9°；
- 海思是真实端侧采集。
- 若只报 BEDLAM，是自证；若只报海思，一旦掉点无法区分「深度监督没用」和「域偏移伤害」。

**域偏移门槛（建议）**：R1/R2 在海思 34 例上若相比 25.394 掉超过 **0.5 dB**，判域偏移过重，需回头改配方（如冻结更多层、只用 BEDLAM 一小部分 mix 进 DL3DV）。

### 5.5 规模

第一轮：**小样本冒烟**——20–30 序列 × 5K 步，R0–R3 各跑一遍。判据：loss 下降、depth MAE 收敛、无 NaN。
冒烟通过再上完整子集（200 序列 × 5万步）。

---

## 6. 需要修改的文件（绝对路径 + 行号）

仓库根：蓝区 `/data/00950754/repos/MVP`，本机 `C:/code/MVP`。
新代码放 `C:/code/media_code/mvp/`（编排层），**改动官方的部分做成 patch + 说明**，避免污染官方仓。

### 6.0 ⚠️ 先分清两份 dataset.py（改错文件会白干）

MVP 仓里有**两份**同名文件，配置用的是**仓根那一份**：

| 路径 | 是否生效 | 依据 |
|---|---|---|
| **`dataset.py`（仓根）** | ✅ **生效** | `configs/train_stage3.yaml:76` 与 `configs/inference.yaml:49` 都写 `dataset_name: dataset.Dataset`；`train.py:71-74` 用 `importlib.import_module("dataset")` |
| `data/dataset.py` | ❌ 不生效 | `class Dataset(BaseDataset)`（`data/dataset.py:42`），`process_frames(..., resolution)` 参数不同；无任何配置指向 |

两份的 `process_frames` / `ret_dict` 结构也不同，改错文件会「改了没反应」。**下文所有行号均指仓根 `dataset.py`。**

### 6.1 必须改（官方文件）

| 文件（相对 MVP 仓） | 行号 | 改动 |
|---|---|---|
| **`dataset.py`（仓根）** | `15-36` `resize_and_crop` | 增加深度分支：深度走 **NEAREST**（图像保持原样），内参缩放逻辑复用 |
| **`dataset.py`（仓根）** | `59-102` `process_frames` | 读深度、同一 `random_crop_ratio` 同步作用（`90-100` 的 magnify+crop 必须同时作用于深度） |
| **`dataset.py`（仓根）** | `240-248` `ret_dict` | 增 `"depth"` 键，形状 `(N,1,H,W)` |
| `model/mvp.py` | `357-376`（`forward` 起） | 在 `375` 之后插入：`input_data_dict.get("depth")` 存在时构造 `i_depth` 并过旁路；**不改 375 行的 12 通道主路** |
| `model/mvp.py` | `61-104` `GaussianRenderer.render`（`render_mode` 在 `101`） | `render_mode="RGB"` → `"RGB+ED"`，返回 4 通道；`backgrounds` 无需改（`rendering.py:731-740` 自动补零通道） |
| `model/mvp.py` | `107-130` `GaussianRenderer.forward`（缓冲区在 `121`） | `torch.zeros(B, V, H, W, 3)` → `4`；`130` 的返回通道随之 |
| `model/mvp.py` | `345-352` `render_one`（仅 `inference_mode`） | 保持 `render_mode="RGB"` 不变——推理不解码深度，省一档时间 |
| `model/mvp.py` | `499-519`（`499` permute、`501` loss、`518-519` opacity） | 拆 4 通道：前 3 进 RGB loss，末 1 进 `depth_loss`；需 alpha 掩码 + §3.2 换算 |
| `model/loss.py` | `147-203` `LossComputer.forward` | 接受可选 `render_depth` / `gt_depth` / `valid_mask`；`edict` 增 `depth_loss`、`depth_mae`、`depth_delta1` |

### 6.2 新增（不改官方语义）

| 完整路径 | 内容 |
|---|---|
| `/data/00950754/repos/MVP/model/depth_bypass.py`<br>`C://code//MVP//model//depth_bypass.py` | `DepthTokenizer`：`Rearrange("b v c (hh ph)(ww pw) -> b (v hh ww)(ph pw c)")` + `Linear(64→256, bias=False)` + `LayerNorm(256, bias=False)`；`Linear` 权重 `zeros_` 初始化 |
| `.../model/depth_utils.py` | `radial_to_z(d, fxfycxcy)`、`cm_to_m(d)`、`apply_scene_scale(d, s)`、`backproject_roundtrip_check(...)` |
| `C://code//media_code//mvp//30_convert_bedlam.py` | BEDLAM meta → MVP `opencv_cameras.json`；照 `mvp/10_convert_hisilicon_cameras.py` 写法 |
| `C://code//media_code//mvp//31_build_bedlam_split.py` | 按 §1.2 的 yaw/span 指标筛序列、切 train/val、写清单 txt |
| `C://code//media_code//mvp//32_extract_bedlam_frames.py` | 流式解 tar（§7.3），产出小样本集 |
| `.../configs/train_stage3_depth.yaml` | 基于 `train_stage3.yaml`，`num_input_frames: 16`、`depth_loss_weight`、`depth_mode: {none, input, noise}` |

### 6.2b 编排层的落地方式（重要）

`media_code/mvp/` 是**编排层**，不含官方代码（`AGENTS.md` §1）。因此改动分成两类：

| 类型 | 落地方式 |
|---|---|
| 新增文件（`depth_bypass.py` / `depth_utils.py` / `train_stage3_depth.yaml`） | 直接写进 MVP 仓（服务器 `~/repos/MVP/`），**复制脚本放在 `media_code/mvp/`**（如 `33_apply_depth_patch.sh`），保证服务器可复现 |
| 修改官方已有文件（`dataset.py` / `model/mvp.py` / `model/loss.py`） | 做成 `media_code/mvp/patches/0001-depth.patch`，配 `40_apply_depth_patch.sh` 一键 `git apply`；**不直接改官方仓**，便于 `git checkout` 回滚与 clean 基线对比 |

⚠️ 服务器上已有 `/data/00950754/output/freeze_rebuild/MVP` 这类工作副本（12-08 冻结重建流程的产物），**不要混用**：本实验在 `~/repos/MVP` 单独开分支 `depth-exp`。

### 6.3 绝对不能动

| 位置 | 原因 |
|---|---|
| `model/mvp.py:305-330`（`_init_tokenizers` / `_create_tokenizer`，`in_channels*64` 在 `327`）、`391` | 冻结层（`284` 处 `requires_grad(...,False)`）；concat 方案要改它 = 必须解冻 = 配方变形 |
| `model/mvp.py:398` `group_size` 整除 | v 非 4 倍数直接 EinopsError |
| `data/dataset.py:203-224` 场景归一化 | 深度必须用同一 `scene_scale`，重复归一化会二次缩放 |
| `configs/train_stage3.yaml:20` `patch_size: 8` | 改它会让 PROPE 网格与 `in_channels*64` 同时失效 |

### 6.4 关键配置改动清单

| 项 | 官方 stage3 | 本实验 | 理由 |
|---|---|---|---|
| `num_input_frames` | 32 | **16** | 用户定：32v 爆显存且用不上；兼顾显存与保留 24v/32v 桶 |
| `num_target_frames` | 6 | 6 | 不变 |
| `resize_h` | 544 | 544 | 已核算，960×544 ✓ |
| `group_size` | 4 | 4 | 16 可整除 |
| `freeze_prev` | true | R0–R3 true / R4–R5 **false** | §2.4 |
| `in_channels` | 12 | R0–R3 **12** / R4–R5 **13** | 注入方式决定 |
| `inference.chunk_size` | 4 | 4 | 不变 |

### 6.5 ⚠️ 两个极易混淆的同名参数

**`training.train_stage` 不是「训练第几段」**，而是 **PROPE 网格档位**，只有 1 / 2 两个合法值：

```python
# model/mvp.py:217-252
if config.training.train_stage == 1:   # 按 data.resize_h/resize_w 动态算网格
elif config.training.train_stage == 2: # 硬编码 960×544：patches_x=60, patches_y=34
else: raise NotImplementedError
```

`configs/train_stage3.yaml:74` 写 `train_stage: 2` **是正确的**——第三段训练同样需要 960×544 网格，填 2 才会走对分支。文件名的 "stage3" 指三段式训练的第 3 段，与这个参数**同名但语义无关**。改动时不要把 `train_stage` 当成 3。

**`num_views: [16, 32, 64, 128]`（`train_stage3.yaml:60`）已含 16 视角桶**，`batch_size_per_gpu: [4,2,1,1]` 对应 16v 用 batch 4。所以本实验的 16 视角配方**不需要新增桶**，只需把 `data.num_input_frames` 与 `num_views` 对齐，并注意 `batch_size_per_gpu` 按显存调（R2 多一路旁路 + 4 通道渲染，16v batch 4 在 H100 上应仍宽裕，需实测）。

---

## 7. 数据管线：BEDLAM → MVP 格式

### 7.1 目录与命名（实测）

```
20240806_1_250_ai1101_vcam/
├── exr_depth/seq_000000/seq_000000_0000.exr        # 1280×720，4.66 MB/帧
├── png/seq_000000/seq_000000_0000.png              # 1280×720，1.38 MB/帧
└── ground_truth/meta_exr/seq_000000/seq_000000_0000_meta.json
```

- 深度、RGB、meta 用**同一套 `seq_XXXXXX_NNNN` 命名**，直接按 basename 对齐，不需要帧号映射。
- meta JSON 的键是扁平 `"unreal/camera/curPos/x"` 形式（**不是嵌套 dict**），共 ~90 个键，多数与重建无关。
- 位姿取 `unreal/camera/curPos/{x,y,z}`（cm）与 `unreal/camera/curRot/{pitch,roll,yaw}`（度）。
- 内参：`unreal/camera/FinalImage/fov` = 98.86°，`focalLength` = 15.41 mm，`sensorWidth` = 36 mm →
  `focal_px = 15.412641 / 36 * 1280 = 548.01`；`cx = 640, cy = 360`。
- ⚠️ `subframe_3` / `subframe_6` 是子帧版本，**本次不用**；只取 `curPos` / `curRot`（= resampled center subframe，见 `unreal/camera/bedlam` 字段说明）。

### 7.2 必须做的转换

| 步 | 做什么 | 坑 |
|---|---|---|
| 1 | 读 meta → `w2c` | UE 是 **左手系 + 度 + cm**；MVP 要 **OpenCV 右手系 + 米制**。`mvp/10_convert_hisilicon_cameras.py:78-82` 的 `FLIP_GL2CV = diag(1,-1,-1)` 只适用于 OpenGL→OpenCV 的**手性翻转**，UE 的手性/轴序不同，**不能直接套用**，必须按 UE→OpenCV 的标准换轴重写并验证 |
| 2 | 位置 cm → m | 除以 100 |
| 3 | 深度 EXR → npy/png | 按**通道名**取 `FinalImageMovieRenderQueue_WorldDepth.R`；按位置取会拿到 `A` 通道。⚠️ `cv2` 读多层 EXR 只返回 RGBA，**必须用 `OpenEXR`** |
| 4 | 写 `opencv_cameras.json` | 格式见 `dataset.py:104-113`：`{"scene_name":..., "frames":[{"file_path","fx","fy","cx","cy","h","w","w2c"}]}`；`file_path` **相对 scene 目录** |
| 5 | 深度落盘 | 建议与 RGB 同目录同 basename 的 `.npy`（float32，cm 或归一化前的 m），**不要在落盘时就归一化** —— `scene_scale` 是每 sample 现算的，落盘归一化会锁死 |
| 6 | 打印诊断 | 每序列输出 `max(abs(t))`、`scene_scale`、yaw 极差、位置极差、深度 p5/p50/p95，写 `split_report.csv` |

### 7.3 已下数据的一个坑

`BEDLAM2/.../png/` 是 **10 个 10–12 GB 的 tar**，`BEDLAM2-depth/.../exr_depth/` 是 **10 个 33–41 GB 的 tar**，都不自动解包。
解包策略：**流式 `tarfile.open(..., 'r|')` 边读边写**（已验证可只取指定帧，`/tmp/_bfr2` 与 `/tmp/_bexr` 的实验即此法）。不要整体解包——345 G 的深度解完约 683 G（EXR 4.66 MB × 78165 帧），sata 虽有余量但没必要。

---

## 8. 执行顺序

1. **【阻塞】数据可行性**：拉 25 个有深度目录的 GT meta（MB 级），按 §1.2 的方法算 yaw/span 极差，确认是否有可用的多视角序列。**若全部 <30°，本实验的多视角前提不成立，须先与你讨论退路**（见 §9）。
2. 深度语义判别（§1.4 的平面性检验，1 小时）。
3. 写 `mvp/30_convert_bedlam.py` + `31_build_bedlam_split.py`，产出 20–30 序列的小样本集。
4. 写 `model/depth_bypass.py` + `model/depth_utils.py`，跑反投影往返自检。
5. 改 `data/dataset.py` / `model/mvp.py` / `model/loss.py`，先跑 **R0**（纯 RGB，不加深度）确认管线没坏，且与 `mvp.pt` 原推理结果一致。
6. 跑 **R1**，验证首步与 R0 逐位等价（§5.3）。
7. R2 / R3。
8. 汇总双榜，再决定是否投 R4 / R5。

---

## 9. 风险与退路

| 风险 | 触发条件 | 退路 |
|---|---|---|
| **视差不足（已在发生）** | 25 目录全 <30° yaw | ① 找 BEDLAM1（30/30 目录全覆盖，但记录称零视差，需复核）；② 放弃 BEDLAM 多视角，改为「DL3DV 训主任务 + BEDLAM 仅做深度监督辅助」；③ 换合成数据集（EDEN / Hypersim / TartanAir 有 GT 深度且有视差） |
| **`scene_scale` 把深度压得过小**（§4.1） | 深度归一化后 <0.1 | 转换脚本里先做「以输入相机质心为原点」的预平移，再让 `dataset.py` 的归一化照跑 |
| **域偏移伤害海思榜** | R1/R2 掉 >0.5 dB | 冻结更多层 / 混入少量 DL3DV / 只训 DPT head |
| **深度语义判错** | 平面性检验失败 | 用「反投影后 3D 点应落在同一平面」直接拟合，比通道名更可靠 |
| **concat 从头训训不动** | R4 5K 步 loss 不降 | 先砍 R4/R5，结论限定在 add 旁路并写明 |

---

## 10. 与既有记录的冲突（必须同步修正）

`../.workbuddy/memory/2026-12-08.md:18-25` 记录：

> 「`20240806_1_250_ai1101_vcam` | vcam | 250/250 有平移，**3–5 m**（相邻帧 4–5cm）」
> 「`20241211_5-10_250_rome_orbit_zoom` | orbit | 250/250 有平移，**242–423 m**」
> 「`20241213_1_250_rome_tracking` | tracking | 250/250 有平移，**169–306 m**」

**本次实测推翻第一条**：该目录 250 序列的位置极差 p50 = 5.7 **cm**、max 62.7 **cm**，yaw 极差 max 18.1°。当时把 meta 的 cm 当成了 m，**量级差 100 倍**。

orbit / tracking 两条（242–423 m、169–306 m）若同比例修正，即 **2.42–4.23 m** 与 **1.69–3.06 m** —— 那反而是**可用的**视差量级。但这两个目录**未下载、本次未实测**，【待核实】，不能据此直接排进训练池。同理也不能反过来断言它们不可用：**「哪个目录能用」的结论需要全部按 cm 重算**，不能沿用旧记录。
