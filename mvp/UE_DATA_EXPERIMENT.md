# MVP 增训实验设计（UE_3DGS 高精度人像数据 · RGB-only）

> 状态：2026-12-09 v1.1（§6.1/§6.3 补充峰哥强调的两大预处理陷阱）。**设计已定（grill-me 逐分支确认），代码未动，实验未跑**。
> 前置依赖：蓝区 H100 当前 8 卡被 FineSplat Stage-1（`1b-resume.yaml`，8 进程，已跑 4h37m）占满，**等其完成后排队**。
> 数据：`D:\dataset\训练数据\UE_3DGS`（同事 UE 渲染小批量，**本机尚未转蓝区**）。
> 官方仓：蓝区 `/data/00950754/repos/MVP` / 本机 `C:/code/MVP`，commit `a2030d4`。
> 基线权重：`~/model/mvp/mvp.pt`（HF `Gynjn/MVP`，海思 34 例主榜 25.394，见 `mvp/README.md`）。

## 速览（名称 / 配置 / 进展）

| # | 名称 | 配置 | 进展 |
|---|---|---|---|
| 设计 | 方案文档 v1.1 | 三臂 A0/A1/A2 + Cooper 角色级 hold-out + 严门槛（§1） | ✅ 已定稿 |
| 前置 | 蓝区卡位 | 8 卡被 FineSplat `1b-resume` 占用（已 4h37m+） | ⏳ 等释放 |
| 41 | 数据划分脚本 | 训练 98 / 测试 Cooper 5 / 诊断 2；角色交集 = ∅ 校验 | ⬜ 未写 |
| 42 | 数据体检脚本 | 逐 case 统计 + §6.3 深度解码校验，出 `ue_split_report.csv` | ⬜ 未写 |
| 40 | 相机转换脚本 | UE `cameras.json` → `opencv_cameras.json`，核心 `w2c_out = inv(c2w_ue)`（§6.1） | ⬜ 未写 |
| sanity | A0 本机 sanity | 转换后 UE 1 case 推理，PSNR >10 dB 证明没翻错（§6.1） | ⬜ 未跑 |
| 搬运 | 数据 rsync | 本机 `D:\dataset\...` → 蓝区 | ⬜ 未开始 |
| A0 | baseline 臂 | `mvp.pt` 原权重，不训练 | ⬜ 未跑 |
| A1 | DL3DV 对照臂 | 纯 DL3DV 续训，20K 步 / lr 5e-6 / 16 输入 / gs=4 / `freeze_prev`（§5） | ⬜ 未跑 |
| A2 | **UE 增训臂（主命题）** | 纯 UE 98 case / 17,493 帧，同 A1 配方，按 UE 榜取峰值 ckpt | ⬜ 未跑 |
| 评测 | UE 榜 | Cooper 5 case，10 输入 / gs=2 / 704²，input-view PSNR（§4.2） | ⬜ 未跑 |
| 评测 | 海思榜（门槛） | 34 例，10 输入 / gs=2 / LANCZOS，对比 25.394（§4.3） | ⬜ 未跑 |

> 状态列图例：✅ 完成 / ⏳ 等待依赖 / ⬜ 未开始 / ▶ 进行中。每完成一步同步更新本表。

## 0. 一句话目标

验证「**向训练里加入高精度人像数据，能提升 MVP 的重建效果**」，为同事是否大批量造 UE 数据提供放行依据。**不是验证深度**（深度是第二阶段叠加项，见 §8）。

---

## 1. 命题拆解与三条否决线

「提升」必须同时满足三条，任一不过即否决放量：

| # | 命题 | 判据（**预先写死，事后不改**） |
|---|---|---|
| 1 | UE 数据本身有信息量（不是「多训就有提升」） | UE 榜 A2 − A0 ≥ **+1.0 dB** |
| 2 | 增益来自 UE 数据而非额外步数 | UE 榜 A2 − A1 ≥ **+0.5 dB** |
| 3 | 不伤害原域（可落地性） | 海思 34 例 A2 − A0 ≥ **−0.3 dB** |

> 命题 2 是归因关键：只做 A0 vs A2 两臂，涨了无法排除「多训几千步」的贡献，结论不可引用。

### 失败决策树（预先约定，防止事后误读）

| 观测 | 结论 | 动作 |
|---|---|---|
| A2 ≥ A1+0.5 且海思不掉 | ✅ 人像数据有效 | 建议放量，进入第二阶段（深度叠加） |
| A2 涨但 A1 也涨（A2−A1 < 0.5） | ⚠️ 增益主要来自「多训」 | 暂缓放量，先查训练预算 |
| A2 涨但海思掉 > 0.3 | ⚠️ 域偏移过重 | 降 UE 比例 / 降 lr / 缩短步数，复跑 A2 |
| A2 ≈ A0 ≈ A1 | ❌ UE 数据无独立信息 | 暂缓放量，诊断集区分原因（§3.3） |

---

## 2. 数据实测（本机只读，2026-12-09）

### 2.1 规模与结构

| 项 | 实测 |
|---|---|
| 批次目录 | 4 个：`03560274_20261207`(11) / `D65A5780_20261207`(17) / `F4AA9A9D_20261207`(38) / `F4AA9A9D_20261208`(38) |
| case 总数 | **104**，其中 1 个（`03560274/.../Amelia`）**images 目录为空 → 可用 103** |
| 每 case 文件 | `cameras.json` + `info.json` + `images/rgb_XXX.jpg` + `depths/depth_XXX.png` |
| 帧数 | min 51 / p50 ~165 / max 360，**全部 ≥32 帧**，满足 16 输入 + 6 target 采样断言 |
| 分辨率 | **2048×2048 正方**，`fl=2048, cx=cy=1024, k1..p2=0, OPENCV` |
| 视场角 | HFOV = 2·atan(1024/2048) ≈ **53.1°**（远窄于 DL3DV 真实相机，域差异点，见 §7 风险表） |
| 总大小 | 每 case images ~40 MB + depths ~63 MB |

### 2.2 角色与场景分布（泄漏风险的主要来源）

103 个 case 只由 **9 角色 × 9 场景 = 38 个（场景,角色）组合**构成，同一角色反复出现：

- 角色：Danielle 19、Bernice 18、Bes 15、Bryan 13、Ada 11、Amelia 8（含 1 空 case）、Aoi 8、Chandra 7、**Cooper 5**
- 场景：AfricanVillagePack 34、SinmumunComplex 29、Countryside 14、AbandonedPowerPlant 11、KR_HistGovOffice 10、其余 ≤2

**随机抽 5 个做测试集，测试角色必然在训练集出现 → 测的是「背住人脸」不是「数据有信息量」。**

### 2.3 相机轨迹（决定性实测，逐帧核算）

对 `03560274/.../Ada_...Counter_Attack_01.../cameras.json` 逐帧核算（108 帧），其余 case 参数分布见 §2.4：

| 判据 | 实测 | 结论 |
|---|---|---|
| det(R) | **全部 = 1.0**（SO(3)） | 合法旋转，无镜像 |
| `w2c` 字段真实语义 | 108 条视线最小二乘交点 = **(0,0,1.5)，残差 = 0.0**；位置列 `M[:3,3]` 恰好是相机中心 | **字段名骗人，内容实际是 c2w**（与海思 `*_stage1_cameras.json` 同类陷阱，见 `mvp/10_convert_hisilicon_cameras.py:11-14`） |
| forward（col2）与主体 | dot(col2, 指向主体) ≈ **+0.999** | col2 朝物体 → **已是 OpenCV 约定** |
| down（col1） | 均值 ≈ (0, 0.994, −0.029) ≈ 世界 +Y | col1 = 图像 down |
| 人物朝向 | 反投影：图像**顶部**像素世界方向 y 分量 −0.343，**底部** +0.585；深度 bbox 头 v≈139、脚 v≈2047 | 头在 −Y、脚在 +Y ⇒ col1(+Y) 确为 down，**不需要翻轴** |
| 相机轨迹 | 半径 1.5 m 环绕主体，Y 三层 {−0.13, 0, +0.26}；elev −1.7°~+8.2° | 环绕采集，视差充足（区别于 BEDLAM vcam 的近乎零视差） |

> **结论：UE `cameras.json` 的 `w2c` 字段存的是 c2w，且已是 OpenCV 手性。转换脚本只需「转 w2c = inv(c2w)、按帧写 fx/fy/cx/cy/h/w」即可，不要重复翻轴。**
> 依据：MVP 官方 `dataset.py:120-121` 是「读 `w2c` → `np.linalg.inv` → 当 c2w 用」；官方 DL3DV 实测（蓝区 `/data/sata/.../opencv_cameras.json`）按 w2c 解释时相机朝向场景中心 mean dot 0.49（min −0.09），按 c2w 解释 min −0.798 → 官方字段是真 w2c。**所以 UE 侧必须先求逆再写入，否则被二次求逆全部翻转。**

### 2.4 采集参数分布（104 个 `info.json` 汇总）

| 参数 | 分布 | 含义 |
|---|---|---|
| `steps` | 36 / 45 / 60 / 90 / 120 | 环绕轨迹步数 |
| `azimuth_angle` | 3 / 4 / 6 / 8 / 10 | 方位角间隔 |
| `theta_down` / `theta_up` | 5–25 / 5–35 | 俯仰范围 |
| `center_offset` | 60–150 | 主体偏移 |

帧数 = 按参数组合的环绕采样总数；**同一动作同一角色不同机位重复渲染**，这是多 case 的来源。

### 2.5 深度图（本轮不用，但已实测验证可用）

- 编码：`depth_XXX.png` 为 **24bit 打包**（同事提供脚本：EXR 通道 R → 厘米→米 → clip [0,1000] m → 毫米 uint32 → R=高8位/G=中8位/B=低8位）。
- ⚠️ **字节序坑**：脚本用 `cv2.merge([r,g,b])` + `cv2.imwrite`（BGR 约定），落盘后 **文件 B 通道 = 高位字节、R 通道 = 低位字节**。用 PIL/常规 RGB 读取时解码公式为 **`depth_m = ((B<<16)|(G<<8)|R) / 1000`**。
- 实测验证（`depth_000.png`）：min 1.21 m / max 1000 m（8.8% 像素饱和为远背景），**主体（人物）像素 30% <3 m，主体深度 p5/p50/p95 = 1.24/1.45/1.67 m**，与相机半径 1.5 m 一致。✅ metric 深度可信。
- **本轮实验不用深度**（纯 RGB 增训，与 DL3DV 训练信号一致）。深度留作第二阶段叠加项。

### 2.6 画质与构图

- 人物占画面 **16.8%~20.6%**，y 跨度 7%~100%（头 ~10%、**脚贴底边**）；`16:9 居中 crop 会砍掉 29%~35% 人物像素（头脚都丢）→ 此路不通**。
- 人物完全静止，只有相机运动（用户确认），无动态模糊/姿态方差 —— 对「多视角一致重建」是理想数据。
- 渲染干净、无噪声，但光照偏暗（AbandonedPowerPlant 类场景整体曝光低）。

---

## 3. 数据集划分

### 3.1 测试集：**Cooper 全部 5 个 case 整体 hold out**（角色级零泄漏）

| case | 批次 | 场景 | 帧数 |
|---|---|---|---|
| Cooper ① | 03560274_20261207 | AbandonedPowerPlant | 270 |
| Cooper ② | D65A5780_20261207 | Sayantan | 226 |
| Cooper ③ | D65A5780_20261207 | SinmumunComplex | 120 |
| Cooper ④ | F4AA9A9D_20261208 | AfricanVillagePack | 360 |
| Cooper ⑤ | F4AA9A9D_20261208 | AfricanVillagePack | 108 |

训练集没有 Cooper 的任何 case → **测试角色训练集完全未见**，排除「背测试图」。
代价：这是**零样本人物**测试，难度最大，存在假阴性风险 → 用 §3.3 诊断集兜底。

### 3.2 训练集：**其余 98 个有效 case**（剔除 Cooper 与空 case）

- 共 **17,493 帧**；帧数 p5 51 / p50 165 / p95 360，全部 ≥32。
- 角色 8 个（Danielle / Bernice / Bes / Bryan / Ada / Amelia / Aoi / Chandra），场景 9 个全覆盖。

### 3.3 诊断集（不进主榜，仅失败归因用）

从训练角色里挑 2 个 case（建议 Danielle、Bernice 各 1，选帧数 ≥180 的），**保留在训练集里**，同时作为「同人同域」对照评一次。用途：

- A2 在 UE 榜（Cooper）不涨、但在诊断集涨 → 说明增益是域适应，零样本人物太难 → 结论写成「数据有效但需同人样本」，仍可建议放量但告知同事造数据要**覆盖目标人物**。
- 诊断集也不涨 → 数据/管线有问题，回去查 §8 转换。

### 3.4 海思 34 例（门槛榜，不划分）

现有 benchmark 全量跑，对比 25.394（`mvp/README.md` 主榜口径：10 输入视角自身 PSNR，gs=2，LANCZOS）。

---

## 4. 三臂对照设计

| 臂 | 训练数据 | 步数/lr | 目的 |
|---|---|---|---|
| **A0** | 不训（`mvp.pt` 原权重） | — | baseline |
| **A1** | **纯 DL3DV**（`data/dl3dv_train.txt`，9995 场景） | 20K / 5e-6 | 控制「多训就有提升」 |
| **A2** | **纯 UE**（98 case / 17,493 帧） | 20K / 5e-6 | 主命题：人像数据的增益 |

**主结论 = A2 − A1。** A1 是必要的归因对照：没有它，A2 涨了说不清是数据还是步数。

> 不做 DL3DV+UE 混合臂（A3）：本轮只回答「UE 数据有没有用」，混合是放量后的部署配方问题，不是本次命题。若 A2 海思掉 >0.3，按 §1 决策树用「降 UE 比例/降 lr」迭代，那才需要混合实验。

### 4.1 等价性与 sanity check

- A1/A2 都从 `mvp.pt` 暖启、只 finetune stage-3（`freeze_prev: true`），无新增参数、无形状变化 → **第 0 步自动逐位等价**，无需额外验证。
- sanity check：同一 batch 同一 seed，A2 的 RGB loss 在 UE 数据上应随步下降且无 NaN；A1 的 loss 曲线应与 DL3DV 基线一致。

### 4.2 UE 榜评测口径

- **输入 10 视角、gs=2**（与海思主榜同口径，保证可比）；从每 case 轨迹均匀抽 10 个输入视角。
- target = 留出 6 视角（`target_frame_select_type` 同训练配置），评 **input-view PSNR**（主指标）+ SSIM + LPIPS。
- 渲染 704×704 vs 原图 704×704（与主榜 704² 公平口径一致）。
- A0/A1/A2 三臂在**同一套输入视角**上评，保证成对可比。

### 4.3 海思榜评测口径

直接复用 `mvp/11_run_inference.sh`（34 例，10 视角 gs=2，LANCZOS），对比 25.394。

---

## 5. 训练配置（相对官方 stage-3 的改动）

| 项 | 官方 stage3 | 本实验 | 理由 |
|---|---|---|---|
| `num_input_frames` | 32（bucket 16~192） | **16** | DEPTH_EXPERIMENT 已核算：16 可被 gs=4 整除、batch 4 显存稳；UE case 帧数 ≥51，min_frame_dist 断言从 ≥31 放宽到 ≥15 |
| `num_target_frames` | 6 | 6 | 不变 |
| `group_size` | 4 | 4（训练）/ 2（推理 10 视角） | 同主榜口径 |
| `resize_h` | 544 | 544 → **960×544** | 官方已核算；UE 2048² 直接 `cv2.resize` 拉伸（与海思 704²→960×544 同一变形比例 1.765:1，口径对齐，§6） |
| `lr` | 5e-6 | 5e-6 | 暖启微调，不破坏 `mvp.pt` 先验 |
| `train_steps` | ∞ | **20K，每 1K 存 ckpt** | 98 个小 case，跑太多必过拟合；按 UE 榜曲线**取峰值交付**（FineSplat 教训：交付取 100K 峰值而非终点 120K） |
| `freeze_prev` | true | true | 只训 stage-3，复用 `mvp.pt` |
| `in_channels` | 12 | 12（不变） | 深度不进输入 |
| `resume_ckpt` | stage2 ckpt | **`mvp.pt` + `reset_training_state: true`** | 三臂统一暖启 |
| 新增 `data_path` | DL3DV | A1=DL3DV / A2=UE 清单 | 唯一变量 |

### 5.1 采样断言核对（UE 98 case 实测）

`dataset.py:128-134`：训练 16 输入 + 6 target、`target_has_input: false` 时要求 `min_frame_dist ≥ num_input + num_target − 1 = 21`。UE 最小帧数 51 ≥ 22 ✓；`min_frame_dist: all` 时 `frame_dist = len(frames)-1 ≥ 50` ✓。无需放宽断言。

### 5.2 kmeans 输入选择不适用

官方训练用 `input_frame_select_type: kmeans` 需 `json_path` 预计算索引（`data/dl3dv_fold_8_kmeans_input_idx.json`）。UE 没有该索引 → **改用 `uniform`**（官方 stage1 同用 uniform），或先跑一遍 kmeans 索引构建。推荐 uniform，避免新增预处理。

---

## 6. 数据转换管线（新增脚本，编排层 `C:/code/media_code/mvp/`）

> ⚠️ 命名遵循 AGENTS.md 数字编号。已有 `mvp/30~34` 被 DEPTH_EXPERIMENT 规划占用（BEDLAM 深度实验），本实验从 **40 号**起，互不冲突。

| 脚本 | 作用 | 关键坑 |
|---|---|---|
| `40_convert_ue_cameras.py` | UE `cameras.json` → MVP `opencv_cameras.json` | **核心：`w2c_out = inv(c2w_ue)`**（§2.3 已实测 UE 字段存的是 c2w，官方 `dataset.py:120` 会再 inv 一次）；逐帧写 `file_path=images/rgb_XXX.jpg`、`fx=fy=2048、cx=cy=1024、h=w=2048`；**不做任何归一化/翻轴**（`dataset.py:204-224` 无条件现算，重复做会二次缩放）；det(R)=1 与 dot(col2,主体)<0 自检 |
| `41_build_ue_splits.py` | 生成 train/val 清单 | 按 §3 划分硬编码 Cooper 名单，输出 `ue_train.txt`(98)、`ue_test_cooper.txt`(5)、`ue_diag.txt`(2)；校验训练集角色 ∩ 测试集角色 = ∅、无空 images case |
| `42_check_ue_stats.py` | 数据体检报告 | 每 case：帧数、`max(abs(t))`、`scene_scale` 预览、深度 p5/p50/p95（解码用 **§6.3** 的 BGR 字节序公式）、人物占比；写 `ue_split_report.csv` |

### 6.1 `w2c` 二次求逆陷阱（最高优先级，写代码前再读一遍）

- UE `cameras.json` 的 `w2c` 字段**实测存的是 c2w**（§2.3 视线交点残差 = 0）。证据三件套：**第 4 列 = 相机位置**（逐帧绕原点环绕转动）；**第 3 列（col2）= forward 指向主体**（dot ≈ +0.999）；**第 2 列（col1）= up/down 轴**。
- 手性（已实测，非待验证）：列向量排布 [right, down, forward] **已是 OpenCV 约定** —— 逐帧 det(R)=1；col1 = 世界 +Y = 图像 down 方向（人物头在 −Y、脚在 +Y，与深度 bbox 头 v≈139、脚 v≈2047 一致）。**不需要翻轴**。但转换脚本仍内置手性自检（det(R)=1 + col2·指向主体 > 0），防后续批次格式漂移。
- 官方 `dataset.py:120-121`：`c2ws = np.linalg.inv(frames[*]["w2c"])` —— 它假设字段里是真 w2c（官方 DL3DV 实测字段确为真 w2c，§2.3）。这是 UE 导出的陷阱：**如果转换时原样写入，会被二次求逆、全部翻转**。
- ∴ 转换必须 `np.linalg.inv(c2w_ue)` 后再写入 `w2c` 字段。若直接照抄 UE 的 `w2c` 字段，官方会再 inv 一次 → 全部翻转，PSNR 直接崩。
- 验证方式：转换后跑 1 个 case 的 A0 推理，PSNR 应与「直接用 UE 原图当 GT 的平凡上界」同量级；若低得离谱（<10 dB）就是翻错了。

### 6.2 分辨率与内参（直接拉伸，不 crop）

- `resize_h=544` → `dataset.py:69-71` 实算 resize_w=960，两次 patch 取整后仍 960×544；token 网格 60×34 ✓（`mvp.py:241-244`）。
- UE 2048×2048 → 960×544 是**横向压扁 44%**（各向异性），内参 `fx` 按 960/2048、`fy` 按 544/2048 分别缩放，`resize_and_crop` 已处理（`dataset.py:15-36`）。
- 与海思榜口径一致：海思 704²→960×544 同样变形 1.765:1。**不引入新偏差**，UE 榜与海思榜可直接比。
- letterbox 是潜在质量上限选项（umvp 实测 +3.1dB），但 MVP 侧未验证、且要多一轴预处理实验 —— 本轮不做，记入 backlog。

### 6.3 深度 24bit 字节序（BGR 落盘坑；本轮不用深度，但 42 体检与第二阶段要用）

- 同事编码脚本 `cv2.merge([r, g, b])` + `cv2.imwrite`：OpenCV 按 **BGR 约定**落盘 → **PNG 文件的 R 通道存的其实是低位字节 b、B 通道存的是高位字节 r**。
- ∴ 用 PIL（或任何按 RGB 解释读取的库）读回来，解码公式必须是 **`depth_m = ((B<<16) | (G<<8) | R) / 1000`**；若按 `(R<<16)|(G<<8)|B` 解会得到 ~7800 m 的无意义值（已实测踩过）。
- 直觉佐证：文件 B 通道只有 {0, 15} 两个值 —— 正是「高位字节」特征（深度 <16 m 时高 8 位 = 0），**不是数据损坏**。
- 已验证数值（`depth_000.png`）：1.21 m ~ 1000 m（8.8% 像素饱和为远背景天空），主体深度 p50 ≈ 1.45 m 与相机半径 1.5 m 一致。详见 §2.5。

---

## 7. 风险与退路

| 风险 | 触发条件 | 退路 |
|---|---|---|
| **域偏移伤海思榜** | A2 海思掉 >0.3 dB | 降 lr（2e-6）/ 缩步数（10K）/ 只训 DPT head；再不行上混合臂 |
| **HFOV 53° 与 DL3DV 差异** | A2 涨不动 | 这是真实域差异；若 A1 也涨不动说明步数不够，先加步数再说 |
| **过拟合 98 个小 case** | UE 榜先涨后跌、训练集 PSNR 远高于测试 | 按 UE 榜曲线取峰值 ckpt；必要时缩到 10K |
| **`w2c` 翻错** | A0 在 UE 榜 PSNR < 10 | 回 §6.1，检查 inv 方向 |
| **Cooper 零样本假阴性** | A2 不涨 | 看 §3.3 诊断集：若诊断集涨 → 结论改为「需同人数据」，仍可建议放量但要求覆盖目标人物 |
| **同事数据口径变** | 大批量数据参数（HFOV/尺寸/编码）与本批不一致 | §2 全部实测项在新批次上重跑一遍，别外推 |
| **深度语义日后要用** | 第二阶段 | 用 **§6.3** 的字节序公式，先跑 1 帧平面性检验（`1/z` vs `1/d` R²）再定径向/Z |

---

## 8. 第二阶段 backlog（本轮不做，预先记下）

1. **深度监督叠加**：UE 深度质量远优于 BEDLAM（有视差环绕轨迹 + metric 深度已验证）。复用 `mvp/DEPTH_EXPERIMENT.md` 的 A1 方案（罚 `dist`，`model/mvp.py:469`），先跑 §2.5 的平面性检验确认径向/Z 语义。前提是本轮 RGB 先证明 UE 数据有效。
2. **letterbox 预处理**：umvp 实测 +3.1dB，MVP 侧值得单开一组对照。
3. **大批量放量后的混合配方**：DL3DV+UE 比例、是否分层采样，待 A2 有效后设计。
4. **BEDLAM 深度实验（30~34 号脚本）**与本实验独立，互不阻塞。

---

## 9. 执行顺序

1. 等蓝区 FineSplat 训练完成、卡位释放（当前 8 卡占满）。
2. `41_build_ue_splits.py` → `42_check_ue_stats.py`（本机先跑，校验划分与体检）。
3. `40_convert_ue_cameras.py` 转 98+5+2 个 case → `opencv_cameras.json`。
4. 本机 A0 sanity：用转换后的 UE 数据跑 1 个 case 推理，确认 §6.1 没翻错。
5. 数据 rsync 蓝区（参考 `canada_h100/13_rsync_dataset.sh`）。
6. 蓝区跑 A1、A2（各 20K 步，每 1K 存 ckpt）。
7. 三臂 UE 榜 + 海思榜评测（§4.2 / §4.3）。
8. 按 §1 判据下结论，写 `EXPERIMENTS.md` 并汇报峰哥是否放量。

---

## 10. 与既有文档的关系

- `mvp/DEPTH_EXPERIMENT.md`（BEDLAM 深度半监督）：**独立并行任务**，脚本编号段不同（30~34 vs 40~42），数据不同（BEDLAM vcam 零视差 vs UE 环绕视差）。UE 深度质量若经 §2.5 复核通过，**优先级高于 BEDLAM**，第二阶段建议用 UE 替代 BEDLAM 做深度实验。
- `mvp/README.md`：海思主榜 25.394 口径、gs 敏感性、LANCZOS 提升，本实验全部继承。
- FineSplat Stage-1 教训：交付取峰值 ckpt、sha256 全量校验、报告判 `status` 字段 —— 本实验 ckpt 管理同样遵守。
