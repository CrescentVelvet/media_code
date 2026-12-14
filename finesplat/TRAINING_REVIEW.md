# FineSplat 训练复现评审 — 数据 / 结构 / 耗时 / 增训路线

> 写给：领导汇报 + 自己备忘。生成日期 2026-12-01。
> 数字来源标注约定：**[yaml]** = 官方仓 `886513c` 配置文件原文（WSL `~/repos/FineSplat`，与 GitHub tarball 逐文件 md5 一致）；**[A.x]** = 论文附录；**[实测]** = 本机 3090 / EXPERIMENTS.md；**【待核实】** = 未钉死，汇报前需补。
> 代码落点见 `NOTES.md` §2/§7，本文不重复。

> **2026-12-01 最终执行目标**：打通几何重建 Stage-1 从零到一的训练能力，为日后换
> backbone与增训准备；Stage-2无法落端侧，因此只用Stage-1。DL3DV数据和训练配置与官方
> 逐项对齐，编写脚本、确认一致、冒烟测速估时后正式训练，完成后同协议对比效果。
> 希望几天完成，不能以短续训替代从零重训。最新公开源码核验发现 MVP 入口不接受列表 batch、缺 mvp_offset、
> 2Xplat 高斯头368维与FineSplat92维不一致。见 [Stage-1 审计与执行关卡](STAGE1_REPRO_AUDIT.md)。
> 本文旧 S1–S7 中的 Stage-2 命令与收敛判据不再作为执行计划；以审计文档的执行顺序为准。
> 2915是三卷子集（官方清单10350），不是全量。发布衔接点路径210K步，跑满配置245K步；
> 唯一已授权的训练配方例外是因OOM可放弃24v和/或32v桶，保留桶和其它配置仍按官方；
> 裁桶差异须单列，不据此自行缩减数据或训练步数。

## 0. 结论摘要（先给判断）

1. **数据**：官方全程只用 **DL3DV-ALL-480P**（我们手上 2915 个可用场景 × 累计 101.5 万帧，`du` ≈212 GiB）。训练监督是**纯 RGB**——没有 depth、没有 mask、没有 3D GT；相机位姿/内参是数据集自带的 COLMAP 级 GT（经 `23_prepare_dl3dv.py` 对拍转换，与官方处理包逐字段 <1e-9）。盘上目录树、json 字段与三条换算契约见 **§1.6**。
2. **结构**：三段合成一个网络——DA3-Giant（位姿/内参）+ MVP 式外观骨干（Stage 1，4×4 patch → 4 子像素高斯）+ PTv3 误差反馈精修（Stage 2，13.2M）。与 2Xplat/MVP 的区别见 §3.3，一句话：**Stage 1 是「MVP 骨架 + 2Xplat 的 DA3 几何专家 + 更细的 patch 头」，Stage 2 是 FineSplat 全新引入的**。
3. **耗时**：论文 A.2 给了卡数×步数（120K+120K[用85K]+5K+20K+10K），**不给墙钟**。我们只覆盖最后两段（本仓），前两段跨仓未编排。墙钟必须用 H100 smoke 实测 s/step 折算，本文给公式和锚点，不给编造数。
4. **「放弃 Stage-2、只增训 Stage 1」（端侧目标）——可行，建议把"弃"改成"降档"**（§5.0）：端侧推理先关 Stage-2（桌面口径它只值 0.33 dB，但人像域 Δ 未测，UE 增训时顺手裁决，中间档 1 步不必重训）；训练起点**不对应官方四阶段中任何一个**，而是「1-b′ 续训」——从官方合成产物 `train/stage1_224res.pt` 热启动、冻结 DA3、走现成 `render0` 纯 Stage-1 监督出口（§5.1）。落地缺口 = `PHASE=s1_adapt` 配置分支 + UE 渲染导出脚本（§7）。
5. **执行顺序（2026-12-01 定，§6）**：两步走——**第一步 DL3DV 复现**（七道闸门 S1→S7：环境 → 数据 → 配置逐键 diff → smoke → 300 步测速 → 2K 步收敛体检 → 20K+10K 全量），产出《DL3DV 复现报告》+ **实测全量墙钟**；GATE 过才进**第二步 UE 增训**（数据侧已就绪）。本仓"完美复现"的可达上限是后两段重训、前三段跨仓行为对拍（全链 275K 步 = 本仓 30K 的 9 倍）。**⚠️ 2026-12-01 纠偏（以此为准）**：重训目标改为 **Stage-1 链（1-a→1-b→1-c，≈245K 步·8 卡）对拍官方 `stage1_224res.pt`**，Stage-2 / e2e 不使用、不投入——见 §2.1 纠偏条。

---

## 1. 训练数据详解

### 1.1 官方口径：DL3DV-ALL-480P 一个数据集打天下

- 论文 A.1 Setup：**只用 DL3DV 训练，零 dataset-specific 微调**，同一权重直接测 DL3DV / RE10K / ScanNet++ / Mip-NeRF 360。这是它泛化主张的核心，也是我们增训决策的参照系（增训 = 主动放弃"零微调"卖点，换人物域质量）。
- 场景数：论文**未给**【官方总数待核实，可查 HF 官方处理包目录数】。**全量转换完成后的数字链已钉死（2026-12-01）**：下载 zip 3037 → 转换失败 83（全部为官方 10350 清单之外的空壳/坏 zip：0 张 png 或只有 `transforms.json`；size 与 `_manifest.json` 逐条一致 = 上游 HF 原样如此，**非下载截断**）→ 成功 2954 → **剔除 38 个官方 test 集场景**（38/38 命中 `test_scenes.txt`，混进训练列表会污染评测可比性）→ 剔除 1 个 19 帧场景 `186b5645…` → **最终 2915 场景**。要点：**2916 个 train∩zip 无一失败**（83+38 = 121 = 3037−2916，失败全在清单外）。体量 du ≈ **212G**（非 320G，因失败与部分场景 PNG 少）。官方处理包 fixture 场景（`e883bd3e…`）为 **384 帧**；实测 2915 场景最短 70 帧 / p50 ≈ 343 / 最长 450。
- 体量：单场景 ≈70~110 MB（images_8 PNG + json + 目录块），**2915 场景实测 `du` = 212 GiB、按场景字节求和 220.6 GB（205.4 GiB），平均 75.7 MB/场景**（早期按 110 MB 估的 320 GB 高估约二分之一）。落 `/data/sata/00950754/dl3dv/dl3dv_480_fs/`。
- **帧数分布（清单内 2915 场景实测）**：min **70** / p50 **343** / p90 **403** / max **450**，累计 **1,015,380** 帧。注意 `train/` 目录有 2954 个子目录，其中最小 19 帧的 `186b5645…` 已被剔出清单——**"最短 70 帧"只对清单内成立**，盘上全目录最小仍是 19。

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

**不是固定喂 N 张图**——每步喂多少由桶配置决定。重训的 Stage-1 链三段 yaml 是**两套桶**（`num_views` 都是 `[6,12,24,32]`，只有 target/batch 不同 **[yaml]**）：

```yaml
training:                          # 1-a/1-b：MVP 仓 app_backbone_{pretrain,finetune}.yaml:63-69
  num_views:          [6, 12, 24, 32]   # context 视角数
  target_views:       [6,  6,  8,  4]   # target 视角数
  batch_size_per_gpu: [32, 16, 8,  8]   # 每桶的 batch/GPU
  res_dict:           [[224,224]] × 4   # 四桶统一 224²，桶不改分辨率

training:                          # 1-c：2Xplat 仓 stage1/stage1.yaml:59-61（与 stage2.yaml:45-47 同口径）
  num_views:          [6, 12, 24, 32]
  target_views:       [6,  6,  6,  1]
  batch_size_per_gpu: [4,  2,  1,  1]
```

**抽样机制**：`BatchedSampler.__iter__` 每次 yield 前先 `rng.integers(pool_size)` 逐维抽特征（`batched_sampler.py:114`），视角数就是其中一个特征维——即**每个 batch 独立等概率抽一个桶**，不是按固定比例轮转、也不是「先 6v 后 24v」的课程式切换。桶只改变这一步的 context/target 数与 batch size，表示、分辨率、loss 全不变。

| 桶 | context | target | 每样本图数 | batch/GPU | 8 卡每步图数 | 帧窗口 min_dist–max_dist |
|---|---|---|---|---|---|---|
| 6v | 6 | 6 | 12 | 32 | 256×12 = **3072** | 30–50 |
| 12v | 12 | 6 | 18 | 16 | 128×18 = 2304 | 50–100 |
| 24v | 24 | 8 | 32 | 8 | 64×32 = 2048 | 100–150 |
| ~~32v~~ | 32 | 4 | 36 | 8 | 64×36 = 2304 | 150–200 |

- **处理分辨率**：一律 resize 到 **224×224**（`square_crop: true`，`resize_h/w: 224` **[yaml]**）。480×270 是存储分辨率，不是计算分辨率；四桶 `res_dict` 完全相同，桶扩容不涨价分辨率。
- 一次 step 的全局图数 = batch/GPU × 卡数 × (context+target)，**1-a/1-b 随桶在 2048–3072 张之间跳**（1-c 按 [4,2,1,1]×8 卡为 240–384 张）。写死「每步 N 张」是错的，估显存按最重的 6v 桶留余量。
- 序列选择：context 在窗口内 `uniform` 等间隔取，target `random`；Stage-1 三段 `target_has_input: true` **[yaml]**（target 可与 input 重叠，context 也渲染受监督）；`reverse_input_prob: 0.5` 随机反序输入。
- 帧数门槛：`min_dist = min(dist_lo, n_frames-1)` 必须 ≥ `max(nv,tv)−1`（`target_has_input: true` 分支；stage2 的不重叠分支才是 nv+tv−1，`dynamic_dataset.py:112-117`）。32 帧自有场景在 1-a/1-b 下恰能进 32v 桶（max(32,4)−1 = 31 ≤ 31）——只是该桶已放弃，用不到。
- **32v 桶放弃（2026-12-01 定）**：**H100（80GB）上 OOM【实测】**；官方全程 NVIDIA **B200（单卡 192GB 显存）[A.2]**，硬件余量不在一个量级。重训与增训统一按 **[6,12,24]** 三桶，`build_train_config.py` 自动裁桶，不手改 yaml。这是对「复现逐键一致」的**唯一硬件豁免**——桶只是采样旋钮，不与架构/权重形状绑定，[6,12,24] 下产物仍与官方逐 tensor 可比。原「保四桶、剔场景」决策随之作废：DL3DV 保全 2915 场景口径不变，短场景由裁桶逻辑自然处理。

### 1.4 官方处理包细节与对拍链

- HF 包：`HwasikJeong/FineSplat_Datasets`（作者处理好的四数据集训练/评测格式）。我们的 `23_prepare_dl3dv.py` 用它做 **fixture 全量对拍**：帧序 == transforms.json 原序（已验）、键序一致、4×4 嵌套 list、数值 atol 旋转/平移 1e-9、内参 1e-6。`--verify` 可随时重跑。
- 为什么要自己转而不下处理包：迪拜机房拉 212 GiB 处理包不如本地 3037 个原始 zip（已下）转一遍（stdlib+numpy，16 并发，断点续跑）。**转换正确性由对拍背书，两条路径等价**。

### 1.5 换其它数据集怎么办（通用适配手册）

训练数据契约极小：**（PNG 原图, w2c, 磁盘分辨率内参）+ 每场景一个 json**。换数据集 = 过五道检查，每道都有踩坑记录：

1. **位姿约定**：必须是 **OpenCV w2c**（+z 朝前）。判据一行：`dot(R[:,2], C/|C|) < 0`（相机在物体外侧）。COLMAP 导出是 w2c/OpenCV 可直接用；Blender/UE/端侧管线多为 OpenGL c2w，需右乘 `diag(1,-1,-1)` 翻轴再求逆（端侧 180° 坑 → NOTES 坑 11）。NeRF 式 transforms.json（c2w/OpenGL）用 DL3DV 同款 `inv(A4 @ T @ C)`，**但 A4 以该数据集 `applied_transform` 字段为准，逐数据集枚举验证**，不能照抄。
   ⚠️ **两类变换对训练的影响完全不同，别混为一谈**（`24_audit_dl3dv_pose.py` 实测，2026-12-03）：
   - **世界侧变换（左乘 A4）**：被 `_normalize_poses_to_input_frame` **消去**（真实场景实测平移差 1.2e-07、旋转差 1.2e-07，float32 噪声级）。写错不报错、也不影响渲染——它的作用只是把世界系摆到 y-up 等习惯姿势。
   - **相机侧变换（右乘 `C = diag(1,-1,-1)`）**：改的是**逐相机轴定义**，归一化**不吸收**。相机中心逐位不变，但 `w2c_bad = C @ w2c_ok` ⇒ 同一像素的世界射线方向整体反（实测**中心像素恒 180.000°**、四角 143.44°），正确系下 z>0 的前景点全变 z<0（落到相机背后）→ 渲染拿不到有效内容，**只表现为 loss 能降但图像模糊/重影，不报错、不 NaN**。相对旋转变为 `C·R_rel·C`（实测残差 0.00e+00），**不是"不变"**。
   判据怎么选：**别只看 `dot(R[:,2], C/|C|)`**——纯前进式拍摄（DL3DV 很常见）这个量会趋近 0，判别力弱。可靠做法是拿原始 poses 与（官方处理包或自建 fixture 的）产物做**逐位对拍**，同时给出 `inv(A4@T@C)` 和 `inv(A4@T)` 两个候选，看哪个误差为 0；`24_audit_dl3dv_pose.py` 的 P1/P2/P3 就是这套。

2. **内参与图配套**：fx/fy/cx/cy 必须对应 `w/h` 声明的那个分辨率；存 1080p 就写 1080p 内参。数据集若提供多档缩放图（images_2/4/8），选哪档都行，内参跟着除。**先去畸变**（DL3DV 官方没做，是他们口径；我们自有针孔采集不用管；手机/运动相机必须离线 undistort 后再导内参）。
3. **帧数与基线**：序列帧数要撑得起目标桶（6v 桶最低要能摆下 min_dist 窗口；Stage-1 门槛 = `max(nv,tv)−1`，32v 桶已放弃见 §1.3）。相机轨迹要有足够基线——`_FRAME_DIST` 的 min_dist 下限（6v 要 ≥30 帧跨度）意味着**三脚架小转盘式采集可能凑不出合法窗口**。
4. **单位尺度无关**：数据集侧会做 `_normalize_poses_to_input_frame`（平移到均值相机系 → 转平均朝向 → 除 max|t|，`dataset_utils.py:163`，与推理侧 `_shared_scene_normalization` 已 200 组对拍差 0），米制/任意单位都行，**只要同场景内一致**。
5. **内容域**：论文全部是纹理丰富的室内外视频。人物特写（纹理少、对称、弱基线）是训练分布外，增训正是为此——但【推测】无文档依据，需自有评测说话。

自有数据通路已建好：`19_convert_train_data.py`（DA3 批次 npz extrinsics 即 w2c → 同契约，内参按 1440/378 还原回原图分辨率，55 场景全过）。新数据集照 §1.2 的 schema 写个转换器 + `--verify` 式 fixture 对拍即可，训练侧零改动。

### 1.6 处理后的落盘结构（一棵新树 + 一份清单，训练侧零改动直读）

原始 zip 与产物**并列不嵌套**，`23_prepare_dl3dv.py` 只往产物树写，原始 zip 原封不动：

```
/data/sata/00950754/dl3dv/
├─ DL3DV-ALL-480P/                    原始 zip，11 个分卷子目录（1K/ 4K/ 8K/ … 11K/），共 10581 个文件
│  └─ _manifest.json                  只记 size，无 sha256（故失败判据靠"图数 vs json 声明"）
└─ dl3dv_480_fs/                      ← 训练只读这里（DL3DV_FS_ROOT）
   ├─ train_scenes.txt                 2915 行，一行一个 scene_id（训练清单，唯一入口）
   ├─ train_scenes_all2954.txt.bak     剔除 test/短场景前的备份（2954 行）
   └─ train/
      └─ 0017e82dcc5d3d81/             一个 scene_id 一个目录，共 2954 个
         ├─ opencv_cameras.json        该场景全部帧的位姿+内参（358 帧）
         └─ images_8/
            ├─ frame_00001.png         480×270，原 zip 内字节直拷
            └─ … frame_00358.png
```

- **为什么并列**：480P / 960P 两套 zip 的文件名完全相同，下载器读 `_manifest.json` 里每条的 `repo` 字段决定落到哪个树；跨分辨率混放在同一目录会直接拒跑。
- **目录数 ≠ 清单数**：`train/` 下 2954 个目录，但清单只有 2915 行。差额 39 = 38 个官方 test 场景 + 1 个 19 帧短场景（`186b5645…`，撑不起 24/32v 桶）。**训练只读 `train_scenes.txt`**，多余目录留在盘上不参与训练。
- **训练侧零改动**：`DL3DV_FS_ROOT` + `train_scenes.txt` 就是全部接口。`build_train_config.py` 读清单生成 scene_list，`dynamic_dataset.py` 按 `scene_id/opencv_cameras.json` + `images_8/frame_XXXXX.png` 取帧——**与官方处理包同构，所以能逐字段对拍**。

单场景 json 实测样例（`0017e82dcc5d3d81`，358 帧）：

```jsonc
{
  "scene_name": "0017e82dcc5d3d81…",
  "frames": [{
    "file_path": "images_8/frame_00001.png",   // 相对场景目录
    "w2c": [[…], […], […], [0, 0, 0, 1]],      // 4×4 嵌套 list，OpenCV w2c
    "h": 270, "w": 480,                        // 内参基准 = 磁盘原图分辨率
    "fx": 245.765759, "fy": 245.430093,
    "cx": 240.0,    "cy": 135.0
  }, …]
}
```

三条换算契约（写死在 `23_prepare_dl3dv.py`，改一条就要重跑全量）：

| 项 | 契约 | 验证方式 |
|---|---|---|
| 键序 | `scene_name → frames[] → file_path → w2c → h → w → fx → fy → cx → cy` | 与官方处理包 fixture 逐字段对拍，数值 atol **1e-9**（旋转/平移）、**1e-6**（内参） |
| 位姿 | `w2c = inv(A4 @ transform_matrix @ C)`，`A4` = 该 zip `transforms.json` 顶层 `applied_transform` 扩 4×4，`C = diag(1,-1,-1,1)` | 6 帧 × 全组合枚举，唯一旋转+平移误差同时为 0 的解 |
| 内参 | 全 **÷8**（3840×2160 → 480×270）；`k1..p2` **直接丢弃**，不做去畸变 | fixture 内参比对 1e-6；官方处理包本身就没去畸变，照抄 |

共享目录里两个易混点：**`train_scenes.txt` 每行是一个 scene_id 而不是路径**（拼成 `train/<id>/` 才是目录）；**PNG 是 zip 内原字节**（不做重编码），所以体积和官方件一致、md5 可对。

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

公共超参（各段一致 **[yaml]**）：AdamW β=(0.9, 0.95)、wd 0.05（1D 参数零衰减）、grad_clip 1.0、bf16 AMP、seed：train=1 / data=777。数据量：官方五段**全部只用 DL3DV**（切分即评测 `train_scenes.txt`，场景数论文未给；我们交集口径 2915 场景、累计 101.5 万帧、`du` 212 GiB）。

损失按段拆分（yaml 原文核实 2026-12-01）：

| 段 | 损失（原文权重） | 监督出口 |
|---|---|---|
| 1-a | `1.0·L2 + 0.2·VGG19-perceptual + 0·LPIPS` **[yaml: app_backbone_pretrain:85-87]** | pixel-aligned 渲染（仅 target 视角） |
| 1-b | 同上 **[yaml: app_backbone_finetune:89-91]** | 4 子像素高斯渲染 |
| 1-c | 上式 **+ camera loss**：`trans 10 / rot 0.1 / intrinsics 0.5` **[yaml: stage1/stage1.yaml:84-86]**——全链**唯一**带位姿监督的段 | `target_has_input: true`（context 也渲染受监督） |
| 2 | `mse + 0.2·perceptual`，**每步渲染都监督、按步数平均**（式 15，`train_finesplat.py:425-465` 主循环手算，`LossComputer` 训练链根本不构建） | step0（Stage-1 输出）+ step1..4 全部 |
| 3 | 同段 2（`end_to_end.yaml:74-75` 权重相同） | 同上 |

感知损失是 MatConvNet VGG19 `.mat`（预处理 `[0,1]×255 − [123.68,116.779,103.939]`，**不是** torchvision 那套；`.mat` 路径以 cwd 为基准 → 训练必须 cd 仓根）。

### 2.1 五段子阶段 × 我们的两条路线（重训 / 增训对位表）

> 「重训」= 跑通训练流程、复现官方效果（R0 里程碑）；「增训」= UE 人像域适应（G 系列臂）。逐行给数据量、lr、损失、步数、耗时——耗时的记法：**[预算]** = 论文 A.2 卡数×步数原文；**[待测]** = 墙钟需 H100 smoke 回填，折算公式见 §4。

> **⚠️ 2026-12-01 纠偏（峰哥定，优先级最高）**：**重训目标从 Stage-2 改为 Stage-1（MVP 链：1-a pretrain → 1-b finetune → 1-c joint）**——后续使用只涉及 Stage-1（推理 = DA3 位姿 → Stage-1 单次前向出高斯），**不使用 Stage-2**，e2e 随之搁置。目的 = 自训 Stage-1 与官方 `stage1_224res.pt` 同口径对拍一致。下表及 §5.3 / §5.4 / §6 中「R0 = Stage-2 重训」「Stage-2 ≈10h 预估」「G2 臂」等旧口径**全部以本条为准作废**；G2（Stage-2 域适应）臂冻结。PPT 侧已加第 12 页纠偏页。

| 阶段 | 官方做法 | 我们**重训**？ | 我们**增训**？ | 增训/重训时的参数（数据量 / lr / 损失 / 步数 / 耗时） |
|---|---|---|---|---|
| 1-a pretrain | DL3DV 全量，120K @8×B200 [预算] | ✅ **重训链首段（R0 链）**【2026-12-01 纠偏】 | ❌ 不碰（表示形态不同：pixel-aligned/SH0） | — |
| 1-b finetune | DL3DV 全量，120K@8 [预算]（发布取 85K） | ✅ **重训链内段**（同左纠偏） | ⭕ **间接对位**：增训 G1 是其「域适应续训版」（1-b′），起点不是重跑本段 | UE 30–50 身份（≈15–25 GB【估】）+ DL3DV 混采 3:1 / **2e-5～5e-5 cosine**（取 1-b 2e-4 与 1-c 2e-5 之间，防遗忘） / `mse+0.2·perceptual`（render0 出口，无 camera loss） / 5K 冒烟→20K / 3090 锚点外推**天级以内 [待测]** |
| 1-c joint | 2Xplat 仓，5K@8 [预算]，唯一 camera loss | ✅ **重训链内收尾段**（编排待补，跨 2Xplat 仓） | ⚠️ 条件触发（G1b）：仅当 G1 后证明 DA3 位姿是瓶颈 | 同上 + camera loss（trans 10/rot 0.1/intr 0.5）/ 5K / 需放开 DA3 1155M，显存升一档 |
| 2 Stage-2 精修 | DL3DV 全量，20K **@4×B200** [预算]，Stage-1 冻结 | ❌ **不重训（2026-12-01 纠偏：后续不使用 Stage-2；本仓 `PHASE=stage2` 编排保留但不跑）** | ⏸ 后置（G2 臂）：仅当 G0 显示人像域 Δ>1 dB；**纠偏后 G2 随 Stage-2 冻结** | 重训：DL3DV 2915 场景 / 1e-4 wsd(decay 0.2, warmup 200) / mse+0.2·perceptual 每步监督 / 20K / 4 卡 ——（**原 ≈10h 预估随纠偏作废**，无挂载点；3090 单卡 0.65 s/step 锚点仅留档） |
| 3 end-to-end | DL3DV 全量，10K @8×B200 [预算] | ❌ **搁置（2026-12-01 纠偏：含 Stage-2 全放开，后续不使用）** | ❌ 端侧目标下暂不增训（1407M 全放开、22.5 GB ckpt/次，迭代太贵） | 试跑：同数据 / 2e-5 cosine / 损失同段 2 / 1K–2K 步即止 / 8 卡 bs4×8 **[随纠偏搁置]**（e2e 3090 130 s/step 上限参考） |

三条一句话结论（PPT 直接用）：

1. **重训 = Stage-1 链（1-a 120K + 1-b 120K 发布取 85K + 1-c 5K ≈ 245K 步·8 卡）对拍官方 `stage1_224res.pt`【2026-12-01 纠偏】**——本仓 stage2/e2e 编排保留但不跑（后续不使用 Stage-2）。
2. **增训 = 1-b′ 续训（阶段 1-b 的域适应语义，起点 `train/stage1_224res.pt`）**，冻结 DA3 只调外观骨干+头 ≈252M，20K 步量级、天级墙钟——这就是「先跑通、后增训」里增训的全部含义。
3. **数据量全线统一为 DL3DV-480P 2915 场景（≈212 GB 实测）**；增训才引入 UE 人像（30–50 身份、每身份 ≥50 帧、按 [6,12,24] 桶），且必须混采防遗忘。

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

### 3.2b 五段 ↔ 三仓归属，以及结构键的继承关系（逐键核对 commit 886513c）

| 子阶段 | yaml | 归属仓 · `class_name` | 这一段在干什么 |
|---|---|---|---|
| 1-a | `app_backbone_pretrain.yaml` | MVP · `model.mvp.MVPModel` | 打外观与高斯头底子，纯 RGB |
| 1-b | `app_backbone_finetune.yaml` | MVP · `model.mvp_offset.MVPModel` | 加 offset 头、放开 SH1 |
| 1-c | `train/stage1/stage1.yaml` | **2Xplat** · `src.model.model.TwoExpertModel` | 接几何分支，全链唯一 camera loss |
| 2 | `stage2.yaml` | **FineSplat** · `src.model.stage1.Stage1Model` | 时序精修 ← 本仓唯一新写的网络 |
| 3 | `finesplat/end_to_end.yaml` | **FineSplat** · 同 Stage1Model + stage2 | 全放开联合，只验链路 |

**关键事实：`model` 段的结构键五份 yaml 逐键相同**——`dim1 256 / dim2 512 / dim3 1024`、`head_dim 64`、
`inter_multi 4`、`qk_norm true`、`num_register_tokens 4`、`stage1_nlayer 2 / stage2_nlayer 4 /
stage3_nlayer 8`、`group_size 2`、`patch_size 4`、`in_channels 12`。所以「FineSplat 换了骨干」这个
说法是错的：**骨干完全继承，本仓真正新增的只有 Stage-2 那套网络**。差异只在四处：

| 键 | 1-a | 1-b / 1-c / 2 / 3 |
|---|---|---|
| `class_name` | `model.mvp.MVPModel` | 各仓自己的（1-b `mvp_offset`、1-c 2Xplat `TwoExpertModel`、2/3 本仓 `Stage1Model`） |
| `sh_degree` | 0 | 1 |
| `scale_bias` | −6.9 | −5.5137（= −6.9 + ln4，4 高斯/patch 的面积补偿） |
| `opacity_bias` | −2.0 | 4.0 |
| `gaussians_per_patch` | **无此键**（`getattr` 兜底 `patch_size**2 = 16`，4×4 满格） | 4（4×4 块内 2×2 子网格，`gaussian_stride = 2 px`） |

结构细节（三仓通用）：

- **dim**：三档宽度 256 → 512 → 1024，`head_dim 64` 与 dim 解耦 → 头数 dim/64 = 4/8/16；`inter_multi 4`
  即 FFN 隐层 4×dim；`qk_norm true` 是 QK 上的 `RMSNorm(head_dim)`；LayerNorm eps 1e-5、**全程无 bias**。
- **Block**：`TransformerBlock` 是 pre-norm——`x = x + attn(ln1(x))`、`x = x + mlp(ln2(x))`。
  三层合计 `2 + 4 + 8 = 14` 个 Block。
- **patch**：`patch_size 4` → 224/4 = 56 → 每视角 56² = 3,136 个 patch token；每 token 出
  `gaussians_per_patch` 个高斯，1-b 起为 4 → 每视角 12,544 高斯、6v 共 75,264。
- **tokenize**：`Rearrange("b v c (hh ph) (ww pw) -> b (v hh ww) (ph pw c)", ph=pw=4)`
  → `Linear(in_channels * patch_size**2 = 12×16 = 192 → dim, bias=False)` → `LayerNorm(dim, bias=False)`；
  再给每个视角前置 `num_register_tokens = 4` 个 register token。
- **self-attn 三种范围**：stage1 逐帧 `F.scaled_dot_product_attention`（只做帧内，不跨视角）；
  stage2 分组 `G=2` 的 `PropeDotProductAttention`（PRoPE = 相机投影 + RoPE，注入 `w2c` / `Ks`）；
  stage3 全视角拼一起做全局 PRoPE。stage2/3 内部**奇偶交替**：偶层 `prope=False`（视角内）、
  奇层 `prope=True`（跨视角），所以 4 层 = 2+2、8 层 = 4+4。
- **分辨率链**：56² →(merge `Conv2d(k=2,s=2,groups=dim)`)→ 28²×512 → 14²×1024 →
  DPT 融 `[256,512,1024]` 三层回 56²×1024 → `LayerNorm(1024) → Linear(1024 → 4×23)`。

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
   - 3090 单卡、6v 桶 bs1、纯 MSE、Stage-2-only：**0.65 s/step [实测]**（≈3.6 h 跑完 20K 步单卡等效；官方 bs 更大、每步成本升，卡数 4 摊薄，量级仍是**天级以内**）；
   - 3090 单卡、e2e + grad_ckpt：**123–134 s/step、显存顶满 24242/24576 MiB [实测]**（3090 跑不了正式 e2e，只作上限参考）；
   - H100 8 卡正式口径（6v bs4）：**未测**。`./17_finesplat_train.sh smoke`（2 卡/1h/500 步）就是为拿这个数设计的——跑完把 `~X s/step` 填进本表再报领导。
3. **量级参考**（区间估算，非承诺）【部分更新 2026-12-01】：H100 bf16 dense 算力约为 B200 的 45%，但这类注意力+光栅化混合负载不吃满 FLOPS，按 50–70% 效率折。早期外推 Stage-2 20K 步 @4 卡 ≈ 2–4 天——**峰哥 2026-12-01 重新预估重训 Stage-2 总耗时 ≈10h**（曾写进评审 PPT P2/P14/P15，标【预估·待 S5 smoke 复核】；**同日晚间纠偏：Stage-2 不重训，该预估随之作废，Stage-1 链 245K·8 卡耗时待估**）；e2e 10K 步 @8 卡随纠偏搁置。smoke 实测前对外只报"预算表 + 折算方法"。
4. **数据准备耗时**（常被漏报）：2915 场景转换 16 并发 ≈ 登录节点 tmux 一晚上（zip IO bound，已断点续跑设计）；权重下载 `stage1+stage2+.mat` ≈ 6.7 GB，迪拜直连分钟级。

---

## 5. 增训路线：只动 Stage 1，放弃 Stage 2 行不行？（端侧版）

> 2026-12-01 补充：模型目标落**手机端侧**，总路线定为「先跑通训练流程复现官方 → UE 渲染人像数据增训 → 优化人像重建」。本节按此重写。

### 5.0 端侧视角下 Stage-2 的去留：「弃」改「降档」

**结论：端侧推理先关 Stage-2；训练路线保留它作后备臂；最终裁决数据在 UE 增训阶段免费产出。**

| 维度 | 桌面实测（3090） | 端侧推断 |
|---|---|---|
| 运行形态 | 4 步迭代 ≈ 4 次独立光栅化 + PTv3 点云 gather（每步一次序列化重排） | 手机 GPU 带宽紧、kernel launch 贵，**这类迭代式小算子的相对开销远大于桌面**；关掉后 = 纯一次前向 + 一次光栅化 |
| 质量贡献 | 6v 留出仅 **+0.33 dB**（27.8 vs 27.5 级），耗时几乎相同（19.4 vs 20.1 s **[实测]**） | 但这是 DL3DV 分布的数；人物高频细节（鼻翼/发丝）才是 Stage-2 的设计目标，**人像域 Δ 未知** |
| 中间档 | `STAGE2_STEPS=1/2` 是官方代码支持的消融点（改 `stage2.num_steps` 嵌套键即可，**不需重训**） | 若人像域 Δ 显著（>1 dB），端侧优先试 1 步档而非全关 |

**裁决实验**（列入 §5.3 G0/G1 臂）：同一批 UE 人像渲染数据跑 `13_case_quad.sh` 式 s1/s2 对照（含 1 步档），拿到人像域的真实 Δ 再定端侧最终口径。训练侧则无论端侧留不留，**增训先只做 Stage-1**（理由见下），Stage-2 域适应是后置可选项。

增训期不碰 Stage-2 的额外红利：避开 e2e 的 22.5 GB ckpt / 1407M 可训参数 / grad_checkpoint，迭代 ckpt 只有 161 MB 级；且官方依赖方向本来就是「Stage-1 定稿 → 才训 Stage-2」，若反过来先域适应 Stage-2，Stage-1 特征分布一变，现成 Stage-2 权重即作废。

### 5.1 「只增训 Stage 1」= 四个官方阶段里的哪一个？

**都不是——是「1-b′ 续训」：起点用官方合成产物 `train/stage1_224res.pt`，做 1-b（patch-aligned finetune）语义的域适应版。** 依据：

- 1-a 是 pixel-aligned/SH0/`scale_bias=-6.9` 的另一种表示，回不去也不该回去；1-b、1-c 的产物最终都合成进 `train/stage1_224res.pt`（DA3-Giant + 外观骨干 + 高斯头，6.15 GB）——这是唯一公开可得的 Stage-1 完整态。在它上面续训 = 同表示、同 scale_bias 的 finetune，**lr 取 1-b 与 1-c 之间档（1-b 2e-4 / 1-c 2e-5；域适应小数据建议 2e-5～5e-5 + cosine，防遗忘）**。
- 1-c（2Xplat 联合、唯一有 camera loss）只在**瓶颈被证明是 DA3 位姿域偏移**时才需要碰：UE 人像弱基线、左右对称脸确实可能让 DA3 位姿预测出界。设计成条件触发臂 G1b（见 §5.3），届时再决定 clone 2Xplat 仓或在本仓配置上砍变体。
- **本仓落地缺口**（工作量在编排不在算法）：`build_train_config.py` 加 `PHASE=s1_adapt` 分支——底座 = `09_make_stage1_ckpt.py` 剥离版（或直接用 `train/stage1_224res.pt` 配 e2e 式加载）、冻结 `model.pose_regressor.*`、`stage2.num_steps` 走零初始化头 + **`render0` 直接监督**（`train_finesplat.py:442` 注释原文 "Stage 1's own prediction (step 0) is supervised directly, targets only"——这条现成路径就是纯 Stage-1 监督出口，不需要新 loss）。

要认的账（汇报时主动说）：

- Stage-2 的设计初衷就是补"前馈一枪打不准"的细结构残差（论文卖点），人物域最难的恰是鼻翼/发丝/唇线——桌面口径 0.33 dB **不能外推为人像域也无用**，所以才设裁决实验（§5.0）。
- 若最终端侧关掉 Stage-2，评测数字**只能与 Stage-1-only 档（22.00 dB 留出）比**，不能对标论文 27.8/22.38 完整口径，表里要分栏写清。

### 5.2 复现里程碑与增训硬前提

**复现段（先跑通训练流程）**：里程碑定在**本仓两段**即可——DL3DV 上重训 Stage-2（20K @4 卡；官方有现成 `train/stage2_224res.pt`，收敛后可逐 tensor 对拍验证行为一致性）+ 短程 e2e 试跑（或完整 10K）。跨仓的 1-a/1-b/1-c **不追求重训复现**：推理链已用官方权重验证（自一致 26.79 dB 等），这足以支撑"复现"结论；等 UE 增训证明 Stage-1 域适应有收益，再决定要不要往 1-c 深挖。

增训硬前提（三条，缺一不可）：

1. **UE 数据要过 §1.5 五道关**，两件事特别注意：
   - **位姿是送分题**：UE 相机可导出精确 w2c（针孔、无畸变），`actor.set_camera` 系约定核对一次 `dot(R[:,2], C/|C|)` 判据即可——比真人采集的 DA3 预测位姿干净得多，人像域增训恰好绕开了"位姿域偏移"这个最难变量（G1 冻结 DA3 因此更站得住）。
   - **帧数/基线要撑得起 [6,12,24] 桶**：UE 渲染本来就是为训练造数据，直接按 ≥50 帧环形/螺旋轨迹渲染（6v 桶窗口 30–50 帧跨度），别按产品三图规格渲染。**三图只当评测集**（G=2 要求偶数视角，3 视角 `EinopsError`；6v 桶窗口也摆不下）。
   - 身份切分：30–50 身份训练 + 5 验证 + 10 测试身份判别（沿 splatanything 已评审口径）；防遗忘混入 DL3DV 场景（建议 UE:DL3DV 采样比初定 3:1【推测，需消融】）。
2. **编排缺口**：`build_train_config.py` 加 `PHASE=s1_adapt` 分支（§5.1 末）。数据侧复用 `19_convert_train_data.py` 契约，UE 导出脚本是新增量（输出 `opencv_cameras.json` + PNG 即可，可参照 `23_prepare_dl3dv.py` 的 schema 断言写）。
3. **`.mat` + 硬检查链照走**：18 → 19/新UE转换 → build_train_config → `20 --require-assets` → 21 冒烟 → 22 正式。UE 渲染分辨率/长宽比自定——**建议直接渲染 448×448 或 512×384 类 224 整数倍**，square_crop 224 后无重采样损失，取景目检过 `06_selftest_dataset.py`。

### 5.3 建议的增量实验矩阵（端侧目标版）

| 臂 | 初始化 | 可训参数 | 步数（估） | 数据 | 判据 |
|---|---|---|---|---|---|
| R0 复现 | 从头训（1-a→1-b→1-c 冷启动，官方 yaml 口径） | Stage-1 链全量（MVP 血统） | ≈245K·8 卡 [预算] | DL3DV 2915 | 产物合成 stage1 ckpt，与官方 `stage1_224res.pt` 同口径评测对拍一致【2026-12-01 纠偏，原「Stage-2+e2e 30K」口径作废】。**执行闸门见 §6.1（S1–S7），R0 未过闸不进 G 臂** |
| G0 基线 | 官方权重，不动 | — | — | UE 测试身份（10）+ 真人三图样例 | s1 / s1+2步 / s1+4步 **人像域 Stage-2 Δ**（端侧去留裁决数据） |
| G1 域适应 | `train/stage1_224res.pt`（或 09 剥离版） | 外观骨干+头（≈252M，冻结 `model.pose_regressor.*` 1155M） | 5K 冒烟 → 20K | UE 30–50 身份 × [6,12,24] 桶 + DL3DV 混采 | 严格 ≥G0；DL3DV 200 场景抽查不回退；鼻部 ROI p90 单列 |
| G1b（条件触发） | G1 | +放开 DA3（camera loss，1-c 语义） | 5K | 同上 | 仅当 G1 后位姿误差仍是主要失分点（用 `14_audit_pose_choice.py` 法先测） |
| G2（条件触发） | G1 + 官方/域适应 Stage-2 | Stage-2 13.22M | 20K | 同上 | 仅当 G0 显示人像域 Δ>1 dB 且端侧愿付 4 次光栅化的账；否则只测 1 步档。**2026-12-01 纠偏：随 Stage-2 冻结** |

预算感：**Stage-1 链重训 ≈245K 步·8 卡量级，耗时待估（1-a 120K 是绝对大头，远超原 Stage-2 的 10h 预估——该预估已随纠偏作废）**；G1 20K 步若按 stage2 冒烟 0.65 s/step（6v bs1）线性外推、H100 8 卡 bs4×8，**天级以内**；e2e 随 Stage-2 搁置。绝对值等 `17_finesplat_train.sh smoke` 实测 s/step 再定档。

### 5.4 两条训练路线 ↔ 官方五段的映射（一句话版）

**重训验代码** 与 **UE 增训** 不是同一条链上的先后两步，而是**分别只覆盖五段里的一段**，评测分母也不同：

| 官方段 | yaml | 步数·卡 | ① DL3DV 全对齐重训（验代码正确性） | ② UE 人像增训（强化人像） |
|---|---|---|---|---|
| 1-a 外观预训练 | `stage1/app_backbone_pretrain` | 120K·8 | **训（R0 链首段）**【2026-12-01 纠偏】 | 不训（SH0/pixel-aligned 表示回不去） |
| 1-b 外观微调 | `stage1/app_backbone_finetune` | 120K·8（发布取 85K） | **训（R0 链内段）** | **语义来源**：增训 = 1-b′ 续训，起点 `stage1_224res.pt` |
| 1-c 几何联合 | 2Xplat 仓 | 5K·8 | **训（R0 链内收尾段，编排待补）** | 条件触发臂 G1b（仅当证明 DA3 位姿域偏移） |
| **2 Stage-2 精修** | `stage2/stage2` | **20K·4** | ❌ **不训（2026-12-01 纠偏：后续不使用 Stage-2）** | 不训（端侧关掉；人像域 Δ 由 G0 裁决） |
| 3 端到端 | `finesplat/end_to_end` | 10K·8 | ❌ **搁置（纠偏）** | 不训 |

为什么这样切：

- **① 只能落在段 2**：段 1 三段合计 245K 步 × 8×B200、跨两个仓，本机不可复算；段 2 是 4 卡 20K、纯 RGB 监督、只训 13.22M 参数——**这是唯一能在 H100 上重训到可比较数值的段**，"代码正确性"的可证部分就在这里。段 3 只需验链路能通，不追指标。
- **② 不是"重跑某一段"**：增训拿 1-b 的**语义**（同表示、同 `scale_bias`）在 `stage1_224res.pt` 上做域适应续训，冻结 DA3 位姿回归器、只训外观骨干与高斯头，`render0` 直接监督（`train_finesplat.py:442` 现成路径）。不选 1-a 因表示不同、不选 1-c 因 UE 位姿是精确导出的、绕开了位姿域偏移这个最难变量。
- **评测口径必须分栏**：① 回论文完整口径（27.8 / 22.38 档）；② 若端侧关 Stage-2，只能与 **Stage-1-only 档 22.00** 比。两个数分母不同，不能并列成一条曲线。

---

## 6. 执行计划：两步走（2026-12-01 定，领导口径）

> **口径变化**：本文早前给的是「直接上 UE 抓短期效果」。上级决定改为两步——**先 DL3DV 复现官方训练配置 + 估全量耗时，再上 UE 增训**，一步一步走。本节把这个决定落成可逐关执行的闸门表；§5 的技术判断不废（它回答"UE 那一步该怎么做"），但**顺序由本节覆盖**。

### 6.0 为什么这个顺序更稳（不是妥协，本来就该这样）

1. **复现是增训的基线前提**。没有"原地不动"的 R0/G0，UE 增训后的 Δ 无法归因——分不清涨的是域适应，还是自己配置漂了。DL3DV 复现同时充当**配置正确性证明**：能复现官方收敛行为，说明 data/桶/lr/loss 口径全对，换数据才有意义。
2. **第一步的产物正好补 §4 的唯一空缺**：实测 s/step + 全量墙钟。"要多少卡、多少天"是汇报里唯一必须用实测回答的问题，也是申请增训算力的谈判依据。
3. **两步不互相阻塞**：DL3DV 全量转换是纯 CPU（tmux 后台，不占卡）；UE 侧数据门槛已经清掉（`UE-20261208-91组` 90 有效 case，`mvp/40/41/42` 已转换/划分/体检通过，22 GB 已转蓝区）。第一步过闸后第二步可立即启动，不用重新准备。

**要主动交代的账（别等被问）**：本仓"完美复现"的可达上限 = **后两段（Stage-2 20K + e2e 10K）完全重训**；前三段（1-a/1-b/1-c，在 MVP / 2Xplat 仓）以官方权重为固定输入做**行为对拍**，不重训。若要求"从零训到论文 27.8 dB"，需另立跨仓子项目：全链 ≈275K 步，是本仓两段（30K）的 **9 倍**。

### 6.1 第一步：DL3DV 复现（七道闸门，顺序不可跳）

| 闸门 | 动作 | 通过判据 | 产物 |
|---|---|---|---|
| **S1 环境与权重** | `16_setup_finesplat_env.sh` → `18_prepare_train_assets.sh`（`train/stage1_224res.pt` 6.15 GB + VGG19 `.mat` 548 MB）→ `20 --require-assets` | 文件尺寸/sha 对得上；自检全绿 | 可训练环境 |
| **S2 数据** | `23 --verify`（fixture 逐字段对拍）→ 全量转换（**已完成 2026-12-01：3037→2954 成功→剔 38 test + 1 短场景 = 2915**） | `train_scenes.txt` 行数 = 2915；`du ≈ 212G`；逐场景四桶帧数校验过（最短 70） | 数据集 + 转换日志 |
| **S3 配置一致性** | `build_train_config.py` 派生 yaml **vs 官方 `stage2.yaml` / `end_to_end.yaml` 逐键 diff** | 差异只剩 data 根 / 桶 / run 路径；架构键（`patch_size` / `image_embed` / `stride` / 权重形状）**零改动**；`04_audit_repro.py` 断言全过 | 配置差异表（汇报附件） |
| **S4 链路冒烟** | `./17_finesplat_train.sh smoke`（2 卡 / 500 步 / SMOKE 强制单桶 6v bs1） | loss 有限不发散、无 NCCL 报错、ckpt 落点正确、不覆盖正式 ckpt | 链路通过记录 |
| **S5 步速实测** | `FS_STEPS=300 ./17_finesplat_train.sh start stage2 1h 4`（**正式桶** 4 卡 bs[4,2,1,1]） | 按桶分段取均值 s/step（6/12/24/32v 各算）；折算 20K 步的不确定度报出来 | 墙钟公式的系数（回填 §4） |
| **S6 收敛体检** | 2K 步 Stage-2，与官方 `train/stage2_224res.pt` 行为对拍（loss 轨迹 / 同 step 留出 PSNR） | 落在官方曲线容差带内；**判据用带不用点**（官方 `np.random` 未播种，逐 step 不可能逐点相等，见 NOTES §7.8） | 收敛一致性结论 |
| **S7 全量复现** | **Stage-1 链：1-a 120K → 1-b 120K（发布取 85K）→ 1-c 5K @8 卡**【2026-12-01 纠偏；原「Stage-2 20K @4 卡 → e2e 10K @8 卡」口径作废】 | 自训 stage1 ckpt 与官方 `stage1_224res.pt` 同口径评测对拍一致；ckpt 可推理、与官方权重同接口 | **复现报告 + 实测总耗时** |

> **GATE**：S1–S7 全过 → 出《DL3DV 复现报告》（配置差异表 + 曲线对拍图 + 按卡型折算的墙钟）→ 领导确认 → **才开第二步**。任何一关不过先停下来定位，**不带病进 UE**——否则第二步的 Δ 无法解释。

### 6.2 第二步：UE 增训（过闸后再细化，这里只锁入口）

- **数据侧已就绪**：`UE-20261208-91组`（91 case，1 空 → 90 有效；单人全身环绕，多数全身少数半身）。`mvp/40_convert_ue_cameras.py` / `41_build_ue_splits.py` / `42` 体检**已完成**（90/90 转换、86/4/2 划分、13 OK/77 WARN/0 FAIL），22 GB 已转蓝区。方案见 `finesplat/ADAPT_UE_PORTRAIT_448.md`。
  > ⚠️ `23a_prepare_ue.py` 原为 **53 资产**（头肩特写）写的，该批数据 2026-12-14 已废弃；脚本保留但不再作为本实验入口。
- **首个交付物仍是 G0 基线表**（官方权重 × 10 留出身份，不需训练）——它是所有 Δ 的分母。
- 之后 G1（冻结 DA3、骨干+头 ≈252M、5K→20K、UE:DL3DV=3:1 混采），条件臂 G1b / G2 与判据见 §5.3，**本次不预先细化**（第一步结果会影响 G1 的初始化选择）。
- 与第一步的唯一接口：**G1 的起点用 S7 复现产物还是官方权重，S7 完成后定**（若复现行为与官方一致，直接用官方权重，省一步）。

### 6.3 「完美复现」核对清单（七项，汇报时逐项打勾）

| 项 | 核对方式 | 现状 |
|---|---|---|
| 数据契约 | fixture 逐字段对拍（旋转/平移误差 <1e-9） | ✅ 已过 |
| 数据量 | 场景数 vs 官方 `train_scenes` / 论文附录 | ✅ 我们交集 2915（清单内 1,015,380 帧 / 212 GiB） |
| 超参 | 五段 yaml 逐键表（§2） | ✅ 已核；含 A.2「80K vs yaml 120K」差异已标注 |
| 损失口径 | `L2 + 0.2·VGG19-perceptual + 0·LPIPS`，每步渲染监督、按步平均 | ✅ 源码级确认（`train_finesplat.py:425-465`） |
| 桶采样 | `[6,12,24,32] × bs[4,2,1,1]` | ✅ 与官方 yaml 一致 |
| 随机性 | 官方 `np.random` 未播种 → batch 组成不可跨进程复现 | 官方行为，**不改**；判据用曲线带 |
| 耗时 | s/step 实测 × 步数 × 卡数 | ⏳ Stage-1 链 245K·8 卡待估【纠偏】；原 Stage-2 ≈10h 预估作废；e2e 搁置 |

### 6.4 第一步要交出去的那张表（耗时）

| 段 | 步数 | 论文卡数 | 我们计划 | 实测墙钟 |
|---|---|---|---|---|
| **Stage-1 链（R0）** | **≈245K（1-a 120K + 1-b 120K 取 85K + 1-c 5K）** | 8×B200 | 8×H100 | **待估（S5 实测 s/step 后定档）**【2026-12-01 纠偏】 |
| ~~Stage-2~~ | ~~20K~~ | ~~4×B200~~ | ~~4×H100~~ | ~~≈10h 预估~~（随纠偏作废，不重训） |
| ~~e2e~~ | ~~10K~~ | ~~8×B200~~ | ~~8×H100~~ | 搁置（随纠偏） |
| （参考）全链 | ≈275K | 8×B200 | 未编排 | 按 S5 系数外推，**标明是外推** |

两点口径纪律：
- **论文的 8×B200 不能换算成"复现用时"**。我们报的是"用我们手上的卡要多久"，S5 的 s/step 只对我们的卡成立，B200→H100 的折算系数只能实测，不引用任何外部估值。
- 报数时**卡数 × 步数 × s/step** 三个因子都要写明，否则无法复核。

---

## 7. 未钉死清单（汇报前补）

| 项 | 状态 | 补法 |
|---|---|---|
| H100 正式桶 s/step | 【待核实】 | `./17_finesplat_train.sh smoke`（2 卡 1h）跑完回填 §4 |
| 论文 A.2 "80K" vs finetune yaml `train_steps:120000`（注释 85K 发布） | 差异已确认存在（笔记 §11.5#2），**增训该以哪个步数为参照未定** | 若走完整复现：以 yaml 为准（120K 上限、85K 即官方发布点） |
| 官方 DL3DV 训练场景总数 | 【待核实】官方总数；我方已落 **2915** 训练场景（`train/` 目录 2954，剔 38 test + 1 短场景），清单内 1,015,380 帧、`du` 212 GiB | 数官方处理包目录 / 论文附录 |
| MVP/2Xplat 两仓的权重是否公开可热启动 | 半核实：HF 有 `train/stage1_224res.pt`（= 1-a~1-c 合成产物），方案 A 够用；两仓本身的 ckpt 未查 | 查 github.com/Gynjn/MVP、HwasikJeong/2Xplat releases |
| `PHASE=s1_adapt` 配置模板（冻结 DA3 + render0 监督 + 剥底座） | 未写 | 改 `build_train_config.py` + 冒烟验证 |
| UE 渲染导出脚本（`opencv_cameras.json` + PNG，≥50 帧/身份） | 未写 | 参照 `23_prepare_dl3dv.py` 的 schema 断言写 |
| 人像域 Stage-2 Δ（s1 vs s1+2步 vs s1+4步） | 未测（桌面 0.33 dB 不可外推） | G0 臂用 `13_case_quad.sh` 变体跑 |
| UE:DL3DV 防遗忘混采比例 | 【推测】3:1 起步 | G1 消融定 |
| 人物域评测主口径 | 已定框架 | 10 测试身份三图/五图留出 + 鼻部 ROI p90，沿 splatanything 判据 |
