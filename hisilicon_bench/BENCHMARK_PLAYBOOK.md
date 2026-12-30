# BENCHMARK_PLAYBOOK — 多算法对比评测的操作手册

> 这份文档回答一个问题：**下次要新接一个算法进 benchmark，怎么保证数字可比、且不重犯已知的错。**
>
> 与另外两份文档的分工：
> - `README.md` — 当前口径与结果的**快照**（改了口径要跟着改）
> - `EXPERIMENTS.md` — 按日期倒序的**历史归档**（发生过什么、结论怎么变过）
> - `BENCHMARK_PLAYBOOK.md`（本文）— **操作手册**（做的时候按这个走，坑在哪）
>
> 最后更新：2026-12-10（海思 / FineSplat-224 / FineSplat-448 三方对比定稿后）

---

## 0. 三条铁律（违反任一条，数字就不可比）

### 铁律 1：渲染分辨率必须统一，输入分辨率各自原生

**这是最容易搞错、后果最大的一条。**

对比的是「模型能力」，所以：

| 项 | 规则 | 理由 |
|---|---|---|
| **推理/输入分辨率** | **各模型原生**，不要强行拉齐 | 拉齐就不是在测这个模型了。海思吃 704、原版吃 224、448 增训吃 448，各自该是多少就是多少 |
| **渲染/评测分辨率** | **强制统一**，本项目统一 704×704 | PSNR 是像素级指标，分辨率不同则分母不同，数字直接不可比 |

**为什么必须统一渲染分辨率 —— 实测证据：**

同一份 `case6` 的 `fs_s1_p` PLY、同一套相机，**只改渲染边长**（内参按 `S/base` 同步缩放）：

| 渲染分辨率 | PSNR | alpha 均值 |
|---|---|---|
| 224² | **23.98 dB** | 0.9554 |
| 448² | **19.24 dB** | 0.8404 |
| 704² | **16.99 dB** | 0.7920 |

**224 → 704 掉了约 7 dB，且 alpha 从 0.955 掉到 0.792。**

这不是 bug。高分辨率下，输入视角之间的小缝隙、覆盖空洞开始被逐像素检验；低分辨率下这些缝隙被插值抹平了。所以「224 模型的 24 dB」和「704 模型的 17 dB」**完全不是一回事**，混着比较会得出相反结论。

> 复现：`case6` 是极端例（近纯旋转、覆盖本就脆弱）。全量 34 例的均值差异请用
> `02_run_batch.py` 在两种 S 下各跑一次对比，不要拿单个 case 外推到整体。
>
> 主榜所有数字都在 **704²** 下产生。引用任何 PSNR 前先问：渲染分辨率是多少？

**内参怎么缩放**（渲染分辨率 ≠ 模型输出分辨率时）：

```python
# 模型给的 cameras.json 里 image_size 是它自己的推理分辨率
base = d["image_size"]        # 例如 448
s = RENDER_SIZE / float(base) # 704/448
# fx/fy/cx/cy 全部乘 s，和 GT 图同步缩放
K = [k[0]*s, k[1]*s, k[2]*s, k[3]*s]
```

见 `25_render_448_704.py:56-59`。**只缩 PLY 不缩内参**会得到整体偏移的画面，PSNR 会莫名低好几个 dB。

### 铁律 2：位姿口径统一 —— 一律喂竞品位姿

三方对比时，位姿**全部**用海思端侧 JSON（`CAMERA_MODE=gt_pose_gt_intr` + `POSES_JSON=*_cameras*.json`）。

**为什么不能让各家自己估位姿：** FineSplat 支持三种位姿来源，实测差异很大：

| 位姿来源 | 均值 PSNR | n | 相对竞品位姿 |
|---|---|---|---|
| 竞品位姿（gt_pose_gt_intr） | **22.058** | 34 | 基准 |
| DA3 自预测 | 20.794 | 34 | 均值差 −1.264 |
| COLMAP SfM | 21.679 | **32** | 均值差 −0.379；**配对差 −0.471**（25/32 胜） |

⚠️ 注意 SfM 是 32 例（`case6` 只注册 2/10、`case14` 9/10，按等量约束喂不进），
所以「均值差 −0.379」与「配对差 −0.471」不是同一个数 —— **前者是 34 vs 32 两个均值相减，
后者是同 32 例逐例配对**。引用时二选一，不要混。

如果让原版自估位姿、448 吃真值位姿，那 +1.7 dB 的差距里就混进了「位姿估计质量」，**不能归因于模型**。要么全给真值，要么全让它自己估，不能混。

> 主榜 `s1_p` 就是「竞品位姿 + FineSplat 原版权重」，这才是与海思可比的正确姿势。

### 铁律 3：只跑 Stage-1，不跑 Stage-2

三方（海思 / 原版 / 448）**都不跑 Stage-2 精修**。

- 海思竞品只有 stage1 模型，没有 stage2
- FineSplat 官方对比也不跑 stage2（峰哥 2026-12-10 确认）
- 448 权重本身就只有 Stage-1 参数（229 键，无 stage2 的 `error.`/`lifter.`）

所以 `STAGE2_STEPS=0`，走 `stage2.py:822` 的 `if not renders:` 纯 Stage-1 出口。

**必须证明 0 步与官方默认 4 步等价**（否则会被质疑偷工减料）。已实测：224 下官方权重跑 `num_steps=4` 与 `0`，结果**逐位相同** —— PSNR 28.094852447509766 / LPIPS 0.08984375 / SSIM 0.9337952733039856。原因是 Stage-2 头零初始化时那 4 步 refiner 是恒等映射。

---

## 1. 坐标系：本项目最容易翻车的地方

### 1.1 海思 PLY 在自己的端侧坐标系，不能和 FineSplat 的位姿混用

**根因**：海思的 `*_stage1_recentered.ply` 已经 recenter 到它自己的 stage1 相机系；FineSplat 的 PLY 在场景归一化坐标系。**两者原点、尺度都不同。**

**症状**：拿 FineSplat 的 c2w 去渲海思 PLY，画面里看不到主体，只有一片背景墙面。

**快速判据**：对比渲染帧的 PNG 体积。正常帧约 450KB（画满主体），错位帧只有约 197KB（大片空白墙）。这是 2026-12-10 调试时观察到的经验值，不是阈值，仅用于初筛。

**正确做法**：每个 arm 用**自己**的相机来源建轨迹/渲染。

```python
# 26_render_threeway_video.py: arm_c2w_intr()
if cam_json and os.path.exists(cam_json):
    # FineSplat：读它自己产物里的 cameras.json
    d = json.load(open(cam_json))
    c2ws = d["context"]["c2w"]          # 已归一化
else:
    # 海思：必须走 01_render_case.hisi_cameras()，不要自己推
    vm, Ks, names, W, H = _r.hisi_cameras(case_dir, S)
    c2ws = [np.linalg.inv(m) for m in vm]
```

### 1.2 海思相机变换：旋转和平移的 D 矩阵不对称 ⚠️

这是**我这轮实际写错过一次**的地方。

```python
D_FLIP = np.diag([1.0, -1.0, -1.0])   # OpenGL → OpenCV
R = view["rotation3x3"]                # 存的是 OpenGL 约定的 c2w 旋转
t = view["position"]

w2c = np.eye(4)
w2c[:3, :3] = D_FLIP @ R.T @ D_FLIP    # ← 旋转：两侧都乘 D
w2c[:3, 3] = -(D_FLIP @ R.T) @ t       # ← 平移：右边【不】乘 D
```

**注意第二行**：平移只有左边的 `D_FLIP`，右边没有。我曾经写成 `-(D_FLIP @ R.T @ D_FLIP) @ t`，多乘了一个 D，结果画面整体错位。

> 结论：**不要自己重写这个变换**，一律调用 `01_render_case.hisi_cameras()`（`01_render_case.py:67-91`）。世界上只需要一份正确实现。

### 1.3 `prior_camera.json` 与本批 PLY 不兼容

海思数据里有两套相机：
- `*_stage1_cameras.json` ← **用这个**，与 `*_stage1_recentered.ply` 匹配
- `prior_camera.json` ← 用它渲染**全空**

### 1.4 第三方 PLY 暂不可直接接入

`splatanything.ply` / `zipsplat.ply` / `depthanything3.ply` 是各算法**原生世界坐标**，未 recentered。直接套本相机渲染会错位。接入前需要先做对齐校验（Roadmap 第 3 项）。

---

## 2. 权重与推理

### 2.1 分辨率和权重无关，只改 `RESIZE`

`Stage1Model.__init__` 里 `self.width = config.data.resize_w`，权重不含分辨率信息。所以同一个结构可以跑不同分辨率：

| 模型 | RESIZE | patch 网格 | 高斯数 |
|---|---|---|---|
| 原版 224 | 224 | 56×56 | 125,440 |
| 448 增训 | 448 | 112×112 | 501,760 |

### 2.2 ⚠️ 高斯数是分辨率的必然结果，不是额外加密

**501,760 = 125,440 × 4**，正好是 `(448/224)² = 4` 的 patch 倍数。448 模型没有比原版生成更多高斯，只是 patch 变多了。

**报告里必须写明这句**，否则会被读成「靠加高斯刷分」。

### 2.3 ⚠️ 非 224 分辨率会在 Stage-2 崩溃

`RESIZE=448`（或 704）直接跑会挂在 `stage2.py:296` 的 `vis.nonzero()`：

```
CUDA error: device-side assert triggered
→ sel = vis.nonzero(...) 索引越界
```

（`_sample_sparse` 在 `stage2.py:290` 被调用取 `d_render`，随后 296 行按 `vis` 索引时报错。）

**根因**：`lifter` 用 `h = w = self.image_size` 硬绑 patch 网格，非 224 时索引对不上。

**解法**：`STAGE2_STEPS=0`，绕过 lifter 走纯 Stage-1 出口（见铁律 3）。

### 2.4 ⚠️ `~/repos/FineSplat` 不是 git 仓库，且含本地补丁

**这是重跑时最大的隐性风险。**

现状（2026-12-10 核实）：
- `~/repos/FineSplat` **没有 `.git`**（是直接下载的代码包，不是 clone）
- `src/model/stage2.py` 的 mtime 是 2026-11-30，**晚于代码包下载日 11-02**
- 该文件里有非官方代码：

```python
# stage2.py:822-828，不可从官方仓库 diff 出来
if not renders:  # num_steps == 0: 纯 Stage-1 出口
    import os as _os
    _mix = _os.environ.get("FS_RENDER_MIX", "ii")
    ...
    print(f"[diag] render mix={_mix}", flush=True)
```

**影响**：如果换机器重跑，重新下载的官方代码**没有这段**，行为可能与当前结果不一致（虽然默认值 `ii` 看着是无害的，但无法证明）。

**建议（尚未执行）**：
1. 用 `git clone` 重新拿一份干净代码，把本地补丁整理成 `.patch` 文件入库
2. 或在 `finesplat/README` 里明确记录「仓内 stage2.py 有本地改动，见 patch」
3. 重跑前先确认 `grep -c FS_RENDER_MIX src/model/stage2.py` 的结果符合预期

### 2.5 参数默认值陷阱

| 参数 | 脚本默认 | **主榜实际值** | 说明 |
|---|---|---|---|
| `NUM_VIEWS` | 6 | **10** | 海思每 case 只有 10 张图，默认 6 会漏用 |
| `RESIZE` | 224 | 224 / 448 按模型 | |
| `CAMERA_MODE` | `pred_pose_pred_intr` | **`gt_pose_gt_intr`** | 默认是自估位姿，对比时必须改 |

**教训**：不要信默认值，每次跑都在命令里显式写全。

### 2.6 🔴 新权重先判「是 ckpt 还是 PLY」+ 判架构（2026-12-14 补）

接新模型时**第一件事**是判类型，它决定能用哪些脚本：

| 输入 | 能用的链路 | 典型场景 |
|---|---|---|
| **裸 PLY**（无相机、无 metrics） | `36_render_b002_704.py`（借同系 arm 的相机） | B002（896 增训） |
| **FineSplat Stage-1 ckpt** | `finesplat/71_batch_s1_448.sh` | B001（448 增训） |
| **2Xplat ckpt**（p8/gpp64 配方） | `43_batch_b003.sh` → `44_render_b003_704.py` | B003（消融 E3） |

**架构判据（30 秒，别靠猜）**：

```python
c = torch.load(ckpt, map_location="cpu", weights_only=False)
sd = c["model"]          # 训练 ckpt 顶层是 model/ema/optimizer/lr_scheduler
print(len(sd), [k for k in sd if "gaussian_decoder" in k or "image_tokenizer" in k])
```

与 448 B001 逐键比形状——**键集相同 ≠ 可互换**：

| 张量 | B001（FineSplat） | B003（2Xplat p8/gpp64） |
|---|---|---|
| `gaussian_decoder.1.weight` | 92 | **1472**（= 64×23，gpp64） |
| `image_tokenizer.1.weight` | 192 | **768**（= 8×96，patch 8） |

键集完全相同（229 键、0 差异）但**有 2 个张量形状不同** → 直接喂给 FineSplat 推理入口必然形状不匹配。

**2Xplat 仓位置**：`C:\code\2Xplat`（WSL 侧 `/mnt/c/code/2Xplat`），**已打 loadckpt + numviews10 补丁**，
是 git 仓。72/73 号都会自检补丁是否在位，缺了会直接 die（不是静默出错）。

### 2.7 🔴 72 号的 `--tgt-res` 默认 448，不改就与主榜不同分母

`72_rebuild_views.py` 的 `--tgt-res` 默认 **448**（实验目的分辨率），
而本项目主榜/四方榜**统一 704²**。跑海思 34 例时**必须显式 `--tgt-res 704`**，
否则 PSNR 分母不同，数字不可比（铁律 1）。

### 2.8 🔴 72 号 native 渲染与 gsplat 渲 PLY **已验证等价**

72 号用 2Xplat 原生 forward 算 PSNR，四方榜用 gsplat 渲 PLY。两条链路能否互换，
2026-12-14 在 case1 / 704² 上实测：

| 链路 | self PSNR |
|---|---|
| 72 号 native forward | 28.5242 |
| gsplat 渲导出的 PLY | 28.5241 |

逐视角最大差 **0.001 dB**、画面目检一致 → **等价**。
所以 B003 可以用 PLY 走与四方榜完全相同的口径（`44_render_b003_704.py`），
不必担心「两条链路不同口径」。

### 2.9 🔴 海思 10 帧场景：strict 真留出不可用，`self` 与 `official` 完全相同

海思每 case 只有 **10 帧**，72 号的取帧逻辑要求：

- 窗口 `(40, 75)` 需 ≥41 帧 → **窗口被压缩**（`window_compressed: true`）
- strict 真留出需 ≥19 帧（10 输入 + 10 留出）→ **不可用**（`strict_unavailable: true`）

后果（72 号自己会打印）：

- `official` 的 target **必然 ⊆ input**（实测 `target∩input = 10/10`），**没有真留出**
- `self` 与 `official` 的 PSNR **逐位相同**（都是 28.524），不是巧合
- 因此海思 34 例上**只能验证「模型没坏」，不能判断几何作弊**；
  要判作弊必须在帧数 ≥41 的场景上跑（黄区 `dl3dv_960_fs`）

**报告口径**：海思 34 例的数字必须标「输入视角自一致（self）」，
不要因为 72 号也输出 `official` 就当成留出视角结果。

### 2.10 ⚠️ `--scenes-glob` 的中文路径：要跨**两层**中文目录

海思数据路径是 `dataset/测试数据/海思端侧重建拍摄数据v2/case<N>_nopose_recentered/`，
**两层都是中文**。glob 必须写两级 `*`：

```bash
--scenes-glob '/mnt/d/dataset/*/*/case1_nopose_recentered/cameras_mvp.json'   # ✅
--scenes-glob '/mnt/d/dataset/*/case1_nopose_recentered/cameras_mvp.json'     # ❌ 匹配不到
```

判据：`ls` 同一个 glob 能匹配而脚本报「glob 没匹配到场景」→ 就是少写了一级。

### 2.11 环境：2Xplat 链路要 **gcc 12.4**（flashworld env）

系统 gcc 13.3 编译 gsplat 扩展会报 `unsupported`。本机可用组合（2026-12-14 实测）：

```bash
E=$HOME/miniconda3/envs/finesplat      # python（要 imageio）
CU=$HOME/miniconda3/envs/vggt_human    # CUDA_HOME（要 cuda_runtime_api.h）
GCC=$HOME/miniconda3/envs/flashworld/bin   # gcc 12.4
export CUDA_HOME=$CU PATH=$GCC:$CU/bin:$E/bin:/usr/bin:/bin CC=$GCC/gcc CXX=$GCC/g++
```

与 §5.2 的视频链路同构（python 与 CUDA_HOME 分属不同 env），只是多了 gcc 12.4 这条。

### 2.12 🔴 `.eval()` 在 2Xplat 薄壳链上返回 None（2026-12-14 实测）

构造 2Xplat 薄壳模型时**不要链式调用**：

```python
model = ModelClass(cfg).to(dev).eval()   # ❌ model 变成 None
model = ModelClass(cfg).to(dev)           # ✅
model.eval()
model = model.to(dev)                     # 再取一次，防 to() 也返回 None
```

实测：`obj = ModelClass(cfg)` 正常、`obj.to(dev)` 正常，但 **`obj.to(dev).eval()` 返回 None**，
后续 `model.parameters()` 抛 `AttributeError: 'NoneType' object has no attribute 'parameters'`。
报错点离真因很远，容易误判成「配置不对」。

### 2.13 🔴 `_build_avg_camera_frame` 有硬编码 CPU 张量

`2Xplat/src/utils/dataset_utils.py:110` 里 `torch.tensor([[0,0,0,1]], dtype=torch.float32)`
**没有 device**，所以传 GPU 张量会报：

```
RuntimeError: Expected all tensors to be on the same device, but got tensors is on cpu,
different from other tensors on cuda:0 (when checking argument in method wrapper_CUDA_cat)
```

**正确做法**：归一化在 **CPU** 上算完，再整体 `.to(dev)`（70 号 `render_scene` 就是这么做的）。

### 2.14 测 FLOPs 的口径与结果（50/51 号脚本）

**入口**：`bash hisilicon_bench/51_run_flops.sh` → `50_flops_patch_gpp.py`
→ 落 `/mnt/d/output/results/hisilicon_bench/flops_patch_gpp.json`（PPT 直接读它，不重算）。

**口径（六条，缺一不可比）**

| 项 | 口径 | 理由 |
|---|---|---|
| 计数 | `torch.utils.flop_counter.FlopCounterMode`（**已含 MACs×2**） | 别自己乘 2 重复计 |
| 范围 | **只算前向**，batch=1，10 视角 | 不含反向（训练约 3×）、不含 gsplat 光栅化 |
| 权重 | **不灌** | FLOPs 只取决于形状，与数值无关；各配置形状不同、权重不能混用 |
| 架构 | **同一架构内对比**（2Xplat） | B001 属 FineSplat 架构，跨架构比不干净 → 在同一 2Xplat 代码上构造各配置 |
| **时延** | **纯前向**、预热 1 次后 3 次平均、前后各 `cuda.synchronize()` | 见 §2.14c（不这么测会把差异完全掩盖） |
| **显存** | `torch.cuda.max_memory_allocated()` 峰值，每配置测完 `reset_peak_memory_stats` | 不含缓存池；不 reset 会互相污染 |

**实测结果（2026-12-17 重测，单卡 3090，10 视角前向；表格按演进时间顺序）**

| 配置 | 输入 | 层数 | patch | gpp | token/视角 | 高斯总数 | 参数量 | GFLOPs | 时延(s) | 显存GiB | 相对 B001 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 官方原版配方 | 224² | 2/4/8 | 4 | 4 | 3,136 | 125,440 | 239.14 M | 5,091.74 | 0.254 | 1.95 | 20.8% |
| B001 配方 | 448² | 2/4/8 | 4 | 4 | 12,544 | 501,760 | 239.14 M | 24,493.21 | 1.796 | 4.88 | 100% |
| B002 配方 | 896² | 2/4/8 | 4 | 4 | 50,176 | 2,007,040 | 239.14 M | 164,410.50 | 14.880 | 16.62 | 671.2% |
| **B003 配方** | 448² | 2/4/8 | 8 | 64 | 3,136 | 2,007,040 | 240.70 M | **5,189.68** | **0.276** | **2.04** | **21.2%** |
| E5 cascade | 448² | 2/4/8 ×3段 | 8 | 64 | 3,136 | 2,007,040 | 724.20 M | 7,323.38 | 0.518 | 3.88 | 29.9% |
| depth3x（已判负） | 448² | 6/12/24 | 8 | 64 | 3,136 | 2,007,040 | 470.39 M | 7,290.30 | 0.480 | 2.90 | 29.8% |
| 同高斯数对照 | 448² | 2/4/8 | 8 | 16 | 3,136 | 501,760 | 239.57 M | 5,118.74 | 0.246 | 2.04 | 20.9% |

**三条机制结论（已实测验证，不是推测）**

1. **token 数主导算力，gpp 几乎不影响**：`gaussian_decoder` 末层 out_features 92→1472（gpp 4→64），
   该层单独 FLOPs 23.63 G → 94.54 G（**4 倍，与高斯数 4 倍一致**），但只占总量 **1.8%**。
   decoder 是「每 token 一条 MLP」，变宽只线性涨该层；token 减少是平方级作用于注意力与主干。
2. **B002 与 B003 高斯数相同（2,007,040）但算力差 31.7 倍**：896² 的 token（50,176）是 448²/p8（3,136）的 16 倍。
   → 「高斯数相同」**不能**推出「算力相同」，两者成因完全不同（见 §附 两条同名不同义陷阱）。
3. **`p8/gpp16` 是关键对照组**：高斯数与 B001 相同（501,760）但 token 是 1/4，FLOPs 20.9%，
   与 B003 的 21.2% 几乎一样 → 用来分离「token 减少」与「高斯数增加」各自的贡献。

**时延/显存带来的三条新结论（2026-12-17）**

4. **B003 vs B001：时延 15.3%、显存 41.8%、FLOPs 21.2%**。
   **时延收益（6.5×）比 FLOPs 收益（4.7×）更大** —— token 降到 1/4 后注意力平方项变小、
   GPU 利用率反而更好。**显存只占 42%，端侧往往比时延更关键**。
5. **B002 是明确的反面案例**：14.9 s / 16.6 GiB（时延 828%、显存 340%）。
   PSNR 最高（24.21）但**端侧完全不可接受** —— 16.6 GiB 已超多数端侧设备显存。
6. **cascade 与 depth3x 算力几乎相同**（FLOPs 7323 vs 7290、时延 0.518 vs 0.480），
   但 E5 质量显著更好 → **等算力下级联优于简单加深**（这是 E5 结论的双重支撑）。

#### 2.14a 🔴 海思竞品的 FLOPs **不可测**（只有产物 PLY、无推理代码）

`01_render_case.py` 的 hisi arm 就是直接读 `*_stage1_recentered.ply`，**本机没有它的推理代码**，
两条反推路径都堵死：

- **反推不出 patch/gpp**：高斯数 1,240,064 = **2^10 × 7 × 173**，**不能被 10 整除**
  （每视角 124,006.4），无法按 `patch² × gpp × 10 视角` 分解
- **结构也不同**：海思 PLY 是 **SH degree 3**（45 个 `f_rest_`），FineSplat 系全是 **degree 1**（9 个）

**正确做法**：表格里 patch/gpp/token 标「—」，FLOPs 与参数量标「**不可测**」，
脚注写明上面两条原因。**绝不留空、绝不瞎填**——高斯数 1,240,064 是实测值，正常填。

#### 2.14b 做 FLOPs / 规格类表格页的版式（48/55 号 `build_flops`）

- **用 `<Table>`，不要条形图**（2026-12-14 峰哥否掉条形图）：多组数值接近时条形长度无区分度，
  却占掉多行；而 token/高斯数/参数量这些「解释机制的关键列」根本放不进条形图。
  八列同屏 + 「相对基准」一列直接把结论摆在表里。
- 🔴 **行序按「演进时间顺序」，不要按算力排**（2026-12-15 峰哥改，原按 GFLOPs 升序被否）：
  - **理由**：按算力排出来是「224² 原版 → 448² 对照 → B003 → B001 → B002」这种顺序，
    **读不出演进关系**，读者得自己找哪行是哪一代；而且与 PPT 其它页
    （视频页、卡片页的 `hisi → fs224 → fs448 → b002 → b003 → b004`）**顺序不一致**，
    跨页对照时要重新找位置。
  - **正确顺序**：海思（起点/基准）→ 官方原版 224 → B001 448 → B002 896 → B003 → B004。
  - **对照组单独放最后并标灰**：像 `p8/gpp16` 这种「为解释某一行而设的人工对照」
    **不在时间线上**，混进去会误导；名字后加「（人工对照）」标注、整行灰字。
  - 🔴 **基准行用 `body_rows.insert(1, ...)` 插到表头后第一行，不要 `append`**
    —— 追加到末尾会让时间线断掉。
  - 副标题同步写「按演进时间顺序（与视频页 arm 顺序一致）」，别留「按 GFLOPs 升序」这种旧文案。
- **第一列必须注明输入分辨率**：`p4/gpp4` 在 224²/448²/896² 三档都出现，
  只看 patch/gpp 分不清是哪一档。
- **规格表要带「时延(s)」「显存GiB」两列**（2026-12-17 峰哥要求）：只放 FLOPs
  看不出端侧可行性 —— B002 的 164 TFLOPs 与 16.6 GiB 显存才是它真正的门槛。
  口径见 §2.14c，数字从 json 现算（`r['fwd_sec']` / `r['mem_gib']`），缺字段时显示 `nan`
  而不是崩。海思行两列标「不可测」（它没有推理代码，见 §2.14a）。
  ⚠️ 列变多后**字号要降**（13 → 12）防溢出；11 列时表格宽 870pt 仍安全。
- **数字全部从 json 现算，不写死**：重跑 50/51 号后 PPT 自动跟着变。
  `--flops` 缺省时跳过该页、不阻断主流程。
- DSL 写法（仓内 09 号已验证）：`<Table cells={[[{text, textStyle, cellStyle}, ...]]}>`，
  `defaultCellStyle` 里写 border 四边；`defaultTextStyle` 设 `textAlign: 'center'`。
- 🔴 **字体坑（踩过两次）**：微软雅黑**缺上标字符与 emoji**：
  - `2¹⁰` → `Font Microsoft YaHei lacks characters: ⁰` → 改写 `2^10`
  - `⚠️` → `Font Microsoft YaHei lacks characters: ⚠️` → 改文字表述
  - **实测可用**：`★` `▲` `×` `²` `³`；**不可用**：`⁰` `⚠️`
  - 经验：**DSL 体内只用 ASCII + 常见中文标点**，要装饰符号先实测。
- 🔴 **图内文字不要用 Markdown 语法**（54 号踩坑）：卡片文字里写 `**不可归因于深度**`，
  星号**不会被解析、会原样显示出来**。PIL 画的图与 DSL 都是纯文本，没有 Markdown 渲染。

---

#### 2.14c 🔴 计时口径：四条缺一不可，否则跨配置不可比（2026-12-17 峰哥定）

50 号对每个配置实测 `fwd_sec` / `mem_gib`，写进 `flops_patch_gpp.json`
（json 里带 `timing_convention` / `mem_convention` 字段）。**口径必须固定**：

| # | 规则 | 违反会怎样 |
|---|---|---|
| 1 | **只算纯前向**，不含建模型与灌权重 | 那是**一次性约 48 s**，会把 0.2 s 的配置差异**完全掩盖** |
| 2 | **预热 1 次**后再测 | 首次含 CUDA kernel JIT / autotune，明显偏慢 |
| 3 | 跑 3 次取平均，**前后各 `torch.cuda.synchronize()`** | 不同步测的是**排队时间**不是实际执行时间 |
| 4 | 显存用 `max_memory_allocated`，**每配置测完 `reset_peak_memory_stats`** | 不 reset 会**互相污染**（前一配置的峰值被继承） |

**实测踩过的坑**：43 号每例起独立进程，从文件时间戳算出的「每例 25.6 s」
**看起来 B003 与 E5 耗时完全一样** —— 实际是 48 s 的加载把 0.2 s 的差异摊平了。
**只有单进程内连续推理才看得出真实差异**。所以时延一律看 50 号的 `fwd_sec`，
不要用「跑完 N 例的总墙钟 ÷ N」。

**为什么时延与 FLOPs 可以同口径**：时延只取决于**形状**，与权重数值无关。
B001/B002 的 pt 权重已不在（B002 只剩 ONNX），但用同一 2Xplat 架构构造测时延
**完全等价** —— 这与 FLOPs 表是同一套构造方式，两列可以直接并排。

> ⚠️ **时延数字是单卡 3090 的实测**，端侧芯片的相对比例会不同（尤其 B002 那种
> 16.6 GiB 的情况）。给端侧选型时**显存这一列比时延更有参考价值**。

### 2.15 🔴 B004（depth3x，已判负归档）与 E5（cascade）的接入要点

#### 2.15a E5 cascade（当前有效，2026-12-16）

**推理必须设 `HISI_B200_ENTRY=cascade`** —— 70 号按它选注册器（`12b_register_cascade_model.py`
注册 `CascadeTwoExpert`，内部已调 12 号注册 KC，两者共存不覆盖）。**不设就会用 KC 构造，
602 个 `m1./m2./m3.` 键全部 unexpected 被硬门拦**（这正是防护，别用 `ABC_ALLOW_UNEXPECTED=1` 绕过）。

```bash
HISI_B200_ENTRY="cascade" \
CKPT=".../B004-ABLATION_448_P8_GPP64_CASCADE/ckpt_0000000000080000.pt" \
CONFIG="$MC_DIR/finesplat/configs/stage1/exp448_p8_gpp64_cascade.yaml" \
OUT_ROOT=".../b005_e5_80k" LABEL="b005_e5_80k" \
  bash 43_batch_b003.sh
```

**E5 ckpt 结构**（与 B003/B004-depth3x 都不同）：顶层**只有 `ema`（689 键）**；
`m1`/`m2`/`m3` 各 229 键（每段 2/4/8 层）+ `proj12.weight` + `proj23.weight`。
推理 `missing=0`、unexpected=198（3×66 个 `loss_computer`，级联段前缀，70 号白名单已支持）。

**50 号测 FLOPs 要传注册器类型**：CONFIGS 第 8 项 `reg_kind="cascade"` → 走 12b。
**层数字段必须按架构区分**：cascade 的 yaml 里 `stage*_nlayer` 仍是 2/4/8（**每段**），
直接读会写成「2/4/8」与 E3 无法区分 → 代码里按 `reg_kind` 输出「2/4/8 ×3段」。

**实测（2026-12-16，34 例）**：E5 **23.6888 dB**，vs B003 **+0.1461**（t=+7.16，
33/34 胜，CI 不含零 → 显著）。参数量 724.20 M、FLOPs 7323.38 G。

> ✅ **E5 与 B003 同为 80K → 同步数对比**，差异可干净归因于级联架构
> （depth3x 那版 B004 只有 40K，步数混淆无法归因，见 §附 第 3 条陷阱）。
> **cascade 与 depth3x 的 FLOPs 几乎相同**（7323 vs 7290，差 0.5%），参数量 cascade 更大
> （724.20 vs 470.39 M，1.54×），但质量 cascade 显著更好 → **等算力下级联优于简单加深**。

#### 2.15b B004 depth3x（已判负归档，仅留档）



**推理**（`43_batch_b003.sh` 全部参数可覆盖）：

```bash
CKPT=".../B004-.../ckpt_0000000000040000.pt" CONFIG="$MC_DIR/finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml" OUT_ROOT=".../b004_e4_40k" LABEL="b004_e4_40k"   bash 43_batch_b003.sh
```

**渲染**：`B003_ROOT` 只是「PLY 根目录」env 的历史命名，**传 b004 目录即可**：

```bash
B003_ROOT=".../b004_e4_40k" ARM="b004_e4_40k" CONFIG=".../exp448_p8_gpp64_depth3x.yaml" SAVE_RENDER=1   python 44_render_b003_704.py
```

**三个必须知道的点**：

1. **CONFIG 必须传 depth3x yaml**（6/12/24 层）。传错时 70 号硬门会拦，别用
   `ABC_ALLOW_UNEXPECTED=1` 绕过 —— 那正是防护。
2. **B004 的 ckpt 顶层只有 `ema`（453 键）、没有 `model` 键**，与 B003
   （`model`/`ema`/`optimizer`/`lr_scheduler`）不同。`build_model` 用
   `ck.get("ema", ck.get("model", ck))` 能正常取到，不是问题，但别按 B003 的结构去判。
3. 🔴 **70 号的 unexpected 硬门有 bug，已修**（2026-12-15）：硬门注释写「合法场景
   unexpected 恒为 0」，**但 `model.py:775-777` 只有 `not inference_mode` 才构造
   `loss_computer`** → 推理模式下 ckpt 里的 `loss_computer.*`（66 键）**必然** unexpected。
   B003 当初也是这 66 键且结果正确。已加 `loss_computer` **精确白名单**
   （不是全局放行），其余模块仍硬拦。

**相机**：B004 与 B003 同在 2Xplat 归一化系，26 号共用 `_b003_c2w_intr()`，
但 **yaml 要用 `FLOP_CONFIG` env 覆盖成 depth3x**（否则 `scene_scale` 等键取基线值）。
两个 yaml 的 `scene_scale` 都是 1.0、裁剪方式相同，实际不受影响，但别依赖这点。


## 3. 评测口径

### 3.1 PSNR 评的是「输入视角自身」，不是 held-out

主榜口径：10 个输入位姿各渲一次，与对应输入图算 PSNR，逐视角取算术平均。

⚠️ **与 FineSplat 官方 `metric_utils.py` 不同** —— 官方评的是**留出视角（target）**，本项目评**输入视角（context）自身**（自一致评测）。两者不可混谈，对外必须标注是哪一种。

留出视角评测用 `finesplat/11c_infer_heldout.py`。

### 3.2 背景合成：alpha 手工合成白底

```python
img = rgb + (1.0 - alpha) * 1.0    # 手工合成
# 不用 gsplat 的 backgrounds 参数
```

整图口径含约 4.6% 白底惩罚（Roadmap 第 2 项要做 mask 内 PSNR）。

### 3.3 SH 系数：这批 PLY 存原始系数

`f_dc` / `f_rest` **不做** `0.5 + C0·x` 变换，`opacity` 是普通 logit，不是 sigmoid 后的值。

> 这是 2026-12-02 的重大更正点 —— 之前按标准 3DGS 约定读，多加了 `0.5`，导致结论差 10.9 dB。**接新数据源时先验证这一条。**

### 3.4 alpha 均值要看，不能只看 PSNR

`case6` 原版只有 16.99 dB，根因**不是模糊而是覆盖塌陷** —— alpha 只有 **0.792**（其他 case 通常 >0.95）。448 恢复到 0.936 后得 25.87 dB（+8.88 dB）。

**这类单例大幅波动要单独说明原因**，否则容易被当成「模型变强了」的普适证据。判据：`alpha_mean` 明显低于 0.95 就该查覆盖。

补一个全局观察：三方 alpha 均值为 海思 **0.9998** / 原版 **0.9539** / 448 **0.9813**。448 不仅 PSNR 高，**覆盖率也更接近海思** —— 说明 448 的增益不只是「分辨率高所以细节多」，还包含「生成的高斯更少落空」。这两件事在报告里应分开说。

🔴 **2026-12-13 提醒：自己导出的 PLY 算 alpha 前先确认 opacity 口径。**
本节上面三个数来自**海思/官方 PLY**（标准 logit 语义，`sigmoid(opacity)` 即可），不受影响。
但用 `finesplat/71_export_abc_ply.py` 从 2Xplat ckpt 导出的 PLY，opacity 是
**SH 系数**，native 渲染链路为 `sigmoid(C0 × opacity)`（`model.py:997-1000`，
SH 即使 0 阶也乘 DC 常数 C0=0.282095）。71 号曾漏乘 C0 → alpha 低估 2~16000 倍
（logit=−8.25 时 0.0889 vs 0.00026，差 340×）→ PLY 渲染发白。**已在 892e77f 修复**。
判据：同一 ckpt 的 native forward 渲染 std 应与 PLY 渲染 std 同级；
若 PLY 明显偏低，先查 opacity 口径，别急着归因模型退化。

---

## 4. 视频与 PPT

### 4.1 视频能嵌 PPT —— 用 `python-pptx`，不是 `slidep`

⚠️ **我曾错误断言「PPT 放不了视频」，是错的。** `slidep` 的 CLI 不做，但 `python-pptx` 的 `add_movie()` 可以，参照 `depth_pro_2/build_video_results_ppt.py`。

```python
slide = prs.slides[case_pages[case]]          # ← 必须挂在已有页上
slide.shapes.add_movie(
    str(mp4), Pt(x), Pt(y), Pt(w), Pt(h),
    poster_frame_image=str(png),              # 封面帧
    mime_type="video/mp4",
)
```

**三个必坑**：

1. **必须挂在 slidep 已生成的 case 页上，不能 `add_slide()` 新建再重排** —— 否则「文字页」和「视频页」会拆成两批，视频全跑到末尾空白页
2. **`slidep` 在 Python subprocess 里跑不了** —— `which slidep` 拿到的是 bash shim，`CreateProcess` 报 WinError 2。真入口：`<node目录>/node.exe node_modules/@tencent/slidep/dist/index.js`
3. **`slidep screenshot` 不渲染 video 形状** —— poster 不画，截图里看不到视频。**验证必须用 PowerPoint COM 导出**，否则会误判「视频丢了」

### 4.2 编码用 CRF，不要恒定码率

⚠️ **PPT 体积失控的元凶。** 原来用 `bitrate="8M"`，102 个视频共 918 MB（占 PPT 的 94%）。

3DGS 渲染画面平滑、帧间连贯，8 Mbps 有约 9 倍冗余。实测（704²/24fps/109 帧）：

| 编码 | 体积 | video-PSNR |
|---|---|---|
| 8 Mbps 恒定 | 9.02 MB | 基准 |
| **CRF 20（推荐）** | **0.78 MB** | **39.89 dB** |
| CRF 18 | 0.99 MB | 40.43 dB |

取 CRF 20：PPT **972 MB → 291 MB**，视频自身失真 39.9 dB 远高于肉眼可辨阈值，也远高于需要判读的 PSNR 差距（约 1.7 dB）。

> 已有帧目录时，用 `30_reencode_videos.py` 就地重编码，**不必重跑 3D 渲染**（8 分钟搞定 102 个）。

### 4.3 三列 / 四列并排的坐标必须反解，不能拍脑袋

⚠️ **另一个实际翻车点。** 曾用 `XS=[12,338,664]` + 宽 318，第三列右缘 = 982pt，**超 960 画布 22pt**，正面被裁掉。

正确做法是按约束反解：

```
三列：3W + 2×gap + 2×margin = 960
      取 margin=16, gap=10  →  W = 302.67
      XS = [16, 328.67, 641.33]   右缘 944

四列：4W + 3×gap + 2×margin = 960
      取 margin=16, gap=12  →  W = 223.00
      XS = [16, 251, 486, 721]    右缘 944
```

**四列 vs 2×2 的取舍**（四条 704² 方形视频，实测两种解）：

| 排法 | 约束 | 单格边长 |
|---|---|---|
| 一行四列 | 宽度绑定：`4W+3gap+2margin=960` | **223 pt** |
| 2×2 | 高度绑定：`2H + gap ≤ 540 − 页眉 − 页脚` | 205 pt |

一行四列更大，且四臂同视角可横向连读 —— 四臂对比的叙事本来就是「海思 → 224 → 448 → 896」
逐级增训，横向读得通顺；2×2 会拆成 Z 字。

**四列时底部空出的 213pt 只放一行文字**（PSNR 极差 + 坐标系说明），
不要再贴静态帧拼图 —— 见 §4.6。

**体检方法**（比肉眼看图可靠）：遍历所有页所有 shape，`left + width > slide_width + 0.5` 即超界。

### 4.3b slidep 6.x 移除了 `upsert-dsl`

旧脚本（29 号）用 `slidep upsert-dsl <pptx> --dsl-file <f> --strict-resources`，
**6.17.0 已删掉该子命令**，报 `Unknown command: upsert-dsl`。改用：

```bash
slidep page append <pptx> --dsl-file <f>        # 追加
slidep page replace <pptx> --page-index N --dsl-file <f>
```

⚠️ `page append` **写入前强制跑 lint**（`lint.ok === true` 才落盘），
DSL 有任何语法/资源问题都整体失败，错误在 stdout 的 JSON 里 —— 不再有 `--strict-resources` 开关可调。

### 4.4 DSL 画布 ≠ 成品坐标

`slidep` 的 DSL 是 1280×720，但**成品实测 960×540 pt**（×0.75）。`add_movie` 吃的是成品 pt 坐标，所以 DSL 里的 x 必须乘 0.75。

### 4.5 轨迹口径（主观指标）

沿用 `finesplat/67_render_stage1_video.py` 的开链轨迹：

- 10 个 context 机位串成**开链**，Catmull-Rom 位置 + SLERP 朝向
- 端点复制切线，**不闭环**
- 24 fps，每段 12 帧 → 109 帧，正放倒放拼成 **217 帧**
- 渲染 704×704

**每个 arm 用自己坐标系下的 c2w 建轨迹**（见 §1.1），视觉上等价（同批机位、同插值规则），但各自在自己的系里。

### 4.6 case 页只放视频，不要再叠静态帧拼图

⚠️ **2026-12-12 峰哥明确否掉的做法，别再犯。**

我曾给 case 页加了「底部静态对比带」（GT + 四臂 view_00 横排，`41_make_fourway_case_strip.py`），
理由是「视频是运动画面，糊边/重影/条带在动态里判读不出来」—— **理由本身成立，但载体选错了**：

- 一页变成**上下两排一样的图**（上面四段视频就是这四个算法的画面，下面再贴四张同视角静态帧），
  内容重复，读者要在两排之间做无意义的对应
- 四个视频被迫压到 179pt 见方（原来可 223pt），细微信号反而更难看

**正解**：case 页只放一行四列视频、铺满（W=223），下方只留**一行文字**汇总
（本页 PSNR 极差 + 坐标系等价说明）。

需要静态帧举证某个具体退例时，**单独出图**，不要塞进 case 页。例如 case31 的 896 条纹拖影：
`figures_fourway/_cmp_case31_v00.png`（GT / 896 / 448 / 224 / 海思 五图横排）——
这张图在口头/文档里引用，不占 PPT 页面。

> 41 号脚本保留（它产出的静态带仍是**独立举证材料**，成本低），但 PPT 不再引用它。

### 4.6b 🔴 对比表的行序：按演进时间顺序，不要按数值排（2026-12-15 峰哥定）

**这是一条通用版式原则，不只针对 FLOPs 表。** 任何「多个 arm / 多代配置」的对比表都适用。

| 排序方式 | 结论 |
|---|---|
| 按数值（FLOPs / PSNR / 参数量）升/降序 | ❌ 读不出演进关系，读者要自己找哪行是哪一代 |
| **按演进时间顺序** | ✅ 与视频页、卡片页的 arm 顺序一致，跨页对照不用重新找位置 |

**具体做法**：

1. **顺序跟着 PPT 其它页的 arm 顺序走**（`hisi → fs224 → fs448 → b002 → b003 → b004`），
   不要另起一套。跨页一致性优先于「让数值好看」。
2. **基准行放第一行**（海思是竞品基准 / 起点），用 `insert(1, ...)` 而不是 `append`。
3. **人工对照组单独放最后并标灰** + 名字后加「（人工对照）」。
   判定标准：**它是否在真实演进时间线上**。像 `p8/gpp16` 这种「为解释某一行而设的
   对照」不在时间线上，混进去会被误读成一代产品。
4. **副标题写清排序依据**（「按演进时间顺序（与视频页 arm 顺序一致）」），
   别留「按 GFLOPs 升序」这类旧文案——排序改了文案没改会自相矛盾。

**为什么不能按数值排**（实测例子）：六方 FLOPs 表按算力排出来是
「224² 原版 → 448² 对照 → B003 → B001 → B002 → B004 → 海思」，这个顺序里
B001 排在它自己的增训后代后面、海思垫底，演进链完全断了。

> 相关：具体到 FLOPs 表的版式见 §2.14b；「同名不同义」陷阱见 §附。

### 4.7 图片资源的路径必须绝对且 `.resolve()`

凡是用 `<Image src="...">` 的地方，必须传**绝对路径**，
且 Windows 下要 `Path(...).resolve()` —— slidep 会对相对路径做二次拼接，拼出 `.../assets/assets/...` 然后报资源缺失。

---

## 5. 环境

### 5.0 统一入口：`00b`（自检）+ `00c`（WSL 运行）

**先跑自检，再跑任何东西：**

```bash
MSYS_NO_PATHCONV=1 wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/hisilicon_bench/00b_check_env_wsl.sh
```

它逐项报告：两个 env 的 `cuda_runtime_api.h` 有无、torch/gsplat/imageio 是否可导入、
ffmpeg 是否可用、CUDA 是否可见、中文字体是否在位。**§5.1–§5.6 的坑它全能提前发现。**

全流程（WSL 侧）：

```bash
MSYS_NO_PATHCONV=1 wsl -d Ubuntu2404 -- \
  bash /mnt/c/code/media_code/hisilicon_bench/00c_wsl_run.sh <step>
# step ∈ check | render896 | video | stats | figs | strip | all
```

> 这两个脚本存在的原因：2026-12-12 之前的正确调用方式只存在于 **被 gitignore 的 `.tmp_diag/`** 里，
> 换人换天重跑就得靠翻临时文件考古。入口一旦固化进仓库，就不会再"上次明明是这么跑的"。

### 5.1 `CUDA_HOME` 指错 env → gsplat JIT 失败并被层层包装

`bash -lc` 不激活 conda 时 `nvcc`/`gcc` 都不在 PATH，gsplat 把 `_C` 置 None，最终表现为：

```
AttributeError: 'NoneType' has no attribute 'CameraModelType'
```

但 **`CUDA_HOME` 指向的 env 没有 `include/cuda_runtime_api.h` 时，报错完全不像这么回事**（2026-12-12 实测）：

```
ImportError: cannot import name 'csrc' from 'gsplat'
→ 再被包装成 _jit_compile() missing 2 required positional arguments
```

真正的根因（埋在 gsplat 的构建日志里，表层的 `ImportError` 与之毫无相似之处）：

```
c10/cuda/CUDAStream.h:3:10: fatal error: cuda_runtime_api.h: No such file or directory
```

两个 env 的头文件布局**不一样**，这是必须跨 env 混搭的真正原因：

| 需要的资源 | `vggt_human` | `finesplat` |
|---|---|---|
| `include/cuda_runtime_api.h` | ✅ 有 | ❌ **没有**（只在 `targets/x86_64-linux/include/`） |
| gsplat 预编译缓存 `.cache/torch_extensions/py310_cu121` | ✅ 12-10 编好 | ❌ 无，须现场 JIT（而 JIT 又缺头文件 → 死循环） |
| `imageio` / `imageio_ffmpeg` | ❌ 无 | ✅ 有 |
| torch | 2.5.1 | 2.8 |

**诊断方法（30 秒，别再靠读长日志猜）：**

```bash
ls "$HOME/miniconda3/envs/<env>/include/cuda_runtime_api.h"   # 有 → 可作 CUDA_HOME
```

### 5.2 视频链路必须「跨 env 混搭」，不是单一 env

26/37 号视频脚本要同时满足「gsplat 能 JIT」+「imageio 能编码」，**没有任何单一 env 同时具备两者**（见 §5.1 表）。正确写法是 python 与 CUDA_HOME 分别指向不同 env：

```bash
# ✅ 已验证可跑（2026-12-10 与 2026-12-12 两次实测）
PY=$HOME/miniconda3/envs/finesplat/bin/python        # 提供 imageio + torch
export CUDA_HOME=$HOME/miniconda3/envs/vggt_human    # 提供 cuda_runtime_api.h + 编译缓存
export CC=x86_64-conda-linux-gnu-gcc
export CXX=x86_64-conda-linux-gnu-g++
export PATH=$HOME/miniconda3/envs/vggt_human/bin:/usr/bin:/bin
$PY 26_render_threeway_video.py ...
```

**环境分工总表：**

| 用途 | python | CUDA_HOME |
|---|---|---|
| 704 PSNR 渲染（25/36 号，不写 mp4） | `vggt_human` | `vggt_human` |
| 轨迹视频（26/37 号，要写 mp4） | **`finesplat`** | **`vggt_human`** |
| 出图（39/41 号，纯 PIL） | `vggt_human` 即可 | 不需要 |
| PPT 构建（40/42 号） | 本机 Windows python | 不需要 |

### 5.3 `${VAR:-default}` 会把错误默认值藏很久

```bash
export CUDA_HOME="${CUDA_HOME:-$HOME/miniconda3/envs/finesplat}"   # ❌ 默认值是错的
```

**危害机制**：只要调用方（wrapper 脚本）事先 `export CUDA_HOME=...` 覆盖了它，默认值就永远不生效，错误也就永远不暴露。12-10 是靠手写 wrapper 里显式 export 才侥幸跑通；12-12 换成不设该变量的全量 wrapper，**错误默认值第一次真正生效就崩了**。

修法两条同时做：
1. 默认值必须写成**已验证正确**的那个（视频链路：`vggt_human`）
2. 脚本开头加**前置断言**，而不是信任默认值：

```bash
if [ ! -f "$CUDA_HOME/include/cuda_runtime_api.h" ]; then
    echo "❌ CUDA_HOME=$CUDA_HOME 缺 include/cuda_runtime_api.h（gsplat JIT 会失败）" >&2
    echo "   视频链路正确写法见 BENCHMARK_PLAYBOOK.md §5.2" >&2
    exit 1
fi
```

### 5.4 `wsl.exe` 会吃掉 shell 变量

```bash
# ❌ 这样写 D 变量会被 wsl.exe 预展开，打印为空 / 路径错乱
wsl -d Ubuntu2404 -- bash -c 'D=/mnt/d/xxx; ls $D'

# ✅ 写成脚本文件再执行
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/xxx.sh
```

Git Bash 侧还要加 `MSYS_NO_PATHCONV=1`，否则 `/mnt/d/...` 会被改写成 `C:/Program Files/.../mnt/d/...` 且**静默写出**。

### 5.5 PIL 字体：WSL 里不能用 figkit 的 `font()`

`figkit/figlib.py` 把字体路径硬编码成 `C:/Windows/Fonts/msyh.ttc`，在 Linux 下这个路径不存在，PIL 直接抛：

```
OSError: cannot open resource
```

WSL 里要自带候选链（39/41 号脚本各自带了一份）：

```python
cands = ["/mnt/c/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyh.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
```

### 5.6 ffmpeg：`pip install imageio --no-deps` 会漏掉编码器

`--no-deps` 装上 imageio 但没装 `imageio_ffmpeg`，`get_writer()` 报找不到 ffmpeg 插件。必须：

```bash
pip install imageio imageio-ffmpeg      # 不要加 --no-deps
```

---

## 6. 接新算法时的检查清单

照这个顺序走，每步都有可观测的判据，不要跳步。

### 阶段 A：先确认能渲出正确的图（不急着算分）

- [ ] **坐标系统一了吗？** 新 PLY 在哪个系？和哪套相机匹配？
      → 判据：渲一张图，**主体可见且构图与输入图接近**。画面只有背景 = 坐标系错。
- [ ] **内参缩放了吗？** 渲染分辨率 ≠ 模型输出分辨率时，`fx/fy/cx/cy` 要乘 `S/base`
      → 判据：主体不偏移、不缩放错。
- [ ] **PLY 字段约定对吗？** SH 是否原始系数？opacity 是 logit 还是概率？
      → 判据：颜色正常（不是灰白/过曝）。读错 SH 会差 10 dB 以上。

### 阶段 B：口径对齐

- [ ] **位姿来源**：一律 `gt_pose_gt_intr` + 竞品 JSON（若新算法不支持，必须单独标注，不能混入主榜）
- [ ] **Stage 数**：只跑 Stage-1；若算法强制多阶段，需证明附加阶段是恒等或有单独说明
- [ ] **输入分辨率**：用它原生的，不要拉齐
- [ ] **渲染分辨率**：强制 704×704
- [ ] **评测视角**：输入视角自身（自一致），不是 held-out

### 阶段 C：跑全量并体检

- [ ] **高斯数是否合理？** 与分辨率/patch 数是否对得上（448² 应是 224² 的 4 倍）
- [ ] **alpha 均值是否正常？** <0.95 的 case 单独查覆盖塌陷
- [ ] **是否有异常单例？** 差值 >5 dB 的 case 必须解释原因，不能只报均值
- [ ] **显著性检验做了吗？** 34 例配对，用 bootstrap CI + 配对 t，别只报均值差

### 阶段 D：出报告

- [ ] **三件事必须一起说**：渲染分辨率、输入分辨率、评测视角口径
- [ ] **高斯数是分辨率副产物**这句要写
- [ ] **失败 case 单独列**，不藏在均值里

---

## 7. 已知的口径敏感性（引用数字前先看这个）

这些是本项目实测出来的「同数据不同算法得不同结论」的地方，引用时必须带限定：

| 现象 | 数据 | 影响 |
|---|---|---|
| 渲染分辨率 | case6 同 PLY：224²→23.98、448²→19.24、704²→16.99 | **224→704 掉 7 dB**，跨分辨率绝对不可比 |
| 位姿来源 | 竞品 22.058 / SfM 21.679（32 例）/ DA3 20.794 | 均值差最大 1.26 dB，比部分模型差距还大 |
| ctx 视角数 | 6 图比 10 图 +0.270（p=0.060） | 视角少反而略好，但 704 抽样下 +0.196（p=0.518 不显著） |
| group_size（MVP） | input 口径 gs1>gs2>gs4>gs8 单调；held-out 口径 gs4 vs gs2 仅 +0.06 | **两种口径方向相反** |
| 最差视角剔除 | s1_sfm 22.387 反超 s1_p 21.953 | 口径敏感性注记，不替代主口径 |

---

## 8. 待办 / 已知缺口

1. ⬜ **`~/repos/FineSplat` 本地补丁未整理成 patch**（见 §2.4）—— 重跑前必须处理
2. ⬜ mask 内 PSNR（当前整图含 4.6% 白底惩罚）
3. ⬜ 第三方 PLY 对齐校验器
4. ⬜ held-out 新视角口径（需竞品用统一子集重跑）
5. ⬜ 尾部退化复盘：case12（SfM −4.60）、case19（单视角塌陷 10.33）、case6（近纯旋转 SfM 仅注册 2/10）
6. ⬜ **B003 的高斯尺度语义未确认**（2026-12-14）：`load_ply` 取 exp 后各向异性中位数
   达 10³ 量级（正常 3DGS 应为个位到几十），B002 也有同样现象。**查清前不要用它下任何结论。**
7. ⬜ **B003 的 `official` 口径在海思 10 帧上与 `self` 完全相同**（见 §2.9），
   要判几何作弊必须在帧数 ≥41 的场景（黄区 dl3dv_960_fs）上另跑。

---

---

## 9. E6-2 系（768²/p8/gpp16）权重在海思 v2 上的标准评测流程（2026-12-30 补）

> 适用于 768² / patch 8 / gpp16、bias 谱系 −6.9 / −2.0 的 E6-2 家族权重（A1 / A2 / B1–B4 / A5 / …），
> 在本机 WSL + RTX 3090 上执行。一套完整评测 = ①34 例重建（self PSNR@704 + PLY）②海思 v2 几何闸门
> （91 一致性 + 71 分布）③登记进汇总。口径：**输入 10 视角自一致（self）、整图 PSNR、alpha 白底、渲染 704×704**；
> 与主榜其它 768 arm 可比，与 held-out / 448 口径不可混。

### 9.1 权重准备

- 只用 **77 号导出的 EMA-only pt**：`77_export_eval_ckpt.py --ckpt <ckpt_formal/ckpt_xxx.pt> --out-dir <...>`；
  放 `D:\dataset\模型结果\<实验编号>-<规格>\`（如 `E6-2-A5-ABLATION_768_P8_GPP16`）。
- 本机先校验 sha256 与 `SHA256SUMS`。**不同实验的导出 pt 大小可能不同**（B1/A5 = 1,533,038,700 B，B3/B4 = 1,533,020,799 B）——
  按服务器 `stat -c %s` 的实测大小，不要沿用别的实验的常量。
- 配置统一用 `finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml`（bias −6.9 / −2.0）；非 E6-2 系（如 E8-1-A2 40K）用它自己的训练 yaml。
- 快检：`torch.load(ckpt)["ema"]` 应为 229 键；70 号硬门应 `missing=0 unexpected=66`（全是 `loss_computer`，白名单内）。

### 9.2 第一步：34 例重建（self PSNR@704 + PLY + 拼图）

WSL 下执行（RTX 3090 约 8 分钟 / 34 例，单 case 约 20 s）：

```bash
cd /mnt/c/code/media_code

# 冒烟：先跑 case1
CASES='case1' \
CKPT='/mnt/d/dataset/模型结果/E6-2-A5-ABLATION_768_P8_GPP16/ckpt_0000000000060000.pt' \
CONFIG='/mnt/c/code/media_code/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml' \
IN_RES=768 TGT_RES=704 \
OUT_ROOT='/mnt/d/output/results/hisilicon_bench/e6_2_a5_60k' LABEL='e6_2_a5_60k' \
bash hisilicon_bench/43_batch_b003.sh

# 全量 34 例（去掉 CASES；已有结果的 case 自动跳过；FORCE=1 重跑）
CKPT='/mnt/d/dataset/模型结果/E6-2-A5-ABLATION_768_P8_GPP16/ckpt_0000000000060000.pt' \
CONFIG='/mnt/c/code/media_code/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml' \
IN_RES=768 TGT_RES=704 \
OUT_ROOT='/mnt/d/output/results/hisilicon_bench/e6_2_a5_60k' LABEL='e6_2_a5_60k' \
bash hisilicon_bench/43_batch_b003.sh
```

- 43 号内部调 `finesplat/72_rebuild_views.py`（`--in-res 768 --tgt-res 704 --num-input 10 --num-target 10 --ply`，位姿 `cameras_mvp.json`）。
- 每 case 产物：`<label>_caseN_nopose_rec.ply` / `_2x2.png` / `log.log` / `metrics_<label>.json`；
  **case ≥ 10 时文件名是 `<label>_caseN_nopose_re.ply`（72 号截断，正常现象）**。全量应为 34×4 = 136 个文件。
- `LABEL` 约定：小写实验名 + 步数（`e6_2_a5_60k`、`e6_2_b4_8k`）。
- 归档到实验结果：
  `Copy-Item -Recurse -Force D:\output\results\hisilicon_bench\<label> "D:\dataset\实验结果\<实验编号>-<规格>-<步数>K-重建ply"`
  （例：`E6-2-A5-ABLATION_768_P8_GPP16-60K-重建ply`）。
- 统计：读各 `case*/log.log` 的 `self PSNR =`，取 34 例均值（口径见 §3.1）。

### 9.3 第二步：几何闸门（本机只能做海思 v2 的 91 / 71；90 需要 Hypersim GT 深度）

海思 v2 每 case 只有 10 帧：**91 号必须用 `--num-input 8 --num-target 2 --res 768`**（默认 10+10 会全跳过）。
参照臂数据已在 `D:/output/results/hisilicon_bench/gate1_v2/`（`cons91_a..e.json`、`diag_*.json`）。

建符号链接（照 `_e6_2_ckpts/` 现有约定）：

```bash
CK=/mnt/d/output/results/hisilicon_bench/_e6_2_ckpts
A5=/mnt/d/dataset/模型结果/E6-2-A5-ABLATION_768_P8_GPP16
for s in 20000 30000 40000 60000; do
  ln -sfn "$A5/ckpt_00000000000${s}.pt" "$CK/A5_${s}.pt"
  mkdir -p "$CK/d_A5_${s}"
  ln -sfn "$CK/A5_${s}.pt" "$CK/d_A5_${s}/A5_${s}.pt"
done
```

环境（**用 env 的 python 全路径**；不要靠 PATH 里的 `python`，`flashworld/bin` 下那个缺 `easydict`）：

```bash
export CUDA_HOME="$HOME/miniconda3/envs/vggt_human"
export PATH="$HOME/miniconda3/envs/flashworld/bin:$CUDA_HOME/bin:$HOME/miniconda3/envs/finesplat/bin:/usr/bin:/bin"
export CC="$HOME/miniconda3/envs/flashworld/bin/gcc" CXX="$HOME/miniconda3/envs/flashworld/bin/g++"
PY="$HOME/miniconda3/envs/finesplat/bin/python"
MC=/mnt/c/code/media_code; G=/mnt/d/output/results/hisilicon_bench/gate1_v2
CFG=$MC/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml
```

**91 号跨视角一致性**（34 例 × N ckpt，约 45 s / ckpt）：

```bash
cd "$MC"
"$PY" finesplat/91_eval_depth_consistency.py --repo /mnt/c/code/2Xplat \
  --scenes-file /mnt/d/output/results/hisilicon_bench/v2_as_dl3dv/scene_list.txt \
  --cfg "$CFG" \
  --ckpt A5_20000="$CK/A5_20000.pt" --ckpt A5_60000="$CK/A5_60000.pt" \
  --num-input 8 --num-target 2 --res 768 \
  --out "$G/cons91_e.json" > "$G/cons91_e.log" 2>&1
```

输出 `cons91_<tag>.json`：每 ckpt 的 `rows`（34 场景 `cons_absrel` / `cons_p90` / `dist_cv` / `psnr`）与 `summary`；日志末 `E6_CONSISTENCY_EVAL_DONE`。

**71 号高斯分布诊断**（前 6 场景，约 30–60 s / 档）：

```bash
cd "$MC"
"$PY" finesplat/71_diag_gaussian_health.py --repo /mnt/c/code/2Xplat \
  --ckpt-dir "$CK/d_A5_60000" --config "$CFG" \
  --data-list /mnt/d/output/results/hisilicon_bench/v2_as_dl3dv/scene_list.txt \
  --scenes 6 --in-res 768 --tgt-res 768 \
  --out "$G/diag_A5_60000.json" > "$G/diag_A5_60000.log" 2>&1
```

`--ckpt-dir` 是只含一个 ckpt 的目录（symlink 可以）。读数在 `ckpt_diag.timeline[-1]`：
`depth_z_median/p10`、`per_scene[].depth_z.p90` 的均值、`scale_exp_median/p90`、`opacity_alpha_median`。
v2 只有 10 帧 → 窗口被压到 (9,9)，**只用于同口径相对趋势**（例如识别 B2 式 dist 膨胀 / scale 崩塌）。

### 9.4 第三步：登记与汇总（数字全部现算，不手抄）

1. `hisilicon_bench/75_build_eval_summary.py`：
   - `MODELS` 加一行 `("E6-2-A5 60K", "e6_2_a5_60k", "60K", 768, "p8/gpp16", "<备注>")`；备注写清臂的性质（A2 暖启 / V1 / 严格冻结 / 选档）。
   - §4 的 91 表 `order` 列表与 71 表标签元组加入新 label（如 `"A5_60000"`）。不加入 91 表也会被 sorted 附在后面，但 **71 表不会显示**。
2. 跑汇总：脚本里 `R = "D:/output/results/hisilicon_bench"` 是 Windows 路径，WSL 下用 wrapper 把 `"D:/output` 替换成 `"/mnt/d/output` 后 exec（或 sed 到 /tmp 再跑）：
   ```python
   # /tmp/run75.py
   import sys
   p = "/mnt/c/code/media_code/hisilicon_bench/75_build_eval_summary.py"
   src = open(p, encoding="utf-8").read().replace('"D:/output', '"/mnt/d/output')
   sys.argv = [p, "--out", "/mnt/c/code/media_code/hisilicon_bench/EVAL_SUMMARY.md"]
   exec(compile(src, p, "exec"), {"__name__": "__main__"})
   ```
   然后 `cp hisilicon_bench/EVAL_SUMMARY.md "/mnt/d/dataset/实验结果/评测汇总.md"`。
3. `hisilicon_bench/74_e6_2_gate_v2_report.py` 的 `CKPTS` / `RUNS` 加新 label 与 run 目录，可打印 91/71/72 三表 + 配对差（root 指向 `/mnt/d/output/results/hisilicon_bench`）。
4. `hisilicon_bench/EXPERIMENTS.md` 当期「E6-2 分支在海思 v2」表补一行（ckpt / yaml / 均值 / min / max / 产物目录），闸门 bullet 补新数；
   专项实验同时回填到自己的文档（A5 见 `finesplat/E6_2_A5_DATA_DRIVEN_REFINEMENT.md` §11.4）。

### 9.5 常见坑（768² E6-2 系专用）

| 坑 | 表现 / 原因 | 处理 |
|---|---|---|
| 忘设 `IN_RES=768` | 43 默认 448，形状不符或 PSNR 不对 | 显式 `IN_RES=768 TGT_RES=704` |
| 用错 `python` | `flashworld/bin` 也有 `python` 但缺 `easydict` → `ModuleNotFoundError` | 用 `$HOME/miniconda3/envs/finesplat/bin/python` 全路径 |
| 相对路径 | `70/72` 的 `build_model` 会 `os.chdir(repo)`，之后的相对路径找不到 | 路径参数先 `.resolve()` / 写绝对路径 |
| 91 号用默认 10+10 | v2 每 case 仅 10 帧 → 全跳过、0 行 | 必带 `--num-input 8 --num-target 2 --res 768` |
| 把 `nopose_re` 当缺文件 | case≥10 的文件名被截断为 `..._nopose_re.ply` | 正常现象；完整应 34×4=136 文件 |
| 手抄数字进汇总 | 容易抄错 / 与产物脱节 | 改 `75` 后重跑，`EVAL_SUMMARY.md` 与 `D:\dataset\实验结果\评测汇总.md` 同步 |
| 权重大小沿用旧档 | B1/A5 导出 pt 1,533,038,700 B，B3/B4 1,533,020,799 B | 按服务器 `stat -c %s` 实测大小 |
| 把 71 号读数当绝对指标 | v2 只有 10 帧 → 窗口压缩 (9,9)，与训练分布不可比 | 只作同口径相对趋势 |

## 附：脚本索引（按评测流程）

| 步骤 | 脚本 | 说明 |
|---|---|---|
| **环境自检（先跑这个）** | `hisilicon_bench/00b_check_env_wsl.sh` | 逐项报 §5.1–5.6 的坑，30 秒 |
| **WSL 统一入口** | `hisilicon_bench/00c_wsl_run.sh <step>` | `check/render896/video/stats/figs/strip/all` |
| 竞品推理产物 → PLY 推理 | `finesplat/02_run_inference.sh` | `RESIZE`/`CAMERA_MODE`/`STAGE2_STEPS` |
| 448 批量推理 | `finesplat/71_batch_s1_448.sh` | RESIZE=448 + STAGE2_STEPS=0 |
| 统一 704 渲染 + PSNR | `hisilicon_bench/01_render_case.py` | 单 case |
| | `hisilicon_bench/02_run_batch.py` | 全量 34 case |
| | `hisilicon_bench/25_render_448_704.py` | 448 产物渲到 704 |
| | `hisilicon_bench/36_render_b002_704.py` | **896（B002）纯 PLY 渲到 704**，相机复用 fs448 |
| 轨迹视频（3/4/5 臂） | `hisilicon_bench/26_render_threeway_video.py` | 开链 Catmull-Rom + SLERP；`--arms` 控制臂数 |
| | `hisilicon_bench/37_render_fourway_videos.sh` | 四方批处理，旧臂复用帧（109/109 字节一致） |
| | `hisilicon_bench/45_batch_fiveway_videos.sh` | **五方批处理**（含 b003，相机走 2Xplat 归一化） |
| 视频重编码 | `hisilicon_bench/30_reencode_videos.py` | CRF，不重跑渲染 |
| 统计（配对检验） | `31_threeway_1b_stats.py` / `38_fourway_stats.py` / `46_fiveway_stats.py` | bootstrap CI + 配对 t |
| 出图 | `28_make_threeway_figures.py` / `39_make_fourway_figures.py` / `47_make_fiveway_figures.py` | 折线 + 平均卡片 |
| 静态对比带（**仅作独立举证，不进 PPT**） | `hisilicon_bench/41_make_fourway_case_strip.py` | GT + 四臂 view_00；见 §4.6 |
| **FLOPs 实测** | `hisilicon_bench/51_run_flops.sh` → `50_flops_patch_gpp.py` | 五组对照（B001/B002/B003/原版/同高斯数），口径见 §2.14；产物 `flops_patch_gpp.json` |
| FLOPs 页（PPT） | `48_build_fiveway_ppt.py::build_flops()` | 表格版式见 §2.14b；`--flops` 缺省则跳过该页 |
| PPT 构建 | `29_build_threeway_ppt.py` | 三方版 |
| | `42_build_fourway_ppt.sh` → `40_build_fourway_ppt.py` | 四方版，一行四列（223pt） |
| | `49_build_fiveway_ppt.sh` → `48_build_fiveway_ppt.py` | **五方版**，一行五列（179.2pt） |
| | `56_build_sixway_ppt.sh` → `55_build_sixway_ppt.py` | **六方版**（含 B004 depth3x），一行六列（148.7pt） |
| 六方统计 / 出图 | `53_sixway_stats.py` / `54_make_sixway_figures.py` | B004 读 `b004_e4_40k` 目录 |
| 六方视频 | `hisilicon_bench/52_batch_sixway_videos.sh` | 五臂复用 + B004 新渲；相机走 `FLOP_CONFIG` |
| **E5 六方** | `57_sixway_e5_stats.py` / `59_make_sixway_e5_figures.py` | 输出 `sixway_e5.*`，**不覆盖** depth3x 版 |
| | `hisilicon_bench/58_batch_sixway_e5_videos.sh` | 五臂复用 + E5 新渲（相机走 cascade yaml） |
| | `61_build_sixway_e5_ppt.sh` → `60_build_sixway_e5_ppt.py` | **E5 六方 PPT**；表格剔除 depth3x 行 |
| **E7 六方**（第六臂 = E7 opacity loss，结构同 B003） | `62_sixway_e7_stats.py` / `63_make_sixway_e7_figures.py` | 输出 `sixway_e7.*`，不覆盖 E5 版；胜负/显著性从 stats 现算 |
| | `64_batch_sixway_e7_videos.sh` | 五臂复用 + E7 新渲（PLY 根目录 `e7_alpha_bg_80k`，yaml 传 alpha_bg） |
| | `65_patch_e5_to_e7_ppt.py` | **复制 E5 pptx 原地改**（python-pptx，Windows 侧）；slidep 在 WorkBuddy 会话外 401 时的替代路线，见 `EXPERIMENTS.md` 2026-12-17 |
| **E8 五方**（768²/p8/gpp16 的 6K / 10K 两个 ckpt） | `67_fiveway_e8_stats.py` / `68_make_fiveway_e8_figures.py` | 输出 `fiveway_e8.*`；推理走 43 号 override（`IN_RES=768` + `exp768_p8_gpp16_b005_eval.yaml`），渲染走 44 号 |
| | `69_batch_fiveway_e8_videos.sh` | 三臂复用 + E8 两臂新渲（视频页按需，`70 --no-videos` 可跳过） |
| | `70_patch_e7_to_e8_ppt.py` | **复制 E7 pptx 改五方**（六列→五列，python-pptx）；`--no-videos` 只留 6 页静态版 |
| **新位姿（v3_accpose）** | `71_build_accpose_dataset.sh` | 同事重估的位姿（只有 6/34 例实质变化）硬链接成 v3 副本 + 重生成 `cameras_mvp.json`；给需要新位姿的臂传 `DATA_ROOT=<v3>`。海思 PLY 是旧位姿重建的，**不能**换新位姿渲（case12 23→14 dB） |

### 主榜 / 四方榜 / 五方榜 / 六方榜的口径差异（别混用）

- **主榜**（`summary_hisi.csv` / `summary_fs_s1_p.csv`）：2026-12-02 定稿，`01_render_case.py` 产物
- **四方榜**（`fourway.csv`）：`38_fourway_stats.py` 合成，hisi/fs224 读主榜 CSV，fs448/b002 读各自 `render704/psnr.json`
- **五方榜**（`fiveway.csv`）：`46_fiveway_stats.py` 在四方榜基础上加 b003（读 `b003/<case>/render704/psnr.json`）
- **六方榜**（`sixway.csv`）：`53_sixway_stats.py` 在五方榜基础上加 b004
  （读 **`b004_e4_40k`**/<case>/render704/psnr.json —— 目录名不是 `b004`，见 §2.15）
- 四者**同一口径**（704² + 10 视角自一致），数字逐位吻合；但后加的 arm 的 `psnr.json`
  少存了 median/min/max，需要分位数时回主榜脚本重算

### 🔴 五方榜新增的两条「同名不同义」陷阱（2026-12-14）

1. **b002 与 b003 高斯数都是 2,007,040 —— 巧合，不是同一配置**

   | arm | 配方 | patch 网格 | 每视角 | ×10 视角 |
   |---|---|---|---|---|
   | b002 | 896²/p4/gpp4 | (896/4)² = 50,176 | ×4 = 200,704 | 2,007,040 |
   | b003 | 448²/p8/gpp64 | (448/8)² = 3,136 | ×64 = 200,704 | 2,007,040 |

   分辨率减半被 gpp 放大 16 倍恰好抵消。**对外必须写明**，否则会被读成「b003 也是靠分辨率刷高斯」。

2. **b003 与 fs448 输入分辨率都是 448 —— 但配方不同**

   fs448 是 p4/gpp4，b003 是 p8/gpp64。所以「b003 vs fs448」是**同分辨率不同配方**的对照，
   **不是**分辨率对照；b003 与 b002 才是跨分辨率。

3. 🔴 **b004 与 b003 有两个变量同时变 —— 差异不能归因于深度**（2026-12-15）

   | arm | patch/gpp | 层数 | 训练步数 |
   |---|---|---|---|
   | b003 | 448²/p8/gpp64 | 2/4/8 | **80K**（E3） |
   | b004 | 448²/p8/gpp64（**完全相同**） | **6/12/24**（depth3x） | **40K**（E4） |

   patch/gpp 与高斯数（2,007,040）**完全一样**，唯一结构差异是层数；
   **但训练步数也差一倍**。自训曲线已知 100K 峰值后单调退化、40K 远未到峰值段，
   所以 b004 落后 b003（−0.19 dB，2/34 胜）**更可能是训练不足，而非深度无用**。

   **要判深度收益，必须同一步数对比**（例如 E4 训到 80K 再比）。
   深度本身的代价是确定的：参数量 ×1.95、FLOPs ×1.40（50 号实测），高斯数不变。
