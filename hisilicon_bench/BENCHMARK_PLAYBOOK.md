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

---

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

### 4.3 三列并排的坐标必须反解，不能拍脑袋

⚠️ **另一个实际翻车点。** 曾用 `XS=[12,338,664]` + 宽 318，第三列右缘 = 982pt，**超 960 画布 22pt**，正面被裁掉。

正确做法是按约束反解：

```
3W + 2×gap + 2×margin = 960
取 margin=16, gap=10  →  W = 302.67
XS = [16, 328.67, 641.33]   右缘 944，左右各余 16（对称）
```

**体检方法**（比肉眼看图可靠）：遍历所有页所有 shape，`left + width > slide_width + 0.5` 即超界。

### 4.4 DSL 画布 ≠ 成品坐标

`slidep` 的 DSL 是 1280×720，但**成品实测 960×540 pt**（×0.75）。`add_movie` 吃的是成品 pt 坐标，所以 DSL 里的 x 必须乘 0.75。

### 4.5 轨迹口径（主观指标）

沿用 `finesplat/67_render_stage1_video.py` 的开链轨迹：

- 10 个 context 机位串成**开链**，Catmull-Rom 位置 + SLERP 朝向
- 端点复制切线，**不闭环**
- 24 fps，每段 12 帧 → 109 帧，正放倒放拼成 **217 帧**
- 渲染 704×704

**每个 arm 用自己坐标系下的 c2w 建轨迹**（见 §1.1），视觉上等价（同批机位、同插值规则），但各自在自己的系里。

---

## 5. 环境

### 5.1 704 渲染必须显式给 CUDA_HOME

`bash -lc` 不激活 conda 时 `nvcc`/`gcc` 都不在 PATH，gsplat 报 `No CUDA toolkit found` 并把 `_C` 置 None，最终表现为：

```
AttributeError: 'NoneType' has no attribute 'CameraModelType'
```

修法：

```bash
export CUDA_HOME=$HOME/miniconda3/envs/vggt_human
export CC=x86_64-conda-linux-gnu-gcc
export CXX=x86_64-conda-linux-gnu-g++
export PATH=$HOME/miniconda3/envs/vggt_human/bin:/usr/bin:/bin
```

（系统没装 gcc，`sudo` 要密码，所以指向 conda env 里的编译器）

### 5.2 `wsl.exe` 会吃掉 shell 变量

```bash
# ❌ 这样写 D 变量会被 wsl.exe 预展开，打印为空 / 路径错乱
wsl -d Ubuntu2404 -- bash -c 'D=/mnt/d/xxx; ls $D'

# ✅ 写成脚本文件再执行
wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/xxx.sh
```

Git Bash 侧还要加 `MSYS_NO_PATHCONV=1`，否则 `/mnt/d/...` 会被改写成 `C:/Program Files/.../mnt/d/...` 且**静默写出**。

### 5.3 环境分工

| 用途 | env |
|---|---|
| 704 渲染（gsplat 光栅化） | `vggt_human`（gsplat 1.5.3 + torch 2.5.1） |
| FineSplat 推理 | `finesplat`（torch 2.8） |
| 视频编码 / 图 / PPT | `finesplat` 已够（imageio / PIL 齐全） |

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

---

## 附：脚本索引（按评测流程）

| 步骤 | 脚本 | 说明 |
|---|---|---|
| 竞品推理产物 → PLY 推理 | `finesplat/02_run_inference.sh` | `RESIZE`/`CAMERA_MODE`/`STAGE2_STEPS` |
| 448 批量推理 | `finesplat/71_batch_s1_448.sh` | RESIZE=448 + STAGE2_STEPS=0 |
| 统一 704 渲染 + PSNR | `hisilicon_bench/01_render_case.py` | 单 case |
| | `hisilicon_bench/02_run_batch.py` | 全量 34 case |
| | `hisilicon_bench/25_render_448_704.py` | 448 产物渲到 704 |
| 三方轨迹视频 | `hisilicon_bench/26_render_threeway_video.py` | 开链 Catmull-Rom + SLERP |
| 视频重编码 | `hisilicon_bench/30_reencode_videos.py` | CRF，不重跑渲染 |
| 出图 | `hisilicon_bench/28_make_threeway_figures.py` | 折线 + 平均卡片 |
| PPT 构建 | `hisilicon_bench/29_build_threeway_ppt.py` | slidep 静态页 + python-pptx 叠视频 |
