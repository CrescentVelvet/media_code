# 官方代码 bug 与重训踩坑记录

> 建立 2026-12-10。本文件只记**已实测确认**的问题，每条给出复现方式与 file:line。
> 与其它文档分工：`STAGE1_ALIGNMENT.md` 记对齐与修复证据，`EXPERIMENTS.md` 记实验结论，
> 本文件记**代码层面的坑**（官方 bug + 我们重训踩到的）。
>
> 标注约定：✅ 已实测复现 / ⚠️ 已知但未复现 / ❌ 曾经的误判（留痕防重犯）

---

## 一、官方代码 bug

### ✅ B1. `train.py` 传列表给 `DataLoader(batch_size=...)` —— README 的 1-a/1-b 命令跑不通

**位置**：`MVP/train.py:75-80`（上游 `a2030d4`）

```python
batch_size_per_gpu = config.training.batch_size_per_gpu   # yaml 里是 [32, 16, 8, 8]
dataloader = DataLoader(dataset, batch_size=batch_size_per_gpu, ...)
```

官方 `FineSplat/src/configs/DL3DV/train/stage1/app_backbone_pretrain.yaml:65`
写的是 `batch_size_per_gpu: [32, 16, 8, 8]`（列表），而 `README.md:125-126` 逐字指示：

```bash
torchrun --nproc_per_node <num_gpus> train.py --config .../app_backbone_pretrain.yaml
```

**实测**（2026-12-10，twoxplat env / torch 2.4.1）：

```
ValueError: batch_size should be a positive integer value,
but got batch_size=[32, 16, 8, 8]
```

**影响**：官方 README 给的 1-a/1-b 训练命令**无法直接执行**。
`train.py` 也不读 `res_dict` / `num_views` / `target_views`（那三者是给动态桶用的），
说明 `train.py` 是**旧版单桶入口**，与当前 yaml 不匹配。

**我们的处置**：跑 `train_stage3.py`（走 `data/__init__.py:34` 的
`get_train_data_loader` → `DynamicBatchedMultiFeatureRandomSampler` 动态桶），
这是仓里唯一能吃这套 yaml 的入口。**不是「跑错入口」**——见 §三 ❌ V1。

**未解**：官方实际用什么入口训出 `stage1_224res.pt` 的，公开仓无法复现。
可能依赖未发布的改动，或作者用了另一份 yaml（单桶 `batch_size_per_gpu: 32`）。

### ✅ B2. `data/dataset.py` 完全不读 `square_crop`（与根目录 `dataset.py` 不一致）

**位置**：上游 `a2030d4` 有**两份** dataset：

| 文件 | `square_crop` | 尺寸计算 |
|---|---|---|
| `dataset.py`（根目录） | ✅ 读 `config.data.square_crop`，并实现中心方裁 | `resize_h/540*960` → patch 对齐 |
| `data/dataset.py` | ❌ **完全不读**，直接 `cv2.resize` 拉伸到 `resolution` | `int(resolution[1]), int(resolution[0])` |

`data/dataset.py:247` 那个 `config.data.square_crop = True` **只在 `__main__` 自测块里**，
训练路径永不执行。而官方 yaml 写 `square_crop: true`、`res_dict` 全 `[224,224]` ——
若真走 `data/dataset.py`，224×224 会从 480×270 **各向异性拉伸**（宽高比 1.78 → 1.0），
与官方评测侧 `_resize_to_cover` + 中心方裁完全不是一回事。

**影响**：`dataset_name: dataset.Dataset`（yaml 里的写法）指向**根目录**那份；
`train_stage3.py` 走 `from data import get_train_data_loader` → `data/dataset.py`。
两条路的预处理语义不同，**读 yaml 时必须先确认入口**。

**我们的处置**：`[stage1-repro]` 补丁把根目录版的 square_crop 语义**移植进
`data/dataset.py`**（`dataset.py:73-88` + `resize_and_crop` 的 `square_crop` 形参）。
实测与官方根目录版**像素最大差 0 / 内参差 0**（8 场景）——等价。

### ✅ B3. 代码注释里的尺寸是旧值，与实际计算不符

**位置**：`MVP/dataset.py:70-72`（根目录版）

```python
resize_w = int(resize_h / 540 * 960)          # 注释写 # 455.1
resize_h = int(round(resize_h / patch_size)) * patch_size  # 注释写 # 256
resize_w = int(round(resize_w / patch_size)) * patch_size  # 注释写 # 448
```

**实测**（`resize_h=224`、`patch_size*patch_factor=8`）：`398 → 400`、`224 → 224`。
**实际是 400×224，不是注释说的 448×256。**

**影响**：读注释会误判官方预处理尺寸。**必须实算**。

### ⚠️ B4. `random_crop` 分支在默认配置下永不进入

**位置**：`MVP/dataset.py:88-103`（根目录版）

```python
self.random_crop = config.data.get("random_crop", 1.0)   # 默认 1.0
random_crop_ratio = np.random.uniform(self.random_crop, 1.0)  # uniform(1.0,1.0) = 1.0
if random_crop_ratio < 1.0:   # 1.0 < 1.0 为假 → 永不进入
```

官方 1-a/1-b/1-c yaml **都没有 `random_crop` 键** → 该增强**从未生效**。
「一版有、另一版没有」不构成差异（见 §三 ❌ V2）。

### ✅ B5. inference 分支把 PROPE 网格硬编码成 960×544

**位置**：`MVP/model/mvp.py:254-262`

```python
elif self.inference_mode:
    self.attention2 = PropeDotProductAttention(head_dim=64, patches_x=60, patches_y=34,
        image_width=960, image_height=544, ...)
    self.attention3 = PropeDotProductAttention(head_dim=64, patches_x=30, patches_y=17, ...)
```

而 `prope_custom.py:223/231/239` 断言 `seqlen == cameras * patches_x * patches_y`。
**任何非 960×544 的输入在 inference 模式下必崩**。

**影响**：224² 训练的 1-a/1-b **不能**用 `inference` 段建模型。
`evaluate_stage1_native.build_model:416-420` 已明确「不给 config 加 inference 段」，
并对含 `inference` 的 config 直接 `SystemExit`。

**我们的处置**：`74_infer_1b_hisilicon.py` 沿用同一做法——走训练分支建模型，
高斯用 `GaussianRenderer.apply` 捕获壳取，再自己调 gsplat 渲 704²。

### ✅ B6. `render_one` 内部已做白底合成，且不给 alpha

**位置**：`MVP/model/mvp.py:345-355`

```python
rendering, _, _ = rasterization(..., backgrounds=torch.ones(1, 3).to(...), ...)
return rendering          # 只返回 rgb，alpha 被丢弃
```

**影响**：拿 `render_one` 的输出再按 `rgb + (1-alpha)*bg` 合成一次，**白底会叠加两遍**。
`74` 号因此不用 `render_one`，直接调 `rasterization` 一次拿 rgb+alpha，
合成方式与 `hisilicon_bench/01_render_case.py:183-196` 逐行一致。

### ⚠️ B7. MVP 仓 `training_utils.auto_resume_job` 加载失败会静默回退（已打补丁）

**位置**：`MVP/training_utils.py`（我们的 `[stage1-repro]` 补丁已修）

原版行为：`resume_ckpt` 文件缺失或键不匹配时**不报错**，继续用随机初始化训练。
这会让「续训等价性」完全失效而日志看不出异常。
补丁后：加载失败即抛错；并新增 `ema=ema` 参数，恢复时**从 ckpt 读 EMA**
（原版会用当前 model 重建 EMA，导致 EMA 历史丢失）。

### ⚠️ B8. `train_stage3.py` 原版只退内层循环（MVP 到步数会空转）

**位置**：`MVP/train_stage3.py`（我们的 `[stage1c-w5]` 补丁已修）

原版到 `train_steps` 只退出内层 while，外层 epoch 循环继续 → 进程不退出、
`FORMAL_*_DONE` 标记打不出来。补丁新增 `training.stop_steps` 配置 +
`training_done` 退出外层循环。

---

## 二、我们重训踩的坑

### ✅ P1. checkpoint 文件名是 16 位补零，数错零就 PREFLIGHT_FAIL

`ckpt_%016d.pt` → 85000 是 `ckpt_0000000000085000.pt`（**16 个字符的数字段**）。
40 号原写 `ckpt_000000000085000.pt`（15 位）→ 路径必然不存在。
1-a 时也踩过「14 位全 MISSING」。

**修法**：40 号已改为 16 位直写 + `ckpt_*00085000.pt` glob 兜底 + 文件名含 `85000` 断言。

### ✅ P2. `sha256_partial` 查不出中间块损坏

`45_export_eval_ckpt.py` / 评测器的 `sha256_partial` 只算 **大小 + 头尾各 16MB**。
1-b 115K 因此把一份**中间块损坏**的 ckpt 判为合格，
`torch.load` 才报 `PytorchStreamReader failed reading data/15`。

**铁律**：交付前必须全量 `sha256sum` 比对，不能只看 partial。

### ✅ P3. `| tail` 吞退出码 + 「文件存在即已完成」

`55_eval_local_31.sh` 曾只 `echo` 不 `exit`，调用方 `rc=$?` 恒 0；
失败时写出的 1301 字节 `report.json`（`status=failed`）被当完成跳过，
页面继续用旧数据而自检报「✅ 校验通过」。

**修法**：`EVAL_RC=${PIPESTATUS[0]}` + `exit "$EVAL_RC"`；
判报告要查「大小 > 10000」且无 `"status": "failed"`。

### ✅ P4. watchdog 随旧作业被 SIGTERM 带走，静默 27 小时

1-b 的 watchdog 是 38 号脚本里的 bash 后台函数（`watchdog &`），
随作业 201397618 被 SIGTERM 一起没了。`eval_watch_1b.log` mtime 冻结，
评测停在 55K、落后 6 个 ckpt，**一天没人发现**。

**教训**：后台函数不是独立进程，父作业死它就死。
**建议**：给 38/40 号加显式断言——`eval_watch.log` mtime 超 15 分钟无更新即告警。

### ✅ P5. 40/41 号的 `CTX_EVAL_OK` 能力门找错了地方

40 号判据：`grep -q "TwoExpertModel" "$FSDIR/50_eval_context_fit.py"`。
50 号从不构造 TwoExpertModel（它只需要那 229 个 appearance 键），
所以这个 grep **永远为假** → 1-c 的 5 份 ckpt 不会被自动评测，41 号传 `--no-eval`。

**实测**：1-c ckpt 与官方权重键结构完全同构（914 = 229 appearance + 685 pose_regressor），
剥掉 pose 后即可进 MVP 评测栈（`72_strip_pose_ckpt.py`，实测 229/229 逐键同形）。

### ✅ P6. 官方 `stage1_224res.pt` 的 `step=5000` 不是 `param_update_step`

官方顶层只有 `['ema', 'step']`，**没有 `param_update_step`**。
`step=5000` 恰好等于 1-c 的 `train_steps=5000`，但语义未核实。
`72` 号导出时把来源字段记进 `_export.src_step_field`，
报告引用时必须写「官方发布 Stage-1 权重，step 字段 5000」，不能当成功更新步数。

### ✅ P7. alpha 合成时 `[:, None]` 插错维度

`rgbs` 是 `(V,H,W,3)`、`alphas` 是 `(V,H,W)`，
正确写法是 `alphas[..., None]`；`[:, None]` 得到 `(V,1,H,W)` 会广播失败。
`74` 号冒烟实测踩到。

---

## 三、曾经的误判（留痕防重犯）

### ❌ V1. 「1-a/1-b 跑错入口，10 天训练白费」——错

**当时的判断**：`train_stage3.py` 走 `data/dataset.py`，官方 README 指定 `train.py` 走
根目录 `dataset.py`，且「官方是 448×256、我们是 400×224」，故判跑错。

**错在哪**：
1. 把**注释里的旧值**（448/256）当实际值，没实算（见 B3）。实算两者都是 400×224。
2. 判「少 random_crop 增强」，没核默认值让分支永不进入（见 B4）。
3. 官方 `train.py` 那条命令**本身跑不通**（见 B1），我们跑的才是唯一可行路径。

**实测反证**：官方根目录 `resize_and_crop` vs 我们补丁版，8 场景
**像素最大差 0、平均 PSNR 99 dB、内参差 [0,0,0,0]** —— 逐位等价。
帧选择（`__getitem__` vs `_get_views`）与位姿归一化也逐行等价。

**教训**：**注释值 ≠ 实际值**；**代码存在 ≠ 生效**。
判「跑错」前必须做像素级对拍，不能靠读代码推断。

### ❌ V2. 「官方权重不可比，键集不同不是同一个模型」——错

**当时的判断**：官方 ema 914 键含 685 个 `pose_regressor`，自训 1-b 只有 229 键，
判为「不是同一个模型」。

**错在哪**：没做逐键比对。官方剥掉 `pose_regressor.*` 后**正好 229 键**，
与 1-b 85K **逐键同形、0 差异、dtype 全 fp32**，`check_ckpt_against` PASS。

**为什么剥离合法**：`mvp_offset.MVPModel.forward`（`mvp_offset.py:215-245`）
吃 `input_data_dict["c2w"]`，评测器 `evaluate_stage1_native.py:519-536` 喂的是
**外部 GT 位姿**，全程不读 `pose_regressor` → 剥离不改变评测语义。

**实测结果**：官方 224res 剥 pose 后 strict 31/31 succeeded，
PSNR **26.231** / SSIM 0.8464 / LPIPS 0.1372（自训 1-b 70K 为 21.147）。

### ❌ V3. 「ctx2 单目崩塌是架构固有上限」——错

**当时的判断**：1-b 的 ctx2 从 5K 起单调下坡、从未接近无内容基线 13.45，
读成 `mvp_offset` / gpp4+SH1 架构的固有上限。

**实测反证**：同架构官方权重 ctx 能到 **28.937**（−flat +15.46），
自训 1-b 85K 只有 **22.661**（−flat +9.18），31/31 场景自训更差，
且 **29/31 场景 ctx 掉得比 tgt 更多**。

⇒ **是训练缺陷，不是架构上限。** 且与「gs 越大单视角高频被跨视角平均」的旧机制相反，
1-b 段更像**整体欠拟合**。

---

## 四、6.3 dB 差距：已排除与仍存疑

**已逐项排除**（都有实测）：yaml 配置（只差路径/wandb 名）、loss 权重、
数据覆盖（10347/10350，差 3 场景）、数据格式（与官方处理包逐字节对拍）、
预处理尺寸/插值/裁剪（像素差 0）、帧选择、位姿归一化、`random_crop`、
LR 日程（1.83e-4 平滑降到 0）、1-c 微调量（1000→2000 步对官方距离纹丝不动）。

**仍存疑，未验证**：
1. 官方 `stage1_224res.pt` 的**训练数据量/配方未知**——README 未给 1-a/1-b 步数与数据规模。
   （峰哥已确认官方 1-a=120K / 1-b=85K，与我们一致 ⇒ **步数这条排除**。）
2. 官方 1-a 起点**可能不是随机初始化**（有未发布的预训练权重）。
3. 官方 `appearance_backbone.pt`（1-b 输出）**未发布**——`pretrained_weights/` 只有
   vgg mat + `train` 软链，无法直接比对官方 1-b 权重。
4. 官方实际训练入口未知（B1），无法复现其训练过程。
