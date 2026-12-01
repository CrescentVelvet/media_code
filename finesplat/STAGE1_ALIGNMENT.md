# FineSplat Stage-1 重训：官方一致性对齐记录

> 配套：`STAGE1_REPRO_AUDIT.md`（阻塞审计）→ 本文（适配与对齐记录）。
> 原则：适配只消除接口阻塞，训练语义与官方逐项对齐；每项适配给出官方出处或明确标注为
> 「官方私有版必然存在、公开版缺失」的最小重建，不留暗改。

## 源码基线

| 仓库 | commit | 用途 |
|---|---|---|
| FineSplat | `886513cce8c0260ba46f01cfaa7830961fc70f9b` | 1-c 配置、stage1.py（转换/解码口径出处） |
| MVP | `a2030d43cd40d11fd3c244c272bf3300cc1ddecd` | 1-a/1-b 运行仓（入口/模型/数据/损失） |
| 2Xplat | `40e7a224271d7df4eca6c2629acb7635bcf81d9b` | 1-c 运行仓（train loop） |

## 适配清单（源码关）

### A1. 1-a/1-b 入口：train.py → train_stage3.py（阻塞#1 的消除）

- **官方事实**：FineSplat 两份 1-a/1-b yaml 注释写 `torchrun ... train.py --config`；
  但公开 MVP `train.py:75-80` 把 `batch_size_per_gpu`（列表 `[32,16,8,8]`）直接传给
  `DataLoader(batch_size=...)`，CPU 复现即 `TypeError`。同仓 `train_stage3.py` 是
  官方桶化训练入口（`data.get_train_data_loader` → `dataset.make_sampler` 动态桶）。
- **适配**：入口改为同仓 `train_stage3.py`（训练循环语义一字不改，含 EMA 0.999、
  cosine+warmup、NaN 跳步、周期 ckpt）；`stage1ab_launch.sh` 只做 cwd/env/wandb 离线。
- **采样口径核验**：`DynamicBatchedMultiFeatureRandomSampler`（batched_sampler.py:131）
  每桶等概率 `rng.integers(pool_size)`、seed=epoch+777，与 2Xplat/FineSplat 侧
  `batched_sampler.py:114` 机制一致。

### A2. 1-b 模型 model.mvp_offset.MVPModel 重建（阻塞#2 的消除）

- 官方事实：1-b yaml 指定 `model.mvp_offset.MVPModel`，公开 MVP 无此文件；
  yaml 注释 "The pretrained head is converted to the patch layout on load"。
- 重建（`finesplat/mvp_offset.py`，部署为 MVP 仓 `model/mvp_offset.py` 新增文件）：
  | 件 | 出处 |
  |---|---|
  | 头部行布局 `[depth 1 \| offset 2 \| color C \| scale 3 \| rot 4 \| opacity O]`、`gpp=4`（4×4 patch 的 2×2 子网格、stride 2px） | FineSplat `stage1.py:798-815` + `stage1.yaml:21-23` 注释 |
  | offset→光线（tanh 压 ±0.5 cell、子格中心投影、单位化、depth sigmoid×max_dist） | FineSplat `stage1.py:505-545`（`_compute_offset_rays`）、`604-656`（`gaussians_from_raw`）逐行移植 |
  | 1-a→1-b 权重转换（2×2 子块 mean-pool、xyz→depth 均值+offset 零行、SH0→SH1 零填充、`_image_offset_version` 标记） | FineSplat `stage1.py:1094-1162`（`_expand_gaussian_head`）逐行移植 |
  | 主干/stage1-3/DPT head/gsplat 渲染/损失/opacity 正则 | 全部继承公开 `model.mvp.MVPModel`，不重写 |
- **行为差异点（全部来自官方公开代码，逐项可指）**：
  1. 解码段 rearrange 用 `ph=pw=gaussian_side=2`（父类 4）；
  2. `xyz=dist*rayd+rayo` 的 dist 从「xyz 三通道均值 sigmoid」改为「depth 单通道 sigmoid」
     （FineSplat `gaussians_from_raw` 口径）；
  3. opacity bias 改 out-of-place（FineSplat 注释：split 视图上 in-place 在 requires-grad
     下会炸；行为与父类一致）。
- **验收（待执行）**：同输入下本转换与 FineSplat `Stage1Model._expand_gaussian_head`
  输出逐元素一致（CPU 单测）；1-b ckpt 能被 1-c 侧 FineSplat Stage1Model 直接加载。

### A3. model/mvp.py stage-1 注意力硬编码参数化（审计未覆盖的第 4 个接口阻塞）

- **官方事实**：公开 MVP `model/mvp.py:216-229` 对 `train_stage==1` 把 Prope 注意力
  RoPE 表硬编码为 `patches_x=30, patches_y=16, image 480×256`（对应 patch8 的
  480×256 配置）；官方 1-a/1-b 配置是 `resize 224, patch 4`，stage2 网格 28×28、
  stage3 14×14，表长不匹配，前向必挂。FineSplat `stage1.py` 的同名构造按
  `patches_x=width//(patch_size*2)` 参数化——官方私有 MVP 必然如此。
- **适配**：`stage1ab_setup.py` 精确字符串替换为参数化版本（公式与 FineSplat 一致），
  一次性备份 `model/mvp.py.bak_stage1`，幂等标记 `[stage1-repro]`，锚文本缺失即拒改。

### A4. 1-c（2Xplat 侧）——待办

公开 2Xplat `model.py:681-685` 高斯头为 16 高斯/补丁 `[368,1024]`，官方
`stage1_224res.pt` 为 `[92,1024]`（`gpp=4`）；且无 `_image_offset_version` 识别。
适配方案与 A2 同一转换链，源码关③执行时落地并做官方权重 strict 加载验收。

## 配置保真（数据关前置）

- 服务器副本 `finesplat/configs/stage1/*.server.yaml` = 官方 yaml 逐字副本，
  **仅**改环境类行：`data_path` / `checkpoint_dir` / `api_key_path` /
  `resume_ckpt`(1-b) / wandb 标识。自动 diff 校验：两份均 80/85 行，非白名单差异 0
  （校验脚本逻辑见 git 历史，白名单 = 含 `stage1-repro` 注释的行）。
- 数据契约：MVP `data/dataset.py` 逐 scene JSON 字段（`scene_name/frames[].file_path/
  fx/fy/cx/cy/h/w/w2c`）与 `23_prepare_dl3dv.py` 产物 `opencv_cameras.json` 完全同构；
  相机归一化（Gram-Schmidt + position_max 缩放，dataset.py:181-201）为 MVP 原版逻辑，
  未改动。MVP data_path 清单（逐行 json 路径）由 `stage1ab_setup.py --data-txt` 生成。
- **数据范围**：当前转换 2915/10350（28.2%），仅链路验证/测速用；正式训练前须按
  `STAGE1_REPRO_AUDIT.md` §数据 扩到官方清单（任务 #14）。

## 环境要求（服务器）

- mvp env：官方 requirements 钉 `torch==2.4.1`（与 finesplat env 的 2.8.0 不同，
  单独建 env，命名 `mvp`）；`gsplat` 需支持 `sh_degree_opacity` 的 fork
  （`model/mvp.py GaussianRenderer.render` 实参，标准 gsplat 无此参数——部署时核验
  finesplat env 的 gsplat 是否兼容，不兼容则按 16 号脚本同款 fork 处理）；
  `sh_cuda`（`pip install . --no-build-isolation`，sm_90 编译）；flash-attn-4 可选。
- wandb：`configs/api_keys.yaml` 占位 key + `WANDB_MODE=offline`（服务器无外网 key，
  这是环境处理不是语义改动）。

## 执行关核验清单（跑之前逐项打勾）

- [ ] A2 转换单测：与 FineSplat `_expand_gaussian_head` 输出逐元素一致
- [ ] mvp env 就绪：sh_cuda 可 import、`gsplat.rasterization` 接受 `sh_degree_opacity`
- [ ] 1-a 冒烟：随机权重 CPU/单卡 GPU 前向+反向+ckpt 保存+恢复（微型步数）
- [ ] 1-b 冒烟：1-a 微型 ckpt 经转换加载（打出 Converted 日志）+ 前向反向
- [ ] 注意力表长：224² 下 stage2 28×28 / stage3 14×14 无 RoPE 报错
- [ ] 桶采样：4 桶均被抽中且 bs 符合 [32,16,8,8]
- [ ] A4：官方 stage1_224res.pt strict 加载 1-c 适配模型（1-c 执行时）
