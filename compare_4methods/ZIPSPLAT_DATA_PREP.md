# ZipSplat 重训准备手册：环境 · 权重 · 数据 · 启动 · 参数 · 产物

> 配套：[官方训练数据与训练配置明细](OFFICIAL_TRAINING_DETAILS.md) ｜ [训练指南](TRAINING_GUIDE_3DGS.md) ｜ [数据集总清单](TRAINING_DATASETS.md)
>
> 核对日期：2026-11-28，逐条对齐本机官方仓 `~/repos/ZipSplat` 的 `splatfactory/`（HEAD `73ab63f`）。凡标“代码”的结论都来自源码，不来自论文描述。**本文未执行下载与训练**，体积为发布规模近似值。

本文是**重训（retrain / finetune）前的完整准备手册**，不只讲数据。按“动手顺序”排列：前三节是任何一次重训都必须先落实的前置条件，接着才是数据，后面是跑起来之后才会遇到的问题。

| 阶段 | 章节 | 解决什么 | 需要多久 |
|---|---|---|---|
| ① 环境 | [§1](#1-环境从零到能跑-trainpy) | conda env、nvcc、依赖装完能不能起进程 | 半小时 |
| ② 权重 | [§2](#2-权重da3-backbone-必须先转格式) | 官方 checkpoint 不直接可训，缺 backbone 会在建模型时崩 | 十几分钟 + 下载 |
| ③ 启动 | [§3](#3-启动三行命令与它们的真实语义) | 单卡跑通、多卡扩、实验名与目录、`--conf` 覆盖规则 | 十分钟 |
| ④ 数据 | [§4](#4-要准备多少数据) – [§7](#7-从自己的图造-shard) | 要多少 scene / 什么形态 / shard 怎么造 | 看数据量 |
| ⑤ 产物 | [§8](#8-产物目录与-checkpoint-的精确语义) | 训完的东西在哪、哪几档能续训 | 出问题才看 |
| ⑥ 续训 | [§9](#9-断点续训与中断风险) | Ctrl-C 会不会丢进度、`--restore` 到底恢复什么 | 出问题才看 |
| ⑦ 排障 | [§10](#10-日志监控与常见崩溃) – [§11](#11-完整-runbook从空机器到开始训练) | 该盯哪几个数、四个常见崩溃、完整 runbook | 出问题才看 |
| ⑧ 代码坑 | [§12](#12-训练代码必须注意的-6-件事) | batch 换算、冻结策略、视角调度等 6 条 | 通读一次 |
| ⑨ 参数 | [§14](#14-参数配置一览) | 各档配方、显存降配、学习率 | 边跑边调 |
| ⑩ 评测 | [§20](#20-评测入口与训练产物对接) | 训完怎么算指标、评的是哪一档权重 | 十几分钟 |

**只想跑通一次**：§1 → §2 → §3 → §11 的 runbook（含冒烟命令）→ §13 检查清单。
**要复现论文指标**：§15 – §19 是官方数据集的全量流程，投入是 TB 级与多卡周级。

三条线索要分清：

- **§1–§3 + §8–§10 与自己造什么数据完全无关**——环境、权重、启动、产物、排障，无论用官方数据还是自建数据都一样。
- **§4–§7 是自建数据**（要多少 / 什么形态 / shard 结构 / 转换脚本）。
- **§15–§19 是下载官方数据集复现**。

换域重训后跑不出论文数字是正常的——这套流程保证“**训得动、看得见、能续**”，不保证跨域指标。

## 0. 先分清三种视角

一次训练样本（sample）= **一个场景 + 一组抽出来的视角**，视角被分成两组：

| 术语 | 在本仓/论文里的叫法 | 是否进网络编码器 | 作用 |
|---|---|---|---|
| **context**（上下文视角） | 也叫 input / source / 输入视角 | **是** | 网络只看这些图，预测深度、相机和 3D 高斯；它们定义坐标系与基线 |
| **target**（目标视角） | 监督视角 / novel view | **否** | 只拿 GT 图和新视角相机算渲染损失，不参与建表示 |
| **reference view** | 第一个 context | 是 | 固定为世界坐标原点（GSN 归一化的基准），因此 `random_reference_view` 会改变尺度与朝向后处理 |

几个容易误解的点：

1. **context 不是“历史帧”**。ZipSplat 是前馈模型，没有时序状态；每个 step 从同一场景随机抽 N 个视角当 context，N 在 2–24 之间随机（504 配置从 step 0 就是全范围）。
2. **target 也不是“下一帧”**。它是**留出的其它视角**，只用来算 `L1 + LPIPS`。RE10K/DL3DV 的 target 通过帧距约束选（`bounded`），ScanNet++ 等通过共视度选（`rank`），物体类随机选（`random`）。
3. **context 与 target 索引在同一样本内不重复**，且都来自同一场景。所以一个 scene 至少要 `N + 4` 张图，否则该 scene 被跳过。
4. **一个 batch 只含一个数据集（child）**，跨数据集会截断当前 batch —— 这就是“多数据集混合”实现上不等于把十份数据混成一锅的原因。

```text
sample（一个 scene）
├── context: N 张 (N ~ U[2,24])  ──► encoder ──► depth/camera ──► Gaussians
│                                                    │
└── target: 4 张 (GT RGB + 相机) ────────────────────┴──► render ──► L1 + LPIPS
```

## 1. 环境：从零到能跑 `train.py`

### 1.1 官方 Setup（逐字取自 `README.md` §Training and evaluation）

```bash
# from the repo root
conda create -n splatfactory python=3.12 -y && conda activate splatfactory
conda install -c nvidia cuda-toolkit -y   # nvcc for gsplat, which compiles its kernels on first use
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e splatfactory/
# optional: xformers' fused SwiGLU kernel the released checkpoint was trained with
pip install -e "splatfactory/[xformers]"
```

四条命令里有三个坑，都不是“照着抄”能避开的：

| 命令 | 为什么不能省 | 省了会怎样 |
|---|---|---|
| `conda install -c nvidia cuda-toolkit` | gsplat 首次前向要 **现编 CUDA kernel**，需要 `nvcc` | 报 `ninja: build stopped` 或 `nvcc not found`；pyproject 里没有它，pip 也不装 |
| `pip install torch ... cu128` | 必须装 **CUDA 版**，不能用 CPU wheel | 见 §1.3，`train.py` 一进来就断言有 CUDA |
| `pip install -e splatfactory/` | 装的是 `splatfactory` 这个包本身（`-e` 可编辑） | 后面所有 `python -m splatfactory.xxx` 全部 `ModuleNotFoundError` |

`pyproject.toml` 只声明 `requires-python >= 3.10`，README 用 3.12 建 env 是因为**官方发布验证过**，不是硬约束。**本机实测 3.11.17 也能装**（见 §1.4）。

### 1.2 依赖清单与两个 extra

`splatfactory/requirements.txt` 全量（缺任何一个都会在 import 阶段崩，不是运行时才崩）：

```text
torch torchvision triton numpy<2 einops omegaconf hydra-core gsplat h5py pandas
tqdm matplotlib opencv-python albumentations lpips imageio[ffmpeg] plotly
safetensors scikit-image scikit-learn tabulate tensorboard tensordict wandb
huggingface-hub pillow
```

三个容易被忽略的点：

- **`numpy<2` 是钉死的**（`requirements.txt:5`）。仓库自己的代码没直接用 numpy 的废弃别名，这个上限是给**传递依赖**留的（老版本 opencv / scikit-image / albumentations 一类对 numpy 2 的 ABI 不兼容）。装成 numpy 2.x 常见表现是 import 期 `AttributeError` 或 `_ARRAY_API not found`，而不是训练中途才炸。`pip install -e` **不会**主动降级已装的 numpy，装完务必 `python -c "import numpy; print(numpy.__version__)"` 确认是 1.x。
- **`omegaconf` + `hydra-core` 是配置系统的地基**。整套 `--conf` 覆盖机制、`${eval:...}` 插值全靠它；缺了连 `import splatfactory` 都过不去。
- **`tensorboard` / `wandb` 即使不用也得装**，因为它们在 requirements 里；`train.writer=null`（`configs/zipsplat.yaml` 的默认）只是运行时不写日志，**import 阶段照样要能 import 到**。

两个 optional extra：

| extra | 内容 | 什么时候要 |
|---|---|---|
| `[xformers]` | fused SwiGLU kernel | 官方发布的 checkpoint 是**用它训的**。不装能训，但和发布权重不是同一算子路径；追求复现就装 |
| `[data]` | `depth-anything-3`（git）+ `open3d` | 要跑 `extract_depth`（给 RE10K/DL3DV 补深度）或 ScanNet++ 网格深度时才要。**只训自建数据且自带深度的话不用装** |

### 1.3 启动即要求 CUDA：没有 GPU 连单卡 debug 都起不来

这是最容易踩死的一条。`train.py` 的 `__main__` 无条件走分布式初始化：

```python
# train.py:42-51
def init_process_tcp(env) -> int:
    assert torch.cuda.is_available(), "Distributed training requires CUDA"
    torch.distributed.init_process_group(
        backend="nccl", init_method=f"tcp://{env.master_addr}:{env.master_port}", ...)
```

关键在 **`__main__` 不做任何“单卡就走普通路径”的分流**——即使 `python -m splatfactory.train`（单进程、world_size=1）也走 `init_process_tcp` + `nccl`。所以：

| 你想要的 | 能不能 | 说明 |
|---|---|---|
| 纯 CPU 跑通流程 | **不能** | 断言直接挂，没有 fallback |
| 单卡 debug | 能 | 单进程也是 world_size=1 的分布式，正常跑 |
| 多卡单机 | 能 | `torchrun --nproc_per_node=N` |
| 多机 | 能 | 官方是 4 节点 × 4 卡 |

`nccl` + `timeout=120min`，意味着**卡死 2 小时才报错**。调试阶段想快速失败，自己改 timeout 或先只跑几步。

### 1.4 本机现状（别直接拿去用，要重建）

本机 `~/miniconda3/envs/` 里**没有 `splatfactory` 这个 env**，只有 `zipsplat`——那是**推理用**的（`zipsplat/` 子包，Python 3.11.17 + torch 2.8.0+cu128）。实测它的训练依赖缺口：

```text
omegaconf  MISSING      hydra      MISSING      tensorboard  MISSING
tensordict MISSING      wandb      MISSING      h5py         MISSING
depth_anything_3  MISSING
gsplat OK   lpips OK    safetensors OK
```

也就是说**能 import `zipsplat` 做推理，但 `python -m splatfactory.train` 一定崩**。两条路：

```bash
# 路 A（推荐，干净）：按 §1.1 新建 splatfactory env，与推理 env 隔离
conda create -n splatfactory python=3.12 -y

# 路 B（省空间，有风险）：给 zipsplat 补装
conda activate zipsplat && pip install -e ~/repos/ZipSplat/splatfactory/
```

**路 B 的风险**：`pip install -e splatfactory/` 会按 requirements 装 `numpy<2`、`torch` 等，可能**降级掉推理侧依赖的版本**，把已经跑通的 `zipsplat` 推理搞坏（torch 2.8.0 → cu128 默认版本、numpy 2.x → 1.26）。要共用一个 env 时，装完立刻回归测一次推理。

**结论：路 A。** 推理侧 `zipsplat` 与训练侧 `splatfactory` 的依赖集合、torch 版本、Python 版本都不一致，混用一个 env 省下的一次安装，会在后续每次调依赖时反复付出。

## 2. 权重：DA3 backbone 必须先转格式

### 2.1 为什么这一步不能跳

ZipSplat 是**从 DA3-Giant backbone 初始化**的前馈模型，不是从零训。发布的两套东西是分开的：

| 你要做什么 | 需要哪个权重 | 从哪来 |
|---|---|---|
| 推理 / TokenBA / 导出 | `zipsplat` 的模型权重 | 首次使用**自动下载**（`torch.hub`） |
| **重训 / 微调** | **DA3 backbone**，转成 `weights/da3/da3-giant-1.1.pth` | 手动下载 + 手动转换 |

不转的后果：`configs/model/backbone/da3g.yaml` 里写死了 `weights: weights/da3/da3-giant-1.1.pth`，建模型时直接找不到文件。**这不是“可选优化”，是重训的前置条件。**

### 2.2 两条命令（含 `--nested` 的真实含义）

```bash
huggingface-cli download depth-anything/DA3NESTED-GIANT-LARGE-1.1 model.safetensors --local-dir weights/da3
python -m splatfactory.models.encoders.dav3_encoder --size giant --nested \
    --input weights/da3/model.safetensors --output weights/da3/da3-giant-1.1.pth
```

`--nested` 不是“嵌套目录”的意思，源码里写得很清楚：

```python
# dav3_encoder.py 的 __main__
# DA3NESTED-* checkpoints hold the any-view net under `model.da3.*`, the only source of
# the retrained DA3-GIANT-1.1 weights.
if args.nested:
    pre = "model.da3."
    sd = {"model." + k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
sd = {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}
sd = {k.replace(".pretrained", ""): v for k, v in sd.items()}   # 剥 .pretrained
```

三步剥壳的顺序是：**取 `model.da3.*` 前缀 → 去 `model.` → 去 `.pretrained`**。所以：

- **`--nested` 只对 `DA3NESTED-*` 系列有效**。下成普通 `DA3-GIANT` 却加 `--nested`，`startswith("model.da3.")` 一个都不匹配 → 存出空字典 → 训练时 backbone 权重全是随机初始化，**不报错，只是不掉 loss**。
- 反向也不行：下 `DA3NESTED-*` 不加 `--nested`，键会带 `da3.` 前缀 → 加载时全部对不上。

### 2.3 四个档位对应关系

`configs/model/backbone/` 下四份配置，`weights` 字段各不相同，**必须与 `--size` 一致**：

| 配置 | `--size` | HF 仓库 | 输出路径 | `vit_name` | `embed_dim` | `out_layers` |
|---|---|---|---|---|---|---|
| `da3s.yaml` | `small` | `depth-anything/DA3-SMALL` | `weights/da3/da3-small.pth` | `vits` | 384 | `[5, 7, 11]` |
| `da3b.yaml` | `base` | `depth-anything/DA3-BASE` | `weights/da3/da3-base.pth` | `vitb` | 768 | `[5, 8, 11]` |
| `da3l.yaml` | `large` | `depth-anything/DA3-LARGE` | `weights/da3/da3-large.pth` | `vitl` | 1024 | `[11, 17, 23]` |
| `da3g.yaml`（默认） | `giant` | `depth-anything/DA3NESTED-GIANT-LARGE-1.1` | `weights/da3/da3-giant-1.1.pth` | `vitg` | 1536 | `[19, 29, 39]` |

换 backbone 不只是换 `weights`，`embed_dim` / `out_layers` / `alt_start` 等会一起变（`da3s` 的 `alt_start=5`，`da3g` 是 `13`）——所以**必须整个 `model/backbone=da3s` 换文件**，不能只改 `weights` 字段。

小 backbone 的完整两条命令（官方 README 给的就是这个例子，注意**没有 `--nested`**）：

```bash
huggingface-cli download depth-anything/DA3-SMALL model.safetensors --local-dir weights/da3
python -m splatfactory.models.encoders.dav3_encoder --size small \
    --input weights/da3/model.safetensors --output weights/da3/da3-small.pth
```

**只有 GIANT-1.1 需要 `--nested`**，因为只有它发布在 `DA3NESTED-*` 里。这也是官方那句话的意思：“the only source of the retrained DA3-GIANT-1.1 weights”。

### 2.4 补深度用的是另一个模型

别混：**训练 backbone** 是 §2.2 那个（GIANT-**1.1**），**补深度**（`extract_depth`）用的是另一个：

```python
# datasets/scripts/extract_depth.py:50,220
MODEL_NAME = "depth-anything/DA3NESTED-GIANT-LARGE"      # ← 注意没有 -1.1
model = DepthAnything3.from_pretrained(MODEL_NAME).to(f"cuda:{local}").eval()
```

它走 `depth_anything_3` 包自己的 `from_pretrained`（自动下载到 HF 缓存），**不读也不写 `weights/da3/*.pth`**。两者是不同权重、不同加载路径，只是名字像——所以“我已经下了 DA3 权重”不代表能补深度，反过来也一样。

## 3. 启动：三行命令与它们的真实语义

### 3.1 官方三行（逐字取自 README §Training）

```bash
# single GPU
python -m splatfactory.train zipsplat --conf zipsplat
# multiple GPUs on one node
torchrun --nproc_per_node=4 -m splatfactory.train zipsplat --conf zipsplat
# 504 精调（两阶段）
torchrun --nproc_per_node=4 -m splatfactory.train zipsplat-g16 --conf zipsplat model.gaussians_per_token=16
torchrun --nproc_per_node=4 -m splatfactory.train zipsplat-504 --conf zipsplat_ft504
```

命令结构只有三段，多一个字符都不行：

```text
python -m splatfactory.train  <experiment>  --conf <config>
                              ↑            ↑
                              实验名        配置名（configs/<config>.yaml）
                              决定产物目录    决定模型/数据/超参
```

**`<experiment>` 就是输出目录名**，没有别的含义。`zipsplat` → `outputs/training/zipsplat/`。README 原话：“use any name you like”。

### 3.2 五个路径全是硬编码，不可配

`settings.py` 里 `root = Path(__file__).parent.parent`（= 仓库根），所有路径都从它推导：

```python
DATA_PATH       = root / "data/"              # 数据集
CHECKPOINT_PATH = root / "weights/"           # 预训练权重
TRAINING_PATH   = root / "outputs/training/"  # 训练产物
EVAL_PATH       = root / "outputs/results/"   # 评测结果
THIRD_PARTY_PATH= root / "third_party/"
ALLOW_PICKLE    = True                        # torch.load 允许 pickle
```

三个直接后果：

1. **`data/`、`weights/`、`outputs/` 必须相对仓库根**。软链到别的盘可以，但这三个名字不能改；**不要在 yaml 里写绝对路径指望覆盖**，`dataset_dir` 是拼在 `DATA_PATH` 后面的相对段。
2. **想换盘只能 `ln -s`**：`ln -s /mnt/data/zipsplat_data ~/repos/ZipSplat/data`。这是唯一不 patch 源码的换盘方式。
3. **`ALLOW_PICKLE = True` 是安全边界**。`torch.load` 不做 `weights_only` 保护，所以**只加载自己产的 checkpoint**，别加载来路不明的 tar。

### 3.3 实验名与目录的四开关

`create_training_dir` 的语义（`train.py:81-97`）——这是最容易误删东西的地方：

| 参数 | 目录已存在时 | 会不会删数据 |
|---|---|---|
| （都不加） | **`FileExistsError` 直接退出** | 不会 |
| `--overwrite` | 复用，`exist_ok=True` | **不会**，只是允许写进去 |
| `--clean` | `shutil.rmtree` 后重建 | **会，全删** |
| `--restore` | 复用并续训（见 §9.3） | 不会 |

`--ablate` 先建一个**递增数字子目录**（`zipsplat/0`、`zipsplat/1`…）再套用上面的逻辑，适合批量扫参不想手动改名。

**最危险的组合是“以为 `--overwrite` 会覆盖，实际是追加”**：同目录混进两份 run 的 checkpoint，`get_last_checkpoint` 会按数字取到哪份不好说。同名重跑的正确做法是 `--clean`（确认目录对）或换个实验名。

**注意官方报错文案本身也在误导**：`train.py:101` 抛出的是

```
Output directory {output_dir} already exists.
Use --restore to continue training or --overwrite to delete it.
```

但它说的 `--overwrite to delete it` **是错的**——`--overwrite` 在代码里只做 `exist_ok=True`，一行删除逻辑都没有；真正 `shutil.rmtree` 的只有 `--clean`（且还要再判一次 `args.clean`）。所以看到这句提示不要照着做，否则你会以为目录已经清空、实际在里面接着写旧 checkpoint。

### 3.4 `--conf` 的两类覆盖走不同路径

`train.py:108-135` 的分流规则很反直觉：

| 写法 | 走哪条 | 例子 |
|---|---|---|
| key 命中 `configs/` 下的**子目录名**（`model`/`data`/`benchmarks`）或含 `/` | `hydra.compose(overrides=...)` | `data=re10k_dl3dv_252`、`model/backbone=da3s` |
| 其余 | `OmegaConf.merge(..., from_cli)` | `data.batch_size=96`、`model.gaussians_per_token=16` |

实际差别：换**整个配置文件**（`data=xxx`、`model/backbone=da3s`）走 Hydra，是“换成另一份 yaml”；改**单个字段**（`data.batch_size=96`）走 merge，是“在当前配置上改一个数”。两者都能用，但 `data=xxx data.batch_size=96` 这种组合里，**merge 在 compose 之后执行**，所以最终以 `96` 为准。

### 3.5 三个常开的环境相关开关

| 开关 | 实际生效值 | 什么时候改 |
|---|---|---|
| `train.writer` | **`null`**（`trainer.py:217` 的代码默认是 `tensorboard`，被 `configs/zipsplat.yaml` 显式改成了 `null`） | 要看曲线：`train.writer=tensorboard` 或 `[tensorboard,wandb]` |
| `train.compile` | `default`（`torch.compile`，`zipsplat.yaml` 设的；`trainer.py` 默认是 `None`） | 首次编译很慢/显存紧：`train.compile=null` 关掉 |
| `train.mixed_precision` | `bfloat16`（`zipsplat.yaml` 设的；`trainer.py` 默认 `None`） | 老卡（如 V100）不支持 bf16：改 `float16` 或 `null` |

**注意“代码默认值”和“实际生效值”的差别**：`writer` / `compile` / `mixed_precision` 三个都是 `trainer.py` 有默认、又被 `configs/zipsplat.yaml` 覆盖过。讲行为时一律以 `configs/zipsplat.yaml` 为准——`trainer.py` 的默认值只在“整个 `train:` 段缺失”时才露头。

`writer` 传 `null` 是**完全静默**，不是“写到某处但不显示”——`SummaryWriter.__init__` 里 `if not writer: return`，连目录都不建。另外它是**子串判定**（`"tensorboard" in writer`），所以 `[tensorboard, wandb]` 这种列表写法能同时开两个。

## 4. 要准备多少数据

### 4.1 先算每场景的下限（硬门槛，代码）

`_scene_ok()` 与各采样器的 `min_required_images()` 会**同时**过滤，任一不满足就跳过该 scene：

| 约束 | 数值 | 出处 |
|---|---|---|
| 场景视角数 ≥ context + target | **≥ V + 4**，V 最大 24 → **≥ 28** | `multi_view_dataset.py:454` |
| `bounded` 采样器自身要求 | `max(2·min_dist_to_ctx+1, min_dist_between_ctx+1)`；RE10K 参数下 = **36**，DL3DV = **9** | `view_sampler/bounded.py:162` |
| `rank` 采样器 | ≥ 3 | `view_sampler/rank.py:35` |
| `random` 采样器 | ≥ 1 | `view_sampler/random.py:20` |

**结论：按每场景 ≥ 36 张准备**（用 RE10K 那套 `bounded` 参数时）。只满足 28 张仍然会在抽到 V=24 且 `min_dist` 判定不过时被丢掉。跳到 V=2 时 6 张就够，但 V 是随机抽的，不能赌。

被跳过的 scene **不报错**：`_process_scene` 的异常被 `except Exception` 吞掉（`multi_view_dataset.py:200`），只在 `logger.debug` 里留一行。所以“损失不降但也不崩”通常就是全被跳了。

### 4.2 要多少个 scene

| 目标 | scene 数 | 每场景图 | 能验证什么 | 直观耗时 |
|---|---|---|---|---|
| **冒烟** | 20–50 | 36–80 | 转换、补深度、shard 读取、训练循环、loss 下降、无 NaN | 单卡数小时 |
| **方向性验证** | 200–500 | 36–120 | 改动的方向对不对（不是复现指标） | 单卡 1–3 天 |
| **小规模重训** | 2,000–5,000 | 36–200 | 能否在新域（例如人像）上稳定收敛 | 多卡数天 |
| **官方复现** | RE10K ≈80K clip + DL3DV 10,510 scene | 数十到数百 | 论文数字 | 16×GH200 |

500 scene 以下不要期待泛化。官方 252 配方是 ~9 万个 scene 抽 45 万步、全局 batch 384 场景/步，等于同一批场景被反复访问上千次——小数据的“看过很多步”不等于“见过很多场景”。

### 4.3 换算成磁盘

```text
磁盘 ≈ scenes × 平均视角数 × (单张 JPEG + 单张 depth WebP) × 2~3
```

后一个 ×2~3 是 shard 冗余 + 补深度时的临时重写（`extract_depth` 走临时文件再原子重命名，峰值接近 2 倍）。参考量级：RE10K + DL3DV 960P ≈ 2.8 TB 原始，转换加补深度后按 TB 计。

自己造数据时可以省：**先把长边缩到训练分辨率再打包**（`resize` 脚本），别让 4K 原图进 shard 再靠 `preprocessing.resize` 在线缩——那是白烧 IO 和 CPU。

### 4.4 开跑前必须具备的环境

环境与权重已详述于 [§1](#1-环境从零到能跑-trainpy) 和 [§2](#2-权重da3-backbone-必须先转格式)，这里只留一张清点表，确认没有漏项：

| 类别 | 具体内容 | 详见 |
|---|---|---|
| 代码 | 官方仓 `cvg/ZipSplat` + 独立的 `splatfactory` env（Python 3.12、torch cu128、gsplat、nvcc） | §1.1 |
| 权重 | **DA3 `DA3NESTED-GIANT-LARGE-1.1`** 转成 `weights/da3/da3-giant-1.1.pth` | §2.2 |
| 包 | `depth_anything_3`（`splatfactory/[data]` extra） | 仅补深度时需要 |
| 显卡 | 补深度、`precompute_rankings` 都要 GPU | 单卡可跑，`torchrun` 可多卡 |
| 授权 | DL3DV / ScanNet++ / Matterport 类需申请或签协议 | 脚本只从官方 host 取，不绕过条款 |
| 磁盘 | `data/`、`weights/`、`outputs/` 都在仓库根下，换盘只能软链 | §3.2 |

## 5. 什么样的数据

### 5.1 五条硬要求

| 项 | 要求 | 不满足会怎样 |
|---|---|---|
| **相机模型** | pinhole，**无畸变**。有畸变必须先 undistort（官方 convert 会做） | 边缘几何错位，网络学到系统性偏移 |
| **位姿** | **OpenCV c2w**，12 个数（R 展平 + t） | 存成 w2c 或 4×4 会在归一化后得到镜像场景，训练不报错但结果错 |
| **深度** | 默认配方**必须有**（见 2.2） | 该 scene 静默跳过，训练跑空 |
| **基线** | 相邻视角要有平移，不能纯旋转 | 三角化退化，几何监督失效 |
| **分辨率** | 不低于训练裁剪尺寸，**不能靠 upscale** | 官方按“源图 ≥ 裁剪尺寸”过滤宽高比预设 |

### 5.2 深度为什么是“必须”，而不是“可选”

`compute_scene_scale()` 在 `normalize_baseline=False`（默认）时走的是“深度点到原点距离的中位数”，**没有有效深度就直接 raise**：

```python
if not depth_mask.any():
    raise ValueError("No valid depth for scale normalization")
```

这个异常被 `_process_scene` 外层吞掉 → 该 scene 被跳过。**所以“只给 RGB 文件夹”等于全量静默跳过**，屏幕上看不出任何错误。

只有三种情况能不要深度：

| 写法 | 结果 |
|---|---|
| `normalize_baseline: start_end` | 用首尾 context 相机的距离定尺度，只需位姿 |
| `normalize_baseline: max_pairwise_d` | 用相机间最大距离 |
| `scene_scale_constant: <float>` | 直接给固定逆尺度 |

但注意：即使这样绕开尺度，**GeoCE（0.05 权重）仍然读 `depth_mask`** 来判定 patch 有效性。无深度时 `min_valid_frac=0.5` 判不过，GeoCE 对整场景退化为 0，你训练的就是“去掉几何约束项的 ZipSplat”。`depth_weight` 默认 0，所以渲染深度 L1 不是问题，问题是尺度与 GeoCE。

### 5.3 人像/UE 渲染特有的三条

1. **脸在画面里太小等于没数据**。504 长边、9:16 裁剪后一件 1080p 人像的脸可能只有 40–60 px；网络把脸压进 token 的 patch 后只剩几个 token。相机要推近，或裁到上半身。
2. **背景占主导**。人像场景里大面积的墙/地面会主导渲染损失与 GeoCE。要么背景干净，要么接受“模型主要在学背景”。
3. **多机位要有真实视差**。绕人 360° 但半径固定、只转向 = 纯旋转，对几何无信息。机位要同时有角度和距离变化。

## 6. 数据长什么样：shard 结构

官方不用图片文件夹，用 **tar shard 流式读取**（`datasets/README.md`、`utils/io.py`）。

### 6.1 目录树

```text
data/<dataset>/<HxW>/
├── train-scenes/
│   ├── shard-000000.tar        # 默认 glob 是 shard-*.tar
│   ├── shard-000001.tar
│   └── index.json              # {scene_key: "shard-000000.tar"}
└── test-scenes/                # 同结构；验证集从这里读
    ├── shard-000000.tar
    └── index.json
```

- `<HxW>` 是**源分辨率**（如 `360x640`、`540x960`），不是训练分辨率；目录名写错不会有自动纠正。
- `index.json` 只用于**数 scene**（`composed.py:_count_scenes`）。缺了会退化成扫所有 tar，慢但能跑（有 warning）。
- `shard_glob` 默认 `shard-*.tar`；只有 `mipnerf360` 那种“一场景一 tar”的写法用 `*.tar`。

### 6.2 一个 tar 内部的成员（精确命名）

由 `io.write_scene_to_tar()` 决定，`{key}` 是场景 ID（也当文件名前缀）：

| 成员 | 形状 / 格式 | 必需 |
|---|---|---|
| `{key}.meta.json` | `{"num_views": N, "has_depth": bool, ...}` | 是 |
| `{key}.cameras.npy` | `(N, D) float32`，`D ∈ {6, 8, 10}` | 是 |
| `{key}.poses.npy` | `(N, 12) float32`，**c2w** | 是 |
| `{key}.img{i}.{jpg\|png\|webp}` | 原始字节透传，扩展名按 magic bytes 判 | 是 |
| `{key}.dep{i}.webp` | log 量化 uint8，`0` = 无效 | `has_depth=true` 时 |
| `{key}.depth_ranges.json` | `[[d_min, d_max], ...]` 每视角一对 | `has_depth=true` 时 |
| `{key}.rankings.npy` / `.overlaps.npy` | `(N, k) int16` / `(N, k) float32`，每视角 k 个最共视视角（自己排第一） | `rank` 采样器需要 |
| `{key}.seen_by.npy` / `.sees.npy` | 共视反向索引（`RANKING_MEMBERS` 另两项） | `rank` 采样器需要 |
| `{key}.cov{i}.webp` / `.seg{i}.webp` / `.dyn{i}.webp` | 共视掩码 / 实例图 / 动态掩码，都是二进制 WebP | 可选 |
| `{key}.times.npy` / `.time_ids.npy` / `.cam_ids.npy` | `float32 (N,)` / `int32 (N,)` / `int32 (N,)` | 可选 |
| `{key}.tracks_xyz.npy` / `.tracks_vis.npy` / `.tracks_seg.npy` | 轨迹坐标 / 可见性 / 语义（`TRACK_MEMBERS`） | 可选 |

**`{key}` 有三条命名约束**（`io.py` 的读取端决定，写错了不报错、只错位）：

1. **不能含 `.`**。`_parse_tar_entry` 的调用方用 `member.name.split(".")[0]` 反推 scene key（`io.py` 的 `read_scenes_from_tar` 与 `iter_scenes_from_tar` 都是），所以 `scene.001` 会被截成 `scene`——同一 shard 里所有带点号的场景会**合并成一个**，`num_views` 对不上后被 `_scene_ok` 静默丢弃。用 `scene001` / `scene-001` / `scene_001` 都行。
2. **不能含 `.img` / `.dep` / `.cov` / `.seg` / `.dyn` 这些子串**。解析按 `elif` 链做子串判定（`".img" in name` → `".dep" in name` → …），取 index 时写死 `name.split(".img")[1].split(".")[0]` 再 `int()`。key 一旦带这些子串，**别的成员**会先命中错的分支：key=`a.img` 时 `a.img.dep0.webp` 命中 `.img`，`split(".img")[1]` 得到 `.dep0.webp`，再去 `split(".")[0]` 得空串，`int('')` 直接抛 `ValueError: invalid literal for int() with base 10: ''`（已实测）。**用 `scene_0001` 这种纯字母数字加下划线的 key 最稳。**
3. **同一 scene 的成员必须连续写入**。`iter_scenes_from_tar` 的注释写明 "Assumes scenes are stored contiguously (guaranteed by write_scene_to_tar)"——它是遇到 key 变化就 `yield`。所以追加写 shard 时不能多进程各自往同一 tar 加不同 scene，要串行 or 一进程一 tar。

### 6.3 相机与位姿的具体编码

**Camera**（`geometry/cameras.py`）——`data_` 最后一位可以是 6/8/10：

```python
# 6 维：无畸变
[w, h, fx, fy, cx, cy]
# 8 / 10 维：后接畸变参数
[w, h, fx, fy, cx, cy, k1, k2, ...]
```

主点按 COLMAP 口径（左上像素中心在 `(0.5, 0.5)`）。缩放/裁剪时官方用 3×3 图像变换矩阵同步改 `w,h,fx,fy,cx,cy`，不建议自己手算。

**Pose**（`geometry/poses.py`）——固定 12 维，**c2w**：

```python
# 4x4 w2c 或 c2w 转成 12 维
R, t = T[:3, :3], T[:3, 3]
pose_12 = np.concatenate([R.flatten(), t])   # (12,)
```

### 6.4 深度编码

`io.encode_depth()` 做的是 **log 空间量化到 uint8，再 WebP lossless**：

1. 取有效像素的 p0.1 / p99.9 作为 `[d_min, d_max]`；
2. 范围外像素写成 `0` = 无效；
3. 范围内按对数映射到 `1..255`；
4. 返回 `(webp_bytes, d_min, d_max)`，后者存进 `depth_ranges.json`。

这意味着：**深度是相对量化的，必须和 `depth_ranges` 一起存**。只拷 `.dep{i}.webp` 不给 ranges，解码会得到全错的比例。

**精度实测**（本机跑 `encode_depth`→`decode_depth` 往返，40×56 梯度深度 `0.8→12.0` 米）：

| 项 | 结果 |
|---|---|
| 形状 | `(40,56)` → `(40,56)`，**不转置** |
| 范围内相对误差 | 均值 **0.27%**，p99 0.53% |
| 无效像素（输入 `-1`） | 解码后仍是负值，正确保留 |
| 有效像素被误标无效 | **6 / 2240**（0.27%），都在 0.8 和 12.0 两个端点上 |

最后一行是唯一需要留意的：`d_min/d_max` 取自 p0.1/p99.9，**落在这两个百分位之外的像素会被写成 0（无效）**，即使它原本是有效深度。所以极少数端点像素会丢，但 `min_valid_frac=0.5` 和 `depth_mask` 的统计不会被影响。

两个退化分支也实测过：

| 输入 | `d_min/d_max` | 解码结果 |
|---|---|---|
| 整图常数 `3.0` | `3.0 / 3.0`（`d_max-d_min < _DEPTH_EPS`） | 全图 `3.0`，精度无损 |
| 常数 `2.5` + 对角 `-1` | `2.5 / 2.5` | `-1` 保住，其余 `2.5` |
| **整图全无效**（`-1`） | **`0.0 / 0.0`** | 全图 `-1` |

也就是说“深度图大面积常数值”不会崩，只是丢掉真实起伏；而**全无效的深度会写 `d_min=d_max=0.0`**，此时 `compute_scene_scale` 拿到的 mask 全 False → 直接 raise → 场景被静默跳过。这正是 §5.2 那条结论的底层机制。

## 7. 从自己的图造 shard

仓库没有“给一个 COLMAP 文件夹就出 shard”的通用入口（每个数据集一个 convert 脚本），所以要自己拼装。最小可用流程：

```python
# 在官方仓根目录，conda activate splatfactory 后执行
import json, tarfile
from pathlib import Path
import numpy as np

from splatfactory.datasets.utils.io import encode_depth, write_scene_to_tar

def build_shard(scenes, out_tar: Path):
    """scenes: list[dict]，每项对应一个 scene 的全部视角。同一 tar 必须一次写完。"""
    out_tar = Path(out_tar)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    index = {}
    with tarfile.open(out_tar, "w") as tar:      # 不压缩，成员本来就是 JPEG/WebP
        for scene in scenes:
            write_scene_to_tar(tar, scene)
            index[scene["key"]] = out_tar.name
    return index

def make_scene(key, images, cameras_12, poses_12, depths=None):
    """
    key        : str       scene ID，不能含 '.'、也不能含 .img/.dep/.cov/.seg/.dyn
    images     : list[bytes]  每个视角一张 JPEG/PNG 的原始字节（透传，不解码不重编码）
    cameras_12 : (N, 6)  [w, h, fx, fy, cx, cy]
    poses_12   : (N, 12) c2w，R 展平 + t
    depths     : list[np.ndarray] | None  每视角 (H, W) float32，米
    """
    assert "." not in key, f"scene key 不能含点号: {key}"
    scene = {
        "key": key,
        "cameras": np.asarray(cameras_12, dtype=np.float32),
        "poses": np.asarray(poses_12, dtype=np.float32),
        "images": images,
        "num_views": len(images),
        "has_depth": depths is not None,
        "depths": None,
        "depth_ranges": None,
    }
    if depths is not None:
        enc = [encode_depth(d) for d in depths]     # -> (bytes, d_min, d_max)
        scene["depths"] = [e[0] for e in enc]
        scene["depth_ranges"] = [(e[1], e[2]) for e in enc]
    return scene
```

用法：`train-scenes` / `test-scenes` 各写一次，`index.json` 放在 shard 同级。下面这段是最小完整可跑版，只需把 `load_views()` 换成你自己的读图逻辑：

```python
import cv2
from pathlib import Path

def load_views(scene_dir: Path):
    """读一个场景目录，返回 (images, cameras, poses, depths)。
    这里给的是最小骨架——换成你自己的 COLMAP / UE 导出读法。"""
    files = sorted(scene_dir.glob("*.jpg"))                 # 视角按名字排序
    images, cams, poses, depths = [], [], [], []
    for f in files:
        images.append(f.read_bytes())                       # 原始字节，不重编码
        meta = np.load(f.with_suffix(".npz"))               # 你自己的相机/位姿/深度
        cams.append(meta["K"])                              # [w,h,fx,fy,cx,cy]
        poses.append(meta["c2w"][:3, :4].reshape(12))       # 4x4 先截 3x4 再展平！
        depths.append(meta["depth"].astype(np.float32))     # (H,W) 米
    return images, np.stack(cams), np.stack(poses), (depths or None)

def build_tree(src_root: Path, dst_root: Path, names, per_shard=200):
    dst_root.mkdir(parents=True, exist_ok=True)
    index, pending, shard_id = {}, [], 0

    def flush():
        """把 pending 里的场景写成当前 shard，然后清空。必须一次写完。"""
        nonlocal shard_id
        if not pending:
            return
        name = f"shard-{shard_id:06d}.tar"
        with tarfile.open(dst_root / name, "w") as tar:
            for s in pending:
                write_scene_to_tar(tar, s)
                index[s["key"]] = name          # key -> 该 key 所在的 tar 名
        pending.clear()
        shard_id += 1

    for name in names:
        pending.append(make_scene(f"scene_{name}", *load_views(src_root / name)))
        if len(pending) >= per_shard:
            flush()
    flush()                                      # 别漏掉最后不足 per_shard 的那批
    (dst_root / "index.json").write_text(json.dumps(index), encoding="utf-8")

build_tree(Path("raw/mydata/train"), Path("data/mydata/252/train-scenes"), ["s001", "s002"])
build_tree(Path("raw/mydata/test"),  Path("data/mydata/252/test-scenes"),  ["s001"])
```

收尾三件事：

1. **写 `index.json`**：`{scene_key: out_tar.name}`，否则数 scene 会退化成扫 tar。
2. **train / test 必须两棵树**。`trainer.py:1322` 无条件 `DatasetClass(data_conf, split="val")`，它读的是 `test_shard_dir`；只建 train 会在启动时 `FileNotFoundError`。
3. **shard 大小**：默认按 512 MB 轮转。已有 shard 想重切用 `python -m splatfactory.datasets.scripts.repack <dir> --target-size-mb 512`（原地、按场景原子提交，峰值接近 1× 而不是 2×）。

另外两点容易在“分批生成”时踩到：

- **一个 tar 从头写到尾，别中途关掉再以 `"a"` 追加**。`iter_scenes_from_tar` 靠“key 变化就 yield”切场景，追加时若上一个 scene 的成员被切成两段，第二段会被当成一个新场景（`num_views` 只剩后半），然后被静默丢弃。数据量大就多开几个 `shard-00000i.tar`，别往同一个 tar 里补。
- **`{key}` 不要用带点号的原始文件名**（见 §6.2 的命名约束），UE/Blender 导出的 `scene.0001` 这类要先替换成 `scene_0001`。

**这段代码的实测结果**（3 场景 × 5 视角、`per_shard=2`，跑通写入 + `iter_scenes_from_tar` 读回）：

```text
shard-000000.tar -> 2 scenes ['scene_s001', 'scene_s002']
shard-000001.tar -> 1 scene  ['scene_s003']      # flush() 收尾的那批
index.json       -> {'scene_s001': 'shard-000000.tar', 'scene_s002': 'shard-000000.tar',
                     'scene_s003': 'shard-000001.tar'}
```

两点校准过的细节：

- **`index.json` 只被用来数数量**：`_count_scenes`（`composed.py:109`）就是 `len(json.load(...))`，值（tar 文件名）其实没被读。所以 map 写成 `{key: tar_name}` 只是可读性需要；真正找场景是扫 tar 内容。文件缺失会 warning 并退化成扫 tar，慢但能跑。
- **`c2w` 存 4×4 时不能直接 `.reshape(12)`**，会 `cannot reshape array of size 16 into shape (12,)`。一定先 `[:3, :4]` 再展平——这是 `Pose.data_` 只认 12 维（`R.flatten() + t`）决定的。


### 7.1 没有真实深度怎么办

三种路子，按可靠性排序：

| 做法 | 命令 | 代价与风险 |
|---|---|---|
| **DA3 补深度**（官方做法） | `python -m splatfactory.datasets.scripts.extract_depth data/<ds>/<HxW>/train-scenes` | 需要 GPU + `depth_anything_3`；**原地重写 shard**；长序列用 `--max-views 150` 轮转切块保尺度一致 |
| **UE/渲染器直接出 depth** | 打包时按 3.4 的 log 量化写 | 最准，但要确认是**轴向 Z** 不是射线距离（差一个 `cos`） |
| 绕开尺度归一化 | `normalize_baseline: start_end` 或 `scene_scale_constant` | 能跑，但失去 GeoCE 的深度支撑，等于弱化配方 |

`extract_depth` 只补“没有深度”的 scene，已有深度默认跳过；要重算加 `--overwrite`。

## 8. 产物目录与 checkpoint 的精确语义

### 8.1 一次训练会留下什么

`outputs/training/<experiment>/` 下固定出现这些：

```text
outputs/training/zipsplat/
├── cli_config.yaml          # 你在命令行上敲的原样参数（含 --conf 的覆盖）
├── raw_config.yaml          # Hydra compose 之后的完整配置（未 resolve 插值）
├── config.yaml              # 最终生效配置（插值已 resolve）← --restore 读这个
├── log.log                  # 全量日志
├── checkpoint_<epoch>_0.tar # 完整档（见 8.2）
├── checkpoint_best.tar      # 轻量档，验证 loss 创新低时写
├── checkpoint_last.tar      # 轻量档，每次都写
├── events.out.tfevents.*    # 仅 train.writer 含 tensorboard 时
├── test_<epoch>/<benchmark>/  # 每个 benchmark 的渲染结果与指标
└── <benchmark> -> test_<epoch>/<benchmark>   # 软链，指向最新一次
```

三份 yaml 的区别值得记一下：**出问题时先看 `config.yaml`**，那是真正生效的；`cli_config.yaml` 只记你手敲的，看不出默认值；`raw_config.yaml` 里还有 `${eval:...}` 没算出来。

### 8.2 三种 checkpoint 的字段差异（决定能不能续训）

`save_experiment`（`utils/experiments.py:195`）一次写三档，内容**不一样**：

| 文件 | 何时写 | 含 `model` | 含 `optimizer` | 含 `lr_scheduler` | 含 `epoch` | 含 `eval` |
|---|---|---|---|---|---|---|
| `checkpoint_<epoch>_<iter>.tar` | 每 epoch 末 | ✅ | ✅ | ✅ | ✅ | ✅ |
| `checkpoint_best.tar` | 验证 loss 创新低 | ✅ | ❌ | ❌ | ✅ | ✅ |
| `checkpoint_last.tar` | 每次 | ✅ | ❌ | ❌ | ✅ | ✅ |

**只有完整档能真正续训**（有 optimizer 动量与 scheduler 进度）。两个轻量档是给“加载权重做微调/推理”用的，拿它 `--restore` 会在 `optimizer.load_state_dict` 处缺键。

但反过来：**评测默认就吃 `checkpoint_best.tar`**（`eval.run --checkpoint <实验名>` 走 `get_best_checkpoint`，见 §20.3）。所以 `checkpoint_best.tar` 不是可有可无的附属品——只要你想用实验名评测，它就必须存在。它在验证 loss 每次创新低时才写；如果 `val` 数据有问题或只跑了不到一个 epoch，目录里可能根本没有这个文件，评测会直接 `FileNotFoundError`。

### 8.3 checkpoint 只在 epoch 末产生，`save_every_iter` 是死配置

一个高频误解：`train.save_every_iter: 5000` 看起来像“每 5000 iter 存一次”。实际：

```bash
$ grep -rn "save_every_iter" splatfactory/
splatfactory/trainer.py:219:        "save_every_iter": 5000,
```

**全仓只有一处，是 `default_conf` 里的声明，没有任何读取点**。`train_step` 里也没有中途 `save_checkpoint`。所以：

- 保存频率 = **每个 epoch 一次**，文件名里的 `iter` 恒为 `0` → `checkpoint_<epoch>_0.tar`。
- epoch 长度由 `samples_per_epoch`（未设则按数据集大小）决定。**epoch 越长，checkpoint 越稀**，丢进度风险越大（见 §9.1）。
- 想让保存变密：**只能调短 `samples_per_epoch`**（让 epoch 变短），改 `save_every_iter` 无效。

### 8.4 `keep_last_checkpoints` 默认 1：旧档会被自动删

```python
# trainer.py:222
"keep_last_checkpoints": 1,  # keep only the last X checkpoints
```

每存一次就调 `delete_old_checkpoints(output_dir, 1)`，**只留最新一份完整档**。含义：

- 训 40 个 epoch 后，目录里通常只有 `checkpoint_40_0.tar` + 两个轻量档。**想回头取 epoch 20 的模型是取不到的**。
- 要保留中间档：`train.keep_last_checkpoints=5`（或更大），代价是显存之外的磁盘。
- 清理逻辑对 `_interrupted` 档有特殊照顾（`kept > 0` 时不删），但**默认 `stop_immediately=true` 下压根不会产生 `_interrupted` 档**，见 §9.2。

## 9. 断点续训与中断风险

### 9.1 先记住结论

| 你的操作 | 会发生什么 | 丢多少 |
|---|---|---|
| Ctrl-C（默认配置） | **立即抛 `KeyboardInterrupt`，不写任何 checkpoint** | 从上次 epoch 末到现在，全丢 |
| Ctrl-C（`stop_immediately=false`） | 跑完当前 epoch，正常存盘再退 | 最多丢一个 epoch |
| 训练崩了（OOM 等） | 同上，进程直接死 | 从上次 epoch 末到现在 |
| `--restore` | 从最新完整档接着训 | 不丢 |

### 9.2 Ctrl-C 为什么会丢进度

```python
# trainer.py:547-554
def setup_sigint_handler(self):
    def handler(signum, frame):
        if self.stop or self.conf.stop_immediately:
            raise KeyboardInterrupt      # ← 第一次 Ctrl-C 就走到这
        self.stop = True                 # ← 只有 stop_immediately=false 才优雅停
```

`train.stop_immediately` 的**代码默认值是 `True`**（`trainer.py:242`：`"stop_immediately": True,  # Stop training immediately on SIGINT`），所以第一次 Ctrl-C 直接抛异常；`train.py` 的 `main_worker` 没有捕获它 → 进程退出 → **`save_experiment(stop=True)` 那条 `_interrupted` 分支永远走不到**。

**长训必须显式关掉**：

```bash
... --conf zipsplat train.stop_immediately=false
```

关掉后按一次 Ctrl-C：置 `self.stop=True`，当前 epoch 跑完 → 存 `checkpoint_<n>_0_interrupted.tar` → 退出。这才是“安全停”。

### 9.3 `--restore` 到底恢复什么

```python
# train.py:140-144
if args.restore:
    restore_conf = OmegaConf.load(output_dir / "config.yaml")
    conf = OmegaConf.merge(restore_conf, conf)   # ← 注意参数顺序：conf 在后，优先级更高
    conf.train.load_experiment = args.experiment
    conf.train.load_state = True
```

三件事同时发生：

1. **读旧 `config.yaml` 并 merge**。`OmegaConf.merge(base, override)` 里**后一个参数优先**，这里 `conf` 在后 = **本次命令行给的 dotlist 赢**。所以“`--restore` 会覆盖我的新参数”这个说法是反的——命令行能改；改不了的只是**你没显式给、但想通过改父级 yaml 来改的字段**（父级 yaml 在 `conf` 里也是“旧值已被命令行覆盖后的结果”，而 `restore_conf` 只补 `conf` 里没有的键）。
2. `load_experiment = <实验名>` → 知道去哪找权重。
3. `load_state = True` → `Trainer.load_checkpoint` 才会 `optimizer.load_state_dict` + `lr_scheduler.load_state_dict` + 恢复 `epoch` 与 `tot_it`。

**实操含义**：换数据集续训，仍要显式传 `data.dataset_dir=...`，否则吃到的是旧路径——不是因为旧配置盖掉了你的新值，而是**你压根没给这个键**，`restore_conf` 把它补上了。

**关键差别**：只写 `train.load_experiment=xxx`（不带 `--restore`）时 `load_state` 默认 **False** → 只加载模型权重，**optimizer 归零、epoch 从 0 重来**。这不是续训，是“用别人的权重重新开跑”。

### 9.4 续训会读哪个档

`get_last_checkpoint` 用 `re.findall(r"(\d+)", name)` 取文件名里的数字排序：

```python
# experiments.py:108-118
numbers = re.findall(r"(\d+)", p.name)
if len(numbers) == 0:
    continue          # ← checkpoint_best/last.tar 无数字，被跳过
checkpoints.append((int(numbers[0]), p))
```

所以续训**总是取编号最大的完整档**，`checkpoint_last.tar` 不参与。这解释了为什么“`last` 明明存在却不被用来续训”——它是轻量档，本来就不该续训。

### 9.5 续训实操

```bash
# 中断后接着训（会自动读到最新完整档）
python -m splatfactory.train zipsplat --conf zipsplat --restore

# 续训同时改参数（CLI override 在 merge 之后，能生效）
python -m splatfactory.train zipsplat --conf zipsplat --restore data.batch_size=192

# 换实验名，但从旧实验的权重起（微调，不是续训）
python -m splatfactory.train my_ft --conf zipsplat_ft504 \
    train.load_experiment=zipsplat-g16
```

「微调」和「续训」的区别就在这两个开关：**续训恢复一切状态继续同一段训练；微调只借权重、优化器与 schedule 全新开始**。

## 10. 日志、监控与常见崩溃

### 10.1 日志里该盯哪几个数

默认 `stdout_metrics: [loss/total, lpips, psnr, activated_pct]`，每 `log_every_iter=100` 打一行。四个数的健康区间：

| 指标 | 正常表现 | 异常信号 |
|---|---|---|
| `loss/total` | 前几百步快速下降，之后缓慢 | **完全不动** → 数据全被跳过（§13 第 3 条、§5.2）或 backbone 权重没加载上（§2.2） |
| `psnr` | 随 loss 反向上升 | 涨得极慢 → lr 或 batch 太小 |
| `activated_pct` | 高斯激活比例，通常个位数到十几个点 | 突然飙到很高 → 场景尺度归一化出问题 |
| `lpips` | 平缓下降 | 反弹 → 过拟合或 lr 太大 |

**“loss 不动但进程活着”几乎总是数据侧静默丢场景**，不是模型问题。因为 `_process_scene` 的异常被 `except Exception` 吞掉，只在 `logger.debug` 留一行。

### 10.2 四个常见崩溃与对应处置

| 报错 | 根因 | 处置 |
|---|---|---|
| `assert torch.cuda.is_available()` 失败 | 装的是 CPU torch 或在无卡机 | 重装 cu128 wheel（§1.1） |
| `nvcc not found` / `ninja: build stopped` | 没装 `cuda-toolkit`，gsplat 编不了 kernel | `conda install -c nvidia cuda-toolkit -y`（§1.1） |
| `FileExistsError` | 实验目录已存在 | `--clean`（会删！）或换实验名（§3.3） |
| `FileNotFoundError: .../shard-*.tar` | `dataset_dir` 与实际目录不符 | 看 §6.1 目录约定，注意 `data/<ds>/<HxW>/{train,test}-scenes/` |

`nccl` 卡死要 **2 小时**才超时（`timeout=120min`），调试期建议先跑几步就停，别等。

### 10.3 首次启动为什么慢

三处一次性开销，都发生在“看起来卡住了”的时候：

1. **gsplat 编 kernel**（要 nvcc）——首次前向触发，几十秒到几分钟。
2. **`torch.compile(mode="default")`**——首次编译，大 backbone 上可能几分钟。
3. **dummy forward**——`conf.lazy_init` 默认 `True`，正式训练前先用 `get_dummy_batch()` 跑一遍前向。这一步是**故意设计的**：能在烧掉几小时之前暴露 batch 结构/维度问题。如果它挂了，别急着加卡，先看 batch 形状。

## 11. 完整 runbook：从空机器到开始训练

按顺序执行，每步都有“过没过”的判据。

```bash
# ── 0. 前置：代码与显卡 ───────────────────────────────
nvidia-smi                    # 判据：至少一张卡，驱动能认出
cd ~/repos/ZipSplat           # 判据：这是官方仓，有 splatfactory/ 子目录

# ── 1. 环境（§1）─────────────────────────────────────
conda create -n splatfactory python=3.12 -y && conda activate splatfactory
conda install -c nvidia cuda-toolkit -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e splatfactory/
pip install -e "splatfactory/[xformers]"     # 可选，复现用

# 判据：这三条都不报错
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import omegaconf, hydra, gsplat; print('deps ok')"
python -c "import splatfactory; print('pkg ok')"

# ── 2. backbone 权重（§2）─────────────────────────────
huggingface-cli download depth-anything/DA3NESTED-GIANT-LARGE-1.1 \
    model.safetensors --local-dir weights/da3
python -m splatfactory.models.encoders.dav3_encoder --size giant --nested \
    --input weights/da3/model.safetensors --output weights/da3/da3-giant-1.1.pth

# 判据：打印 "Converted ... -> ... (N tensors)"，N 应是几百上千，不是 0
ls -lh weights/da3/da3-giant-1.1.pth

# ── 3. 数据（§6、§7）──────────────────────────────────
# 自建数据：按 §7 的转换脚本造 shard
# 官方数据：按 §15-S19 下载 + convert + extract_depth
python - <<'PY'   # 判据：shard 能被读出来（§13.1 的完整版）
import glob, tarfile
for t in sorted(glob.glob("data/mydata/252/train-scenes/shard-*.tar"))[:1]:
    keys = {m.name.split(".")[0] for m in tarfile.open(t)}
    print(t, "->", len(keys), "scene(s)")
PY

# ── 4. 冒烟训（§3）──────────────────────────────────────
python -m splatfactory.train smoke --conf zipsplat \
    data.batch_size=8 train.num_steps=50 train.writer=null \
    train.run_benchmarks=null train.compile=null \
    train.stop_immediately=false

# 判据：loss 开始下降；outputs/training/smoke/ 下出现 config.yaml 与 log.log
tail -50 outputs/training/smoke/log.log

# ── 5. 转正式（改实验名，别复用 smoke 目录）──────────────
torchrun --nproc_per_node=4 -m splatfactory.train zipsplat \
    --conf zipsplat train.writer=tensorboard train.stop_immediately=false
```

runbook 里三个“必须显式写”的参数，理由都是前面几节的坑：

| 参数 | 为什么冒烟阶段必须写 |
|---|---|
| `train.run_benchmarks=null` | 收尾会**无条件 `force=True`** 跑全部 benchmark；没备 benchmark 数据必崩 |
| `train.compile=null` | 冒烟只为验证数据，省掉几分钟编译 |
| `train.stop_immediately=false` | 冒烟要频繁 Ctrl-C，默认值会直接丢进度（§9.2） |

## 12. 训练代码必须注意的 6 件事

这几条都是读代码才能发现、看论文看不出来的。

### 12.1 `data.batch_size` 是“全局场景数”，会被除以卡数

```python
# trainer.py:1293 scale_by_device_count
if "batch_size" in data_conf and not batch_size_per_gpu:
    data_conf.batch_size = int(data_conf.batch_size / num_gpus)
logger.info(f"Batch size: global={data_conf.batch_size * num_gpus}, "
            f"per-device={data_conf.batch_size}")
```

252 配置的 384 是 **16 卡 × 24 场景/卡**。单卡直接跑就是 384 个场景/步——按 V=24 算约 1 万张图，必然 OOM。

单卡该填多少有官方参照：`zipsplat-4090.yaml` 写的是 `batch_size: 96`，配 4 张 24 GB 卡，也就是 **24 场景/卡**。所以 3090/4090 单卡从 `24` 起步，显存不够再往下走 §14.6 的退让表。

**注意有个开关能改变语义**：`data.batch_size_per_gpu: true` 时不做除法，`batch_size` 直接当每卡值。自己写配置时如果按“每卡 N 场景”填了数又没设这个开关，多卡跑就会变成 N/卡数，每卡只剩零头。

### 12.2 每 step 的图像数不是常数，会反向波动

采样器每步先随机抽一个视角数 `vc ∈ image_num_range`，再用“图数预算”反推这个 batch 装几个场景：

```python
# multi_view_dataset.py:_sample_batch_params
vc = rng.randint(min_views, max_views)          # 例如 [2, 24]
bs = max(1, self.max_img_per_gpu // vc)         # 图数预算 / 视角数
```

`max_img_per_gpu` 取的是 `conf.get(split + "_batch_size", conf.batch_size)`（`multi_view_dataset.py:153`）——训练时读 `train_batch_size`，没有才退回 `batch_size`；验证时读 `val_batch_size`。按 16 卡 × 24 场景算，每卡每步的真实图像数是 `bs × (vc + 4)`：

| 抽到的 `vc` | `bs`（场景/卡） | 每步图像数 |
|---|---|---|
| 2 | 12 | 72 |
| 4 | 6 | 48 |
| 8 | 3 | 36 |
| 12 | 2 | 32 |
| 24 | 1 | 28 |

**峰值在 `vc` 最小处**（2 个 context 时反推的场景数最多，4 个 target 的附加开销被放大）。所以：

- 估显存按**最坏情况**（约 `bs_max × 6`）算，别按平均值；
- 单卡把 `batch_size` 调小后，`bs` 会更快被 `max(1, ...)` 卡住，此时“多视角”那档实际变成 1 场景 28 图——不会 OOM，但吞吐被拉低；
- 验证集固定 `val_batch_size: 1`，不参与这套退让逻辑，别指望它省显存。

### 12.3 `cam_enc` 恒冻结，backbone 可训但只给 0.1 倍学习率

`models/encoders/dav3_encoder.py:123` 里 `self.cam_enc.requires_grad_(False)` 是**无条件**的，`trainable: True` 也解不开；紧跟着连 `backbone.camera_token` 也一起冻了。源码给的注释很直白：它只在 prior 注入的步上跑，放开会让 DDP 报 unused params。所以：

- 相机 tokenizer 不动，别去找它的 lr 配置项；
- backbone 权重会更新，但 `lr_scaling` 里 `backbone: 0.1` 让它只拿 1/10 学习率；
- `cam_dec.fc` 被单独抬回 `1.0`，这是有意为之——解码头要重新适配你的相机分布。

如果你的数据相机分布和官方差很远（比如 UE 出的理想 pinhole），**优先动 `cam_dec.fc` 的学习率，而不是放开 `cam_enc`**。

### 12.4 `view_schedule` 会偷偷改你的视角上限

`_step_view_schedule()`（`trainer.py:533`）在前 `num_steps × view_schedule` 步里，把训练集的最大视角数从 `image_num_range[0]` 线性抬到 `image_num_range[1]`：

```python
T = int(self.conf.num_steps * schedule_frac)
current_max = min_views + (self._view_target - min_views) * (min(self.tot_it, T) / T)
self._train_dataset.update_image_num_range(new_max=round(current_max))
```

252 配置是 `0.5`（前 22.5 万步视角数才升满），504 微调配置是 `0`。**它只影响训练集**，验证集不动。含义：

- 训练早期实际只看 2–4 个 context，别以为一上来就在练 24 视角；
- 你的数据如果每场景刚好 36 张（下限），`vc` 想抽到 24 是有可能的，但 `bounded` 采样器还要凑够距离约束，实际常抽到中低段；
- 想让模型早点见到多视角，把 `view_schedule` 调小（如 `0.1`），或直接设 `0`。

### 12.5 `--restore` 的 merge 顺序：命令行赢，但没给的键会被旧配置补上

```python
# train.py:140
if args.restore:
    restore_conf = OmegaConf.load(output_dir / "config.yaml")
    conf = OmegaConf.merge(restore_conf, conf)   # conf 在后 = 优先级更高
```

`OmegaConf.merge(a, b)` 里 **b 覆盖 a**。这里 `conf`（本次命令行 + 父级 yaml）在后，所以：

- 命令行显式给的值**优先**，能改；
- 命令行**没给**的键，由 `restore_conf`（旧 `config.yaml`）补上——这是唯一“像被旧配置覆盖”的地方；
- 想改父级 yaml 里的某个字段又不显式传 dotlist，续训时**看不到效果**，因为 `restore_conf` 会把它补回来。要改就显式写。

换数据集续训时一定显式传 `data.dataset_dir=...`，原因同上。

另外 `create_training_dir` 对已存在目录默认 `FileExistsError`，四个开关语义要分清（详见 §3.3）：

| 开关 | 行为 |
|---|---|
| `--restore` | 允许多次写同一目录 + 读回旧 `config.yaml` 合并，续训用 |
| `--overwrite` | 只做 `exist_ok=True`，**不删旧文件**；旧 ckpt 还留着，`keep_last_checkpoints` 会照旧清理 |
| `--clean` | `shutil.rmtree(output_dir)` **真删整个实验目录**再重建，谨慎 |
| `--ablate` | 在目录下自动建递增子目录 `0/ 1/ 2/`，做消融时避免互相覆盖 |

### 12.6 验证集的图像来自 `test` 树，不是从 `train` 里切

`launch_training`（`trainer.py:1315`）无条件构造两份数据集：

```python
train_dataset = DatasetClass(data_conf, split="train")   # 读 train_shard_dir
val_dataset   = DatasetClass(data_conf, split="val")     # 读 test_shard_dir
```

**只建 train 目录会在启动时直接 `FileNotFoundError`**，不会“先训着再说”。所以你至少要准备两棵树，验证集几十个场景即可（`val_samples: 512` 是按样本抽，不是按场景）。

## 13. 开工前检查清单

自建数据踩的坑 90% 集中在“能启动但静默跳过”。逐条自查：

| # | 检查项 | 怎么验 | 不对会怎样 |
|---|---|---|---|
| 1 | `dataset_dir` 下两棵树都在 | `ls data/mydata/252/` 应有 `train-scenes/`、`test-scenes/`，各自含 `shard-*.tar` | `resolve_shard_paths` 拿不到 shard，直接 `FileNotFoundError` |
| 2 | 每场景视角数 ≥ 采样器下限 | 见 §4.1（RE10K 参数 = 36） | 场景被 `_scene_ok` 静默丢弃 |
| 3 | 深度存在且有效 | 抽查 `decode_depth`，正数占比 > 50% | `compute_scene_scale` raise → 被吞 → 全量跳过 |
| 4 | 位姿是 c2w 12 维 | 打印一个场景的 `poses.npy` | 场景镜像，loss 能降但结果错乱 |
| 5 | 内参主点用 COLMAP 口径 | `cx,cy` 为 `w/2, h/2` 附近 | 相机偏移，重影 |
| 6 | `rank` 采样器需要 rankings | tar 内有 `*.rankings.npy`、`*.overlaps.npy` | 用 `rank` 时全部被判“成员缺失” |
| 7 | 目录名与实际内容分辨率一致 | 读一个 scene 的图 shape，确认与目录名（如 `540x960`）相符 | aspect 预设全被过滤 |
| 8 | `preprocessing.resize` 与数据准备阶段对齐 | 252 与 504 不混用同一个实验 | 尺寸不匹配，报错或视野被裁 |
| 9 | scene key 不含 `.` / `.img` 等子串，成员连续 | 读一个 tar，用 `m.name.split(".")[0]` 反推 key 数，应等于你写入的场景数 | 多个场景被并成一个：`meta`/`cameras`/`poses` 互相覆盖、`num_views` 与数组长度对不上 → 抛异常被吞，静默丢场景 |


**最容易忽略的是第 3 条**：日志只有 `debug` 级别，默认看不到。跑之前先把 `logging` 调到 `DEBUG` 一分钟，确认没有成片 `Failed to process scene`。

### 13.1 三十秒连通性自检

不用真训，先确认数据集能被读出来。注意类要和 yaml 的 `name` 对上——`composed` 对应 `ComposedDataset`，它要求 `childs`（见 §6.1 的目录约定）：

```bash
python - <<'PY'
from omegaconf import OmegaConf
from splatfactory.datasets import get_dataset
import glob, tarfile

# 先查 shard 本身有没有崩（第 9 条，不用构造数据集）
for tar_path in sorted(glob.glob("data/mydata/252/train-scenes/shard-*.tar"))[:1]:
    keys = set()
    with tarfile.open(tar_path) as tf:
        for m in tf:
            keys.add(m.name.split(".")[0])
    print(f"{tar_path}: {len(keys)} scene(s), 前三个 = {sorted(keys)[:3]}")
    # 这里如果只有 1 个 key 而你写了多个场景 → key 里带点号了

# 单 child 的最小配置，不必准备十份数据
conf = OmegaConf.create({
    "name": "composed",
    "batch_size": 4,
    "num_workers": 0,
    "image_num_range": [2, 8],
    "num_target_views": 4,
    "childs": {
        "mine": {
            "dataset_dir": "data/mydata/252",     # 下面应有 train-scenes / test-scenes
            "dataset_name": "mydata",
            "weight": 1.0,
            "preprocessing": {"resize": 252, "edge_divisible_by": 14},
            "view_sampler": {"name": "bounded",
                             "min_distance_between_context_views": 8,
                             "gap_multiplier": 11,
                             "max_distance_between_consecutive_views": 22},
        }
    },
})

DatasetClass = get_dataset(conf.name)
ds = DatasetClass(conf, split="train")
print("shards:", len(ds.shard_paths))
b = next(iter(ds.get_loader(num_workers=0)))
print("scene:", b["scene"])
print("context views:", b["context"]["image"].shape)
print("target  views:", b["target"]["image"].shape)
print("depth valid frac:", b["context"]["depth_mask"].float().mean().item())
PY
```

看四个数就够：

- 第一行打印的 **scene 数**对不对（第 9 条）：写进去 10 个场景却只打印 1 个，就是 key 里带了点号或成员不连续；
- `shards: 0` 或直接 `FileNotFoundError` → 路径/命名不对（第 1 条）；
- 构造函数成功但第一次取 batch 就抛异常 → 大概率是场景全被过滤（第 2、3 条），此时把 `logging` 调到 `DEBUG` 会看到成片 `Failed to process scene`；
- `depth valid frac` 接近 0 → 深度没写进去或全被裁掉，`compute_scene_scale` 会 raise；
- `context`/`target` 的 batch 维是 `num_context_views` 和 `num_target_views`，`H×W` 应等于 `resize` 后被 `edge_divisible_by` 对齐的结果。

注意 `get_loader` 用的是 `DataLoader(self, batch_size=None, ...)`——**不做 collate**，`next(iter(...))` 拿到的就是一个 sample 的原始 dict。所以 `b["context"]["image"].shape` 是 `[V, 3, H, W]`（`V` = 这个 sample 抽到的 context 数），而不是带 batch 维的 `[B, V, 3, H, W]`。看到没有 batch 维别以为配置错了；真正的拼 batch 在 `trainer` 侧按场景列表做。


单个 sample 的结构是 `{name, scene, scene_index, context, target, overlap}`，`context`/`target` 各自含 `image`、`camera`、`pose`、`depth`、`depth_mask`、`index` 等（见 `_sample_scene` 的返回处）。所以上面不要去找 `num_views` 这类扁平字段。

`get_dataset()` 走 `splatfactory.datasets.__init__.get_dataset`，按 `name` 动态找 `BaseDataset` 子类，和 `trainer.py:1320` 用的是同一个入口——这个自检通过，训练时的数据构造就不会再出问题。

## 14. 参数配置一览

字段来源三个 yaml 层层合并：`configs/zipsplat.yaml` → `configs/data/*.yaml` → `configs/model/zipsplat.yaml`。改哪一层都行，命令行 dotlist 优先级最高。

### 14.1 数据集相关（`data:`）

| 字段 | 252 默认 | 说明 |
|---|---|---|
| `dataset_dir` | — | 数据根目录，下面直接是 `<HxW>/` |
| `train_shard_dir` / `test_shard_dir` | `${.dataset_dir}/train-shards` / `test-shards` | **base 默认是 `-shards`，官方 yaml 全改成 `-scenes`**；自己建目录时按 yaml 写，别照 base 默认 |
| `shard_glob` | `shard-*.tar` | 文件命名模式，`mipnerf360` 例外为 `*.tar` |
| `batch_size` | 384 | **全局场景数**，会被除以卡数（§12.1） |
| `train_batch_size` / `val_batch_size` / `test_batch_size` | 未设 / 1 / 1 | 设了就优先于 `batch_size`（§12.2 的 `max_img_per_gpu` 读这个） |
| `num_workers` | 8 | 会被"不超过 shard 数"自动压；单机小数据改成 2 |
| `prefetch_factor` | 2 | `num_workers=0` 时自动失效 |
| `image_num_range` | `[2, 24]` | 每步随机抽的视角数区间 |
| `aspect_ratios` | `[1.0]` | 每 batch 抽一次；252 只有 1:1，504 有七档 |
| `zoom_range` | `None` | 逐场景中心缩放裁剪，**只在训练生效**；504 为 `[0.8, 1.0]` |
| `view_schedule` | 0.5 | 视角上限爬坡所占训练比例（§12.4） |
| `num_target_views` | 4 | 每场景额外渲染 4 个 target 做监督 |
| `reference_frame` | `first_cam` | 五选一：`first_cam` / `mean_cam` / `mean_cam_down` / `mean_point` / `mean_point_const` |
| `use_relative_poses` | true | 相对位姿归一化开关 |
| `random_reference_view` | true | 训练时打乱 context 顺序 |
| `normalize_baseline` | false | 尺度归一化方式（§5.2），true 等价 `start_end` |
| `scene_scale_constant` | `None` | 直接给固定逆尺度，跳过 `compute_scene_scale` |
| `near` / `far` | 0.1 / 100.0 | base 默认 `0.01/1000.0`，官方数据配置收紧到 `0.1/100.0`；**在归一化后的坐标系里，不除以场景 scale** |
| `max_pose_jump_ratio` | 10.0 | 相邻帧位移 > 中位数的多少倍就丢该场景；`0` 关闭（504 全局关、视频类单独开） |
| `augmentations` | `{"name": "identity"}` | 默认无增强 |
| `samples_per_epoch` / `val_samples` | 未设 | 见 §14.3 的 epoch 长度说明 |
| `max_samples` | `None` | 兜底上限，`samples_per_epoch` 未设时它决定 `cap` |
| `preprocessing.resize` | 252 | 与目录名必须一致 |
| `preprocessing.edge_divisible_by` | 14 | 边长整除约束（patch 对齐） |

### 14.2 模型相关（`model:`）

| 字段 | 252 默认 | 说明 |
|---|---|---|
| `backbone` | `da3g` | 档位见 §14.4 |
| `gaussians_per_token` | 32 | 每 token 出多少高斯，504 微调降到 16 |
| `query_sample_ratio` | `[0.1, 1.0]` | 查询采样比例区间 |
| `geoce_loss.weight` | 0.05 | GeoCE 权重，**关掉深度会退化为 0** |
| `cone_loss.weight` | 0.01 | 锥形约束 |
| `pose_loss.weight` | 0.05 | 位姿正则 |
| `gaussian_head.mse_weight` | 1.0 | `use_l1_loss: true` 时作 L1 的乘子 |
| `gaussian_head.lpips_weight` | 0.1 | LPIPS 权重 |
| `gaussian_head.depth_weight` | 0.0 | 渲染深度 L1，**默认全关** |
| `gaussian_head.scale_penalty_weight` | 1.0 | 高斯尺度惩罚（防过曝大面片） |
| `gaussian_head.opacity_penalty_weight` | 1.0 | 不透明度惩罚 |

### 14.3 训练相关（`train:`）

| 字段 | 252 默认 | 504 微调 | 说明 |
|---|---|---|---|
| `num_steps` | 450_000 | 100_000 | 总步数 |
| `lr` | 3e-4 | 1e-4 | 微调降一档 |
| `warmup_steps` | 5% | 同 | `LinearLR` 预热 |
| `lr_schedule` | `SequentialLR`(Linear→Cosine) | 同 | 见 §14.5 |
| `clip_grad` | 1.0 | 同 | 梯度裁剪 |
| `optimizer_options.weight_decay` | 0.05 | 同 | |
| `betas` | `[0.9, 0.95]` | 同 | 比常规更快的二阶矩 |
| `lr_scaling` | `{"cam_dec.fc":1.0, backbone:0.1}` | 同 | 首个匹配生效（§12.3） |
| `mixed_precision` | bfloat16 | 同 | |
| `compile` | `default` | 同 | torch.compile |
| `eval_every_epoch` | 40 | 2 | 按 epoch 计，不是按步 |
| `save_every_iter` | 5000 | 同 | |
| `keep_last_checkpoints` | 1 | 同 | 只留最新，旧 ckpt 被删 |
| `best_key` | `loss/total` | 同 | 选最优 ckpt 的指标 |

**`eval_every_epoch` 是按 epoch 算的**，所以要先知道一个 epoch 有多长。`ComposedDataset.__iter__`（`composed.py:168`）的逻辑是：

```python
total = conf.samples_per_epoch if split == "train" else conf.val_samples
cap   = ceil(total / (world_size * num_workers)) if total else conf.max_samples
...
if cap is not None and yielded >= cap: break
```

- **`samples_per_epoch` 有值**（504 配置 80_000）→ 每 worker 只产出 `cap` 个场景就结束，epoch 长度可控，约 `80_000 / 全局 batch_size` 步；
- **`samples_per_epoch` 为 `None`**（252 配置和你的自建配置默认就是 `None`）→ `cap` 也退化成 `max_samples`，通常是 `None`，**一个 epoch 就是把你所有 shard 全遍历一遍**。官方 252 配置注释说 ~680 步一个 epoch 就是按它那份全量数据算出来的。

自己造数据时这一点很关键：**你的数据越小，epoch 越短**，`eval_every_epoch: 40` 可能几十步就跑一次评估，日志被评估刷满、checkpoint 也被反复覆盖。自建数据建议显式设 `samples_per_epoch`（例如 `2000 × 全局 batch`），或把 `eval_every_epoch` 调大。

### 14.4 backbone 四档

配置在 `configs/model/backbone/da3{s,b,l,g}.yaml`，字段完全同构，只有数值不同：

| 档 | `backbone` 值 | `vit_name` | `embed_dim` | `out_layers` / `alt_start` | 权重文件名 |
|---|---|---|---|---|---|
| 小 | `da3s` | `vits` | 384 | `[5, 7, 11]` / 5 | `da3-small.pth` |
| 中 | `da3b` | `vitb` | 768 | `[5, 8, 11]` / 4 | `da3-base.pth` |
| 大 | `da3l` | `vitl` | 1024 | `[11, 17, 23]` / 8 | `da3-large.pth` |
| 巨 | `da3g` | `vitg` | 1536 | `[19, 29, 39]` / 13 | `da3-giant-1.1.pth` |

四档都带 `cat_token: true`、`with_camera_enc: true`，且 `alt_start == qknorm_start == rope_start`（三者成组移动，只改一个会让注意力层的 qk-norm / rope 起始 block 错位）。`num_heads` 不是手填的，由 `${eval:'embed_dim // 64'}` 自动算（1536/64=24 头）。

权重放在仓库根的 `weights/da3/` 下，默认 `da3g.yaml` 写死 `weights/da3/da3-giant-1.1.pth`。显存不够时最先降的是这一档，其次是 `gaussians_per_token`。

### 14.5 学习率调度是两段拼的

```python
SequentialLR(
    milestones=[warmup_steps],
    schedulers=[LinearLR(start_factor=1/warmup, end_factor=1.0),
                CosineAnnealingLR(T_max=num_steps - warmup, eta_min=0.0)],
)
```

含义：前 5% 步线性升温，之后余弦退到 0。`on_epoch: false` 表示按**步**更新，不是按 epoch。

自己改 `num_steps` 时，`warmup_steps` 是 `${eval:...}` 动态算的，会跟着变——但如果你手写死一个数，余弦段的 `T_max` 也要同步改，否则尾巴退不完。

### 14.6 降配参考

仓库自带 `configs/zipsplat-4090.yaml`（4×4090 24 GB，24 图/GPU），直接当模板：

```yaml
defaults:
  - zipsplat        # 继承主配置
model:
  use_checkpoint: true          # 梯度检查点，省显存换时间
  backbone:
    use_checkpoint: true
data:
  batch_size: 96                # 全局值 = 4 卡 × 24；单卡要改成 24
train:
  eval_every_epoch: 5           # 注意在 train: 下，不在 eval:
  benchmark_every_epoch: 5
```

单卡按这个顺序往下退，每次只动一档：

| 顺序 | 动作 | 影响 |
|---|---|---|
| 1 | `data.batch_size: 96 → 24` | 单卡必做，否则 96 场景/步直接 OOM |
| 2 | `model.use_checkpoint: true` + `backbone.use_checkpoint: true` | 省显存，慢约 20–30% |
| 3 | `model.backbone: da3g → da3l` | 1536→1024 维，参数量约减半 |
| 4 | `backbone: da3b` / `da3s` | 再降到 768 / 384 维 |
| 5 | `gaussians_per_token: 32 → 16` | 高斯数减半，渲染开销降 |

benchmark 是**必踩的坑**，必须先关掉再自己训。`launch_training` 启动时会对 `run_benchmarks` 里每个名字做 `eval.get_benchmark(bench_name)` 校验（`trainer.py:1342`）；更关键的是 `train_loop` 收尾处无条件跑一次 `run_all_benchmarks(..., force=True)`（`trainer.py:1287`）——**就算你一步都没到 `benchmark_every_epoch`，训练跑到末尾也会去读 `data/dl3dv/540x960` 和 RE10K benchmark 索引，没备数据就是这里崩**。

触发时机要看清：`self.epoch += 1` 在评估**之前**（`trainer.py:1256`），所以 epoch 末尾比较的是自增后的值。第一轮训练完 `epoch=1`，`1 % 40 != 0`，**不会**跑 benchmark；真正周期性触发要等到 `epoch=40`。而 `eval_init` 默认 `False`（`trainer.py:1221`），所以开头也不会强跑。

所以自己训、没准备 benchmark 数据时，必须显式清空：

```yaml
train:
  run_benchmarks: []      # 默认是空元组 ()，主配置覆盖成了两个 benchmark
```

---

下面进入第二半：**用官方数据集复现**。命令都在官方仓根目录执行（`cd ~/repos/ZipSplat`），前缀统一为 `python -m splatfactory.datasets.scripts.`，表里用 `<ds>` 简写。每个数据集都是“先 download 原始包、再 convert 成 shard”。

## 15. 三个层级，别一上来就全量

| 层级 | 数据 | 体积量级 | 能验证什么 |
|---|---|---|---|
| **T0 冒烟** | DL3DV `--sample`（50 scenes）+ Hypersim `--max-scenes 10` | 几十 GB | 转换、补深度、rankings、训练循环是否通（各自验一遍转换，训练只挂一个 child） |
| **T1 复现 252** | RE10K 全量 + DL3DV 960P（至少一个子集） | RE10K 未知 + DL3DV ≈2.8 TB（960P 全量） | 论文 252 配方（450K steps）能否复现趋势 |
| **T2 精调 504** | 10 个数据集 / **12 个 child** 全量 | **≈10 TB 级** | 发布 504 模型的第二阶段 |

T0 要自己写一份只含一个 child 的小 yaml（把 `re10k_dl3dv_252.yaml` 复制一份，删掉一个 child、`batch_size` 按单卡填 24、`num_workers` 改 2）；官方配置没有为小样准备开关，直接改 `batch_size` 跑全量数据会一直读盘。

## 16. T1（252 配方）：只要这两个

| 数据集 | 官方入口 | 下载命令 | shard 目录（配置写死） | 体积 | 备注 |
|---|---|---|---|---|---|
| **RE10K** | [项目页](https://google.github.io/realestate10k/)；脚本从 `http://schadenfreude.csail.mit.edu:8000/re10k.zip` 取 360×640 的 `.torch` 包 | `<ds>.re10k.download` → `<ds>.re10k.convert --num-workers 8` | `data/re10k/360x640` | 以站点为准（未取到 Content-Length） | 无需补深度（转换后由 DA3 补）；`--split all` 默认同时出 train/test |
| **DL3DV** | [GitHub](https://github.com/DL3DV-10K/Dataset)；HF：[960P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P)（另有 [480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) / 2K / 4K） | `<ds>.dl3dv.download --subset 1K --resolution 960P` → `<ds>.dl3dv.convert --resolution 960P --split all --num-workers 8` | `data/dl3dv/540x960` | 960P 全量 ≈2.8 TB | **gated**：先在 HF 页面同意条款并 `huggingface-cli login`；**必须 960P**，480P 出的是 270×480，目录名对不上 |

小样验证用：`<ds>.dl3dv.download --sample`（1K 子集前 50 个 scene）。它仍然走 960P 目录，只是数量少。

## 17. T2（504 精调）：追加的八个

| 数据集 | 官方入口 | 下载命令 | shard 目录 | 体积（近似） | 授权 / 前置 |
|---|---|---|---|---|---|
| **ScanNet++** | [官网](https://kaldir.vc.in.tum.de/scannetpp/)（需签署协议） | **无下载脚本**，用 [官方 toolkit](https://github.com/scannetpp/scannetpp) 拉到 `data/scannetpp_v2/`，再 `<ds>.scannetpp.convert --device dslr --max-side 1080 --num-workers 12`（iPhone 另跑一次 `--device iphone`） | `data/scannetpp_v2/720x1080/{dslr,iphone}` | 1,000+ 场景，体积以协议页为准 | 需注册与签署；转换要 `open3d`（自己渲染 mesh 深度） |
| **ARKitScenes** | [GitHub](https://github.com/apple/ARKitScenes)；资源域 `docs-assets.developer.apple.com/.../arkitscenes/v1` | `<ds>.arkitscenes.download --max-scenes 20`（全量去掉该参数）→ `<ds>.arkitscenes.convert --num-workers 8` | `data/arkitscenes/{480x640,640x480}`（横/竖两棵树） | raw 数 TB（5,047 videos） | 无 gating；转换按 Apple sky_direction 转正，横竖分树 |
| **Hypersim** | [GitHub](https://github.com/apple/ml-hypersim)；资源域 `.../hypersim/v1/scenes` | `<ds>.hypersim.download --max-scenes 10` → `<ds>.hypersim.convert --num-workers 8` | `data/ml-hypersim/768x1024` | 461 场景 ≈1.9 TB | 无 gating；自带深度 |
| **UnrealStereo4K** | [SMD-Nets](https://github.com/fabiotosi92/SMD-Nets)；HF [fabiotosi92/UnrealStereo4K](https://huggingface.co/datasets/fabiotosi92/UnrealStereo4K) | `<ds>.unrealstereo4k.download --sample`（8 环境/80 chunks）→ `<ds>.unrealstereo4k.convert` | `data/unrealstereo4k/540x960` | 较小（80 chunks） | 无 gating；帧间曝光会闪，权重只给 0.02 |
| **BlendedMVS** | [GitHub](https://github.com/YoYo000/BlendedMVS) / [v1.0.0](https://github.com/YoYo000/BlendedMVS/releases/tag/v1.0.0) | `<ds>.blendedmvs.download --num-workers 4` → `<ds>.blendedmvs.convert` | `data/blendedmvs/576x768` | 低分辨率 113 场景 ≈30 GB | 无 gating；唯一航拍/大尺度内容 |
| **CO3D** | [GitHub](https://github.com/facebookresearch/co3d)；`links.json` 给分片地址 | `<ds>.co3d.download --single-sequence`（≈8.9 GB）或 `--categories ... --max-chunks 2` → `<ds>.co3d.convert` | `data/co3d/720s` | 完整 ≈5.5 TB | 非商业条款；50 类物体环绕 |
| **WildRGB-D** | [GitHub](https://github.com/wildrgbd/wildrgbd)；HF [hongchi/wildrgbd](https://huggingface.co/datasets/hongchi/wildrgbd) | `<ds>.wildrgbd.download --max-categories 4` → `<ds>.wildrgbd.convert` | `data/wildrgbd/640x480` | ≈3.37 TB 压缩 | 非商业条款 |
| **G-Objaverse** | [richdreamer 数据页](https://github.com/modelscope/richdreamer/tree/main/dataset/gobjaverse)；tar 源 `virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d` | `<ds>.gobjaverse.download --max-per-category 10`（全量去掉该参数）→ `<ds>.gobjaverse.convert` | `data/gobjaverse/512x512` | 约 280K 对象、40 视角/对象 ≈6.5 TB | 继承底层 Objaverse 资产许可；**`Human-Shape` 是静态人物形体资产，不是真人集** |

上表 8 个数据集 + RE10K + DL3DV = 10 个数据集；但在 `multi_dataset_504.yaml` 里拆成了 **12 个 child**（ScanNet++ 拆 dslr/iphone，ARKitScenes 拆 landscape/portrait），因为同数据集的两种子集目录和 aspect 预设不同。所以配 504 时要准备的是 **12 条 shard 路径**，不是 10 条。

各 child 的 `weight` 不是数据量占比，而是**场景抽样份额**（小集合靠 shard 重复被过采样）：

| child | weight | 采样器 | 说明 |
|---|---|---|---|
| `dl3dv` | 0.32 | `bounded` | 主力；`min_dist 8 / initial 5 / gap×11 / max_consec 22` |
| `scannetpp_dslr` | 0.10 | `rank` | `min_overlap 0.2 / max_overlap 0.8` |
| `co3d` | 0.10 | `random` | 物体环绕，只能随机选 |
| `wildrgbd` | 0.08 | `random` | 同上 |
| `scannetpp_iphone` | 0.08 | `rank` | 与 dslr 同参数，不同目录 |
| `arkitscenes_landscape` | 0.07 | `rank` | 480x640 源，只许横构图 |
| `arkitscenes_portrait` | 0.06 | `rank` | 640x480 源，只许竖构图 |
| `re10k` | 0.05 | `bounded` | 从 252 的 0.5 降到 0.05——"已被 init ckpt 解决，只留个底" |
| `hypersim` | 0.05 | `rank` | 自带深度 |
| `gobjaverse` | 0.05 | `random` | 512x512 渲染，能覆盖全部 aspect |
| `unrealstereo4k` | 0.02 | `rank` | 只有 8 环境，曝光会闪 |
| `blendedmvs` | 0.02 | `random` | 唯一航拍大尺度 |

两个只有 504 才有的字段：`zoom_range: [0.8, 1.0]`（逐场景中心缩放裁剪，按源分辨率 clamp 保证不上采样）、`max_pose_jump_ratio: 0`（关掉——开着会砍掉约 27% 的 ScanNet++ 窗口，那是手持晃动不是镜头切换；视频类 child 单独开回 10.0）。

## 18. 转完之后按这个顺序处理

```bash
cd ~/repos/ZipSplat
M="python -m splatfactory.datasets.scripts"

# 1) 补深度：只有 RE10K / DL3DV 需要（其它数据集自带 depth）
$M.extract_depth data/re10k/360x640/train-scenes
torchrun --nproc_per_node=4 -m splatfactory.datasets.scripts.extract_depth \
    data/dl3dv/540x960/train-scenes --max-views 150

# 2) 共视排序：只有 rank 采样器的数据集需要（注意 ScanNet++/ARKitScenes 各有两棵树）
$M.precompute_rankings data/scannetpp_v2/720x1080/dslr/train-scenes \
                        data/scannetpp_v2/720x1080/dslr/test-scenes
$M.precompute_rankings data/scannetpp_v2/720x1080/iphone/train-scenes \
                        data/scannetpp_v2/720x1080/iphone/test-scenes
$M.precompute_rankings data/arkitscenes/480x640/train-scenes \
                        data/arkitscenes/480x640/test-scenes
$M.precompute_rankings data/arkitscenes/640x480/train-scenes \
                        data/arkitscenes/640x480/test-scenes
$M.precompute_rankings data/ml-hypersim/768x1024/train-scenes \
                        data/ml-hypersim/768x1024/test-scenes
$M.precompute_rankings data/unrealstereo4k/540x960/train-scenes \
                        data/unrealstereo4k/540x960/test-scenes

# 3) 可选：先缩一次，省训练时的 CPU/IO
$M.resize data/dl3dv/540x960/train-scenes \
    --output data/dl3dv/252x252/train-scenes --size 252 --num-workers 32
```

三点约束：

- `extract_depth` 是**原地重写 shard**（临时文件 + 原子替换），会调 DA3 GIANT-LARGE，要有 GPU 与足够时间；`--max-views` 把长序列轮转切块，保证同一场景的深度尺度一致。
- `precompute_rankings` 也写回 shard，已算过的场景会跳过，重跑是 no-op；它只读 depth/camera/pose，所以**必须放在补深度之后**。
- 若做了第 3 步预缩，记得把 yaml 里的 `dataset_dir` 改到 `252x252` 那份，否则仍是训练时在线缩放。

## 19. 六个容易踩的坑（官方数据集）

1. **DL3DV 默认 480P**。不加 `--resolution 960P` 会下 270×480，而配置要 `data/dl3dv/540x960`，目录名对不上不是“改个名”能修的。
2. **DL3DV 是 gated**。脚本会先 `verify_hf_access`，没在 HF 页面同意条款就直接退出，报错里给了页面链接。
3. **ScanNet++ 没有下载脚本**。它是签协议分发的，必须用官方 toolkit 自己拉，再 `convert`；别找第三方转存。
4. **G-Objaverse 的 `Human-Shape` 不是真人数据**。它是静态人物形体资产的多视角渲染，学不到身份与真人皮肤细节；要人像得自建身份/sequence 划分。
5. **小数据集的权重不是数据量**。0.02 的 UnrealStereo4K 靠重复 shard 被过度采样，`权重 × 总样本` 不能当“访问了多少唯一场景”。
6. **全量 504 是 TB 级投入**。先跑 T0 冒烟再决定：转换链、补深度、rankings 任一环节错了，全量重来代价很高。

## 20. 评测入口与训练产物对接

### 20.1 两条命令，别混

| 目的 | 命令形态 | 模型从哪来 |
|---|---|---|
| 评**官方发布模型** | `python -m splatfactory.eval.run <benchmark> --conf zipsplat_eval eval.num_views=N` | 配置里写死 HF URL，首次自动下载 |
| 评**自己训的** | `python -m splatfactory.eval.run <benchmark> --checkpoint <experiment> eval.num_views=N` | 你的 `checkpoint_best.tar` |

```bash
# 官方模型（权重首次自动下载）
python -m splatfactory.eval.run dl3dv_benchmark --conf zipsplat_eval eval.num_views=16
# 只前馈，不要 TokenBA
python -m splatfactory.eval.run dl3dv_benchmark --conf zipsplat_eval eval.num_views=16 model.token_ba=null
# 自己的训练结果（<experiment> 就是 outputs/training/ 下的目录名）
python -m splatfactory.eval.run dl3dv_benchmark --checkpoint zipsplat eval.num_views=16
# 自己的结果 + TokenBA（必须显式换成 eval 版模型类）
python -m splatfactory.eval.run dl3dv_benchmark --checkpoint zipsplat eval.num_views=16 model.name=networks.zipsplat_eval
```

**为什么“自己的结果”默认没有 TokenBA**：`--checkpoint` 只覆盖 `model` 段（见 §20.2），而 `model.name` 是从你训练配置里来的 `networks.zipsplat`。TokenBA 定义在 `networks.zipsplat_eval`（`models/networks/zipsplat_eval.py`，`default_conf.token_ba: {}`，非 `null` 即开）。所以想复现论文数字（论文表格是带 TokenBA 的），必须像上面第四条那样显式抬 `model.name`；只想要纯前馈速度就保持默认。

### 20.2 `--checkpoint` 接受三种形态

`io.parse_eval_args` 的分支逻辑：

```python
conf.checkpoint = args.checkpoint if args.checkpoint else conf.get("checkpoint")

checkpoint_name = conf.checkpoint
if conf.checkpoint and not conf.checkpoint.endswith(".tar"):
    if Path(conf.checkpoint).exists():
        checkpoint_dir = Path(conf.checkpoint).absolute()      # ① 绝对/相对目录
        # 若在 TRAINING_PATH 里，退化成相对名，让 tag / 输出目录名保持干净
        if checkpoint_dir.is_relative_to(settings.TRAINING_PATH):
            checkpoint_name = str(checkpoint_dir.relative_to(settings.TRAINING_PATH))
    else:
        checkpoint_dir = settings.TRAINING_PATH / conf.checkpoint  # ② 实验名
    checkpoint_conf = OmegaConf.load(checkpoint_dir / "config.yaml")
    model_conf = OmegaConf.create({"model": checkpoint_conf.get("model", {})})
    conf = OmegaConf.merge(model_conf, conf)                   # 只借 model 段
```

| 你传的 | 走哪支 | 结果 |
|---|---|---|
| `zipsplat` | ② 实验名，拼 `TRAINING_PATH` | 读 `outputs/training/zipsplat/config.yaml` 的 `model` 段 |
| `/abs/path/to/exp`（在 `outputs/training/` 下） | ① 目录存在 | 同上，且 `checkpoint_name` 会被缩成相对名 |
| `/abs/path/elsewhere` | ① 目录存在但不在 `TRAINING_PATH` 下 | 同上，`checkpoint_name` 保留全路径 |
| `xxx.tar` | 都不走（带 `.tar` 后缀直接短路） | 整个块跳过，tar 路径原样交给模型加载 |

**关键设计：只 merge `model` 段**。`data`/`eval` 来自 benchmark 默认值 + `--conf` + CLI override。含义是——**你训练时用的人像数据配置，不会污染评测时的 benchmark 数据配置**，这是好事；但也意味着**评测的分辨率/预处理要自己对齐训练**，否则尺寸不匹配（见 §13 第 8 条）。

### 20.3 传实验名时，实际加载的是 `checkpoint_best.tar`

这一条不看源码绝对猜不到。`--checkpoint zipsplat` 走的是 `experiments.load_experiment`（`io.py:96`），而它内部（`experiments.py:162-173`）：

```python
if exper.suffix != ".tar":
    if get_last:
        ckpt = get_last_checkpoint(exper)   # get_last 默认 False！
    else:
        ckpt = get_best_checkpoint(exper)   # ← 实际走这条
```

`get_best_checkpoint` 无脑返回 `<dir>/checkpoint_best.tar`（`experiments.py:128-135`），**不看 epoch、不看时间**。三个后果：

| 现象 | 原因 |
|---|---|
| 评测结果 ≠ 你最后看到的训练进度 | 用的是验证 loss 最低那一档，不是最后一档 |
| 想评某个指定 epoch 评不了 | 必须改成传 `.tar` 全路径：`--checkpoint outputs/training/zipsplat/checkpoint_40_0.tar` |
| `checkpoint_best.tar` 不存在就崩 | 只有验证 loss 创新低才会写；`val` 数据有问题时它可能一直不产生 |

好消息是 `checkpoint_best.tar` 是**轻量档**（`model`+`conf`+`epoch`+`eval`，无 optimizer），推理刚好只需要这些——所以评测用 best 档是设计上的合理选择，不是 bug。但要对比“不同 epoch 的效果”，就得自己传 tar 路径。

另外 `load_experiment` 里还有一层 merge：`conf = OmegaConf.merge(loaded_conf.model, OmegaConf.create(conf))`（`experiments.py:179`）——`conf` 在后，所以 **§20.2 上面那段从 `config.yaml` 读出的 model 段优先级更高**，checkpoint 内嵌的 conf 只作兜底。两者通常一致，除非你手改过 `config.yaml`。

### 20.4 结果在哪、怎么读

```text
outputs/results/<benchmark>/<tag>/
```

`<tag>` **不是简单取 `--conf` 的文件名**，而是 `io.py:73-86` 的四分支 + 拼接：

```python
name = ""
if args.tag:                        name = args.tag
elif args.conf and checkpoint_name: name = f"{args.conf}_{checkpoint_name}"
elif args.conf:                     name = args.conf
elif checkpoint_name:               name = checkpoint_name
if len(args.dotlist) > 0 and not args.tag:
    name = name + "_" + ":".join(args.dotlist)     # ← 把 "=" 原样拼进目录名
```

所以：

- `--conf zipsplat_eval` → `zipsplat_eval`
- `--checkpoint zipsplat`（无 `--conf`）→ `zipsplat`
- `--conf zipsplat_eval --checkpoint zipsplat` → `zipsplat_eval_zipsplat`
- `--conf zipsplat_eval eval.num_views=16`（无 `--tag`）→ 目录名带上 `_eval.num_views=16`，**里面那个 `=` 和 `.` 会原样进路径**

**所以带 dotlist 时务必显式给 `--tag`**，否则目录名难读、且不同 dotlist 会各开一个目录，容易找不到结果。若 `name` 最终为空（既无 `--conf` 也无 `--checkpoint`），直接 `raise ValueError("No tag provided...")`。

每个 benchmark 报 **PSNR / SSIM / LPIPS + 预测相机的位姿精度**，终端最后还会 `pprint` 一个 `Summary Dict` 和一张 markdown 表。

`eval.num_views=N` 不是“随机抽 N 个视角”——它映射到 `splatfactory/eval/indices/` 里**预置的索引文件**（源码：`if num_views not in indices: raise ValueError(... choose from ...)`）。所以：

- **N 必须在预置列表里**，随便填会直接报错并列出可选值。
- 同一 N 下每次跑的结果**完全可复现**，这是官方特意做的。
- 自己训的模型也要用同一套索引，才能和论文数字对比。

**另一个静默坑：`max_samples`**。`io.py:46-50` 有一段专门针对它的处理（判定在第 50 行、清空在 `if not explicit_max_samples and "max_samples" in conf` 处）——只有**命令行显式给 `max_samples=...`** 才算“我要截断”，yaml 里残留的 `max_samples: 5` 会被强制改成 `None`（默认全量评）。代码注释直说了原因：曾经的 `eval_tokengs_6v` 把 `max_samples: 5` 带进了论文表格。所以：

- 想全量评，**什么都不用做**（yaml 里有也会被清掉）；
- 想只跑几个样本调试，必须命令行给 `max_samples=N`，写进 yaml 无效。

### 20.5 训练时的自动评测 ≠ 这里的手动评测

训练过程中也会跑评测（`run_all_benchmarks` → `outputs/training/<exp>/test_<epoch>/<benchmark>/`），但那用的是**训练配置里的 `benchmarks:` 段**，和 `eval.run` 的 benchmark 类走的是同一套代码、不同入口。

两个要注意的点：

1. **收尾无条件跑全部 benchmark**（`force=True`）。所以 `train.run_benchmarks` 留空是必须的，除非你备好了 benchmark 数据（§11 runbook）。
2. **训练中评估时 `epoch` 已经 +1**（`self.epoch += 1` 在 `run_eval` 之前），所以第一个 `test_1/` 对应的是“第 1 个 epoch 之后”的状态，不是“第 0 个”。

## 21. 与本仓的关系

本仓 `zipsplat/` 只用发布权重做推理、TokenBA 和导出，**不需要上面任何训练数据**。这套流程只在你要自己重训或微调 `splatfactory` 时才用得上；跑通 T0 也不等于复现了官方指标。
