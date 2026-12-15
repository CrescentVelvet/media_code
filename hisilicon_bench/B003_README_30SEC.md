# B003 复现 —— 给同事的 30 秒上手

> 你只需要会 `bash 57_run_b003_finesplat.sh`。其余都不用管。

---

## 1. 怎么用（放进官方仓根，两条命令）

把这两个文件**拷进你的 FineSplat 仓根**（和 `src/`、`README.md` 同级）：

```
57_run_b003_finesplat.sh   57_b003_finesplat.py
```

然后：

```bash
cd /path/to/FineSplat
CKPT=/path/to/ckpt_0000000000080000.pt \
DATA_ROOT=/path/to/海思端侧重建拍摄数据v2 \
  bash 57_run_b003_finesplat.sh
```

**就这两个路径需要你给。** 其余全部自动：

- `--repo` → 自动识别为脚本所在的仓根（不用配）
- env → 自动找 `finesplat`，CUDA 头文件三种布局自动探测
- 输出 → 默认落在仓根的 `b003_out/`（不动 `src/`）

env 名不是 `finesplat`？加 `CONDA_ENV=<你的env名>`。

> 脚本也支持放在 `media_code/hisilicon_bench/`（本仓用法），此时 `--repo` 回落到
> `REPO=` 或 `/mnt/c/code/FineSplat`。两种放法都实测通过。

### 跑全部 34 例 / 其它选项

```bash
bash 57_run_b003_finesplat.sh                       # 全部 34 例（缺省）
CASES="case1 case6" bash 57_run_b003_finesplat.sh   # 只跑两个
FORCE=1        bash 57_run_b003_finesplat.sh        # 重跑已有结果
PLY=1          bash 57_run_b003_finesplat.sh        # 额外导 PLY + cameras.json
SAVE_RENDER=1  bash 57_run_b003_finesplat.sh        # 落 704 渲染图
OUT_ROOT=/my/out bash 57_run_b003_finesplat.sh      # 换输出目录
```

**对拍基准**：case1 应该 = **28.5241**。差太多先看 §7 踩坑表。

**首次运行会卡 2～3 分钟**：gsplat 要 JIT 编译 CUDA 扩展（3090 实测 132 秒），正常，等它。

---

## 2. 数据与权重

| 路径 | 内容 |
|---|---|
| `CKPT` | B003 权重 `ckpt_0000000000080000.pt`（5.0 GB） |
| `DATA_ROOT` | 海思数据根，下有 `case<N>_nopose_recentered/cameras_mvp.json` + `images/` |

### 环境要求（自己的 finesplat env 就够，**单 env**）

- env 里能 `import torch / gsplat / lpips / skimage / imageio`
- env 里有 CUDA 头文件（conda 装 cuda-toolkit 或 pip nvidia wheel 都算）

**不需要另外配 env。** 脚本自动探测 CUDA 头文件位置并补进 `CPATH`——这是单 env
唯一需要额外处理的一点（原因见 §7）。实测与旧版三 env 混搭**逐位一致**。

---


## 3. 会不会弄脏官方仓

**不会。** 实测把两个脚本放进全新 clone 的官方仓跑完后，`git status` 只有 3 个未跟踪项：

```
?? 57_b003_finesplat.py      ← 你放进去的
?? 57_run_b003_finesplat.sh  ← 你放进去的
?? b003_out/                 ← 产物
```

`src/` 等已跟踪文件**零改动**。脚本开头会断言这一点（只比已跟踪文件的内容，
未跟踪文件不算改源码，所以放脚本本身不会被拦）。

---

## 4. 报数时必须写口径

```
输入 448² / 渲染 704² / 10 个输入视角自身（self，自一致，不是留出视角）
cameras_mvp.json 位姿 / 仅 Stage-1 / 白底合成 / 整图 PSNR 无 mask
```

⚠️ 海思每 case 只有 10 帧，**无真留出** → 这组数字**只能证明「模型没坏」，不能证明几何没作弊**。

---

## 5. ⚠️ 只用于 B003，不要拿去跑 B004 / B005

本脚本的配置（`57` 里的 `MODEL_CFG`）**是为 B003 的权重形状写死的**：

```
patch_size = 8,  gaussians_per_patch = 64   →  image_tokenizer (256,768) / gaussian_decoder (1472,1024)
stage1/2/3_nlayer = 2 / 4 / 8               →  B003 是 14 层
scale_bias = -6.9,  opacity_bias = 4.0,  sh_degree = 1,  opacity_degree = 0
```

**B004 / B005 请另写新脚本**（照 57 号复制一份改配置），不要改这个：

| 臂 | 与 B003 的差异 | 为什么不能复用 |
|---|---|---|
| B004 depth3x | 层数 2/4/8 → **6/12/24** | 改了层数就得改 `stage*_nlayer`，属另一份配置 |
| B005（E5） | `in_channels` 12 → 24（raymap 加渲染图） | tokenizer 第一层维度变了 |

留着"顺手改几个参数"的口子，迟早有人拿 B003 的脚本喂 B004 权重 —— 脚本里的
`unexpected` 硬拦虽然能挡住，但**正确做法是每个臂一份脚本**，B003 这份保持冻结、只做交付。

---

## 6. 为什么不用官方 `inference_finesplat.py`

官方入口有三处焊死，B003 走不通（详见 `B003_FINESPLAT_ONESHOT.md` §1）：

1. 无条件挂 stage-2 PTv3 refiner —— B003 只有 stage-1
2. 输入分辨率 = 渲染分辨率 —— B003 要 448 输入 / **704 渲染**（与四方榜同分母）
3. 无条件构造 DA3（1320M / 5GB）—— 已知相机下它的输出被整个丢弃

所以 `57` 用**薄壳**：继承官方 `Stage1Model`，只覆盖 `_build_geometry_modules`（DA3 置 None），
归一化 / raymap / 高斯解码 / gsplat 渲染 / PLY 导出**全部调官方实现**。

**官方仓一行不改** —— 脚本开头会断言内容与 HEAD 一致。

---

## 7. 常见的坑

| 症状 | 真因 | 正解 |
|---|---|---|
| `fatal error: cuda_runtime_api.h: No such file` | conda env 的头文件在 `targets/x86_64-linux/include`，不在 `$CUDA_HOME/include`；torch 的 cpp_extension 只会加 `-isystem $CUDA_HOME/include` | 脚本已自动补 `CPATH`，正常不会遇到 |
| `sh: 1: cicc: not found` | 把 `CUDA_HOME` 指到了 `targets/x86_64-linux` —— 那里的 `bin/nvcc` 只是指向 env 根的**软链**，nvcc 会在错误位置找 `cicc`（实际在 env 根的 `nvvm/bin/`） | 脚本已强制 `CUDA_HOME` 取 env 根，正常不会遇到 |
| `ImportError: cannot import name 'csrc' from 'gsplat'` | `CUDA_HOME` 缺头文件，gsplat JIT 失败但报错极具误导性 | 脚本已自动探测；仍失败就 `CUDA_HOME=/path/to/cuda` 手动指 |
| 编译报 `unsupported` | 系统 gcc 版本 nvcc 不支持 | `CC=/path/gcc-12 CXX=/path/g++-12 bash 57_...sh`（脚本默认不覆盖 CC/CXX） |
| 首次运行卡住几分钟 | gsplat JIT 编译，3090 约 132 秒，**正常** | 等它；之后有缓存 |
| `git status` 报 117 个文件被改 | Windows `autocrlf=true`，WSL 按 LF 比较，**纯换行不是真改动** | 忽略；脚本用 `autocrlf=true` 判干净 |
| 数字偏低且无报错 | `--tgt-res` 被改成 448 | 保持 704 |

---

## 8. 文件清单

```
hisilicon_bench/
├── 57_run_b003_finesplat.sh     ← 一键入口
├── 57_b003_finesplat.py        ← 薄壳（唯一需要的 py）
├── B003_README_30SEC.md         ← 本文件（30 秒上手）
├── B003_FINESPLAT_ONESHOT.md    ← 详细说明（为什么这么写 / 实测对拍）
└── B003_REPRO_HANDOFF.md        ← 原 2Xplat 链路交接（43+44 号，可作交叉验证）
```

**不需要**：2Xplat 仓、任何 patch、`finesplat/70·71·72·73`、`11_`/`12_` 薄壳、exp448 yaml。
