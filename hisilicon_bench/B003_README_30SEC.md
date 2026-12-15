# B003 复现 —— 给同事的 30 秒上手

> 你只需要会 `bash 57_run_b003_finesplat.sh`。其余都不用管。

---

## 1. 前置（一次性）

```bash
# ① 官方 FineSplat 仓（**不要改它**，脚本会检查你有没有偷偷改）
git clone https://github.com/hyebinny/FineSplat.git ~/FineSplat

# ② 两个文件（放进 media_code/hisilicon_bench/，保持仓库原有目录结构）
#    57_run_b003_finesplat.sh   57_b003_finesplat.py

# ③ B003 权重（5.0 GB）放到默认路径，或用 CKPT= 指
#    默认: /mnt/d/dataset/测试数据/前馈重建训练结果/B003-ABLATION_448_P8_GPP64_e3/ckpt_0000000000080000.pt

# ④ 海思数据（34 case，每 case 含 cameras_mvp.json + images/）
#    默认: /mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2
```

### 环境：你自己的 finesplat env 就够（**单 env，已实测**）

```bash
CONDA_ENV=finesplat bash 57_run_b003_finesplat.sh
```

**不需要另外配 env。** 脚本会自动探测 CUDA 头文件位置并补进 `CPATH`——这是单 env
唯一需要额外处理的一点（原因见 §6）。实测与旧版三 env 混搭**逐位一致**（case1 都是 28.5241）。

需要满足的只有：

- env 里能 `import torch / gsplat / lpips / skimage / imageio`
- env 里有 CUDA 头文件（`cuda_runtime_api.h`，conda 装 cuda-toolkit 或 pip nvidia wheel 都算）
- 首次运行会 JIT 编译 gsplat，**约 2～3 分钟**（3090 实测 132 秒），之后有缓存

env 名不是 `finesplat` 就用 `CONDA_ENV=<你的env名>`，或 `FINESPLAT_ENV=<env绝对路径>`。

---

## 2. 跑

```bash
bash 57_run_b003_finesplat.sh                  # 全部 34 例，约 12 分钟（3090）
CASES="case1 case6" bash 57_run_b003_finesplat.sh   # 只跑两个
FORCE=1        bash 57_run_b003_finesplat.sh   # 重跑已有结果
PLY=1          bash 57_run_b003_finesplat.sh   # 额外导 PLY + cameras.json
SAVE_RENDER=1  bash 57_run_b003_finesplat.sh   # 落 704 渲染图
```

**对拍基准**：case1 应该 = **28.5241**。差太多先看 `B003_REPRO_HANDOFF.md` §7 踩坑清单。

---

## 3. 报数时必须写口径

```
输入 448² / 渲染 704² / 10 个输入视角自身（self，自一致，不是留出视角）
cameras_mvp.json 位姿 / 仅 Stage-1 / 白底合成 / 整图 PSNR 无 mask
```

⚠️ 海思每 case 只有 10 帧，**无真留出** → 这组数字**只能证明「模型没坏」，不能证明几何没作弊**。

---

## 4. ⚠️ 只用于 B003，不要拿去跑 B004 / B005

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

## 5. 为什么不用官方 `inference_finesplat.py`

官方入口有三处焊死，B003 走不通（详见 `B003_FINESPLAT_ONESHOT.md` §1）：

1. 无条件挂 stage-2 PTv3 refiner —— B003 只有 stage-1
2. 输入分辨率 = 渲染分辨率 —— B003 要 448 输入 / **704 渲染**（与四方榜同分母）
3. 无条件构造 DA3（1320M / 5GB）—— 已知相机下它的输出被整个丢弃

所以 `57` 用**薄壳**：继承官方 `Stage1Model`，只覆盖 `_build_geometry_modules`（DA3 置 None），
归一化 / raymap / 高斯解码 / gsplat 渲染 / PLY 导出**全部调官方实现**。

**官方仓一行不改** —— 脚本开头会断言内容与 HEAD 一致。

---

## 6. 常见的坑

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

## 7. 文件清单

```
hisilicon_bench/
├── 57_run_b003_finesplat.sh     ← 一键入口
├── 57_b003_finesplat.py        ← 薄壳（唯一需要的 py）
├── B003_README_30SEC.md         ← 本文件（30 秒上手）
├── B003_FINESPLAT_ONESHOT.md    ← 详细说明（为什么这么写 / 实测对拍）
└── B003_REPRO_HANDOFF.md        ← 原 2Xplat 链路交接（43+44 号，可作交叉验证）
```

**不需要**：2Xplat 仓、任何 patch、`finesplat/70·71·72·73`、`11_`/`12_` 薄壳、exp448 yaml。
