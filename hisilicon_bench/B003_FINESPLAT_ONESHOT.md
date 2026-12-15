# B003 官方 FineSplat 一键复现说明

> 交付日：2026-12-15。入口：`hisilicon_bench/57_run_b003_finesplat.sh`
> 配套：`hisilicon_bench/57_b003_finesplat.py`
> **官方 `C:\code\FineSplat` 一行不改。**

---

## 0. 一句话结论

**不用改 `inference_finesplat.py`，也不用改 `6v/posed.yaml`。** 两个都不动，新写一份薄壳即可。

实测 case1 self PSNR@704 = **28.5241 dB**，与 2Xplat 链路逐位一致（见 §4）。

### 给同事：两个脚本放进官方仓根就能跑（已实测）

把 `57_run_b003_finesplat.sh` + `57_b003_finesplat.py` 拷进 FineSplat 仓根（与 `src/` 同级），然后：

```bash
cd /path/to/FineSplat
CKPT=/path/to/ckpt_0000000000080000.pt \
DATA_ROOT=/path/to/海思数据 \
  bash 57_run_b003_finesplat.sh
```

**只需给这两个路径。** `--repo` 自动识别为脚本所在仓根，env / CUDA 头文件自动探测，
产物默认落 `b003_out/`（不动 `src/`）。实测全新 clone + 放入脚本 → case1 = 28.5241，
`git status` 只有 3 个未跟踪项、已跟踪文件零改动。

脚本同样支持放在 `media_code/hisilicon_bench/`（本仓用法），两种放法都实测通过。

---

## 1. 为什么两个都不用改

### 1.1 `inference_finesplat.py` 不改 —— 官方入口有三处焊死

| 官方入口行为 | B003 的要求 | 冲突 |
|---|---|---|
| `load_finesplat()`（第 65-87 行）无条件 `build_finesplat(base, config)` 挂 PTv3 refiner | 只有 stage-1 | 白构造 + `assert not trained` 会因 stage-2 权重缺失报错 |
| `build_dataloader()` → `InferenceDataset` 全流程只有一组 `data.resize_h/w`，**渲染分辨率 = target 图尺寸** | 输入 448 / 渲染 704（分母必须与四方榜一致） | 无法分离输入与渲染分辨率 |
| `load_model()` 走官方 `Stage1Model`，`_build_geometry_modules` 无条件 `DepthAnything3("da3-giant")` | 已知相机（`cameras_mvp.json`），DA3 输出被丢弃 | 白占 1320M 参数 / 约 5 GB 显存 |

**所以走新脚本**，它**继承官方 `Stage1Model`**，只覆盖 `_build_geometry_modules`（`pose_regressor = None`），
其余全部调官方实现：

- 归一化 `_normalize_poses_to_input_frame`（`src/utils/dataset_utils.py`）
- 预处理 `_load_frame_image_and_intrinsics`（PIL LANCZOS + 方形中心裁剪）
- raymap / 高斯解码 / 渲染 `Stage1Model.forward` → `GaussianRenderer.render`（gsplat）
- PLY 导出 `gaussians_to_ply` / `save_scene_cameras`（`src/utils/ply_io.py`）

### 1.2 `6v/posed.yaml` 不改 —— 根本不是同一份配置

那份是 **224² / p4 / gpp4 / 6 输入视角**；B003 是 **448² / p8 / gpp64 / 10 输入视角**。
两处形状耦合，混用会直接形状不匹配：

```
image_tokenizer.1.weight    (256, 768)  = 12 × 8²  ← patch_size 8
gaussian_decoder.1.weight  (1472, 1024) = 64 × 23  ← gaussians_per_patch 64
```

配置直接写在 `57` 的 `MODEL_CFG` 里（注释标了每项为什么是这个值）。
**不从 yaml 读反而更安全** —— 改错 yaml 不会有任何报错，只会静默出坏数字。

---

## 2. 为什么权重能直接灌进官方 `Stage1Model`

2Xplat 的 `TwoExpertModel` 外观分支就是从 FineSplat `Stage1Model` 移植的。实测两仓这几个文件
**逐字节相同**：

```
src/model/dpt_head.py  prope_custom.py  transformer.py  sh_eval.py
src/utils/camera_utils.py
```

B003 `ema` 的 229 个键，模块名与形状全部对齐，**`missing=0`**。最关键的一点：

- 官方 `Stage1Model.load_state_dict` → `_expand_gaussian_head`，第一道短路是
  `image_offset and w.shape == self.gaussian_decoder[1].weight.shape`
- B003 ckpt 里 **`_image_offset_version` 在位** 且形状精确匹配 → **原样透传，不做 layout 转换**

这正是 2Xplat 那边必须打 `[exp448-loadckpt]` 补丁防的坑（不打则 `depth` 被平均、`offset` 清零、
**权重静默损坏不报错**）—— 官方仓的这段实现本身就是对的，不需要补丁。

`unexpected=66` 全部是 `loss_computer.*`：推理模式下 `Stage1Model` 根本不构造该模块
（`stage1.py:794-796`），属设计使然，不是结构错配。脚本对此精确白名单，
**其余任何模块被丢弃一律硬拦**（防「42 层 ckpt 配 14 层模型」这类静默错误）。

---

## 3. 环境：单 env 即可（已实测，与三 env 混搭逐位一致）

**同事配好的官方 finesplat env 直接可用，不需要另外两个 env。**

实测（2026-12-15，WSL/3090）：单 finesplat env 冷启动（gsplat 从零 JIT 编译 132 秒）
跑出 case1 = **28.5241**，与三 env 混搭**逐位一致**。

脚本自动处理唯一的一个坑：**conda env 的 CUDA 头文件位置**。

| 布局 | 头文件在哪 | 脚本怎么处理 |
|---|---|---|
| pip 装 cuda-toolkit（旧） | `$E/include` | 直接用 |
| conda 装 cuda-toolkit | `$E/targets/x86_64-linux/include` | 补进 `CPATH` |
| pip `nvidia-cuda-runtime` wheel | `site-packages/nvidia/cuda_runtime/include` | 补进 `CPATH` |

**两个必须分开的点（都实测踩过）：**

1. `CUDA_HOME` **必须指 env 根**，不能指 `targets/x86_64-linux`。后者虽然有
   `bin/nvcc`，但那只是指向 env 根的**软链**（`-> ../../../bin/nvcc`），nvcc 会去
   `$CUDA_HOME/nvvm/bin` 找 `cicc`（实际在 env 根的 `nvvm/bin/`）→
   `sh: 1: cicc: not found`。
2. include 独立探测后补 `CPATH`。因为 torch 的 cpp_extension 只加
   `-isystem $CUDA_HOME/include`，头文件不在那里就报
   `fatal error: cuda_runtime_api.h: No such file or directory`。

`CUDA_HOME` / `CC` / `CXX` 都可用环境变量覆盖；脚本默认**不覆盖 CC/CXX**，
只有 nvcc 报 `unsupported` 时才需要指一个 gcc 12.x。

---

## 4. 实测对拍（2026-12-15，本机 WSL / RTX 3090）

| case | 本脚本（官方 FineSplat） | 72 号 2Xplat native | 44 号 gsplat 渲 PLY |
|---|---|---|---|
| case1 | **28.5241** | 28.524 | 28.52414 |
| case6 | **24.3820** | 24.382 | 24.38201 |

三条链路**数值等价**（差异在第 4 位小数，来自各自的四舍五入），
高斯数同为 **2,007,040**（448²/10 视角/gpp64）。

→ **本脚本可直接替代 43+44 两段**，且不依赖 2Xplat 仓、不需要任何补丁。

---

## 5. 口径（报数必须一起写）

| 项 | 值 |
|---|---|
| 输入分辨率 | **448**（= 训练分辨率，不外推） |
| 渲染分辨率 | **704**（`--tgt-res` 默认 704，**别改**，改了就与四方榜不同分母） |
| 评测视角 | **10 个输入视角自身**（self，自一致），不是留出视角 |
| 位姿 | `cameras_mvp.json`（海思端侧） |
| Stage | 只跑 Stage-1 |
| 背景 | alpha 合成白底 `rgb + (1-alpha)*1.0` |
| 指标 | 整图 PSNR，clamp 到 [0,1]，无 mask |

⚠️ 海思每 case 只有 10 帧 → 窗口必然被压缩、无真留出，**只能验证「模型没坏」，
不能判断几何作弊**（详见 `B003_REPRO_HANDOFF.md` §6）。

---

## 6. 依赖清单（比 43+44 少很多）

```
media_code/hisilicon_bench/
├── 57_run_b003_finesplat.sh     ← 一键入口
└── 57_b003_finesplat.py        ← 薄壳（唯一需要的 py）
```

**不需要**：`finesplat/70·71·72·73`、2Xplat 仓、任何 patch、`11_known_camera_two_expert.py`、
`12_register_known_camera_model.py`、`configs/stage1/exp448_*.yaml`。

**仍需要**：官方 FineSplat 仓（干净）+ B003 权重（5.0 GB）+ 海思数据（34 case）。

---

## 7. 踩坑（实测）

| 症状 | 根因 | 正解 |
|---|---|---|
| `git status` 报 **117 个文件被改** | Windows 侧 `core.autocrlf=true` → checkout 成 CRLF，WSL 侧按 LF 比较；`update-index --refresh` 无效（stat 缓存不共享） | 判干净用 `git -c core.autocrlf=true diff --quiet HEAD --`；57 号已内置 |
| `import torch` 缺失 | 薄壳函数内按需 import，入口未提前 import | 57 的 `__main__` 已补 |
| 官方入口报 stage-2 权重缺失 | `load_finesplat` 无条件挂 PTv3 refiner | 走 57，不走官方入口 |
| `fatal error: cuda_runtime_api.h` | conda env 头文件在 `targets/x86_64-linux/include`，torch 只加 `-isystem $CUDA_HOME/include` | 脚本自动补 `CPATH`（见 §3） |
| `sh: 1: cicc: not found` | `CUDA_HOME` 指到了 `targets/x86_64-linux`（那里的 nvcc 是软链，cicc 在 env 根 `nvvm/bin/`） | 脚本强制 `CUDA_HOME` 取 env 根（见 §3） |
