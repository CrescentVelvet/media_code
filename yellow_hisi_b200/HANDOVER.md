# 黄区 B200 环境交接说明（写给接手写训练代码的会话）

> 本文件由 2026-12-11 会话生成，交接黄区海思 B200 服务器的**已实测环境事实**。
> **所有数字来自峰哥在黄区手动执行探针后贴回的输出**，不是推测。
> 贴回日志的 commit：`49a20c1`（探针）/ `5a3cacb`（脚本终态）。

---

## 0. 一句话现状

环境**已摸清但尚未建好**。探针阶段完成（5 轮），`10`~`15` 号实操脚本已写好但**还没跑过**。
下一步是峰哥执行 `05_p_stage.sh` + `10_setup_env_2xplat.sh`。

**⚠️ 2026-12-11 重大变更：10 号已改为「复用 env 补依赖」，不再从零建。**
`08_p_env_probe.sh` 实测黄区已有 `finesplat` conda env：
torch `2.10.0+cu128` + gsplat `1.4.0` **QitaoZhao fork**（`SRC=local file:///tmp/gsplat_fork`），
**sm_100 真渲通过 + 内参梯度正常**（`GPU=ok` / `IGRAD=ok 5.205e-04`），
只缺 3 个依赖（`datasets` / `cv2` / `plyfile`）→ 判 `V=CLONE_AND_PIP`。

🔴 **旧的从零建脚本已改名 `10b_setup_env_from_scratch.sh` 并标废弃**：
它 `:340-342` 无条件 `pip install torch==2.10.0 torchvision==0.25.0`，
若 torchvision 版本不同会连带换 torch → gsplat 的 `.so` 链着 torch ABI → **torch 一换就崩**。
**省下 25~55 分钟**（conda 建 env + torch 3GB + gsplat 编译）。

**训练代码已写完**（2026-12-11 本会话）：

| 文件 | 作用 |
|---|---|
| `finesplat/12_register_known_camera_model.py` | 把 11 号薄壳类注册成模块属性（官方 `class_name` 字符串取不到动态生成的类） |
| `finesplat/13_exp448_train.py` | 训练入口：注册薄壳 + `WANDB_MODE=offline` + 建 `api_keys.yaml` 占位 + 转调官方 `main()` |
| `yellow_hisi_b200/14_smoke_200.sh` | 200 步冒烟薄壳（测 s/step 与显存峰值） |
| `yellow_hisi_b200/15_formal_85k.sh` | 正式 85K 薄壳（batch 不给默认值，必须显式传） |
| `yellow_hisi_b200/06_p_transforms.sh` | `transforms.json` 口径探针（跑 23c 之前必须先跑） |
| `finesplat/01g_check_exp448_2xplat_config.py` | 配置语义断言 **60 项**（含两种启动语义） |
| `finesplat/23c_prepare_dl3dv_dir.py` | 已解压目录 → 训练格式（23 号只吃 zip） |

⚠️ **不能直接跑官方 `-m src.commands.train`** —— 会
`ModuleNotFoundError: src.commands.exp448_entry`，必须经 `13_exp448_train.py` 启动。

---

## 1. 机器事实（全部实测）

| 项 | 实测值 | 来源 |
|---|---|---|
| GPU | **NVIDIA B200 × 7 张可见**（物理 8 张，峰哥决定不追） | `G=B200x7` |
| 架构 | **Blackwell sm_100 / compute_cap 10.0** | `nvidia-smi` |
| 驱动 | **595.71.05**（远超 550 要求） | `D=drv595.71.05` |
| **系统 nvcc** | **12.1** ← **编不出 sm_100**（需 ≥ 12.8） | `NV=LOW12.1` |
| 显存 | 厂商规格 192 GB HBM3e（HGX 实配约 180 GB），**未实测** | 厂商文档 |
| 系统 | `GCC 11.4.0` / `glibc 2.35` / `GL=ok` | `VERDICT4` |
| conda | **26.9.4**，已有 **18 个 env** | `CV=26.9.4` |
| Slurm | **无** → 训练用 `nohup` + `torchrun` | `S=NOSLURM` |
| 磁盘 | **51 T** 可用 | `K=51T` |
| 容器 | **无 Docker** | 峰哥确认 |
| 调度 | 裸机，无 tmux/screen（`nohup` 有） | `00_p_precheck` |

### 用卡约定

- 峰哥当前用 **4 号和 5 号卡**（之后可能变）。
- **`CUDA_VISIBLE_DEVICES` 未设置**（`VIS=none`）→ **物理编号即程序内编号**，无重排。
- ⚠️ **卡号只放命令行/环境变量，绝不写进脚本或配置**（峰哥明确说卡号会变）：

```bash
export CUDA_VISIBLE_DEVICES=4,5     # 物理卡号
# 代码里只用 cuda:0 / cuda:1 或 torch.cuda.device_count()
```

> 若将来设了 `CUDA_VISIBLE_DEVICES=4,5`，程序内看到的是 `cuda:0`/`cuda:1`，
> 写死 `cuda:4` 会跑错卡或 OOM。

---

## 2. 网络（关键约束）

| 通道 | 状态 | 备注 |
|---|---|---|
| github SSH | 🔴 **时通时断** | 最后一轮 `ssh-2xplat:NET`、`ssh-gsplat:NET`、`ssh-glm:NET` |
| github HTTPS / codeload | 🔴 同上 | 但 `media_code` 本仓 clone 成功过 |
| **vlfeat.org** | 🔴 **不通** | VGG19 权重 548 MB 下不到 |
| **pypi.org** | 🔴 **不通** | 只能走镜像 |
| pypi 镜像 | ✅ `tuna` / `huawei` / `files.pythonhosted` | |
| download.pytorch.org | ✅ 通（`cu128` 索引 HTTP 200） | |
| huggingface.co / hf-mirror | ✅ 通 | |
| **上行 push** | ❌ **策略阻断** | **不要探测**（可能触发保密审计） |

**结论：所有外部资源靠峰哥在黄区电脑（Windows）手动下载 → 传到服务器。**
已下载的 5 个文件在 `~/w00950754/dataset`。

---

## 3. 路径（`_paths.sh` 已内置，**不用手写 export**）

```
/srv/kirin_descartes_software/home/y00882697/w00950754/
├── code/                      ← HISI_B200_CODE_ROOT
│   ├── media_code/            ← 本仓
│   ├── 2Xplat/                ← 05_p_stage 归位（官方仓）
│   ├── glm_src/               ← 05_p_stage 归位（glm 头）
│   └── _src/gsplat_fork/      ← 05_p_stage 归位（gsplat fork）
├── model/                     ← HISI_B200_MODEL_DIR
│   └── stage1_224res.pt
└── dataset/                   ← HISI_B200_STAGE_SRC（手动下载的资源）
```

| 变量 | 默认值 |
|---|---|
| `HISI_B200_CODE_ROOT` | `$ROOT/code` |
| `HISI_B200_MODEL_DIR` | `$ROOT/model` |
| `HISI_B200_CONDA_ENV` | `2xplat` |
| `HISI_B200_STAGE_SRC` | `$ROOT/dataset` |
| `HISI_B200_GSPLAT_SRC` | `$CODE_ROOT/_src/gsplat_fork` |

`_paths.sh` 已由 `05_p_stage.sh` 与 `10`~`13` 号自动 source。
**已设的同名变量不会被覆盖**（`${VAR:-默认}`），临时换路径照样用 export。

---

## 4. 环境的关键约束（写代码必须知道）

### ① 系统 nvcc 12.1 编不出 sm_100

Blackwell 需 **CUDA Toolkit ≥ 12.8** 才原生支持 sm_100 kernel。
**已解决**：`10` 号用 conda 装 `cuda-nvcc=12.8`（nvidia channel 实测有 `12.8.61`/`12.8.93`），
不依赖系统 CUDA。

> ⚠️ **「编译门槛」和「运行门槛」是两条**：
> - 编 sm_100 kernel：CUDA Toolkit **≥ 12.8**
> - 运行已编好的程序：驱动支持 CUDA ≥ 12.4 运行时即可
>
> 之前把这两条混成一句「CUDA ≥ 12.4」是错的，已更正。

### ② nvcc 与 torch 的 CUDA 必须同档

蓝区 `canada_h100/16_setup_finesplat_env.sh:12` 记着「torch cu126 与 nvcc 12.6 同档最稳」。
`10` 号已改为**按 `CUDA_NVCC_VER` 自动推导 torch 索引**，默认 `cu128 + nvcc 12.8`。

### ③ gsplat 必须用 QitaoZhao fork，且编译要钉 arch

```bash
export TORCH_CUDA_ARCH_LIST="10.0"   # 必须！否则按 torch 默认架构集编，极慢且可能编不出 sm_100
pip install --no-build-isolation "$HISI_B200_GSPLAT_SRC"
```

- 2Xplat README 要求 `QitaoZhao/gsplat` fork（**intrinsic gradient**，本实验 offset 布局依赖它）。
- **已有 env 里的 `gsplat 1.4.0` 是 PyPI 版、疑似非 fork**（`EXIST=fp:torch=2.10.0+cu128,gsplat=1.4.0`）。
  `10` 号会**先 `pip uninstall -y gsplat`** 再装 —— 否则 pip 可能因版本号更高而跳过覆盖。
- 判据（`12` 号真验）：`rasterization` 要有 `render_mode`/`rasterize_mode` 参数 + **内参可导**（官方 gsplat 的 `Ks` 不参与 autograd）。

### ④ `finesplat` env 的 torch 可复用，但 10 号不会用

`10` 号是 `conda create` **从零建**，**不是 clone** —— `finesplat` 里那个 `torch 2.10.0+cu128` 不会被复用，会重装（约 3 GB）。
若想省，可用 `conda create --clone finesplat -n 2xplat`（会连旧 gsplat 一起带过去，但 `10` 号已会自动卸载）。

### ⑤ VGG19 是运行时隐式下载，`os.system` 失败不抛异常

配置 `perceptual_loss_weight: 0.2` → `LossComputer` 无条件 `os.system("wget vlfeat.org/...")`。
wget 挂了只留 0 字节/HTML 文件，到 `scipy.io.loadmat` 才炸，报错离真因很远。

**必须预置并校验**：落点 `$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat`
（`loss.py:107` 写死相对路径，训练 cwd = 仓根），**大小必须精确 534,904,783 字节**。

若拿不到，唯一替代是把 `perceptual_loss_weight` 设 0 —— **那是改配方**，
与官方 `stage1.yaml`（0.2）不一致，**报告必须写明，不能悄悄改**。

---

## 5. 脚本清单与执行链

| 脚本 | 性质 | 作用 | 状态 |
|---|---|---|---|
| `00_p_precheck.sh` | 探针 | 全量自检 11 段 | ✅ 已跑 |
| `01_p_probe.sh` | 探针 | 紧凑探针，回一行 `VERDICT` | ✅ 已跑 |
| `02_p_probe2.sh` | 探针 | GPU 可见性 / conda / 源 | ✅ 已跑 |
| `03_p_conda_cuda.sh` | 探针 | conda 能否装 CUDA ≥ 12.8 | ✅ 已跑 |
| `04_p_gaps.sh` | 探针 | pypi/vlfeat/github/gcc 四项 | ✅ 已跑（`V=2`） |
| `05_p_stage.sh` | 搬运 | **手动资源归位 + 校验** | ⏳ **待跑** |
| `06_p_transforms.sh` | 探针 | **判 `transforms.json` 口径**（换基公式对不对得上） | ⏳ 待跑（数据已在盘上，与环境无关） |
| `08_p_env_probe.sh` | 探针 | **探已有 conda env 能否复用**（判 fork / sm_100 / 内参梯度） | ✅ **已跑**，判 `V=CLONE_AND_PIP` |
| `10_setup_env_2xplat.sh` | 实操 | **复用 finesplat env + 补 3 个依赖**（不重编 gsplat，装后复核） | ⏳ **待跑** |
| ~~`10b_setup_env_from_scratch.sh`~~ | — | ⛔ **已废弃**（无条件装 torch 会毁掉已编好的 gsplat），仅保留参考 | — |
| `11_fetch_repos_weights.sh` | 实操 | 打 4 个补丁 + 下 Stage-1 权重 | ⏳ 待跑 |
| `12_verify_env.sh` | 实操 | **真跑 sm_100 kernel** + 薄壳注册自检（占 GPU） | ⏳ 待跑 |
| `13_gate_checks.sh` | 实操 | 起训前四道硬门 | ⏳ 待跑 |
| `14_smoke_200.sh` | 实操 | **200 步冒烟**：测 s/step 与显存峰值（占 GPU） | ⏳ 待跑 |
| `15_formal_85k.sh` | 实操 | 正式 85K 训练（占 GPU，数小时~数天） | ⏳ 待跑 |
| `_conda.sh` | 共享 | 自动找 conda（免手动 source） | — |
| `_paths.sh` | 共享 | 本机默认路径（免 export） | — |

**执行链**：`00_p→01_p→02_p→03_p→04_p`（✅ 已完成）→ `05_p`（归位）→ `10`→`11`→`12`→`13`
→ `14`（冒烟定 batch）→ `15`（正式）
**`06_p_transforms.sh` 与环境无关**，数据一到就能跑，且**必须先于 `23c` 转换**。

### 手动下载的资源（已在 `~/w00950754/dataset`，峰哥已下好）

| 文件 | 用途 |
|---|---|
| `2Xplat-main.tar.gz` | 训练主仓 |
| `gsplat-main.tar.gz` | QitaoZhao fork（intrinsic gradient） |
| `glm-master.tar.gz` | gsplat 构建需要的头（⚠️ 用 `master`，`main` 是 404） |
| `imagenet-vgg-verydeep-19.mat` | VGG19 感知损失（548 MB） |
| `stage1_224res.pt` | 本实验起点（外观分支，914 键） |

**不用下**：`finesplat_224res.pt`（5.6 GB）、`da3_giant.safetensors`（5.1 GB）。

### `11` 号打的 4 个补丁（官方仓不改逻辑，补丁来自 `finesplat/patches/`）

| 补丁 | 目标文件 | 标记 |
|---|---|---|
| `2xplat_stage1c_offset.patch` | `src/model/model.py` | `[stage1c]` |
| `2xplat_exp448_stop_v10.patch` | `src/commands/train.py` | `exp448-stop` |
| `2xplat_stage1_resume.patch` | `src/utils/training_utils.py` | `[stage1c] 传入则恢复 ckpt 内 EMA` |
| `2xplat_exp448_loadckpt.patch` | `src/model/model.py` | `exp448-loadckpt` |

幂等：按标记串 grep，已在就跳过。`git apply` 不需要 `.git`，tarball 解压的目录可直接打。

---

## 6. `13` 号四道硬门（起训前必须全过）

| 门 | 内容 | 依赖 |
|---|---|---|
| 门 1 | 权重迁移产物 `p4/gpp4 → p8/gpp64` | `finesplat/10_migrate_stage1_p4_to_p8.py` |
| 门 2 | 配置语义 **58 项断言** | `finesplat/01g_check_exp448_2xplat_config.py` |
| 门 3 | 数据清单格式 + 场景可读性 | `HISI_B200_DATA_LIST` |
| 门 4 | 自重建索引等价（真 batch 断言） | — |

> ⚠️ **门 3 最容易错**：2Xplat 的 `data_path` 是**相机 json 路径清单**，
> 不是 `scene_id` 清单（那是 MVP/FineSplat 侧的 `train_scenes.txt` 格式）。
> 依据 `dynamic_dataset.py::_load_scene_paths`：逐行 `readlines`，
> **非绝对路径会拼到「清单文件所在目录」下**。

⚠️ `13` 号需要 `HISI_B200_DATA_LIST`（`_paths.sh` **没有**给默认值，必须显式传）。

---

## 7. 写训练代码时的硬约束

1. **不得出现** `ssh`/`scp`/`rsync` 到主机的命令、主机别名、端口、私钥路径；
   **不得出现** `sbatch`/`squeue`/`scancel`/分区名；**不得出现**蓝区绝对路径
   （`/data/00950754/...`、`/data/sata/...`）。
2. **不得把 `canada_h100/` 的脚本复制过来改路径** —— 「换几个路径就当黄区跑」正是要避免的错误。
3. **不得把 H100（sm_90）经验平移到 B200（sm_100）**：架构代差，batch/显存数值不可照搬。
4. **卡号只放环境变量**，不写进脚本或配置。
5. 入口脚本第一件事打印 `git rev-parse HEAD`（否则贴回的报错无法对应代码版本）。
6. 路径变量用 `: "${VAR:?}"` 严格失败，**不用 `:-default` 猜**。
7. **不要假设断网**：能 `git pull`/`pip install`/下 HF 权重；但**绝不写 `git push`/上传，
   不要探测上行通道**。
8. 结论回填 `EXPERIMENTS.md` 必须标 `来源：黄区手动执行`，与本机/蓝区数据分行，
   **不并排比较、不混算**；不得写「已验证」，写「峰哥执行，日志见 <日期>；AI 未复核机器状态」。
9. ⚠️ **仓库是公开的**（实测无凭据可读）：数据样本、渲染图、日志、checkpoint、
   可还原数据的真实路径**一律不得提交**，回填只写数字与结论。

---

## 8. 协作方式

- **AI 完全无法接触这台机器**：无地址、无凭据、单向网络。所有命令由峰哥手动执行，输出靠他贴回。
- **实时故障排查优先在服务器上输入 `codeagent`**（黄区本地 AI，DeepSeek-v4.1-Flash），
  它能直接读机器实时状态/日志，比「贴回来再判断」快。
- 探针类脚本**只回一行短码**（`VERDICT` / `VERDICT2/3/4` / `STAGE`），细节在
  `/tmp/hisi_b200_*.log`，需要时单取某段。
- 峰哥的偏好：先给结论再给推导；中文；结构化表格 + ✅/⚠️；commit 用 `<项目名>: <描述>`
  前缀、一行标题 + ≤3 行正文；**AI 不得 push**，由他手动推。

---

## 9. 未定 / 待确认

| 项 | 状态 |
|---|---|
| `gsplat 1.4.0` 是否为 fork | `12` 号真验（查 `render_mode`/`rasterize_mode` + 内参可导） |
| 8 张卡只认 7 张 | 峰哥决定不追（不影响用 4/5 号） |
| VGG19 若最终拿不到 | 需峰哥定：换源/代理重跑 `11` 号，或 `perceptual_loss_weight=0`（改配方） |
| 训练 batch / 显存配置 | **尚未实测**，需 `12` 号通过后由实际 s/step 与显存峰值决定 |
| `HISI_B200_DATA_LIST` | 数据清单路径未知，`13` 号需要 |
