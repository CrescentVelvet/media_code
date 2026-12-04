# umvp 实验记录

按日期倒序追加。结论必须能回原始日志/脚本核对，推测一律标【推测】。

---

## 2026-12-04 环境搭建 + 首轮推理打通

### 环境（全部实测，非推测）

| 项 | 值 | 验证方式 |
|---|---|---|
| conda env | `umvp`（python 3.11.18） | `05_check_env.py` 6 项全 ✅ |
| torch | 2.9.1+cu130 | `torch.version.cuda == "13.0"` |
| CUDA 编译器 | conda `cuda-nvcc` 13.0.88 | `nvcc --version` |
| gcc/g++ | conda `gcc_linux-64=12` / `x86_64-conda-linux-gnu-gcc` | 编译成功即证 |
| gsplat | 1.5.3+hb（官方 fork，带 `sh_degree_opacity`） | 自检项 + `csrc.so` 存在 |
| mvp_cuda | 编译成功，`spherical_harmonics_opacity(2, dirs[100,3], coeff[100,9,1])` → `(100,1)` | 自检项 |
| GPU | RTX 3090 24GiB，sm_86 在 torch arch 列表内 | `torch.cuda.get_device_capability` |
| 权重 | `D:\wheel\umvp\umvp_960x540.pt`，717,391,362 B | `stat` + HF Content-Length 一致 |
| 参数量 | 179.3 M（`ema` 213 项） | `06_inspect_ckpt.py` |

### 环境搭建踩的四个坑（都需按序处理，漏一个就卡住）

1. **WSL 无系统级工具链。** `gcc/g++/cmake/make/nvcc` 全 `command not found`，
   `/usr/local/cuda*` 不存在，`sudo` 需密码。→ 全部走 conda env，
   `gcc_linux-64=12` + `cuda-version=13.0` + `cuda-nvcc`。

2. **`cusparse.h` 缺失导致 mvp_cuda 编译失败。**
   报错：`torch/include/ATen/cuda/CUDAContextLight.h:8:10: fatal error: cusparse.h`。
   根因：nvidia channel **没有** `cuda-cusparse-dev`（只有运行时 `libcusparse`）；
   cuSPARSE/cuBLAS 头实际由 pip 的 `nvidia-*-cu13` wheel 提供，落在
   `<env>/lib/python3.11/site-packages/nvidia/cu13/include/`，而 nvcc 只搜 `<env>/include`。
   → `04_link_cuda_headers.sh` 做软链（151 个头），之后编译通过。

3. **`datasets` 装不上（numpy 冲突）。** pyarrow 2.x 要 numpy≥2，官方钉 1.26.4。
   → 确认官方代码**没有 import datasets**（只出现在 requirements.txt），忽略即可。
   numpy 被 torch 依赖拉到 2.4.6 后需手动降回 1.26.4。

4. **下载通道严重分化**（影响首次搭建耗时）：

   | 通道 | 实测速度 |
   |---|---|
   | `github.com` 直连 | 000（不通），需经 10808 代理 200 |
   | `download.pytorch.org`（单连接） | 1.7 MB/s |
   | `mirrors.aliyun.com/pytorch-wheels` | 0.22 MB/s |
   | `huggingface.co` 直连 | 000 |
   | `huggingface.co` 经代理 | 0.15 MB/s |
   | `hf-mirror.com` | 0.66 MB/s ← 权重走这里 |
   | `pypi.tuna.tsinghua.edu.cn` | 2.4～2.5 MB/s（torch 的 nvidia 依赖靠它） |
   | 自写 `pget.py` 8 线程分块 | 1.2～1.5 MB/s（单连接慢时用） |

### 推理链路实测

case10（10 视角 704×704 方图）：

| 配置 | PSNR 全图 | PSNR 有效区 | 耗时 | 峰值显存 |
|---|---|---|---|---|
| 官方 stretch + OpenGL 不翻轴 | 17.83 | — | — | — |
| 官方 stretch + **OpenCV 翻轴** | 23.35 | 23.35 | 0.9s | 4.36 GiB |
| **letterbox + OpenCV 翻轴** | 27.67 | **27.97** | 0.9s | 4.34 GiB |
| 留出 2 视角（letterbox，8 真实 + 8 补帧） | 18.57 | 19.23 | 0.81s | 4.32 GiB |

### 三个已确认的结论

1. **OpenCV 翻轴正确，有数值裁决。** 同一模型同一相机，只改 c2w 的手性：
   OpenCV（右乘 `diag(1,-1,-1)`）23.27 dB vs OpenGL 17.83 dB，差 5.4 dB。
   与 MVP / FineSplat 同口径。`10_convert_hisilicon_cameras.py` 默认走 OpenCV，
   并有 `dot(c2w[:,2], C/|C|) < -0.2` 的朝向自检（实测 -0.995～-0.945）。

2. **官方 `cv2.resize` 各向异性拉伸对方图数据有 3.1 dB 损失。**
   这不是 padding 刷分：严格口径下「只算有效区」letterbox 27.97 vs stretch 23.35（+4.6），
   「有效区再中心裁 10%」27.31 vs 24.21（**+3.1 dB**）。
   centercrop 反而 −2.1 dB，说明不是「裁得越多越好」，是**宽高比不能被压扁**。
   DL3DV 原图是宽幅，官方这个损失不明显；海思 704×704 方图横纵比差 1.76 倍，才放大出来。

3. **海思 10 视角低于模型下界，必须补帧，且指标要标注。**
   v 必须能被 `group_size*4 = 16` 整除（`model/umvp.py:407-419`、`build_perm` 的 assert）。
   10 帧不满足，且 10 的因数里没有 4 的倍数，**没有任何整数 group_size 能救**。
   按官方 root `dataset.py` 的 `all_dup` 语义循环复制末帧补到 16。
   因此留出评测是「8 真实 + 8 重复」，PSNR 19.2 反映的是视角覆盖不足，不是代码错误。
   **对外报数必须写明 n_pad。**

### 未解决 / 待办

- **DL3DV 官方基准尚未复现。** 需要下载 DL3DV-Benchmark（或 RayZer 预处理版
  `dl3dv_benchmark.zip`）才能核对官方 16/32 视角数字。本机当前只有海思数据。
- **速度对标未做。** 官方报的是 B200 + `torch.compile`，本机 3090 eager 0.8～0.9s/16 视角，
  `--compile` 路径未测（首次编译耗时长，且 3090 无 bf16 加速优势）。
- **补帧 vs 真实 16 视角的差距未量化。** 需要等 DL3DV 或海思给多帧数据才能回答。
