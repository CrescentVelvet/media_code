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

---

## 2026-12-04（晚）四方法内插视频 + 公平口径四方对比

需求：每例按输入视角内插渲染视频，四方法（海思 / FineSplat s1 / MVP / U-MVP）同轨迹对比，
产出 PPT。数据与产物均落在 `D:\dataset\测试数据\海思端侧重建拍摄数据v2\<case>\<method>\`。

### 轨迹设计（`_orbit_traj.py`，四方法共用）

| 步骤 | 做法 | 为什么不能换 |
|---|---|---|
| 排序 | **位置 PCA 第一主轴投影**排序 | 这批 case 相机中心散布约 2 m、yaw 仅 ±20°，是小基线**平移**不是环绕。用方位角排序会把链排成来回穿越主体（case10 实测链序 `[2,4,8,9,3,0,5,7,6,1]` 完全不单调） |
| 位置插值 | Catmull-Rom + 段内 smoothstep | C¹ 连续且过控制点；线性插值在控制点有折角、速度突变可见 |
| 朝向插值 | 四元数 SLERP | 神经网络方法每帧重新 look-at 公共注视点（输入 +z 光轴最小二乘交点），PLY 方法插值输入相机朝向 |
| 回程 | ping-pong 倒放 | 10 点 → 9 段 × 12 帧 + 起点 = 108 帧单程，倒放 **216 帧 @ 24 fps** |

**四方法帧数/段长/FPS 必须完全一致**，否则四格不是同一运动进度，拼起来就不能横比。

### 两种渲染方式不可互换

| 方法 | 取数方式 | 关键点 |
|---|---|---|
| 海思 / FineSplat | 读 PLY，独立渲染器 | `f_dc`/`f_rest` 存**原始 SH 系数**（不做 `0.5+C0.x`）；海思相机要翻手性 `w2c = D·Rᵀ·D \| −D·Rᵀ·t`（`D=diag[1,-1,-1]`）；FineSplat 直接用 `context.c2w` |
| MVP / U-MVP | **不导 PLY**，同实例换相机重渲 | opacity 是 `opacity_degree=2` 的球谐（每高斯 9 系数），渲染时 `sigmoid(sh_eval(dir))` 才是 alpha。压成标量会丢整个视角依赖 |

### 渲染器零误差对拍（不是"看起来对"）

在**输入相机原位置**回渲，与已验收 PSNR 逐视角比：

| 方法 | 本脚本 | 参考 | Δ |
|---|---|---|---|
| 海思 | 26.995 | 26.995 | **0.00000** |
| FineSplat s1 | 24.388 | 24.388 | **0.00000** |
| MVP | 25.166 | 25.166 | **0.00000** |
| U-MVP | 27.682 | 27.671 | 0.011（bf16 抖动） |

> MVP 存盘 `psnr.json` 记 24.836 是**旧版脚本遗留**；用当前 `mvp/11_infer_case.py` 重跑得 25.166，
> 与本审计脚本逐视角完全吻合 → 渲染器正确，参考值过期。这是"存盘数字不等于当前代码"的实例。

### 公平口径的曲折（三个方案，只留最后一个）

| 方案 | 结果 | 为什么放弃 |
|---|---|---|
| 各自原生 | U-MVP 27.288 / 其余 704² | 分辨率不同，不可混比 |
| 统一 544 内容区 | MVP 掉到 9.3~11.1 dB | MVP 是各向异性 stretch，**没有"内容区"概念**，强行换算无意义 |
| **统一原图 704²** | 采用 | 四者唯一都能无损对齐的坐标系：渲染 704² vs 原图 704² GT |

**逐 case 结果（34 例，10 输入视角）**

| 方法 | mean | median | min | max | 高斯 | 胜海思 |
|---|---|---|---|---|---|---|
| **MVP** | **25.394** | 25.234 | 18.216 | 31.693 | 522 万 | 23/34 |
| 海思竞品 stage-1 | 24.592 | 24.895 | 17.594 | 30.477 | 124 万 | — |
| U-MVP | 23.972 | 24.118 | **19.571** | 30.247 | 836 万 | 13/34 |
| FineSplat Stage-1 | 22.058 | 22.481 | 16.990 | 26.809 | 12.5 万 | 1/34 |

两两：MVP−海思 +0.802(23/34)；MVP−U-MVP +1.422(30/34)；U-MVP−海思 −0.620(13/34)；
U-MVP−FineSplat +1.914(29/34)；MVP−FineSplat +3.336(33/34)。

### 三条结论

1. **MVP 均值第一，但不足以称碾压。** 领先集中在海思自身失效的难例；
   case6 单例 −12.26 dB 吃掉近一半均值优势，剔除后 +1.20。
2. **U-MVP 的价值在提高下限，不在抬高均值。** 均值第 3，但 `min 19.571` 是四者最高。
   只赢 MVP 的 **4/34** 例（case5 +0.81、case6 +3.09、case8 +0.87、case18 +0.54），
   全是 MVP 自身塌陷且都低于海思的难例；易例上普遍低 2~3 dB。
3. **FineSplat s1 全线最低但高斯数只有 1/10。** 33/34 输给 MVP、
   仅 case6 以 0.06 dB 险胜（正是海思失效、MVP 崩到 18.22 的极端样本）。
   12.5 万高斯 vs 海思 124 万、MVP 522 万，均值低 3.34 dB 属预期。

### 三个不能直接当排名的约束

1. **只评输入视角内插。** 10 个输入视角本身是观察位，真正外推能力要评留出视角；
   官方 `metric_utils.py` 评的是 target，两者结论方向可能相反（gs 实验已实测到）。
2. **U-MVP 必须补帧。** 10 帧不满足 `group_size*4=16`，只能 `all_dup` 循环复制末帧到 16，
   实际含 6 个重复帧。对外报数必须写 `n_pad`。
3. **原生分辨率不可混比。** U-MVP 原生 960×544 是 27.288，本表 23.972 是放大到 704² 后的。

### 踩过的坑

| 坑 | 现象 | 根因与修法 |
|---|---|---|
| `SIZE` 环境变量被 conda 污染 | `invalid literal for int(): '.../bin/x86_64-conda-linux-gnu-size'` | `conda activate` 会把 `SIZE` 改成编译器工具路径。变量改名 `PX` / `FPSV` |
| UMVP PSNR 只有 10.9 dB | 内容被压扁 57% | letterbox 内参必须按**内容区宽 544** 换算并把 `cx` 减 `pad_l`，不能按画布 960 |
| MVP alpha 合成掉 0.13 dB | 半透明区偏暗 | gsplat `backgrounds=None` 返回**未预乘** RGB，正确是 `img + (1-alpha)*bg`，不是 `img*alpha + ...` |
| 两 env 无法同进程 | 定制 gsplat 只在 `mvp` env | torch 2.4.1 vs 2.9.1，CUDA 扩展按 ABI 编。拆两段跑再 `28_merge_fair.py` 合并 |
| PPT 内 DSL 不支持视频 | `<Image>` 只能放静态图 | 先用海报占位拿坐标，再用 python-pptx `add_movie` 同矩形替换并删海报 |

### 产物

- 每例 `<case>/<method>/orbit/orbit.mp4` + `<case>/compare_4way.mp4`（34/34 全部完成）
- `D:\output\results\umvp_results\fair_704_final.json`
- PPT `D:\ppt\20261205-四方内插视频对比.pptx`（50 页，34 个内嵌视频）

### 下一步

1. 按官方 held-out 口径重评四方法（留出 2 视角不参与训练/评测）。
2. 补官方 gs=4 完整四方对照，确认 16 补帧是否到位。
3. 端侧落地需另报显存与推理耗时 —— 522/836 万高斯在端侧不现实，本表只回答画质上限。
