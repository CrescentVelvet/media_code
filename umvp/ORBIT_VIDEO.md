# U-MVP 内插对比视频流水线

四方法在同一批输入相机上做「输入视角内插」渲染，产物落在样例目录里，
供 PPT 做四方横向对比（海思竞品 / FineSplat Stage-1 / MVP / U-MVP）。

## 产物位置

```
<样例>/hisi/orbit/            orbit.mp4 + frames/ + orbit.json
<样例>/finesplat_orbit/orbit/ orbit.mp4 + frames/ + orbit.json
<样例>/mvp/orbit/             orbit.mp4 + frames/ + orbit.json
<样例>/umvp/orbit/            orbit.mp4 + frames/ + orbit.json
<样例>/compare_4way.mp4       四宫格同步对比（PPT 内嵌用）
<样例>/compare_4way_frame_*.png  首/中/末帧
<样例>/compare_4way.json      轨迹与方法元数据
```

原始文件（`images/`、`*_cameras.json`、`*_stage1_recentered.ply`）**只读不改**。

## 一键跑

```bash
# 全部 34 case、四方法、448²、24fps
wsl -d Ubuntu2404 -- bash -lc 'bash /mnt/c/code/media_code/umvp/21_render_orbit_batch.sh'

# 指定 case 与方法
CASES="case10 case20" METHODS="hisi,umvp" bash umvp/21_render_orbit_batch.sh

# 已有产物也重渲
FORCE=1 ... bash umvp/21_render_orbit_batch.sh

# 四宫格
wsl -d Ubuntu2404 -- bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate umvp && \
  python /mnt/c/code/media_code/umvp/22_make_fourway.py --case-dir "<样例>" --layout 1x4'
```

变量：`PX`（渲染边长，默认 448）、`FPSV`（默认 24）、`FPS_PER_SEG`（每段帧数，默认 12）。
**不要用 `SIZE`/`FPS` 作变量名** —— `conda activate` 会把它们改成编译器工具路径。

## 轨迹设计（四方法共用 `_orbit_traj.py`）

这批海思数据是**小基线平移**，不是绕物体的环绕拍摄：case10 十个相机的位置散布
约 2 m，朝向只差 ±20°（`yaw ∈ [-18°, +14°]`），远端还有 143~148° 的方位空洞。
因此：

- **不做 360° 环绕**。绕整圈会有小半段落在无观测区域，视频里那段纯糊，
  拿去对比会误导成「方法不行」。
- **按位置 PCA 主轴排序**，得到沿相机排布方向单调的链。用方位角排序会把链
  排成来回穿越主体（实测过，链序 `[2,4,8,9,3,0,5,7,6,1]` 完全不单调）。
- 段间 **Catmull-Rom（位置）+ SLERP（朝向）+ smoothstep 缓动**，段两端速度为 0。
- 单程走完再**倒放回起点**（ping-pong），首尾自然衔接，不靠跳切。
- 十个相机 → 9 段 × 12 帧 + 1 = 109 帧单程，倒放后 **216 帧**。

四方法帧数、fps、段数完全一致，所以第 i 帧就是同一运动进度，可以逐帧横向比。

## 四个方法各自的取数方式（关键差异）

| 方法 | 高斯来源 | 为什么不能统一 |
|---|---|---|
| 海思竞品 | `*_stage1_recentered.ply` | 端侧直接导出标准 3DGS，opacity 是单 logit，可读回 |
| FineSplat s1 | `finesplat/ply/*_s1_p.ply` | 同上 |
| MVP | **不导 PLY**，同一模型实例原地渲染 | opacity 是**视角相关 SH**（`opacity_degree=2`，9 系数），压成标量会丢视角依赖 |
| U-MVP | **不导 PLY**，同一模型实例原地渲染 | 同上 |

坐标也各不相同，每个方法在自己的世界里排轨迹：

- 海思：`rotation3x3/position` → `w2c = D·Rᵀ·D | −D·Rᵀ·t`，取逆得 c2w（OpenCV 手性）
- FineSplat：`context.c2w` 直接是 OpenCV c2w，场景归一化尺度
- MVP：复刻 `dataset.py:203-224` 的居中 + Gram-Schmidt + 除 `max|t|`
- U-MVP：复刻 `data/dataset.py:245-269` 的同一套归一化

## 渲染口径校验（必跑）

视频看起来「有画面」不代表管线对。用**输入相机原位置**回渲 + 与已验收 PSNR 对拍：

```bash
# PLY 类（海思 / FineSplat）：应 0.000 dB 差异
wsl -d Ubuntu2404 -- bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate umvp && \
  python /mnt/c/code/media_code/umvp/15_audit_orbit_render.py --case-dir "<样例>" --model hisi'
```

实测 case10：海思 26.995 vs bench 26.995（Δ=0），FineSplat 24.388 vs 24.388（Δ=0）。

```bash
# 神经网络类（MVP / U-MVP）
python umvp/17_audit_orbit_nn.py --model mvp --case-dir "<样例>"
python umvp/20_audit_orbit_umvp.py --case-dir "<样例>"              # 704² 内容区口径
python umvp/20_audit_orbit_umvp.py --case-dir "<样例>" --render-hw 544x960  # 画布口径
```

**踩过的三个坑（都会让 PSNR 掉 3~17 dB，视频仍然"有画面"）**：

1. **letterbox 内参按画布换算 → 横向压扁 57%**。内容区是 544 宽居中放进 960 画布
   （左右各 208 px 灰条）。要渲 704² 方图必须用 `s = 704 / 544` 并把 `cx` 先减掉
   左 padding；按 `704 / 960` 算会把内容压成 399 px 宽。实测 27.97 → 10.92 dB。
2. **alpha 合成写成 `img*alpha + (1-alpha)*bg`**。gsplat 在 `backgrounds=None` 时
   返回的是**未预乘** RGB，正确写法是 `img + (1-alpha)*bg`。MVP 实测差 0.13 dB。
3. **GT 用整图 LANCZOS 缩放去比 704² 渲染**。模型是在 letterbox 内容区上拟合的，
   GT 必须同样 centercrop + resize，否则差的是缩放不是重建。

## U-MVP 的补帧约束

每 case 只有 10 帧，而 U-MVP 要求输入视角数能被 `group_size*4 = 16` 整除
（`model/umvp.py` 的 `g=v//group_size` 与 `g=v//(group_size*4)`）。10 的因数里
没有 4 的倍数，**不存在能救的整数 group_size**，只能按官方 `all_dup` 循环复制末帧补到 16。

**轨迹只用那 10 个真实相机**，补帧的 6 个副本不进轨迹 —— 它们位置与末帧相同，
放进 PCA 排序会把链压出 6 个重复点，段数变 15、帧数 360 ≠ 其他方法 216，
四宫格就不同步了。

## 全量指标

### 公平口径（最终采用）

```bash
# 统一「渲染 704² vs 原图 704² GT」——四者唯一都能无损对齐的坐标系
# 必须分两个 env 跑（gsplat 定制版 ABI 不同），再合并
wsl -d Ubuntu2404 -- bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate umvp && \
  python /mnt/c/code/media_code/umvp/27_eval_fair_704.py --methods hisi,fs_s1_p,umvp'
wsl -d Ubuntu2404 -- bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate mvp && \
  python /mnt/c/code/media_code/umvp/27_eval_fair_704.py --methods mvp'
python /mnt/c/code/media_code/umvp/28_merge_fair.py   # → fair_704_final.json
python /mnt/c/code/media_code/umvp/29_make_charts.py  # → 4 张图
```

产物：`D:\output\results\umvp_results\fair_704_final.json`

| 方法 | mean | median | min | max | 高斯 | 胜海思 |
|---|---|---|---|---|---|---|
| **MVP** | **25.394** | 25.234 | 18.216 | 31.693 | 522 万 | 23/34 |
| 海思竞品 stage-1 | 24.592 | 24.895 | 17.594 | 30.477 | 124 万 | — |
| U-MVP | 23.972 | 24.118 | **19.571** | 30.247 | 836 万 | 13/34 |
| FineSplat Stage-1 | 22.058 | 22.481 | 16.990 | 26.809 | 12.5 万 | 1/34 |

两两：MVP−海思 +0.802(23/34)；MVP−U-MVP +1.422(30/34)；U-MVP−海思 −0.620(13/34)；
U-MVP−FineSplat +1.914(29/34)；MVP−FineSplat +3.336(33/34)。

**关键结论**：U-MVP 均值第 3，但 **min 19.571 是四者最高** —— 强项在下限不在均值。
它只在 **4/34** 例超过 MVP（case5 +0.81、case6 +3.09、case8 +0.87、case18 +0.54），
这 4 例全是 MVP 自身塌陷、且都低于海思的难例；易例上普遍低 2~3 dB
（544 内容区放大到 704 约掉 2 dB 重采样损失）。

### 原生口径（仅留档，不可与上表混比）

```bash
# U-MVP 34 case 输入视角 PSNR（960x544 原生口径）
wsl -d Ubuntu2404 -- bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate umvp && \
  cd /home/velvet/repos/UMVP && PYTHONPATH=/home/velvet/repos/UMVP \
  python /mnt/c/code/media_code/umvp/23_eval_umvp_batch.py --all'
```

产物：`D:\output\results\umvp_results\summary_umvp.json`（原生 27.288 dB）

**分辨率不可混比**：U-MVP 是 960×544 原生，其余是 704²（FineSplat 224² 原生）。
U-MVP 强行渲成 704² 会掉约 3.3 dB —— 那是把 544 内容放大 1.29× 的分辨率损失，
不是质量差异。PPT 上必须标分辨率。

## 海报帧与 PPT 内嵌

```bash
# 从四宫格视频抽中间帧（第 108 帧，路径中点，最能体现视角间衔接）
wsl -d Ubuntu2404 -- bash -c "source ~/miniconda3/etc/profile.d/conda.sh && conda activate umvp && \
  python /mnt/c/code/media_code/umvp/30_make_posters.py \
    --dataset '/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2' --out '<deck>/assets/vid'"
```

为什么海报抽中间帧而不是首帧：首帧落在轨迹起点（某输入相机原位），四格差异小、
看不出内插质量。`ffmpeg` 用 `imageio_ffmpeg.get_ffmpeg_exe()` 定位 ——
conda env 里没有独立的 ffmpeg 可执行文件。

PPT 侧的完整构建入口在 `D:\ppt\_src\20261204b-四方内插视频对比\build_deck.py`
（不入库，一次性产物）。**关键约束**：slidep 的 DSL 只支持静态 `<Image>`，
视频必须先用海报占位拿坐标，再用 python-pptx 的 `add_movie` 在同一矩形替换并删掉海报
—— 否则播放时静态图会叠在视频上层。

