# DATASETS.md — 蓝区 H100 上的数据集清单

> 🔴 **2026-12-24 账号与路径变更**：数据已整体迁到新账号，连接改走 `ssh hq_h100`（见 `dubai_h100/README.md`）。
> 下文所有 `/data/sata/00950754/...` 读作 `/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/...`，
> `/data/00950754/...` 读作 `/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/...`。本文只做**数据盘点**；
> 新脚本一律写在 `dubai_h100/`：已有 11 号（UE depths 上传）、12 号（ScanNet++ 下载）、14 号（UE 转换）、15 号（MVHumanNet++ 下载）、16 号（WildRGB-D 下载）、17 号（WildRGB-D 解压）、18 号（WildRGB-D 转换）、19 号（ScanNet++ 转换）；
> 其余下载 / 上传脚本（13 / 52 / 57 / 66～70 / 74）尚未迁移。**各数据集下载 / 解压 / 转换进度见 §0 表与 §6f（12-24 盘点）。**
> **下载待办见 §6f（2026-12-24 盘点）。**

> 记录**这台机器**上有哪些数据、放在哪、什么格式、多少量、带不带位姿/内参、由哪个脚本产出。
> 新增 / 转换 / 删除数据集后必须同步本表（一次 commit 只改一行也行）。
> 原则：数字来自实测（`ls | wc -l`、`df -h`、json 抽样），没核实的写【待核实】，不要凭记忆填。
> 机器无关的算法侧细节（转换逻辑、位姿换算）在 `finesplat/` 对应脚本的 docstring 里，这里只放索引。
>
> 盘：旧账号 `/data/sata/00950754`（HDD）· `/data/00950754`（SSD）。**2026-12-26～27 已整体迁到迪拜共享盘** `/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4/`（NFS 150 T，目录结构不变，下文路径一律把前缀换成它；旧账号已停用，见 `dubai_h100/README.md` §3.4/§3.7）。迁移 12-27 19:54 全部结束，此后新下载全部写入共享盘。
> 容量口径：Windows 属性页是 GiB、`du`/`df` 的 `G` 也是 GiB，`rsync` 报的是 GB——写数字时注明。

## 0. 一页速查

| 数据集 | 用途 | 状态（2026-12-28 02:30 实测） | 位置（前缀 `/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4/`） |
|---|---|---|---|
| DL3DV-ALL-480P / 960P / 2K（原始 zip） | 转换源 | ✅ 各 10581 zip 齐 | `/data/sata/00950754/dl3dv/DL3DV-ALL-*` |
| DL3DV-ALL-4K（原始 zip） | 备用：日后 2K 以上分辨率实验 | ⏳ **下载中**（12-27 17:30 起，14 号 `--repo 4K --jobs 24`，HF 已 Agree）：12-28 02:30 **16.4%（6.5/39.9 TB）**，24 路实测 656 MB/s，ETA ≈15 h；日志 `dl3dv/_logs/dl4k_*.log`。转换（转 768 预缩）脚本待改 4K 档，按 2K 经验约 4 倍耗时 | `dl3dv/DL3DV-ALL-4K` |
| `dl3dv_480_fs` | 1-a/1-b/MVP 路线训练 | ✅ 10385 train / 134 test | `/data/sata/00950754/dl3dv/dl3dv_480_fs` |
| `dl3dv_960_fs` | E1–E7（448²）训练 / 评测 | ✅ 10347 train / 134 test | `/data/sata/00950754/dl3dv/dl3dv_960_fs` |
| `dl3dv_2k_fs_768` | **E8（768²）训练**，预缩产物 | ✅ **转换完成**（12-23 核实：`_PREP_DONE` 标记在，train 清单 10,340 场景；2K 官方包 9 个坏 zip 对应的场景不在内） | `/data/sata/00950754/dl3dv/dl3dv_2k_fs_768` |
| `dl3dv_2k_fs` | E8 评测 test（原生 2K） | ✅ test 134 场景（train/test 互斥已核，12-23） | `/data/sata/00950754/dl3dv/dl3dv_2k_fs` |
| UE 渲染数据 91 组 / 417 组 | 人像前馈重建 + 深度监督（24-bit 米制） | ✅ RGB + depths 都在服务器（原始包 `datasets/ue_20261214_417/<archive>/<case>/`，depths 在 `<case>/depths/`，不搬家）。**417 组带深度转换 12-24 完成**（`finesplat/23i` + `dubai_h100/14_ue_convert.sh`：416 case / 79,728 帧 / 158 GB，1 个坏 cameras.json 跳过，5 case 共 148 帧源数据缺深度）：产物 `datasets/ue_417_fs/part_<archive>_s{0..9}/<archive>__<case>/{opencv_cameras.json, depth/*.npy}`，全幅 2048 不裁（同 91 组），深度 1024² 射线距离，合并后清单 `ue_417_fs/lists/train.txt`（见 §3、§6） | `/data/sata/00950754/datasets/ue_20261208_91`、`ue_20261214_417`、`ue_417_fs` |
| UE_3DGS_Render_002（本机 `D:\dataset\训练数据\`，25 zip） | 候选：新一批 UE 渲染（人像/场景，带深度） | 🟦 **上传中**（12-30 起，源盘 F: 掉线后已移到 D: 续传）：`dubai_h100/31_ue_3dgs_upload.sh` 本机 WSL 后台 rsync（经 hq_jump，不耗 VPN）→ `datasets/ue_3dgs_render_002/parts`；24 个非空 zip / 1636 case / 314,771 帧 / 2048² / 450.3 GiB（1 个 22 B 空包跳过）；实测 ~1.1–1.4 MB/s ≈ 4–5 天；完成后写 `_UPLOAD_DONE` | `datasets/ue_3dgs_render_002/parts`（共享盘，上传中） |
| Hypersim（原始） | E6 深度监督（蓝区） / 几何评测 | ✅ **457/457 场景解压完成**（67 号，12-23） | `/data/sata/00950754/datasets/hypersim_raw/scenes` |
| `hypersim_fs` | **E6-2 深度源**（A 段 35.7%） | ✅ **转换完成**（81 号，12-23）：758/769 轨迹、110 GB，清单 `lists/{train,val,test}.txt` = 605 / 75 / 78（12-24 复核）；待 82 号尺度验收 | `/data/sata/00950754/datasets/hypersim_fs` |
| `gobjaverse_fs` | **E6-2 深度源**（A 段 21.4%） | ✅ **转换完成**：10,323 物体、88 GB，清单 `lists/train.txt`（12-24 合并） | `/data/sata/00950754/datasets/gobjaverse_fs` |
| `blendedmvs_fs` | **E6-2 深度源**（A 段 14.3%） | ✅ **转换完成**：194 场景、48,978 帧、42 GB，清单 `lists/train.txt` | `/data/sata/00950754/datasets/blendedmvs_fs` |
| `ue_417_fs` | **E6-2 深度源**（计划 A 段 20%，尚未入清单） | ✅ **转换完成**（12-24）：416 case / 79,728 帧 / 158 GB，清单 `lists/train.txt`；待 82 号尺度验收、92 号并入清单 | `/data/sata/00950754/datasets/ue_417_fs` |
| ScanNet++（原始 + 转换） | 训练：iPhone RGB + LiDAR 深度 | ✅ **下载 956/956，转换 956/956 完成**（12-29 17:21 `_PREP_DONE`）：`datasets/scannetpp_fs` 清单 **train 856 / val 50 / test 50**；train/val 906 场景全有深度（256×192 float16 射线距离），test 50 官方无 `depth.bin` → RGB-only；RGB 1024×768 预缩（2K 训练需 `--rgb-width 1920` 重导）。口径见 §5 | `datasets/scannetpp_raw` → `datasets/scannetpp_fs` |
| WildRGB-D（原始 + 转换） | 训练：物体级 RGB-D 视频 | ✅ **下载 93 分卷 / 解压 46/46 / 转换完成**：`datasets/wildrgbd_fs` 23,049 场景（布局 old/new=37/9）→ **train 21,691 / val 460 / unlisted 898**（只认 `nvs_list.json` 显式名单，未列入 898 个仅入 unlisted 审计）；`_PREP_DONE` 12-31 02:45；`split_coverage.csv` 齐全，missing 0 / overlap 0。口径见 §6 | `datasets/wildrgbd/data` + `datasets/wildrgbd_fs` |
| MVHumanNet++（原始 + 转换） | 多视角人体（16 机位、1024²、带 mask/相机/SMPL-X/深度/法线） | ✅ 下载 39/39（12-30 17:46，15 号单文件串行）→ 🔄 **12-31 03:17 起解压到登录节点本地盘** `/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/mvh_local/extracted`（NFS 小文件 ~200/s、本地盘 ~4600/s ≈23×）；main 已有 7,058 id（train 6,658 + test 400），正抽 images（train 中段）/之后 masks，depth exr 同时解；**33 解压完 watcher 自动启动 34 号 16 分片转换**（23k：每 (id,frame) 16 机位场景、RGB 768²、depth 768² z→ray）；产物 `datasets/mvhumannet_fs` | `datasets/mvhumannet_pp/raw` + 本地 staging → `datasets/mvhumannet_fs` |
| BlendedMVS / +（原始） | 候选：真实场景 MVS，带深度图（Hypersim 之外的真实域几何监督） | ✅ **plus 已解压**（194 个顶层目录 / 104 GB，69 号，12-23）；⚠️ `data/base` 为空（281 MB 包解压后无场景，待查）；++ / 高清 / 网格未下。**深度尺度已核实（12-23）：非米制、每场景任意尺度，但场景内深度与相机同尺度 → 可用于 E6 深度监督，见 §6c**。**转换 ✅ 完成**（23g，12-23）：`datasets/blendedmvs_fs`，194/194 场景、48,978 帧、42 GB，json 键与 random-view 标记已核对（12-24） | `/data/sata/00950754/datasets/blendedmvs/data/{base,plus,supp}` |
| G-Objaverse 280K（原始） | 候选：物体级 G-buffer 渲染（40 视角、深度/法线/反照率） | ✅ **Human-Shape 子集 10,324 物体已解压**（70 号，12-23）；全集 6.5 TB 不下。**深度已核实（12-23）**：`_nd.exr` ch3 = z 深度，规范化单位、跨物体一致 → 可作 E6 深度监督，见 §6d。**转换 ✅ 完成**（23h，12-23；12-24 收尾）：`datasets/gobjaverse_fs`，10,323 物体、88 GB，清单 `gobjaverse_fs/lists/train.txt`，json 键已用 117 号复核（10,334/10,334 正确） | `/data/sata/00950754/datasets/gobjaverse/data` |
| FineSplat_Datasets `scannetpp/`（官方 test 包） | 计划：ScanNet++ 官方协议评测 | 📋 复用 14 号 + `--include` | 目标 `/data/sata/00950754/datasets/scannetpp` |

## 1. DL3DV（原始 zip）

| 项 | 480P | 960P | 2K | 4K |
|---|---|---|---|---|
| HF repo | `DL3DV/DL3DV-ALL-480P` | `DL3DV/DL3DV-ALL-960P` | `DL3DV/DL3DV-ALL-2K` | `DL3DV/DL3DV-ALL-4K` |
| zip 数 | 10581 | 10581 | 10581 | 0（目录只有 `_manifest.json`） |
| 分卷 | 1K…11K | 同 | 同 | — |
| 体积 | 755 GiB | 2.8 TiB | 10.3 TiB（11,347 GB） | **约 39.9 TiB**（14 号 `--list` 实测）；🅿️ **暂缓，等空闲再下** |
| zip 内图像 | `images_8/` 480×270 | `images_4/` 960×540 | `images_2/` 1920×1080 | `images_1/` 3840×2160【待核实目录名】 |
| 位姿 / 内参 | `camera.npz`：`intrinsic` (3×3, f=807.88, c=511.83 @1024²)、`extrinsic` (3×4) = **OpenCV world→camera**；16 机位环形排布（半径 ≈2.06 m、相邻间距 ≈0.78 m；10xxxx 相机跨 id 一致）。实测（102703 深度 + 100846 相机）：w2c+z 相邻机位重投影中位误差 0.11–0.35%、88–96% <2%；ray 0.5–0.6%、c2w 1.7–7.0% → 确认 |
| 下载 | `14_download_dl3dv.py --repo <480P\|960P\|2K\|4K> --jobs 8`（HF gated，每个 repo 要先在网页 Agree；断点续传靠 `.part` + `_manifest.json`） | | | |
| 场景集合 | 三档 zip id 完全一致；官方 train 10347、test 140、交集 0 | | | |

## 2. DL3DV（转换产物，FineSplat 训练格式）

统一格式：`<root>/<split>/<scene_id>/opencv_cameras.json` + `<images_dir>/frame_XXXXX.png`。
json：`{"scene_name", "frames": [{"file_path","w2c"(4×4 OpenCV w2c),"h","w","fx","fy","cx","cy"}]}`，PNG 原样复制不解码（`--preresize` 除外）。
位姿换算 `w2c = inv(A4 @ T @ C)`，`A4=[[0,1,0],[1,0,0],[0,0,-1]]`，`C=diag(1,-1,-1,1)`（23 号 docstring 第 4 条，改前必跑 24 号对拍）。

| 目录 | 分辨率 / `images_dir` | train | test | 位姿 / 内参 | 产出脚本 | 清单文件 | 备注 |
|---|---|---|---|---|---|---|---|
| `dl3dv_480_fs` | 480×270 / `images_8` | 10385 | 134 | 有 / 有（scale 8） | `finesplat/23_prepare_dl3dv.py`（默认档） | `train_scenes.txt` | 与官方处理包 dl3dv_480 逐项对拍过（fixture `e883bd3e…`）；train 比官方 10347 多 38 个【待核实：含 test 泄漏？】 |
| `dl3dv_960_fs` | 960×540 / `images_4` | 10347 | 134 | 有 / 有（scale 4） | `23b_prepare_dl3dv_960.py --960` | `train_scenes.txt` | E1–E7 的训练源（loader 内 `_resize_to_cover` → 796×448 → 中心裁 448²）；test 比官方 140 少 6【待核实哪 6 个、为何】 |
| `dl3dv_2k_fs_768` | **768×768** / `images_768` | **10340**（train 清单，12-23 完成） | — | 有 / 有（loader 同款缩放+裁剪后的值） | `23b --2k --preresize 768`（twoxplat env 的 python） | `train_scenes.txt`（结束时重写）、`dl3dv_train_2k.txt`（队列脚本生成） | json 带 `preresize: 768` 与 `preresize_source`；与原生走 loader 逐位等价（`23d` 对拍）；横向视野 56%，与 E3 同 |
| `dl3dv_2k_fs` | 1920×1080 / `images_2` | — | **134**（test，已完成） | 有 / 有（scale 2） | `23b --2k --subset test`（mvp env 的 python） | `dl3dv_test_2k.txt`（队列脚本生成） | 只做 E8 评测 test（A'=E3@448 要从原生缩放） |

**训练清单怎么给**：2Xplat 训练 yaml 的 `data_path` 要的是**每行一个 `opencv_cameras.json` 绝对路径**，不是 `train_scenes.txt` 的 scene_id——用一行 `sed` 转换（README §6.8 第 4 步）。

## 3. UE 渲染数据（人像前馈重建）

| 目录 | 内容 | 数量 | 格式 | 位姿 / 内参 | 相关 |
|---|---|---|---|---|---|
| `datasets/ue_20261208_91` | UE 渲染人像，RGB jpg 2048² + 深度 png + cameras/info json | 91 组（1 空 → 90 有效） | `<archive>/<case>/{images/rgb_NNN.jpg, depths/depth_NNN.png, cameras.json, info.json}`；每组 ~270 帧环绕拍摄 | **cameras.json**：`w,h,fl_x,fl_y,cx,cy,k1,k2,p1,p2`（OPENCV，无畸变）+ `frames[{rgb_path, depth_path, mask_path, w2c(4×4 OpenCV w2c，字串或 list)}]` | 上传 `13_rsync_dataset.sh`；`finesplat/ADAPT_UE_PORTrait_448.md` |
| `datasets/ue_20261214_417` | 同上，第二批 | 417 组（159.4 GB 实传，不含 exr） | 同上 | 同上（注意：417 组各 case 的 `fl_x` 不同，实测 1228.8～2867.2 共 11 档，与 91 组的 2048 不同，以各自 cameras.json 为准） | `52_ue_upload.sh`（已删，git 可查）；带深度转换见下方「417 组转换」 |

**417 组带深度转换（2026-12-24 完成，`finesplat/23i_prepare_ue_depth.py` + `dubai_h100/14_ue_convert.sh`）**

- **原始包不搬家**：109 GB depths 留在 `ue_20261214_417/<archive>/<case>/depths/`（搬一次要重写 HDD，且 91 组已有产物的路径会失效）。「找不到」的问题靠**转换器直接吃 archive 布局 + 产物拍平**解决：`datasets/ue_417_fs/part_<archive>_s{0,1}/<archive>__<case>/`，RGB 在 json 里写**源 jpg 绝对路径**（不复制，同 23g），深度写 `depth/frame.XXXXX.npy`。
- 口径：`cameras.json` 的 `w2c` 实为 c2w，取逆；24-bit mm → 平面 z → 射线距离；`≥0.95·max_dist`（1000 m 远景）置 0；源分辨率远侧腐蚀 2 px；深度 NEAREST 缩存 1024²（loader 自己再 NEAREST 到训练网格，存 2048 无信息增益却 ×4 写入量）。跨帧视线汇聚诊断写在 `split_report.csv` 的 `center_spread_m` 列，只作报告（镜头大幅运动的 case 会被远景干扰）。
- **不裁剪**：与 91 组同契约（全幅 2048，loader cover-resize；768² 下人物约 375 px 高）。23a 的「顶部头肩方窗」是 224 时代另一批样本的结论（头顶 y≈113），417 组目检人物在下半部居中（头顶 y≈1040），顶部裁剪会把人物裁掉——12-24 已目检 RGB/深度叠加，轮廓贴合。
- 帧窗口：默认 video（E6-2 §7 定 UE 用与 DL3DV 相同的 (40,75) 窗口）；需要无序采样时 `--frame-window-mode random`。
- 已知坑：SATA 上 3 个 depth png 读失败（raw read Errno 5：`BDD7EB6A…Second_Line_4_and_35…/depth_068`、`F4AA9A9D…NeptuneBath…/depth_016`、`03560274…CaveRiver…SillyGesture01_and_37…/depth_211`）。处理：本机文件完好 → 远端 rm 后单文件 scp 覆盖，再删该 case 产物重跑（`run` 自带 skip-existing）。23i 对单帧深度读失败降级为「该帧无深度 + warn」，不废整个 case。`9C48B1DF_20261210_archive/AsianInspiredLivingRoomInterior_and_Amelia…` 的 cameras.json 是裸数组（ADAPT_UE_PORTRAIT_448.md §342 已记），跳过。`9C48B1DF_20261211…AncientTempleRuins_and_Bernice…` 只有 1/134 张深度（本机同），等于 RGB-only case；另 4 个 case 各缺 1～6 张深度（本机同）。
- 跑法（登录节点）：`bash dubai_h100/14_ue_convert.sh run | status | merge`；`run` 自带 `--skip-existing`（识别兄弟 part 目录里的产物），重跑只补失败 case；`merge` 按 scene_name 去重、跳过悬空路径，合并清单并写 `_PREP_DONE`。**实测**：SATA 是与训练 dataloader / 下载共享的阵列，单请求延迟高，分片少时每进程只剩 0.1～0.6 npy/s；6 archive × 10 分片（60 进程）时约 30 npy/s，之后瓶颈变成 2048² 腐蚀的 CPU（每进程 ~115% CPU）。全量 417 case 约 1.5 h（含两次坏块修复）。

**UE 深度图怎么用（2026-12-23 H100 实测核实）**

- 编码：`depths/depth_NNN.png` 是 2048² 的 **RGB 8-bit PNG，24-bit 打包**，`mm = (B<<16)|(G<<8)|R`（B 高位；PIL 读后先转 uint32 再移位）。单帧实测 32,913 个不同深度值（R/G/B 通道 unique 256/153/2）——是度量深度，不是伪彩；分辨率 1 mm。
- **语义：OpenCV 相机系的平面 z（视图空间 +Z），不是射线距离。** 判据：静态场景相邻帧重投影，按 z 解释的深度相对误差中位数 0.000（4 个 case），按径向解释 0.8%–2.1%。
  → 当模型 `dist`（射线长度）的监督用时必须换算：`dist = z · ‖K⁻¹[u,v,1]‖`（f≈1800、cx=1024 时四角系数 ≈1.4，中心 ≈1.0）。Hypersim 的 `depth_meters` 是射线距离，两者语义不同，别混用。
- 无效值：远背景/天空 = **1,000,000 mm（1000 m）**，单帧占 10%–50% 像素，必须按 `z < 999 m` 掩掉，不能截断后当有效深度。
- 尺度：人物主体 p50 ≈ 1.4–1.5 m，与相机半径 1.5 m 一致。

## 4. Hypersim（Apple ml-hypersim，合成室内，带 GT 深度）

| 项 | 内容 |
|---|---|
| 来源 | 官方 zip 直接放 Apple CDN（`docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/ai_VVV_NNN.zip`），**公开、无需注册**，CC BY-SA 3.0；URL 清单内嵌在 `apple/ml-hypersim` 的 `code/python/tools/dataset_download_images.py` |
| 规模 | 公开 **457 场景**（论文 461，4 个未公开）、74,619 帧；zip 共 ~1.9 TB；解压后约 1.7 TB（实测 3 场景 11 GB） |
| 划分 | 官方 `metadata_images_split_scene_v1.csv`（随 repo，不在 zip 里）：train 365 / val 46 / test 46 场景 |
| 每场景结构 | `ai_VVV_NNN/images/scene_cam_XX_final_hdf5/frame.NNNN.color.hdf5`（HDR 线性，需 tone map）+ `scene_cam_XX_geometry_hdf5/frame.NNNN.depth_meters.hdf5`（**射线距离**，非 z-depth）+ `_detail/{cam_00（相机关键帧位姿）, metadata_cameras.csv, metadata_nodes.csv, mesh}` |
| 位姿 / 内参 | `camera.npz`：`intrinsic` (3×3, f=807.88, c=511.83 @1024²)、`extrinsic` (3×4) = **OpenCV world→camera**；16 机位环形排布（半径 ≈2.06 m、相邻间距 ≈0.78 m；10xxxx 相机跨 id 一致）。实测（102703 深度 + 100846 相机）：w2c+z 相邻机位重投影中位误差 0.11–0.35%、88–96% <2%；ray 0.5–0.6%、c2w 1.7–7.0% → 确认 |
| 下载 | `67_hypersim_download.sh --jobs 8`（并行 curl 续传 + python zipfile 解压，节点无 unzip）；实测 CDN 单流 23 MB/s、3 流 72 MB/s；全量 3–5 h（盘空闲时） |
| 验收 / 转换 | `finesplat/84_inspect_hypersim.py --root <scenes>` 七项验收 → `finesplat/81_convert_depth_data.py`（E6 格式，黄区 81/82 号已验证的路径）→ `82_check_scale_alignment.py` |
| 状态 | ✅ 2026-12-23 全量完成：457/457 场景解压（`scenes/ai_VVV_NNN/`），zips 已删；下一步 `84_inspect_hypersim.py --root <scenes>` 验收 → 81 号转 E6 格式 |

## 5. ScanNet++

| 项 | 内容 |
|---|---|
| 来源 | TUM `kaldir.vc.in.tum.de/scannetpp`，**不在 HF**；注册 + 同意 ToS 后在 dashboard 取带个人 token 的官方下载脚本（过期可续） |
| 规模 / 状态 | ✅ **956 场景已下齐**（`nvs_sem_train` 856 · `nvs_sem_val` 50 · `nvs_test` 50；12-29 核实 `datasets/scannetpp_raw/data` 共 956 个目录）。只下了 iPhone + DSLR 的 NVS 包，没有 mesh/语义 |
| 每场景结构 | `iphone/{rgb.mkv(1920×1440 @60fps), rgb_mask.mkv(匿名化 mask), depth.bin(256×192 LiDAR), pose_intrinsic_imu.json, colmap/}`；`dslr/{resized_images, resized_anon_masks, colmap, nerfstudio/transforms.json}`（**DSLR 没有深度**） |
| 训练用源 | **iPhone RGB + LiDAR 深度**（DSLR 无深度，本次不入训） |
| 转换 | `finesplat/23f_prepare_scannetpp.py` + `dubai_h100/19_scannetpp_convert.sh`（`run / status / merge`）→ `datasets/scannetpp_fs/<scene_id>/{opencv_cameras.json, rgb/frame.XXXXXX.jpg, depth/frame.XXXXXX.npy}` + `lists/{train,val,test}.txt`。口径见下 |
| 评测 | 官方协议用 HF `HwasikJeong/FineSplat_Datasets` 的 `scannetpp/`（`.torch` chunk，iPhone 图，YoNoSplat 索引）——复用 14 号 + `--include scannetpp/`（待改；本次未下） |

**转换为 E6-2 训练格式（2026-12-29，`finesplat/23f_prepare_scannetpp.py` + `dubai_h100/19_scannetpp_convert.sh`）**

```
<out>/<scene_id>/opencv_cameras.json    scene_name=scannetpp__<scene_id>；frames: file_path / depth_path / w,h / fx,fy,cx,cy / w2c
<out>/<scene_id>/rgb/frame.XXXXXX.jpg   从 rgb.mkv 抽出的帧（默认预缩 1024×768，4:3 = 768² 训练的 cover-resize + 中心裁）
<out>/<scene_id>/depth/frame.XXXXXX.npy float16 射线距离（米），无效=0；原生 256×192（4:3 与 RGB 一致，loader 同几何缩放裁切）
<out>/lists/{train,val,test}.txt        对应 nvs_sem_train(856) / nvs_sem_val(50) / nvs_test(50)；nvs_test 的 50 个场景没有 depth.bin（RGB-only，depth_path 留空）
```

> ⚠️ **RGB 落盘规格（2026-12-29 定，重要）**：默认 `--rgb-width 1024` → **1024×768**（4:3，JPEG q95），是按 768² 训练预缩的产物；
> `opencv_cameras.json` 的 `w/h/fx/fy/cx/cy` 全部按 1024×768 缩放，**不能**当高分辨率数据用。原始 `iphone/rgb.mkv` 只有 **1920×1440**（不到 2K；短边 1440）。
>
> - **以后训练 2K / 更高分辨率模型：必须重导 RGB**。重跑 `23f` 时传 `--rgb-width 1920`（或 `--rgb-width 0`）并用**新的 `--out` 目录**（例：`datasets/scannetpp_fs_1920`）；不要复用现有 `scannetpp_fs`（`--skip-existing` 会跳过旧场景，旧 json 的 K 也是 1024×768 口径）。重跑会同时重新导出 RGB、json，并重算/覆盖深度 npy。
> - 深度 `depth/*.npy` 是 **LiDAR 原生 256×192** 的 float16 射线距离，与 RGB 预缩无关；K_depth 始终按 256×192 的 LiDAR 网格算（与 RGB 落盘宽度无关）。
> - 1920×1440 是这份 iPhone 数据的源上限：若 2K 模型要 2048×2048 方图，只能把 1920×1440 cover-resize 放大后再中心裁（短边 1440→2048 约 1.42×，无新细节）；要真正 >1920 宽的 ScanNet++ 得另找 DSLR 高清分支（无深度）或 mesh 渲染深度，不是这份 iPhone 数据。

| 项 | 实测（场景 `00777c41d4`，2026-12-29） | 转换口径 |
|---|---|---|
| `rgb.mkv` / `rgb_mask.mkv` | 1920×1440 @60fps，10,110 帧；视频第 n 帧 ↔ JSON `frame_{n:06d}` ↔ `depth.bin` 第 n 条 | cv2 逐帧 `grab()`，只 `retrieve()` 选定帧；mask 255=有效、0=匿名化区域（本场景全 255），只用于把对应深度置无效 |
| `depth.bin` | 每条 = 4 字节小端长度 + LZ4 block；解出 `uint16` 256×192 毫米（平均 ~69 KB/帧） | 官方 `iphone.prepare_iphone_data` 同款解码；`twoxplat` env 未装 `lz4`，脚本内置纯 Python LZ4 回退（LZ4 失败时回退 zlib float32 米） |
| `pose_intrinsic_imu.json` | 10,110 帧/场景；每帧 `pose`(原始 ARKit) / `aligned_pose`(缩放到 mesh 尺度) / `intrinsic`(1920×1440 RGB 3×3 K) | 用 **`aligned_pose`**：c2w、OpenCV 手性、mesh 米制；写 `w2c = inv(aligned_pose)`；K 按 `--rgb-width/1920` 缩到落盘分辨率（逐帧读，fx 1425.7–1428.4 有轻微变化） |
| 深度语义 / 内参 | 平面 z（按射线距离解释误差 ~9% → 排除）；深度 256×192 与 RGB 同 FOV（1/7.5），`K_depth = S K_rgb S^-1`（fx≈190.09, cx≈127.54, cy≈96.64） | `valid = mask>127 & z>0 & z<0.95·max_dist`（默认 10 m）；远侧腐蚀 1 px（256×192 网格，≈768 网格 4 px）；`dist = z·‖K_depth⁻¹[u,v,1]‖`；float16 npy，0=无效 |
| 位姿验证 | 0→120 帧（2 s）跨帧重投影深度：中位相对误差 0.37%、83% <2%、91% <5%；按 w2c / 翻转手性明显变差 | 采用 `aligned_pose` 路线。`iphone/colmap` 的 919 帧 OPENCV 位姿（fx=1436.36 等，带 k1/k2/p1/p2）与 aligned_pose 同米制（长基线平移比 1.00），但去畸变后跨帧深度一致性并不优于本路线 → 本版不启用；要更高精度位姿时再单独评估 |
| 抽帧 | 默认 `--frame-stride 10` → 10,110 → 1,011 帧/场景（等效 6 fps） | 全帧翻 10 倍解码/落盘且视角冗余；源帧号保留在文件名 |
| 冒烟（12-29） | `00777c41d4`：1,011 帧 / 60.6 s / 318 MB；深度有效占比 97.2%；`--audit 1` 相邻帧 0→1 中位相对误差 0.22%、<2% 89.5% | `--skip-existing` 已验证；`19 run/status/merge` 含快照与 OpenCV 2 线程限制，已自测 |
| 全量预计 | 实测 70–340 s/场景（部分场景 1,500–2,300 帧）；16 分片 ≈1–2 h；≈300 GB（共享盘 75 T 空闲） | 12-29 起 16 分片 `ionice -c3` 后台 → `datasets/scannetpp_fs`；`nvs_test` 50 场景无 depth.bin → RGB-only，完成后 `19 merge` 并核对三份清单行数 |

## 6. WildRGB-D（CVPR 2024，物体级 RGB-D 视频，带位姿与深度）

| 项 | 内容 |
|---|---|
| 来源 | **Hugging Face model 仓 `hongchi/wildrgbd`**（非 dataset 仓；14 号要带 `--repo-type model`），公开无需注册；官方下载脚本是 `wget` 分卷 + `zip -F` + `unzip`，节点没有 zip/unzip |
| 规模 | 46 个类别（bottle、cup、book…car、plane），每类别一个分卷 zip（`.z01 .z02 … .zip`）；共 93 个文件 **3.37 TB**，解压后约 **4 TB**（8.5K 段视频） |
| 每类别结构 | 两种解压布局都兼容：新 `data/<cat>/scenes/scene_XXX/{rgb,depth,masks}/NNNNN.png` 与旧 `data/<cat>/<cat>/scenes/...`（如 razor）；`cam_poses.txt` 每行 `<frame_id> + 展平的 4×4 **OpenCV 约定 c2w**`；类别级 `types.json`（single / multi / hand）、`nvs_list.json`（NVS train/val 划分，条目形如 `scenes/scene_000`）、`camera_eval_list.json`（相机评测口径，**不能**当 train/val 划分） |
| 下载 | `python3 canada_h100/14_download_dl3dv.py --repo hongchi/wildrgbd --repo-type model --out …/wildrgbd/parts --jobs 4 [--include '^bottle']`（已实测清单 93 文件 3.4 TB；`--include` 过滤可用） |
| 解压 | `68_wildrgbd_extract.sh [cat …]`：`zip -s 0`（conda-forge zip 装在 `envs/zipenv`，无需 root）合并分卷 → `unzip` → 核对 `<cat>/scenes` → 删分卷；按类别逐个处理，峰值 ≈ 类别 ×2。🔴 不能用「cat 拼接 + 清多卷标记」：Info-ZIP 分卷的中央目录偏移不是拼接后的绝对位置，清标记后仍读错（12-23 实测）；68b 在无 zip 时才退回 python |
| 预计 | 下载 3.37 TB @ ~115 MB/s ≈ 8 h；解压 HDD 写 bound，约 10–15 h。⚠️ 与 2K 转换 / Hypersim 同盘，必须排队 |
| 状态 | ✅ **下载完成**（12-25：93 分卷 3.5 TB，大小全部与 HF 清单一致）；⏳ **解压中**（`dubai_h100/17_wildrgbd_extract.sh`，12-28 02:19 起 4 worker；已解压 razor）；🟦 **转换中**（`finesplat/23j` + `dubai_h100/18_wildrgbd_convert.sh`，razor 594 场景先行）。见下方「转换为 E6-2 训练格式」 |

**转换为 E6-2 训练格式（2026-12-28，`finesplat/23j_prepare_wildrgbd.py` + `dubai_h100/18_wildrgbd_convert.sh`）**

产物 `datasets/wildrgbd_fs/<cat>/<scene>/{opencv_cameras.json, depth/frame.XXXXX.npy}`，清单 `wildrgbd_fs/lists/{train,val,unlisted}.txt`，与 81 / 23g / 23h / 23i 同契约。

> ⚠️ **划分口径（2026-12-29 修正，重要）**：只认各类别 `nvs_list.json` 的**显式 `train`/`val` 名单**（不是「不在 val 的都算 train」）：
> - `lists/train.txt` = 官方 `train ∩ 目录实际`；`lists/val.txt` = 官方 `val ∩ 目录实际`；
> - **官方 `nvs_list.json` 未列入的目录 → `lists/unlisted.txt`（只供独立审计，不进 train/val）**。实测已核的 21 个有 `nvs_list.json` 的类合计 **442 个未列入场景**（bottle 56、cup 57、bowl 56、bucket 52、razor 51、handbag 18、cucumber 15、apple 12、cellphone 7 …；cake 0），不能默认当合格训练数据；
> - 每类覆盖审计 → `wildrgbd_fs/lists/split_coverage.csv`（`scenes_in_dir / nvs_train_file / nvs_val_file / train_in_dir / val_in_dir / unlisted_in_dir / missing_in_dir / overlap_train_val`）；`camera_eval_list.json` 的 train/val 是另一套相机评测口径（如 razor 380/163），不用于划分；
> - 目录布局两种都兼容：`data/<cat>/scenes/`（新，cake/apple/bucket/…）与 `data/<cat>/<cat>/scenes/`（旧，razor 等）。🔴 服务器 repo 旧版 23j 只认 `<cat>/<cat>/scenes` 且把未列入 val 的都塞进 train，**全量转换必须用本机修好的 23j + 18 号**（已 scp 到服务器；等 push/pull 后以 git 为准）。

| 项 | 实测 | 转换口径 |
|---|---|---|
| 目录（17 号解压产物） | `data/<cat>/<cat>/scenes/scene_XXX/{rgb,depth,masks}/NNNNN.png` + `cam_poses.txt` + `metadata`；类别级 `nvs_list.json` / `types.json` / `camera_eval_list.json` | scene_name = `wildrgbd__<cat>__<scene>`；RGB 写源 png 绝对路径，不复制 |
| 画面 / 帧数 | 480×640 竖幅；每场景 355 帧（razor 594 场景） | loader 自己 cover-resize 到 768² 并中心裁；物体质心落在 (445, 530) 框内。**抽帧 stride 3**（355 → 118 帧/场景）：loader 的 (40,75) 视频窗口对应 120–225 个源帧，跨度更合理；全帧保留会让深度 npy 从 ≈1.9 TB 涨到 5.8 TB |
| 内参 | `metadata` JSON `{fps,w:480,h:640,K}`，K 行主序；razor fx=fy=600.93、cx=240.57、cy=317.59 | 直接写入 json（逐场景读各自的 metadata） |
| 位姿 | `cam_poses.txt` 每行「帧号 + 16 个数」 | 按 **c2w（OpenCV 手性）** 解释，写 `w2c = inv(c2w)`。判定（12-28）：用静态背景点投影到另一帧深度图算 2 cm 内点率，4 种组合穷举——OpenGL 手性两种在 15 帧后归零（排除）；c2w 比 w2c 在 4/4 场景的 (0,5) 帧对略高、主平面法 3/4 场景明显更高（scene_100：0.36 vs 0.07）。⚠️ ARKit 里程计漂移让远帧对绝对内点率只有 0.25–0.36，判据不算锐；**若 82 号 / 冒烟出现系统性几何偏差，第一个复核点就是这里** |
| 深度 | int32 PNG，毫米，0 = 无效；是**平面 z**（按射线解释内点率 ≈0，已排除） | z → 射线距离 `dist = z·‖K⁻¹[u,v,1]‖`，float16 npy（无效 = 0），XXXXX 保留源帧号 |
| 前景 mask | `masks/` 0/255 | valid = 前景 mask & z>0 & z<0.95·max_dist；物体只占画面 1.5–2.7%，所以每帧有效深度像素 ≈1.6%（768² 下约 9k 像素） |
| 腐蚀 | LiDAR 原分辨率 256×192 被放大到 480×640（≈1.9×） | 远侧腐蚀 2 px（≈1 个 LiDAR 像素），在 480×640 上做（E6-2 §1.4 ②）；loader 再在训练网格上腐蚀 2 px |
| 不做 | — | 平面拟合残差筛点、置信度 top-30% 筛选（§1.4 ④ 已否决） |

**噪声审计（`23j --audit 4`，razor 4 个场景，12-28）**：前景缺深度 0.3–2.1%；相邻帧前景点投到下一帧的深度重复误差中位 **0.6–1.1%**、p90 1.8–5.0%；前景 RANSAC 平面残差中位 3–4 mm；发布包**无**逐像素置信度图。E6-2 §1.4 ④ 的「LiDAR ≈1%【待核实】」坐实，结论不变：噪声不构成瓶颈。

**跑法（登录节点，CPU）**：`bash dubai_h100/18_wildrgbd_convert.sh run | status | merge`。`run` 按 `WR_SHARDS`（默认 16）分片并行、自带 `--skip-existing`，只转已解压的类别（`WR_STRIDE` / `WR_ERODE` 可调）；分片各写 `lists/train_kofn.txt`，`merge` 合并去重并写 `_PREP_DONE`。每类解压完重跑一次 `run` 即纳入。

**解压侧的坑（12-28）**：① `<cat>-full.zip` 是 68 号拼接分卷的中间文件，不是类别（17 号已排除）；② SATA 坏块：`ball.z01`（4.6 GB 处）、`bottle` 分卷读失败（大小与清单一致，Errno 5）——处理：`bash dubai_h100/17_wildrgbd_extract.sh repair` 对日志里「合并失败」的类别做分卷读测试、删坏块、调 16 号补下，再重跑 `17 run`。一夜两处坏块都在 12-24/25 新写入的文件上，建议管理员查阵列。

## 6b. MVHumanNet++（GAP-Lab CUHK-SZ，多视角日常着装人体，2025）

| 项 | 内容 |
|---|---|
| 来源 | ModelScope 数据集 `GAP-Lab/MVHumanNet_plusplus`（**不在 HF**）。流程：阅读 Terms of Use（非商业研究）→ 填 Google 表单 → ModelScope 账号获得访问 → 用 ModelScope SDK/CLI 下载。2026-12-22 从 H100 匿名调 API 返回 `dataset not found`，说明按账号授权 |
| 内容 | MVHumanNet 的扩展版：4,500 身份 / 9,000 套服装 / 60,000 动作序列的基础上去掉约 7,000 套；每套只用**同高度的 16 个机位**，图像**每 25 帧采样一次**（原视频 60 帧，通常 0025…1500 + 一张 A-pose） |
| 结构 | main：`<split>/<id>/{cameras/cam_XX/camera.npz, images/cam_XX/<frame>.jpg（1024²）, masks/cam_XX/<frame>.png（1024² 灰度 0..255 软前景）}`；每 id 典型 61 帧：`0025…1500` 共 60 帧 + 1 张 A-pose（`A-<n>`）。depth：`data_lg/mvhuman_absdepth/<id>/depths/cam_XX/<frame>.exr`（1024² float32，平面 z 米，背景 0，有效 ~7%）；normal：`data_lg/mvhuman_normal_uint8/<id>/normal/cam_XX/<frame>.jpg` |
| 打包 | **ModelScope 实际清单（12-23 令牌实测）**：`main/main_data.tar.gz.part_000…023`（24 卷 1.11 TB）、`depth/absdepth.tar.gz.part_000…009`（10 卷 0.45 TB）、`normal/normal_unit8.tar.gz.part_000…004`（5 卷 0.22 TB），合计 44 个文件 **1.83 TB**；每套是单个 tar.gz 的分卷，按序 cat 后 tarfile 解压（官方 README 写的 6 卷已过时） |
| 位姿 / 内参 | `camera.npz`：`intrinsic` (3×3, f=807.88, c=511.83 @1024²)、`extrinsic` (3×4) = **OpenCV world→camera**；16 机位环形排布（半径 ≈2.06 m、相邻间距 ≈0.78 m；10xxxx 相机跨 id 一致）。实测（102703 深度 + 100846 相机）：w2c+z 相邻机位重投影中位误差 0.11–0.35%、88–96% <2%；ray 0.5–0.6%、c2w 1.7–7.0% → 确认 |
| 用途匹配 | 对前馈人体/人像重建相关（与 UE 人像、Hypersim 几何监督同类），但时间采样稀（25 帧间隔）只适合跨机位 NVS，不适合时序；进入训练格式需要新转换器（相机约定、mask 背景、深度） |
| 授权 / 令牌 | 按账号授权：填表 → GAP-Lab 通过 → ModelScope 账号的**访问令牌**（网页 → 头像 → 访问令牌）。匿名访问 API 返回 `dataset not found`，带令牌即可列清单。令牌只放服务器 `/data/sata/00950754/.ms_token`（chmod 600）或环境变量 `MODELSCOPE_API_TOKEN`，**不入仓** |
| 下载 | `66_mvhumannet_download.sh --sets main --jobs 4 [--extract]`（SDK 在独立 env `/data/00950754/envs/msenv`，CLI 用 `--max-workers`）；实测迪拜→ModelScope ≈ 12 MB/s：main 1.11 TB ≈ 26 h，全量 1.83 TB ≈ 43 h |
| 状态 | ✅ **下载完成 39/39**（12-30 17:46；10:56 起改 15 号单文件串行 --max-workers 1，min_bps=0，0 失败）。🔄 **12-31 03:17 起解压**（33 号，写本地盘 `/data/sata/.../mvh_local/extracted`；main 用 --wildcards 只抽 images/masks/cameras，depth 全抽）。转换器 23k + 34 号已自测单场景（100831/0025 1s），watcher 在 33 完成后自动 34 run→merge；产物 `datasets/mvhumannet_fs/{train,test}` |

## 6c. BlendedMVS / BlendedMVS+ / BlendedMVS++（YoYo000，真实场景多视角立体）

| 项 | 内容 |
|---|---|
| 来源 | **GitHub Releases** `YoYo000/BlendedMVS`（公开、无需注册，CC BY 4.0）。H100 实测单流 ~30 MB/s；分卷为 `.z01…z42 + .zip`（每卷 ~2 GB），合并用 68b |
| 规模 | BlendedMVS：113 场景（`v1.0.0/BlendedMVS.zip` 281 MB【与 README「low-res 27.5 GB」不符，待核实内容是否含深度】）；BlendedMVS+：508 场景，`v1.0.1` 42 卷 ≈ 81.5 GB（768×576）；BlendedMVS++：`v1.0.2` 42 卷【体积待核实】；高分辨率 2048×1536：`v1.0.3` 四组共 80 卷 ≈ 156 GB；纹理网格 `v1.0.4/dataset_textured_meshes`、补充包 `BlendedMVS_supp` |
| 结构 | 每场景 `blended_images/`（JPG 768×576，含 `_masked` 变体）、`rendered_depth_maps/*.pfm`（**float32 PFM**，与图同分辨率，背景 = 0，`depth>0` 即 valid）、`cams/*_cam.txt`（`extrinsic` 3×4 world→cam OpenCV 约定 + `intrinsic` 3×3 + 末行 4 个深度范围参数）。✅ 2026-12-23 实测（plus 前 40 场景） |
| **深度尺度** | **非米制**：40 场景深度中位数 0.87–242、相机基线 0.45–875，各场景为独立 SfM 任意尺度；**但场景内一致**（深度/基线中位 0.79，范围 0.14–3.1）。E6 的损失是基线相对的（`d_n = 深度/输入基线`，深度与位姿同乘常数 d_n 不变），因此可直接作深度监督；`depth_mae_m` 对该源无意义（按基线单位报）。与 scale-invariant 归一化不同：不按中位数重标、不丢相对信息。⚠️ 部分场景 d_n≈0.14 落在 sigmoid 低斜率区，82 号分源验收 |
| 用途匹配 | 真实拍摄场景 + 融合深度，可做 Hypersim 之外的真实域深度监督 / NVS 训练；分辨率 768×576 正好对 768 档 |
| 状态 | ✅ 2026-12-23：plus（194 个顶层目录 / 104 GB）+ supp 已解压到 `data/{plus,supp}`；⚠️ `data/base` 为空——281 MB 的 `v1.0.0/BlendedMVS.zip` 解压后无场景目录，需查包内容（可能只是 README/索引）；其他套 `--sets plusplus hires-0-29 …` 追加。⚠️ 盘上 `BlendedMVS1.z27` 曾持续读失败（坏块），重下后正常 |

## 6d. G-Objaverse 280K（阿里 RichDreamer，物体级 G-buffer 渲染）

| 项 | 内容 |
|---|---|
| 来源 | 阿里云 OSS 公开桶 `virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/`，无需注册；官方脚本在 `modelscope/richdreamer/dataset/gobjaverse/`（项目页 aigc3d/gobjaverse） |
| 规模 | 265,232 个物体（索引 `gobjaverse_280k.json`，3.5 MB）；每物体 40 个视角（`campos_512_v4`），每视角 `.json` 相机 + `.png` 渲染 + `_albedo.png` + `_hdr.exr` + `_mr.png` + `_nd.exr`（法线/深度）+ `_ng.exr`；**总量 6.5 TB**；压缩版每物体一个 tar（`objaverse_tar/<id>.tar`，首例 16.8 MB） |
| 位姿 / 内参 | `camera.npz`：`intrinsic` (3×3, f=807.88, c=511.83 @1024²)、`extrinsic` (3×4) = **OpenCV world→camera**；16 机位环形排布（半径 ≈2.06 m、相邻间距 ≈0.78 m；10xxxx 相机跨 id 一致）。实测（102703 深度 + 100846 相机）：w2c+z 相邻机位重投影中位误差 0.11–0.35%、88–96% <2%；ray 0.5–0.6%、c2w 1.7–7.0% → 确认 |
| 深度 | `_nd.exr` 4 通道 float32 512²：ch0–2 法线，**ch3 = z 深度**（Blender Z pass，沿光轴；背景 0）。读法：cv2 需 `OPENCV_IO_ENABLE_OPENEXR=1`（环境无 OpenEXR 模块）。**规范化单位、跨物体一致**（30 物体实测）：包围盒对角线 1.0–1.5，相机距离 1.51–1.96，深度中位 1.28–1.87，深度/相机距离 ≈ 0.94。非米制，但 E6 损失是基线相对的，可直接用（需 z→dist，E6-2 §1.4 ⑧）。⚠️ 完整环绕下 10 输入视角的 `max\|t\|` ≈ 直径 3.4 → d_n≈0.45，sigmoid 低斜率区，82 号分源验收 |
| 图像 | `NNNNN.png` 512² RGBA uint8；人物 alpha 覆盖约 10%（样本），背景透明——入训需合成背景（E7 随机背景可用），深度 valid = alpha>0 & depth>0 |
| 用途匹配 | 物体级前馈重建的标准训练源（LRM/GRM 一类），与人像/场景方向不同；按类别可筛（官方 10 类标注，Human-Shape 41,557 个） |
| 速度 | H100（迪拜）→ 杭州 OSS 单流 ~4.8 MB/s；多流能到多少【待测】；6.5 TB 若 50 MB/s ≈ 1.5 天 |
| 筛选 | `70_gobjaverse_download.sh --cat Human-Shape`：三份索引（280k 列表 → objaverse uid 映射 → 10 类标注）链式匹配，**Human-Shape 41,558 个物体中只有 10,324 个在渲染集里** |
| 状态 | ✅ 2026-12-23：Human-Shape 10,324 物体 tar 3.7 h 下完、解压完成（`data/<分片>/<id>/<id>/campos_512_v4/<00–39>/`，152 个分片）；全集 6.5 TB 不下（OSS 对单 IP 限速）。✅ 同日核实深度语义与相机约定（上三行）。⚠️ 底层 Objaverse 资产许可各异（CC-BY / CC0 混合），入训保留物体 ID 以便署名；Human-Shape 是静态人形资产，不是真人 |

## 6e. E6-2 训练格式转换进度（2026-12-23 加，便于看进度；转一个勾一个）

目标契约（与 81 号 Hypersim 产物相同，加载器与 12d 不改）：每场景一个目录，`opencv_cameras.json`
（frames 带 `file_path / w / h / fx / fy / cx / cy / w2c / depth_path`）+ 每帧一个 `float16` `.npy`，**存射线距离**
（米制或场景单位均可，深度与位姿同尺度即可），无效像素写 0。z 深度→射线距离、远景置 0、边缘腐蚀、背景 alpha 置 0
都在转换阶段做。每个源转完跑 82 号（d_n 分位、`d_n<1` 占比）+ 01g（清单 depth_path 抽查）。

| 数据集 | 数据状态 | 转换器 | 能否开始 | 转换要点 | 前置 / 待办 | 进度 |
|---|---|---|---|---|---|---|
| DL3DV | ✅ `dl3dv_960_fs` 10347 train | 23c | — | — | — | ✅ 完成 |
| BlendedMVS | ✅ plus 194 目录 | `finesplat/23g_prepare_blendedmvs.py` | **可以，优先** | PFM float32 → z→射线距离（相机同尺度，不重标）；背景深度 0；远侧腐蚀 1 px；图像直接引用源路径不复制 | random-view 采样补丁**已就位**（`daad675`，场景级开关：json 顶层 `frame_window_mode: random`，2Xplat_e8 已打、60/70 号已接入；BlendedMVS 产物已带该键） | ✅ **12-23 完成**（23g）：194/194 场景、48,978 帧、有效像素 96%，清单 `blendedmvs_fs/lists/train.txt`；42 GB。12-24 复核：200 个 json 全部带 `scene_name` + `frame_window_mode: random`（117 号已跑过）。⚠️ d_n 粗估中位 0.33、86% 场景 <0.5（口径为深度/全帧最大基线，偏低的下界），82 号按真实窗口重算 |
| G-Objaverse Human-Shape | ✅ 10,324 物体 | `finesplat/23h_prepare_gobjaverse.py` | **可以** | `_nd.exr` ch3 z→射线距离；相机 Blender→OpenCV（`R_c2w=[x,−y,−z]`，`fx≈710`，bbox 中心投影对拍）；valid = alpha>0 & depth>0；**转换时合成背景**：从 DL3DV 随机抽帧 cover-resize 到 512² 按 alpha 合成，json 记 `bg_path`（2026-12-23 峰哥定） | 读 EXR 需 `OPENCV_IO_ENABLE_OPENEXR=1`；40 视角环绕按有序窗口取，不需要 random 模式 | ✅ **12-23 完成**（23h，8 组并行）：10,323 物体（10,324 中 1 个失败，见 split_report）、88 GB。**12-24 收尾**：117 号复核 10,334 个 json 键全部正确；8 份清单已合并 `gobjaverse_fs/lists/train.txt`（10,323 行），`_PREP_DONE` 已写。深度 npy 存 256²（`--depth-size 256`），loader 按自身形状重采样 |
| UE 人像 | ✅ RGB + depths 都在服务器（12-24 更正） | `finesplat/23i_prepare_ue_depth.py` + `dubai_h100/14_ue_convert.sh` | ✅ **已转完** | 24-bit `mm=(B<<16)\|(G<<8)\|R` → z→射线距离；1000 m 远景置 0；源分辨率远侧腐蚀 2 px；深度 NEAREST 缩存 1024²；**不裁剪**（同 91 组全幅；23a 头肩裁剪不适用于 417 组，人物在下半部）；RGB 引用源路径 | 3 个坏 depth png 已补传；1 个坏 cameras.json 跳过 | ✅ **12-24 完成**：416 case / 79,728 帧 / 158 GB，清单 `ue_417_fs/lists/train.txt`（`_PREP_DONE` 在），契约抽查 20 json 通过；深度有效像素中位 0.76、射线距离中位 6.1 m（p10–p90：3.8–10.8 m）。待 82 号尺度验收（d_n 分位） |
| Hypersim | 黄区已转（`Hypersim_incomplete` 314 场景，81 号）；蓝区 raw ⏳ 排队 | 81 | 蓝区等 raw 到位 | 米制 GT 已是射线距离（81 号 RAY_DISTANCE，零换算） | 蓝区 raw 457 场景已到（12-23）；**蓝区 81 号转换中**（12-23 启动，按场景分 4 份并行，输出 `datasets/hypersim_fs/part{0..3}`，日志 `_convert_tmp/81_part*.log`；⚠️ 81 要求场景目录直接在 `--dataset-root` 下，H100 用 `hypersim_raw/views/part*` 软链接视图；split CSV 已从 ml-hypersim 仓库补到根目录；twoxplat env 补装了 `h5py`） | 🟦 黄区完成；**✅ 蓝区完成（12-23）**：758/769 轨迹（11 条官方短轨迹因有效帧 <41 跳过），110 GB；清单已按 split 合并并转绝对路径：`hypersim_fs/lists/{train,val,test}.txt`（605 / 75 / 78，12-24 复核）；早先 `all.txt` 的分片相对路径问题已作废。待 82 号验收 |
| ✅ 93 分卷 3.5 TB 已下（12-25）；解压中（17 号，4 worker） | `finesplat/23j_prepare_wildrgbd.py` + `dubai_h100/18_wildrgbd_convert.sh` | **已解压的类别可以**（razor 转换中） | int32 PNG 毫米 → z → 射线距离；valid = 前景 mask & z>0 & z<0.95·max_dist；LiDAR 原分辨率 256×192 放大到 480×640，远侧腐蚀 2 px；`cam_poses.txt` 按 **c2w（OpenCV）** 解释后取逆（12-28 实测：背景点跨帧投影内点率 c2w 在 3/4 场景明显更高，OpenGL 手性排除；ARKit 漂移使判据不算锐，留作 82 号首个复核点）；抽帧 stride 3（355→118 帧/场景，深度 npy ≈1.9 TB 而非 5.8 TB）；RGB 引用源 png 不复制 | 每类解压完 → `18 号 run`（自带 skip-existing，自动纳入新类别）；全部解压完后处理 `ball`；最后 `18 号 merge` | 🟦 **噪声审计已做**（razor 4 场景）：前景缺深度 0.3–2.1%，相邻帧深度重复误差中位 0.6–1.1%、p90 1.8–5.0%，平面残差中位 3–4 mm，发布包无置信度图 → E6-2 §1.4 ④ 的「≈1%【待核实】」坐实。**razor 转换中**（594 场景，16 分片；12-28 02:50 时 306/594，盘被解压占用时每分片约 45 s/场景） | ⬜ |
| ScanNet++ | ⏳ **下载中**（12 号，12-24 07:19 起）：09:30 已到 53 场景 / 51 GB（dslr + iphone），≈6.7 MB/s，全程约 2.5 天；只下 nvs_dslr + iphone 三个 nvs 划分 | 待写（原计划 23f） | 下载完即可 | 仅 iPhone 有 LiDAR 深度，入训用 iPhone RGB + 深度 | 审核已过、token 已配置；等下载完成 → 解压 → 23f 转换 | ⏳ **下载中**（53 场景 / 51 GB，12-24 09:30）；解压、转换未开始 |

## 6f. 下载待办盘点（2026-12-24，经 `hq_h100` 实测；训练 A2 段已在跑，step 4K+）

现状一句话（**2026-12-24 09:30 实测**）：**训练这一波用的四源（DL3DV / Hypersim / BlendedMVS / G-Objaverse）已全部就位且转换完成**，
UE 417 带深度转换也已完成（416 case）。还在路上的只有两类：**正在下载的 ScanNet++**（53 场景 / 51 GB，约 2.5 天）、
**MVHumanNet++ 与 WildRGB-D 已于 12-24 09:45 起并行下载**（分别 ≈100 / ≈120 MB/s；当前配方里占 0% / 10%）。链路总入口实测 284 MB/s，瓶颈是各源端限速而非带宽。
SATA 盘 110 T 已用 26%，**空间不是约束**；约束是**下载链路单流 5～7 MB/s**（实测，与训练 dataloader 共享阵列时会更低）。

| 数据集 | 下载 | 解压 | 转换 | 一句话 |
|---|---|---|---|---|
| DL3DV 2K / 960P / 480P | ✅ 10581 zip | ✅ | ✅ `dl3dv_2k_fs_768` 10,340 / `dl3dv_960_fs` 10,347 / `dl3dv_480_fs` 10,385 | 训练与评测都已就位 |
| Hypersim | ✅ 457 场景 | ✅ 1.7 TB | ✅ `hypersim_fs` 758 轨迹（110 GB） | A 段 35.7% 已在训 |
| G-Objaverse Human-Shape | ✅ 10,324 物体 | ✅ 522 GB | ✅ `gobjaverse_fs` 10,323 物体（88 GB） | A 段 21.4% 已在训 |
| BlendedMVS plus | ✅ 194 目录 | ✅ 104 GB | ✅ `blendedmvs_fs` 194 场景（42 GB） | A 段 14.3% 已在训 |
| UE 417 | ✅ RGB + depths | — | ✅ `ue_417_fs` 416 case（158 GB） | 待 82 号验收、92 号并入清单 |
| ScanNet++ | ⏳ 53 场景 / 51 GB | ⬜ | ⬜（23f 待写） | 约 2.5 天下完 |
| MVHumanNet++ | ⏳ 下载中（15 号，09:45 起）：main 3/24 卷完成、15 卷续传中，≈100 MB/s | ⬜ | ⬜ | main 约 2.5 h；之后 `MVH_SETS="depth normal" bash 15 run` |
| WildRGB-D | ✅ 93 分卷 3.5 TB（12-25）；`ball.z01` 坏块补下中 | ⏳ 解压中（17 号，4 worker；已解压 razor，其余 45 类进行中） | 🟦 23j 已写，razor 转换中（594 场景）；每类解压完重跑 `18 run` 纳入 | 下完约 4 TB；解压 + 转换预计 1–2 天（SATA 与训练共享） |


| 优先 | 数据集 | 服务器现状 | 还缺什么 | 体量 / 预计耗时 | 怎么续（脚本待在 `dubai_h100/` 重写） |
|---|---|---|---|---|---|
| ① | **UE 417 转换** | ✅ 完成（12-24）：416 case / 79,728 帧 / 158 GB，清单 `datasets/ue_417_fs/lists/train.txt` | 82 号尺度验收；92 号并入 E6-2 清单（UE 尚未进当前 A2 训练清单） | — | `dubai_h100/14_ue_convert.sh status` 可复查；口径见 §3 |
| ② | **ScanNet++** | ⏳ **下载中**：53 场景 / 51 GB（12-24 09:30，07:19 启动，≈6.7 MB/s） | 其余场景（默认包 ≈1.5 TB）；解压；23f 转换 | 按当前速度约 **2.5 天**下完；转换 CPU 任务待估 | 中断后重跑 `dubai_h100/12_scannetpp_download.ps1 Run` 续传；`Status` 看进度。日志 `scannetpp_logs/scannetpp_20261224_071911.log` |
| ③ | **MVHumanNet++** | ⏳ **下载中**（15 号，12-24 09:45 起）：`raw/main/` 3/24 卷完成、15 卷续传中，≈100 MB/s | 其余分卷 + 合并解压；depth / normal 0.67 TB 在 main 之后起 | main 剩余 ≈870 GB ≈2.5 h；总量 1.83 TB | `bash dubai_h100/15_mvhumannet_download.sh status`；main 完成后 `MVH_SETS="depth normal" bash … run`；重跑 `run` 续传 |
| ④ | **WildRGB-D** | ✅ 93 分卷 3.5 TB（12-25）；`ball.z01` 坏块补下中 | ⏳ 解压中（17 号，4 worker；已解压 razor，其余 45 类进行中；坏块用 `17 repair`） | 🟦 23j 已写，razor 转换中（594 场景）；每类解压完重跑 `18 run` 纳入，最后 `18 merge` | 解压后 ≈4 TB + 深度 npy ≈1.9 TB；解压 + 转换预计 1–2 天（SATA 与训练共享） | `bash dubai_h100/17_wildrgbd_extract.sh status` / `bash dubai_h100/18_wildrgbd_convert.sh status`；口径见 §6「转换为 E6-2 训练格式」 |

不下的：DL3DV-ALL-4K（39.9 TiB，§7 第 5 条）、G-Objaverse 全集 6.5 TB、BlendedMVS++ / 高清 / 网格包。
ScanNet++ 官方 test 包（`FineSplat_Datasets scannetpp/`）只在做官方协议评测时再下。

**下载与训练共用 SATA 盘**：A2 训练在读 5.2 万行清单 + 写 ckpt，下载请用 `ionice -c3` 或限速，避免拖慢训练
（12-23 转换时被下载挤到 1/3 速度的教训，反向同理）。

## 7. 待核实清单

| # | 项 | 怎么核 |
|---|---|---|
| 1 | `dl3dv_480_fs` train 10385 > 官方 10347：多出的 38 个是否含 test 场景 | `comm` 对比 `train_scenes.txt` 与官方 `test_scenes.txt` |
| 2 | `dl3dv_960_fs` test 134 < 官方 140：缺哪 6 个、原因 | 同上 |
| 3 | `dl3dv_2k_fs_768` 最终场景数 / 失败数 / 产物总量 | 转换结束后 `ls train | wc -l`、日志末尾 fails、`du -sh` |
| 4 | ✅ 2026-12-23 已核实：OPENCV 内参（像素单位）、4×4 w2c；深度 24-bit 打包、平面 z、1000 m 为远背景（见 §3） |
| 5 | DL3DV-ALL-4K 何时下：2026-12-22 决定**暂缓**，等 Hypersim / WildRGB-D / BlendedMVS / G-Objaverse 落定、盘与带宽空闲时再排期（39.9 TiB；HF 要对 4K repo 单独 Agree；`14 号 --repo 4K --jobs 8` 下载 ≈4 天，预缩转换读 ~4 GB/场景 ≈2K 的 4 倍） | 排期时先 `14 号 --repo 4K --list` 核体积与 Agree 状态 |
| 6 | ~~WildRGB-D 分卷拼接 + python 解压是否通过 CRC~~ ✅ 已闭环（12-23 razor 实跑通过；12-28 全量解压中，坏块用 `17 repair`） | — |
| 7 | Hypersim 全量下载耗时与总量 | 67 号跑完后看 `logs/download_*.log` 与 `du -sh` |
| 8 | MVHumanNet++ 体积、`camera.npz` 字段约定、ModelScope 从迪拜的下载速度 | 授权后看 ModelScope 文件清单；下 1 个序列探速与读 npz |
| 9 | BlendedMVS.zip 281 MB 与「low-res 27.5 GB」的差异；BlendedMVS++ 体积；场景目录字段 | 下一组看目录 |
| 10 | G-Objaverse 多流总带宽；`.json` 相机约定 | 16 流试 100 个 tar；读 1 个 json |
| 11 | ⚠️ **sata 盘出现读 I/O 错误**（2026-12-23）：`BlendedMVS1.z27` 持续 `Errno 5`（已删重下）；G-Objaverse 两个 tar 瞬时 EIO、重读正常。高负载下 HDD 偶发命令超时还是坏道，需有 root 时看 `dmesg`/SMART | 有 root 时 `smartctl -a /dev/sdc`、`dmesg \| grep -i -E "sdc\|ata"`；若同一文件重下后仍 EIO → 坏道，联系运维 |
