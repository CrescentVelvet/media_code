# DATASETS.md — 蓝区 H100 上的数据集清单

> 记录**这台机器**上有哪些数据、放在哪、什么格式、多少量、带不带位姿/内参、由哪个脚本产出。
> 新增 / 转换 / 删除数据集后必须同步本表（一次 commit 只改一行也行）。
> 原则：数字来自实测（`ls | wc -l`、`df -h`、json 抽样），没核实的写【待核实】，不要凭记忆填。
> 机器无关的算法侧细节（转换逻辑、位姿换算）在 `finesplat/` 对应脚本的 docstring 里，这里只放索引。
>
> 盘：`/data/sata/00950754`（HDD 110 T，放原始包与转换产物）· `/data/00950754`（SSD 3.5 T，放 env / 代码 / 热数据，**已用 93%**）。
> 容量口径：Windows 属性页是 GiB、`du`/`df` 的 `G` 也是 GiB，`rsync` 报的是 GB——写数字时注明。

## 0. 一页速查

| 数据集 | 用途 | 状态（2026-12-21） | 位置 |
|---|---|---|---|
| DL3DV-ALL-480P / 960P / 2K（原始 zip） | 转换源 | ✅ 各 10581 zip 齐（4K 目录为空） | `/data/sata/00950754/dl3dv/DL3DV-ALL-*` |
| `dl3dv_480_fs` | 1-a/1-b/MVP 路线训练 | ✅ 10385 train / 134 test | `/data/sata/00950754/dl3dv/dl3dv_480_fs` |
| `dl3dv_960_fs` | E1–E7（448²）训练 / 评测 | ✅ 10347 train / 134 test | `/data/sata/00950754/dl3dv/dl3dv_960_fs` |
| `dl3dv_2k_fs_768` | **E8（768²）训练**，预缩产物 | ⏳ 转换中（6979 / 10347） | `/data/sata/00950754/dl3dv/dl3dv_2k_fs_768` |
| `dl3dv_2k_fs` | E8 评测 test（原生 2K） | ⏳ 排队（主转换后自动跑 140 场景） | `/data/sata/00950754/dl3dv/dl3dv_2k_fs` |
| UE 渲染数据 91 组 / 417 组 | 人像前馈重建 | ✅ | `/data/sata/00950754/datasets/ue_20261208_91`、`ue_20261214_417` |
| ScanNet++（原始） | 计划：训练 | 📋 方案已定，待注册账号拿官方下载脚本 | 目标 `/data/sata/00950754/datasets/scannetpp_raw` |
| FineSplat_Datasets `scannetpp/`（官方 test 包） | 计划：ScanNet++ 官方协议评测 | 📋 复用 14 号 + `--include` | 目标 `/data/sata/00950754/datasets/scannetpp` |

## 1. DL3DV（原始 zip）

| 项 | 480P | 960P | 2K | 4K |
|---|---|---|---|---|
| HF repo | `DL3DV/DL3DV-ALL-480P` | `DL3DV/DL3DV-ALL-960P` | `DL3DV/DL3DV-ALL-2K` | `DL3DV/DL3DV-ALL-4K` |
| zip 数 | 10581 | 10581 | 10581 | 0（目录只有 `_manifest.json`） |
| 分卷 | 1K…11K | 同 | 同 | — |
| 体积 | 755 GiB | 2.8 TiB | 10.3 TiB（11,347 GB） | 约 40 TB【待核实，未下】 |
| zip 内图像 | `images_8/` 480×270 | `images_4/` 960×540 | `images_2/` 1920×1080 | 【待核实】 |
| 位姿 / 内参 | `transforms.json`：`transform_matrix`（NeRF/OpenGL 约定）+ `fl_x/fl_y/cx/cy`，声明 `w=3840 h=2160` | 同 | 同；4.8% 场景声明 1920×1080、极少数竖构图，**统一 scale=2.0 即可** | — |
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
| `dl3dv_2k_fs_768` | **768×768** / `images_768` | 10347（进行中） | — | 有 / 有（loader 同款缩放+裁剪后的值） | `23b --2k --preresize 768`（twoxplat env 的 python） | `train_scenes.txt`（结束时重写）、`dl3dv_train_2k.txt`（队列脚本生成） | json 带 `preresize: 768` 与 `preresize_source`；与原生走 loader 逐位等价（`23d` 对拍）；横向视野 56%，与 E3 同 |
| `dl3dv_2k_fs` | 1920×1080 / `images_2` | — | 140（排队） | 有 / 有（scale 2） | `23b --2k --subset test`（mvp env 的 python） | `dl3dv_test_2k.txt`（队列脚本生成） | 只做 E8 评测 test（A'=E3@448 要从原生缩放） |

**训练清单怎么给**：2Xplat 训练 yaml 的 `data_path` 要的是**每行一个 `opencv_cameras.json` 绝对路径**，不是 `train_scenes.txt` 的 scene_id——用一行 `sed` 转换（README §6.8 第 4 步）。

## 3. UE 渲染数据（人像前馈重建）

| 目录 | 内容 | 数量 | 格式 | 位姿 / 内参 | 相关 |
|---|---|---|---|---|---|
| `datasets/ue_20261208_91` | UE 渲染人像，RGB jpg 2048² + depth + cameras/info json | 91 组（1 空 → 90 有效） | 每组 `images/`、`cameras.json`、`info.json` | 有【字段待核实】 | 上传 `13_rsync_dataset.sh`；`finesplat/ADAPT_UE_PORTrait_448.md` |
| `datasets/ue_20261214_417` | 同上，第二批 | 417 组（159.4 GB 实传，不含 exr） | 同上 | 同上 | `52_ue_upload.sh`（已删，git 可查） |

## 4. ScanNet++（计划中）

| 项 | 内容 |
|---|---|
| 来源 | TUM `kaldir.vc.in.tum.de/scannetpp`，**不在 HF**；注册 + 同意 ToS 后在 dashboard 下载带个人 token 的官方下载脚本（过期可续） |
| 规模 | 1006 场景；默认包（DSLR 2MP + iPhone + mesh/语义）1.5 TB；DSLR 2MP 单独 371 GB；mesh/语义 132 GB |
| 划分 | `split/nvs_sem_train.txt` 856 · `nvs_sem_val.txt` 50 · `nvs_test.txt` 50 · `nvs_test_iphone.txt` 12 |
| 训练用源 | `data/<scene>/dslr/resized_undistorted_images/`（去畸变 2 MP JPG）+ `dslr/nerfstudio/transforms.json`（**OpenGL 约定**，`frames` / `test_frames`）；iPhone 为 60 FPS `rgb.mkv`，需官方脚本解码，暂不用 |
| 下载 | 目标目录 `datasets/scannetpp_raw`；只下 DSLR + 元数据（约 400 GB）；薄壳脚本 `65_scannetpp_download.sh`（**待写**，需先拿到官方脚本的 `--help`） |
| 转换 | `finesplat/23f_prepare_scannetpp.py`（**待写**）→ 训练格式 `train/<scene>/opencv_cameras.json`，支持 `--preresize`；位姿换算需与官方 DSLR `colmap/images.txt` 对拍 |
| 评测 | 官方协议用 HF `HwasikJeong/FineSplat_Datasets` 的 `scannetpp/`（`.torch` chunk，iPhone 图，YoNoSplat 索引）——复用 `14_download_dl3dv.py` 加 `--include scannetpp/`（**待改**） |

## 5. 待核实清单

| # | 项 | 怎么核 |
|---|---|---|
| 1 | `dl3dv_480_fs` train 10385 > 官方 10347：多出的 38 个是否含 test 场景 | `comm` 对比 `train_scenes.txt` 与官方 `test_scenes.txt` |
| 2 | `dl3dv_960_fs` test 134 < 官方 140：缺哪 6 个、原因 | 同上 |
| 3 | `dl3dv_2k_fs_768` 最终场景数 / 失败数 / 产物总量 | 转换结束后 `ls train | wc -l`、日志末尾 fails、`du -sh` |
| 4 | UE 两组的 json 字段（位姿约定、内参是否归一化） | 抽一组读 `cameras.json` / `info.json` |
| 5 | DL3DV-ALL-4K 是否还要下（40 TB，占 sata 一半） | 决策项 |
