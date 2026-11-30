# FineSplat on WSL2（RTX 3090 24 GB）

官方 README 的目标栈是 Python 3.12 / torch 2.10.0+cu130 / gsplat 装 QitaoZhao fork 源码。
本机走的是「clone 已验证 env」的路线，版本差记在下面，实测数字只代表本机版本口径。

## 环境实况

| 项 | 官方 | 本机（2026-11-30） |
|---|---|---|
| Python | 3.12 | 3.11（clone `zipsplat` env） |
| torch | 2.10.0+cu130 | 2.8.0+cu128 |
| gsplat | QitaoZhao fork 源码装 | 1.5.3（PyPI），API 已含 `render_mode` / `rasterize_mode` |
| GPU | B200（训练） | RTX 3090 24 GB，driver 595.95 / CUDA 13.2 |
| 驱动侧 CUDA | 13.0 | 13.2（向后兼容 cu128 轮子） |

`00a_setup_env.sh` 会检查 `gsplat.rendering.rasterization` 是否带 `render_mode` / `rasterize_mode`，
缺了才改装 fork —— 少编译一次 gsplat 就省十几分钟。

## 上手

```bash
cd /mnt/c/code/media_code
bash finesplat/00a_setup_env.sh      # clone 官方仓 + clone env + 装 requirements
bash finesplat/01_download_models.sh # 下 finesplat_224res.pt（+ 结构自检）

# 单个场景冒烟（本机已有的肖像采集）
IMAGES_DIR=~/output/da3_portrait_batch_v2/<scene>/images \
NUM_VIEWS=6 SCENE_NAME=portrait6v bash finesplat/02_run_inference.sh
```

结果在 `~/output/finesplat_results/<scene>/unposed/`，搬到 Windows 盘：

```bash
SRC=~/output/finesplat_results bash finesplat/08_move_output.sh   # → /mnt/d/output/results/finesplat_results
```

## 本机踩到的坑

1. **`git clone` 走 GitHub git 协议会挂住**（5 分钟只拉到 124 K，`git clone --depth 1` 也一样）。
   改用 `codeload` 的 tarball，十几秒完成；`00a_setup_env.sh` 已把 tarball 设为首选、
   git 作为回退。代价是拿不到 `.git`，commit 号靠人工记录（本次 `886513c`）。
2. **`pkill -f "<pattern>"` 会杀掉自己**：模式串出现在自己的 `bash -lc` 命令行里，
   直接把自己那条 shell 打死，后续命令全部不执行且无输出。
3. **非登录 shell 里没有 `conda`**：`wsl -d Ubuntu2404 -- bash -lc` 有时拿不到 conda，
   `_env.sh` 里已经有 `~/miniconda3` 的 fallback，脚本内不要再手写 `conda activate`。
4. **Windows → WSL 传路径会被 MSYS 改写**：`wsl ... python3 /mnt/c/...` 变成
   `C:/Program Files/.../mnt/c/...`。加 `MSYS2_ARG_CONV_EXCL='*'` 前缀即可。
5. **`wsl.exe` 会吞掉 `$?` / `$var`**：脚本里的 `echo EXIT=$?` 打印为空。判成败靠日志标记
   （`🎉` / `❌`）或外层退出码，不要靠跨 wsl 的 `$?`。
6. **通道号与磁盘**：gzip 下载约 1 MB/s 级别时先确认没有别的任务在抢带宽（本次 pip 与权重同时跑）。
7. **HF 直连 000、镜像单连接 ~0.5 MB/s**：`finesplat_224res.pt` 5.63 GB，单连接要 3 小时。
   用 `python finesplat/01a_hf_chunk_download.py <hf-mirror 的 resolve URL> <本地路径> --workers 8`
   分块并发（实测 ~1.6 MB/s，且可断点续传）。注意 URL 要用 `/resolve/main/...`，
   小文件的 `Content-Length` 是重定向桩的短长度，脚本读的是 `X-Linked-Size`。

## 显存与耗时（3090 24 GB，224²，6 视角）

见 [`EXPERIMENTS.md`](EXPERIMENTS.md) 的实测表：未剪枝 75 K 高斯 + 4 步双渲染在 24 GB 内可跑；
单场景耗时里 DA3 前向与 4×(detach + 可微) 渲染是主要项，EPA（若开）是 200 步反向传播，
远超整个前馈网络——只在给得出 target GT 图时才有意义。
