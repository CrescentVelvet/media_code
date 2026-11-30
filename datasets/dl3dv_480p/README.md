# DL3DV-ALL-480P 下载器

把 [DL3DV/DL3DV-ALL-480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) 整份拉到本地，
支持**文件级断点续传**、**多线程并发**、**实时进度条**。

| 项 | 值 |
|---|---|
| 文件数 | 10,581 个 zip（已剔除 `README.md` / `.gitattributes`） |
| 总量 | 810.8 GB（= 755.1 GiB，Windows 口径） |
| 结构 | `<分卷>/<sha256>.zip`，一个 zip = 一个场景的 480P 帧 + 相机位姿 |
| 分卷 | `1K`…`11K`（8K 有 1037 个，11K 只有 544 个） |
| 权限 | **gated(auto)** —— 必须在网页点过同意，并带 HF token |

## 前置（不做会 401/403）

1. 登录后打开数据集页，点 **Agree and access repository**（auto 模式，点了立即通过）
2. 建一个 read token：<https://huggingface.co/settings/tokens>
3. 设成环境变量：

```powershell
# PowerShell（当前窗口）
$env:HF_TOKEN = "hf_xxxxxxxx"
# 永久
setx HF_TOKEN "hf_xxxxxxxx"
```

```bash
# bash / WSL
export HF_TOKEN=hf_xxxxxxxx
```

也可以不给环境变量，用 `--token hf_xxx` 或让脚本读 `~/.cache/huggingface/token`（跑过 `hf login` 就有）。

## 用法

```bash
# 全量 -> 默认目录 D:\dataset\训练数据\DL3DV-ALL-480P
python 01_download_dataset.py

# 先看看有哪些分卷、各多大
python 01_download_dataset.py --list

# 只下某几个分卷
python 01_download_dataset.py --volumes 1K 2K

# 冒烟：先下 3 个文件确认能跑通
python 01_download_dataset.py --limit 3

# 只统计计划量，不落盘
python 01_download_dataset.py --dry-run

# 自定义目录 / 并发
python 01_download_dataset.py --out "E:\data\dl3dv" --jobs 8
```

网络相关：

```bash
# 直连 HF 需要代理时
python 01_download_dataset.py --proxy http://127.0.0.1:10808

# 走镜像（国内通常更快，token 会透传给上游）
python 01_download_dataset.py --endpoint https://hf-mirror.com

# 公司代理拦 TLS 证书时
python 01_download_dataset.py --insecure
```

## 断点续传怎么工作

- 每个文件先写 `<name>.zip.part`，按 `Range` 从已有的字节数继续，下完 `os.replace` 原子改名
- 中断方式随你：Ctrl-C、关窗口、断网、关机 —— 重跑同一条命令即可，已完成的文件按 size 直接跳过
- `.part` 就是进度记录本身，没有额外的状态文件需要维护
- 服务端若返回 200（不支持 Range），会自动回退成整文件重下，正确性优先
- 清单缓存 `_manifest.json`，避免每次重拉 13 页 API；上游更新后加 `--refresh`
- 校验默认只比文件大小（810 GB 全量算 sha256 太慢）；需要强校验加 `--verify`

## 常见问题

**403 / 401 `GatedRepo`** — 没同意条款或 token 不是该账号的 read token。两条都要满足。

**速度慢** — 单连接通常 5–20 MB/s，`--jobs` 提到 6–8 一般能吃满带宽；国内可换
`--endpoint https://hf-mirror.com`。本地代理/镜像哪个快就换哪个，脚本对两者都适用。

**空间** — 全量需约 755 GiB 空闲。脚本启动时会预检并在空间不足时直接退出。

**下了一半想改目录** — `.part` 跟着文件走，把整个目录（含 `.part` 和 `_manifest.json`）搬过去即可续。

**日志里出现 hash 名字看不懂** — 上游就是这样命名的，zip 名即场景 sha256；场景 ↔ 内容的映射要看 DL3DV 官方 metadata。
