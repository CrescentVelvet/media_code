#!/usr/bin/env python3
"""DL3DV-ALL 下载器（480P / 960P / 2K / 4K）：断点续传 + 多线程并发 + 实时进度条。

数据集: https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P
        https://huggingface.co/datasets/DL3DV/DL3DV-ALL-960P
        https://huggingface.co/datasets/DL3DV/DL3DV-ALL-2K
        https://huggingface.co/datasets/DL3DV/DL3DV-ALL-4K
        gated(auto) —— 必须先在网页点 "Agree and access repository"，再带 HF token 下。
        各 repo 都是 10,581 个 zip / 11 个分卷目录（1K…11K）：
          480P =  810.8 GB ( 755.1 GiB)     960P = 3015.0 GB (2807.9 GiB)
          2K   = 11347.4 GB (10568.1 GiB)   4K   = 约 40 TB（--list 实测 39.9 TiB）
        ⚠️ 每个 repo 都要**单独**点一次 Agree：2K 点过之前 resolve 返回 403。

⚠️ 各分辨率的文件名完全相同（场景 hash，如 1K/001dccbc….zip），只是内容不同
   （同一场景 56.5 MB vs 210.5 MB）。指向同一目录会静默覆盖对方，因此：
     1) 输出目录按 repo 名自动推导，不让人手写错
     2) 目标目录 _manifest.json 记录的 repo 不一致时直接拒跑（见 check_out_repo）

为什么放 canada_h100/ 而不是算法目录：实测只有蓝区 H100 下得动。
    2026-11-30 同一 HF 文件实测：H100 单流 29.9 MB/s、4 并发 ~120 MB/s；
    本机经 10808 只有 0.49 MB/s、直连不通，且本机→H100 上行仅 1 MB/s
    （811 GB 要传 9.4 天），所以"本机下完再传"这条路不成立。

用法（服务器上）:
  export HF_TOKEN=hf_xxxxxx
  ./14_download_dl3dv.py --list                       # 看 480P 分卷（默认）
  ./14_download_dl3dv.py --repo 960P --list           # 看 960P 分卷
  ./14_download_dl3dv.py --repo 2K --list             # 看 2K 分卷
  ./14_download_dl3dv.py --limit 3                    # 冒烟 3 个文件
  ./14_download_dl3dv.py --repo 960P --jobs 8         # 全量 960P（默认落 /data/sata）
  ./14_download_dl3dv.py --repo 2K --jobs 8           # 全量 2K（10.3 TiB，约 26h @120MB/s）
  ./14_download_dl3dv.py --repo 2K --volumes 1K 2K    # 只下两个分卷
  ./14_download_dl3dv.py --endpoint https://hf-mirror.com
  ./14_download_dl3dv.py --dry-run                    # 只统计不下

  --repo 接受分辨率短名（480P / 960P / 2K / 4K）或完整 repo id（DL3DV/DL3DV-ALL-2K）。

设计要点:
  - 每个文件先写 <name>.part，中断后按 HTTP Range 续传；下完 atomically rename 成正式名
  - 服务端若返回 200（不支持 Range）则自动回退整文件重下，保证正确性优先
  - 401/403 立即整体中止并给出「同意协议 / 配 token」的指引，不做无谓重试
  - 断点信息全在磁盘（.part + _manifest.json），换进程、断电、关机都能续
  - 校验默认只比 size（全量 sha256 太慢），--verify 才逐文件算 sha256
  - 清单缓存按 repo 隔离：_manifest.json 记 repo 字段，不匹配即属于另一分辨率
"""
import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

DEFAULT_REPO = "DL3DV/DL3DV-ALL-480P"
# 已核实的四套分辨率。--repo 也可直接给完整 repo id，走任何 DL3DV-ALL-* 变体。
KNOWN_RES = {
    "480p": "DL3DV/DL3DV-ALL-480P",
    "960p": "DL3DV/DL3DV-ALL-960P",
    "2k": "DL3DV/DL3DV-ALL-2K",
    "4k": "DL3DV/DL3DV-ALL-4K",
}
REPO = DEFAULT_REPO  # 运行时由 --repo 覆盖（单进程 CLI，下载前设定，无需线程同步）
REPO_TYPE = "dataset"  # HF repo 类型：dataset → /api/datasets/、/datasets/<repo>/resolve/；model → /api/models/、/<repo>/resolve/
MANIFEST = "_manifest.json"
CHUNK = 1 << 20  # 1 MiB
REDIRECT_CODES = (301, 302, 303, 307, 308)


def resolve_repo(s):
    """把 '2K' / 'dl3dv/deliver-2k' 之类的写法归一到完整 repo id。"""
    if not s:
        return DEFAULT_REPO
    t = s.strip().strip("/")
    if "/" in t:
        return t
    return KNOWN_RES.get(t.lower(), f"DL3DV/DL3DV-ALL-{t.upper()}")


def default_out_for(repo):
    """输出目录从 repo 名推导，绝不与另一分辨率共用。

    各分辨率 zip 文件名完全相同（场景 hash），共用目录会互相覆盖，所以这里不接受手写。
    服务器落 SATA：/data 只剩 733 GiB，连 480P 的 755 GiB 都装不下，更别说 960P/2K/4K。
    这块盘是 HDD（~179 MB/s 写），全量写盘不是瓶颈——下载才 30～120 MB/s。
    """
    name = repo.rsplit("/", 1)[-1]
    if not name.startswith("DL3DV-ALL-"):
        # 非 DL3DV 的 HF 仓（如 FineSplat_Datasets 的 scannetpp/、hongchi/wildrgbd）统一落 datasets/<name>
        return f"D:\\dataset\\训练数据\\{name}" if os.name == "nt" else f"/data/sata/00950754/datasets/{name}"
    return f"D:\\dataset\\训练数据\\{name}" if os.name == "nt" else f"/data/sata/00950754/dl3dv/{name}"


def check_out_repo(out, repo):
    """目标目录若已属于另一数据集，立刻停手。

    文件名在 480P/960P/2K/4K 之间完全撞车，混放 = 静默覆盖已下好的数据，且事后无法分辨。
    _manifest.json 是唯一可靠的归属凭据，所以它不一致就直接拒跑，不做"自动迁移"。
    """
    path = os.path.join(out, MANIFEST)
    if not os.path.isfile(path):
        # 没有清单却有 zip：可能是别的工具/旧副本，提醒但不拦（正常流程一定会写清单）
        try:
            n = sum(1 for _ in os.scandir(out)) if os.path.isdir(out) else 0
        except OSError:
            n = 0
        if n:
            print(f"⚠️ 目录非空（{n} 项）但没有 {MANIFEST}，无法确认属于哪个分辨率；按 size 逐文件核对，不匹配的会重下。")
        return
    try:
        with open(path, encoding="utf-8") as f:
            have = json.load(f).get("repo")
    except (OSError, ValueError):
        print(f"⚠️ {path} 读不出来，当作无清单处理（会重新拉取并覆盖它）。")
        return
    if have and have != repo:
        sys.exit(
            f"❌ 目录归属冲突：{out}\n"
            f"   该目录的清单记录 repo = {have}\n"
            f"   本次要下     repo = {repo}\n"
            f"   各分辨率数据文件名完全相同，混放会覆盖已下好的文件。\n"
            f"   请换 --out，或先备份并删掉该目录。"
        )


# ---------------------------------------------------------------- 终端 / 格式化


def setup_stdout():
    """中文路径 + emoji 在 cp936 控制台会编码失败，强制 utf-8 并允许替换字符。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def enable_ansi():
    """Windows 老 conhost 默认不解析 ANSI 转义，手动开 VT 处理。"""
    if os.name != "nt":
        return True
    try:
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        return bool(k.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


def fmt_size(n):
    """1024 进制（与 Windows 资源管理器一致）：1 GB = 1024^3 字节。"""
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024.0


def nearest_existing(p):
    """目标目录可能还不存在（多级未创建），向上找到第一个存在的祖先再问磁盘空间。"""
    p = os.path.abspath(p)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            return p
        p = parent
    return p


def fmt_time(sec):
    if sec is None or sec != sec or sec == float("inf") or sec < 0:
        return "--:--"
    sec = int(sec)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def short_name(rel):
    base = rel.rsplit("/", 1)[-1]
    if len(base) <= 22:
        return base
    return f"{base[:8]}..{base[-8:]}"


# ---------------------------------------------------------------- 鉴权 / HTTP


class AuthError(RuntimeError):
    pass


class Interrupted(RuntimeError):
    pass


def find_token(cli_token):
    """优先级：--token > 环境变量 > HF 缓存 token 文件。"""
    if cli_token:
        return cli_token.strip()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        v = os.environ.get(key)
        if v and v.strip():
            return v.strip()
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    for p in (os.path.join(hf_home, "token"), os.path.join(os.path.expanduser("~"), ".huggingface", "token")):
        if os.path.isfile(p):
            try:
                v = open(p, encoding="utf-8").read().strip()
                if v:
                    return v
            except OSError:
                pass
    return None


class NoRedirect(HTTPRedirectHandler):
    """关掉自动跟随，自己控制（保证 Range 头在跳转后仍然有效）。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HF:
    def __init__(self, endpoint, token, proxy, timeout, insecure):
        self.endpoint = endpoint.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.insecure = insecure
        handlers = [NoRedirect()]
        if insecure:
            import ssl

            ctx = ssl._create_unverified_context()
            handlers.append(HTTPSHandler(context=ctx))
        if proxy is not None:
            handlers.append(ProxyHandler({"http": proxy, "https": proxy} if proxy else {}))
        self.opener = build_opener(*handlers)

    def _request(self, url, extra=None, method="GET"):
        headers = {"User-Agent": "dl3dv-downloader/1.0"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra:
            headers.update(extra)
        return Request(url, headers=headers, method=method)

    def open_follow(self, req):
        """手动跟随重定向；跨主机时摘掉 Authorization（不把 token 送给 CDN）。"""
        url = req.full_url
        headers = {k: v for k, v in req.header_items()}
        same_host = urlsplit(self.endpoint).netloc
        for _ in range(6):
            try:
                return self.opener.open(req, timeout=self.timeout)
            except HTTPError as e:
                if e.code not in REDIRECT_CODES:
                    raise
                loc = e.headers.get("Location")
                if not loc:
                    raise
                url = urljoin(url, loc)
                if urlsplit(url).netloc != same_host:
                    headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
                    same_host = urlsplit(url).netloc
                req = Request(url, headers=headers, method="GET")
        raise RuntimeError(f"重定向次数过多: {url}")

    # -- API ------------------------------------------------------------

    def _get_json(self, url, retries=3):
        """大 JSON 响应偶尔读超时（1000 条约 1MB），单独给长超时 + 重试。"""
        last = None
        for i in range(retries):
            try:
                with self.open_follow(self._request(url)) as r:
                    return json.load(r), r.headers.get("Link", "")
            except (TimeoutError, OSError, ValueError) as e:
                last = e
                if i + 1 < retries:
                    time.sleep(2 * (i + 1))
        raise last

    def _tree_page(self, path):
        """列一层目录，处理 Link: rel="next" 分页。返回 (items, pages)。"""
        url = f"{self.endpoint}/api/{REPO_TYPE}s/{REPO}/tree/main" + (f"/{path}" if path else "")
        items, pages = [], 0
        while url:
            data, link = self._get_json(url)
            pages += 1
            items.extend(data)
            url = None
            if 'rel="next"' in link:
                url = link.split("<")[1].split(">")[0]
        return items, pages

    def api_tree(self):
        """逐目录列文件（递归到叶子；DL3DV 只有一层分卷目录，其他仓可以任意深）。

        用逐目录而不是 ?recursive=true：recursive 会把根目录的目录项混进结果，
        需要额外过滤；逐目录每页 1000 条，语义更干净。两者 size 字段一致。
        """
        files, pages = [], 0
        groups = []
        pending = [""]
        while pending:
            cur = pending.pop(0)
            items, p = self._tree_page(quote(cur, safe="/") if cur else "")
            pages += p
            groups.append([it for it in items if it.get("type") == "file"])
            pending.extend(it["path"] for it in items if it.get("type") == "directory")

        for group in groups:
            for it in group:
                name = it["path"].rsplit("/", 1)[-1]
                if name in (".gitattributes", "README.md"):
                    continue  # 仓库元数据，不是数据本体
                lfs = it.get("lfs") or {}
                files.append(
                    {
                        "path": it["path"],
                        "size": int(it.get("size") or lfs.get("size") or 0),
                        "sha256": lfs.get("sha256"),
                    }
                )
        return files, pages

    def resolve_url(self, rel):
        if REPO_TYPE == "model":
            return f"{self.endpoint}/{REPO}/resolve/main/{quote(rel, safe='/')}"
        return f"{self.endpoint}/datasets/{REPO}/resolve/main/{quote(rel, safe='/')}"

    def stream(self, rel, offset):
        """打开下载流。返回 (response, ranged, total)。

        total 取自服务端 Content-Range/Content-Length，作为真实大小的权威值 ——
        清单里的 size 只用于进度估算和空间预检。
        """
        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        resp = self.open_follow(self._request(self.resolve_url(rel), headers))
        ranged = resp.status == 206
        total = 0
        cr = resp.headers.get("Content-Range") or ""
        if "/" in cr:
            try:
                total = int(cr.rsplit("/", 1)[1])
            except ValueError:
                total = 0
        if total <= 0:
            cl = resp.headers.get("Content-Length")
            if cl and cl.isdigit():
                total = int(cl) + (offset if ranged else 0)
        return resp, ranged, total

    def probe(self, rel):
        """发 1 字节 Range 探测权限，尽早暴露 gated/未同意问题。"""
        try:
            resp, _, _ = self.stream(rel, 0)
            resp.close()
        except HTTPError as e:
            if e.code in (401, 403):
                raise AuthError(f"HTTP {e.code} {e.headers.get('X-Error-Code') or ''}".strip()) from e
            raise


# ---------------------------------------------------------------- 进度状态


class Ctx:
    def __init__(self, out, client, jobs, retries, verify, total_bytes, total_files):
        self.out = out
        self.client = client
        self.jobs = jobs
        self.retries = retries
        self.verify = verify
        self.total_bytes = max(total_bytes, 1)
        self.total_files = total_files
        self.lock = threading.RLock()  # register() 内会再调 _slot()，必须可重入
        self.stopping = threading.Event()
        self.done_bytes = 0
        self.done_files = 0
        self.skip_files = 0
        self.failed = []
        self.active = {}  # rel -> dict(slot, cur, size, rate, last, t)
        self.slots = {}  # rel -> slot id
        self.t0 = time.time()

    # 每线程固定一行，避免进度条跳动
    def _slot(self, rel):
        with self.lock:
            if rel in self.slots:
                return self.slots[rel]
            used = set(self.slots.values())
            for i in range(self.jobs):
                if i not in used:
                    self.slots[rel] = i
                    return i
            self.slots[rel] = 0
            return 0

    def register(self, rel, cur, size):
        with self.lock:
            self.active[rel] = {
                "slot": self._slot(rel),
                "cur": cur,
                "size": size,
                "rate": 0.0,
                "last": cur,
                "t": time.time(),
            }

    def bump(self, rel, nbytes, cur):
        now = time.time()
        with self.lock:
            self.done_bytes += nbytes
            a = self.active.get(rel)
            if a is None:
                return
            a["cur"] = cur
            dt = now - a["t"]
            if dt >= 0.5:
                inst = (cur - a["last"]) / dt
                a["rate"] = inst if a["rate"] == 0 else 0.7 * a["rate"] + 0.3 * inst
                a["last"] = cur
                a["t"] = now

    def unregister(self, rel):
        with self.lock:
            self.active.pop(rel, None)
            self.slots.pop(rel, None)

    def count_done(self):
        with self.lock:
            self.done_files += 1

    def adjust_total(self, delta):
        """服务端报的真实大小与清单有差时修正分母。"""
        with self.lock:
            self.total_bytes = max(self.total_bytes + delta, 1)

    def count_skip(self, size):
        """跳过已存在的文件：字节数已由 main 预统计进 done_bytes，这里只记文件数。"""
        with self.lock:
            self.skip_files += 1
            self.done_files += 1

    def record_fail(self, rel, msg):
        with self.lock:
            self.failed.append((rel, msg))

    def rate(self):
        with self.lock:
            return sum(a["rate"] for a in self.active.values())

    def lines(self):
        with self.lock:
            done = self.done_bytes
            files_done = self.done_files
            failed = len(self.failed)
            act = sorted(self.active.values(), key=lambda a: a["slot"])
            rate = sum(a["rate"] for a in act)
        pct = min(done / self.total_bytes * 100, 100.0)
        width = 28
        filled = int(width * pct / 100)
        bar = "#" * filled + "-" * (width - filled)
        eta = (self.total_bytes - done) / rate if rate > 1 else None
        head = (
            f"[总] {bar} {pct:5.1f}%  {fmt_size(done)}/{fmt_size(self.total_bytes)}  "
            f"{fmt_size(rate)}/s  ETA {fmt_time(eta)}  "
            f"文件 {files_done}/{self.total_files}  跳过 {self.skip_files}  失败 {failed}"
        )
        out = [head[:150]]
        for a in act:
            out.append(
                f"  [{a['slot']}] {a['cur'] / a['size'] * 100 if a['size'] else 0:5.1f}%  "
                f"{fmt_size(a['cur'])}/{fmt_size(a['size'])}  {fmt_size(a['rate'])}/s  {a.get('name', '')}"
            )
        return out

    def set_name(self, rel):
        with self.lock:
            if rel in self.active:
                self.active[rel]["name"] = short_name(rel)


class Panel:
    def __init__(self, height, ansi):
        self.height = height
        self.ansi = ansi
        self.first = True

    def render(self, lines):
        lines = list(lines) + [""] * (self.height - len(lines))
        if not self.ansi:
            sys.stdout.write("\r" + lines[0][:150])
            sys.stdout.flush()
            return
        buf = "" if self.first else f"\033[{self.height}A"
        for ln in lines:
            buf += "\033[2K" + ln[:160] + "\n"
        sys.stdout.write(buf)
        sys.stdout.flush()
        self.first = False

    def close(self):
        if not self.ansi:
            sys.stdout.write("\n")
            sys.stdout.flush()
        self.first = True


# ---------------------------------------------------------------- 下载


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_one(ctx, item):
    rel, size = item["path"], int(item["size"])
    final = os.path.join(ctx.out, *rel.split("/"))
    os.makedirs(os.path.dirname(final), exist_ok=True)
    part = final + ".part"

    if os.path.exists(final):
        got = os.path.getsize(final)
        if not size or got == size:
            ctx.count_skip(got)
            return
        os.replace(final, part)  # 大小不符：当半成品续传

    offset = os.path.getsize(part) if os.path.exists(part) else 0
    if size and offset == size:
        os.replace(part, final)
        ctx.count_skip(offset)
        return
    if size and offset > size:
        # .part 比清单声明的还长 → 数据源 size 不可信，重来
        os.truncate(part, 0)
        offset = 0

    attempt = 0
    while True:
        attempt += 1
        try:
            resp, ranged, total = ctx.client.stream(rel, offset)
            try:
                if offset and not ranged:
                    # 服务端不支持 Range：只能整文件重来
                    offset = 0
                    if os.path.exists(part):
                        os.truncate(part, 0)
                if total > 0 and total != size:
                    ctx.adjust_total(total - size)
                    size = total
                ctx.register(rel, offset, size)
                ctx.set_name(rel)
                mode = "ab" if offset > 0 else "wb"
                with open(part, mode) as f:
                    while True:
                        if ctx.stopping.is_set():
                            raise Interrupted()
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        f.write(chunk)
                        offset += len(chunk)
                        ctx.bump(rel, len(chunk), offset)
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
                ctx.unregister(rel)

            if size and offset != size:
                raise IOError(f"大小不符: 收到 {offset} / 期望 {size}")

            if ctx.verify and item.get("sha256"):
                if sha256_of(part) != item["sha256"]:
                    os.truncate(part, 0)
                    raise IOError("sha256 校验失败，已清空重下")

            os.replace(part, final)
            ctx.count_done()
            return
        except AuthError:
            raise
        except Interrupted:
            raise
        except HTTPError as e:
            if e.code in (401, 403):
                raise AuthError(f"HTTP {e.code} {e.headers.get('X-Error-Code') or ''}") from e
            err = f"HTTP {e.code}"
        except (URLError, OSError, IOError) as e:
            err = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001 — 单文件失败不能拖垮整批
            err = f"{type(e).__name__}: {e}"

        if attempt > ctx.retries:
            ctx.record_fail(rel, err)
            return
        backoff = min(2 ** attempt, 30)
        ctx.set_name(rel)
        time.sleep(backoff)
        offset = os.path.getsize(part) if os.path.exists(part) else 0


# ---------------------------------------------------------------- 清单 / 过滤


def load_manifest(client, out, refresh):
    path = os.path.join(out, MANIFEST)
    if not refresh and os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                m = json.load(f)
            if m.get("repo") == REPO and m.get("files"):
                print(f"[清单] 复用缓存 {path}（{len(m['files'])} 个文件，{fmt_size(sum(f['size'] for f in m['files']))}）")
                return m["files"]
        except (OSError, ValueError):
            print("[清单] 缓存损坏，重新拉取")

    print("[清单] 拉取文件列表（逐目录分页，约 1 分钟）...")
    t = time.time()
    files, pages = client.api_tree()
    total = sum(f["size"] for f in files)
    print(f"[清单] {len(files)} 个文件 / {fmt_size(total)} / {pages} 页 / {time.time() - t:.1f}s")
    os.makedirs(out, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"repo": REPO, "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": files}, f, indent=1)
    os.replace(tmp, path)
    return files


def volume_of(rel):
    return rel.split("/", 1)[0] if "/" in rel else "(root)"


def print_volumes(files):
    agg = {}
    for f in files:
        v = volume_of(f["path"])
        n, s = agg.get(v, (0, 0))
        agg[v] = (n + 1, s + f["size"])
    print(f"{'分卷':<8}{'文件数':>8}{'大小':>12}")
    print("-" * 30)
    tn = ts = 0
    for v in sorted(agg, key=lambda x: (len(x), x)):
        n, s = agg[v]
        tn += n
        ts += s
        print(f"{v:<8}{n:>8}{fmt_size(s):>12}")
    print("-" * 30)
    print(f"{'合计':<8}{tn:>8}{fmt_size(ts):>12}")
    print("（大小按 1024 进制，与 Windows 资源管理器一致）")


# ---------------------------------------------------------------- main


def main():
    global REPO  # --repo 解析后覆盖，供 HF/清单/下载全链路使用
    global REPO_TYPE
    setup_stdout()
    p = argparse.ArgumentParser(
        description="DL3DV-ALL 断点续传下载器（480P / 960P / 2K / 4K）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help=f"数据集：分辨率短名（480P/960P/2K/4K）或完整 repo id（默认 {DEFAULT_REPO}）",
    )
    p.add_argument("--out", help="输出目录（默认按 repo 名推导，各分辨率必须分开）")
    p.add_argument("--repo-type", choices=["dataset", "model"], default="dataset",
                   help="HF 仓类型。hongchi/wildrgbd 是 model 仓，要传 --repo-type model")
    p.add_argument("--include", default="",
                   help="只下路径匹配该正则的文件（其他仓用，如 'scannetpp/' 或 '^bottle'）")
    p.add_argument("--volumes", nargs="*", help="只下这些分卷，如: 1K 2K 3K")
    p.add_argument("--limit", type=int, help="最多下这么多文件（冒烟用）")
    p.add_argument("--jobs", type=int, default=4, help="并发文件数（默认 4）")
    p.add_argument("--retries", type=int, default=5, help="单文件重试次数（默认 5）")
    p.add_argument("--timeout", type=float, default=60.0, help="单次请求超时秒数（默认 60）")
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"), help="HF 端点，可设 https://hf-mirror.com")
    p.add_argument("--token", help="HF token（默认读 HF_TOKEN 环境变量或 HF 缓存）")
    p.add_argument("--proxy", nargs="?", const="", default=None, help="代理，如 http://127.0.0.1:10808；传空串禁用代理")
    p.add_argument("--insecure", action="store_true", help="关闭 TLS 校验（公司代理拦证书时用）")
    p.add_argument("--verify", action="store_true", help="逐文件校验 sha256（很慢）")
    p.add_argument("--refresh", action="store_true", help="强制重拉文件清单")
    p.add_argument("--list", action="store_true", help="只打印分卷统计后退出")
    p.add_argument("--dry-run", action="store_true", help="只统计计划下载量，不实际下载")
    p.add_argument("--plain", action="store_true", help="关闭 ANSI 多行刷新（老终端）")
    args = p.parse_args()

    REPO = resolve_repo(args.repo)
    REPO_TYPE = args.repo_type
    out = os.path.abspath(args.out or default_out_for(REPO))
    check_out_repo(out, REPO)

    token = find_token(args.token)
    client = HF(args.endpoint, token, args.proxy, args.timeout, args.insecure)

    print(f"[配置] repo     : {REPO}")
    print(f"[配置] endpoint : {args.endpoint}")
    print(f"[配置] 目标目录 : {out}")
    print(f"[配置] token    : {'***' + token[-4:] if token else '未设置（gated 仓库会 401）'}")
    print(f"[配置] 代理     : {args.proxy if args.proxy is not None else '继承环境变量/系统设置'}")
    print(f"[配置] 并发     : {args.jobs}  重试: {args.retries}  校验: {'sha256' if args.verify else 'size'}")

    try:
        files = load_manifest(client, out, args.refresh)
    except AuthError as e:
        sys.exit(f"❌ 无权访问清单: {e}\n   请确认已在数据集页面点过 Agree，且 token 有效。")
    except (URLError, HTTPError, OSError) as e:
        sys.exit(f"❌ 拉取清单失败: {e}\n   网络不通时可试 --endpoint https://hf-mirror.com 或 --proxy http://127.0.0.1:10808")

    if args.include:
        rx = re.compile(args.include)
        files = [f for f in files if rx.search(f["path"])]
        if not files:
            sys.exit(f"❌ --include {args.include!r} 没有匹配到任何文件")
        print(f"[过滤] --include {args.include!r} → {len(files)} 个文件")
    if args.list:
        print_volumes(files)
        return 0

    if args.volumes:
        want = {v.strip().lower() for v in args.volumes}
        files = [f for f in files if volume_of(f["path"]).lower() in want]
        if not files:
            sys.exit(f"❌ --volumes {args.volumes} 没有匹配到任何文件")
    files.sort(key=lambda f: f["path"])
    if args.limit:
        files = files[: args.limit]

    todo_bytes = sum(f["size"] for f in files)

    # 已存在多少（含 .part），用于显示真实剩余量与初始进度
    have = 0
    missing = 0
    for f in files:
        final = os.path.join(out, *f["path"].split("/"))
        part = final + ".part"
        if os.path.exists(final) and (not f["size"] or os.path.getsize(final) == f["size"]):
            have += f["size"]
        else:
            missing += f["size"]
            if os.path.exists(part):
                have += min(os.path.getsize(part), f["size"])

    print(f"[计划] 待处理 {len(files)} 个文件 / {fmt_size(todo_bytes)}；已完成 {fmt_size(have)}，还需 {fmt_size(missing)}")

    free = shutil.disk_usage(nearest_existing(out)).free
    print(f"[空间] 目标盘可用 {fmt_size(free)}")
    if free < missing:
        sys.exit(f"❌ 磁盘空间不足：还需 {fmt_size(missing)}，可用仅 {fmt_size(free)}")

    if args.dry_run:
        print("[dry-run] 不下载，退出。")
        return 0

    if not files:
        print("[完成] 没有待下载文件。")
        return 0

    if not token:
        print("⚠️ 未找到 HF token：gated 仓库需要 token，先设 HF_TOKEN 再跑。")

    # 权限预检：拿第一个待下文件探 1 字节
    first = next(
        (
            f
            for f in files
            if not (
                os.path.exists(os.path.join(out, *f["path"].split("/")))
                and os.path.getsize(os.path.join(out, *f["path"].split("/"))) == f["size"]
            )
        ),
        None,
    )
    if first is not None:
        try:
            client.probe(first["path"])
        except AuthError as e:
            sys.exit(
                f"❌ 无权下载（{e}）\n"
                f"   1) 打开 https://huggingface.co/datasets/{REPO} 点 Agree and access repository\n"
                "   2) 确认 HF_TOKEN 是该账号的 read token（https://huggingface.co/settings/tokens）"
            )
        except HTTPError as e:
            sys.exit(f"❌ 预检失败 HTTP {e.code}: {e.reason}")

    ansi = (not args.plain) and enable_ansi() and sys.stdout.isatty()
    ctx = Ctx(out, client, args.jobs, args.retries, args.verify, todo_bytes, len(files))
    ctx.done_bytes = have
    panel = Panel(1 + args.jobs, ansi)
    stop_flag = {"auth": None}

    def worker(item):
        if ctx.stopping.is_set():
            return
        try:
            download_one(ctx, item)
        except AuthError as e:
            ctx.unregister(item["path"])
            stop_flag["auth"] = str(e)
            ctx.stopping.set()
        except Interrupted:
            ctx.unregister(item["path"])
        except Exception as e:  # noqa: BLE001
            ctx.unregister(item["path"])
            ctx.record_fail(item["path"], f"{type(e).__name__}: {e}")

    pool = ThreadPoolExecutor(max_workers=args.jobs)
    futures = [pool.submit(worker, f) for f in files]
    try:
        while True:
            panel.render(ctx.lines())
            if all(f.done() for f in futures):
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        ctx.stopping.set()
        panel.close()
        print("\n⚠️ 已中断。.part 已保留，重新运行同一命令即可续传。")
        pool.shutdown(wait=False, cancel_futures=True)
        return 130
    panel.render(ctx.lines())
    panel.close()
    pool.shutdown(wait=True)

    if stop_flag["auth"]:
        print(f"\n❌ 下载中鉴权失败: {stop_flag['auth']}")
        print("   请在数据集页面确认已同意条款，并检查 HF_TOKEN。")
        return 2

    print(f"\n[完成] 成功 {ctx.done_files - ctx.skip_files} 个 / 跳过 {ctx.skip_files} 个 / 失败 {len(ctx.failed)} 个")
    print(f"[完成] 累计 {fmt_size(ctx.done_bytes)}，耗时 {fmt_time(time.time() - ctx.t0)}")
    if ctx.failed:
        print("[失败清单]")
        for rel, msg in ctx.failed[:20]:
            print(f"  - {rel}: {msg}")
        if len(ctx.failed) > 20:
            print(f"  ... 另有 {len(ctx.failed) - 20} 个")
        print("  重跑同一条命令即可只补这些文件。")
        return 1
    print("🎉 Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
