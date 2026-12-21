#!/usr/bin/env bash
# 67 号：Hypersim（Apple ml-hypersim，公开、无需注册、CC BY-SA 3.0）→ 蓝区 H100。
#
# 数据：457 个公开场景 zip（ai_VVV_NNN.zip，1–20 GB 一个，共 ~1.9 TB；论文 461 个，4 个未公开），
#   官方清单内嵌在 apple/ml-hypersim 的 code/python/tools/dataset_download_images.py（每行一个 URL）。
#   apple/ml-hypersim 的 code/python/tools/dataset_download_images.py（每行一个 URL）。
#   官方脚本是顺序 curl、无续传、无并发；本脚本只做三件事：
#     ① 从官方脚本抓 URL 清单（不自己维护列表，避免和官方漂移）
#     ② 并行下载到 $ZIPS：<name>.part + `curl -C -` 续传，下完按 HEAD 的 Content-Length 核大小再改名
#     ③ 解压到 $OUT（节点没有 unzip，用 python zipfile），核对 ai_VVV_NNN/images 存在后删 zip（--keep-zips 保留）
#
# 实测（2026-12-21 H100 登录节点）：Apple CDN 单流 ~23 MB/s，3 流 ~72 MB/s（线性），支持 Range。
#   1.9 TB @ 6–8 流 ≈ 3–5 h；解压另计（HDD 写 bound，~1–2 h）。⚠️ 与 2K 转换同盘，并行会互相拖慢。
#
# 用法（登录节点，tmux/nohup 里跑）：
#   bash canada_h100/67_hypersim_download.sh --list                  # 只看清单与总量
#   bash canada_h100/67_hypersim_download.sh --jobs 6                # 下载 + 解压（全量）
#   bash canada_h100/67_hypersim_download.sh --jobs 6 --limit 3      # 先下 3 个场景试链路
#   bash canada_h100/67_hypersim_download.sh --extract-only          # 只解压已下好的 zip
#   任何中断后重跑同一条命令即续传；已完成的 zip/场景自动跳过。
set -uo pipefail

ROOT="${HS_ROOT:-/data/sata/00950754/datasets/hypersim_raw}"
ZIPS="$ROOT/zips"; OUT="$ROOT/scenes"; LOGD="$ROOT/logs"
URLS="$ROOT/urls.txt"
JOBS=6; LIMIT=0; LIST=0; EXTRACT_ONLY=0; DOWNLOAD_ONLY=0; KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --list) LIST=1; shift ;;
    --extract-only) EXTRACT_ONLY=1; shift ;;
    --download-only) DOWNLOAD_ONLY=1; shift ;;
    --keep-zips) KEEP=1; shift ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$ZIPS" "$OUT" "$LOGD"
log() { echo "[$(date '+%F %T')] $*"; }

# ── ① URL 清单：从官方脚本抓 ──
if [ ! -s "$URLS" ] || [ "$LIST" = "1" ]; then
  curl -sL --max-time 60 "https://raw.githubusercontent.com/apple/ml-hypersim/main/code/python/tools/dataset_download_images.py" \
    | grep -oE 'https://[^"]+\.zip' | sort -u > "$URLS.tmp" || { echo "❌ 抓官方清单失败"; exit 1; }
  [ "$(wc -l < "$URLS.tmp")" -ge 400 ] || { echo "❌ 清单只有 $(wc -l < "$URLS.tmp") 行，异常"; exit 1; }
  mv "$URLS.tmp" "$URLS"
fi
N=$(wc -l < "$URLS")
log "清单 $N 个场景 zip（官方公开 457）"
[ "$LIMIT" -gt 0 ] && { head -n "$LIMIT" "$URLS" > "$URLS.limited"; URLLIST="$URLS.limited"; } || URLLIST="$URLS"
if [ "$LIST" = "1" ]; then
  awk '{print "  " $0}' "$URLLIST" | head -5; echo "  …"; exit 0
fi

# ── ② 并行下载（续传 + 大小核对 + 原子改名）──
dl_one() {
  url="$1"; name="$(basename "$url")"; final="$ZIPS/$name"; part="$final.part"
  want=$(curl -sIL --max-time 30 "$url" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
  if [ -f "$final" ] && [ -n "$want" ] && [ "$(stat -c %s "$final")" = "$want" ]; then echo "skip $name"; return 0; fi
  if [ -f "$final" ] && [ -z "$want" ]; then echo "skip(unverified) $name"; return 0; fi
  curl -sL -C - --retry 8 --retry-delay 15 --retry-all-errors --max-time 7200 -o "$part" "$url" || { echo "FAIL $name"; return 1; }
  if [ -n "$want" ] && [ "$(stat -c %s "$part")" != "$want" ]; then echo "FAIL(size) $name"; return 1; fi
  mv -f "$part" "$final" && echo "ok $name"
}
export -f dl_one; export ZIPS
if [ "$EXTRACT_ONLY" != "1" ]; then
  log "下载开始 jobs=$JOBS → $ZIPS"
  cat "$URLLIST" | xargs -P "$JOBS" -I{} bash -c 'dl_one "$@"' _ {} > "$LOGD/download_$(date +%Y%m%d_%H%M).log" 2>&1
  log "下载结束：zip=$(ls "$ZIPS"/*.zip 2>/dev/null | wc -l) part=$(ls "$ZIPS"/*.part 2>/dev/null | wc -l)  $(grep -c '^FAIL' "$LOGD"/download_*.log | awk -F: '{s+=$2} END{print "fail="s+0}')"
fi
[ "$DOWNLOAD_ONLY" = "1" ] && exit 0

# ── ③ 解压（python zipfile；核对目录；删 zip）──
log "解压开始 → $OUT"
python3 - "$ZIPS" "$OUT" "$KEEP" <<'PY'
import os, sys, zipfile, time
zips, out, keep = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
done = skipped = failed = 0
for name in sorted(os.listdir(zips)):
    if not name.endswith(".zip"):
        continue
    scene = name[:-4]
    if os.path.isdir(os.path.join(out, scene, "images")):
        skipped += 1
        if not keep:
            os.remove(os.path.join(zips, name))
        continue
    t0 = time.time()
    try:
        with zipfile.ZipFile(os.path.join(zips, name)) as zf:
            zf.extractall(out)
        if not os.path.isdir(os.path.join(out, scene, "images")):
            raise RuntimeError("解压后缺 images/")
        if not keep:
            os.remove(os.path.join(zips, name))
        done += 1
        print(f"  ok {scene} {time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        failed += 1
        print(f"  FAIL {scene}: {type(e).__name__}: {e}", flush=True)
print(f"EXTRACT done={done} skipped={skipped} failed={failed}")
sys.exit(1 if failed else 0)
PY
log "🎉 67 号完成：scenes=$(ls -d "$OUT"/ai_* 2>/dev/null | wc -l) / 457  zips_left=$(ls "$ZIPS"/*.zip 2>/dev/null | wc -l)"
echo "下一步：finesplat/84_inspect_hypersim.py --root $OUT 做七项验收，再用 81 号转 E6 格式"
