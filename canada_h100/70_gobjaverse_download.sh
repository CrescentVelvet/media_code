#!/usr/bin/env bash
# 70 号：G-Objaverse 280K 按类别下载（阿里 OSS 公开桶，无需注册）→ H100。
#
# 数据：每物体一个 tar（objaverse_tar/<item>.tar，≈17 MB，含 40 视角 G-buffer：渲染/反照率/mr/法线深度/几何法线 + 相机 json）。
# 类别筛选链：gobjaverse_280k.json（265,232 个 item，如 "148/753974"）
#   → gobjaverse_280k_index_to_objaverse.json（item → objaverse uid）
#   → category_annotation.json（objaverse uid → 10 类标签）
#   三份索引都从 OSS 拉并缓存在 $ROOT/index/。实测 Human-Shape 41,558 个物体中 10,324 个在渲染集里（≈170 GB）。
#
# 速度：迪拜 → 杭州 OSS 对单 IP 限速，16 流实测聚合仅 14 MB/s（并发不涨反降）；全量 6.5 TB 不划算，只按类别下。
# 用法（登录节点，ionice -c3 + nohup）：
#   ionice -c3 bash canada_h100/70_gobjaverse_download.sh --cat Human-Shape --jobs 16
#   --list 只统计；--extract 下完后逐 tar 解压到 data/<item>/；--limit N 冒烟
# 断点：tar 下到 .part 续传，完整 tar 按 tarfile 可打开校验后改名；重跑跳过已完成。
set -uo pipefail
ROOT="${GO_ROOT:-/data/sata/00950754/datasets/gobjaverse}"
IDX="$ROOT/index"; TARS="$ROOT/tars"; DATA="$ROOT/data"; LOGD="$ROOT/logs"
mkdir -p "$IDX" "$TARS" "$DATA" "$LOGD"
CAT="Human-Shape"; JOBS=16; LIMIT=0; LIST=0; EXTRACT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --cat) CAT="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --list) LIST=1; shift ;;
    --extract) EXTRACT=1; shift ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done
log() { echo "[$(date '+%F %T')] $*"; }
OSS=https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d

# ── 索引：三份文件，缺哪份拉哪份 ──
for f in gobjaverse_280k.json gobjaverse_280k_index_to_objaverse.json category_annotation.json; do
  [ -s "$IDX/$f" ] || curl -sL --retry 5 --max-time 600 "$OSS/$f" -o "$IDX/$f" || { echo "❌ 拉 $f 失败"; exit 1; }
done
LISTF="$IDX/items_${CAT//[^A-Za-z]/_}.json"
[ -s "$LISTF" ] || python3 - "$IDX" "$CAT" "$LISTF" <<'PY' || exit 1
import json, re, sys
idx, cat, out = sys.argv[1:4]
items = json.load(open(f"{idx}/gobjaverse_280k.json"))
m = json.load(open(f"{idx}/gobjaverse_280k_index_to_objaverse.json"))
ann = json.load(open(f"{idx}/category_annotation.json"))
hum = {e["object_index"].replace(".glb", "") for e in ann if e["label"] == cat}
uid_re = re.compile(r"[0-9a-f]{32}")
pairs = m.items() if isinstance(m, dict) else enumerate(m)
hit = {}
for k, v in pairs:
    mt = uid_re.search(str(v))
    if mt and mt.group(0) in hum:
        hit[str(k) if isinstance(m, dict) else str(v)] = True
sel = [it for it in items if it in hit]
json.dump(sel, open(out, "w"))
print(f"  {cat}: 标注物体 {len(hum)}，在 280K 渲染集中 {len(sel)} 个 → {out}")
PY
N=$(python3 -c "import json;print(len(json.load(open('$LISTF'))))")
log "类别 $CAT：$N 个物体 tar（≈$((N * 17 / 1000)) GB）→ $TARS"
[ "$LIST" = "1" ] && exit 0

dl_one() {  # $1=item
  it="$1"; final="$TARS/$it.tar"; part="$final.part"
  if [ -f "$final" ]; then echo "skip $it"; return 0; fi
  mkdir -p "$(dirname "$final")"
  curl -sL -C - --retry 8 --retry-delay 15 --retry-all-errors -o "$part" "$OSS/objaverse_tar/$it.tar" || { echo "FAIL $it"; return 1; }
  if python3 -c "import tarfile,sys; tarfile.open(sys.argv[1]).getmembers()" "$part" 2>/dev/null; then
    mv -f "$part" "$final" && echo "ok $it"
  else
    echo "FAIL(tar) $it"; rm -f "$part"; return 1
  fi
}
export -f dl_one; export TARS OSS
log "下载开始 jobs=$JOBS（ionice 空闲类由调用方保证）"
python3 -c "import json; [print(x) for x in json.load(open('$LISTF'))[:$LIMIT if $LIMIT else None]]" \
  | tee "$LOGD/list_$CAT.txt" | xargs -P "$JOBS" -I{} bash -c 'dl_one "$1"' _ {} > "$LOGD/dl_$(date +%Y%m%d_%H%M).log" 2>&1
log "下载结束：tar=$(find "$TARS" -name '*.tar' | wc -l) / $N  part=$(find "$TARS" -name '*.part' | wc -l)  fail=$(grep -ch '^FAIL' "$LOGD"/dl_*.log | awk '{s+=$1} END{print s+0}')"

if [ "$EXTRACT" = "1" ]; then
  log "解压开始 → $DATA（python tarfile，逐 tar）"
  python3 - "$TARS" "$DATA" <<'PY'
import os, sys, tarfile
tars, data = sys.argv[1:3]
n = f = 0
for root, _, files in os.walk(tars):
    for fn in files:
        if not fn.endswith(".tar"):
            continue
        p = os.path.join(root, fn); rel = os.path.relpath(p, tars)[:-4]
        if os.path.isdir(os.path.join(data, rel)):
            continue
        try:
            with tarfile.open(p) as tf:
                tf.extractall(os.path.join(data, rel))
            n += 1
        except Exception as e:
            f += 1; print(f"  FAIL {rel}: {e}", flush=True)
print(f"EXTRACT ok={n} failed={f}")
PY
  log "🎉 解压完成：$(ls "$DATA" 2>/dev/null | wc -l) 个顶层目录"
fi
log "🎉 70 号结束"
