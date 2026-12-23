#!/usr/bin/env bash
# 69 号：BlendedMVS / BlendedMVS+ / BlendedMVS++ / 高清 / 网格 / 补充包（GitHub Releases，公开，CC BY 4.0）→ H100。
#
# 分卷是 `zip -s` 多卷（.z01…zNN + .zip，每卷 ~2 GB）：下载后用 68b 合并（清多卷标记）再用 python zipfile 解压
# （节点无 unzip/zip）。每套下齐 → 合并 → 解压 → 校验 → 删分卷，按套顺序处理，中断重跑即续传。
#
# 用法（登录节点，建议 ionice -c3 + nohup）：
#   ionice -c3 bash canada_h100/69_blendedmvs_download.sh --sets base plus --jobs 3
#   套名：base(113 场景, 281 MB) | plus(508 场景低清 768×576, 43 卷 ≈ 81.5 GB) | plusplus(42 卷)
#        | hires-0-29 hires-30-59 hires-60-89 hires-90-112(2048×1536) | meshes | supp
#   --list 只打印各套文件数与大小；--keep 保留分卷；--download-only 只下不解压
# H100 实测 GitHub 单流 ~30 MB/s；--jobs 3 对训练无感（ionice 空闲类 + 顺序大文件写）。
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${BVS_ROOT:-/data/sata/00950754/datasets/blendedmvs}"
PARTS="$ROOT/parts"; OUT="$ROOT/data"; LOGD="$ROOT/logs"
mkdir -p "$PARTS" "$OUT" "$LOGD"
JOBS=3; KEEP=0; LIST=0; DLONLY=0; SETS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --sets) shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do SETS+=("$1"); shift; done ;;
    --keep) KEEP=1; shift ;;
    --list) LIST=1; shift ;;
    --download-only) DLONLY=1; shift ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done
[ ${#SETS[@]} -gt 0 ] || SETS=(base plus)
BASE=https://github.com/YoYo000/BlendedMVS/releases/download
log() { echo "[$(date '+%F %T')] $*"; }

# 套名 → (release tag, 文件名列表)。分卷数来自官方 README（hires 四组 46/9/13/12）。
files_of() {
  case "$1" in
    base)      echo "v1.0.0 BASE 0" ;;
    plus)      echo "v1.0.1 BlendedMVS1 42" ;;
    plusplus)  echo "v1.0.2 BlendedMVS2 42" ;;
    hires-0-29)   echo "v1.0.3 dataset_full_res_0-29 46" ;;
    hires-30-59)  echo "v1.0.3 dataset_full_res_30-59 9" ;;
    hires-60-89)  echo "v1.0.3 dataset_full_res_60-89 13" ;;
    hires-90-112) echo "v1.0.3 dataset_full_res_90-112 12" ;;
    meshes)    echo "v1.0.4 dataset_textured_meshes 4" ;;
    supp)      echo "v1.0.4 BlendedMVS_supp 3" ;;
  esac
}

dl_one() {  # $1=url $2=dest
  url="$1"; final="$2"; part="$final.part"
  want=$(curl -sIL --max-time 30 "$url" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
  if [ -f "$final" ] && [ -n "$want" ] && [ "$(stat -c %s "$final")" = "$want" ]; then echo "skip $(basename "$final")"; return 0; fi
  # -f：HTTP 4xx/5xx 直接失败，不把 "Not Found" 页面当文件收下（base 曾下成 9 字节的 0.zip）
  curl -sfL -C - --retry 8 --retry-delay 15 --retry-all-errors -o "$part" "$url" || { echo "FAIL $(basename "$final")"; return 1; }
  [ "$(stat -c %s "$part")" -gt 1024 ] || { echo "FAIL(tiny) $(basename "$final")"; rm -f "$part"; return 1; }
  if [ -n "$want" ] && [ "$(stat -c %s "$part")" != "$want" ]; then echo "FAIL(size) $(basename "$final")"; return 1; fi
  mv -f "$part" "$final" && echo "ok $(basename "$final")"
}
export -f dl_one

total_status=0
for s in "${SETS[@]}"; do
  read -r -a spec <<< "$(files_of "$s")"   # 按空白拆成 tag name nparts
  tag="${spec[0]}"; name="${spec[1]:-}"; nparts="${spec[2]:-0}"
  urls=()
  if [ "${nparts:-0}" = "0" ] || [ "$name" = "BASE" ]; then name=""; urls+=("$BASE/$tag/BlendedMVS.zip")
  # 分卷号固定两位（seq -w 在 nparts<10 时不补零，supp 曾拼成 .z1 而 404）
  else for i in $(seq -f "%02g" 1 "$nparts"); do urls+=("$BASE/$tag/$name.z$i"); done; urls+=("$BASE/$tag/$name.zip"); fi
  [ "$LIST" = "1" ] && { echo "$s: ${#urls[@]} 个文件  tag=$tag name=${name:-BlendedMVS.zip}"; continue; }
  log "== $s：${#urls[@]} 个文件 → $PARTS/$s"
  mkdir -p "$PARTS/$s"
  printf '%s\n' "${urls[@]}" | xargs -P "$JOBS" -I{} bash -c 'dl_one "$1" "$2/$(basename "$1")"' _ {} "$PARTS/$s" > "$LOGD/dl_$s.log" 2>&1
  nf=$(grep -c '^FAIL' "$LOGD/dl_$s.log" || true)
  if [ "$nf" != "0" ]; then log "❌ $s 有 $nf 个文件失败，见 $LOGD/dl_$s.log（重跑本脚本续传）"; total_status=1; continue; fi
  log "✅ $s 下载齐（$(ls "$PARTS/$s" | wc -l) 个）"
  [ "$DLONLY" = "1" ] && continue
  if [ -d "$OUT/$s" ] && [ "$(ls "$OUT/$s" | wc -l)" -gt 0 ]; then log "skip 解压 $s（已存在）"; [ "$KEEP" = "1" ] || rm -rf "$PARTS/$s"; continue; fi
  full="$PARTS/$s/${name:-BlendedMVS}-full.zip"
  log "合并 $s → $(basename "$full")"
  if [ "$nparts" = "0" ]; then cp "$PARTS/$s/BlendedMVS.zip" "$full"; else
    # ⚠️ 通配必须是 .z[0-9][0-9]：.z* 会连 .zip 一起匹配，末卷被拼两次 → 中央目录偏移错位（2026-12-23 实测）
    python3 "$HERE/68b_merge_split_zip.py" --out "$full" $(ls "$PARTS/$s/$name".z[0-9][0-9] "$PARTS/$s/$name.zip" | sort) \
      || { log "❌ $s 合并失败"; total_status=1; continue; }
  fi
  mkdir -p "$OUT/$s"
  UNZIP_BIN="${UNZIP_BIN:-/data/00950754/envs/zipenv/bin/unzip}"
  if [ -x "$UNZIP_BIN" ]; then
    ionice -c2 -n6 "$UNZIP_BIN" -q -o "$full" -d "$OUT/$s" && [ -n "$(ls -A "$OUT/$s")" ] && echo "  unzip ok" || { echo "  unzip FAILED"; false; }
  elif python3 - "$full" "$OUT/$s" <<'PY'
import sys, zipfile
zp, out = sys.argv[1:3]
import os
# 同 68 号：不用 testzip()（目录条目 CRC 误报），逐文件解压时由 zipfile 校验 CRC
n = f = 0; bad = []
with zipfile.ZipFile(zp) as zf:
    for i in zf.infolist():
        if i.is_dir():
            os.makedirs(os.path.join(out, i.filename), exist_ok=True); continue
        try:
            zf.extract(i, out); n += 1
        except Exception as e:
            f += 1; bad.append((i.filename, str(e)[:80]))
print(f"  files ok={n} failed={f}")
for b in bad[:5]: print("   BAD", b)
if f: raise SystemExit(f"{f} 个文件解压/CRC 失败")
PY
  then log "✅ $s 解压完成 → $OUT/$s"; rm -f "$full"; [ "$KEEP" = "1" ] || rm -rf "$PARTS/$s"
  else log "❌ $s 解压失败，分卷与合并文件都保留（不重拼）"; total_status=1; fi
done
log "🎉 69 号结束 status=$total_status：$(ls "$OUT" 2>/dev/null | tr '\n' ' ')"
exit $total_status
