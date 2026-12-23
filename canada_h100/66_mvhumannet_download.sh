#!/usr/bin/env bash
# 66 号：MVHumanNet++（GAP-Lab，多视角人体，16 机位 / 1024² / 每 25 帧采样）→ H100。
#
# 分发：ModelScope 数据集 `GAP-Lab/MVHumanNet_plusplus`，**按账号授权**（匿名访问 API 返回 dataset not found）。
# 前置两件事：
#   ① 在 https://www.modelscope.cn/datasets/GAP-Lab/MVHumanNet_plusplus 提交申请并等待 GAP-Lab 通过
#      （网页上从「申请」变为可下载即已授权）；
#   ② ModelScope 网页 → 头像 → 访问令牌（Access Token），在服务器 shell 里 export：
#        export MODELSCOPE_API_TOKEN=xxxxxxxx        # 只放环境变量，不要写进仓里任何文件
#
# SDK 装在独立小环境 /data/00950754/envs/msenv（modelscope），与训练 env 隔离。
# 数据（2026-12-23 令牌实测清单，与官方 README 的命名不同，以清单为准）：
#   main/main_data.tar.gz.part_000…023   24 卷 ≈ 1.11 TB  RGB 1024² + mask + cameras/cam_xx/camera.npz + smplx
#   depth/absdepth.tar.gz.part_000…009   10 卷 ≈ 0.45 TB  exr 绝对深度
#   normal/normal_unit8.tar.gz.part_000…004  5 卷 ≈ 0.22 TB
#   合计 44 个文件 1.83 TB。每套是「单个 tar.gz 切成的分卷」，按序 cat 后再用 tarfile 解压。
# 用法（登录节点，tmux/nohup，建议 ionice -c3）：
#   bash canada_h100/66_mvhumannet_download.sh --list                 # 看文件清单与总量（需已授权）
#   bash canada_h100/66_mvhumannet_download.sh --sets main --jobs 4
#   bash canada_h100/66_mvhumannet_download.sh --sets main depth normal --jobs 4
#   可选：--extract  下完后按套合并分卷 tar.gz 并解压（python tarfile，节点无 unzip/tar 工具时也可用）
# 断点：ModelScope SDK 自带断点续传（同 --local_dir 重跑即续）；本脚本外层再做重试循环。
# ⚠️ 合并 `*_part*.tar.gz` 必须按 part 序号排序后 cat（官方 README 要求），再 tarfile 解压。
set -uo pipefail
ROOT="${MVH_ROOT:-/data/sata/00950754/datasets/mvhumannet_pp}"
RAW="$ROOT/raw"; OUT="$ROOT/data"; LOGD="$ROOT/logs"
mkdir -p "$RAW" "$OUT" "$LOGD"
MS=/data/00950754/envs/msenv/bin/modelscope
SETS=(); JOBS=4; LIST=0; EXTRACT=0; RETRIES=5
while [ $# -gt 0 ]; do
  case "$1" in
    --sets) shift; while [ $# -gt 0 ] && [[ "$1" != --* ]]; do SETS+=("$1"); shift; done ;;
    --jobs) JOBS="$2"; shift 2 ;;
    --list) LIST=1; shift ;;
    --extract) EXTRACT=1; shift ;;
    --retries) RETRIES="$2"; shift 2 ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
  esac
done
[ ${#SETS[@]} -gt 0 ] || SETS=(main)
log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "❌ $*" >&2; exit 1; }
[ -x "$MS" ] || die "缺 $MS（conda create -p /data/00950754/envs/msenv python=3.11 && pip install modelscope）"
# 令牌优先级：环境变量 > 服务器本地文件（chmod 600，不在仓里）
if [ -z "${MODELSCOPE_API_TOKEN:-}" ] && [ -f "${MVH_TOKEN_FILE:-/data/sata/00950754/.ms_token}" ]; then
  MODELSCOPE_API_TOKEN="$(tr -d '[:space:]' < "${MVH_TOKEN_FILE:-/data/sata/00950754/.ms_token}")"
  export MODELSCOPE_API_TOKEN
fi
[ -n "${MODELSCOPE_API_TOKEN:-}" ] || die "未设置 MODELSCOPE_API_TOKEN（环境变量，或写入 ${MVH_TOKEN_FILE:-/data/sata/00950754/.ms_token} 并 chmod 600）"
REPO=GAP-Lab/MVHumanNet_plusplus

log "HEAD=$(git -C "$(dirname "$0")/.." rev-parse --short HEAD 2>/dev/null || echo unknown)  repo=$REPO  sets=${SETS[*]}"
if [ "$LIST" = "1" ]; then
  # 列清单：HubApi.get_dataset_files（2026-12-23 实测可用）
  /data/00950754/envs/msenv/bin/python - <<'PY' || die "列清单失败：多半是申请尚未通过（未授权）或令牌无效"
import os, sys
repo = "GAP-Lab/MVHumanNet_plusplus"
from modelscope.hub.api import HubApi
api = HubApi()
api.login(os.environ["MODELSCOPE_API_TOKEN"])
files = api.get_dataset_files(repo_id=repo, revision="master", root_path="/")
tot = 0
for f in files:
    sz = f.get("Size") or f.get("size") or 0
    tot += sz
    print(f"{sz/1e9:9.1f} GB  {f.get('Path') or f.get('Name') or f.get('path')}")
print(f"合计 {len(files)} 个文件，{tot/1e9:.1f} GB")
PY
  exit 0
fi

inc=()
for s in "${SETS[@]}"; do
  inc+=(--include "${s}/*")
done
log "下载开始 → $RAW（jobs=$JOBS，include=${SETS[*]}）"
for attempt in $(seq 1 "$RETRIES"); do
  "$MS" download --dataset "$REPO" --local_dir "$RAW" "${inc[@]}" --max-workers "$JOBS" --continue-on-error \
    >> "$LOGD/download_$(date +%Y%m%d).log" 2>&1 && { log "✅ 下载完成"; break; }
  log "⚠️ 第 $attempt/$RETRIES 次下载中断，$((attempt * 30))s 后续传"
  sleep $((attempt * 30))
  [ "$attempt" = "$RETRIES" ] && die "重试耗尽，重跑本脚本续传"
done

if [ "$EXTRACT" = "1" ]; then
  log "合并分卷 tar.gz 并解压 → $OUT"
  python3 - "$RAW" "$OUT" "${SETS[@]}" <<'PY'
import glob, os, sys, tarfile, re
raw, out, sets = sys.argv[1], sys.argv[2], sys.argv[3:]
for s in sets:
    parts = sorted(glob.glob(os.path.join(raw, s, "*.tar.gz.part_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
    dst = os.path.join(out, s)
    if os.path.isdir(dst) and os.listdir(dst):
        print(f"  skip {s}（已解压）"); continue
    if not parts:
        print(f"  ⏳ {s}: 分卷未下齐"); continue
    os.makedirs(dst, exist_ok=True)
    # 分卷 tar.gz 无法流式串联解压：先 cat 成单文件（需要 ≈1× 额外空间），解压后删除
    full = os.path.join(raw, f"{s}.tar.gz")
    with open(full, "wb") as w:
        for p in parts:
            with open(p, "rb") as r:
                while True:
                    b = r.read(64 << 20)
                    if not b: break
                    w.write(b)
    with tarfile.open(full) as tf:
        n = 0
        for m in tf:
            tf.extract(m, dst, filter="data") if hasattr(tarfile, "data_filter") else tf.extract(m, dst)
            n += 1
    os.remove(full)
    print(f"  ✅ {s}: {len(parts)} 卷 → {n} 个条目 → {dst}")
PY
fi
log "🎉 66 号结束：$(ls "$RAW" | wc -l) 个文件在 $RAW，解压产物在 $OUT"
