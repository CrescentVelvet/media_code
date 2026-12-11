#!/usr/bin/env bash
# 05_p_stage.sh —— 把手动下载的资源从 dataset 目录归位到各脚本期望的位置
#
# 背景：黄区 github/vlfeat 时通时断（04_p: GH=ssh-*:NET、VL=NO），
#       所以在黄区电脑（Windows）手动下载后传到服务器一个目录，
#       本脚本负责「识别文件 → 解压/复制到正确落点 → 校验」。
#
# 用法：
#   bash yellow_hisi_b200/05_p_stage.sh
#   # 贴 STAGE 那一行即可
#
# 手动下载的文件（文件名固定，脚本按名字识别）：
#   2Xplat-main.tar.gz  gsplat-main.tar.gz  glm-master.tar.gz
#   imagenet-vgg-verydeep-19.mat  stage1_224res.pt
#
# 默认源目录：~/w00950754/dataset   （可用 HISI_B200_STAGE_SRC 覆盖）
# 目标落点由 10/11 号决定，这里只负责搬运，不改逻辑。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 黄区本机默认路径（已设的变量不覆盖）；必须在 : "${VAR:?}" 校验之前
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
bad()  { echo "  ❌ $*"; }
hr()   { printf '%s\n' "────────────────────────────────────────────────────────────"; }

echo "🚀 [05_p_stage] 手动资源归位  $(date '+%Y-%m-%d %H:%M:%S %Z')"

# ── 源目录 ──
SRC="${HISI_B200_STAGE_SRC:-$HOME/w00950754/dataset}"
# ── 目标根（与 10/11 号一致，不猜：缺了就停）──
: "${HISI_B200_CODE_ROOT:?❌ 请设置 HISI_B200_CODE_ROOT（2Xplat/glm 的父目录）}"
: "${HISI_B200_MODEL_DIR:?❌ 请设置 HISI_B200_MODEL_DIR（权重根）}"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
GLM_SRC="$HISI_B200_CODE_ROOT/glm_src"
GSPLAT_DST="$HISI_B200_CODE_ROOT/_src/gsplat_fork"
CKPT="$HISI_B200_MODEL_DIR/stage1_224res.pt"
MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"

echo "  源目录   : $SRC"
echo "  CODE_ROOT: $HISI_B200_CODE_ROOT"
echo "  MODEL_DIR: $HISI_B200_MODEL_DIR"
hr

if [ ! -d "$SRC" ]; then
  bad "源目录不存在：$SRC"
  echo "     → 用 HISI_B200_STAGE_SRC=/实际目录 覆盖"
  echo "STAGE: FAIL=src_not_found"
  exit 1
fi

echo
echo "## 1. 源目录里有什么"
ls -lh "$SRC" 2>/dev/null | tail -n +2 | awk '{printf "  %10s  %s\n", $5, $NF}' | head -20
hr

# ── 工具：找文件（精确名优先，其次按模式）──
find_file() {
  local exact="$1" pat="$2"
  if [ -f "$SRC/$exact" ]; then printf '%s' "$SRC/$exact"; return 0; fi
  local f
  f=$(find "$SRC" -maxdepth 2 -name "$pat" -type f 2>/dev/null | head -1)
  [ -n "$f" ] && { printf '%s' "$f"; return 0; }
  return 1
}

R=""   # 结果短码

# ═══ A. 2Xplat 仓 ═══
echo
echo "## 2. 2Xplat 官方仓 → $REPO_2X"
if [ -f "$REPO_2X/src/model/model.py" ]; then
  ok "已在位，跳过"
  R="${R}A=skip"
else
  _t=$(find_file "2Xplat-main.tar.gz" "2Xplat*.tar.gz")
  if [ -z "$_t" ]; then
    bad "源目录没有 2Xplat*.tar.gz"
    R="${R}A=MISS"
  else
    echo "  📦 $(basename "$_t") → 解压"
    mkdir -p "$HISI_B200_CODE_ROOT" || { bad "建目录失败"; R="${R}A=FAIL"; }
    # ⚠️ tarball 解压会带一层 <repo>-<branch>/，必须剥掉。
    #    **不硬编码目录名**（可能是 2Xplat-main/，也可能被改过）→ 自动探测顶层目录。
    _top=$(tar tzf "$_t" 2>/dev/null | head -1 | cut -d/ -f1)
    [ -n "$_top" ] || { bad "读不到 tarball 顶层目录"; R="${R}A=FAIL"; }
    echo "     顶层目录: $_top"
    tar xzf "$_t" -C "$HISI_B200_CODE_ROOT" || { bad "解压失败"; R="${R}A=FAIL"; }
    if [ -d "$HISI_B200_CODE_ROOT/$_top" ] && [ "$_top" != "2Xplat" ]; then
      mv "$HISI_B200_CODE_ROOT/$_top" "$REPO_2X" || { bad "mv 失败"; R="${R}A=FAIL"; }
    fi
    # 校验关键文件（与 10 号一致）
    _miss=""
    for _f in src/model/model.py src/commands/train.py src/datasets/dynamic_dataset.py \
              src/utils/training_utils.py src/model/loss.py requirements.txt; do
      [ -f "$REPO_2X/$_f" ] || _miss="${_miss} ${_f##*/}"
    done
    if [ -n "$_miss" ]; then
      bad "缺关键文件:$_miss"
      R="${R}A=INCOMPLETE"
    else
      ok "2Xplat 就位（6 个关键文件齐）"
      R="${R}A=ok"
    fi
  fi
fi

# ═══ B. gsplat fork ═══
echo
echo "## 3. gsplat fork → $GSPLAT_DST"
if [ -f "$GSPLAT_DST/setup.py" ] || [ -f "$GSPLAT_DST/pyproject.toml" ]; then
  ok "已在位，跳过"
  R="${R} B=skip"
else
  _t=$(find_file "gsplat-main.tar.gz" "gsplat*.tar.gz")
  if [ -z "$_t" ]; then
    bad "源目录没有 gsplat*.tar.gz"
    R="${R} B=MISS"
  else
    echo "  📦 $(basename "$_t") → 解压"
    mkdir -p "$HISI_B200_CODE_ROOT/_src" || true
    _top=$(tar tzf "$_t" 2>/dev/null | head -1 | cut -d/ -f1)
    [ -n "$_top" ] || { bad "读不到 tarball 顶层目录"; R="${R} B=FAIL"; }
    echo "     顶层目录: $_top"
    tar xzf "$_t" -C "$HISI_B200_CODE_ROOT/_src" || { bad "解压失败"; R="${R} B=FAIL"; }
    if [ -d "$HISI_B200_CODE_ROOT/_src/$_top" ] && [ "$_top" != "gsplat_fork" ]; then
      mv "$HISI_B200_CODE_ROOT/_src/$_top" "$GSPLAT_DST" || true
    fi
    # 判据：fork 必须带 render_mode / rasterize_mode（12 号同款）
    _fork=$(grep -rl "render_mode\|rasterize_mode" "$GSPLAT_DST/gsplat/" 2>/dev/null | head -1)
    if [ -n "$_fork" ]; then
      ok "gsplat fork 就位（含 render_mode/rasterize_mode）"
      R="${R} B=ok"
    else
      warn "解压了，但没找到 render_mode/rasterize_mode —— 可能不是 QitaoZhao fork"
      R="${R} B=NOTFORK?"
    fi
    echo "     10 号请设：export HISI_B200_GSPLAT_SRC=$GSPLAT_DST"
  fi
fi

# ═══ C. glm 头 ═══
echo
echo "## 4. glm 头 → $GLM_SRC"
if [ -f "$GLM_SRC/glm/glm.hpp" ]; then
  ok "已在位，跳过"
  R="${R} C=skip"
else
  _t=$(find_file "glm-master.tar.gz" "glm*.tar.gz")
  if [ -z "$_t" ]; then
    bad "源目录没有 glm*.tar.gz"
    R="${R} C=MISS"
  else
    echo "  📦 $(basename "$_t") → 解压"
    _top=$(tar tzf "$_t" 2>/dev/null | head -1 | cut -d/ -f1)
    [ -n "$_top" ] || { bad "读不到 tarball 顶层目录"; R="${R} C=FAIL"; }
    echo "     顶层目录: $_top"
    tar xzf "$_t" -C "$HISI_B200_CODE_ROOT" || { bad "解压失败"; R="${R} C=FAIL"; }
    if [ -d "$HISI_B200_CODE_ROOT/$_top" ] && [ "$_top" != "glm_src" ]; then
      mv "$HISI_B200_CODE_ROOT/$_top" "$GLM_SRC" || true
    fi
    if [ -f "$GLM_SRC/glm/glm.hpp" ]; then
      ok "glm 头就位"
      R="${R} C=ok"
    else
      bad "解压后找不到 glm/glm.hpp"
      R="${R} C=INCOMPLETE"
    fi
  fi
fi

# ═══ D. VGG19 感知损失权重 ═══
echo
echo "## 5. VGG19 权重 → $MAT"
# 期望 534904783 字节（实测 Content-Length）
VGG_EXPECT=534904783
if [ -f "$MAT" ] && [ "$(stat -c %s "$MAT" 2>/dev/null || echo 0)" = "$VGG_EXPECT" ]; then
  ok "已在位且大小正确，跳过"
  R="${R} D=skip"
else
  _t=$(find_file "imagenet-vgg-verydeep-19.mat" "*vgg*verydeep*.mat")
  if [ -z "$_t" ]; then
    bad "源目录没有 imagenet-vgg-verydeep-19.mat"
    R="${R} D=MISS"
  else
    _sz=$(stat -c %s "$_t" 2>/dev/null || echo 0)
    echo "  📥 $(basename "$_t")  $_sz 字节（期望 $VGG_EXPECT）"
    if [ "$_sz" != "$VGG_EXPECT" ]; then
      bad "大小不符！传输可能截断 —— 不要用，先重传"
      R="${R} D=BADSIZE"
    else
      mkdir -p "$(dirname "$MAT")" || true
      # ⚠️ 文件名和路径都写死在 loss.py:107，不能改
      cp -f "$_t" "$MAT" || { bad "复制失败"; R="${R} D=FAIL"; }
      # scipy 能读且有 layers 键（能抓出 HTML 错误页）
      if python3 -c "
import sys, scipy.io
d = scipy.io.loadmat('$MAT')
assert 'layers' in d, '缺 layers 键'
" 2>/dev/null || python -c "
import sys, scipy.io
d = scipy.io.loadmat('$MAT')
assert 'layers' in d, '缺 layers 键'
" 2>/dev/null; then
        ok "VGG19 就位且 scipy 校验通过"
        R="${R} D=ok"
      else
        warn "大小对但 scipy 读不出 layers（当前 python 可能没 scipy）—— 12 号会再验"
        R="${R} D=ok?"
      fi
    fi
  fi
fi

# ═══ E. Stage-1 权重 ═══
echo
echo "## 6. FineSplat Stage-1 权重 → $CKPT"
if [ -f "$CKPT" ]; then
  ok "已在位，跳过（不校验完整性，见下）"
  R="${R} E=skip"
else
  _t=$(find_file "stage1_224res.pt" "stage1_224res.pt")
  if [ -z "$_t" ]; then
    bad "源目录没有 stage1_224res.pt"
    R="${R} E=MISS"
  else
    mkdir -p "$HISI_B200_MODEL_DIR" || true
    cp -f "$_t" "$CKPT" || { bad "复制失败"; R="${R} E=FAIL"; }
    _sz=$(stat -c %s "$CKPT" 2>/dev/null || echo 0)
    ok "已复制 $(( _sz / 1048576 )) MB"
    echo "     ⚠️ 本脚本不校验完整性。sha256_partial 只算大小+首尾 16MB，"
    echo "        **查不出中间块损坏**（115K 踩过）→ 建议全量比对："
    echo "        sha256sum $_t ; sha256sum $CKPT"
    R="${R} E=ok"
  fi
fi

echo
hr
echo "🎉 STAGE_DONE"
echo "STAGE: $R"
echo
echo "下一步（路径已由 _paths.sh 提供，不用再写 export）："
echo "  bash yellow_hisi_b200/08_p_env_probe.sh          # 先探已有 env 能否复用"
echo "  bash yellow_hisi_b200/10_setup_env_2xplat.sh    # 复用 env + 补依赖（不重编 gsplat）"
