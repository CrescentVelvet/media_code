#!/usr/bin/env bash
# 105 号（WSL）：修复 omg 编译环境，使厂商 OMG 工具链自带的 ascendC 内核库（进程内 Python）能初始化。可重复执行。
#
# 背景（同事实测 + 2026-12-22 本机验证）：omg 的 TE 融合库（libai_npucore_tefusion.so）要在进程内 Py_Initialize 做算子代码生成，
# 需要满足四件事，缺一则 TbeInitialize 失败、算子只能用内置库/回退 CPU：
#   1. 必须用 CANN 自带 glibc 2.35 loader 启动 omg（ELF 解释器 /tmp/ld-linux-x86-64-2.35.so.2），不能用系统 loader。
#      官方 set_ascendc_env.sh / omg 包装脚本在"系统 glibc ≥ 2.35"时会改用系统 loader → 给包装脚本打补丁 OMG_FORCE_CANN_LOADER=1。
#   2. ascendC 算子的 Python 实现目录：配置写的是 platform/kirin9050/ops/impl/ascendc，本工具包实际在 opp/.../ops_legacy/ascendc → 软链接。
#   3. libpython：工具包的 Python 代码是 cpython-310，用 conda env `omg` 的 libpython3.10；其依赖 libutil.so.1 必须与 glibc 2.35
#      兼容（取 Ubuntu 22.04 的；系统 2.39 的需要 GLIBC_2.36）。glibc 2.35 目录绝不能进 LD_LIBRARY_PATH（包装脚本/子进程会崩），
#      只通过 RUNPATH 注入到 libpython 副本（放 ddk/tbe/lib64）和 lib-dynload/*.so（patchelf）。
#   4. omg 包装脚本固定 LD_LIBRARY_PATH = master/lib64 : ddk/tbe/lib64 : ddk/ascendcpp/lib64 (+platform/lib64)，
#      TE 融合库要求 python3-config 报告的 lib 目录在其中 → 补丁 OMG_EXTRA_LD_PATH 追加 conda env 的 lib。
# 用法：
#   bash finesplat/105_setup_omg_env.sh            # 需要 CANN Kit 9.2.0 已装在 ~/Ascend/cann-9.2.0，conda env omg（python 3.10 + pip 包 patchelf）
#   bash finesplat/105_setup_omg_env.sh --check    # 只检查
set -o pipefail

CANN_HOME="${CANN_HOME:-$HOME/Ascend/cann-9.2.0}"
OMG_PY_ENV="${OMG_PY_ENV:-$HOME/miniconda3/envs/omg}"
APP_DIR="${B005_APP_DIR:-/mnt/c/code/LoopGS-BA-ondevice-harmonyos}"
CHECK_ONLY="${1:-}"
M="$CANN_HOME/omg/tools/tools_omg/master"
G="$M/x86_64-pc-linux-gnu-6.3.0"
W="$CANN_HOME/omg/tools/tools_omg/omg"        # 包装脚本
REAL_HOME="$HOME"

fail() { echo "❌ ERROR: $*" >&2; exit 1; }
[ -d "$CANN_HOME" ] || fail "CANN_HOME 不存在：$CANN_HOME"
[ -f "$W" ] || fail "omg 包装脚本不存在：$W"
[ -f "$G/glibc_version.txt" ] || fail "CANN glibc 目录不存在：$G"
[ -x "$OMG_PY_ENV/bin/python3" ] || fail "conda env omg 不存在：$OMG_PY_ENV（需要 python 3.10 + pip install patchelf）"

if [ "$CHECK_ONLY" = "--check" ]; then
  echo "🔍 [105] 检查"
  echo "  解释器软链: $(readlink -f /tmp/ld-linux-x86-64-2.35.so.2 2>/dev/null || echo 缺)"
  echo "  包装脚本补丁: FORCE=$(grep -c OMG_FORCE_CANN_LOADER "$W") EXTRA=$(grep -c OMG_EXTRA_LD_PATH "$W")"
  echo "  ascendc 算子目录: $(readlink -f "$CANN_HOME/omg/tools/platform/kirin9050/ops/impl/ascendc" 2>/dev/null || echo 缺)"
  echo "  libpython(glibc RUNPATH): $("${OMG_PY_ENV}/bin/patchelf" --print-rpath "$CANN_HOME/omg/ddk/tbe/lib64/libpython3.10.so.1.0" 2>/dev/null || echo 缺)"
  exit 0
fi

echo "🚀 [105] 修复 omg 编译环境"
echo "  📁 CANN: $CANN_HOME"
echo "  🐍 Python: $OMG_PY_ENV"

# 1) 包装脚本补丁：强制 CANN loader；OMG_EXTRA_LD_PATH 追加 Python lib 目录（只追加到 omg 进程，不追加系统目录）
chmod u+w "$W"
grep -q OMG_FORCE_CANN_LOADER "$W" || sed -i 's|^if \[ \$LDD_EXE_VERSION \\< \$LDD_COM_VERSION \]; then|# OMG_FORCE_CANN_LOADER=1: 强制走 CANN 自带 glibc 2.35 loader（系统 glibc 更新时用系统 loader 会加载不了 CANN 侧 glibc 库）\nif [ "${OMG_FORCE_CANN_LOADER:-0}" = "1" ] \|\| [ $LDD_EXE_VERSION \\< $LDD_COM_VERSION ]; then|' "$W"
grep -q OMG_EXTRA_LD_PATH "$W" || sed -i 's|^    export LD_LIBRARY_PATH=\$SCRIPTPATH/\$HIAI_VERSION/lib64/:\$tbe_lib:\$ascendcpp_lib$|    # OMG_EXTRA_LD_PATH: 追加 Python 的 lib 目录（TE 融合库要求 python3-config 报告的 libpython 目录在 LD_LIBRARY_PATH 里）；不要放系统目录\n    export LD_LIBRARY_PATH=$SCRIPTPATH/$HIAI_VERSION/lib64/:$tbe_lib:$ascendcpp_lib${OMG_EXTRA_LD_PATH:+:$OMG_EXTRA_LD_PATH}|' "$W"
bash -n "$W" || fail "包装脚本补丁后语法错误"
grep -q OMG_FORCE_CANN_LOADER "$W" && grep -q OMG_EXTRA_LD_PATH "$W" || fail "包装脚本补丁未生效（脚本内容与预期不同）"
echo "  ✅ omg 包装脚本已打补丁（FORCE_CANN_LOADER / EXTRA_LD_PATH）"

# 2) CANN loader 的 RUNPATH 目录：master/x86_64-pc-linux-gnu-2.35 → 自带 glibc 目录（包装脚本 CANN 分支的布局）
V="$(cat "$G/glibc_version.txt")"
chmod u+w "$M"
ln -sfn "$G" "$M/x86_64-pc-linux-gnu-${V}"
echo "  ✅ glibc ${V} 目录已就位（RUNPATH）"

# 3) ascendC 算子 Python 实现目录
P="$CANN_HOME/omg/tools/platform/kirin9050"
OPS="$CANN_HOME/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/ascendc"
[ -d "$OPS" ] || fail "找不到 ascendC 算子实现目录：$OPS"
chmod -R u+w "$P/ops" 2>/dev/null
ln -sfn "$OPS" "$P/ops/impl/ascendc"
echo "  ✅ ops/impl/ascendc → opp/.../ops_legacy/ascendc"

# 4) libpython：libutil（Ubuntu 22.04）+ 带 glibc RUNPATH 的 libpython 副本 + lib-dynload RUNPATH
PE="$OMG_PY_ENV/bin/patchelf"
[ -x "$PE" ] || "$OMG_PY_ENV/bin/pip" install -q patchelf -i https://mirrors.aliyun.com/pypi/simple --timeout 120
[ -x "$PE" ] || fail "patchelf 不可用（conda env omg: pip install patchelf）"
if [ ! -f "$OMG_PY_ENV/lib/libutil.so.1" ]; then
  mkdir -p /tmp/libc6_235 && cd /tmp/libc6_235
  f=$(curl -sL --max-time 60 https://mirrors.aliyun.com/ubuntu/pool/main/g/glibc/ | grep -oE 'libc6_2\.35-0ubuntu[0-9.]*_amd64\.deb' | sort -u | tail -1)
  [ -n "$f" ] || fail "取不到 Ubuntu 22.04 libc6 包"
  curl -sL --max-time 300 -o libc6_2.35.deb "https://mirrors.aliyun.com/ubuntu/pool/main/g/glibc/$f"
  dpkg-deb -x libc6_2.35.deb x && cp -L x/lib/x86_64-linux-gnu/libutil.so.1 "$OMG_PY_ENV/lib/"
  cd - >/dev/null
fi
chmod -R u+w "$CANN_HOME/omg/ddk" 2>/dev/null
mkdir -p "$CANN_HOME/omg/ddk/tbe/lib64" "$CANN_HOME/omg/ddk/ascendcpp/bin" "$CANN_HOME/omg/ddk/ascendcpp/lib"
ln -sfn lib "$CANN_HOME/omg/ddk/ascendcpp/lib64"
cp -L "$OMG_PY_ENV/lib/libpython3.10.so.1.0" "$CANN_HOME/omg/ddk/tbe/lib64/"
"$PE" --set-rpath "\$ORIGIN:$G" "$CANN_HOME/omg/ddk/tbe/lib64/libpython3.10.so.1.0"
echo "  ✅ libpython(glibc RUNPATH) → ddk/tbe/lib64；libutil.so.1(2.35) → conda lib"

echo "🎉 Done. 之后编译前 source $APP_DIR/tools/omc_toolchain/omg_env.sh（101 号会自动做）。"
