#!/usr/bin/env bash
# _conda.sh —— 共享：让 conda 可用（免去手动 source）
#
# 用法（在脚本里，set 变量之后、要用 conda 之前）：
#   source "$SCRIPT_DIR/_conda.sh"
#   hq_conda_ensure            # 幂等：已在 PATH 就什么都不做
#   hq_conda_activate <env>    # 激活指定 env（需先 ensure）
#
# 为什么需要：
#   conda 装完并不会自动进 PATH，必须 source <prefix>/etc/profile.d/conda.sh。
#   黄区 conda 在 ~/miniconda3（或 /opt/conda 等），每次手动 source 很烦，
#   而各脚本各自实现又容易漏 —— 11/12/13 曾写成
#   `if command -v conda; then source ...; fi`，
#   **没 source 时整块被跳过，等于静默不激活 env**（2026-12-11 查出）。
#   所以统一放这里，且**无条件 source**（已 source 过重复 source 无害）。
#
# 为什么不用 `conda init bash`：
#   它会往 ~/.bashrc 追加内容。在保密机上改用户配置属于「不请自来」，
#   而且只能影响新开的交互 shell，对 `bash xx.sh` 这种非交互调用无效。

# 候选 conda 前缀（按优先级）。HISI_B200_CONDA_HOME 可显式指定。
_hq_conda_candidates() {
    if [ -n "${HISI_B200_CONDA_HOME:-}" ]; then
        printf '%s\n' "$HISI_B200_CONDA_HOME"
    fi
    printf '%s\n' \
        "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniconda" "$HOME/anaconda" \
        /opt/conda /opt/miniconda3 /usr/local/miniconda3 /usr/local/anaconda3
}

# hq_conda_ensure —— 确保 `conda` 命令可用。成功返回 0，失败返回 1。
hq_conda_ensure() {
    # 已在 PATH：仍 source 一次，保证 `conda activate` 这个 shell 函数可用。
    # （非交互 shell 里 conda 往往是可执行文件而非函数，此时 activate 会失败）
    local base=""
    if command -v conda >/dev/null 2>&1; then
        base="$(conda info --base 2>/dev/null)"
        [ -n "$base" ] && [ -f "$base/etc/profile.d/conda.sh" ] && {
            # shellcheck disable=SC1091
            source "$base/etc/profile.d/conda.sh" 2>/dev/null || true
            return 0
        }
        # conda 可执行但拿不到 base（路径拼接异常等）→ 继续按候选找
    fi

    local p
    while IFS= read -r p; do
        [ -n "$p" ] || continue
        [ -f "$p/etc/profile.d/conda.sh" ] || continue
        # shellcheck disable=SC1091
        source "$p/etc/profile.d/conda.sh" 2>/dev/null || true
        command -v conda >/dev/null 2>&1 && return 0
    done <<< "$(_hq_conda_candidates)"

    return 1
}

# hq_conda_activate <env> —— 激活 env。成功 0，失败 1（不 die，由调用方决定）。
hq_conda_activate() {
    local env_name="${1:-}"
    [ -n "$env_name" ] || return 1
    hq_conda_ensure || return 1
    # activate 是 shell 函数，必须在 source 之后调用
    # ⚠️ 原来 `2>/dev/null` 把真实错误吞掉（2026-12-11 峰哥踩到：只看到
    #    "activate 2xplat 失败"，不知道是 env 不存在还是路径问题）。
    #    改为：错误落 stderr 让调用方能看到，但仍返回 1 让上层判失败。
    if ! conda activate "$env_name" 2>&1; then
        echo "  ⚠️  conda activate $env_name 失败" >&2
        return 1
    fi
    return 0
}

# hq_conda_prefix —— 打印 conda 安装根（找不到打印空）。
hq_conda_prefix() {
    hq_conda_ensure >/dev/null 2>&1 || { printf ''; return 1; }
    conda info --base 2>/dev/null
}
