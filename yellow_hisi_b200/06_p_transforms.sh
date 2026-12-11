#!/usr/bin/env bash
# 06_p_transforms.sh —— 黄区 B200：判定 DL3DV 目录的 `transforms.json` 口径
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，**只贴回最后一行 `TFM:`**。
#    详细日志在 /tmp/hisi_b200_tfm.log，需要时单取。
#
# ════════════════════════════════════════════════════════════════
# 为什么必须先判口径（不判就转 = 静默错）
# ════════════════════════════════════════════════════════════════
#   `finesplat/23c_prepare_dl3dv_dir.py` 的换基公式是
#       w2c = inv(A4 @ transform_matrix @ C_FLIP)
#   其中 A4 / C_FLIP 是**硬编码常量**（`23_prepare_dl3dv.py:73-76`），
#   只在 480P 官方 fixture 上逐位对拍过。但 DL3DV 目录有**至少三种布局**，
#   不同布局下 `transform_matrix` 的坐标系约定可能不同：
#
#     ① nerfstudio 原生（公开 loader 这么读）：
#        OpenGL c2w（相机看 -Z），`c2w @ diag(1,-1,-1,1)` 转 OpenCV
#     ② 已预处理成 OpenCV（部分二次处理过的数据集）
#     ③ 顶层带 `applied_transform`（23 号假设 A4 = [[0,1,0],[1,0,0],[0,0,-1]]）
#
#   ⚠️ 写错**不会报错**：23 号 docstring 第 4 条已记过——C 漏掉会让每个相机
#      朝向反 180°（前景 z 全负）→ 图像模糊/重影，**但不抛异常**。
#   所以必须先判清口径，再决定 23c 要不要改参数（当前 23c **没有**参数可改，
#   若判出非预期口径，需要先改 23 号/23c 的换基，而不是硬转）。
#
# ════════════════════════════════════════════════════════════════
# 判据（三个独立证据，互相印证）
# ════════════════════════════════════════════════════════════════
#   A. `applied_transform` 键是否存在、是否等于 [[0,1,0],[1,0,0],[0,0,-1]]
#   B. 相机朝向：把 `transform_matrix` 当 OpenGL c2w 时，相机 -Z 轴应指向
#      场景中心（`forward = -R[:,2]`）；若当 OpenCV（+Z 朝前）才对，说明是 ②
#   C. 位姿自洽：相邻帧平移量应远小于场景跨度（连续帧轨迹），且
#      `transform_matrix` 的旋转部分必须是正交阵（det=+1，无反射）
#
#   ⚠️ B 的判据要小心：单场景无法区分「OpenGL 约定」与「OpenCV 约定」——
#     两者只差一个 diag(1,-1,-1)，**从单个矩阵本身看不出来**。
#     所以本脚本用「与 23 号假设的 A4/C_FLIP 组合是否给出合理轨迹」做联合判定：
#     枚举 4 种组合，看哪种给出**相机朝向场景内部**（z>0 侧）且轨迹连续。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/06_p_transforms.sh
#   # 贴 TFM: 那一行
#
#   可选：
#     HISI_B200_DL3DV_ROOT   数据根（默认从 _paths.sh 推；也可直接给场景目录）
#     TFM_SCENES             抽几个场景（默认 2）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
LOG="${PROBE_LOG:-/tmp/hisi_b200_tfm.log}"
: > "$LOG" 2>/dev/null || LOG="/dev/null"
log() { printf '%s\n' "$*" >> "$LOG" 2>/dev/null; }

# ⚠️ 黄区实测两个坑（2026-12-11 峰哥连踩）：
#    ① **只有 python3，没有 python**（rc=127 command not found）
#    ② **系统 python3 缺 numpy**（FAIL=no_numpy）
#    06 号是纯探针（判定主体只做矩阵运算，不需要 torch），跑在裸系统环境，
#    所以这里按「**能 import numpy 就算可用**」挑解释器：
#      候选顺序 = 显式指定 → conda env 里的 python → 系统 python3 → 系统 python
#    conda env（finesplat/base 等）通常自带 numpy，优先用它；
#    10~15 号会先 activate env，不受这里影响。
PY_BIN=""
_hq_try_py() {
  [ -n "${1:-}" ] || return 1
  [ -x "$1" ] || command -v "$1" >/dev/null 2>&1 || return 1
  # 必须能 import numpy 才算合格
  "$1" -c "import numpy" >/dev/null 2>&1 || return 1
  PY_BIN="$1"
  return 0
}

# 1) 显式指定优先
_hq_try_py "${HISI_B200_PYTHON:-}" && log "解释器: 显式 HISI_B200_PYTHON=$PY_BIN"

# 2) conda env 里的 python（base + 常见 env 名），不 activate，**直接调它的 python**
if [ -z "$PY_BIN" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/_conda.sh" 2>/dev/null || true
  _base=""
  if command -v hq_conda_prefix >/dev/null 2>&1; then
    hq_conda_ensure >/dev/null 2>&1 && _base="$(hq_conda_prefix 2>/dev/null)"
  fi
  if [ -n "$_base" ]; then
    # finesplat 优先（已确认存在，且 torch 依赖 numpy → 必有 numpy）；
    # 再退 base。**每个 env 只试自己的路径**，避免标注错乱。
    for _cand in "$_base/envs/finesplat/bin/python" "$_base/bin/python"; do
      if _hq_try_py "$_cand"; then
        log "解释器: conda → $PY_BIN"
        break
      fi
    done
  fi
  unset _base _cand
fi

# 3) 系统 python3 / python（可能缺 numpy）
if [ -z "$PY_BIN" ]; then
  for _c in python3 python; do
    _hq_try_py "$_c" && { log "解释器: 系统 $_c"; break; }
  done
  unset _c
fi

if [ -z "$PY_BIN" ]; then
  # 区分「没有解释器」与「有但缺 numpy」，别再混成一句
  _any=""
  for _c in python3 python; do command -v "$_c" >/dev/null 2>&1 && { _any="$_c"; break; }; done
  if [ -n "$_any" ]; then
    echo "TFM: FAIL=no_numpy  （$_any 缺 numpy，且 conda env 里也没找到带 numpy 的 python）"
    echo "     → 设 HISI_B200_PYTHON=/带numpy的python 再跑，或 pip install numpy"
    log "所有候选都缺 numpy"
  else
    echo "TFM: FAIL=no_python  （系统既无 python3 也无 python）"
    log "找不到任何 python"
  fi
  exit 0
fi
log "解释器: $PY_BIN ($("$PY_BIN" -V 2>&1))  numpy=$("$PY_BIN" -c 'import numpy;print(numpy.__version__)' 2>/dev/null)"
log "=== transforms 口径探测 $(date '+%F %T %Z') ==="

hr() { printf '%s\n' "────────────────────────────────────────────────────────────"; }

# ── 数据根：优先显式给，否则按 _paths.sh 的布局猜几个候选 ──
ROOT="${HISI_B200_DL3DV_ROOT:-}"
if [ -z "$ROOT" ]; then
    for _c in \
        "${HISI_B200_DATA_ROOT:-}" \
        "$HISI_B200_CODE_ROOT/../DL3DV/DL3DV-10K" \
        "$HOME/w00950754/DL3DV/DL3DV-10K" \
        "/srv/kirin_descartes_software/home/y00882697/DL3DV/DL3DV-10K" ; do
        [ -n "$_c" ] && [ -d "$_c" ] && { ROOT="$_c"; break; }
    done
fi
if [ -z "$ROOT" ] || [ ! -d "$ROOT" ]; then
    echo "TFM: FAIL=no_data_root  （设 HISI_B200_DL3DV_ROOT=/实际数据根 再跑）"
    log "候选目录都不存在"
    exit 0
fi
log "ROOT=$ROOT"

# ── 找场景：含 transforms.json 的目录，最多下探 4 层 ──
# ⚠️ `_n` 必须用 `grep -c .` 的输出，且**不能再 `|| echo 0`**：
#   grep -c 在无匹配时打印 "0" 并返回 1，`|| echo 0` 会让 `_n` 变成 "0\n0"（两行），
#   后续 `[ "$_n" -eq 0 ]` 直接报 "integer expected"（2026-12-11 自测踩到）。
SCENES=$(find "$ROOT" -maxdepth 4 -name transforms.json -printf '%h\n' 2>/dev/null | head -20)
_n=$(printf '%s\n' "$SCENES" | grep -c . || true)
[ -z "$_n" ] && _n=0
log "找到 $_n 个含 transforms.json 的目录"
if [ "$_n" -eq 0 ]; then
    echo "TFM: FAIL=no_transforms  ROOT=$ROOT"
    exit 0
fi

NS="${TFM_SCENES:-2}"
PICK=$(printf '%s\n' "$SCENES" | head -"$NS")
log "抽样 $NS 个:"
printf '%s\n' "$PICK" | sed 's/^/  /' >> "$LOG"

# ── 判定主体（纯 stdlib + numpy，不依赖 torch）──
"$PY_BIN" - "$ROOT" "$NS" >> "$LOG" 2>&1 <<'PY'
import json, os, sys
import numpy as np

root, ns = sys.argv[1], int(sys.argv[2])
scenes = []
for dirpath, dirnames, filenames in os.walk(root):
    if dirpath.count(os.sep) - root.count(os.sep) >= 4:
        dirnames[:] = []
    if "transforms.json" in filenames:
        scenes.append(dirpath)
        dirnames[:] = []
    if len(scenes) >= ns:
        break
print(f"### 抽样 {len(scenes)} 个场景")

C_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])
APPLIED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float64)
A4 = np.eye(4); A4[:3, :3] = APPLIED

verdicts = []
for sd in scenes:
    sid = os.path.basename(sd.rstrip(os.sep))
    tj = os.path.join(sd, "transforms.json")
    try:
        with open(tj, encoding="utf-8") as f:
            t = json.load(f)
    except Exception as e:
        print(f"\n[{sid}] ❌ 读不了 transforms.json: {type(e).__name__}: {e}")
        verdicts.append(("unreadable", sid, str(e)[:60]))
        continue

    print(f"\n[{sid}]")
    keys = sorted(k for k in t if not k.startswith("__"))
    print(f"  顶层键: {keys}")
    for k in ("w", "h", "fl_x", "fl_y", "cx", "cy", "camera_model",
              "k1", "k2", "p1", "p2", "applied_transform", "scene_name"):
        if k in t:
            v = t[k]
            vs = json.dumps(v) if isinstance(v, (list, dict)) else repr(v)
            print(f"    {k} = {vs[:100]}")

    frames = t.get("frames")
    if not isinstance(frames, list) or not frames:
        print("  ❌ 没有 frames 列表")
        verdicts.append(("no_frames", sid, ""))
        continue
    print(f"  frames: {len(frames)} 个")
    f0 = frames[0]
    print(f"  frame[0] 键: {sorted(f0.keys()) if isinstance(f0, dict) else type(f0).__name__}")
    for kk, vv in (f0.items() if isinstance(f0, dict) else []):
        s = json.dumps(vv) if isinstance(vv, (list, dict)) else repr(vv)
        print(f"      {kk} = {s[:120]}")

    # ── 证据 A：applied_transform ──
    at = t.get("applied_transform")
    if at is None:
        a_txt = "absent"
        a_match = False
    else:
        at_arr = np.array(at, dtype=np.float64)
        a_match = at_arr.shape == (3, 3) and np.allclose(at_arr, APPLIED, atol=1e-6)
        a_txt = f"present match23={a_match} shape={at_arr.shape}"
    print(f"  A. applied_transform: {a_txt}")

    # ── 证据 C1：旋转正交性 ──
    try:
        Ts = np.stack([np.array(fr["transform_matrix"], dtype=np.float64) for fr in frames])
    except Exception as e:
        print(f"  ❌ 拿不到 transform_matrix: {e}")
        verdicts.append(("no_matrix", sid, str(e)[:60]))
        continue
    if Ts.shape[1:] != (4, 4):
        print(f"  ❌ transform_matrix 形状 {Ts.shape} 不是 (N,4,4)")
        verdicts.append(("bad_shape", sid, str(Ts.shape)))
        continue

    R = Ts[:, :3, :3]
    dets = np.linalg.det(R)
    orth = np.max([np.abs(R[i] @ R[i].T - np.eye(3)).max() for i in range(min(len(R), 5))])
    print(f"  C1. det 范围 [{dets.min():.6f}, {dets.max():.6f}]  "
          f"正交残差 max={orth:.2e}")
    refl = bool(np.any(dets < 0))
    nonunit = bool(np.any(np.abs(np.abs(dets) - 1) > 1e-4))
    if refl:
        print("  ⚠️ det<0：含反射（手性破缺）—— 23 号的 C_FLIP 可能已包含该翻转")

    # ── 证据 B：四种换基组合，看哪种给出「相机朝向场景内部」──
    # 判据：把 w2c 算出来后，相机光轴（OpenCV +Z）应与「指向场景中心」同向。
    #
    # ⚠️🔴 **场景中心必须在「该组合自己的世界系」里算**（2026-12-11 实测踩坑）：
    #   A4 是世界侧左乘，会把相机位置一起换基。早期版本用**未换基**的
    #   `Ts[:, :3, 3]` 当 centers，于是对 A4@T@C 这个**正确**组合算出
    #   score = -0.4975，而对 T@C 算出 +0.9950 → 判成 DIFF（假阳性）。
    #   同一批合成数据用修正算法：四个组合里只有 A4@T@C 与 T@C 得 +0.9950，
    #   而 A4@T / T 得 -0.9950 —— 这才是「相机确实朝内」的正确表现。
    #
    #   为什么修正后 A4@T@C 与 T@C 都会得高分：两者只差一个世界侧正交变换
    #   A4（行列式 -1 的置换 + 反射），而「朝向场景中心」这个判据对**世界系
    #   的正交变换不变**。所以本判据只能区分 {A4@T@C, T@C} 与 {A4@T, T} 两组，
    #   **无法区分组内**—— 组内要靠 `applied_transform` 是否存在来定（见下）。
    centers_raw = Ts[:, :3, 3]
    print(f"  B. 相机位置跨度(transforms 原值): "
          f"{np.ptp(centers_raw, axis=0).round(3).tolist()}")

    # ── 先判拍摄方式：轨迹共线性（PCA 第一主成分方差占比）──
    # 为什么需要：**前进式拍摄**（DL3DV 大量场景是手持/无人机前进）相机位置近似共线，
    # 场景中心落在轨迹上 → 前半段 to_center 朝前、后半段朝后 → 「朝向场景中心」
    # 打分被平均抵消 ≈ 0，四种组合全落模糊区。
    # 这正是 EXPERIMENTS.md 记的「dot(cam_+z, 相机→质心) 在前进式拍摄趋近 0，
    # 200 场景批量 57/200 落灰区」。
    #
    # 合成数据实测：严格共线 1.0000 / 加抖动 0.9995 / 环绕圆弧 0.5000。
    # 阈值 0.95。
    _cc = centers_raw - centers_raw.mean(axis=0)
    try:
        _sv = np.linalg.svd(_cc, compute_uv=False)
        collin = float(_sv[0] ** 2 / max((_sv ** 2).sum(), 1e-12))
    except Exception:
        collin = float("nan")
    forward_shot = bool(collin > 0.95)
    print(f"  轨迹共线性(PCA 第一主成分方差占比) = {collin:.4f}"
          f"  → {'**前进式拍摄**' if forward_shot else '环绕/一般拍摄'}")
    if forward_shot:
        print("    前进式：改用「朝向 · 全局位移方向」判据（不用场景中心）")

    combos = {
        "A4@T@C  (23号当前)": lambda T: A4 @ T @ C_FLIP,
        "T@C     (仅相机翻转)": lambda T: T @ C_FLIP,
        "A4@T    (仅世界换基)": lambda T: A4 @ T,
        "T       (不换基)": lambda T: T,
    }
    results = []
    _crit = "朝向·全局位移" if forward_shot else "朝向·to_center"
    print(f"  组合扫描（判据 = {_crit}，>0 = 相机朝向合理）：")
    for name, fn in combos.items():
        try:
            W = np.stack([np.linalg.inv(fn(Ts[i])) for i in range(len(Ts))])
        except np.linalg.LinAlgError:
            print(f"    {name}: 奇异矩阵，跳过")
            continue
        w2c = W[:, :3, :3]
        # OpenCV 约定：w2c 的第 3 行（+Z 轴在世界系的方向）= 相机朝向
        fwd_world = w2c[:, 2, :3]                      # (N,3) ← 必须切到 3 列
        # ⚠️ `w2c[:, 2, :]` 是 4 列（含平移分量），与 3 维向量相乘会广播失败
        #    （2026-12-11 自测踩到 shapes (12,4) vs (12,3)）。
        fwd_n = fwd_world / np.maximum(
            np.linalg.norm(fwd_world, axis=1, keepdims=True), 1e-9)
        # 🔴 centers 必须用**该组合换基后**的相机位置（A4 是世界侧左乘会一起换基）
        centers = np.stack([fn(Ts[i])[:3, 3] for i in range(len(Ts))])

        if forward_shot:
            # 前进式：用首尾位移方向（全局，不逐帧 —— 逐帧在环绕时会变号）
            disp = centers[-1] - centers[0]
            dn = float(np.linalg.norm(disp))
            if dn < 1e-9:
                print(f"    {name:24s} 首尾位移为 0，跳过")
                continue
            ref = disp / dn
            score = float((fwd_n @ ref).mean())
        else:
            scene_c = centers.mean(axis=0)
            to_c = scene_c - centers
            to_c = to_c / np.maximum(np.linalg.norm(to_c, axis=1, keepdims=True), 1e-9)
            score = float((fwd_n * to_c).sum(axis=1).mean())

        # 轨迹连续性：相邻帧平移量的相对大小
        tr = np.linalg.norm(np.diff(W[:, :3, 3], axis=0), axis=1)
        cont = float(np.median(tr)) if len(tr) else 0.0
        print(f"    {name:24s} score={score:+.4f}  相邻帧平移中位={cont:.4f}")
        results.append((name, score, cont))

    # ── 判定：按 score 分组 → 判「是否已转 OpenCV」→ 再靠 applied_transform 定世界侧 ──
    # 「朝内」组 = score 明显为正（> 0.5）且接近 1 的那些组合。
    inward = [(n, s) for n, s, _ in results if s > 0.5]
    outward = [(n, s) for n, s, _ in results if s < -0.5]
    ambiguous = [(n, s) for n, s, _ in results if -0.5 <= s <= 0.5]
    print(f"  → 朝内组(>0.5): {[n.split()[0] for n, _ in inward]}")
    print(f"    朝外组(<-0.5): {[n.split()[0] for n, _ in outward]}")
    if ambiguous:
        print(f"    ⚠️ 模糊(-0.5~0.5): {[(n.split()[0], round(s,3)) for n, s in ambiguous]}"
              f" —— 场景中心近似失效（可能是直线轨迹或近零基线）")

    if not inward:
        # 走到这里说明两个判据都失效（前进了新判据后仍无组合得分 > 0.5）。
        # 常见原因：轨迹退化（首尾位移≈0 且位置共线）、帧数太少、或近零基线场景。
        print(f"  ❌ 判据失效（轨迹共线性 {collin:.4f}，拍摄方式 "
              f"{'前进式' if forward_shot else '环绕/一般'}）—— 需人工看日志")
        print("     → 本探针无法判「是否已转 OpenCV」，须逐位对拍：")
        print("       python finesplat/24_audit_dl3dv_pose.py")
        print("       ⚠️ 24 号只吃 zip；黄区是解压目录，需先打包或改它（见 README §6.7）")
        verdicts.append(("ambiguous", sid,
                         f"collin={collin:.3f} forward={forward_shot} at={a_txt} "
                         f"det={'refl' if refl else 'ok'}"))
    else:
        inward_names = {n.split()[0] for n, _ in inward}

        # ① 相机侧是否需要 C_FLIP（**这才是峰哥真正要问的**）：
        #    C_FLIP 就是 OpenGL→OpenCV 翻面。朝内组里含 C 变体 ⇒ 原生 OpenGL c2w；
        #    不含 ⇒ 数据已经转成 OpenCV，再乘 C 会把相机翻反 180°。
        #    合成数据实测（2026-12-11）：
        #      原生 OpenGL → 朝内组 {A4@T@C, T@C}，需要 C
        #      已转 OpenCV → 朝内组 {A4@T, T}，不需要 C
        need_c = bool(inward_names & {"A4@T@C", "T@C"})
        if need_c:
            conv_txt = "RAW_OPENGL（原生 OpenGL c2w，**需要** C_FLIP 翻面）"
        else:
            conv_txt = "ALREADY_OPENCV（已转 OpenCV，**不能再乘 C**）"
        print(f"  ① 相机侧：{conv_txt}")

        # ② 世界侧是否需要 A4：靠 applied_transform 存在且等于 A4 判定
        #    （A4 会被官方 _normalize_poses_to_input_frame 完全吸收，写错不报错也不影响渲染，
        #     但 23 号与官方逐位对拍过，保持一致更好）
        need_a4 = a_match
        print(f"  ② 世界侧：applied_transform {'存在且等于 A4 ⇒ 用 A4' if need_a4 else '缺失 ⇒ 不用 A4'}")

        # ③ 组合出最终换基
        if need_c and need_a4:
            chosen = "A4@T@C"
        elif need_c and not need_a4:
            chosen = "T@C"
        elif (not need_c) and need_a4:
            chosen = "A4@T"
        else:
            chosen = "T"

        if chosen not in inward_names:
            print(f"  ⚠️ 推出的换基 {chosen} 不在朝内组 {sorted(inward_names)} —— 判据自相矛盾")
            verdicts.append(("mismatch", sid,
                             f"chosen={chosen} not in inward={sorted(inward_names)} at={a_txt}"))
        else:
            best_s = next(s for n, s, _ in results if n.split()[0] == chosen)
            match23 = (chosen == "A4@T@C")
            print(f"  → 判定换基 = {chosen}（score={best_s:+.4f}）")

            # ── 关键分级：A4 缺失**无害**，C 缺失才致命 ──
            #   依据（两条独立证据）：
            #   ① EXPERIMENTS.md 2026-12-03 P3（蓝区实测）：漏 A4 → 旋转差 **0.0000°**；
            #      漏 C → **180.0000°**，45/45 前景点 z 变负。
            #   ② 复刻 2Xplat `dataset_utils._normalize_poses_to_input_frame` +
            #      `_build_avg_camera_frame` 的吸收性实测（2026-12-11）：对同一批位姿
            #      左乘 A4 后再归一化，旋转最大差 **1.110e-16**、平移比值恒为 1.000000
            #      ⇒ **A4 被官方归一化完全吸收**（世界系整个重定到平均相机系）。
            #
            #   所以三种情形要分开报，不能一律 DIFF：
            #     need_c=False                    → 致命（相机全反）
            #     need_c=True 且 need_a4=False    → **无害**（A4 被吸收），只需记录
            #     need_c=True 且 need_a4=True     → 完全一致
            if not need_c:
                kind = "DIFF"
                sev = "🔴 致命"
                msg = ("数据**已是 OpenCV** —— 23c 会多乘一次 C_FLIP，"
                       "把每个相机绕 x 轴翻 180°（前景 z 全负 → 模糊/重影，**但不报错**）")
            elif not need_a4:
                kind = "a4_absorbed"
                sev = "🟢 无害"
                msg = ("原生 OpenGL 但 applied_transform **不等于 A4**（或缺失）。"
                       "23c 的 A4 换基会被官方 `_normalize_poses_to_input_frame` "
                       "**完全吸收**（实测旋转差 1.1e-16），**不影响渲染**。\n"
                       "     与官方 480P fixture 不再逐位一致，但 23c **可以直接用**。")
            else:
                kind = "match23"
                sev = "🟢 完全一致"
                msg = "原生 OpenGL + applied_transform 等于 A4（与蓝区 H100 对拍口径相同）"

            print(f"  判定级别: {sev}  (kind={kind})")
            print(f"  {msg}")
            verdicts.append((
                kind,
                sid,
                f"chosen={chosen} score={best_s:+.3f} need_c={need_c} need_a4={need_a4} "
                f"at={a_txt} inward={sorted(inward_names)} det={'refl' if refl else 'ok'}",
            ))
            if kind == "DIFF":
                print("  🔴 **不要用 23c 转换** —— 须先改换基公式（去掉 C_FLIP），不是调参")
            elif kind == "a4_absorbed":
                print("     → 可直接跑 07_p_convert_dl3dv.sh（设 HISI_B200_CONV=RAW_OPENGL）")
                print("     → 但要在报告里记一句：applied_transform 与 23 号假设不同，A4 换基被归一化吸收")
            elif outward:
                print(f"     同时确认 {sorted(n.split()[0] for n, _ in outward)} "
                      f"会把相机朝外（错解，已排除）")

    # ── 内参 / 分辨率口径 ──
    tw, th = t.get("w"), t.get("h")
    for idir in ("images_4", "images_8", "images", "images_2"):
        d = os.path.join(sd, idir)
        if not os.path.isdir(d):
            continue
        names = sorted(n for n in os.listdir(d) if n.lower().endswith((".png", ".jpg", ".jpeg")))
        if not names:
            continue
        try:
            from PIL import Image
            with Image.open(os.path.join(d, names[0])) as im:
                rw, rh = im.size
        except Exception as e:
            print(f"  ⚠️ 读不了 {idir}/{names[0]}: {e}")
            continue
        ratio = (tw / rw) if (tw and rw) else None
        print(f"  {idir}: {len(names)} 张，实测 {rw}×{rh}；transforms w/h={tw}/{th}"
              f"  → scale={ratio:.4f}" if ratio else f"  {idir}: {len(names)} 张 {rw}×{rh}")
        if ratio:
            is_int = abs(ratio - round(ratio)) < 1e-6
            print(f"      scale {'是整数 ✅' if is_int else '非整数 ⚠️'}"
                  f"（23c 的 --scale 必须显式给这个值）")
        break
    else:
        print(f"  ⚠️ 没找到 images_4/images_8/images/images_2；该场景下有: "
              f"{[x for x in sorted(os.listdir(sd)) if os.path.isdir(os.path.join(sd, x))][:8]}")

    # ── 其它文件（判断是否已预处理过）──
    extra = [f for f in sorted(os.listdir(sd))
             if f.endswith(".json") and f != "transforms.json"]
    if extra:
        print(f"  其它 json: {extra[:6]}")
        for ef in extra[:3]:
            try:
                with open(os.path.join(sd, ef), encoding="utf-8") as f:
                    ej = json.load(f)
                if isinstance(ej, dict):
                    print(f"    {ef} 顶层键: {sorted(ej.keys())[:10]}")
                elif isinstance(ej, list):
                    print(f"    {ef} 是 list，len={len(ej)}"
                          f"{'，首项键 ' + str(sorted(ej[0].keys())) if ej and isinstance(ej[0], dict) else ''}")
            except Exception as e:
                print(f"    {ef}: 读不了 {e}")

print("\n### 汇总")
# ⚠️ 格式必须是「VERDICT_KIND<TAB>scene_id<TAB>detail」，给下面的解析器用。
#    不要改成 print(v)：tuple 形式 `('match23', ...)` 会让正则匹配不上，
#    解析出 M23=0 DIFF=0 的假零（2026-12-11 自测踩到）。
for kind, sid, detail in verdicts:
    print(f"  VERDICT_KIND\t{kind}\t{sid}\t{detail}")
PY

# ── 唯一一行结论 ──
# 从日志里提关键字段，压缩成一行
# ⚠️ 原来用 2>/dev/null 吞掉 stderr，导致 python 报任何错都只显示
#    "FAIL=parse_error"（那是兜底默认值），真实原因不可见（2026-12-11 峰哥踩到）。
#    改为：stderr 落日志，且 python 非零退出时把退出码带回短码。
TFM=$("$PY_BIN" - "$LOG" 2>>"$LOG" <<'PY'
import re, sys
p = sys.argv[1]
try:
    txt = open(p, encoding="utf-8", errors="replace").read()
except Exception:
    print("FAIL=log_unreadable"); raise SystemExit(0)

# 场景数
m = re.findall(r"### 抽样 (\d+) 个场景", txt)
ns = m[-1] if m else "0"

# 汇总段里的判定（格式见上面 VERDICT_KIND 行）
verd = re.findall(r"^\s*VERDICT_KIND\t(\S+)\t(\S+)\t(.*)$", txt, re.M)
n_match = sum(1 for v in verd if v[0] == "match23")
n_diff = sum(1 for v in verd if v[0] == "DIFF")          # 🔴 致命（相机全反）
n_a4 = sum(1 for v in verd if v[0] == "a4_absorbed")     # 🟢 无害（A4 被归一化吸收）
n_other = len(verd) - n_match - n_diff - n_a4

# 判定出的换基（每个场景一行，取并集）
# ⚠️ 必须用非贪婪 + 锚定「（」：`\S+` 会把后面的中文一起吞掉
#    （中文不是空白字符），BEST= 变成 "A4@T@C（score=+0.9950）；applied_transform"。
best = re.findall(r"→ 判定换基 = (\S+?)（", txt)
best_set = sorted(set(best))

# applied_transform
at = re.findall(r"A\. applied_transform: (\S+)", txt)
at_set = sorted(set(at))

# scale
sc = re.findall(r"→ scale=([0-9.]+)", txt)
sc_set = sorted(set(sc))

# 相机侧结论：数据是原生 OpenGL 还是已转 OpenCV（峰哥最关心的那一项）
conv = re.findall(r"① 相机侧：(RAW_OPENGL|ALREADY_OPENCV)", txt)
conv_set = sorted(set(conv))

# 关键提示
# ⚠️ 只有 need_c=False（相机全反）才报 DIFF_FROM_23 警告。
#    a4_absorbed 是**无害**的（A4 被官方归一化吸收，实测旋转差 1.1e-16），
#    不能混进警告里吓人 —— 峰哥第一次看到时就是这样被误导的。
warn = []
if n_diff: warn.append("CAMERA_FLIPPED")
if any("det<0" in l for l in txt.splitlines()): warn.append("REFL")
if any("非整数" in l for l in txt.splitlines()): warn.append("SCALE_NONINT")
if any("没找到 images_" in l for l in txt.splitlines()): warn.append("NO_IMG_DIR")

parts = [f"NS={ns}", f"M23={n_match}", f"DIFF={n_diff}"]
# a4_absorbed 单独给计数 + 级别，让峰哥一眼看出「无害」
if n_a4:
    parts.append(f"A4ABS={n_a4}")
# ambiguous / mismatch 等判据失效的情形
other_kinds = sorted({v[0] for v in verd if v[0] not in ("match23", "DIFF", "a4_absorbed")})
if n_other:
    parts.append(f"OTH={n_other}")
if other_kinds:
    parts.append("KIND=" + ",".join(other_kinds))
# 判定级别：OK / HARMLESS / FATAL，一眼可辨
if n_diff:
    parts.append("SEV=FATAL")
elif n_a4 and not n_match:
    parts.append("SEV=HARMLESS")
elif n_match:
    parts.append("SEV=OK")
elif n_other:
    parts.append("SEV=UNKNOWN")
if conv_set: parts.append("CONV=" + ",".join(conv_set))
if best_set: parts.append("BEST=" + ",".join(best_set))
if at_set: parts.append("AT=" + ",".join(at_set))
if sc_set: parts.append("SC=" + ",".join(sc_set))
if warn: parts.append("W=" + ",".join(warn))
print(" ".join(parts))
PY
)
_rc=$?
if [ -z "${TFM:-}" ]; then
  # 空输出：python 崩了（异常/语法/编码），退出码就是线索
  echo "TFM: FAIL=summary_py_failed(rc=$_rc)  —— 看 $LOG 尾部 Traceback"
  log "TFM 为空，python 退出码 $_rc"
  log "---- 日志尾部 30 行 ----"
  tail -30 "$LOG" 2>/dev/null | while IFS= read -r _l; do log "$_l"; done
else
  echo "TFM: $TFM"
  log "TFM: $TFM"
  # ── 结果落盘，供 07_p_convert_dl3dv.sh 自动读取（免手输，且不绕过口径门）──
  # ⚠️ 只在**成功**产出 TFM 时写；FAIL 分支不写，避免 07 读到上一次的成功结果。
  # ⚠️ 落点是固定路径（不由 LOG 决定），否则 07 找不到。
  _VERDICT_FILE="${HISI_B200_TFM_VERDICT:-/tmp/hisi_b200_tfm_verdict.txt}"
  if printf '%s\n' "$TFM" > "$_VERDICT_FILE" 2>/dev/null; then
    log "verdict 已写 $_VERDICT_FILE"
  else
    log "写不了 $_VERDICT_FILE（07 号会要求手输 HISI_B200_CONV）"
  fi
fi
