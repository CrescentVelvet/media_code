#!/usr/bin/env python3
"""生成 UE 数据集的训练/测试/诊断划分与冻结评测视角清单。

**支持多个数据集根目录**（v3.1）：一批渲染数据一个 `--root`，将来加新批次
只需多给一个 `--root`，不用改代码。多根时清单里的路径带根目录 tag 前缀
（`<tag>/<batch>/<case>`），避免不同批次出现同名 case 冲突。

输出（默认写在 `--out-dir`，省略则为第一个根目录）：
- ue_train_<n>.txt            训练清单，每行 '<tag>/<batch>/<case>/opencv_cameras.json'
- ue_test_<chars>_<n>.txt     测试清单（角色级零泄漏）
- ue_diag_<n>.txt             诊断清单（训练集子集，帧数最多的 case）
- ue_eval_views.json          测试集的冻结评测清单（10 输入 + 2 内插，§4.2 口径）
- ue_excluded.json           未进入划分的 case 及原因（空图 / 坏 cameras.json）
- ue_manifest.json            上述文件的 sha256 清单

典型用法（方案 A，两批合并）：

    python mvp/41_build_ue_splits.py \\
        --root /data/sata/.../ue_20261214_417=ue417 \\
        --root /data/sata/.../ue_20261208_91=ue91 \\
        --keep -  --keep <91组的 ue_keep_91.txt> \\
        --out-dir /data/sata/.../ue_merged \\
        --test-char Wallace,Fei,Zhen,Maria,Rowan \\
        --expect-train 423 --expect-test 34 \\
        --skip-bad-cameras

评测视角选择规则（v2.3，确定性、无随机）：

1. **10 输入 = 球面最远点采样（FPS）**。以光轴单位向量做最远点采样：起点取「与全体
   平均方向夹角最小」的那帧，之后每次取「到已选集合最小夹角最大」的帧。
   ⛔ v1.9~v2.1 曾按「轨迹段长比例分名额 + 段内弧等距」，在 3 趟扫描的 case 上实测失效：
   每趟只分到 3~4 个名额 → 同趟内相邻输入必然相距 84°~120°；且段边界会选出 f89/f90
   这种只差 0.21 m 的**重复覆盖**（minPair=0°），白占一个名额。
   实测对比（4 个 Cooper case）：FPS 把 minPair 由 0~10° 提到 31°~45°、把 maxGap
   由 42°~60° 压到 27°~45°，且无覆盖空槽。

2. **2 内插 target = 全帧枚举 + 测地几何判定**。对每个未入选帧，取光轴最近的**两个**
   输入 a、b，用三角不等式余量 `slack = angle(f,a) + angle(f,b) - angle(a,b)` 判断
   target 是否**真的夹在 a 与 b 之间**（slack≈0 即在大圆弧上）。旧版只按「帧号中点」
   取，会把「贴着某个输入的下一帧」误当插值，也会把绕到背面的帧当成中间视角。

   资格门槛（分层，先严后宽，记录实际用到的档位）：
   - `endpoint_span_deg`   ：angle(a,b) ≤ tier.span（两端共同可见内容的下界）；
   - `between_slack_deg`   ：≤ tier.slack（真在大圆弧上，不是绕背）；
   - `balance_deg`         ：|da-db| ≤ tier.bal（两端均衡，才是「中点」）；
   - `y_offset_m`          ：与两端输入高度差 ≤ tier.y_off（防上下层跨界）；
   - `pitch_offset_deg`    ：与两端输入俯仰差 ≤ tier.pitch（**只看位置高度抓不到跨层**）；
   - `nearest_input_deg`   ：≥ tier.min_target（太近等于输入的近重复，测不出插值）。
   全部指标写进 ue_eval_views.json，评测前可复核；任一档都选不满就整个脚本失败。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np

N_INPUT = 10
N_INTERP = 2

# 仅用于 _segments() 输出的诊断信息（轨迹趟数 / 环闭合），**不参与选点**。
SEG_BREAK_K = 3.0      # 连续位置间距 > 3×中位数 → 视野为另一趟扫描
RING_K = 2.0           # 段首末距离 < 2×中位数 → 视为环闭合（重复端点）

# 内插 target 资格门槛（v2.3）。分档尝试，取第一个能凑满 N_INTERP 张的档位，
# 并把实际用到的档位名写进 json，防止「文档说严、实际用宽」。
# 依据：实测 4 个 Cooper case 在 FPS 输入下，「严」档各剩 4~32 个候选，
# 「严+」档要求 near>=15° 各剩 4~32 个 —— 都够选 2 张，不需要放宽。
# v2.3 新增 pitch：UE 每个 case 是 2~3 趟**不同俯仰层**的 360° 扫描，光轴夹角小
# 但俯仰差大 = 跨层（画面完全不同，实测 AVP f5 夹 f3(pitch 0°) 与 f43(pitch -11.3°)
# 时中间图与左图几乎一致）。只看位置高度 y_off 抓不到这个，必须直接比俯仰角。
INTERP_TIERS = [
    ("strict",  dict(span=55.0, slack=5.0, bal=8.0, y_off=0.15, pitch=6.0,  min_target=12.0)),
    ("medium",  dict(span=70.0, slack=8.0, bal=12.0, y_off=0.30, pitch=12.0, min_target=10.0)),
    ("loose",   dict(span=90.0, slack=12.0, bal=20.0, y_off=0.60, pitch=20.0, min_target=5.0)),
]
STRICT_INTERP = False   # True = 只用 strict 档，选不满即失败


def _parse_case(case: str):
    parts = case.split("_and_")
    return (parts[0] if parts else "?"), (parts[1] if len(parts) > 1 else "?")


def _sanitize_tag(name: str) -> str:
    """把根目录名压成可用作路径前缀的 tag（保留中英文数字，其余转 _）。"""
    t = re.sub(r"[^\w\-]", "_", name.strip())
    return t or "root"


def _cameras_ok(cdir: str):
    """检查 cameras.json 是否可用。返回 (ok, reason)。

    只做「首字节必须是 {」的廉价检查：40 号要求顶层是 dict，
    实测 417 组有 1 个裸数组 `[216][3][4][4]`，会让 40 号整批 exit。
    在这里提前剔掉，避免它混进划分清单。
    """
    p = os.path.join(cdir, "cameras.json")
    if not os.path.isfile(p):
        return False, "缺 cameras.json"
    try:
        with open(p, "rb") as f:
            head = f.read(4096)
    except OSError as e:
        return False, f"读取失败 {e}"
    s = head.lstrip()
    if not s.startswith(b"{"):
        first = s[:1].decode("utf-8", "replace") or "<空>"
        return False, f"顶层不是 dict（首字节 {first!r}）"
    return True, ""


def _read_keep(path: str):
    """读 keep 清单：每行 `<batch>/<case>`，# 开头与空行忽略。"""
    keep = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip().replace("\\", "/")
            if not line or line.startswith("#"):
                continue
            keep.add(line.rstrip("/"))
    return keep


def _scan_root(root: str, tag: str, keep=None):
    """扫描单个数据集根，返回 rows。

    目录结构固定为 `<root>/<batch>/<case>/`（不往更深递归）。
    `tag` 非空时 relpath 写成 `<tag>/<batch>/<case>`，用于多根合并时区分来源；
    为空时保持旧格式 `<batch>/<case>`（单根完全向后兼容）。
    `keep` 是 `<batch>/<case>` 白名单（针对**未加 tag** 的路径），None = 不过滤。
    """
    rows = []
    for batch in sorted(os.listdir(root)):
        bdir = os.path.join(root, batch)
        if not os.path.isdir(bdir):
            continue
        for case in sorted(os.listdir(bdir)):
            cdir = os.path.join(bdir, case)
            if not os.path.isdir(cdir):
                continue
            plain = f"{batch}/{case}"
            if keep is not None and plain not in keep:
                continue
            img = os.path.join(cdir, "images")
            n = len(os.listdir(img)) if os.path.isdir(img) else 0
            scene, char = _parse_case(case)
            ok, why = _cameras_ok(cdir)
            rows.append({"tag": tag, "relpath": f"{tag}/{plain}" if tag else plain,
                         "plain": plain, "batch": batch, "case": case,
                         "scene": scene, "char": char, "n_images": n, "cdir": cdir,
                         "cam_ok": ok, "cam_why": why})
    return rows


def _positions(cdir: str):
    """从源 cameras.json 取 (positions, forwards, frame_rgb_paths)。"""
    with open(os.path.join(cdir, "cameras.json"), encoding="utf-8") as f:
        blob = json.load(f)
    P, F, paths = [], [], []
    for fr in blob["frames"]:
        c2w = np.asarray(fr["w2c"], dtype=np.float64).reshape(4, 4)
        P.append(c2w[:3, 3])
        F.append(c2w[:3, 2])
        paths.append(fr["rgb_path"].replace("\\", "/"))
    return np.asarray(P), np.asarray(F), paths


def _segments(P: np.ndarray):
    """返回 (seg_id 数组, 每段 dict(start,end,ring,layer_y))。"""
    n = len(P)
    if n < 2:
        return np.zeros(n, int), [{"start": 0, "end": n - 1, "ring": False,
                                   "layer_y": float(P[0, 1]) if n else 0.0}]
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    med = float(np.median(d))
    thr = max(SEG_BREAK_K * med, 1e-9)
    seg_id = np.zeros(n, int)
    sid = 0
    for i in range(n - 1):
        if d[i] > thr:
            sid += 1
        seg_id[i + 1] = sid
    segs = []
    for s in range(sid + 1):
        idx = np.where(seg_id == s)[0]
        ring = bool(np.linalg.norm(P[idx[0]] - P[idx[-1]]) < RING_K * med) if len(idx) > 1 else False
        segs.append({"start": int(idx[0]), "end": int(idx[-1]), "ring": ring,
                     "layer_y": float(P[idx, 1].mean())})
    return seg_id, segs


def _angle_matrix(Fn: np.ndarray) -> np.ndarray:
    """n×n 光轴夹角矩阵（度）。"""
    C = np.clip(Fn @ Fn.T, -1.0, 1.0)
    return np.degrees(np.arccos(C))


def _fps_views(M: np.ndarray, k: int) -> list:
    """球面最远点采样：起点取「到全体平均方向夹角最小」的帧，之后每次取
    「到已选集合最小夹角最大」者。返回升序帧号。"""
    n = M.shape[0]
    if n <= k:
        return list(range(n))
    mean_dir = M.mean(axis=1)          # 每帧到其他帧的平均夹角，最小者最"居中"
    sel = [int(np.argmin(mean_dir))]
    for _ in range(k - 1):
        dmin = M[:, sel].min(axis=1)
        dmin[sel] = -1.0
        sel.append(int(np.argmax(dmin)))
    return sorted(sel)


def _interp_candidates(M: np.ndarray, P: np.ndarray, Fn: np.ndarray, inputs: list, tier: dict):
    """全帧枚举内插候选，返回按「最优」排序的 list。

    对每个未入选帧 f：取光轴最近的**两个**输入 a、b，算
      da = angle(f,a), db = angle(f,b), span = angle(a,b)
      slack = da + db - span        # ≈0 说明 f 真在大圆弧 a~b 上（三角不等式取等）
    slack 大 = f 在弧外侧/绕背面，不是这两张的中间视角。
    """
    inset = set(inputs)
    pitch = np.degrees(np.arcsin(np.clip(Fn[:, 1], -1.0, 1.0)))   # 视线俯仰角（度）
    rows = []
    for f in range(len(P)):
        if f in inset:
            continue
        order = np.argsort(M[f, inputs])
        a, b = int(inputs[order[0]]), int(inputs[order[1]])
        da, db, span = float(M[f, a]), float(M[f, b]), float(M[a, b])
        near = min(da, db)
        slack = da + db - span
        bal = abs(da - db)
        y_off = float(max(abs(P[f, 1] - P[a, 1]), abs(P[f, 1] - P[b, 1])))
        p_off = float(max(abs(pitch[f] - pitch[a]), abs(pitch[f] - pitch[b])))
        rows.append({"frame_idx": f, "a": a, "b": b,
                     "pitch_offset_deg": round(p_off, 1),
                     "nearest_input_deg": round(near, 2),
                     "endpoint_span_deg": round(span, 2),
                     "between_slack_deg": round(slack, 2),
                     "balance_deg": round(bal, 2),
                     "y_offset_m": round(y_off, 3),
                     "qualified": bool(span <= tier["span"] and slack <= tier["slack"]
                                       and bal <= tier["bal"] and y_off <= tier["y_off"]
                                       and p_off <= tier["pitch"]
                                       and near >= tier["min_target"])})
    # 排序：合格优先 → 两端跨度小 → 均衡 → near 大（越"未观测"越有区分力）→ slack 小
    rows.sort(key=lambda r: (0 if r["qualified"] else 1, r["pitch_offset_deg"],
                             r["endpoint_span_deg"], r["balance_deg"],
                             -r["nearest_input_deg"], r["between_slack_deg"]))
    return rows


def _eval_views(cdir: str):
    """为单个 Cooper case 生成 10 输入 + 2 局部内插 target（含全部资格指标）。"""
    P, F, paths = _positions(cdir)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    M = _angle_matrix(Fn)

    sel = _fps_views(M, N_INPUT)
    if len(sel) != N_INPUT:
        raise RuntimeError(f"{cdir}: 帧数 {len(F)} < {N_INPUT}，无法取 {N_INPUT} 个输入")
    inputs = [{"frame_idx": int(fi), "file": paths[fi],
               "reason": f"球面最远点采样（第 {r + 1} 个）"} for r, fi in enumerate(sel)]

    sub = M[np.ix_(sel, sel)]
    min_pair = float(sub[~np.eye(len(sel), dtype=bool)].min())
    if min_pair < 1e-6:
        raise RuntimeError(f"{cdir}: 输入存在重复位姿（min 夹角 {min_pair:.2e}°）")

    # ---- 分档选 target：取第一个能凑满 N_INTERP 张的档位 ----
    used_tier, cands = None, []
    for name, tier in INTERP_TIERS:
        if STRICT_INTERP and name != "strict":
            break
        cands = _interp_candidates(M, P, Fn, sel, tier)
        ok = [r for r in cands if r["qualified"]]
        if len(ok) >= N_INTERP:
            used_tier = dict(tier, name=name, n_qualified=len(ok))
            break
    if used_tier is None:
        raise RuntimeError(
            f"{cdir}: 任何档位都凑不满 {N_INTERP} 张合格内插 target"
            f"（最后一档合格数 {sum(1 for r in cands if r['qualified'])}）；"
            f"该 case 轨迹可能过于稀疏，需人工复核")

    # 两张 target 要分散：第二张要求与第一张光轴夹角 >= 40°，避免同区域重复
    picked = []
    for r in cands:
        if not r["qualified"]:
            continue
        if picked and M[r["frame_idx"], picked[0]["frame_idx"]] < 40.0:
            continue
        picked.append(r)
        if len(picked) >= N_INTERP:
            break
    if len(picked) < N_INTERP:      # 分散约束太紧就退回只要合格
        picked = [r for r in cands if r["qualified"]][:N_INTERP]

    interps = []
    for r in picked:
        interps.append({
            "frame_idx": int(r["frame_idx"]), "file": paths[r["frame_idx"]],
            "between_inputs": [paths[r["a"]], paths[r["b"]]],
            "between_input_frames": [int(r["a"]), int(r["b"])],
            "nearest_input_deg": r["nearest_input_deg"],
            "endpoint_span_deg": r["endpoint_span_deg"],
            "between_slack_deg": r["between_slack_deg"],
            "balance_deg": r["balance_deg"],
            "y_offset_m": r["y_offset_m"],
            "pitch_offset_deg": r["pitch_offset_deg"],
            "qualified": r["qualified"],
            "reason": (f"夹在输入 f{r['a']} 与 f{r['b']} 之间（大圆弧 slack="
                       f"{r['between_slack_deg']:.1f}°）；距最近输入 "
                       f"{r['nearest_input_deg']:.1f}°，两端跨度 "
                       f"{r['endpoint_span_deg']:.1f}°，两端差 "
                       f"{r['balance_deg']:.1f}°，俯仰差 {r['pitch_offset_deg']:.1f}°，"
                       f"高度差 {r['y_offset_m']:.2f}m"),
        })

    # 校验：target 不得与输入重叠；不得重复
    input_set = set(sel)
    if any(t["frame_idx"] in input_set for t in interps):
        raise RuntimeError(f"{cdir}: 内插 target 与输入重叠")
    if len({t["frame_idx"] for t in interps}) != len(interps):
        raise RuntimeError(f"{cdir}: 内插 target 重复")

    seg_id, segs = _segments(P)
    return {
        "inputs": inputs,
        "interp_targets": interps,
        "input_min_pair_deg": round(min_pair, 2),
        "input_coverage_max_gap_deg": round(float(M[:, sel].min(axis=1).max()), 2),
        "interp_tier": used_tier,
        "segments": [{"seg": s, "start": seg["start"], "end": seg["end"],
                      "ring": seg["ring"], "layer_y": round(seg["layer_y"], 4)}
                     for s, seg in enumerate(segs)],
    }


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", action="append", default=None, metavar="DIR",
                   help="UE 数据集根目录，可重复给多个（如 --root A --root B）。"
                        "多根时输出清单里的路径会带上根目录 tag 前缀，避免同名 case 冲突")
    p.add_argument("--root-tag", action="append", default=None, metavar="TAG",
                   help="与 --root 一一对应的短 tag（默认取根目录名）。"
                        "也支持 --root A=TAG 的内联写法")
    p.add_argument("--keep", action="append", default=None, metavar="FILE",
                   help="保留清单（每行 <batch>/<case>），与 --root 一一对应；"
                        "该根的 case 只取清单内的。不需要过滤的根用 '-' 占位")
    p.add_argument("--out-dir", default=None,
                   help="输出目录（默认 = 第一个 --root）")
    p.add_argument("--expect-train", type=int, default=None,
                   help="训练集 case 数断言（默认不检查，给出则不符即失败）")
    p.add_argument("--expect-test", type=int, default=None,
                   help="测试集 case 数断言（默认不检查）")
    p.add_argument("--test-char", default="Cooper",
                   help="测试角色，逗号分隔可给多个（默认 Cooper）")
    p.add_argument("--diag-chars", default="Danielle,Bernice")
    p.add_argument("--skip-bad-cameras", action="store_true",
                   help="跳过顶层不是 dict 的 cameras.json（默认仅警告并计入 exclusions）")
    p.add_argument("--allow-missing-test-char", action="store_true",
                   help="某个 --test-char 在数据里 0 例时不报错（默认硬失败，防角色名拼错静默缩水）")
    p.add_argument("--strict-interp", action="store_true",
                   help="内插 target 未达局部过渡门槛即失败（默认只标记 qualified=false）")
    a = p.parse_args()
    global STRICT_INTERP
    STRICT_INTERP = a.strict_interp

    # ---------- 解析多个根 ----------
    if not a.root:
        p.error("至少需要一个 --root")
    roots = []           # [(path, tag, keep_set_or_None)]
    inline_tags = []
    for r in a.root:
        if "=" in r and os.pathsep not in r:
            path, tag = r.rsplit("=", 1)
            roots.append([path, tag, None])
            inline_tags.append(True)
        else:
            roots.append([r, None, None])
            inline_tags.append(False)

    if a.root_tag:
        if len(a.root_tag) != len(roots):
            p.error(f"--root-tag 给了 {len(a.root_tag)} 个，但 --root 有 {len(roots)} 个")
        for i, t in enumerate(a.root_tag):
            if inline_tags[i]:
                p.error("--root 里已用 A=TAG 内联写法，不要再给 --root-tag")
            roots[i][1] = t

    if a.keep:
        if len(a.keep) != len(roots):
            p.error(f"--keep 给了 {len(a.keep)} 个，但 --root 有 {len(roots)} 个；"
                    f"不需要过滤的根用 '-' 占位")
        for i, k in enumerate(a.keep):
            roots[i][2] = None if k.strip() in ("", "-") else k

    multi = len(roots) > 1
    for i, (path, tag, _k) in enumerate(roots):
        if not os.path.isdir(path):
            sys.exit(f"❌ 根目录不存在: {path}")
        # 单根且用户完全没指定 tag → 保持旧格式（无前缀），向后兼容
        if not multi and tag is None:
            roots[i][1] = ""
        elif tag is None:
            roots[i][1] = _sanitize_tag(os.path.basename(path.rstrip("/\\")))

    # 多根时 tag 必须唯一，否则合并后会重名
    if multi:
        tags = [t for _p, t, _k in roots]
        if len(set(tags)) != len(tags):
            sys.exit(f"❌ 多根 tag 重复: {tags}；请用 --root A=TAG 或 --root-tag 指定唯一 tag")

    out_dir = a.out_dir or roots[0][0]
    if not os.path.isdir(out_dir):
        try:
            os.makedirs(out_dir, exist_ok=True)
            print(f"已创建输出目录: {out_dir}")
        except OSError as e:
            sys.exit(f"❌ 无法创建 --out-dir {out_dir}: {e}")

    # ---------- 清单里的相对路径必须能被下游解析 ----------
    # 下游（FineSplat `src/datasets/scene_lists.py:resolve_scene_paths`）在 `data_path`
    # 模式下把清单里的相对路径**相对清单文件所在目录**解析（蓝区实测）。
    # 清单形如 `<tag>/<batch>/<case>/opencv_cameras.json`（多根）或
    # `<batch>/<case>/opencv_cameras.json`（单根），所以 `--out-dir` 下必须真的存在
    # 对应的一级目录，否则整份清单全是死路径。
    # 实测：`--out-dir=<独立目录>/ue_merged` 时 2/2 行解析失败，而 41 号退出码仍是 0
    # ——静默失败，直到训练才炸。
    #
    # 处理：一级目录缺失就在 out_dir 下建相对软链。这样任意 --out-dir 都能直接喂训练。
    made_links = []

    def _link(name, target_abs):
        dst = os.path.join(out_dir, name)
        if os.path.exists(dst) or os.path.islink(dst):
            try:
                same = os.path.samefile(dst, target_abs)
            except OSError:
                same = False
            if not same:
                sys.exit(f"❌ --out-dir 下已有 '{name}' 且不指向 {target_abs}：\n"
                         f"   {dst}\n"
                         f"   换个 --out-dir，或删掉它，或用不同的 TAG")
            return
        try:
            os.symlink(target_abs, dst)
        except OSError as e:
            sys.exit(f"❌ 无法为 '{name}' 建软链 {dst} -> {target_abs}: {e}\n"
                     f"   → 可选：把 --out-dir 设为各数据集的共同父目录，"
                     f"并用真实目录名作 TAG")
        made_links.append((name, dst, target_abs))

    for path, tag, _k in roots:
        src_abs = os.path.abspath(path)
        if tag:
            _link(tag, src_abs)              # 多根：一级目录 = tag
        elif os.path.abspath(out_dir) != src_abs:
            # 单根但输出到别处：清单一级目录是 batch，逐个建链。
            # out_dir == root 时什么都不做（保证旧行为逐字节兼容）。
            for batch in sorted(os.listdir(src_abs)):
                bdir = os.path.join(src_abs, batch)
                if os.path.isdir(bdir):
                    _link(batch, bdir)
    if made_links:
        print(f"\n为让清单里的相对路径可解析，在 {out_dir} 下建立了 {len(made_links)} 个软链：")
        for name, dst, tgt in made_links[:8]:
            print(f"  {name} -> {tgt}")
        if len(made_links) > 8:
            print(f"  ...（其余 {len(made_links) - 8} 个）")
        print("  （下游按「相对清单所在目录」解析路径，见 src/datasets/scene_lists.py）")

    # ---------- 扫描 ----------
    rows = []
    for path, tag, keep_file in roots:
        keep = _read_keep(keep_file) if keep_file else None
        got = _scan_root(path, tag, keep)
        label = tag if tag else "(单根)"
        extra = f"，keep 过滤后 {len(got)}" if keep is not None else ""
        print(f"扫描 {path} [{label}]{extra}")
        rows += got

    # 多根合并后 relpath 必须唯一
    seen = {}
    for r in rows:
        if r["relpath"] in seen:
            sys.exit(f"❌ 合并后 relpath 冲突: {r['relpath']}\n"
                     f"   来自 {seen[r['relpath']]} 与 {r['cdir']}\n"
                     f"   → 用 --root A=TAG 给每个根一个唯一 tag")
        seen[r["relpath"]] = r["cdir"]

    bad_cam = [r for r in rows if not r["cam_ok"]]
    valid = [r for r in rows if r["n_images"] > 0 and r["cam_ok"]]
    empty = [r for r in rows if r["n_images"] == 0]

    print(f"\n合计扫描 {len(rows)} case：有效 {len(valid)}，空图 {len(empty)}，"
          f"坏 cameras.json {len(bad_cam)}")
    for r in empty:
        print(f"  ⚠️ 空图跳过: {r['relpath']}")
    for r in bad_cam:
        mark = "❌ 剔除" if a.skip_bad_cameras else "⚠️ 保留但 40 号会失败"
        print(f"  {mark}: {r['relpath']} — {r['cam_why']}")
    if bad_cam and not a.skip_bad_cameras:
        print("  → 建议加 --skip-bad-cameras，或先修好这些 cameras.json")

    test_chars = [x.strip() for x in a.test_char.split(",") if x.strip()]
    train = [r for r in valid if r["char"] not in test_chars]
    test = [r for r in valid if r["char"] in test_chars]

    if a.expect_train is not None and len(train) != a.expect_train:
        sys.exit(f"❌ 训练集 {len(train)} ≠ 预期 {a.expect_train}")
    if a.expect_test is not None and len(test) != a.expect_test:
        sys.exit(f"❌ 测试集 {len(test)} ≠ 预期 {a.expect_test}")
    if not test:
        sys.exit(f"❌ 测试集为空：角色 {test_chars} 在这些根目录里一个 case 都没有")

    # 校验请求的测试角色是否都真的有 case。
    # ⚠️ 这里不检查「测试角色出现在训练集」——训练集按 `char not in test_chars`
    # 定义，两者天然不重叠，那个检查是死代码。真正的风险是**角色名写错/拼错**，
    # 导致该角色 0 例却静默通过，最后以为拿了 34 例实测只有 20 例。
    missing = [c for c in test_chars if not any(r["char"] == c for r in valid)]
    if missing:
        avail = sorted({r["char"] for r in valid})
        msg = (f"❌ 测试角色 {missing} 在这些根目录里一个 case 都没有。\n"
               f"   可用角色（{len(avail)}）: {', '.join(avail)}")
        if a.allow_missing_test_char:
            print(f"⚠️ {msg}\n   （--allow-missing-test-char 已指定，继续）")
        else:
            sys.exit(msg)

    print(f"\n训练 {len(train)} / 测试 {len(test)}（测试角色: {', '.join(test_chars)}）")
    _tc = {}
    for r in test:
        _tc.setdefault(r["char"], [0, 0])
        _tc[r["char"]][0] += 1
        _tc[r["char"]][1] += r["n_images"]
    for ch, (n, fr) in sorted(_tc.items(), key=lambda x: -x[1][1]):
        print(f"  {ch:<12} {n:>3} case / {fr:>6} 帧")

    diag = []
    for ch in a.diag_chars.split(","):
        cand = sorted([r for r in train if r["char"] == ch.strip()],
                      key=lambda r: (-r["n_images"], r["relpath"]))
        if not cand:
            print(f"  ⚠️ 诊断角色 {ch} 在训练集中无候选，跳过")
            continue
        diag.append(cand[0])
        print(f"诊断 {ch}: {cand[0]['relpath']}（frames={cand[0]['n_images']}，规则：帧数最多者）")

    def _line(r):
        return f"{r['relpath']}/opencv_cameras.json"

    def _write_list(name, rows_):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(_line(r) for r in rows_) + "\n")
        return path

    # 文件名用「实际出现在测试集里的角色」（去重、保持 --test-char 顺序），
    # 不能用 test 里的每个 case 拼接 —— 那样 N 个 case 会重复 N 次角色名。
    # ⚠️ 小写化：v3.0 产物叫 `ue_test_cooper_4.txt`，若不转小写，同一个 test-char
    # 在新旧版本会产出 `ue_test_Cooper_4.txt`，下游按旧名字找会「找不到却像没生效」。
    present = [c for c in test_chars if any(r["char"] == c for r in test)]
    tag_str = "_".join(_sanitize_tag(c).lower() for c in present) or "test"
    if len(tag_str) > 60:                      # 角色很多时避免文件名过长
        tag_str = f"{len(present)}chars"
    p_train = _write_list(f"ue_train_{len(train)}.txt", train)
    p_test = _write_list(f"ue_test_{tag_str}_{len(test)}.txt", test)
    p_diag = _write_list(f"ue_diag_{len(diag)}.txt", diag) if diag else None

    # ---------- 清单可解析性自检（写盘后立刻验，别等训练才炸） ----------
    # 下游按「相对清单所在目录」解析，这里用同一规则逐行核对文件真的存在。
    dead = []
    for p_, rows_ in ((p_train, train), (p_test, test)):
        for r in rows_:
            cand = os.path.join(out_dir, _line(r))
            if not os.path.isfile(cand):
                dead.append((os.path.basename(p_), _line(r)))
    if dead:
        sys.exit(f"❌ 写出的清单里有 {len(dead)} 行解析不到文件，训练会直接失败：\n"
                 f"   第一行: {dead[0][1]}\n"
                 f"   解析为: {os.path.join(out_dir, dead[0][1])}\n"
                 f"   → 检查 --out-dir 下是否有对应的 TAG 目录（本脚本会自动建软链）")

    # 被排除清单（空图 / 坏 cameras / keep 之外），便于复核
    excl = [{"relpath": r["relpath"], "reason": "空图"} for r in empty]
    excl += [{"relpath": r["relpath"], "reason": f"坏 cameras.json: {r['cam_why']}"}
             for r in bad_cam]
    p_excl = None
    if excl:
        p_excl = os.path.join(out_dir, "ue_excluded.json")
        with open(p_excl, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"note": "未进入划分的 case 及原因", "count": len(excl),
                       "items": excl}, f, ensure_ascii=False, indent=1)

    # 冻结评测清单（仅测试集）
    eval_views = {"note": ("UE held-out eval views, frozen by 41_build_ue_splits.py (v3.1). "
                           "10 input views by spherical farthest-point sampling + "
                           "2 local-interpolation targets per case; "
                           "see finesplat/ADAPT_UE_PORTRAIT_448.md §4.2. 输入顺序固定为下表顺序。"),
                  "n_input": N_INPUT, "n_interp": N_INTERP, "cases": {},
                  "sources": [{"root": os.path.basename(pth.rstrip("/\\")), "tag": tg,
                               "keep": (os.path.basename(k) if k else None)}
                              for pth, tg, k in roots],                  "test_chars": test_chars,
                  "interp_tiers": [{"name": n, **t} for n, t in INTERP_TIERS],
                  "interp_is_local": None}
    _all_q = []
    for r in test:
        ev = _eval_views(r["cdir"])
        _all_q += [bool(t["qualified"]) for t in ev["interp_targets"]]
        eval_views["cases"][r["relpath"]] = ev
        segs = ev["segments"]
        print(f"评测清单 {r['relpath']}")
        print(f"  {len(segs)} 段（ring={sum(1 for s in segs if s['ring'])}），"
              f"输入 {N_INPUT} + 内插 {len(ev['interp_targets'])}"
              f" | 输入最小夹角 {ev['input_min_pair_deg']:.1f}°"
              f" / 覆盖最大空洞 {ev['input_coverage_max_gap_deg']:.1f}°"
              f" | target 档位 {ev['interp_tier']['name']}"
              f"（合格池 {ev['interp_tier']['n_qualified']}）")
        print("    输入帧: " + ", ".join(f"f{i['frame_idx']}" for i in ev["inputs"]))
        for t in ev["interp_targets"]:
            print(f"    target f{t['frame_idx']:>4} 夹 f{t['between_input_frames'][0]}~"
                  f"f{t['between_input_frames'][1]}: "
                  f"最近输入 {t['nearest_input_deg']:>5.1f}° / 两端跨度 "
                  f"{t['endpoint_span_deg']:>5.1f}° / slack "
                  f"{t['between_slack_deg']:>4.1f}° / 均衡差 "
                  f"{t['balance_deg']:>4.1f}° / 俯仰差 {t['pitch_offset_deg']:>4.1f}° / "
                  f"高度差 {t['y_offset_m']:.2f}m -> "
                  f"{'✅ 局部内插' if t['qualified'] else '❌ 未达门槛'}")
    eval_views["interp_is_local"] = bool(_all_q) and all(_all_q)
    if not eval_views["interp_is_local"]:
        eval_views["note"] += " ⚠️ 存在未达门槛的内插 target，辅榜需降级说明。"
    p_eval = os.path.join(out_dir, "ue_eval_views.json")
    with open(p_eval, "w", encoding="utf-8", newline="\n") as f:
        json.dump(eval_views, f, ensure_ascii=False, indent=1)

    outs = [x for x in (p_train, p_test, p_diag, p_eval, p_excl) if x]
    manifest = {os.path.basename(x): _sha256(x) for x in outs}
    p_man = os.path.join(out_dir, "ue_manifest.json")
    with open(p_man, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"note": "sha256 of split lists and eval views",
                   "out_dir": out_dir,
                   "roots": [{"path": pth, "tag": tg} for pth, tg, _ in roots],
                   "counts": {"train": len(train), "test": len(test),
                              "diag": len(diag), "excluded": len(excl)},
                   "sha256": manifest}, f, ensure_ascii=False, indent=1)

    print("\n✅ 写出:")
    for x in outs + [p_man]:
        print(f"  {x}")
    print("sha256:")
    for k, v in manifest.items():
        print(f"  {k}: {v[:16]}...")
    print(f"\n训练 {len(train)} / 测试 {len(test)} / 诊断 {len(diag)}（诊断含在训练内）")
    if excl:
        print(f"排除 {len(excl)}（见 {os.path.basename(p_excl)}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
