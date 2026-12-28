#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A4 UE 人脸区域离线标注 → 768² face mask + 鼻/眼/嘴/轮廓子区。

§2.3 要求：
  * 只在原始 RGB 上离线做分割/关键点，不从重建预测图生成；
  * 脸内区 = 可见面部皮肤 + 五官（排除眼镜/头发/耳/颈/衣物）；
  * 轮廓带 = 原脸轮廓内外各 2 px（按 768² 定义）；
  * 鼻/眼周/嘴部按关键点建子区，关键点缺失时退化为分割类并记录；
  * 缺失/低置信帧写空 mask 并记录，不静默当零误差。

默认流程（--parser-backend bisenet_onnx，20 分片约 20-30 分钟）：
  1) OpenCV YuNet 在原始 2048² 上检脸；
  2) BiSeNet ONNX（faceparser.onnx，CelebAMask-HQ 19 类）512² 裁剪分割；
  3) ONNX MediaPipe face_landmarks_detector（478 点）256² 紧裁剪生成鼻/眼周/嘴子区；
  4) 解析门 + 时域一致性筛孤立误检；缺失/被筛帧仍写空 mask 并记录。
线程说明：OpenCV DNN 默认建 192 线程池，必须 A4_FACE_CV_THREADS=2（脚本内已 setNumThreads）；
ONNX Runtime 用 A4_FACE_ORT_THREADS=4。--parser-backend segformer 保留旧 SegFormer+MediaPipe 兜底。

输出：
  <scene_dir>/face_masks/<stem>.png             # face_inner，未腐蚀；loader 会在 768 内收 2px
  <scene_dir>/face_masks/regions/<stem>.npz     # face/face_inner/nose/eyes/mouth/contour (+ extras)
  <scene_dir>/face_annotation.json              # per-scene 记录
  <qc_dir>/frames_shardKofN.csv                 # 逐帧指标/接受标记
  <qc_dir>/scenes_shardKofN.json                # 分片场景汇总
  <qc_dir>/overlays/<scene_name>.jpg            # 每场景抽样 overlay 4 格
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

# 让 H100 的隔离 face_annot_libs（mediapipe/新 opencv）在 numpy/cv2 之前生效。
_LIBS = os.environ.get("A4_FACE_ANNOT_LIBS", "")
if _LIBS and _LIBS not in sys.path:
    sys.path.insert(0, _LIBS)

import numpy as np  # noqa: E402

OUT_SIZE = 768

# CelebAMask-HQ 19 类（jonathandinu/face-parsing 的 id2label）
CLS_BG = 0
CLS_SKIN = 1
CLS_NOSE = 2
CLS_GLASSES = 3
CLS_L_EYE = 4
CLS_R_EYE = 5
CLS_L_BROW = 6
CLS_R_BROW = 7
CLS_L_EAR = 8
CLS_R_EAR = 9
CLS_MOUTH = 10
CLS_U_LIP = 11
CLS_L_LIP = 12
CLS_HAIR = 13
CLS_HAT = 14
CLS_EARRING = 15
CLS_NECKLACE = 16
CLS_NECK = 17
CLS_CLOTH = 18

FACE_INNER_CLASSES = (CLS_SKIN, CLS_NOSE, CLS_L_EYE, CLS_R_EYE, CLS_L_BROW, CLS_R_BROW,
                      CLS_MOUTH, CLS_U_LIP, CLS_L_LIP)
PARSER_NOSE = (CLS_NOSE,)
PARSER_EYES = (CLS_L_EYE, CLS_R_EYE, CLS_L_BROW, CLS_R_BROW)
PARSER_MOUTH = (CLS_MOUTH, CLS_U_LIP, CLS_L_LIP)
GLASSES_CLASSES = (CLS_GLASSES,)
HAIR_CLASSES = (CLS_HAIR,)
HAT_CLASSES = (CLS_HAT,)
EAR_CLASSES = (CLS_L_EAR, CLS_R_EAR, CLS_EARRING)
NECK_CLOTH_CLASSES = (CLS_NECKLACE, CLS_NECK, CLS_CLOTH)

# MediaPipe FaceMesh/FaceLandmarker canonical 478 拓扑的常用索引（0-based）。
LM_FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
                379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
                234, 127, 162, 21, 54, 103, 67, 109]
LM_EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LM_EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362]
LM_BROW_L = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LM_BROW_R = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LM_NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 129, 358,
           331, 294, 278, 344, 440, 275, 45, 220, 237, 218, 134, 51, 281, 363,
           48, 219, 439, 236, 456, 49, 279, 448, 198, 420]
LM_MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269,
            267, 0, 37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318,
            324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]

# 判定阈值（在 2048² 原图检测框 ROI 内统计；768 网格见 OUT_SIZE）
MIN_YUNET_SCORE = 0.50
MIN_FACE_FRAC = 0.20
MIN_SKIN_FRAC = 0.06
MIN_PART_FRAC = 0.012       # 鼻/眼/嘴/眉总面积 / bbox；假脸（石头/树皮）通常接近 0
MIN_FACE_FRAC_RELAX = 0.35  # 侧面/暗肤色 BiSeNet 常只分 skin；靠时域一致性过滤孤立假脸
MIN_SKIN_FRAC_RELAX = 0.25
MIN_BBOX_PX = 16
MAX_BBOX_FRAC = 0.35        # 脸高超过画面 35% 视为异常大框（UE 这些镜头没有特写）
TEMPORAL_RADIUS = 3         # 邻域 ±3 个抽帧

MODEL_METHOD = "yunet-2023mar+segformer-b5-celebamask+mediapipe-optional"


def log(*a: Any) -> None:
    print(*a, flush=True)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _norm_identity(name: str) -> str:
    return " ".join(str(name or "").strip().lower().replace("_", " ").replace("-", " ").split())


def identity_from_scene(sjson: dict) -> tuple[str, str]:
    """与 146_prepare_a4_data 一致：优先 info.json.char_asset / character.char_path。"""
    src = sjson.get("source") or ""
    info = Path(str(src)) / "info.json"
    if info.is_file():
        try:
            d = json.loads(info.read_text(encoding="utf-8"))
            raw = d.get("char_asset") or d.get("character")
            if isinstance(raw, dict):
                raw = raw.get("char_path") or raw.get("name")
            if raw:
                nm = str(raw).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                if nm.startswith("BP_"):
                    nm = nm[3:]
                if nm.endswith(" MH"):
                    nm = nm[:-3]
                return _norm_identity(nm), "info.json.char_asset"
        except Exception:
            pass
    return _norm_identity(sjson.get("identity") or sjson.get("scene_name") or "unknown"), "fallback"


def resize_nearest_to_out(arr: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """与 144._nearest_resize_cover_crop(..., 768, 768, square_crop=True) 一致的最近邻映射。"""
    from PIL import Image
    scale = max(OUT_SIZE / float(orig_h), OUT_SIZE / float(orig_w))
    sh, sw = round(orig_h * scale), round(orig_w * scale)
    if arr.dtype == bool:
        img = Image.fromarray((arr.astype(np.uint8) * 255), mode="L")
        rs = np.asarray(img.resize((sw, sh), Image.NEAREST)) > 127
    else:
        img = Image.fromarray(arr.astype(np.uint8), mode="L")
        rs = np.asarray(img.resize((sw, sh), Image.NEAREST), dtype=np.uint8)
    cs = min(OUT_SIZE, OUT_SIZE)
    h0, w0 = (sh - cs) // 2, (sw - cs) // 2
    return np.ascontiguousarray(rs[h0:h0 + cs, w0:w0 + cs])


def _kernel(r: int = 2) -> np.ndarray:
    return np.ones((2 * r + 1, 2 * r + 1), np.uint8)


def erode2(m: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.erode(m.astype(np.uint8), _kernel(2), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def dilate2(m: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.dilate(m.astype(np.uint8), _kernel(2), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def dilate3(m: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.dilate(m.astype(np.uint8), _kernel(3), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def build_masks_from_classes(cls768: np.ndarray, lm_polys: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """从 768² 类别图（+ 可选关键点多边形）构图；纯函数，可 CPU 自检。"""
    cls = np.asarray(cls768)
    face_inner = np.isin(cls, FACE_INNER_CLASSES)
    out = {
        "face": face_inner.copy(),
        "face_inner": face_inner.copy(),
        "contour": (dilate2(face_inner) & ~face_inner) | (face_inner & ~erode2(face_inner)),
        "glasses": np.isin(cls, GLASSES_CLASSES),
        "hair": np.isin(cls, HAIR_CLASSES),
        "hat": np.isin(cls, HAT_CLASSES),
        "ears": np.isin(cls, EAR_CLASSES),
        "neck_cloth": np.isin(cls, NECK_CLOTH_CLASSES),
    }
    parser_regs = {
        "nose": np.isin(cls, PARSER_NOSE),
        "eyes": np.isin(cls, PARSER_EYES),
        "mouth": np.isin(cls, PARSER_MOUTH),
    }
    sub_src = 2  # 2 = parser fallback
    if lm_polys:
        dil = dilate3(face_inner)
        used_lm = 0
        for k, poly in lm_polys.items():
            reg_lm = np.asarray(poly, dtype=bool)
            if reg_lm.sum() < 4:
                continue
            overlap = float((reg_lm & face_inner).sum()) / float(max(1, reg_lm.sum()))
            if overlap >= 0.35:
                reg = reg_lm & dil
                if reg.sum() >= 4:
                    out[k] = reg
                    used_lm += 1
        if used_lm:
            sub_src = 1 if used_lm == len(lm_polys) else 3
    for k, reg in parser_regs.items():
        out.setdefault(k, reg)
    out["_subregion_source"] = np.array([sub_src], dtype=np.uint8)
    return out


def passes_face_filter(m: dict[str, float]) -> bool:
    """正脸按鼻/眼/嘴证据；侧面/暗肤色允许 skin+时域兜底（见 scene_annotate/temporal_support）。"""
    if m["face_frac"] < MIN_FACE_FRAC or m["skin_frac"] < MIN_SKIN_FRAC:
        return False
    if m["part_frac"] >= MIN_PART_FRAC:
        return True
    return m["face_frac"] >= MIN_FACE_FRAC_RELAX and m["skin_frac"] >= MIN_SKIN_FRAC_RELAX


def cell_metrics(cls512: np.ndarray, bbox512: tuple[int, int, int, int]) -> dict[str, float]:
    x0, y0, x1, y1 = bbox512
    x0 = max(0, min(512, x0)); y0 = max(0, min(512, y0))
    x1 = max(x0 + 1, min(512, x1)); y1 = max(y0 + 1, min(512, y1))
    roi = np.asarray(cls512)[y0:y1, x0:x1]
    a = float(max(1, roi.size))
    c = lambda ids: float(np.isin(roi, ids).sum()) / a  # noqa: E731
    skin = c((CLS_SKIN,))
    part = c(tuple(x for x in FACE_INNER_CLASSES if x != CLS_SKIN))
    return {
        "face_frac": c(FACE_INNER_CLASSES),
        "skin_frac": skin,
        "part_frac": part,
        "nose_frac": c(PARSER_NOSE),
        "eyes_frac": c(PARSER_EYES),
        "mouth_frac": c(PARSER_MOUTH),
        "glasses_frac": c(GLASSES_CLASSES),
        "hair_frac": c(HAIR_CLASSES),
    }


def _square_crop(img: np.ndarray, x: float, y: float, w: float, h: float, margin: float = 0.8, out_size: int = 512):
    H, W = img.shape[:2]
    m = int(round(margin * max(w, h)))
    x0 = max(0, int(np.floor(x)) - m); y0 = max(0, int(np.floor(y)) - m)
    x1 = min(W, int(np.ceil(x + w)) + m); y1 = min(H, int(np.ceil(y + h)) + m)
    ch, cw = y1 - y0, x1 - x0
    side = max(ch, cw)
    crop = img[y0:y1, x0:x1]
    sq = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    sq[oy:oy + ch, ox:ox + cw] = crop
    geo = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "ox": ox, "oy": oy,
           "side": side, "ch": ch, "cw": cw, "k": float(out_size) / float(side)}
    return sq, geo


def landmarks_to_out_polys(lms: list, geo: dict, H: int, W: int) -> dict[str, np.ndarray] | None:
    """把 512 裁剪归一化 landmarks 映射到 768² 输出网格，返回鼻/眼周/嘴凸包。"""
    import cv2
    scale = max(OUT_SIZE / float(H), OUT_SIZE / float(W))
    sh, sw = round(H * scale), round(W * scale)
    h0, w0 = (sh - OUT_SIZE) // 2, (sw - OUT_SIZE) // 2
    k = float(geo["k"])

    def px(lm: Any) -> tuple[float, float]:
        fx = geo["x0"] + (float(lm.x) * 512.0) / k - geo["ox"]
        fy = geo["y0"] + (float(lm.y) * 512.0) / k - geo["oy"]
        return fx * scale - w0, fy * scale - h0

    pts = np.array([px(l) for l in lms], np.float32)

    def hull(idx: list[int]) -> np.ndarray:
        idx = [i for i in idx if 0 <= i < len(pts)]
        if len(idx) < 3:
            return np.zeros((OUT_SIZE, OUT_SIZE), bool)
        p = pts[idx].reshape(-1, 1, 2)
        h = cv2.convexHull(p).astype(np.int32)
        m = np.zeros((OUT_SIZE, OUT_SIZE), np.uint8)
        cv2.fillPoly(m, [h], 1)
        return m.astype(bool)

    return {
        "nose": hull(LM_NOSE),
        "eyes": hull(LM_EYE_L) | hull(LM_EYE_R) | hull(LM_BROW_L) | hull(LM_BROW_R),
        "mouth": hull(LM_MOUTH),
    }


def empty_region_npz(path: Path) -> None:
    z = np.zeros((OUT_SIZE, OUT_SIZE), bool)
    np.savez_compressed(
        path, face=z, face_inner=z, nose=z, eyes=z, mouth=z, contour=z,
        glasses=z, hair=z, hat=z, ears=z, neck_cloth=z,
        _subregion_source=np.array([0], np.uint8),
    )


def save_mask_png(path: Path, mask: np.ndarray) -> None:
    from PIL import Image
    Image.fromarray((np.asarray(mask, bool).astype(np.uint8) * 255), mode="L").save(path, optimize=True)


def save_region_npz(path: Path, masks: dict[str, np.ndarray]) -> None:
    np.savez_compressed(
        path, face=masks["face"].astype(bool), face_inner=masks["face_inner"].astype(bool),
        nose=masks["nose"].astype(bool), eyes=masks["eyes"].astype(bool),
        mouth=masks["mouth"].astype(bool), contour=masks["contour"].astype(bool),
        glasses=masks["glasses"].astype(bool), hair=masks["hair"].astype(bool),
        hat=masks["hat"].astype(bool), ears=masks["ears"].astype(bool),
        neck_cloth=masks["neck_cloth"].astype(bool),
        _subregion_source=masks.get("_subregion_source", np.array([0], np.uint8)),
    )


def viz_overlay(rgb: np.ndarray, masks: dict[str, np.ndarray] | None) -> np.ndarray:
    """768² RGB + 区域叠加（RGB uint8）。"""
    import cv2
    img = cv2.resize(rgb, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA).copy()
    if masks is None:
        return img

    def tint(mask: np.ndarray, color: tuple[int, int, int], alpha: float):
        if mask.any():
            col = np.array(color, np.float32)
            img[mask] = (img[mask].astype(np.float32) * (1 - alpha) + col * alpha).astype(np.uint8)

    tint(masks["face_inner"], (60, 220, 60), 0.28)
    for k, col in (("nose", (255, 210, 0)), ("eyes", (0, 160, 255)), ("mouth", (255, 0, 200))):
        if k in masks:
            tint(masks[k], col, 0.55)
    if "contour" in masks and masks["contour"].any():
        img[masks["contour"].astype(bool)] = (255, 40, 40)
    return img


def draw_tile(rgb: np.ndarray, masks: dict[str, np.ndarray] | None, title: str) -> np.ndarray:
    import cv2
    ov = viz_overlay(rgb, masks)
    ov = cv2.resize(ov, (384, 384), interpolation=cv2.INTER_AREA)
    cv2.rectangle(ov, (0, 0), (383, 383), (0, 255, 0) if masks is not None else (255, 80, 80), 2)
    cv2.putText(ov, title[:60], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return ov


BISENET_TO_CANON = np.array(
    [0, 1, 6, 7, 4, 5, 3, 8, 9, 15, 2, 10, 11, 12, 17, 16, 18, 13, 14], np.uint8)


def _load_ort_session(path: str, threads: int = 4):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


def landmarks_px_to_out_polys(lms_px: np.ndarray, geo: dict, H: int, W: int, lm_size: int = 256):
    """像素坐标 landmarks（lm_size 方形裁剪）→ 768² 网格的鼻/眼周/嘴凸包。"""
    import cv2
    scale = max(OUT_SIZE / float(H), OUT_SIZE / float(W))
    sh, sw = round(H * scale), round(W * scale)
    h0, w0 = (sh - OUT_SIZE) // 2, (sw - OUT_SIZE) // 2
    k = float(geo["k"])
    pts = np.asarray(lms_px[:478, :2], np.float32)

    def to_out(p: np.ndarray) -> np.ndarray:
        fx = geo["x0"] + (p[0] / k) - geo["ox"]
        fy = geo["y0"] + (p[1] / k) - geo["oy"]
        return np.array([fx * scale - w0, fy * scale - h0], np.float32)

    pts = np.stack([to_out(p) for p in pts], axis=0)

    def hull(idx: list[int]) -> np.ndarray:
        idx = [i for i in idx if 0 <= i < len(pts)]
        if len(idx) < 3:
            return np.zeros((OUT_SIZE, OUT_SIZE), bool)
        h = cv2.convexHull(pts[idx].reshape(-1, 1, 2)).astype(np.int32)
        m = np.zeros((OUT_SIZE, OUT_SIZE), np.uint8)
        cv2.fillPoly(m, [h], 1)
        return m.astype(bool)

    return {
        "nose": hull(LM_NOSE),
        "eyes": hull(LM_EYE_L) | hull(LM_EYE_R) | hull(LM_BROW_L) | hull(LM_BROW_R),
        "mouth": hull(LM_MOUTH),
    }


def load_models(args, device: str = "cpu"):
    global MODEL_METHOD
    import cv2
    cv2.setNumThreads(int(os.environ.get("A4_FACE_CV_THREADS", "2")))
    yunet = cv2.FaceDetectorYN.create(
        str(Path(args.models_dir) / "yunet.onnx"), "",
        (2048, 2048), float(args.min_yunet_score), 0.3, 50)
    backend = getattr(args, "parser_backend", "bisenet_onnx")
    parser_path = Path(getattr(args, "parser_model", "") or (Path(args.models_dir) / "faceparser.onnx"))
    lm_path = Path(getattr(args, "landmark_model", "") or (Path(args.models_dir) / "face_landmarks_detector.onnx"))
    if backend == "bisenet_onnx":
        if not parser_path.is_file():
            log(f"⚠️ 缺 BiSeNet ONNX {parser_path}，回退 SegFormer")
            backend = "segformer"
        else:
            parser_sess = _load_ort_session(str(parser_path), int(os.environ.get("A4_FACE_ORT_THREADS", "4")))
            lm_sess = None
            if not args.no_landmarks and lm_path.is_file():
                try:
                    lm_sess = _load_ort_session(str(lm_path), 2)
                except Exception as exc:  # noqa: BLE001
                    log(f"⚠️ ONNX landmark 加载失败: {type(exc).__name__}: {exc}")
            MODEL_METHOD = "yunet-2023mar+bisenet-onnx" + ("+onnx-lm478" if lm_sess is not None else "")
            return {"kind": "bisenet", "parser": parser_sess, "lm": lm_sess, "yunet": yunet}
    # SegFormer / MediaPipe 兜底路径（较慢；批量标注默认走 BiSeNet ONNX）
    import torch
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    torch.set_num_threads(int(os.environ.get("A4_FACE_TORCH_THREADS", "8")))
    proc = SegformerImageProcessor.from_pretrained(args.face_parser)
    model = SegformerForSemanticSegmentation.from_pretrained(args.face_parser).to(device).eval()
    lm = None
    if not args.no_landmarks:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            model_path = str(Path(args.models_dir) / "face_landmarker.task")
            if Path(model_path).is_file():
                opts = mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=model_path),
                    running_mode=mp_vision.RunningMode.IMAGE, num_faces=2,
                    min_face_detection_confidence=0.25,
                    min_face_presence_confidence=0.25,
                    min_tracking_confidence=0.25,
                )
                lm = mp_vision.FaceLandmarker.create_from_options(opts)
        except Exception as exc:  # noqa: BLE001
            log(f"⚠️ FaceLandmarker 不可用，退化到解析子区: {type(exc).__name__}: {exc}")
            lm = None
    MODEL_METHOD = "yunet-2023mar+segformer-b5-celebamask" + ("+mediapipe-lm" if lm is not None else "")
    return {"kind": "segformer", "proc": proc, "model": model, "lm": lm, "yunet": yunet, "device": device}


def parse_candidate(img: np.ndarray, det: np.ndarray, models: dict) -> dict | None:
    """对单个 YuNet 候选做人脸裁剪、分割 + 可选 ONNX landmarks；返回候选记录。"""
    import cv2
    H, W = img.shape[:2]
    x, y, w, h = [float(v) for v in det[:4]]
    conf = float(det[-1])
    if h < MIN_BBOX_PX or w < MIN_BBOX_PX:
        return None
    if h > MAX_BBOX_FRAC * H or w > MAX_BBOX_FRAC * W:
        return {"bbox": [x, y, w, h], "conf": conf, "reject": "bbox_too_large"}
    if models.get("kind") == "bisenet":
        sq, geo = _square_crop(img, x, y, w, h, margin=0.8, out_size=512)
        im = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        im = (im - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        inp = np.ascontiguousarray(im.transpose(2, 0, 1)[None, ...].astype(np.float32))
        out = models["parser"].run(["out"], {"input": inp})[0]
        pred_canon = BISENET_TO_CANON[np.asarray(out).argmax(1)[0].astype(np.uint8)]
        sx = 512.0 / float(geo["side"])
        bx0 = int(round((x - geo["x0"] + geo["ox"]) * sx)); by0 = int(round((y - geo["y0"] + geo["oy"]) * sx))
        bx1 = int(round((x + w - geo["x0"] + geo["ox"]) * sx)); by1 = int(round((y + h - geo["y0"] + geo["oy"]) * sx))
        met = cell_metrics(pred_canon, (bx0, by0, bx1, by1))
        lm_ok = False
        lm_polys = None
        if models.get("lm") is not None:
            try:
                sq2, geo2 = _square_crop(img, x, y, w, h, margin=0.35, out_size=256)
                im2 = cv2.resize(sq2, (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                inp2 = np.ascontiguousarray(im2[None, ...])
                lm_sess = models["lm"]
                lo = lm_sess.run(None, {lm_sess.get_inputs()[0].name: inp2})
                pres = float(np.asarray(lo[1]).reshape(-1)[0])
                lm_arr = np.asarray(lo[0]).reshape(478, 3)
                inside = float(((lm_arr[:, 0] >= -8) & (lm_arr[:, 0] < 264) &
                                (lm_arr[:, 1] >= -8) & (lm_arr[:, 1] < 264)).mean())
                if pres > 0.0 and inside >= 0.90:
                    lm_polys = landmarks_px_to_out_polys(lm_arr, geo2, H, W, lm_size=256)
                    lm_ok = True
            except Exception:
                lm_ok = False
        return {"bbox": [x, y, w, h], "conf": conf, "geo": geo, "metrics": met,
                "pred512": pred_canon, "lm_ok": lm_ok, "lm_polys": lm_polys}
    # SegFormer + MediaPipe fallback
    import torch
    from PIL import Image
    sq, geo = _square_crop(img, x, y, w, h, margin=0.8)
    im_bgr = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_LINEAR)
    im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
    im_pil = Image.fromarray(im_rgb)
    with torch.no_grad():
        inp = models["proc"](images=im_pil, return_tensors="pt")
        if models.get("device", "cpu") != "cpu":
            inp = {k: v.to(models["device"]) for k, v in inp.items()}
        logits = models["model"](**inp).logits
        pred = torch.nn.functional.interpolate(logits, size=(512, 512), mode="bilinear", align_corners=False)
        pred = pred.argmax(1)[0].detach().cpu().numpy().astype(np.uint8)
    sx = 512.0 / float(geo["side"])
    bx0 = int(round((x - geo["x0"] + geo["ox"]) * sx)); by0 = int(round((y - geo["y0"] + geo["oy"]) * sx))
    bx1 = int(round((x + w - geo["x0"] + geo["ox"]) * sx)); by1 = int(round((y + h - geo["y0"] + geo["oy"]) * sx))
    met = cell_metrics(pred, (bx0, by0, bx1, by1))
    lms = None
    lm_polys = None
    if models.get("lm") is not None:
        try:
            import mediapipe as mp
            mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im_rgb))
            res = models["lm"].detect(mpimg)
            if res.face_landmarks:
                lms = res.face_landmarks[0]
                lm_polys = landmarks_to_out_polys(lms, geo, H, W)
        except Exception:
            lms = None
    return {"bbox": [x, y, w, h], "conf": conf, "geo": geo, "metrics": met,
            "pred512": pred, "lm_ok": bool(lms is not None), "lm_polys": lm_polys}


def build_full_class_map(pred512: np.ndarray, geo: dict, H: int, W: int) -> np.ndarray:
    import cv2
    side = int(geo["side"])
    sq = cv2.resize(pred512, (side, side), interpolation=cv2.INTER_NEAREST)
    cls = np.zeros((H, W), np.uint8)
    y0, x0, ch, cw, oy, ox = geo["y0"], geo["x0"], geo["ch"], geo["cw"], geo["oy"], geo["ox"]
    cls[y0:y0 + ch, x0:x0 + cw] = sq[oy:oy + ch, ox:ox + cw]
    return resize_nearest_to_out(cls, H, W)


def temporal_support(cands: list[dict | None]) -> list[int]:
    supports = [0] * len(cands)
    for i, c in enumerate(cands):
        if not c or c.get("reject") or not c.get("basic_ok"):
            continue
        xi, yi, wi, hi = c["bbox"]; ci = (xi + wi / 2, yi + hi / 2); si = max(wi, hi)
        for j in range(max(0, i - TEMPORAL_RADIUS), min(len(cands), i + TEMPORAL_RADIUS + 1)):
            if j == i or not cands[j] or cands[j].get("reject") or not cands[j].get("basic_ok"):
                continue
            xj, yj, wj, hj = cands[j]["bbox"]; cj = (xj + wj / 2, yj + hj / 2); sj = max(wj, hj)
            if si > 0 and 0.5 <= sj / si <= 2.0 and np.hypot(ci[0] - cj[0], ci[1] - cj[1]) <= 0.75 * max(si, sj):
                supports[i] += 1
    return supports


def scene_annotate(scene_path: Path, args, models, qc_overlay_dir: Path) -> tuple[dict, list[dict]]:
    yunet = models["yunet"]
    import cv2
    sjson = json.loads(scene_path.read_text(encoding="utf-8"))
    scene_dir = scene_path.parent
    frames = sjson.get("frames") or []
    scene_name = str(sjson.get("scene_name") or scene_dir.name)
    identity, id_src = identity_from_scene(sjson)
    mask_dir = scene_dir / "face_masks"
    reg_dir = mask_dir / "regions"
    mask_dir.mkdir(parents=True, exist_ok=True)
    reg_dir.mkdir(parents=True, exist_ok=True)

    cands: list[dict | None] = []
    previews: list[np.ndarray] = []
    image_hw: list[tuple[int, int]] = []
    stems: list[str] = []

    for i, fr in enumerate(frames):
        fp = Path(str(fr.get("file_path", "")))
        stems.append(fp.stem)
        img = cv2.imread(str(fp))
        if img is None:
            cands.append(None); previews.append(np.zeros((OUT_SIZE, OUT_SIZE, 3), np.uint8))
            image_hw.append((OUT_SIZE, OUT_SIZE)); continue
        H, W = img.shape[:2]
        image_hw.append((H, W))
        previews.append(cv2.resize(img, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA))
        yunet.setInputSize((W, H))
        try:
            _, faces = yunet.detect(img)
        except Exception:
            faces = None
        best = None
        if faces is not None and len(faces):
            dets = sorted(faces, key=lambda z: float(z[2] * z[3]), reverse=True)[:2]
            if len(dets) > 1:
                # 只对面积接近且不高度重叠的第二候选做解析，避免把阴影/手部误检翻倍耗时。
                a0 = float(dets[0][2] * dets[0][3]); a1 = float(dets[1][2] * dets[1][3])
                xa0, ya0, wa0, ha0 = [float(v) for v in dets[0][:4]]
                xb0, yb0, wb0, hb0 = [float(v) for v in dets[1][:4]]
                ix = max(0.0, min(xa0 + wa0, xb0 + wb0) - max(xa0, xb0))
                iy = max(0.0, min(ya0 + ha0, yb0 + hb0) - max(ya0, yb0))
                iou = (ix * iy) / float(max(1.0, a0 + a1 - ix * iy))
                if a1 < 0.35 * a0 or iou > 0.3:
                    dets = dets[:1]
            parsed = []
            for d in dets:
                c = parse_candidate(img, d, models)
                if c is None:
                    continue
                if c.get("reject"):
                    parsed.append(c); continue
                m = c["metrics"]
                c["basic_ok"] = passes_face_filter(m)
                c["score"] = 3.0 * m["face_frac"] + 6.0 * m["part_frac"] + (0.15 if c["lm_ok"] else 0.0)
                parsed.append(c)
            good = [c for c in parsed if c.get("basic_ok")]
            if good:
                best = max(good, key=lambda c: c["score"])
            else:
                non_rej = [c for c in parsed if not c.get("reject")]
                if non_rej:
                    best = max(non_rej, key=lambda c: c.get("score", 0.0))
                elif parsed:
                    best = parsed[0]
        cands.append(best)

    supports = temporal_support(cands)
    rows: list[dict] = []
    n_acc = 0
    acc_idx: list[int] = []
    for i, c in enumerate(cands):
        accepted = False
        if c and not c.get("reject"):
            m = c["metrics"]
            lm_ok = bool(c.get("lm_ok"))
            sup = supports[i]
            if c.get("basic_ok") and (
                sup >= 2 or (lm_ok and m["face_frac"] >= 0.40 and m["part_frac"] >= 0.025)
            ):
                accepted = True
        stem = stems[i]
        png = mask_dir / f"{stem}.png"
        npz = reg_dir / f"{stem}.npz"
        masks = None
        if accepted:
            n_acc += 1; acc_idx.append(i)
            H, W = image_hw[i]
            cls768 = build_full_class_map(c["pred512"], c["geo"], H, W)
            masks = build_masks_from_classes(cls768, c.get("lm_polys"))
            save_mask_png(png, masks["face_inner"])
            save_region_npz(npz, masks)
        else:
            save_mask_png(png, np.zeros((OUT_SIZE, OUT_SIZE), bool))
            empty_region_npz(npz)
        m = (c or {}).get("metrics") or {}
        bbox = (c or {}).get("bbox") or [0, 0, 0, 0]
        flags = []
        if c is None: flags.append("no_detection")
        elif c.get("reject"): flags.append(str(c["reject"]))
        elif not c.get("basic_ok"): flags.append("parser_filter")
        elif not accepted: flags.append("low_temporal_support")
        if accepted and c.get("lm_ok") is False: flags.append("parser_only_subregions")
        row = {
            "scene": scene_name, "scene_path": str(scene_path), "identity": identity,
            "identity_source": id_src, "frame_idx": i, "stem": stem,
            "accepted": int(accepted), "flags": "|".join(flags),
            "bbox_w": round(float(bbox[2]), 1), "bbox_h": round(float(bbox[3]), 1),
            "face_h_768": round(float(bbox[3]) * OUT_SIZE / float(max(1, image_hw[i][0])), 1),
            "yunet_conf": round(float((c or {}).get("conf", 0.0)), 4),
            "face_frac": round(float(m.get("face_frac", 0.0)), 4),
            "skin_frac": round(float(m.get("skin_frac", 0.0)), 4),
            "part_frac": round(float(m.get("part_frac", 0.0)), 4),
            "nose_frac": round(float(m.get("nose_frac", 0.0)), 4),
            "eyes_frac": round(float(m.get("eyes_frac", 0.0)), 4),
            "mouth_frac": round(float(m.get("mouth_frac", 0.0)), 4),
            "glasses_frac": round(float(m.get("glasses_frac", 0.0)), 4),
            "lm_ok": int(bool((c or {}).get("lm_ok", False))),
            "temporal_support": int(supports[i]),
            "subregion_source": int(masks.get("_subregion_source", np.array([0]))[0]) if masks is not None else 0,
        }
        rows.append(row)

    # 场景 overlay：最多 4 帧（首个/中间/最后 accepted + 最高分 rejected）
    tiles = []
    if acc_idx:
        picks = [acc_idx[0], acc_idx[len(acc_idx) // 2], acc_idx[-1]]
        for k in picks:
            if any(t[0] == k for t in tiles):
                continue
            c = cands[k]
            if c is None:
                continue
            H, W = image_hw[k]
            cls768 = build_full_class_map(c["pred512"], c["geo"], H, W)
            ms = build_masks_from_classes(cls768, c.get("lm_polys"))
            tiles.append((k, ms, f"{identity} f{k} accepted part={c['metrics']['part_frac']:.2f}"))
    rej = [i for i, c in enumerate(cands) if c and not c.get("reject") and c.get("basic_ok") and i not in acc_idx]
    if rej:
        k = rej[0]; c = cands[k]
        tiles.append((k, None, f"{identity} f{k} rejected(support={supports[k]}) part={c['metrics']['part_frac']:.2f}"))
    if tiles:
        import cv2
        tiles = tiles[:4]
        strip = np.concatenate([draw_tile(cv2.cvtColor(previews[k], cv2.COLOR_BGR2RGB), ms, title)
                                for k, ms, title in tiles], axis=1)
        qc_overlay_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(qc_overlay_dir / f"{scene_name}.jpg"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])

    accepted_rows = [r for r in rows if r["accepted"]]
    face_h = [r["face_h_768"] for r in accepted_rows]
    summary = {
        "scene": scene_name, "scene_path": str(scene_path), "identity": identity,
        "identity_source": id_src, "n_frames": len(frames), "n_accepted": n_acc,
        "accepted_frac": round(n_acc / max(1, len(frames)), 4),
        "n_face_h_lt64": int(sum(1 for x in face_h if x < 64)),
        "n_face_h_64_127": int(sum(1 for x in face_h if 64 <= x < 128)),
        "n_face_h_ge128": int(sum(1 for x in face_h if x >= 128)),
        "face_mask_present_frames": len(frames), "region_present_frames": len(frames),
        "has_nonempty_mask": bool(n_acc > 0),
        "method": MODEL_METHOD,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "params": {"min_yunet_score": MIN_YUNET_SCORE, "min_face_frac": MIN_FACE_FRAC,
                   "min_skin_frac": MIN_SKIN_FRAC, "min_part_frac": MIN_PART_FRAC,
                   "min_face_frac_relax": MIN_FACE_FRAC_RELAX,
                   "min_skin_frac_relax": MIN_SKIN_FRAC_RELAX,
                   "temporal_radius": TEMPORAL_RADIUS},
    }
    _write_json(scene_dir / "face_annotation.json", summary)
    return summary, rows


def _load_scene_list(args) -> list[Path]:
    lp = Path(args.list or (Path(args.ue_fs) / "lists" / "train.txt"))
    return [Path(x.strip()) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]


def run_shard(args) -> int:
    qc = Path(args.qc_dir); qc.mkdir(parents=True, exist_ok=True)
    scenes = _load_scene_list(args)
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        scenes = [s for i, s in enumerate(scenes) if i % n == k]
    if args.limit:
        scenes = scenes[:args.limit]
    tag = args.shard.replace("/", "of") if args.shard else "all"
    overlay_dir = qc / "overlays"
    models = load_models(args)
    rows_all = []
    summaries = []
    t0 = time.time(); done = 0
    for sp in scenes:
        if args.skip_existing and (sp.parent / "face_annotation.json").is_file() and not args.overwrite:
            try:
                sm = json.loads((sp.parent / "face_annotation.json").read_text(encoding="utf-8"))
                if sm.get("method") == MODEL_METHOD:
                    summaries.append(sm); done += 1; continue
            except Exception:
                pass
        try:
            sm, rows = scene_annotate(sp, args, models, overlay_dir)
        except Exception as exc:  # noqa: BLE001
            log(f"❌ {sp}: {type(exc).__name__}: {exc}")
            continue
        summaries.append(sm); rows_all.extend(rows); done += 1
        if done % 5 == 0 or done == len(scenes):
            log(f"  [{done}/{len(scenes)}] {sm['scene'][:46]:46s} id={sm['identity']:10s} "
                f"acc={sm['n_accepted']}/{sm['n_frames']} {time.time()-t0:.0f}s")
    csvp = qc / f"frames_shard{tag}.csv"
    keys = ["scene", "identity", "identity_source", "frame_idx", "stem", "accepted", "flags",
            "bbox_w", "bbox_h", "face_h_768", "yunet_conf", "face_frac", "skin_frac", "part_frac",
            "nose_frac", "eyes_frac", "mouth_frac", "glasses_frac", "lm_ok", "temporal_support",
            "subregion_source"]
    with open(csvp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_all:
            w.writerow({k: r.get(k, "") for k in keys})
    _write_json(qc / f"scenes_shard{tag}.json", {"tag": tag, "scenes": summaries,
                                                "n_scenes": len(summaries),
                                                "n_frames": sum(s["n_frames"] for s in summaries),
                                                "n_accepted": sum(s["n_accepted"] for s in summaries)})
    log(f"✅ 清单 [{tag}] scenes={len(summaries)} frames={sum(s['n_frames'] for s in summaries)} "
        f"accepted={sum(s['n_accepted'] for s in summaries)}")
    return 0


def merge_qc(args) -> int:
    qc = Path(args.qc_dir)
    rows = []
    for f in sorted(qc.glob("frames_shard*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            rows.extend(list(csv.DictReader(fh)))
    if not rows:
        log("❌ 找不到 frames_shard*.csv")
        return 1
    keys = list(rows[0].keys())
    with open(qc / "ue_face_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)
    scenes = []
    for f in sorted(qc.glob("scenes_shard*.json")):
        j = json.loads(f.read_text(encoding="utf-8")); scenes.extend(j.get("scenes", []))
    by_id = defaultdict(lambda: {"scenes": 0, "frames": 0, "accepted": 0})
    for s in scenes:
        e = by_id[s["identity"]]
        e["scenes"] += 1; e["frames"] += s["n_frames"]; e["accepted"] += s["n_accepted"]
    acc_rows = [r for r in rows if str(r.get("accepted")) == "1"]
    methods = sorted({str(s.get("method")) for s in scenes if s.get("method")})
    summary = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "method": methods[0] if len(methods) == 1 else "mixed:" + ",".join(methods),
        "methods": methods,
        "n_scenes": len(scenes), "n_frames": len(rows), "n_accepted_frames": len(acc_rows),
        "accepted_frac": round(len(acc_rows) / max(1, len(rows)), 4),
        "n_scenes_with_any_face": int(sum(1 for s in scenes if s.get("n_accepted", 0) > 0)),
        "by_identity": dict(sorted(by_id.items())),
        "face_h_buckets_768": {
            "lt64": int(sum(1 for r in acc_rows if float(r.get("face_h_768", 0)) < 64)),
            "64_127": int(sum(1 for r in acc_rows if 64 <= float(r.get("face_h_768", 0)) < 128)),
            "ge128": int(sum(1 for r in acc_rows if float(r.get("face_h_768", 0)) >= 128)),
        },
        "glasses_frames": int(sum(1 for r in acc_rows if float(r.get("glasses_frac", 0)) > 0.02)),
        "subregion_source_counts": {
            "landmark": int(sum(1 for r in acc_rows if str(r.get("subregion_source")) == "1")),
            "parser": int(sum(1 for r in acc_rows if str(r.get("subregion_source")) == "2")),
            "mixed": int(sum(1 for r in acc_rows if str(r.get("subregion_source")) == "3")),
        },
    }
    _write_json(qc / "annotation_summary.json", summary)
    final_ids = {"wallace", "fei", "zhen", "maria", "rowan"}
    review = [r for r in rows if str(r.get("accepted")) == "1" and
              (str(r.get("lm_ok")) != "1" or str(r.get("subregion_source")) in ("2", "3"))]
    for name, rows_out in (("manual_review_frames.txt", review),
                           ("manual_review_final_test.txt",
                            [r for r in review if str(r.get("identity")) in final_ids])):
        with open(qc / name, "w", encoding="utf-8") as f:
            for r in rows_out:
                f.write(f"{r['scene']}\t{r['stem']}\tid={r['identity']}\tlm={r.get('lm_ok')}\t"
                        f"sub={r.get('subregion_source')}\tsupport={r.get('temporal_support')}\n")
    (qc / "_UE_FACE_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
    log(f"✅ merge: scenes={len(scenes)} frames={len(rows)} accepted={len(acc_rows)} "
        f"({summary['accepted_frac']:.1%}) review_rows={len(review)} → {qc}")
    return 0


def selfcheck() -> int:
    cls = np.zeros((OUT_SIZE, OUT_SIZE), np.uint8)
    cls[300:500, 300:500] = CLS_SKIN
    cls[360:420, 380:420] = CLS_NOSE
    cls[330:350, 340:370] = CLS_L_EYE
    cls[330:350, 430:460] = CLS_R_EYE
    cls[440:470, 360:440] = CLS_L_LIP
    cls[0:100, 0:100] = CLS_HAIR
    m = build_masks_from_classes(cls)
    assert m["face_inner"].sum() == (200 * 200)
    assert m["nose"].sum() == 60 * 40
    assert m["eyes"].sum() == 2 * 20 * 30
    assert m["mouth"].sum() == 30 * 80
    assert m["hair"].sum() == 100 * 100
    assert m["contour"].sum() > 0 and (m["contour"] & ~m["face_inner"]).any()
    a = np.zeros((2048, 2048), bool); a[900:1100, 1000:1200] = True
    b = resize_nearest_to_out(a, 2048, 2048)
    assert b.shape == (OUT_SIZE, OUT_SIZE) and b.any()
    geo = {"x0": 0, "y0": 0, "x1": 512, "y1": 512, "ox": 0, "oy": 0, "side": 512,
           "ch": 512, "cw": 512, "k": 1.0}

    class L:
        def __init__(self, x, y):
            self.x, self.y = x, y

    lms = [L(0.3 + i * 0.002, 0.3 + i * 0.004) for i in range(478)]
    polys = landmarks_to_out_polys(lms, geo, 512, 512)
    assert all(v.shape == (OUT_SIZE, OUT_SIZE) for v in polys.values())
    log("✅ 146b selfcheck OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A4 UE 人脸掩码/子区离线标注")
    ap.add_argument("--ue-fs", default="")
    ap.add_argument("--list", default="")
    ap.add_argument("--qc-dir", default="")
    ap.add_argument("--models-dir", default=os.environ.get("A4_FACE_MODELS", ""))
    ap.add_argument("--face-parser", default="jonathandinu/face-parsing")
    ap.add_argument("--parser-backend", choices=("bisenet_onnx", "segformer"), default="bisenet_onnx")
    ap.add_argument("--parser-model", default="")
    ap.add_argument("--landmark-model", default="")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-landmarks", action="store_true")
    ap.add_argument("--min-yunet-score", type=float, default=MIN_YUNET_SCORE)
    ap.add_argument("--merge-qc", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        return selfcheck()
    if not a.qc_dir:
        raise SystemExit("❌ 需要 --qc-dir")
    if a.merge_qc:
        return merge_qc(a)
    if not a.ue_fs or not Path(a.ue_fs).is_dir():
        raise SystemExit(f"❌ --ue-fs 不存在: {a.ue_fs}")
    if not a.models_dir:
        raise SystemExit("❌ 需要 --models-dir 或 A4_FACE_MODELS")
    return run_shard(a)


if __name__ == "__main__":
    sys.exit(main())
