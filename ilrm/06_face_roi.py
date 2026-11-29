#!/usr/bin/env python3
"""在原图上检测人脸框，供 02_run_inference.py 计算人脸 ROI 指标。

动机：iLRM 这类大场景模型在人物近景上是否"把人画出来"，全图 PSNR 会被大面积
不动的背景稀释（本例背景占 ~85% 面积）。人脸是唯一不可替代的判据。

用 OpenCV 的 YuNet（FaceDetectorYN，228 KB ONNX），不是 Haar——Haar 在本数据上
把鞋/家具误检成人脸（已实测），YuNet 可处理侧脸且误检率低得多。

Env vars:
  CAP_DIR       采集目录（含 images/）
  OUT_JSON      输出 json（默认 <CAP_DIR>/face_boxes.json）
  VIS_DIR       若设置，把框画回图上导出目检
  PAD           外扩比例（默认 0.35，含头发/下颌）
  YUNET         模型路径（默认 ~/model/face/yunet.onnx）
  MIN_SCORE     置信度阈值（默认 0.7）

输出格式（原图像素坐标，取面积最大的脸）:
  {"boxes": {"000_xxx.png": [x, y, w, h], ...}, "scores": {...}}
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

CAP_DIR = os.environ["CAP_DIR"]
OUT_JSON = os.environ.get("OUT_JSON", os.path.join(CAP_DIR, "face_boxes.json"))
VIS_DIR = os.environ.get("VIS_DIR", "")
PAD = float(os.environ.get("PAD", "0.35"))
YUNET = os.path.expanduser(os.environ.get("YUNET", "~/model/face/yunet.onnx"))
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.7"))


def detect(img, score=MIN_SCORE):
    """返回面积最大的脸 (x, y, w, h, score)；全尺寸、0.6、0.4 三档取最大。"""
    H, W = img.shape[:2]
    best = None
    for sc in (1.0, 0.6, 0.4):
        iw, ih = int(W * sc), int(H * sc)
        im = img if sc == 1.0 else cv2.resize(img, (iw, ih), interpolation=cv2.INTER_AREA)
        det = cv2.FaceDetectorYN.create(YUNET, "", (iw, ih), score, 0.3, 5000)
        det.setInputSize((iw, ih))
        _, faces = det.detect(im)
        if faces is None:
            continue
        for f in faces:
            x, y, w, h = (float(v) / sc for v in f[:4])
            s = float(f[-1])
            if best is None or w * h > best[2] * best[3]:
                best = (x, y, w, h, s)
    return best


def filter_boxes(raw, img_sizes, area_tol=(0.35, 3.0), y_range=(0.10, 0.45)):
    """用一致性先验剔除误检。

    YuNet 在本数据上仍会把货架上的玩偶脸（小且深）、地面鞋子（大且靠下）当成脸：
      - 相机高度固定、人坐着不动 → 真脸纵向位置稳定在图上 10%~45%
      - 同一人的脸在不同机位的像素面积不会差 3 倍
    median 只用通过纵向前提的候选估计，避免被误检拉偏。
    """
    cand = {n: r for n, r in raw.items() if r is not None}
    if not cand:
        return {}, {"reason": "no candidate"}
    H_by = img_sizes
    med_pool = [r[2] * r[3] for n, r in cand.items()
                if y_range[0] <= (r[1] + r[3] / 2) / H_by[n][0] <= y_range[1]]
    med = float(np.median(med_pool)) if med_pool else float(np.median([r[2] * r[3] for r in cand.values()]))
    kept, dropped = {}, {}
    for n, r in raw.items():
        if r is None:
            continue
        x, y, w, h, s = r
        yc = (y + h / 2) / H_by[n][0]
        ratio = (w * h) / med
        if not (y_range[0] <= yc <= y_range[1]):
            dropped[n] = f"纵向 y={yc:.0%} 越界"
        elif not (area_tol[0] <= ratio <= area_tol[1]):
            dropped[n] = f"面积比 {ratio:.2f} 偏离中位（疑似玩偶/远景）"
        else:
            kept[n] = r
    return kept, dropped


def main():
    if not os.path.exists(YUNET):
        sys.exit(f"❌ 缺少 YuNet 模型: {YUNET}")
    names = sorted(p.name for p in Path(CAP_DIR, "images").iterdir()
                   if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not names:
        sys.exit("❌ images/ 为空")

    raw, sizes = {}, {}
    for n in names:
        img = cv2.imread(os.path.join(CAP_DIR, "images", n))
        sizes[n] = img.shape[:2]
        raw[n] = detect(img)
        r = raw[n]
        if r is None:
            print(f"  ⚠️ {n}: 未检出")
        else:
            print(f"  · {n}: 原始 [{int(r[0])},{int(r[1])},{int(r[2])},{int(r[3])}] "
                  f"score={r[4]:.3f} y={100 * (r[1] + r[3] / 2) / sizes[n][0]:.0f}%")

    kept, dropped = filter_boxes(raw, sizes)
    print("\n=== 一致性过滤 ===")
    for n, why in dropped.items():
        print(f"  ✗ {n}: {why}")

    boxes, scores = {}, {}
    for n in names:
        if n not in kept:
            boxes[n], scores[n] = None, 0.0
            continue
        x, y, w, h, s = kept[n]
        H, W = sizes[n]
        pad = int(PAD * max(w, h))
        x0, y0 = max(0, int(x) - pad), max(0, int(y) - pad)
        x1, y1 = min(W, int(x + w) + pad), min(H, int(y + h) + pad)
        boxes[n] = [x0, y0, x1 - x0, y1 - y0]
        scores[n] = s

    ok = sum(1 for v in boxes.values() if v)
    print(f"\n最终保留 {ok}/{len(names)}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"boxes": boxes, "scores": scores, "dropped": dropped},
                  f, ensure_ascii=False, indent=2)
    print(f"💾 {OUT_JSON}")

    if VIS_DIR:
        os.makedirs(VIS_DIR, exist_ok=True)
        for n, b in boxes.items():
            img = cv2.imread(os.path.join(CAP_DIR, "images", n))
            if b:
                x, y, w, h = b
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 4)
            dd = cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(VIS_DIR, n.rsplit(".", 1)[0] + ".jpg"), dd)
        print(f"💾 目检图 {VIS_DIR}")


if __name__ == "__main__":
    main()
