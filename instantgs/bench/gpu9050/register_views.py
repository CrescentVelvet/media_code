"""Register five unused raw frames against the fixed Studio input cameras (no trained PLY)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def raw_image(raw, i):
    return np.fromfile(raw/f'raw_{i:04d}.rgb', np.uint8, offset=16).reshape(1008, 1008, 3)


def downsample(image):
    sums = image.reshape(336, 3, 336, 3, 3).sum((1, 3))
    return ((sums+4)//9).astype('u1')


def pose(raw, frames, target, cams, intr, *, dense=False):
    # Use tracks in the nearest registered images bracketing the target.
    b = int(np.searchsorted(frames, target))
    a = b-1
    if a < 0 or b >= len(frames) or target in frames:
        raise ValueError('Expected a held-out interpolation frame')
    image = raw_image(raw, target)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # Low-texture objects may need more candidates. Keep the same geometric tests.
    limits = (8000, .0005, 3) if dense else (2400, .004, 6)
    corners = cv2.goodFeaturesToTrack(gray, *limits)
    if corners is None:
        raise RuntimeError(f'No trackable corners for frame {target}')
    good = np.ones(len(corners), bool)
    coords, projections = [], []
    for i in [a, b]:
        ref = cv2.cvtColor(raw_image(raw, frames[i]), cv2.COLOR_RGB2GRAY)
        p, s, _ = cv2.calcOpticalFlowPyrLK(gray, ref, corners, None, maxLevel=4)
        back, t, _ = cv2.calcOpticalFlowPyrLK(ref, gray, p, None, maxLevel=4)
        good &= (s & t).ravel().astype(bool) & (np.linalg.norm(back-corners, axis=2).ravel() < .75)
        coords.append((p[:, 0]+.5)/3)
        projections.append(intr[i] @ np.linalg.inv(cams[i])[:3])
    pts = cv2.triangulatePoints(*projections, *(x[good].T for x in coords)).T
    valid = np.abs(pts[:, 3]) > 1e-7
    xyz = pts[:, :3]/np.where(valid, pts[:, 3], 1)[:, None]
    for p, uv in zip(projections, coords):
        h = xyz @ p[:, :3].T + p[:, 3]
        valid &= (h[:, 2] > 0) & (np.linalg.norm(h[:, :2]/h[:, 2:] - uv[good], axis=1) < .6)
    xyz = xyz[valid].astype('f8')
    obs = ((corners[:, 0][good][valid]+.5)/3).astype('f8')
    w = (target-frames[a])/(frames[b]-frames[a])
    k = intr[a]*(1-w)+intr[b]*w
    ok, r, t, ids = cv2.solvePnPRansac(xyz, obs, k, None, iterationsCount=500,
                                       reprojectionError=.8, confidence=.999)
    if not ok or len(ids) < 50:
        raise RuntimeError(f'Insufficient inliers for frame {target}: {0 if ids is None else len(ids)}/{len(xyz)}')
    ii = ids.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[ii], obs[ii], k, None, r, t)
    residuals = np.linalg.norm(cv2.projectPoints(xyz[ii], r, t, k, None)[0][:, 0]-obs[ii], axis=1)
    w2c = np.eye(4)
    w2c[:3, :3], w2c[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    info = dict(frame=target, left=frames[a], right=frames[b], tracks=len(xyz),
                inliers=len(ii), medianPx=float(np.median(residuals)))
    if dense:
        info['dense'] = True
    print(info)
    return np.linalg.inv(w2c), k, downsample(image), info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('raw', type=Path)
    p.add_argument('--baseline', default='Z1', choices=['Z1', 'B1'], help='Reference run for input IDs')
    args = p.parse_args()
    cv2.setRNGSeed(9050)
    frames = json.loads((args.root/args.baseline/'front.json').read_bytes())['igsFrames']
    data = (args.root/'input.bin').read_bytes()
    cameras = np.frombuffer(data, '<f4', 40*27, 20).reshape(40, 27)
    cams = cameras[:, :16].reshape(40, 4, 4).astype('f8')
    intr = cameras[:, 16:25].reshape(40, 3, 3).astype('f8')
    gt = np.frombuffer(data, 'u1', 40*336*336*3, 20+40*108).reshape(40, 336, 336, 3)
    for i, f in enumerate(frames):
        np.testing.assert_array_equal(gt[i], downsample(raw_image(args.raw, f)))
    values = [pose(args.raw, frames, f, cams, intr) for f in [11, 31, 50, 71, 85]]
    extr, k, rgb, info = zip(*values)
    np.savez(args.root/'extra.npz', c2w=extr, K=k, rgb=rgb)
    (args.root/'registration.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    main()
