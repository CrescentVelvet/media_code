"""Prepare 40 Studio AR frames or register 5 independent interpolation images."""
import argparse
import json
from pathlib import Path
import struct
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'gpu9050'))
from register_views import downsample, pose, raw_image


def prepare(source, out, name):
    scene, = source.glob(name+'-*')
    prepare_scene(scene, out, name)


def prepare_scene(scene, out, name):
    path = scene/'src_data'
    # Several trajectory rows can share an image timestamp. Visit each file once.
    files = {int(f.stem): f for f in (path/'images').glob('*.jpg')}
    rows = {}
    for r in np.loadtxt(path/'traj_full.txt', skiprows=1):
        stamp = int(r[1])
        if stamp in files:
            rows.setdefault(stamp, r)
    ids = sorted(rows)
    train = np.linspace(0, len(ids)-1, 40).round().astype(int)
    test = [(train[j]+train[j+1])//2 for j in (4, 12, 19, 27, 35)]
    if len(set(train).union(test)) != 45:
        raise ValueError('Need 40 training and 5 distinct interior frames')
    clip_id = 't'+str(1798649000000+int(name))
    clip = out/clip_id
    raw = clip/'raw'
    raw.mkdir(parents=True, exist_ok=True)
    local = out/'registration_raw'
    local.mkdir(exist_ok=True)
    meta = bytearray(struct.pack('<4I', 0x4d52414c, 1, 40, 0))
    split = dict(clip=clip_id, available=len(ids), train=[], hold=[])
    for j, index in enumerate([*train, *test]):
        stamp = ids[index]
        r = rows[stamp]
        im = cv2.imread(str(files[stamp]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        h, w = im.shape[:2]
        if [w, h] != list(r[6:8]) or h < w or w < 1008:
            raise ValueError(f'Unexpected image dimensions {w}x{h}')
        top = (h-w)//2
        square = cv2.resize(im[top:top+w], (1008, 1008), interpolation=cv2.INTER_AREA)
        data = struct.pack('<4I', 0x31424752, 1008, 1008, 3)+square[:, :, ::-1].tobytes()
        (local/f'raw_{index:04d}.rgb').write_bytes(data)
        split['hold' if j >= 40 else 'train'].append(dict(index=int(index), stamp=stamp))
        if j >= 40:
            continue
        (raw/f'raw_{j:04d}.rgb').write_bytes(data)
        if j == 0:
            cv2.imwrite(str(clip/'cover.png'), cv2.resize(square, (336, 336), interpolation=cv2.INTER_AREA))
        # traj_full stores world-to-camera XYZW and translation, not the camera centre.
        x, y, z, a = r[11:15]/np.linalg.norm(r[11:15])
        rot = np.array([[1-2*y*y-2*z*z, 2*(x*y-z*a), 2*(x*z+y*a)],
                        [2*(x*y+z*a), 1-2*x*x-2*z*z, 2*(y*z-x*a)],
                        [2*(x*z-y*a), 2*(y*z+x*a), 1-2*x*x-2*y*y]])
        c2w = np.eye(4)
        c2w[:3, :3] = rot.T
        c2w[:3, 3] = -rot.T @ r[8:11]
        fx, fy, cx, cy = r[2:6]
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        kres = np.array([[1, 0, 0], [0, 1, -top], [0, 0, 1]]) @ k
        kres[:2] *= 1008/w
        meta.extend(struct.pack('<id3i39fI', j, stamp/1e6, 0, w, h, *c2w.flat,
                                *kres.flat, *([0]*5), *k.flat, 7))
    (clip/'ar_frames_meta.bin').write_bytes(meta)
    record = dict(id=clip_id, title='Studio '+name, made=int(clip_id[1:]), count=40, valid=40,
                  span=0, lateral=0, duration=round((ids[-1]-ids[0])/1e6), video=False, samples=40)
    (clip/'record.json').write_text(json.dumps(record), encoding='utf8')
    (out/'split.json').write_text(json.dumps(split, indent=2)+'\n', encoding='utf8')
    print(name, clip_id, len(ids), test)


def register(out, reference='B1', dense_frames=()):
    data = ((out if reference=='B1' else out/reference)/'input.bin').read_bytes()
    magic, n, points, side = struct.unpack_from('<8siii', data)
    if (magic, n, side) != (b'IGSINP01', 40, 336) or points < 24:
        raise ValueError('Missing poses or landmarks')
    raw = out/'registration_raw'
    split = json.loads((out/'split.json').read_bytes())
    order = json.loads((out/reference/'front.json').read_bytes())['igsFrames']
    if sorted(order) != list(range(40)):
        raise ValueError('Expected 40 unique source cameras')
    frames = [split['train'][i]['index'] for i in order]
    hold = [f['index'] for f in split['hold']]
    if frames != sorted(frames) or len(set(frames+hold)) != 45:
        raise ValueError('Unexpected camera order or test overlap')
    cameras = np.frombuffer(data, '<f4', 40*27, 20).reshape(40, 27)
    cams = cameras[:, :16].reshape(40, 4, 4).astype('f8')
    intr = cameras[:, 16:25].reshape(40, 3, 3).astype('f8')
    gt = np.frombuffer(data, 'u1', 40*336*336*3, 20+40*108).reshape(40, 336, 336, 3)
    for i, f in enumerate(frames):
        np.testing.assert_array_equal(gt[i], downsample(raw_image(raw, f)))
    cv2.setRNGSeed(9050)
    values = [pose(raw, frames, i, cams, intr, dense=i in dense_frames) for i in hold]
    extr, k, rgb, info = zip(*values)
    np.savez(out/'extra.npz', c2w=extr, K=k, rgb=rgb)
    (out/'registration.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--register', action='store_true', help='After retrieving B1 and input.bin')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for case in args.cases:
        if args.register:
            register(args.root/case)
        else:
            prepare(args.source, args.root/case, case)
