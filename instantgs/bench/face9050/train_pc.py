"""Train upstream InstantGS on fixed Studio cameras, save standard SH3 PLYs."""
import argparse
import importlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import cv2
import numpy as np
from plyfile import PlyData, PlyElement

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
hybrid = importlib.import_module("10_hybrid_prepare")
standard = importlib.import_module("09_ply_to_standard")
mobile = importlib.import_module("18b_convert_mobile_input")

QUALITY = """--batch_sizes 8 2 --batch_size_until_iter 900 --res_downscales 8 4 2
--res_downscale_until_iter 400 500 750 --sh_degree_iterations 50 150 300
--structure_densification_interval 100 --densify_until_iter 900
--prune_iterations 400 450 500 550 600 650 700 750 800 850 900 950 1000
--prune_min_opacity 0.01 --optimizer_prune_fraction 0.1 --lambda_opacity_entropy 0.001
--densify_grad_consistency_threshold_mult 1.15 --structure_child_scale_power 0.5
--densify_child_shrink 0.2 --densify_child_opacity_scale 0.5 --position_lr_final 0.000001
--scaling_lr_init 0.02 --scaling_lr_final 0.005 --lambda_l2 15""".split()


def scene(src, dest, side):
    data = (src/'input.bin').read_bytes()
    magic, n, m, w = struct.unpack_from('<8siii', data)
    if (magic, n, w) != (b'IGSINP01', 40, 336):
        raise ValueError('Expected 40 Studio cameras at 336px')
    table = np.frombuffer(data, '<f4', n*27, 20).reshape(n, 27)
    poses = table[:, :16].reshape(-1, 4, 4).astype(float)
    intr = table[:, 16:25].reshape(-1, 3, 3).astype(float)
    np.testing.assert_allclose(intr, np.broadcast_to(intr[0], intr.shape))
    images = np.frombuffer(data, 'u1', n*w*w*3, 20+n*108).reshape(n, w, w, 3)
    points = np.frombuffer(data, '<f4', m*3, 20+n*108+n*w*w*3).reshape(m, 3)
    frames, cams = [], []
    d = dest/'images'
    d.mkdir(parents=True, exist_ok=True)
    scale = side/w
    clip = json.loads((src/'split.json').read_bytes())['clip']
    for i, rgb in enumerate(images):
        cams.append(dict(c2w=poses[i].ravel().tolist(), K=intr[i].ravel().tolist(), width=w, height=w))
        if side == 1008:
            raw = np.fromfile(src/clip/'raw'/f'raw_{i:04d}.rgb', 'u1', offset=16).reshape(side, side, 3)
            np.testing.assert_equal((raw.reshape(w, 3, w, 3, 3).sum((1, 3))+4)//9, rgb)
            rgb = raw
        # Upstream assumes the principal point is at image centre. Translate
        # training pixels only; all evaluation uses the original camera rays.
        fx, fy, cx, cy = intr[i][[0, 1, 0, 1], [0, 1, 2, 2]]*scale
        warp = np.array([[1., 0, side/2-cx], [0., 1, side/2-cy]])
        rgb = cv2.warpAffine(rgb, warp, (side, side), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        name = f'{i:02d}.png'
        if not cv2.imwrite(str(d/name), rgb[:, :, ::-1]):
            raise IOError(d/name)
        frames.append(dict(file_path=name, w=side, h=side, fx=fx, fy=fy, cx=side/2, cy=side/2))
    colors = mobile.sample_point_colors(points, cams, images, w)
    hybrid.write_colmap_scene(dest, d, frames, poses, 1.)
    hybrid.write_points3d_bin(dest/'sparse/0/points3D.bin', points, colors)
    return cams


def export(model, out):
    cloud = out/'standard.ply'
    if not standard.convert(str(model), str(cloud)):
        raise ValueError('Expected quantized InstantGS SH')
    s = PlyData.read(cloud)['vertex'].data
    zeros = [(k, '<f4') for k in ['nx', 'ny', 'nz']]
    fields = [(k, '<f4') for k in s.dtype.names]
    padded = np.zeros(len(s), dtype=fields[:3]+zeros+fields[3:])
    for f in s.dtype.names:
        padded[f] = s[f]
    PlyData([PlyElement.describe(padded, 'vertex')], byte_order='<').write(out/'scene.ply')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('--repo', type=Path, default=Path.home()/'repos/InstantGS')
    p.add_argument('--cases', nargs='+', default=['004', '034', '037'])
    p.add_argument('--runs', nargs='+', default=['PC1000', 'PC1600', 'PC1008'])
    args = p.parse_args()
    repo = args.repo.resolve()
    print('upstream', subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD']).decode())
    cv2.setNumThreads(2)
    for name in args.cases:
        for run in args.runs:
            size, steps = {'PC1000': (336, 1000), 'PC1600': (336, 1600), 'PC1008': (1008, 1600)}[run]
            out = args.root.resolve()/name/run
            if (out/'ok').is_file() and (out/'upstream_cameras.json').is_file():
                continue
            out.mkdir(parents=True, exist_ok=True)
            src = out.parent/f'centered{size}'
            cams = scene(args.source/name, src, size)
            model = out/f'point_cloud/iteration_{steps}/point_cloud.ply'
            if not model.exists():
                cmd = [sys.executable, '-u', 'train.py', '-s', str(src), '-m', str(out),
                       '--iterations', str(steps), '--compact_box_mult', '0.25', '--lambda_dssim', '0.65',
                       '--resolution', str(size)] + (QUALITY if steps == 1600 else [])
                print(name, run, flush=True)
                with (out/'train.log').open('w') as f:
                    subprocess.run(cmd, cwd=repo, stdout=f, stderr=subprocess.STDOUT, check=True)
            if (out/'cameras.json').is_file() and not (out/'upstream_cameras.json').exists():
                (out/'cameras.json').rename(out/'upstream_cameras.json')
            (out/'cameras.json').write_text(json.dumps(dict(cameras=cams)))
            export(model, out)
            (out/'ok').write_text('PC')


if __name__ == '__main__':
    main()
