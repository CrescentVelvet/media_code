"""Score each phone refinement snapshot with the same held-out cameras as the first frame."""
import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'face9050'))
from measure import analyze, read, studio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--cached-gsplat', action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    for case, boxes in read(HERE.parent / 'face9050/face_boxes.json').items():
        root = args.root / case
        c2w, k, rgb = studio.read_input(root / 'input.bin')
        with np.load(root / 'extra.npz') as e:
            source = (np.concatenate([c2w, e['c2w']]), np.concatenate([k, e['K']]),
                      torch.cat([rgb, studio.tensor(e['rgb']) / 255.]))
        reg = read(root / 'registration.json')
        if [r['frame'] for r in reg] != [h['index'] for h in read(root / 'split.json')['hold']]:
            raise ValueError(f'Unexpected holdout order for {case}')
        for ok in sorted(root.glob('*/ok')):
            folder = ok.parent
            if '_VIEWMORE' not in read(folder / 'record.json')['recipe']:
                continue
            for n in ((80,) if '_ONLY80' in read(folder / 'record.json')['recipe'] else (20, 40, 80)):
                ply = folder / f'refine{n}.ply'
                out = folder / f'step{n}'
                out.mkdir(exist_ok=True)
                digest = hashlib.sha256(ply.read_bytes()).hexdigest()
                if not ((out / 'regions.json').exists() and (out / 'scores.json').exists()
                        and read(out / 'scores.json')['sha256'] == digest):
                    with tempfile.TemporaryDirectory() as tmp:
                        shutil.copyfile(ply, Path(tmp) / 'scene.ply')
                        shutil.copyfile(folder / 'cameras.json', Path(tmp) / 'cameras.json')
                        analyze(Path(tmp), source, out, boxes, reg)
                rows = read(out / 'regions.json')
                print(case, folder.name, n, *(round(np.mean([r[key] for r in rows]), 4)
                                              for key in ('full', 'face')), flush=True)


if __name__ == '__main__':
    main()
