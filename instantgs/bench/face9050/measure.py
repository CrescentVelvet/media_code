"""Re-score the same SH3 models on reference-only face boxes and fixed holdouts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'im9050'), str(HERE.parent/'gpu9050')]
import score_studio as studio
from collect_results import check_dump, read


def analyze(folder, source, out, boxes, registration):
    def capture(pred, rgb, hold):
        if hold != list(range(40, 45)):
            raise ValueError('Expected exactly 5 independent holdouts')
        rows = []
        for j, i in enumerate(hold):
            image = pred[i].cpu().numpy()
            gt = rgb[i].cpu().numpy()
            mse = ((image.astype('f8')-gt)**2).mean(-1)
            x, y, r, b = boxes[j]
            face = np.zeros_like(mse, dtype=bool)
            face[y:b, x:r] = True
            if face.sum() != (b-y)*(r-x) or not face.any():
                raise ValueError('Invalid reference region')
            def db(a):
                return -10*np.log10(max(1e-12, a.mean()))
            face_err = np.abs(image-gt).mean(2)[face]
            row = dict(frame=registration[j]['frame'], full=db(mse), face=db(mse[face]),
                       other=db(mse[~face]), faceArea=face.mean(), faceSSE=mse[face].sum(),
                       totalSSE=mse.sum(), rightSSE=mse[:, 202:].sum(),
                       faceBad=100*np.mean(face_err > 32/255))
            rows.append(row)
            np.save(out/f'mse_{i}.npy', mse.astype('f4'))
        (out/'regions.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
    studio.score(folder, *source, previews=True, report_dir=out, inspect=capture)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('root', type=Path)
    p.add_argument('--mixed', action='store_true',
                   help='Also accept explicit SH1/SH2 and budget-limited Studio presets')
    p.add_argument('--adaptive-pairs', action='store_true',
                   help='Allow a complete bounded KF2 training run with an adaptive budget')
    p.add_argument('--cached-gsplat', action='store_true')
    p.add_argument('--force', action='store_true')
    args = p.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    metrics, per_view = [], []
    for case, boxes in read(HERE/'face_boxes.json').items():
        old, root = args.baseline/case, args.root/case
        c2w, k, rgb = studio.read_input(root/'input.bin')
        with np.load(root/'extra.npz') as e:
            source = np.concatenate([c2w, e['c2w']]), np.concatenate([k, e['K']]), torch.cat([rgb, studio.tensor(e['rgb'])/255.])
        split = read(old/'split.json')
        registration = read(root/'registration.json')
        if [x['frame'] for x in registration] != [x['index'] for x in split['hold']]:
            raise ValueError('Unexpected holdout order')
        runs = [old/n for n in ['B1', 'M1', 'D1', 'A1']]
        runs.extend(sorted(f.parent for f in root.glob('*/ok')))
        for folder in runs:
            pc = folder.name.startswith('PC')
            before = folder.name.endswith('Raw')
            out = root/folder.name
            out.mkdir(exist_ok=True)
            if not pc:
                t, r = read(folder/'training.json'), read(folder/'record.json')
                # Timed preset stops after a final prune outside the regular schedule.
                timed = folder.name == 'Q480' or (args.mixed and r['recipe'].startswith('QP480_'))
                degree = t['shDegree']
                if args.mixed:
                    if (degree not in (1, 2, 3) or r['sh'] != degree or
                            f'SH{degree}' not in r['recipe'].split('_')):
                        raise ValueError(f'SH recipe mismatch: {folder}')
                    if degree < 3:
                        body = (folder/'scene.ply').read_bytes().split(b'end_header\n', 1)[1]
                        coeff = np.frombuffer(body, '<f4').reshape(-1, 62)[:, 9:54].reshape(-1, 3, 15)
                        stop = (degree+1)**2-1
                        if np.any(coeff[:, :, stop:]) or not np.any(coeff[:, :, stop-1]):
                            raise ValueError(f'Invalid higher SH padding: {folder}')
                if timed and (t['requestedSteps'] != 480 or t['steps'] > 480 or t['stopMs'] != 8800):
                    raise ValueError('Unexpected time budget')
                adaptive = args.adaptive_pairs and ('_AUTOPAIR' in r['recipe'] or '_VCOUNT' in r['recipe'])
                if adaptive and not (t['requestedSteps'] == 900 and t.get('fullTrainViews', t['trainViews']) == t['imScored']
                        and 30 <= t['trainViews'] <= 40 and t['plannedSteps'] <= 900
                        and t['lowSteps']+t['imScored'] <= t['steps'] <= t['plannedSteps']
                        and t['earlyStop'] == (t['steps'] < 900)):
                    raise ValueError(f'Unexpected KF2 schedule: {folder}')
                reference = args.adaptive_pairs and t['requestedSteps'] in (720,740) and '_KF2' not in r['recipe']
                if reference and (t['steps']!=t['requestedSteps'] or t['imScored']!=40):
                    raise ValueError(f'Unexpected fixed-budget reference: {folder}')
                if adaptive or reference:
                    # Some split, prune and reset ticks coincide. Rebuild the
                    # union of the clocks instead of assuming 26 dispatches.
                    cap = t['plannedSteps']
                    ticks = set(range(cap//10,3*cap//4+1,cap//25))
                    ticks.update(range(cap//5,4*cap//5,cap//5))
                    ticks.update(range(cap//20+cap//5,cap,cap//5))
                    ticks.update([cap//4,cap//2,3*cap//4,t['steps']])
                    if [x['step'] for x in t['vkGrowth']] != sorted(ticks):
                        raise ValueError(f'Unexpected density clock: {folder}')
                if not (r['source'] == split['clip'] and r['cameras'] == 40 and (degree == 3 or args.mixed)
                        and t['pairViews'] and t['viewPasses'] == 2*t['steps'] and t['gpuDensity']
                        and t['densityControl'] and (timed or adaptive or not t['earlyStop'])
                        and t['gpuEvents'] == (len(ticks) if adaptive or reference else 26 + int(timed and t['earlyStop'])) and t['vkTrainComplete']
                        and t['vkSteps'] == t['steps'] and not t['vkTrainFallback'] and not t['vkTrainOverflow']):
                    raise ValueError(folder)
                check_dump(folder.name, (root/'input.bin').read_bytes(), (folder/'input.bin').read_bytes())
            digest = hashlib.sha256((folder/'scene.ply').read_bytes()).hexdigest()
            if (args.force or not (out/'regions.json').exists() or not (out/'scores.json').exists()
                    or read(out/'scores.json')['sha256'] != digest):
                analyze(folder, source, out, boxes, registration)
            scores, regions = read(out/'scores.json'), read(out/'regions.json')
            if folder.parent == old:
                np.testing.assert_allclose(scores['perViewPsnr'], read(folder/'scores.json')['perViewPsnr'], atol=1e-4)
            np.testing.assert_allclose(scores['heldPsnr'], np.mean([x['full'] for x in regions]), atol=1e-4)
            if pc:
                cfg = read(folder/'config.json')
                steps = 1000 if folder.name == 'PC1000' else 1600
                side = 1008 if folder.name == 'PC1008' else 336
                if (cfg['iterations'] != steps or cfg['resolution'] != side or cfg['eval']
                        or cfg['batch_sizes'] != ([4, 2] if steps == 1000 else [8, 2])
                        or len(read(folder/'upstream_cameras.json')) != 40):
                    raise ValueError(f'PC training protocol mismatch: {folder}')
                stats, = read(folder/'results.json').values()
                if stats['gaussian_number'] != scores['points']:
                    raise ValueError('PC vertex count mismatch')
            keys = dict(case=case, run=folder.name)
            for row in regions:
                per_view.append(dict(**keys, **{k: round(v, 7) for k, v in row.items()}))
            values = dict(steps=steps if pc else t['steps'],
                          firstMs='' if pc or before else r['firstFrameMs'], pcTrainSec=round(stats['train_time_sec'], 4) if pc else '',
                          high='' if pc else t['steps']-t['lowSteps'], points=scores['points'],
                          detections='' if pc else t.get('faceViews', 0), detectMs='' if pc else t.get('faceMs', 0),
                          filtered='' if pc or before else t.get('floatersRemoved', 0),
                          capped='' if pc or before else t.get('scaleLimited', 0),
                          postMs='' if pc or before else t.get('scaleMs', 0)+t.get('floaterMs', 0),
                          train=scores['trainPsnr'], full=scores['heldPsnr'], ssim=scores['heldSsim'],
                          face=np.mean([v['face'] for v in regions]), faceBad=np.mean([v['faceBad'] for v in regions]))
            metrics.append(dict(**keys, **{k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()}))
    for name, rows in [('summary', metrics), ('per_view', per_view)]:
        with (args.root/f'{name}.csv').open('w', encoding='utf8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
