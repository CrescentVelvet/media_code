"""Audit the device pipeline, join held-out scores, and separate tap and preview timing."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def collect(root, row):
    case, key = row['case'], row['run']
    folder = root/case/key
    t, r = read(folder/'training.json'), read(folder/'record.json')
    flags = r['recipe'].split('_')
    preview = 'ENC' in flags
    paired = 'DQS' in flags
    steps = int(row['steps'])
    quality = read(folder/'im_quality.json')['views']
    if not (r['id'] == (folder/'ok').read_text().strip() and r['cameras'] == 40
            and r['sh'] == 3 and t['vkTrainComplete'] and not t['vkTrainFallback']
            and not t['vkTrainOverflow'] and not t['earlyStop'] and t['imScored'] == 40
            and t['viewPasses'] == 2*steps and t['steps'] == t['vkSteps'] == steps
            and t['gpuEvents'] == len(t['vkGrowth']) == 26 and t['gpuDensity']
            and int(row['points']) == r['splats'] == t['numSplats']
            and r['peak'] <= t['liveLimit'] and r['firstFrameMs'] >= r['totalMs']
            and sorted(x['view'] for x in quality) == list(range(40))):
        raise ValueError(f'Invalid device result {folder}')
    if t['gpuPair'] != (steps if paired else steps - 20):
        raise ValueError(f'Partial pair schedule {folder}')
    if 'PRIME' in flags and not t.get('pipelineReused'):
        print('Pipeline miss', case, key)
    for score in quality:
        grid = score['mseGrid']
        if not (t['lowSteps'] < score['step'] <= steps and len(grid) == 192
                and all(math.isfinite(v) and v >= 0 for v in grid)
                and abs(-10*math.log10(max(mean(grid), 1e-12))-score['psnr']) < .001):
            raise ValueError(f'Invalid quality grid {folder}')
    review, front = r.get('reviewMs', 0), r.get('preparedPoseMs', 0)
    if preview != (review > 0) or (preview and 'SERIAL' not in flags) != (front > 0):
        raise ValueError(f'Unexpected preview/preparation {folder}')
    if read(folder/'scores.json')['sha256'] != hashlib.sha256((folder/'scene.ply').read_bytes()).hexdigest():
        raise ValueError(f'Stale PLY {folder}')
    return dict(case=case, run=key, steps=steps, cap=t['liveLimit'], points=t['numSplats'],
                quarter=t['quarterSteps'], high=steps-t['lowSteps'], pairs=t['gpuPair'],
                density=t['gpuEvents'], pipelineHit=int(t.get('pipelineReused', False)),
                pipelineMs=t.get('pipelinePrepMs', 0), initMs=t['vkTrainInitMs'],
                reviewMs=review or '', prepPoseMs=front or '', frontMs=r['frontMs'],
                gpuMs=t['vkTrainSegGpuMs'], firstMs=r['firstFrameMs'],
                fromRawMs=review+r['firstFrameMs'] if preview else '',
                full=row['full'], face=row['face'], ssim=row['ssim'], faceBad=row['faceBad'],
                recipe=r['recipe'].split('_DUMP_INPUT')[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    root = args.root
    with (root/'summary.csv').open(encoding='utf8') as f:
        rows = [collect(root, x) for x in csv.DictReader(f) if (root/x['case']/x['run']/'ok').exists()]
    expected = {(p.parents[1].name, p.parent.name) for p in root.glob('*/*/ok')}
    if not rows or len(rows) != len(expected) or expected != {(x['case'], x['run']) for x in rows}:
        raise ValueError('Run measure.py first to update all completed runs')
    by_run = {}
    for row in rows:
        by_run.setdefault(row['run'], []).append(row)
    for key, data in sorted(by_run.items()):
        if sorted(x['case'] for x in data) != ['004', '034', '037']:
            raise ValueError(f'Incomplete scenes for {key}')
        print(key, *(round(mean(float(x[k] or 0) for x in data), 4)
                     for k in ('firstMs', 'fromRawMs', 'initMs', 'gpuMs', 'full', 'face', 'ssim')))
    with (root/'per_view.csv').open(encoding='utf8') as f:
        views = [x for x in csv.DictReader(f) if x['run'] in by_run]
    for row in rows:
        case, key = row['case'], row['run']
        frames = [v for v in views if v['case'] == case and v['run'] == key]
        wanted = [x['frame'] for x in read(root/case/'registration.json')]
        if (len(frames) != 5 or [int(v['frame']) for v in frames] != wanted
                or any(not math.isclose(mean(float(v[k]) for v in frames), float(row[k]), abs_tol=1e-4)
                       for k in ('full', 'face'))):
            raise ValueError(f'Invalid held-out scores {case}/{key}')
    with (root/'balanced.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    with (root/'views.csv').open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=views[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(views)


if __name__ == '__main__':
    main()
