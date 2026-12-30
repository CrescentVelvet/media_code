"""Check 40-view Studio GPU-01..05 runs, then export numeric results and sampled counters."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def check(test, reason):
    if not test:
        raise ValueError(reason)


def collect(folder, base):
    record = read(folder/'record.json')
    t = read(folder/'training.json')
    score = read(folder/'scores.json')
    recipe = record['recipe']
    name = folder.name
    check(recipe.startswith(base['recipe']) and base['recipe'].endswith('_IM01_IM02'),
          f'{name} training configuration changed')
    suffix = recipe[len(base['recipe']):]
    flags = suffix.split('_')[1:]
    allowed = {'TRACE', 'GPU02', 'GPU03', 'TC64', 'TC256', 'GPU04', 'UNIQUE', 'GPU05'}
    check(not suffix or (suffix.startswith('_') and set(flags) <= allowed), f'{name} unknown switches')
    check(base['source'] == record['source'] and record['mode'] == 1, name)
    check(read(folder/'front.json')['igsFrames'] == base['ids'], f'{name} different frames')
    check(record['cameras'] == t['seedViews'] == t['numPosedViews'] == 40, name)
    check(record['points'] == 598 and record['sh'] == t['shDegree'] == 3, name)
    check(t['pairViews'] and t['vkGroupedSH'] and t['shStart'] == 35, name)
    check(t['requestedSteps'] == record['steps'] == t['steps'] == t['vkSteps'] == 1000, name)
    check(t['densityControl'] and t['gpuDensity'] and t['densityMode'] == 1 and t['lateGrowth']
          and t['gpuEvents'] == 26 and t['peakLive'] == 120000, f'{name} density')
    check(t['vkTrainComplete'] and not t['vkTrainFallback'] and not t['vkTrainOverflow'], name)
    check(t['imScored'] == 40 and t['imPacked'] and t['imTargetUploads'] == 3, name)
    check(len(read(folder/'im_quality.json')['views']) == 40, name)
    check(score['points'] == t['numSplats'] == record['splats'] and score['hold'] == list(range(40, 45)),
          f'{name} incomplete rendering')
    check(score['sha256'] == hashlib.sha256((folder/'scene.ply').read_bytes()).hexdigest(), name)
    for metric in ('Psnr', 'Ssim'):
        values = score['perView'+metric]
        check(len(values) == 45 and all(math.isfinite(v) for v in values), f'{name} invalid {metric}')
        for group, views in (('train', values[:40]), ('held', values[40:])):
            check(abs(sum(views)/len(views) - score[group+metric]) < 1e-5, f'{name} {group} {metric}')
    check(t.get('gpuPair', 0) == (980 if '_GPU02' in recipe else 0), f'{name} pair')
    cut = 0 if '_GPU03' not in recipe else 64 if '_TC64' in recipe else 256 if '_TC256' in recipe else 128
    check(t.get('gpuTile', 0) == cut, name)
    check(t.get('gpuReduce', 0) == (4 if '_GPU04' in recipe else 1 if '_UNIQUE' in recipe else 0), name)
    check(t.get('gpuMemory', 128) == (80 if '_GPU05' in recipe else 128), name)
    phases = t['vkPhases']
    check([(p['side'], p['steps']) for p in phases] == [(84, 500), (168, 300), (336, 200)], name)
    trace = []
    if '_TRACE' in recipe:
        check(sum(p['samples'] for p in phases) == t['vkTrainSegments'], f'{name} sampling')
        for p in phases:
            check(sum(p['tilesByLength']) == 2*p['steps']*((p['side']+7)//8)**2, f'{name} tiles')
            check(len(p['pairStages']) == len(p['pairMs']) == 14, name)
            check(all(math.isfinite(v) and v >= 0 for v in p['pairMs']), name)
            check(p['writes'] >= p.get('privateWrites', 0), name)
            trace.append(dict(run=name, side=p['side'], steps=p['steps'], samples=p['samples'],
                              **dict(zip(p['pairStages'], p['pairMs'])),
                              **dict(zip(('empty','n1_32','n33_64','n65_128','n129_256','n257_plus'),
                                         p['tilesByLength'])),
                              entries=p['entries'], afterOcclusion=p['backwards'], writes=p['writes'],
                              privateWrites=p.get('privateWrites', 0)))
    row = dict(run=name, suffix=suffix or 'base',
               firstMs=record['firstFrameMs'], trainMs=record['trainMs'], initMs=t['vkTrainInitMs'],
               uploadMs=t['vkTrainSegUploadMs'], recordMs=t['vkTrainSegRecordMs'],
               gpuMs=t['vkTrainSegGpuMs'], readMs=t['vkTrainSegReadbackMs'],
               **{'ms'+str(p['side']):p['gpuMs'] for p in phases}, bytes=t['vkAllocatedBytes'],
               pairSteps=t.get('gpuPair', 0), events=t['gpuEvents'], points=score['points'],
               **{k:round(score[k], 6) for k in ('trainPsnr','trainSsim','heldPsnr','heldSsim','heldErrorPct')})
    return row, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    base = read(args.root/'Z1/record.json')
    base['ids'] = read(args.root/'Z1/front.json')['igsFrames']
    check(len(base['ids']) == len(set(base['ids'])) == 40, 'Expected 40 distinct views')
    frames = [x['frame'] for x in read(args.root/'registration.json')]
    check(len(set(frames)) == 5 and not set(base['ids']).intersection(frames), 'Invalid holdout')
    rows, trace = [], []
    # Match run order on Windows and Linux, including G1b / G1T.
    folders = (p.parent for p in args.root.glob('*/record.json'))
    for folder in sorted(folders, key=lambda p: (p.name.casefold(), p.name)):
        row, samples = collect(folder, base)
        rows.append(row)
        trace.extend(samples)
    args.out.mkdir(exist_ok=True, parents=True)
    for records, name in [(rows, 'results.csv'), (trace, 'trace.csv')]:
        if not records:
            print(name, 'skipped (no samples)')
            continue
        with (args.out/name).open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
            w.writeheader()
            w.writerows(records)
        print(name, len(records))


if __name__ == '__main__':
    main()
