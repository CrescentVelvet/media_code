"""Check 40-view Studio runs, then export numeric results and sampled counters."""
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


def collect(folder, base, high=False):
    record = read(folder/'record.json')
    t = read(folder/'training.json')
    score = read(folder/'scores.json')
    recipe = record['recipe']
    name = folder.name
    steps = t['steps'] if high else 1000
    end = '_IM01_IM02' + ('_GPU02_GPU03_GPU04_GPU05' if high else '')
    ref = base['recipe'].replace('QP1000_', f'QP{steps}_', 1)
    check(base['recipe'].startswith('QP1000_') and ref.endswith(end) and recipe.startswith(ref),
          f'{name} training configuration changed')
    suffix = recipe[len(ref):]
    flags = suffix.split('_')[1:]
    allowed = {'TRACE', 'GPU02', 'GPU03', 'TC64', 'TC256', 'GPU04', 'UNIQUE', 'GPU05'}
    if high:
        allowed = {'TRACE', 'GPU06', 'ACCDOT', 'RESID', 'XOR9', 'VEC2', 'HIT2', 'GPU07', 'HISTO',
                   'GPU08', 'SLOT2', 'SLOT6', 'GPU09'}
        variants = {'ACCDOT': 2, 'RESID': 3, 'XOR9': 4, 'VEC2': 5, 'HIT2': 6}
        back = next((n for k,n in variants.items() if k in flags), 1)
        slots = 2 if 'SLOT2' in flags else 6 if 'SLOT6' in flags else 8
        for field, switch, value in (
                ('gpuHighBackward', 'GPU06', back), ('gpuHighSort', 'GPU07', 2 if 'HISTO' in flags else 1),
                ('gpuHighSlots', 'GPU08', slots), ('gpuHighReduce', 'GPU09', 1)):
            check(t.get(field, 0) == (value if switch in flags else 0), f'{name} {field}')
    check(not suffix or (suffix.startswith('_') and set(flags) <= allowed), f'{name} unknown switches')
    balanced = high and steps == 900 and record['mode'] == 2
    check(base['source'] == record['source'] and (record['mode'] == 1 or balanced), name)
    check(read(folder/'front.json')['igsFrames'] == base['ids'], f'{name} different frames')
    check(record['cameras'] == t['seedViews'] == t['numPosedViews'] == 40, name)
    check(record['points'] == 598 and record['sh'] == t['shDegree'] == 3, name)
    check(t['pairViews'] and t['vkGroupedSH'] and t['shStart'] == 35, name)
    check(t['requestedSteps'] == record['steps'] == t['steps'] == t['vkSteps'] == steps, name)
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
    check(t.get('gpuPair', 0) == (steps-20 if '_GPU02' in recipe else 0), f'{name} pair')
    cut = 0 if '_GPU03' not in recipe else 64 if '_TC64' in recipe else 256 if '_TC256' in recipe else 128
    check(t.get('gpuTile', 0) == cut, name)
    check(t.get('gpuReduce', 0) == (4 if '_GPU04' in recipe else 1 if '_UNIQUE' in recipe else 0), name)
    check(t.get('gpuMemory', 128) == (80 if '_GPU05' in recipe else 128), name)
    phases = t['vkPhases']
    low, mid = steps//2, steps*4//5
    check([(p['side'], p['steps']) for p in phases] == [(84, low), (168, mid-low), (336, steps-mid)], name)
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
    if high:
        row.update(steps=steps, steps336=steps-mid, perStep336=round(row['ms336']/(steps-mid), 5))
    return row, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--high', action='store_true', help='GPU-06..09 and step sweep against B1')
    args = p.parse_args()
    baseline = args.root/('B1' if args.high else 'Z1')
    base = read(baseline/'record.json')
    base['ids'] = read(baseline/'front.json')['igsFrames']
    check(len(base['ids']) == len(set(base['ids'])) == 40, 'Expected 40 distinct views')
    frames = [x['frame'] for x in read(args.root/'registration.json')]
    check(len(set(frames)) == 5 and not set(base['ids']).intersection(frames), 'Invalid holdout')
    rows, trace = [], []
    # Match run order on Windows and Linux, including G1b / G1T.
    folders = (p.parent for p in args.root.glob('*/record.json'))
    for folder in sorted(folders, key=lambda p: (p.name.casefold(), p.name)):
        row, samples = collect(folder, base, args.high)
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
