"""Check 40-view Studio runs, then export numeric results and sampled counters."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct


def read(p):
    return json.loads(p.read_bytes())


def check(test, reason):
    if not test:
        raise ValueError(reason)


def check_dump(name, ref, actual):
    """Accept only rounding noise from repeated AR bundle adjustment."""
    magic, n, m, side = struct.unpack_from('<8siii', ref)
    start = 20+40*108
    end = start+40*336**2*3
    check((magic, n, side) == (b'IGSINP01', 40, 336) and m >= 24 and
          len(actual) == len(ref) == end+12*m and ref[:20] == actual[:20], f'{name} input header')
    check(ref[start:end] == actual[start:end], f'{name} RGB changed')

    def diff(a, b):
        return max(abs(x-y) if math.isfinite(x-y) else math.inf
                   for (x,), (y,) in zip(struct.iter_unpack('<f', a), struct.iter_unpack('<f', b)))

    camera = diff(ref[20:start], actual[20:start])
    point = diff(ref[end:], actual[end:])
    check(camera <= 1e-6 and point <= 1e-5, f'{name} frontend drift {camera} / {point}')
    return dict(rgbSha256=hashlib.sha256(actual[start:end]).hexdigest(),
                cameraMaxAbs=camera, landmarkMaxAbs=point)


def adaptive_stats(name, t, flags, steps, mid):
    """Replay the 40-camera decision from the recorded 168px windows."""
    check(t['viewPasses'] == 2*steps and not t['earlyStop'], f'{name} pair count')
    check(t['densifyEvents'] == 17 and t['pruneEvents'] == 4 and len(t['vkGrowth']) == 26,
          f'{name} density schedule')
    check(t['vkGrowth'][-1]['step'] == steps and t['vkGrowth'][-1]['after'] == t['numSplats'],
          f'{name} incomplete final pruning')
    feedback = 'AVIEW' in flags or 'ASCALE' in flags
    relative = 'AREL' in flags
    check(not relative or 'ASCALE' in flags, f'{name} relative without adaptive scale')
    switch = t.get('switchOnPlateau', 0)
    gains = t.get('halfGainDb', [])
    if 'ASCALE' in flags:
        limit = steps*(80 if relative else 84)//100
        start = 62 if relative else 68
        check(all(math.isfinite(v) for v in gains), f'{name} nonfinite gain')
        # A switch includes its triggering observation. A forced transition
        # at the cap skips that check. The first window only sets the anchor.
        check(len(gains) == (mid-steps//2-int(not switch))//40-1, f'{name} window count')
        threshold = max(.12, .25*sum(gains[:2])) if relative else .12
        expected = next((steps//2+40*(i+2) for i in range(1, len(gains))
                         if 100*(steps//2+40*(i+2)) >= steps*start
                         and max(gains[i-1:i+1]) <= threshold), 0)
        check(switch == expected and mid == (switch or limit) and mid <= limit, f'{name} scale')
    else:
        check(mid == steps*4//5 and not gains and not switch, f'{name} fixed scale')
    moves = t.get('viewReassignments', 0)
    check(0 <= moves <= steps and ('AVIEW' in flags or moves == 0), f'{name} moves')
    row = dict(peak=t['peakLive'], swaps=moves, switch=switch, gainsDb=' '.join(map(str, gains)))
    for k, budget in [('viewVisits', steps), ('fullVisits', steps-mid)]:
        counts = t.get(k, [])
        if feedback:
            check(len(counts) == 40 and min(counts) > 0 and sum(counts) == 2*budget,
                  f'{name} {k} coverage')
        row[k] = ' '.join(map(str, counts))
    return row


def collect(folder, base, high=False, adaptive=False):
    record = read(folder/'record.json')
    t = read(folder/'training.json')
    score = read(folder/'scores.json')
    recipe = record['recipe']
    name = folder.name
    if 'dump' in base:
        check(recipe.endswith('_DUMP_INPUT'), f'{name} missing input dump')
        inputs = check_dump(name, base['dump'], (folder/'input.bin').read_bytes())
        recipe = recipe.removesuffix('_DUMP_INPUT')
    steps = t['steps'] if high else 1000
    end = '_IM01_IM02' + ('_GPU02_GPU03_GPU04_GPU05' if high else '')
    if adaptive:
        end += '_GPU06_VEC2_GPU07'
    ref = base['recipe'].replace('QP1000_', f'QP{steps}_', 1)
    check(base['recipe'].startswith('QP1000_') and ref.endswith(end) and recipe.startswith(ref),
          f'{name} training configuration changed')
    suffix = recipe[len(ref):]
    flags = suffix.split('_')[1:]
    allowed = {'TRACE', 'GPU02', 'GPU03', 'TC64', 'TC256', 'GPU04', 'UNIQUE', 'GPU05'}
    if adaptive:
        allowed = {'AVIEW', 'ASCALE', 'AREL', 'BIG16'}
        check(t['gpuHighBackward'] == 5 and t['gpuHighSort'] == 1 and
              t['gpuHighSlots'] == t['gpuHighReduce'] == 0, f'{name} high kernels')
    elif high:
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
    check(record['points'] == (base['points'] if 'dump' in base else 598)
          and record['sh'] == t['shDegree'] == 3, name)
    check(t['pairViews'] and t['vkGroupedSH'] and t['shStart'] == 35, name)
    check(t['requestedSteps'] == record['steps'] == t['steps'] == t['vkSteps'] == steps, name)
    capacity = 160000 if 'BIG16' in flags else 120000
    check(t['densityControl'] and t['gpuDensity'] and t['densityMode'] == 1 and t['lateGrowth']
          and t['gpuEvents'] == 26 and t['peakLive'] == capacity, f'{name} density')
    if adaptive:
        check(t['liveLimit'] == capacity, f'{name} capacity')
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
    if adaptive:
        mid = t['lowSteps']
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
    if adaptive:
        row.update(adaptive_stats(name, t, flags, steps, mid))
    if 'dump' in base:
        row.update(inputs)
    return row, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--high', action='store_true', help='GPU-06..09 and step sweep against B1')
    p.add_argument('--adaptive', action='store_true', help='Check AD schedules and per-camera budgets')
    p.add_argument('--portrait', action='store_true', help='Check portrait split, exact RGB and pose drift')
    args = p.parse_args()
    args.adaptive = args.adaptive or args.portrait
    args.high = args.high or args.adaptive
    baseline = args.root/('B1' if args.high else 'Z1')
    base = read(baseline/'record.json')
    base['ids'] = read(baseline/'front.json')['igsFrames']
    check(len(base['ids']) == len(set(base['ids'])) == 40, 'Expected 40 distinct views')
    frames = [x['frame'] for x in read(args.root/'registration.json')]
    training = base['ids']
    if args.portrait:
        split = read(args.root/'split.json')
        check(base['source'] == split['clip'] and sorted(training) == list(range(40)), 'Wrong portrait')
        training = [item['index'] for item in split['train']]
        check(len(set(training)) == len(training) == 40 and frames == [f['index'] for f in split['hold']]
              and len({f['stamp'] for f in split['train']+split['hold']}) == 45, 'Wrong portrait frames')
        base['recipe'] = base['recipe'].removesuffix('_DUMP_INPUT')
        base['dump'] = (args.root/'input.bin').read_bytes()
    check(len(frames) == len(set(frames)) == 5 and not set(training).intersection(frames), 'Invalid holdout')
    rows, trace = [], []
    # Match run order on Windows and Linux, including G1b / G1T.
    folders = (p.parent for p in args.root.glob('*/record.json')
               if not args.portrait or p.parent.name != split['clip'])
    for folder in sorted(folders, key=lambda p: (p.name.casefold(), p.name)):
        row, samples = collect(folder, base, args.high, args.adaptive)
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
