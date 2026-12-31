"""Audit high-resolution Studio runs and join GPU times to the 40+5 scores."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'balanced9050'))
from collect_balanced import collect, read


def audit(root, score, back=None, *, require_warm=True):
    row = collect(root, score)
    folder = root / row['case'] / row['run']
    flags = set(row['recipe'].split('_'))
    t = read(folder / 'training.json')
    trace = 'TRACE' in flags
    high = t['vkPhases'][2]
    expected = {320: [134, 115, 71], 900: [450, 270, 180]}[row['steps']]
    if back is None:
        back = 5
        if 'GPU13' in flags:
            back = 9
        elif 'GPU11' in flags:
            back = 8 if 'IDSONLY' in flags else 7
    if not (row['cap'] == 120000 and (not require_warm or row['pipelineHit']) and row['prepPoseMs']
            and t['pairViews'] and t['shDegree'] == 3 and t['densityControl']
            and t['gpuHighBackward'] == back and t['gpuHighSort'] == (3 if 'GPU10' in flags else 1)
            and t.get('gpuFourSlots', False) == ('GPU12' in flags)
            and t.get('gpuSHPlanes', False) == ('GPU14' in flags)
            and [p['side'] for p in t['vkPhases']] == [84, 168, 336]
            and [p['steps'] for p in t['vkPhases']] == expected
            and math.isclose(sum(p['gpuMs'] for p in t['vkPhases']), row['gpuMs'], abs_tol=.15)
            and (high['samples'] > 0) == trace):
        raise ValueError(f'Invalid training configuration {folder}')
    row.update(ms84=t['vkPhases'][0]['gpuMs'], ms168=t['vkPhases'][1]['gpuMs'], ms336=high['gpuMs'],
               msPer336=round(high['gpuMs']/high['steps'], 5),
               bufferBytes=t['vkAllocatedBytes'], traceSamples=high['samples'])
    times = dict(zip(high.get('pairStages', []), high['pairMs']))
    for k in ['project', 'prefix', 'fill', 'sort', 'forward', 'backward', 'reduceAndUpdate']:
        row[k+'Ms'] = times[k] if trace else ''
    if trace and (not all(0 < times[k] < 100 for k in ['sort', 'backward', 'reduceAndUpdate'])
                  or sum(high['tilesByLength']) != high['steps']*2*42*42):
        raise ValueError(f'Invalid 336 profile {folder}')
    for j, k in enumerate(['empty', 'to32', 'to64', 'to128', 'to256', 'above256']):
        row[k] = high['tilesByLength'][j] if trace else ''
    return row


def write(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare', action='store_true', help='Build the local comparison for the full run set')
    args = parser.parse_args()
    root = args.root
    rows, views = read_runs(root)
    write(root/'hdstage.csv', rows)
    write(root/'views.csv', views)
    if args.compare:
        comparison(root)


def read_runs(root, auditor=audit):
    expected = {(f.parents[1].name, f.parent.name) for f in root.glob('*/*/ok')}

    def key(x):
        return x['case'], x['run']

    with (root/'summary.csv').open(encoding='utf8') as f:
        rows = [auditor(root, x) for x in csv.DictReader(f) if key(x) in expected]
    with (root/'per_view.csv').open(encoding='utf8') as f:
        views = [x for x in csv.DictReader(f) if key(x) in expected]
    if not rows or expected != set(map(key, rows)) or len(rows) != len(expected):
        raise ValueError('Re-run face9050/measure.py on the completed archive')
    for x in rows:
        frames = [v for v in views if key(v) == key(x)]
        ids = [v['frame'] for v in read(root/x['case']/'registration.json')]
        if (len(frames) != 5 or [int(v['frame']) for v in frames] != ids
                or any(not math.isclose(mean(float(v[k]) for v in frames), float(x[k]), abs_tol=.0001)
                       for k in ['full', 'face'])):
            raise ValueError(f'Invalid held-out scores {key(x)}')
    print('run n firstMs fromRawMs gpuMs ms336 full face sortMs backwardMs reduceAndUpdateMs')
    for run in sorted({x['run'] for x in rows}):
        group = [x for x in rows if x['run'] == run]
        if not group[0]['traceSamples'] and sorted(x['case'] for x in group) != ['004', '034', '037']:
            raise ValueError(f'Missing portrait runs {run}')
        print(run, len(group), *(round(mean(float(x[k]) for x in group), 4)
                                if group[0][k] != '' else '-' for k in (
                                    'firstMs', 'fromRawMs', 'gpuMs', 'ms336', 'full', 'face',
                                    'sortMs', 'backwardMs', 'reduceAndUpdateMs')))
    return rows, views


def comparison(root):
    from compare_balanced import render

    boxes = read(Path(__file__).resolve().parents[1]/'face9050/face_boxes.json')
    groups = {
        '320 步': ['B2', 'S2', 'SP2', 'Last'],
        '900 步': ['B9', 'S92', 'SP92', 'Last9'],
        '反向光栅': ['B', 'F', 'I', 'M'],
        '归约与更新': ['B2', 'R', 'P', 'SP'],
    }
    names = dict(GT='参考图', B='基线', B2='基线 · 复测', B9='基线', S2='排序',
                 S92='排序', SP2='排序 + SH3 更新', SP92='排序 + SH3 更新',
                 Last='最终版 · 320 步', Last9='最终版 · 900 步', F='投影预取',
                 I='索引预取', M='单像素分支', R='四槽展开', P='SH3 更新',
                 SP='排序 + SH3 更新')
    render(root, groups, names, boxes, 'hdstage.csv')


if __name__ == '__main__':
    main()
