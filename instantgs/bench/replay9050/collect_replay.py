"""Audit the frozen 336² Vulkan replays and the independent portrait training runs."""
import argparse
from pathlib import Path
from statistics import mean, median
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hdstage'))
from collect_hdstage import audit, read, read_runs, write

CANDIDATES = ('rotate', 'indexed', 'select', 'mirror', 'neighbor', 'linear', 'fold')
STAGES = ('mask', 'read', 'math', 'sum', 'store')
PROBES = ('full', *STAGES)


def collect(root, score):
    path = root/score['case']/score['run']
    flags = set(read(path/'record.json')['recipe'].split('_'))
    replay = 'RPLAY' in flags
    variants = [i for i in range(len(CANDIDATES)) if f'GPU{i+24}' in flags]
    back = 18 + variants[0] if variants else 5
    # Replay uses extra pipelines and cannot reuse a production-only warm set.
    row = audit(root, score, back, require_warm=not replay)
    t = read(path/'training.json')
    if not (len(variants) <= 1 and {'GPU06', 'VEC2', 'GPU10', 'GPU14'} <= flags
            and t['vkTrainSubgroup'] == 32 and t['gpuHighSlots'] == 0
            and 'TRACE' not in flags and bool(t.get('replay')) == replay
            and bool(t.get('replayCheck')) == replay and (not replay or back == 5)):
        raise ValueError(f'Unexpected configuration {path}')
    row.update(kernel=CANDIDATES[back-18] if variants else 'full', diagnostic=int(replay))
    return row


def snapshot(t, tag, *, side=336, candidates=CANDIDATES):
    samples, checks, profiles = [], [], []
    steps = sorted({v[0] for v in t['replay']})
    bounds = {336: (t['lowSteps'], t['gpuPair']), 168: (t['quarterSteps'], t['lowSteps']),
              84: (0, t['quarterSteps'])}
    lo, hi = bounds[side]
    if t.get('replaySide', 336) != side or len(steps) != 3 or not all(lo < step <= hi for step in steps):
        raise ValueError(f'Expected three {side}px dual steps {tag}: {steps}')
    reference_order = None
    for step in steps:
        rows = [v for v in t['replay'] if v[0] == step]
        (a, b, ja, jb), = {tuple(v[1:5]) for v in rows}
        meta = dict(**tag, step=step, viewA=a, viewB=b, jobsA=ja, jobsB=jb)
        order = [v[6] for v in rows if v[5] == 0]
        if reference_order is None:
            reference_order = order
        if order != reference_order:
            raise ValueError(f'Kernel order changed within {tag}')
        n = len(order)
        if not (min(ja, jb) > 0 and max(ja, jb) <= 17389 and 0 <= a < 40 and 0 <= b < 40
                and len(rows) == n*(n+1) and len(set(order)) == n
                and set(PROBES) <= set(order) <= set(PROBES + candidates)):
            raise ValueError(f'Invalid dispatch {meta}')
        for i in range(n+1):
            series = [v for v in rows if v[5] == i]
            if [v[6] for v in series] != order[i:] + order[:i]:
                raise ValueError(f'Invalid rotation {meta} {i}')
            for pos, v in enumerate(series):
                if not 0 < v[7] < 100:
                    raise ValueError(f'Invalid GPU timestamps {meta}')
                samples.append(dict(**meta, round=i, position=pos, kernel=v[6], ms=v[7]))
        times = {k: median(v[7] for v in rows if v[5] and v[6] == k) for k in order}
        # Adjacent differences are marginal estimates. Never clip a negative value.
        profile = dict(**meta, repeats=n, fullMs=times['full'], maskMs=times['mask'],
                       projectionMs=times['read']-times['mask'], fetchMs=times['read'],
                       computeMs=times['math']-times['read'], reduceMs=times['sum']-times['math'],
                       writeMs=times['store']-times['sum'], sinkMs=times['store']-times['full'])
        for name in candidates:
            profile[name+'Ms'] = times.get(name, '')
        profiles.append({k: round(x, 7) if isinstance(x, float) else x for k, x in profile.items()})
        valid = [v for v in t['replayCheck'] if v[0] == step]
        if (sorted(v[1] for v in valid) != sorted(set(order)-{'mask','read','math','sum'})
                or len({v[2] for v in valid}) != 1):
            raise ValueError(f'Missing gradient comparison {meta}')
        for _, name, count, bad, rel, peak in valid:
            if (count <= 0 or bad or not 0 <= rel <= 1e-5 or not 0 <= peak < math.inf):
                raise ValueError(f'Gradient drift {meta} {name}: {bad}, {rel}, {peak}')
            checks.append(dict(**meta, kernel=name, rows=count, flagMismatch=bad,
                               relL2=rel, maxAbs=peak))
    if len(checks) != len(t['replayCheck']):
        raise ValueError(f'Unexpected extra checks {tag}')
    return samples, checks, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    root = args.root
    rows, views = read_runs(root, collect)
    export_replays(root, rows, views)
    if args.compare:
        comparison(root)


def export_replays(root, rows, views, *, side=336, candidates=CANDIDATES):
    samples, checks, profiles = [], [], []
    for row in rows:
        if row['diagnostic']:
            tag = dict(case=row['case'], run=row['run'])
            a, b, c = snapshot(read(root/tag['case']/tag['run']/'training.json'), tag,
                               side=side, candidates=candidates)
            samples.extend(a)
            checks.extend(b)
            profiles.extend(c)
    if not profiles:
        raise ValueError('No replay data')
    for key in sorted({v['run'] for v in profiles}):
        group = [v for v in profiles if v['run'] == key]
        names = [k for k in group[0] if k.endswith('Ms') and group[0][k] != '']
        if any([k for k in row if k.endswith('Ms') and row[k] != ''] != names for row in group):
            raise ValueError(f'Kernel set differs between portraits for {key}')
        print(key, {k: round(mean(x[k] for x in group), 4) for k in names})
    for name, records in [('runs', rows), ('views', views), ('samples', samples),
                          ('gradients', checks), ('profiles', profiles)]:
        write(root/(name+'.csv'), records)


def comparison(root):
    from compare_balanced import render
    boxes = read(Path(__file__).resolve().parents[1]/'face9050/face_boxes.json')
    groups = {
        '最终版和基线': ['Ref', 'Last', 'B9', 'Last9'],
        '交换方式': ['Base', 'R', 'I', 'S'],
        '通道映射': ['Base2', 'M', 'N', 'L'],
        '旋转复测': ['Base2', 'R2', 'M', 'L'],
        '320 步末级合并': ['Ref', 'M2', 'F', 'Last'],
        '900 步末级合并': ['B9', 'F9', 'Last9', 'Last'],
    }
    names = dict(GT='参考图', Base='原版 · 320 步', R='旋转', I='显式索引', S='布尔选择',
                 Base2='原版复测', M='位反转', N='四通道交换', L='连续读取', R2='旋转复测',
                 Ref='原版 · 320 步', M2='位反转复测', F='末级合并', F9='末级合并 · 900 步',
                 B9='原版 · 900 步', Last='最终 · 320 步', Last9='最终 · 900 步')
    render(root, groups, names, boxes, 'runs.csv')


if __name__ == '__main__':
    main()
