"""Audit 168px paired backward kernels and generate the three-portrait comparison."""
import argparse
from pathlib import Path
from statistics import mean
import sys

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/'replay9050'))
from collect_replay import audit, export_replays, read, read_runs, write

CANDIDATES = ('mirror', 'fold', 'vec2', 'vMirror', 'vFold')
VARIANTS = ('full', 'mirror', 'fold', 'vFold')


def collect(root, score):
    folder = root/score['case']/score['run']
    flags = set(read(folder/'record.json')['recipe'].split('_'))
    replay = 'RPLAY168' in flags
    modes = [m for m in range(1, len(VARIANTS)) if f'GPU{31 + m}' in flags]
    mode = modes[0] if modes else 0
    row = audit(root, score, 24, require_warm=not replay)
    t = read(folder/'training.json')
    # First probe package predates the mode field and can only dispatch ROW.
    if not (len(modes) <= 1 and t.get('gpuMidBackward', 0) == mode
            and {'GPU06', 'VEC2', 'GPU10', 'GPU14', 'GPU30', 'WAVE2'} <= flags
            and t['vkTrainSubgroup'] == 32 and t['gpuHighSlots'] == 0
            and t['gpuReduce'] == 4 and t['gpuMemory'] == 80
            and not {'TRACE', 'RPLAY'} & flags and bool(t.get('replay')) == replay
            and bool(t.get('replayCheck')) == replay and (not replay or mode == 0)):
        raise ValueError(f'Unexpected 168px training configuration {folder}')
    if replay:
        start, stop = t['quarterSteps'], t['lowSteps']
        targets = [start + (stop-start)*i//6 for i in (1, 3, 5)]
        steps = sorted({v[0] for v in t['replay']})
        if (t.get('replaySide') != 168 or len(steps) != 3 or any(
                not 0 <= step-target < t['vkSegmentLimit'] for step, target in zip(steps, targets))):
            raise ValueError(f'Unexpected sample steps {folder}: {steps}')
    row.update(kernel168=VARIANTS[mode], diagnostic=int(replay),
               msPer168=round(row['ms168'] / (t['lowSteps']-t['quarterSteps']), 5))
    return row


MID_PAIRS = (('Ref', 'M'), ('Ref', 'F'), ('Ref', 'V'), ('Ref2', 'V2'),
             ('B3', 'Last'), ('B9', 'F9'), ('B9', 'V9'), ('B92', 'Last9'))


def paired_deltas(rows, views, *, comparisons=MID_PAIRS, switches=('GPU32', 'GPU33', 'GPU34')):
    """Only compare equal budgets and matched frames. Keep the worst local regression visible."""
    runs = {(r['case'], r['run']): r for r in rows}
    views_by_key = {(v['case'], v['run'], int(v['frame'])): v for v in views}
    results = []
    for before, after in comparisons:
        for case in ('004', '034', '037'):
            if (case, before) not in runs or (case, after) not in runs:
                continue
            a, b = runs[case, before], runs[case, after]
            flags = b['recipe'].split('_')
            base = '_'.join(f for f in flags if f not in switches)
            if a['recipe'] != base or a['steps'] != b['steps'] or a['diagnostic'] or b['diagnostic']:
                raise ValueError(f'Configuration mismatch for {case} {before} vs {after}')
            result = dict(case=case, baseline=before, candidate=after, steps=a['steps'])
            for key in ('ms84', 'ms168', 'ms336', 'gpuMs', 'firstMs', 'fromRawMs'):
                result[key+'Saved'] = round(a[key]-b[key], 4)
            for key in ('full', 'face'):
                pairs = [(float(views_by_key[case, after, frame][key])-float(v[key]), frame)
                         for (c, run, frame), v in views_by_key.items() if c == case and run == before]
                if len(pairs) != 5:
                    raise ValueError(f'Expected five matched holdouts per case for {before}')
                worst, frame = min(pairs)
                result[key+'Delta'] = round(mean(d for d, _ in pairs), 6)
                result[key+'Improved'] = sum(d > 0 for d, _ in pairs)
                result[key+'WorstFrame'] = frame
                result[key+'WorstDelta'] = round(worst, 6)
            results.append(result)
    return results


def comparison(root):
    from compare_balanced import render
    groups = {
        '两档最终复测': ['B3', 'Last', 'B92', 'Last9'],
        '320 步逐项对比': ['Ref', 'M', 'F', 'V'],
        '320 步重复性': ['Ref2', 'V2', 'Base', 'Last'],
        '900 步逐项对比': ['B9', 'F9', 'V9', 'Last9'],
    }
    names = dict(GT='参考图', Base='首轮基线', Ref='320 步基线', M='位反转',
                 F='合并归约', V='向量化', Ref2='基线复测', V2='向量化复测',
                 B9='900 步基线', F9='合并归约 · 900 步', V9='向量化 · 900 步',
                 B3='320 步原版复测', B92='900 步原版复测',
                 Last='最终 · 320 步', Last9='最终 · 900 步')
    render(root, groups, names, read(BENCH/'face9050/face_boxes.json'), 'runs.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    rows, views = read_runs(args.root, collect)
    export_replays(args.root, rows, views, side=168, candidates=CANDIDATES)
    print('Normal runs: 168px ms, total training ms, tap ms, including preview ms, full and face PSNR')
    for key in sorted({r['run'] for r in rows if not r['diagnostic']}):
        data = [r for r in rows if r['run'] == key]
        print(key, *(round(mean(float(r[k]) for r in data), 5)
                     for k in ['ms168', 'gpuMs', 'firstMs', 'fromRawMs', 'full', 'face']))
    if args.compare:
        changes = paired_deltas(rows, views)
        if len(changes) != 24:
            raise ValueError('The comparison page requires all eight paired tests on three cases')
        write(args.root/'deltas.csv', changes)
        comparison(args.root)


if __name__ == '__main__':
    main()
