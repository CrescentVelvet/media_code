"""Verify 84px dual backward replay and compare balanced Studio reconstructions."""
import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/'mid168'))
from collect_midstage import CANDIDATES, MID_PAIRS, VARIANTS, paired_deltas
from collect_replay import PROBES, audit, export_replays, read, read_runs, write

SWITCHES = ('GPU36', 'GPU37', 'GPU38')
PAIRS = MID_PAIRS + (('B9', 'M9'), ('B93', 'F93'), ('B93', 'V93'))
REPEATS = {
    320: (('Ref', 'V'), ('Ref2', 'V2'), ('B3', 'Last')),
    900: (('B9', 'V9'), ('B92', 'Last9'), ('B93', 'V93')),
}


def collect(root, score):
    folder = root/score['case']/score['run']
    flags = set(read(folder/'record.json')['recipe'].split('_'))
    replay = 'RPLAY84' in flags
    modes = [i for i, switch in enumerate(SWITCHES, 1) if switch in flags]
    mode = modes[0] if modes else 0
    row = audit(root, score, 24, require_warm=not replay)
    t = read(folder/'training.json')
    # The diagnostic package was built before the training selector was added.
    if not (len(modes) <= 1 and t.get('gpuLowBackward', 0 if replay else None) == mode
            and t['gpuMidBackward'] == 3 and t['vkWaveUntil'] == 168
            and {'GPU06', 'VEC2', 'GPU10', 'GPU14', 'GPU30', 'GPU34', 'WAVE2'} <= flags
            and t['vkTrainSubgroup'] == 32 and t['gpuHighSlots'] == 0
            and t['gpuReduce'] == 4 and t['gpuMemory'] == 80
            and not {'TRACE', 'RPLAY', 'RPLAY168'} & flags and bool(t.get('replay')) == replay
            and bool(t.get('replayCheck')) == replay and (not replay or mode == 0)):
        raise ValueError(f'Unexpected 84px configuration {folder}')
    if replay:
        steps = sorted({v[0] for v in t['replay']})
        targets = [t['quarterSteps']*i//6 for i in (1, 3, 5)]
        if (t.get('replaySide') != 84 or len(steps) != 3 or any(
                not 0 <= s-goal < t['vkSegmentLimit'] for s, goal in zip(steps, targets))
                or {v[6] for v in t['replay']} != set(PROBES+CANDIDATES)):
            raise ValueError(f'Unexpected 84px replay {folder}: {steps}')
    row.update(kernel84=VARIANTS[mode], diagnostic=int(replay),
               msPer84=round(row['ms84']/row['quarter'], 5))
    return row


def comparison(root, rows, views):
    from compare_balanced import render
    changes = paired_deltas(rows, views, comparisons=PAIRS, switches=SWITCHES)
    if len(changes) != 3*len(PAIRS):
        raise ValueError('Missing paired tests on 004, 034 or 037')
    write(root/'deltas.csv', changes)
    groups = {
        '最终配置对照': ['B3', 'Last', 'B92', 'Last9'],
        '320 步逐项对比': ['Ref', 'M', 'F', 'V'],
        '320 步复测': ['Ref2', 'V2', 'B3', 'Last'],
        '900 步逐项对比': ['B9', 'M9', 'F9', 'V9'],
        '900 步复测': ['B9', 'V9', 'B92', 'Last9'],
        '900 步交叉复测': ['B93', 'F93', 'V93'],
    }
    names = dict(GT='参考图', Ref='原版', M='位反转', F='合并归约', V='双像素向量化',
                 Ref2='原版复测', V2='向量化复测', B9='900 步原版', M9='位反转',
                 F9='合并归约', V9='双像素向量化', B3='320 步原版', B92='900 步原版复测',
                 Last='最终 · 320 步', Last9='最终 · 900 步', B93='交叉复测原版',
                 F93='交叉复测 · 合并归约', V93='交叉复测 · 双像素向量化')
    render(root, groups, names, read(BENCH/'face9050/face_boxes.json'), 'runs.csv')


def summarize(root):
    """Recompute the paired means and local regressions without personal images or PLYs."""
    def load(name):
        with (root/name).open(encoding='utf8') as f:
            return list(csv.DictReader(f))

    runs, views = load('runs.csv'), load('views.csv')
    for r in runs:
        for key in ('ms84', 'ms168', 'ms336', 'gpuMs'):
            r[key] = float(r[key])
        for key in ('firstMs', 'fromRawMs', 'diagnostic', 'steps'):
            r[key] = int(r[key])
    changes = paired_deltas(runs, views, comparisons=PAIRS, switches=SWITCHES)
    stored = load('deltas.csv')
    if len(changes) != 3*len(PAIRS) or len(stored) != len(changes):
        raise ValueError('Missing paired deltas')
    for row, saved in zip(changes, stored):
        # The device may emit integral timing values as either 391 or 391.0.
        if any((saved[k] if isinstance(v, str) else float(saved[k])) != v for k, v in row.items()):
            raise ValueError(f'Inconsistent paired deltas for {row["case"]} {row["candidate"]}')
    records = {(r['case'], r['run']): r for r in runs}
    faces = {(v['case'], v['run'], int(v['frame'])): float(v['face']) for v in views}
    for steps, pairs in REPEATS.items():
        all_pairs, local = [], {}
        print(steps, 'case, ms84, gpuMs, firstMs, fromRawMs, full dB, face dB')
        for case in ('004', '034', '037', 'mean'):
            data = all_pairs if case == 'mean' else []
            if case != 'mean':
                frames = {f for c, _, f in faces if c == case}
                if len(frames) != 5:
                    raise ValueError(f'Expected five holdouts for {case}')
                for a, b in pairs:
                    before, after = records[case, a], records[case, b]
                    if (before['steps'] != steps or before['kernel84'] != 'full'
                            or after['kernel84'] != 'vFold'):
                        raise ValueError(f'Unexpected kernels or steps for {case} {a}/{b}')
                    data.append((before, after))
                    for f in frames:
                        local.setdefault((case, f), []).append(faces[case, b, f]-faces[case, a, f])
                all_pairs.extend(data)
            print(case, *[f'{mean(float(r[0][k]) for r in data):.3f} -> '
                          f'{mean(float(r[1][k]) for r in data):.3f}'
                          for k in ('ms84', 'gpuMs', 'firstMs', 'fromRawMs', 'full', 'face')])
        key = min(local, key=lambda k: mean(local[k]))
        print('Worst mean face delta', key, round(mean(local[key]), 6), 'repeats', local[key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compare', action='store_true')
    mode.add_argument('--summary', action='store_true', help='Read only archived CSV files')
    args = parser.parse_args()
    if args.summary:
        summarize(args.root)
        return
    rows, views = read_runs(args.root, collect)
    export_replays(args.root, rows, views, side=84, candidates=CANDIDATES)
    print('Normal runs: 84px ms, total training ms, tap ms, including preview ms, full and face PSNR')
    for key in sorted({r['run'] for r in rows if not r['diagnostic']}):
        data = [r for r in rows if r['run'] == key]
        print(key, *(round(mean(float(r[k]) for r in data), 5)
                     for k in ['ms84', 'gpuMs', 'firstMs', 'fromRawMs', 'full', 'face']))
    if args.compare:
        comparison(args.root, rows, views)


if __name__ == '__main__':
    main()
