"""Verify the 336² screen, including fixed pose cuts and every dual camera visit."""
import argparse
from pathlib import Path
import re

import collect_balanced as balanced
from plan_trials import CASES, OPTIONS

CUTS = {
    1: (230,320,389), 2: (244,341,420),
    3: (230,341,420), 4: (244,320,420), 5: (244,341,389),
    6: (244,341,395), 7: (244,341,410), 8: (244,341,419),
}
# Original 034 P and S plans in balanced600/runs.csv (1200 bytes each).
HASHES = {
    1: '0acb27d7127510cbfa6113d885e0cad7359bbc8d9e0061b284ab954c9bd1baab',
    2: 'ec481c2de52cf5aa7030cf0b2282cb11925053ecdc02d77cc7a6027fcfd4b4a5',
}
FIX = '_FIX02'
MODES = dict(A='_FIX01', B=FIX, C=FIX, D='_FIX01', E=FIX, F=FIX,
             G=FIX+'_OPTIMES', H=FIX, I='_FIX03', J='_FIX04', K='_FIX05',
             L=FIX+'_GATE03_TRCUT20', M=FIX+'_GATE03_TRCUT50', N=FIX+'_GATE06_TRCUT15',
             O=FIX+'_AXF_OPTIMES', T=FIX+'_AXB_OPTIMES', U=FIX+'_AXF_AXB',
             F6='_FIX06', F7='_FIX07', F8='_FIX08',
             X=FIX+'_GATE06_TRCUT02', Y=FIX+'_GATE09_TRCUT02', Z=FIX+'_GATE12_TRCUT02',
             V=FIX+'_GATE08_TRCUT08', W=FIX+'_GATE06_TRCUT06')
FROZEN = {'J1':1, 'J2':2, 'J5':5, 'J8':8}
MODES.update({tag:f'_FIX{index:02d}_FREEZE' for tag, index in FROZEN.items()})
ONLY034 = set(FROZEN) | set('ABDEFHIJK') | {'F6','F7','F8'}
CURVES = dict.fromkeys(MODES, 47)
CURVES.update(A=22, B=22, E=26, F=60)
TRIALS = {k: balanced.BANK+v for k, v in MODES.items()}
for target in (14,15,16):
    tag = f'B{target}'
    CURVES[tag] = 47
    TRIALS[tag] = TRIALS['Y'].replace('COVER17', f'COVER{target}')
NEW = balanced.SELECTED.replace('COVER17', 'COVER16') + '_GATE09_TRCUT02'
for tag in 'PQRS':
    CURVES[tag] = 26
    TRIALS[tag] = (balanced.SELECTED if tag=='P' else NEW) + balanced.MOTION


def spec(tag, case):
    return 'Q600' + OPTIONS.replace('_CV22', f'_CV{CURVES[tag]}') + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def check_plan(t, ref, flags, *, quarter):
    if '_FREEZE' not in flags:
        return balanced.check_schedule(t, ref, flags, quarter=quarter)
    # Replayed visits are already post-transfer. Do not treat them as
    # a fresh forecast for the modified handoff times.
    pairs = t['visitPairs']
    assert len(pairs) == 1200 and pairs[1120:] == ref[1120:]
    assert t['midTransfers'] == t['highTransfers'] == 0 and not t['forecast']
    assert not t['visibilityGate'] and not t['transGate'] and t['gpuWeave']
    hist = [[0]*40 for _ in range(3)]
    for k in range(600):
        n = next((e['from'] for e in t['stream'] if k<e['at']), 40)
        a,b = pairs[2*k:2*k+2]
        assert a != b and 0 <= a < n and 0 <= b < n
        for camera in (a,b):
            hist[0 if k < quarter else 1 if k < 480 else 2][camera] += 1
    total = [sum(x) for x in zip(*hist)]
    assert total == t['visitCounts'] and sum(total) == 1200
    return hist, ['']*40, total


def collect(root, tags):
    sequences = {}
    common_low = set()
    subset = {(c,k) for k in tags for c in CASES if c=='034' or k not in ONLY034}

    def annotate(row, t, path, flags):
        assert [p['steps'] for p in t['vkPhases']] == [300,180,120]
        assert [p['side'] for p in t['vkPhases']] == [84,168,336]
        assert [x['to'] for x in t['stream']] == [24,32,40]
        cuts = tuple(x['at'] for x in t['stream'])
        m = re.search(r'_FIX(\d\d)', flags)
        if m:
            index = int(m[1])
            assert cuts == CUTS[index] and '_SIGHT' not in flags
            if '_FREEZE' in flags:
                index = 2
            if row['run'] in ('B14','B15','B16'):
                # Only the first 80 steps of the high phase can change.
                index = row['run']
            if index in HASHES:
                assert row['pairHash'] == HASHES[index]
            pairs = bytes(t['visitPairs'])
            if row['run'] in ('Y','B14','B15','B16'):
                common_low.add(pairs[:960] + pairs[1120:])
                assert len(common_low) == 1
            assert len(pairs) == 1200 and sequences.setdefault(index, pairs) == pairs
        else:
            assert '_SIGHT_MOTION' in flags
        splits = [event for event in t['vkGrowth'] if event['added']>0]
        assert [ev['step'] for ev in splits[-3:]] == [396,420,444]
        row.update(at24=cuts[0], at32=cuts[1], at40=cuts[2],
                   remainingSplits=sum(e['step']>cuts[-1] for e in splits),
                   tailVisits=sum(t['visitCounts'][32:]),
                   alphaMilli=t.get('visibilityGate',0) or 3, transMilli=t.get('transGate',0) or 2)
        ops = t['vkPhases'][-1].get('operators', {})
        assert bool(ops) == ('_OPTIMES' in flags)
        for key, name, count in [('forward', 'mask_axis' if '_AXF' in flags else 'mask_last', 140),
                                 ('backward', 'backward_axis' if '_AXB' in flags else 'backward_weave', 140),
                                 ('adam','one_b',120), ('project','group_project',140), ('sort','sort_rank',140)]:
            if ops:
                assert ops[name]['calls']==count and ops[name]['ms']>0
            row[key+'336Ms'] = ops[name]['ms'] if ops else ''

    balanced.collect(root, tags, trials=TRIALS, recipe_for=spec, curves=CURVES,
                     annotate=annotate, reference='C', subset=subset, schedule_check=check_plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--screen', action='store_true', help='Only include runs without preview')
    args = parser.parse_args()
    collect(args.root, [tag for tag, flags in TRIALS.items() if not args.screen or '_SIGHT' not in flags])
