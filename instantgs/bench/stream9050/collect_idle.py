"""Audit balanced idle optimisation without using holdout images for training."""
import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean, median

from collect_capture_quality import TRIALS as PREVIOUS, collect as quality
from collect_stream import read, save
from plan_trials import CASES, OPTIONS

A = PREVIOUS['S']
B = A + '_IDLEADAPT'
C = B + '_IDLECOVER'
D = C + '_IDLEHOLD'
E = D + '_IDLEFIT'
P = PREVIOUS['U'] + '_SIGHT'
TRIALS = dict(A=A, B=B, C=C, D=D, E=E, P=P, Q=P + '_IDLEADAPT_IDLECOVER_IDLEHOLD_IDLEFIT')


def spec(tag, case):
    flags = TRIALS[tag]
    curve = '_CV47' if '_FIX02' in flags else '_CV26'
    return 'Q600' + OPTIONS.replace('_CV22', curve) + flags + '_DUMP_INPUT_CASE' + case


def check_trace(folder, flags, key, actions):
    """Check all rates against the previous complete sweeps. Trace MSE has six significant digits."""
    if '_COMPUTE' in flags:
        _, jobs, counts = read(folder/'compute.json')
        marks = list(zip((80,160,240), counts, strict=True))
    else:
        _, jobs, marks = read(folder / 'refine.json')
    assert len(jobs) == 240
    errors = [[0.] * 40 for _ in range(4)]
    confidence = [0.] * 40
    positions = []
    order = bytearray()
    resident = read(folder / 'training.json')['numSplats']
    for i, job in enumerate(jobs):
        start, end, step, a, b, _, x, y, decay, rates, pruned, *counts = job
        assert step == i+1 and start <= end and 0 < x < 1 and 0 < y < 1
        assert len(counts) in (0, 3, 4, 5, 8, 10)
        counts = counts[:3]
        assert not pruned or step in (20, 40, 80, 160, 240)
        assert abs(decay - (.45-.15*step/80 if step <= 80 else .3-.15*(step-80)/160)) < 1.e-6
        order.extend((a, b))
        xyz = (rates >> 14) & 63
        assert (rates >> 9) & 31 == (5 if '_IDLEHOLD' in flags else 0)
        if i >= 80 and '_IDLEADAPT' in flags:
            k = min(confidence[a], confidence[b])
            values = (xyz, (rates >> 3) & 63, rates >> 26)
            expected = (3+int(16*k), 11+int(15*k), 8+int(12*k))
            assert all(abs(n-m) <= 1 for n,m in zip(values,expected))
        else:
            assert rates & ~(31 << 9) == 0
        positions.append(xyz or 43)
        row = i//20 % 4
        errors[row][a], errors[row][b] = x,y
        if step >= 80 and step % 20 == 0:
            for v in range(40):
                prev = errors[(row+1)%4][v] + errors[(row+2)%4][v]
                r,s = errors[(row+3)%4][v], errors[row][v]
                score = min(1., max(0., (prev-r-s-.5*abs(s-r))/max(prev,1.e-9)*12.5))
                confidence[v] = score if step == 80 else (confidence[v]+score)/2
        resident -= pruned
        if step % 20 == 0:
            boosted, rescued, attenuated = counts or [0,0,0]
            assert min(boosted,rescued,attenuated) >= 0
            if '_IDLECOVER' not in flags or step%80:
                assert not any(counts)
            else:
                assert boosted >= rescued and boosted > 0
            published = marks[step//80-1][1] if step%80 == 0 else 0
            assert 0 <= published <= resident
            actions.append(dict(**key, extra=step, meanTrainPSNR=round(mean(-10*math.log10(z) for z in errors[row]),6),
                                xyzMedian=median(positions[-20:]), gpuPruned=pruned, resident=resident,
                                exported=published, boosted=boosted, rescued=rescued, attenuated=attenuated))
    return hashlib.sha256(order).hexdigest()


def collect(root, tags, only336, *, trials=TRIALS, recipe=spec):
    runs, _, _, _ = quality(root, tags, only336, trials=trials, recipe=recipe, defects=True)
    actions, sequences = [], set()
    for r in runs:
        key = {k:r[k] for k in ('case','run')}
        folder = root/r['case']/r['run']
        sequences.add(check_trace(folder, trials[r['run']], key, actions))
    assert len(sequences) == 1 and len(actions) == len(tags)*len(CASES)*12
    save(root/'actions.csv', actions)
    print('SHA256 for all 240 idle pairs', sequences.pop())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--tags', default=''.join(TRIALS))
    parser.add_argument('--only336', action='store_true')
    args = parser.parse_args()
    collect(args.root, args.tags, args.only336)
