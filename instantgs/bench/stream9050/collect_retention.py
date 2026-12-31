"""Audit the retention ablations, including telemetry from all pose updates."""
from argparse import ArgumentParser
from pathlib import Path
import re

from collect_geometry import TRIALS as PREVIOUS, read_geometry, save_geometry
from collect_stream import read
from plan_trials import CASES, OPTIONS

BASE = PREVIOUS['U']
# The recipe parser accepts two digits. B-F are negative controls: the
# one-digit switches had no effect and must never count as a feature test.
MODES = {'A': '', 'B': '1', 'C': '2', 'D': '4', 'E': '7', 'F': '8',
         'J': '01', 'K': '02', 'L': '04', 'M': '07', 'N': '08',
         'R': '11', 'S': '12', 'T': '13', 'V': '14', 'W': '21', 'X': '22',
         'AA': '30', 'AB': '31', 'AC': '32', 'AD': '33'}
TRIALS = {tag: BASE + ('_GUARD' + mode if mode else '') for tag, mode in MODES.items()}
TRIALS.update(U=TRIALS['T'] + '_EARLY86', Y=TRIALS['X'] + '_EARLY86', Z=BASE + '_EARLY86')
TRIALS['P'] = BASE + '_SIGHT_MOTION_VIEWMORE_SOFT'
TRIALS['Q'] = TRIALS['P'].replace('_NOVEL_QUICKLIVE', '_NOVEL_RETAIN_QUICKLIVE')


def spec(tag, case):
    if case not in CASES:
        raise ValueError(case)
    return 'Q240' + OPTIONS + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def collect(root):
    runs, views, motion, levels = read_geometry(root, TRIALS, spec, defects=True)
    for row in runs:
        folder = root / row['case'] / row['run']
        flags = TRIALS[row['run']]
        updates = read(folder/'training.json')['stream']
        assert [(u['from'], u['to']) for u in updates] == [(16,32), (32,36), (36,40)]
        cap = 86 if '_EARLY86' in flags else 80
        assert updates[0]['at'] == cap
        assert updates[1]['at'] <= 150 and updates[2]['at'] <= 172
        enabled = '_RETAIN' in flags or bool(re.search(r'_GUARD\d\d(?:_|$)', flags))
        for u in updates:
            assert ('retainMs' in u) == enabled, (folder, u)
            if enabled:
                assert u['retainMs'] > 0 and 0 < u['seen'] <= u['corrected']
                assert 0 < u['match2'] <= u['corrected']
            assert ('recovered' in u) == (row['run'] in ('AA','AB','AC','AD'))
        row.update(recovered=' '.join(str(u['recovered']) for u in updates if 'recovered' in u),
                   guard=int(enabled), retainMs=sum(u.get('retainMs',0) for u in updates),
                   finalRetainMs=updates[-1].get('retainMs',0),
                   matched=' '.join(str(u['match2']) for u in updates) if enabled else '',
                   seen=' '.join(str(u['seen']) for u in updates) if enabled else '')
    save_geometry(root, runs, views, motion, levels)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    collect(parser.parse_args().root)
