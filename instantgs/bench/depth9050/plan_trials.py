"""Emit tags and benchmark suffixes in the order used on the K9050."""
import argparse
import json
from pathlib import Path

BASE = ('_IM01_IM02_GPU02_GPU03_GPU04_GPU05_GPU06_VEC2_GPU07_PRIME_LEAD_ENC_CV22_ANG04'
        '_GPU10_GPU14_GPU30_GPU34_GPU38_GPU41_GPU42_GPU45_GPU47')
MIX = '_DPSEED_DPMIX'
LONG = '_Q34_H64'  # 170 / 150 / 180 at 500 steps, versus 250 / 150 / 100
AUTO = '_KF2_AUTOPAIR'
RESTORE = AUTO+'_ALLHD'
WIDEN = RESTORE+'_MIDALL'
TRIALS = dict(B=(900,''), K=(900,'_KF2'), S=(500,''), T=(500,'_KF2'), A=(900,AUTO),
              D=(500,'_DPSEED'), M=(500,MIX), S2=(500,''), B2=(900,''), R=(900,RESTORE),
              H=(500,'_KF2_ALLHD'), M2=(500,MIX), L=(500,LONG), P=(500,MIX+LONG),
              F=(900,MIX+RESTORE), J=(900,WIDEN), U=(740,''), E=(900,MIX+WIDEN),
              C=(500,MIX+LONG+'_KF2_ALLHD_MIDALL'),
              V=(500,LONG+'_ROI20'), W=(500,MIX+LONG+'_ROI20'), N=(900,'_VCOUNT'))
ORDER = [
    ('004','B K S T'), ('034','K B T S'), ('037','S T K B'),
    ('034','A'), ('037','A'), ('004','A'),
    ('004','D M S2'), ('034','M S2 D'), ('037','S2 D M'),
    ('037','B2 R H'), ('004','R H B2'), ('034','H B2 R'),
    ('034','M2 L P F'), ('004','L P F M2'), ('037','P F M2 L'),
    ('004','J U E C'), ('037','U E C J'), ('034','E C J U'),
    ('037','V W'), ('034','W V'), ('004','V W'),
    ('034','N'), ('037','N'), ('004','N'),
]


def spec(case, tag):
    requested, suffix = TRIALS[tag]
    if tag=='U' and case=='004':
        requested = 720
    return f'Q{requested}{BASE}{suffix}_DUMP_INPUT_CASE{case}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',type=Path,help='Compare the archive to the expected recipes')
    parser.add_argument('--partial',action='store_true',help='Only check completed runs')
    args = parser.parse_args()
    seen = set()
    for case, tags in ORDER:
        for tag in tags.split():
            assert (case,tag) not in seen
            seen.add((case,tag))
            command = spec(case,tag)
            if args.check is not None:
                folder = args.check/case/tag
                if args.partial and not (folder/'ok').is_file():
                    continue
                recipe = json.loads((folder/'record.json').read_bytes())['recipe']
                if not recipe.startswith('QP'+command.split('_')[0][1:]+'_') or not recipe.endswith(command[command.index('_'):]):
                    raise ValueError(f'Wrong recipe for {case}/{tag}')
            print(case,tag+':'+command)
    assert seen == {(c,k) for c in ('004','034','037') for k in TRIALS}


if __name__ == '__main__':
    main()
