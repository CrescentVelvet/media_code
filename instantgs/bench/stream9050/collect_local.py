"""Audit the local-error and cross-view depth trials against the §49 recipe."""
import argparse
import csv
import hashlib
from pathlib import Path

import collect_idle as idle
from collect_stream import read, save

LOCAL = '_LOCALSAFE'
BOTH = LOCAL + '_DEPTHVOTE'
TRIALS = dict(A=idle.E, B=idle.E+LOCAL, C=idle.E+BOTH, D=idle.E+BOTH, P=idle.TRIALS['Q'], Q=idle.TRIALS['Q']+BOTH)


def spec(tag, case):
    flags = TRIALS[tag]
    curve = '_CV47' if '_FIX02' in flags else '_CV26'
    return 'Q600'+idle.OPTIONS.replace('_CV22',curve)+flags+'_DUMP_INPUT_CASE'+case


def check_pair(folder, tag, counts):
    """Align surviving rows and check that depth rejection only removes rows."""
    import numpy as np

    def load(name):
        raw = (folder/(name+'.ply')).read_bytes()
        scores = read(folder/'controls'/name/'scores.json')
        assert hashlib.sha256(raw).hexdigest()==scores['sha256']
        data = raw.split(b'end_header\n',1)[1]
        return np.frombuffer(data,'<f4').reshape(-1,62)

    raw, wide, local, output = map(load, ('raw','wide','local','refine240'))
    assert raw.shape == wide.shape == local.shape == (counts['beforeDepth'],62)
    assert len(output) == counts['published']
    if tag == 'D':
        # The PLY contains clamped scales, which can move with the camera distance.
        for x in (local,wide):
            np.testing.assert_array_equal(x[:,3:55],raw[:,3:55])
            np.testing.assert_array_equal(x[:,58:],raw[:,58:])
        np.testing.assert_allclose(local[:,:3],raw[:,:3]*.4+wide[:,:3]*.6,rtol=2e-7,atol=1.e-7)
        assert np.any(local[:,:3]!=raw[:,:3])
    source = local.view('V248').ravel()
    kept = output.view('V248').ravel()
    pos = 0
    for row in kept:
        while pos<len(source) and source[pos]!=row:
            pos += 1
        assert pos<len(source), 'Unexpected change to a surviving splat'
        pos += 1


def collect(root, tags, only336=False):
    idle.collect(root,tags,only336,trials=TRIALS,recipe=spec)
    counts = []
    for case in idle.CASES:
        for tag in tags:
            folder = root/case/tag
            flags = TRIALS[tag]
            _, jobs, marks = read(folder/'refine.json')
            resident = read(folder/'training.json')['numSplats']
            for job in jobs:
                step = job[2]
                resident -= job[10]
                stats = job[14:]
                assert len(stats)=={'A':0,'B':1}.get(tag,2)
                if step%80:
                    assert not any(stats)
                    continue
                protected = stats[-1] if stats else 0
                removed = stats[0] if len(stats)==2 else 0
                n = marks[step//80-1][1]
                assert n+removed <= resident and 0 <= protected <= n+removed
                assert (protected > 0) == (LOCAL in flags and step>80)
                assert (removed > 0) == (BOTH in flags)
                counts.append(dict(case=case,run=tag,extra=step,resident=resident,
                                   beforeDepth=n+removed,protected=protected,removed=removed,published=n))
            if tag in ('C','D'):
                check_pair(folder,tag,counts[-1])
    save(root/'local.csv',counts)
    if only336:
        return
    for tag in ('C','D'):
        if tag not in tags:
            continue
        with (root/f'paired_{tag}.csv').open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        assert len(rows)==len(idle.CASES)*5*4
        for case in idle.CASES:
            for variant in ('raw','wide','local','refine240'):
                dest = root/case/tag/'controls'/variant
                detail = read(dest/'detail480.json')
                subset = [r for r in rows if r['case']==case and r['variant']==variant]
                assert len(subset)==5
                for r,frame in zip(subset,detail['frames'],strict=True):
                    assert r['run']==tag and int(r['frame'])==frame['frame']
                    assert detail['sha256']==r['sha256']==read(dest/'scores.json')['sha256']
                    for key in ('full','face','background'):
                        assert 0<frame[key]<100
                        r[key+'480']=frame[key]
        save(root/f'paired_detail_{tag}.csv',rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--tags',default=''.join(TRIALS))
    parser.add_argument('--only336',action='store_true')
    args = parser.parse_args()
    collect(args.root,args.tags,args.only336)
