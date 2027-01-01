"""Audit mixed compute-only and foreground balanced growth experiments."""
import argparse
import csv
import hashlib
from pathlib import Path
import re

import numpy as np
from statistics import mean

from collect_arrival import add_detail, P as OLD, F as FIXED
from collect_geometry import read_geometry, save_geometry
from collect_hd600 import check_schedule
from collect_idle import check_trace
from collect_stream import read, save
from collect_visits import GROWTH_STEPS
from plan_trials import CASES, OPTIONS

PREFIX = FIXED.replace('_FACETRACE', '')
P = OLD.replace('_VIEWMORE','_LATESPLIT_VIEWMORE')
LOCK = P[P.index('_VIEWMORE'):].replace('_SIGHT','')+'_IDLELOCK_COMPARE'
FIX = {'004':5, '034':2, '037':3}
TIMING = {1:(253,342,408,26), 2:(240,346,428,60), 3:(224,323,404,60),
          4:(240,335,409,37), 5:(252,344,415,26)}
MODES = dict(A='', B='_FINALGAP', C='_MIDCV44', D='_MIDCV26', E='_MIDCV60',
             F='_FINALGAP_MIDCV44', I='', O='_MIDCV44', W='_MIDCV44_SOFTFRONT',
             X='_MIDCV44_SOFTFRONT')
TRIALS = {k:PREFIX+v+'_COMPUTE' for k,v in MODES.items()}
GUARD = PREFIX+'_MIDCV44_SPLITSAFE_SOFTFRONT'
TRIALS.update(G=GUARD+'_COMPUTE', H=GUARD+'_COMPUTE',
              J=GUARD+LOCK.replace('_MOTION','').replace('_IDLELOCK_COMPARE','_IDLEANCHOR_COMPUTE'))
TRIALS.update(L=PREFIX+LOCK, Y=PREFIX+LOCK, M=PREFIX+'_MIDCV44'+LOCK,
              Z=PREFIX+LOCK.replace('_MOTION','').replace('_COMPARE','_COMPUTE'), P=P,
              Q=P.replace('_VIEWMORE','_MIDCV44_SOFTFRONT_VIEWMORE')+'_IDLEANCHOR')


def recipe(tag, case):
    fixed = 4 if tag in 'IOX' else FIX[case]
    flags = TRIALS[tag].replace('_FIX02', f'_FIX{fixed:02}')
    return 'Q600'+OPTIONS.replace('_CV22','_CV26')+flags+'_DUMP_INPUT_CASE'+case


def curve(t, flags, pace, key, events):
    cuts = [e['at'] for e in t['stream']]
    target = re.search(r'_MIDCV(\d\d)', flags)
    target = int(target[1]) if target else 0
    early = 316 <= cuts[1] < 324
    if early and '_SPLITSAFE' in flags:
        target = 0
    delayed = '_FINALGAP' in flags and cuts[2] > 410
    steps = list(GROWTH_STEPS)
    if early:
        steps[steps.index(324)] = 332
    if delayed:
        steps[steps.index(420)] = 434
    assert [g['step'] for g in t['vkGrowth']] == steps
    actual = 44000
    for g in t['vkGrowth']:
        sn = g['step']
        assert actual==g['before'] and g['after']==actual-g['pruned']+g['added']
        actual = g['after']
        source = {332:324,434:420}.get(sn,sn)
        if source<=444 and (source-60)%24==0:
            k = 1+(source-60)//24
            exponent = pace if sn>=156 else 26
            u = (k/17)**(exponent/10)
            if target and 13<=k<17 and sn>cuts[1]:
                u += ((k/17)**(target/10)-u)*min(1,(k-12)/3)
            cap = min(120000,max(round(44000+76000*u),g['before']+(128 if exponent!=26 else 0)))
            assert abs(cap-g['limit'])<=1, (key,sn,cap,g)
        assert 0<actual<=g['limit']<=120000
        events.append(dict(**key, **g))
    assert t['vkGrowth'][-4]['after']==120000 and actual==t['numSplats']
    return steps, target, delayed


def paired(root, tag):
    with (root/f'paired_{tag}.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==60
    for case in CASES:
        folder = root/case/tag
        reference = None
        for variant in ('raw','wide','local','refine240'):
            ctrl = folder/'controls'/variant
            items = [r for r in rows if r['case']==case and r['variant']==variant]
            src = (folder/(variant+'.ply')).read_bytes()
            sha = hashlib.sha256(src).hexdigest()
            # Match survivors by all immutable bits. Position changes can
            # change depth pruning and scale clamping, but not SH/alpha/rotation.
            data = np.frombuffer(src.split(b'end_header\n',1)[1],'<f4').reshape(-1,62)
            appearance = np.ascontiguousarray(np.c_[data[:,6:55],data[:,58:62]])
            ids = appearance.view('V212').ravel()
            if reference is None:
                reference = ids
            _,i,j = np.intersect1d(reference,ids,return_indices=True)
            assert len(i) >= max(len(reference),len(ids))-.001*len(ids)
            assert np.all(np.diff(j[np.argsort(i)])>0)
            for item in items:
                item['matched'] = len(i)
            assert sha==read(ctrl/'scores.json')['sha256']
            assert all(r['run']==tag and r['sha256']==sha for r in items)
            add_detail(ctrl,items,sha)
    save(root/f'controls_{tag}.csv',rows)


def surface(root):
    rows = []
    cases = [(c,'W') for c in CASES]+[('034','X')]+[('037',k) for k in 'GHJ']
    for name in ['paired_W.csv','paired_X_034.csv']+[f'paired_{k}_037.csv' for k in 'GHJ']:
        with (root/name).open(encoding='utf-8') as f:
            rows.extend(csv.DictReader(f))
    assert len(rows)==70
    for case,tag in cases:
        folder = root/case/tag
        tables = []
        for variant in ('raw','scene'):
            ctrl = folder/'controls'/variant
            items = [r for r in rows if (r['case'],r['run'],r['variant'])==(case,tag,variant)]
            src = (folder/(variant+'.ply')).read_bytes()
            sha = hashlib.sha256(src).hexdigest()
            assert sha==read(ctrl/'scores.json')['sha256']
            assert all(r['sha256']==sha for r in items)
            add_detail(ctrl,items,sha)
            tables.append(np.frombuffer(src.split(b'end_header\n',1)[1],'<f4').reshape(-1,62))
        a,b = tables
        assert np.array_equal(a[:,:54],b[:,:54]) and np.array_equal(a[:,55:],b[:,55:])
        assert np.all(a[:,54]>=b[:,54])
        assert np.sum(a[:,54]>b[:,54])==read(folder/'training.json')['primarySoftened']
    save(root/'surface.csv',rows)


def collect(root):
    data = read_geometry(root,TRIALS,recipe,defects=True,partial=True,steps=600)
    runs,views,motion,levels = data
    expected = {'004':'ABCELMYWPQ','034':'ABCDFLIOMYWXPQ','037':'ACDLYMZWPQGHJ'}
    assert {(r['case'],r['run']) for r in runs}=={(c,k) for c in CASES for k in expected[c]}
    assert (len(runs),len(levels),len(views),len(motion))==(37,51,440,30)
    with (Path(__file__).with_name('arrival_stability')/'runs.csv').open(encoding='utf-8') as f:
        hashes = {(r['case'],r['run']):r['visitHash'] for r in csv.DictReader(f)}
    events,actions,orders = [],[],set()
    for c in CASES:
        ref = read(root/c/'A'/'training.json')
        original = ref['visitPairs'][:2*ref['beforeFinal']]+ref['forecast']
        assert len({r['rgbSha256'] for r in runs if r['case']==c})==1
        for row in (r for r in runs if r['case']==c):
            k = row['run']
            flags = recipe(k,c)
            key = dict(case=c,run=k)
            f = root/c/k
            t = read(f/'training.json')
            assert t['highSide']==336 and t['vkCurve']==26
            assert not t['vkPatchLoss'] and t['vkAbsRank']==('_ABS' in flags)
            visits = hashlib.sha256(bytes(t['visitPairs'])).hexdigest()
            ready = ''
            if '_FIX' in flags:
                fixed = int(re.search(r'_FIX(\d\d)', flags)[1])
                *cuts, pace = TIMING[fixed]
                assert [e['at'] for e in t['stream']]==cuts
                assert visits == hashes[c, {1:'P',2:'Q',3:'B',4:'P',5:'Q'}[fixed]]
                if '_COMPUTE' in flags:
                    ready = read(f/'compute.json')[0]-read(f/'capture.json')['stop']
            else:
                pace = t['growthCurve']
            steps, target, delayed = curve(t,flags,pace,key,events)
            check_schedule(t,original,flags,growth_steps=steps)
            row.update(visitHash=visits,pace=pace,target=target,delayed=int(delayed),readyMs=ready,
                       guarded=int('_SPLITSAFE' in flags and target==0),
                       softened=t.get('primarySoftened',0),frontMs=t.get('primaryMs',''),
                       highMs=t['vkPhases'][-1]['gpuMs'])
            if '_VIEWMORE' in flags:
                orders.add(check_trace(f,flags,key,actions))
                trace = read(f/('compute.json' if '_COMPUTE' in flags else 'refine.json'))[1]
                for action,job in zip(actions[-12:],trace[19::20],strict=True):
                    removed,protected = job[14:]
                    assert action['extra']==job[2] and 0<=max(removed,protected)<=action['resident']
                    assert min(removed,protected)>=0
                    if job[2]%80:
                        assert not (removed or protected)
                    if job[2] in (160,240):
                        assert protected>0
                    action.update(depthRejected=removed,positionProtected=protected)
    assert len(orders)==1 and len(events)==962 and len(actions)==204
    for r in runs+levels:
        case,run,step = r['case'],r['run'],r.get('extra',0)
        folder = root/case/run
        items = [v for v in views if (v['case'],v['run'],v['extra'])==(case,run,step)]
        add_detail(folder/f'step{step}' if step else folder,items,r['sha256'])
        for field in ('full480','face480','background480'):
            r[field] = round(mean(x[field] for x in items),6)
    for tag in ('M','Y'):
        paired(root,tag)
    surface(root)
    save_geometry(root,*data)
    save(root/'events.csv',events)
    save(root/'actions.csv',actions)
    print(f'{len(runs)} first exports, {len(levels)} updates, {len(views)} holdouts, {len(motion)} drags')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    collect(parser.parse_args().root)
