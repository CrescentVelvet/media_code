"""Audit 40-view mobile stop/resume experiments and same-state background exports."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
from statistics import mean, pstdev

import numpy as np

from collect_arrival import add_detail
from collect_curve import FIX, GUARD, LOCK, P, TIMING, curve
from collect_geometry import read_geometry, save_geometry
from collect_hd600 import check_schedule
from collect_idle import check_trace
from collect_stream import read, save
from plan_trials import CASES, OPTIONS


BASE = GUARD + LOCK.replace('_MOTION','').replace('_IDLELOCK_COMPARE','_IDLEANCHOR')
LIVE = P.replace('_VIEWMORE','_MIDCV44_SPLITSAFE_SOFTFRONT_VIEWMORE')+'_IDLEANCHOR'
REPEAT = {'A':'AFH','B':'BDI','C':'CEG'}
TRIALS = {}
for mode, tags in enumerate(REPEAT.values()):
    for i, tag in enumerate(tags):
        rule = f'_RESTED{mode:02}' if mode else ''
        TRIALS[tag] = BASE+rule+('_CHECKREST' if i else '')+'_COMPUTE'
for tags, extra in [('WX','_SHEET08'), ('YZ','_SHEET12_AREADC')]:
    for tag in tags:
        TRIALS[tag] = GUARD+extra+'_LITGAP_COMPUTE'
TRIALS.update(P=LIVE, Q=LIVE.replace('_VIEWMORE','_SHEET12_AREADC_LITGAP_VIEWMORE')+'_RESTED01')
OFF = LIVE.replace('_SIGHT','')
TRIALS['T'] = BASE+'_AXISHOLD_RESTGAP12_PAIRAX_COMPUTE'
TRIALS.update(S=OFF+'_AXISHOLD', U=OFF, V=OFF+'_RESTED01_RESTGAP12')


def recipe(tag, case):
    fixed = 4 if tag in 'XZ' else FIX[case]
    flags = TRIALS[tag].replace('_FIX02', f'_FIX{fixed:02}')
    return 'Q600'+OPTIONS.replace('_CV22','_CV26')+flags+'_DUMP_INPUT_CASE'+case


def surfaces(root):
    rows = []
    for tag in 'WXYZ':
        suffix = '_034' if tag in 'XZ' else ''
        with (root/f'paired_{tag}{suffix}.csv').open(encoding='utf-8') as f:
            rows.extend(csv.DictReader(f))
        for case in (['034'] if suffix else CASES):
            folder = root/case/tag
            tables = []
            for variant in ('raw','wide','scene'):
                items = [r for r in rows if (r['case'],r['run'],r['variant'])==(case,tag,variant)]
                src = (folder/(variant+'.ply')).read_bytes()
                sha = hashlib.sha256(src).hexdigest()
                ctrl = folder/'controls'/variant
                assert sha==read(ctrl/'scores.json')['sha256']
                assert len(items)==5 and all(r['sha256']==sha for r in items)
                add_detail(ctrl,items,sha)
                tables.append(np.frombuffer(src.split(b'end_header\n',1)[1],'<f4').reshape(-1,62))
            a,wide,gated = tables
            assert np.isfinite(a).all() and len(a)==len(wide)==len(gated)
            assert np.all(gated[:,55:58]<=wide[:,55:58])
            for variant,b in zip(('raw','wide','scene'),tables,strict=True):
                # SH1..3, opacity, rotation and centres must follow the exact
                # same rows. Only the two major axes and optional DC may change.
                assert np.isfinite(b).all()
                for s in (slice(0,6), slice(9,55), slice(58,62)):
                    assert np.array_equal(a[:,s],b[:,s])
                scale = b[:,55:58]-a[:,55:58]
                assert scale.min()>=0 and np.all(scale.min(axis=1)==0)
                assert scale.max()<=np.log1p(.12 if tag in 'YZ' else .08)+1.e-5
                affected = (b[:,6:9]!=a[:,6:9]).any(axis=1)
                if tag in 'WX':
                    assert not affected.any()
                else:
                    assert (b[:,6:9]<=a[:,6:9]).all()
                footprint = scale.max(axis=1)>0
                count = int((footprint|affected).sum())
                if variant=='scene':
                    # The trainer counts candidates before the PLY angular
                    # clamp. Expansion of two saturated axes can be invisible.
                    train = read(folder/'training.json')
                    hidden = train['primaryExtended']-count
                    if hidden:
                        cameras = np.array([v['c2w'] for v in read(folder/'cameras.json')['cameras']])
                        eyes = cameras.reshape(-1,4,4)[:,:3,3]
                        d2 = np.minimum.reduce([((a[:,:3]-eye)**2).sum(1) for eye in eyes])
                        limit = np.log(.04*np.sqrt(np.maximum(d2,1.e-12)))
                        capped = (np.abs(a[:,55:58]-limit[:,None])<.0001).sum(axis=1)>=2
                        assert 0<hidden<=min(train['scaleLimited'],np.sum(capped & ~footprint))
                        assert hidden<=.001*train['primaryExtended']
                for r in rows:
                    if (r['case'],r['run'],r['variant'])==(case,tag,variant):
                        r.update(modified=count,widened=int(footprint.sum()),adjustedDC=int(affected.sum()))
    assert len(rows)==120
    save(root/'surfaces.csv',rows)


def axis_controls(root):
    with (root/'paired_T.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==45
    for case in CASES:
        folder = root/case/'T'
        support = {}
        for variant in ('raw','wide','refine240'):
            items = [r for r in rows if r['case']==case and r['variant']==variant]
            sha = hashlib.sha256((folder/(variant+'.ply')).read_bytes()).hexdigest()
            ctrl = folder/'controls'/variant
            assert len(items)==5 and all(r['sha256']==sha for r in items)
            assert sha==read(ctrl/'scores.json')['sha256']
            if variant=='refine240':
                assert sha==read(folder/'step240'/'scores.json')['sha256']
            for row in items:
                assert support.setdefault(row['frame'],row['common'])==row['common']
            add_detail(ctrl,items,sha)
        assert len(support)==5
    save(root/'axes.csv',rows)


def trace_actions(folder, flags, key, actions):
    order = check_trace(folder,flags,key,actions)
    trace = read(folder/('compute.json' if '_COMPUTE' in flags else 'refine.json'))[1]
    prior = 0
    for action,job in zip(actions[-12:],trace[19::20],strict=True):
        removed,protected,stopped,resumed,extended,*audit = job[14:]
        sn = job[2]
        assert action['extra']==sn and len(audit) in (0,2)
        assert all(0<=v<=action['resident'] for v in job[14:])
        if sn%80:
            assert not any(job[14:])
        elif sn in (80,160):
            assert bool(stopped)==('_RESTED' in flags)
            assert resumed<=prior
        if sn%80==0:
            assert bool(extended)==('_SHEET' in flags or '_RESTGAP' in flags)
        checked,changed = audit if audit else (0,0)
        if sn in (160,240):
            assert protected>0
            if '_CHECKREST' in flags:
                assert prior-action['gpuPruned']<=checked<=prior and changed==0, (key,sn,job[14:])
        # At 240 there is no next segment. Do not double-count the last mask.
        scheduled = sn in (80,160)
        if scheduled:
            prior = stopped
        action.update(depthRejected=removed,positionProtected=protected,
                      nextPaused=stopped if scheduled else '',resumed=resumed if scheduled else '',
                      extended=extended,checked=checked if '_CHECKREST' in flags else '',
                      changed=changed if '_CHECKREST' in flags else '')
    return order

def repeat_summary(root,views):
    rows = []
    by_id = {(v['run'],v['extra'],v['frame']):v for v in views if v['case']=='037'}
    for mode,tags in REPEAT.items():
        for frame in sorted(set(k[2] for k in by_id)):
            for field in ('face','face480'):
                result = dict(mode=mode,runs=tags,frame=frame,metric=field)
                for step in (0,80,160,240):
                    vals = [by_id[tag,step,frame][field] for tag in tags]
                    result[f'mean{step}'] = round(mean(vals),6)
                    result[f'std{step}'] = round(pstdev(vals),6)
                drift = [by_id[tag,240,frame][field]-by_id[tag,80,frame][field] for tag in tags]
                result.update(delta=round(mean(drift),6),worst=round(min(drift),6),drops=sum(d<0 for d in drift))
                rows.append(result)
    save(root/'repeat.csv',rows)


def collect(root):
    data = read_geometry(root,TRIALS,recipe,defects=True,partial=True,steps=600)
    runs,views,motion,levels = data
    expected = {'004':'ABCWYPQUVTS','034':'ABCWXYZPQUVTS','037':'ABCDEFGHIWYPQUVTS'}
    assert {(r['case'],r['run']) for r in runs}=={(c,k) for c in CASES for k in expected[c]}
    assert (len(runs),len(levels),len(views),len(motion))==(41,99,700,30)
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
            assert not t['vkPatchLoss'] and not t['vkAbsRank'] and t['primaryViews']==8
            visits = hashlib.sha256(bytes(t['visitPairs'])).hexdigest()
            ready = ''
            if '_FIX' in flags:
                fixed = int(re.search(r'_FIX(\d\d)', flags)[1])
                *cuts, pace = TIMING[fixed]
                assert [e['at'] for e in t['stream']]==cuts
                assert visits == hashes[c, {2:'Q',3:'B',4:'P',5:'Q'}[fixed]]
                ready = read(f/'compute.json')[0]-read(f/'capture.json')['stop']
            else:
                pace = t['growthCurve']
            steps,target,delayed = curve(t,flags,pace,key,events)
            check_schedule(t,original,flags,growth_steps=steps)
            assert not delayed and bool(t['primaryExtended'])==('_SHEET' in flags)
            row.update(visitHash=visits,pace=pace,target=target,readyMs=ready,
                       softened=t['primarySoftened'],extended=t['primaryExtended'],
                       frontMs=t['primaryMs'],highMs=t['vkPhases'][-1]['gpuMs'])
            if '_VIEWMORE' in flags:
                orders.add(trace_actions(f,flags,key,actions))
    assert len(orders)==1 and len(events)==1066 and len(actions)==396
    for r in runs+levels:
        case,run,step = r['case'],r['run'],r.get('extra',0)
        folder = root/case/run
        items = [v for v in views if (v['case'],v['run'],v['extra'])==(case,run,step)]
        add_detail(folder/f'step{step}' if step else folder,items,r['sha256'])
        for field in ('full480','face480','background480'):
            r[field] = round(mean(x[field] for x in items),6)
    with (root/'common.csv').open(encoding='utf-8') as f:
        common = list(csv.DictReader(f))
    lookup = {(g,v['case'],v['run'],v['extra'],v['frame'])
              for g in ('PQ','UV','US') for v in views if v['run'] in g}
    assert len(common)==len(lookup)==360
    assert {(r['group'],r['case'],r['run'],int(r['extra']),int(r['frame'])) for r in common}==lookup
    pixels = {}
    for r in common:
        group = r['group']
        assert group in ('PQ','UV','US') and r['run'] in group
        n = int(r['pixels'])
        assert n>0 and pixels.setdefault((r['case'],group,r['frame']),n)==n
        assert 0<=float(r['mixedWrong'])<=float(r['mixed'])<=100
    with (root/'components.csv').open(encoding='utf-8') as f:
        probes = list(csv.DictReader(f))
    frame_scores = {(v['run'],v['extra'],v['frame']):v['face'] for v in views if v['case']=='037'}
    assert len(probes)==len({(r['run'],r['frame'],r['reset']) for r in probes})==585
    for r in probes:
        assert r['group'] in REPEAT.values() and r['run'] in r['group']
        for step in (80,240):
            assert abs(float(r[f'face{step}'])-frame_scores[r['run'],step,int(r['frame'])])<1e-5
        assert abs(float(r['hybrid'])-float(r['face240'])-float(r['delta']))<2e-6
    surfaces(root)
    axis_controls(root)
    repeat_summary(root,views)
    save_geometry(root,*data)
    save(root/'events.csv',events)
    save(root/'actions.csv',actions)
    print(f'{len(runs)} first exports, {len(levels)} updates, {len(views)} holdouts, {len(motion)} drags')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    collect(parser.parse_args().root)
