"""Verify the paired SH3 exports, actual capture timing, geometric support and switch drags."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
from statistics import mean
import struct

import numpy as np

from collect_settle import TRIALS, check_schedule, curve, read, save, trace_actions
from plan_trials import OPTIONS

CASES = ('006','020','039','101','102','103')
EXPORTS = ('scene','refine80','refine160','raw','refine240')


def spec(case):
    if case not in CASES:
        raise ValueError(case)
    return 'Q600'+OPTIONS.replace('_CV22','_CV26')+TRIALS['S']+'_PAIRAX_DUMP_INPUT_CASE'+case


def records(path):
    with path.open(encoding='utf8') as src:
        return list(csv.DictReader(src))


def axis_check(run):
    a,b = (np.frombuffer((run/(k+'.ply')).read_bytes().split(b'end_header\n',1)[1],'<f4').reshape(-1,62)
           for k in ('raw','refine240'))
    # Identity keys exclude axes. Depth voting may remove an additional row on one side.
    def key(g):
        return np.ascontiguousarray(np.delete(g,[55,56,57],axis=1)).view('V236').ravel()
    _,u,v = np.intersect1d(key(a),key(b),return_indices=True)
    assert len(u)>.99*max(len(a),len(b))
    delta = b[v,55:58]-a[u,55:58]
    assert np.min(delta)>=0 and np.max(delta)>0
    return dict(controlPoints=len(a),protectedPoints=len(b),commonRows=len(u),
                scaleChanged=int(np.any(delta>0,axis=1).sum()))


def switch_phases(key, drags, marks):
    # Timestamps used for the phase differences are monotonic. The loader
    # request in motion.json is a wall-clock timestamp on the UI thread.
    if all(len(m)==11 for m in marks) and all(len(d)==11 for d in drags):
        return  # Stream130
    assert all(len(m)==22 for m in marks) and all(len(d)==12 for d in drags)
    assert len({m[10] for m in marks})==3
    for m in marks:
        read_ms,pack,publish,start,upload,sh,sort,wait,ready,draw,total = [x/1000 for x in m[11:]]
        assert ready in (0,1) and m[4]==3
        assert 0<read_ms<=read_ms+pack<=publish+.01 and publish<=start
        assert 0<sh<=upload and 0<draw and sort>0
        # Sorting overlaps upload. Do not count it twice in the frame total.
        other = total-start-upload-wait-draw
        assert other>=-.01
        yield dict(**key,extra=m[0],readMs=read_ms,packMs=pack,publishMs=publish,
                   queueMs=round(start-publish,3),uploadMs=upload,shMs=sh,sortMs=sort,
                   ready=int(ready),waitMs=wait,otherMs=round(other,3),drawSwapMs=draw,totalMs=total)


def collect(root, *, cases=CASES, recipe=spec):
    phases = []
    runs,views,levels,registrations,calibration,motion = [],[],[],[],[],[]
    orders = set()
    for c in cases:
        d = root/c
        f = d/'S'
        key = dict(case=c,kind='face' if c[0]=='0' else 'object')
        flag = recipe(c)
        assert '_SIGHT' not in flag
        t,a,cap,front = [read(f/(n+'.json')) for n in ('training','record','capture','front')]
        assert a['recipe'].endswith(flag[4:]) and a['source']=='t1798649000'+c
        assert (f/'ok').read_text().strip()==a['id'] and len(cap['before'])==len(cap['after'])==0
        assert t['steps']==a['steps']==t['vkSteps']==t['requestedSteps']==600 and t['pairViews']
        assert t['vkTrainComplete'] and not t['vkTrainFallback'] and not t['vkTrainOverflow']
        assert t['shDegree']==a['sh']==3 and t['viewPasses']==1200
        assert t['gpuEvents']==26 and t['densifyEvents']==17 and t['pruneEvents']==4
        assert t['densityControl'] and t['gpuDensity'] and t['liveLimit']==120000
        assert len(cap['arrivals'])==a['cameras']==t['trainViews']==front['numStreamFrames']==40
        assert [(p['side'],p['steps']) for p in t['vkPhases']]==[(84,300),(168,180),(336,120)]
        assert Counter(t['visitPairs']) == Counter(dict(enumerate(t['visitCounts'])))
        assert min(t['visitCounts'])>0 and front['igsFrames']==list(range(40))
        pace = t['vkCurve'] if '_FIX' in flag else t['growthCurve']
        steps,*_ = curve(t,flag,pace,key,[])
        check_schedule(t,t['visitPairs'][:2*t['beforeFinal']]+t['forecast'],flag,growth_steps=steps)
        orders.add(trace_actions(f,flag,key,[]))
        _,jobs,marks = read(f/'refine.json')
        assert [x[0] for x in marks]==[80,160,240]
        assert [e['to'] for e in t['stream']]==[24,32,40]
        drags = read(f/'motion.json')
        assert len(drags)==2
        phases.extend(switch_phases(key,drags,marks))
        for obs,m in zip(drags,marks[1:],strict=True):
            start,end,inputs,swaps,n50,n67,n100,degree,step,requested,first = obs[:11]
            assert degree==m[4]==3 and step==m[0] and requested<=start<=first<=end
            assert requested<=start<m[3]<end and 0<=n100<=n67<=n50<=swaps
            submitted = sum(start<=j[0]<end for j in jobs)
            motion.append(dict(**key,extra=step,durationMs=end-start,inputs=inputs,swaps=swaps,
                               fps=round(1000*swaps/(end-start),3),over50=n50,over67=n67,over100=n100,
                               touchDelayMs=start-requested,firstSwapObservedMs=first-start,
                               loadMs=m[9],switchMs=m[3]-requested,submitted=submitted))
            if len(obs)==12:
                gap = obs[11]/1000
                assert 0<gap<=end-start and not submitted
                for threshold,nslow in ((50,n50),(67,n67),(100,n100)):
                    assert abs(gap-threshold)<.001 or (gap>threshold)==bool(nslow)
                motion[-1]['maxGapMs'] = gap
        magic,n,seeds,side = struct.unpack_from('<8siii',(f/'input.bin').read_bytes())
        assert (magic,n,side)==(b'IGSINP01',40,336) and seeds>=24
        regs = read(d/'registration.json')
        assert len(regs)==5
        for reg in regs:
            assert reg['tracks']>=reg['inliers']>=50 and reg['left']<reg['frame']<reg['right']
            registrations.append({**key, **reg, 'dense':int(reg.get('dense',False))})
        runs.append(dict(**key,available=read(d/'split.json')['available'],
                         captureMs=cap['stop']-cap['start'],firstMs=a['reviewMs']+a['firstFrameMs'],
                         initMs=t['vkTrainInitMs'],gpuMs=t['vkTrainSegGpuMs'],
                         cuts=' '.join(str(x['at']) for x in t['stream']),byStop=sum(x<=cap['stop'] for x in t['earlyTicks']),
                         fallback=front['fallbackLevel'],prior=int(front['igsPrior']),pairs=front['igsGoodPairs'],
                         supported=front['igsSupported'],sfmPoints=front['numPoints3d'],seeds=seeds,
                         points=t['numSplats'],**axis_check(f)))
        metrics = records(d/'new_views.csv')
        assert len(metrics)==25
        for name in EXPORTS:
            rows = [r for r in metrics if r['export']==name]
            assert [int(r['frame']) for r in rows]==[r['frame'] for r in regs]
            digest = hashlib.sha256((f/(name+'.ply')).read_bytes()).hexdigest()
            assert all(r['case']==c and r['sha256']==digest for r in rows)
            cols = ['full336','subject336','background336','full480','subject480','background480',
                    'lowAlpha','mixed','mixedWrong']
            values = {k:round(mean(float(r[k]) for r in rows),6) if rows[0][k] else '' for k in cols}
            levels.append(dict(**key,export=name,**values))
        views.extend(metrics)
        calib = records(d/'calibration.csv')
        assert len(calib)==7 and all(r['case']==c for r in calib)
        calibration.extend(calib)
    assert len(orders)==1
    if phases:
        assert len(phases)==3*len(cases)
        save(root/'phases.csv',phases)
    for name,rows in [('runs',runs),('views',views),('levels',levels),('motion',motion),
                      ('calibration',calibration),('registration',registrations)]:
        save(root/(name+'.csv'),rows)
        print(name,len(rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    collect(parser.parse_args().root)
