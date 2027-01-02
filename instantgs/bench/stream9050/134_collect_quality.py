"""Audit the fixed 600-step schedule, pose recovery and six matched viewer runs."""
import argparse
import hashlib
import re
from pathlib import Path
from statistics import mean
import runpy

from collect_stream import read, save
from collect_visits import GROWTH_STEPS

HERE = Path(__file__).parent
checks = runpy.run_path(str(HERE/'130c_collect_captures.py'))
inputs = runpy.run_path(str(HERE/'132_compare_switch.py'))['inputs']
cases, records = checks['CASES'], checks['records']
cuts = [(219,313,380),(235,325,389),(235,313,380),(219,325,380),
        (219,313,389),(235,325,380),(235,313,389),(177,253,313)]


def verify(folder, case, fixed):
    def recipe(c):
        base = checks['spec'](c)
        if fixed:
            return base.replace('_PACED_CADENCE',f'_FIX{fixed:02}')
        return base.replace('_DUMP_INPUT','_POSEGRID_DUMP_INPUT')

    t = read(folder/case/'S'/'training.json')
    short = 0 < t.get('captureIntervalMs',0) < 200
    schedule = fixed or (8 if short else 1)
    assert [s['at'] for s in t['stream']]==list(cuts[schedule-1])
    assert [s['step'] for s in t['vkGrowth']]==list(GROWTH_STEPS)
    assert fixed or t['poseGrid']
    return recipe, schedule


def collect(root, names):
    tables = {k:[] for k in ('runs','motion','registration','levels','views')}
    audit, growth = [], []
    sequences = {}
    previous = {r['case']: r for r in records(HERE/'switch/runs.csv') if r['arm']=='C'}
    assert len(set(names))==len(names)
    for arm in names:
        folder = root/arm
        group = arm in ('G','V')
        timing = arm[0] in ('F','R')
        subset = cases if group else ('102',) if timing else ('103',)
        fixed = int(arm[-1]) if timing else 8 if arm in ('O','P','Q','D','E','H') else 0
        grid = {}
        for c in subset:
            recipe, grid[c] = verify(folder,c,fixed)
        checks['collect'](folder,cases=subset,recipe=recipe)
        for name, rows in tables.items():
            rows.extend(dict(arm=arm,**r) for r in records(folder/(name+'.csv')))
        for c in subset:
            d = folder/c/'S'
            t,f = read(d/'training.json'),read(d/'front.json')
            def digest(seq):
                return hashlib.sha256(bytes(seq)).hexdigest()
            run, = [r for r in tables['runs'] if r['arm']==arm and r['case']==c]
            binary = (d/'input.bin').read_bytes()
            offset = 20+40*108
            end = offset+40*336**2*3
            assert len(binary)==end+12*int(run['seeds'])
            rgb = digest(binary[offset:end])
            cameras = digest((d/'cameras.json').read_bytes())
            assert sequences.setdefault(('rgb',c),rgb)==rgb
            source = inputs(d.parent,c)
            assert source==previous[c]['sourceSHA']
            if c!='103' or f['fallbackLevel']==3:
                assert cameras==previous[c]['cameraSHA']
            run.update(sourceSHA=source,cameraSHA=cameras,rgbSHA=rgb,inputSHA=digest(binary))
            pairs = digest(t['visitPairs'])
            idle = digest([i for j in read(d/'refine.json')[1] for i in j[3:5]])
            assert sequences.setdefault(('idle',),idle)==idle
            key=(c,grid[c])
            assert sequences.setdefault(key,pairs)==pairs, (arm,c,'visit mismatch')
            log = (d.parent/'pose.log').read_text(encoding='utf-8')
            if 'IGS_ORBIT n=10 obs=' in log:
                log = log[log.rfind('IGS_ORBIT n=10 obs='):]
            matches = re.findall(r'IGS_ORBIT n=40 obs=(\d+) inliers=(\d+)',log)
            support = re.findall(r'IGS_ORBIT n=40 supported=(\d+) component=(\d+) need=\d+ median=(\d+) min=\d+ counts=([^\r\n]+)',log)
            info = {}
            if matches:
                info.update(observations=matches[-1][0],inliers=matches[-1][1])
            if support:
                n, size, median, counts = support[-1]
                info.update(cameras=n,component=size,medianSupport=median,
                            minSupport=min(int(x) for x in re.findall(r'(\d+)/',counts)))
            if f['focalGateReason']=='orbit_retry':
                assert not f['fallbackLevel'] and f['numRegistered']==40 and f['numPoints3d']>=24
                assert info['component']=='40' and info['minSupport']>=12
                assert int(info['inliers'])*5 >= int(info['observations'])*4
            sn = [g['step'] for g in t['vkGrowth']]
            for g in t['vkGrowth']:
                growth.append(dict(arm=arm,case=c,**g))
            rows = [r for r in tables['views'] if r['arm']==arm and r['case']==c and r['export']=='scene']
            assert len(rows)==5 and (c!='102' or int(rows[-1]['frame'])==221)
            audit.append(dict(arm=arm,case=c,cuts=' '.join(str(s['at']) for s in t['stream']),
                              pose24=t['stream'][0]['injected'],pose32=t['stream'][1]['injected'],
                              pose40=t['stream'][2]['injected'],pruned390=t['vkGrowth'][sn.index(390)]['pruned'],
                              bg221=rows[-1]['background336'] if c=='102' else '',
                              registered=f['numRegistered'],fallback=f['fallbackLevel'],landmarks=f['numPoints3d'],
                              ar=f['igsArMedian'],ba=f['igsBaMedian'],usedAR=f['igsPrior'],
                              residual=f['medianRmsPx'],reason=f['focalGateReason'],baMs=f['baMs'],frontendMs=f['totalMs'],
                              pairSHA=pairs,idleSHA=idle,grid=grid[c],interval=t.get('captureIntervalMs',''),
                              rolling=f['rollingShutterActive'],
                              **{k:info.get(k,'') for k in ('observations','inliers','cameras','component',
                                                            'medianSupport','minSupport')}))
    out = root/'summary'
    out.mkdir(exist_ok=True)
    for k,v in dict(**tables,audit=audit,growth=growth).items():
        save(out/(k+'.csv'),v)
    if 'V' in names and 'T' in names:
        # The only change after the five regular cases was in the
        # previously failed final BA branch. T removes extra pair seeds.
        selected = []
        for c in cases:
            arm = 'T' if c=='103' else 'V'
            def rows(table):
                return [r for r in tables[table] if (r['arm'],r['case'])==(arm,c)]
            run, = rows('runs')
            assert int(run['fallback'])==0
            drags = rows('motion')
            assert len(drags)==2
            check, = [a for a in audit if (a['arm'],a['case'])==(arm,c)]
            assert check['interval'] and check['component']=='40'
            assert (check['reason']=='orbit_retry')==(c=='103')
            scores = {r['export']:r for r in rows('levels')}
            selected.append(dict(arm=arm,case=c,kind=run['kind'],cuts=run['cuts'],
                                 firstMs=run['firstMs'],fps=round(mean(float(x['fps']) for x in drags),4),
                                 maxGapMs=max(float(x['maxGapMs']) for x in drags),
                                 **{e+'_'+k:scores[e][k] for e in ('scene','refine240')
                                    for k in ('full336','subject336','background336',
                                              'full480','subject480','background480')}))
        save(out/'selected.csv',selected)
    print('OK',len(audit),'runs',len(growth),'density events')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('names',nargs='+')
    args=parser.parse_args()
    collect(args.root,args.names)
