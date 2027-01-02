"""Audit matching offline replays and merge six-case CSVs without copying any images."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
import struct

CASES = ('006','020','039','101','102','103')
COUNTS = dict(runs=6, motion=12, phases=18, levels=30, views=150, registration=30)


def inputs(folder, case):
    clip = folder / ('t1798649000'+case)
    files = [folder/'split.json', clip/'ar_frames_meta.bin', clip/'record.json',
             *sorted((clip/'raw').glob('*.rgb')), *sorted((folder/'registration_raw').glob('*.rgb'))]
    assert len(files)==3+40+45
    h = sha256()
    for path in files:
        h.update(path.relative_to(folder).as_posix().encode()+b'\0')
        h.update(sha256(path.read_bytes()).digest())
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def stress(root, arm):
    # Both builds load the same A files in case order, six switches per scene.
    data = json.loads((root/f'stress{arm}.json').read_bytes())
    assert len(data)==36
    for i,obs in enumerate(data):
        k,j,step,ms,count,swaps,gap,n50,n100,delay,latency,*phase = obs
        assert (k,j)==divmod(i,6) and step==(160 if j%2==0 else 240)
        assert 224<=delay<ms and 0<latency<ms-delay and min(count,swaps,gap)>0
        assert n50>=n100>=0 and bool(n50)==(gap>50000) and bool(n100)==(gap>100000)
        assert len(phase)==11 and 0<phase[-1]<=1000*(latency+2)
        assert phase[8] in (0,1000) and phase[4]>=phase[5]>0
        yield dict(arm=arm,case=CASES[k],trial=j+1,extra=step,durationMs=ms,inputs=count,
                   swaps=swaps,fps=round(swaps*1000/ms,3),maxGapMs=gap/1000,over50=n50,
                   over100=n100,dragBeforeMs=delay,switchMs=latency,readMs=phase[0]/1000,
                   packMs=phase[1]/1000,uploadMs=phase[4]/1000,shMs=phase[5]/1000,
                   sortMs=phase[6]/1000,ready=phase[8]//1000,waitMs=phase[7]/1000,
                   drawSwapMs=phase[9]/1000,totalMs=phase[10]/1000)


def collect(root, arms, with_stress=False):
    tables = {name: [] for name in COUNTS}
    hashes, views, training, seeds = {}, {}, {}, {}
    for arm in arms:
        folder = root/arm
        for name, count in COUNTS.items():
            rows = read(folder/(name+'.csv'))
            assert len(rows)==count and sorted(set(r['case'] for r in rows))==list(CASES)
            tables[name].extend(dict(arm=arm,**r) for r in rows)
        for case in CASES:
            d = folder/case
            h = inputs(d,case)
            assert hashes.setdefault(case,h)==h, (arm,case)
            run, = [r for r in tables['runs'] if r['arm']==arm and r['case']==case]
            binary = (d/'S/input.bin').read_bytes()
            magic,n,points,side = struct.unpack_from('<8siii',binary)
            assert (magic,n,side)==(b'IGSINP01',40,336) and points==int(run['seeds'])
            offset = 20+n*(108+side*side*3)
            assert len(binary)==offset+12*points
            pixels = sha256(binary[:offset]).hexdigest()
            cameras = sha256((d/'S/cameras.json').read_bytes()).hexdigest()
            assert training.setdefault(case,(pixels,cameras))==(pixels,cameras)
            xyz = struct.unpack_from(f'<{points*3}f',binary,offset)
            delta = [abs(a-b) for a,b in zip(seeds.setdefault(case,xyz),xyz,strict=True)]
            run.update(sourceSHA=h,inputSHA=sha256(binary).hexdigest(),cameraSHA=cameras,
                       changedCoords=sum(x!=0 for x in delta),maxCoordDelta=max(delta))
            frames = [(r['frame'],r['left'],r['right']) for r in tables['registration']
                      if r['arm']==arm and r['case']==case]
            assert len(frames)==5 and frames==views.setdefault(case,frames)
            phases = [r for r in tables['phases'] if r['arm']==arm and r['case']==case]
            drags = [r for r in tables['motion'] if r['arm']==arm and r['case']==case]
            assert [r['extra'] for r in phases]==['80','160','240']
            assert [r['extra'] for r in drags]==['160','240']
            for m,p in zip(drags, phases[1:], strict=True):
                assert m['submitted']=='0' and float(m['maxGapMs'])>0
                assert float(p['totalMs']) <= float(m['switchMs'])+2
                assert abs(float(m['fps'])-1000*int(m['swaps'])/int(m['durationMs']))<.001
        motion = [r for r in tables['motion'] if r['arm']==arm]
        print(arm,'mean fps',round(mean(float(r['fps']) for r in motion),3),
              'max ms',max(float(r['maxGapMs']) for r in motion),
              'over 50/100',*(sum(int(r[k]) for r in motion) for k in ('over50','over100')))
    if with_stress:
        tables['stress'] = [row for arm in ('B','C') for row in stress(root, arm)]
    out = root/'comparison'
    out.mkdir(exist_ok=True)
    for name,rows in tables.items():
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--arms',nargs='+',default=['A','B','C'])
    parser.add_argument('--stress',action='store_true')
    args = parser.parse_args()
    collect(args.root,args.arms,args.stress)
