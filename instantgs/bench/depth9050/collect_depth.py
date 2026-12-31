"""Audit on-device runs, PC depth provenance and fixed unseen-view scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np
from infer_depth import training
from plan_trials import spec as trial_spec

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BENCH/'balanced9050'))
from compare_balanced import render

CASES = ['004','034','037']
GROUPS = {
    '均衡开关 · 全视角减步': ['B','U','J','N'],
    '500 步 · 深度初始化': ['B','S','D','M'],
    '2° 选帧与减步': ['B','K','A','R'],
    '500 步 · 筛帧和恢复高清全视角': ['B','S','T','H'],
    '混合初始化与高清步数': ['B2','M2','L','P'],
    '自适应预算与混合初始化': ['B2','R','F','P'],
    '500 步 · 换序复测': ['S','S2','M','M2'],
    '相同减步预算 · 全视角与分阶段选帧': ['U','A','R','J'],
    '168² 恢复全部视角 · 混合初始化': ['B2','J','E','C'],
    '500 步 · 延长高清与选帧组合': ['S2','M2','P','C'],
    '500 步 · 人像优化与混合初始化': ['B','P','V','W'],
    '900 步 · 基准波动': ['B','B2','S','S2'],
}
NAMES = dict(N='按角度定步 · 全视角', V='500 立体 · 人像', W='500 混合 · 人像', U='等预算全视角', J='168² 起全视角', E='168² 起全视角 + 混合',
             C='500 组合 · 高清180', GT='留出参考', B='900 基准', B2='900 复测', S='500 立体', S2='500 立体复测',
             D='500 纯深度', M='500 混合', M2='500 混合复测', K='900 选帧', T='500 选帧',
             A='选帧减步', R='减步 + 高清全视角', H='500 高清全视角',
             L='500 立体 · 高清180', P='500 混合 · 高清180', F='减步 + 高清全视角 + 混合')
RUNS = sorted(set(NAMES)-{'GT'})


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def depth(folder):
    meta = read(folder/'fusion.json')
    scales = rows(folder/'scales.csv')
    if (sha(folder/'dp2.bin') != meta['seedSHA256'] or sha(folder/'input.bin') != meta['inputSHA256']
            or len(scales) != 50 or set(int(v['view']) for v in scales) != set(range(40))):
        raise ValueError(f'Bad depth provenance in {folder}')
    poses,K,rgb,P = training(folder)
    data = (folder/'dp2.bin').read_bytes()
    cameras = np.frombuffer(data,'<f4',1000,16).reshape(40,25)
    np.testing.assert_array_equal(cameras,np.hstack((poses.reshape(40,16),K.reshape(40,9))))
    sample = rgb.reshape(40,-1)[:,::211].tobytes()
    if data[4016:4016+len(sample)] != sample:
        raise ValueError('Seed colors mismatch')
    a = np.frombuffer(data, '<f4', offset=4016+len(sample)).reshape(44000,8)
    i = a[:,3].astype(int)
    q = np.einsum('bi,bij->bj',a[:,:3]-poses[i,:3,3],poses[i,:3,:3])
    uv = q[:,:2]/q[:,2,None]*K[i,:2,:2].diagonal(axis1=1,axis2=2)+K[i,:2,2]
    error = np.abs(uv-a[:,4:6]-.5)
    if not (np.isfinite(a).all() and (q[:,2]>.01).all() and error.max()<.1 and len(set(i))==40):
        raise ValueError('Bad seed projection')
    result = dict(case=folder.name, landmarks=len(P), points=meta['points'], seeds=len(a),
                  seedZ99=round(float(np.percentile(q[:,2],99)),4), seedMaxReproj=float(error.max()),
                  **{k:meta[k] for k in ('loadSec','inferSec','peakGiB','fusionSec','inputSHA256','seedSHA256')})
    for key in ('scale','rawZPct','globalZPct','fusedZPct'):
        result[key] = median(float(r[key]) for r in scales)
    return result,[dict(case=folder.name,**x) for x in scales]


def run(folder, score, sampled):
    case,tag = folder.parent.name,folder.name
    rec, t, front = (read(folder/f'{x}.json') for x in ('record','training','front'))
    command = trial_spec(case,tag)
    if not rec['recipe'].endswith(command[command.index('_'):]):
        raise ValueError(f'Unexpected recipe in {folder}')
    spec = rec['recipe'].split('_DUMP_INPUT')[0]
    flags = set(spec.split('_'))
    auto = tag in ('A','R','F','J','E','N')
    angular = tag in ('K','T','A','R','H','F','J','E','C')
    mid = tag in ('J','E','C')
    restore = mid or tag in ('R','H','F')
    mix = tag in ('M','M2','P','F','E','C','W')
    pc = mix or tag=='D'
    long_hd = tag in ('L','P','C','V','W')
    limit = 900 if auto or tag in ('B','B2','K') else 500
    if tag=='U':
        limit = 720 if case=='004' else 740
    ids = sampled if angular else list(range(40))
    full = 40 if restore else len(ids)
    planned = 20*((limit*len(sampled)+400)//800) if auto else limit
    steps = t['steps']
    attributes = dict(KF2=angular, ALLHD=restore, MIDALL=mid, AUTOPAIR=auto and tag!='N', VCOUNT=tag=='N', DPSEED=pc, DPMIX=mix,
                      Q34=long_hd,H64=long_hd,ROI20=tag in ('V','W'))
    visit_ok = (tag=='N' or not auto or (sum(t['viewVisits'])==2*steps and
                sum(t['fullVisits'])==2*(steps-t['lowSteps']) and
                sum(v>0 for v in t['fullVisits'])==full))
    if not (all((name in flags)==enabled for name,enabled in attributes.items())
            and {'GPU45','GPU47','SH3','IM01','IM02','PRIME','LEAD','ENC','ANG04','CV22'} <= flags
            and (t['faceViews']>0)==(tag in ('V','W')) and t['faceErrors']==0
            and rec['source']=='t1798649000'+case and rec['id']==(folder/'ok').read_text().strip()
            and rec['cameras']==front['numStreamFrames']==front['numPoseKfs']==t['numPosedViews']==40
            and front['igsFrames']==list(range(40)) and front['frontendBackend']=='ar_sfm'
            and rec['sh']==t['shDegree']==3 and t['pairViews'] and t['viewPasses']==2*steps
            and t['gpuDensity'] and t['densityControl'] and t['pruneEvents']==4 and t['densifyEvents']==17
            and t['initialGaussians']==44000 and t['liveLimit']==120000 and t['peakLive']<=120000
            and t.get('pcSeeds',0)==(22000 if mix else 44000 if pc else 0)
            and t.get('midTrainViews',len(ids))==(40 if mid else len(ids))
            and t.get('budgetViews',len(ids))==(len(sampled) if tag=='N' else len(ids))
            and t['trainIds']==ids and t['trainViews']==len(ids) and t['imScored']==full and visit_ok
            and t['vkTrainComplete'] and not t['vkTrainOverflow'] and not t['vkTrainFallback']
            and steps==t['vkSteps']==rec['steps']==int(score['steps']) and t['requestedSteps']==limit
            and t.get('plannedSteps',steps)==planned and (steps<=planned if auto and tag!='N' else steps==planned)
            and t['quarterSteps']==planned*(34 if long_hd else 50)//100
            and t['lowSteps']==planned*(64 if long_hd else 80)//100 and t['highSide']==336
            and len(t['vkGrowth'])==t['gpuEvents'] and t['vkGrowth'][-1]['step']==steps
            and rec['firstFrameMs']==int(score['firstMs']) and rec['splats']==int(score['points'])
            and sha(folder/'scene.ply')==read(folder/'scores.json')['sha256']):
        raise ValueError(f'Bad phone experiment {folder}')
    return dict(case=case,run=tag,posed=40,budgetViews=t.get("budgetViews",len(ids)),coarseViews=len(ids),midViews=40 if mid else len(ids),highViews=full,requested=limit,
                planned=planned,steps=steps,high=steps-t['lowSteps'],tailChecks=t.get('tailChecks',0),
                gainDb=t.get('tailGainDb',0),initial=t['initialGaussians'],pcSeeds=t.get('pcSeeds',0),
                faceViews=t['faceViews'],faceMs=t['faceMs'],points=rec['splats'],densityEvents=t['gpuEvents'],warm=int(t.get('pipelineReused',False)),
                frontMs=front['totalMs'],preprocMs=t['preprocMs'],gpuMs=t['vkTrainSegGpuMs'],
                firstMs=rec['firstFrameMs'],fromRawMs=rec['firstFrameMs']+rec['reviewMs'],
                full=score['full'],face=score['face'],faceBad=score['faceBad'],recipe=spec)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--compare',action='store_true')
    parser.add_argument('--summary',action='store_true',help='Use published tables only')
    args = parser.parse_args()
    root = args.root
    if args.summary:
        runs = rows(root/'runs.csv')
    else:
        summary = {(r['case'],r['run']):r for r in rows(root/'summary.csv')}
        values = rows(root/'per_view.csv')
        coverage = rows(BENCH/'adam9050/coverage.csv')
        runs,views,depths,scales = [],[],[],[]
        for case in CASES:
            item,details = depth(root/case)
            depths.append(item)
            scales.extend(details)
            sample, = [r for r in coverage if r['case']==case and r['gap']=='2']
            sampled = list(map(int,sample['trainIndices'].split()))
            hold = [f['frame'] for f in read(root/case/'registration.json')]
            for tag in RUNS:
                r = run(root/case/tag,summary[case,tag],sampled)
                v = [x for x in values if x['case']==case and x['run']==tag]
                if ([int(x['frame']) for x in v]!=hold or len(set(hold))!=5 or
                    any(abs(mean(float(x[k]) for x in v)-float(r[k]))>.0001 for k in ('full','face'))):
                    raise ValueError(f'Bad scores {case}/{tag}')
                runs.append(r)
                views.extend(v)
        visibility = rows(root/'visibility.csv')
        tags = set('B S D M A R J U E P F C K L W V N'.split())
        expected = {(v['case'],v['run'],v['frame'],region) for v in views
                    if v['run'] in tags for region in ('inner','face')}
        actual = {(v['case'],v['run'],v['frame'],v['region']) for v in visibility}
        if expected != actual or len(actual) != len(visibility):
            raise ValueError('Missing, duplicate or unpaired visibility measurements')
        write(root/'runs.csv',runs)
        write(root/'views.csv',views)
        write(root/'depth.csv',depths)
        write(root/'calibration.csv',scales)
        if args.compare:
            boxes = read(BENCH/'face9050/face_boxes.json')
            render(root,GROUPS,NAMES,boxes,'runs.csv','关键帧与稠密初始化 · 手机留出对照')
            html = root/'compare.html'
            page = html.read_text(encoding='utf8')
            page = page.replace('40 张训练图，5 张独立留出图。','40 帧估姿，5 张独立留出图。选帧组用 32 或 33 帧训练。')
            page = page.replace('下表按当前场景','深度初始化的时间不含 PC 估深、融合和传输。下表按当前场景')
            html.write_text(page,encoding='utf8')
    print('run steps gpuMs firstMs fromRawMs full face')
    for tag in RUNS:
        matched = [r for r in runs if r['run']==tag]
        if sorted(r['case'] for r in matched)!=list(CASES):
            raise ValueError(tag)
        print(tag,*(round(mean(float(r[q]) for r in matched),4)
                    for q in ['steps','gpuMs','firstMs','fromRawMs','full','face']))


if __name__ == '__main__':
    main()
