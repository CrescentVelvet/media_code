"""Audit incremental pose estimation, paired GPU submissions and first viewer loads."""
import argparse
from pathlib import Path

from collect_geometry import LIVE
from collect_stream import read
from collect_transfer import TRIALS as PREVIOUS, collect_handoffs
from plan_trials import OPTIONS

BASE = PREVIOUS['AF']
POSE = BASE + '_POSEMEM'
QUALITY = POSE + '_METAMEM'
BATCH = QUALITY + '_FENCE02'
EXPORT = BATCH + '_PLYONCE'
DIRECT = EXPORT + '_FIRSTVIEW'
PARALLEL = DIRECT + '_VIEWPACK'
SELECTED = EXPORT
TRIALS = dict(A=BASE, B=BASE, C=POSE, D=POSE, E=QUALITY, F=QUALITY,
              G=QUALITY + '_FENCE01', H=QUALITY + '_FENCE01',
              I=BATCH, J=BATCH, K=BATCH, L=EXPORT, M=EXPORT, N=DIRECT, O=PARALLEL, T=EXPORT,
              P=BASE+LIVE, Q=SELECTED+LIVE, R=SELECTED+LIVE, S=SELECTED+LIVE)


def spec(tag, case):
    return 'Q240' + OPTIONS + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def check_camera(folder, swap, yaw_delta, pitch_delta):
    # A swap during a drag cannot establish stationary camera continuity.
    # Preserve the measured delta, require agreement on both axes with the
    # scripted inputs, and fail any motion outside the recorded interval.
    if yaw_delta == pitch_delta == 0:
        return
    for start, end, inputs, *_ in read(folder/'motion.json'):
        if start <= swap <= end:
            n = round(pitch_delta/.0007)
            assert 0 < n <= min(18, inputs) and abs(pitch_delta-.0007*n) < 2e-6
            assert abs(abs(yaw_delta)-.008*n) < 2e-5
            print('active drag at swap', folder.name, swap-start, n)
            return
    raise AssertionError((folder, swap, 'camera changed outside drag'))


def annotate(row, folder, flags):
    t, front, rec, cap = [read(folder/(name+'.json')) for name in ('training','front','record','capture')]
    assert t['tailEdits'] == 2 and not t['vkBurst']
    assert front['featureMode'] == 'harris' and not front['usedXfeatNpu']
    memo = '_POSEMEM' in flags
    assert front['streamedXfeatHits'] == (36 if memo else 0)
    assert (front['streamedPairHits'] > 0) == memo
    assert front['streamedPairHits'] <= front['totalCandPairs']
    assert bool(t.get('directPly')) == ('_PLYONCE' in flags)
    assert bool(rec.get('directView')) == ('_FIRSTVIEW' in flags)
    assert ('_SIGHT' in flags) == bool(cap['before'])
    assert row['lastFrame'] == {'004':279, '034':246, '037':252}[row['case']]
    assert row['pairHash'] == 'e9e1594fc30abe77078a80216117df921fa20580efb9d58364055bfd947a1d4e'
    assert row['frontMs'] >= 0 and row['trainWaitMs'] > 0 and row['preparedPoseMs'] > 0
    ticks, stop = t['earlyTicks'], cap['stop']
    assert len(ticks) == 168 and ticks == sorted(ticks)
    assert (t.get('previewGrouped',0) > 0) == ('_FENCE02' in flags)
    if '_FENCE' not in flags:
        assert not t.get('postGrouped',0)
    for done in (80,120,168):
        row[f'step{done}Ms'] = ticks[done-1]-stop
        if done < 168:
            row[f'start{done+1}Ms'] = ticks[done]-stop
    timeline = cap['timeline']
    row.update(poseStartMs=timeline[2]-stop, poseEndMs=timeline[3]-stop,
               encodeMs=timeline[5]-timeline[4], poseSolveMs=front['totalMs'],
               featureMs=front['xfeatMs'], matchMs=front['matchingMs'], baMs=front['baMs'],
               featureHits=front['streamedXfeatHits'], pairHits=front['streamedPairHits'],
               candidates=front['totalCandPairs'], verified=front['numVerifiedPairs'],
               previewGroups=t.get('previewGrouped',0), postGroups=t.get('postGrouped',0),
               peakMs=t['peakChunkMs'], beforePosePeakMs=t.get('previewPeakMs',''),
               writeMsPly=t.get('sceneWriteMs',''),
               onePass=int(bool(t.get('directPly'))), directView=int(bool(rec.get('directView'))))
    row['writeAndLoadMs'] = round(row['writeMsPly']+row['loadMs'],4) if row['writeMsPly'] != '' else ''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--screen', action='store_true', help='Only include experiments without live preview')
    args = parser.parse_args()
    groups = {k:v for k,v in TRIALS.items() if not (args.screen and '_SIGHT' in v)}
    collect_handoffs(args.root, groups, spec, annotate=annotate, camera_check=check_camera)
