"""Replay two observed 037 arrival traces on every subject, without using the camera."""
from pathlib import Path
import sys
from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main'
    if (scratch/'.git').exists() or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf-8'):
        raise ValueError('Expected isolated replay')
    cpp = main/'cpp/runtime'
    patch(cpp/'instantgs_mobile.cpp', [
        # Reproduce Stream124's all-window candidate with the original tags.
        ('const bool first=next==quarterSteps+densifyInterval;', 'const bool first=true;'),
        ('if(n==10)return fixed==1 || fixed==3?230:244;', '''if(n==10)return fixed==1 || fixed==3?220:224;'''),
        ('if(n==24)return fixed==1 || fixed==4?320:341;', 'if(n==24)return poseBarrier(fixed==1 || fixed==4?325:323);'),
        ('return fixed==1 || fixed==5?389:420;', 'return 404;'),
        ('if(curve && d) {', '''if(fixed && d && sn==156)growthCurve=knob("_TESTCV",60,60);
                    if(curve && d) {'''),
        ('if(!locked)return fail("ROI needs locked prefixes");',
         'if(!fixed)return fail("ROI needs fixed prefixes");'),
    ])
    # Train-camera frusta only. Match the newly available early-middle
    # neighbourhood in all three subsequent prefixes for consistent counts.
    patch(cpp/'vk_igs/igs_online.inl', [
        ('for(int i=int(views.size())/2;i<int(views.size());++i)',
         'for(int i=8;i<std::min(17,int(views.size()));++i)'),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
