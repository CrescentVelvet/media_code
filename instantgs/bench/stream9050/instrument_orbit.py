"""Pin individual arrivals and log quality checks for isolated offline replays."""
from pathlib import Path
import sys

from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main'
    cpp = main/'cpp/runtime'
    if ((scratch/'.git').exists() or 'Offline replay only' not in (main/'ets/pages/Index.ets').read_text(encoding='utf8')
            or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf8')):
        raise ValueError('Expected isolated offline replay')
    patch(cpp/'instantgs_mobile.cpp', [
        ('        if(n==10)return fixed==1?253:fixed==2?240:fixed==3?224:fixed==4?240:252;',
         '''        // 102 schedules observed in Stream132 and one-factor controls.
        static constexpr int limits[8][3]={{219,313,380},{235,325,389},{235,313,380},
            {219,325,380},{219,313,389},{235,325,380},{235,313,389},{177,253,313}};
        return limits[fixed-1][n==10?0:n==24?1:2];'''),
        ('''        if(n==24)return fixed==1?342:fixed==2?346:fixed==3?323:fixed==4?335:344;
        // Straddle the last three split events (396, 420, 444).
        if(fixed==6)return 395;
        if(fixed==7)return 410;
        if(fixed==8)return 419;
        return fixed==1?408:fixed==2?428:fixed==3?404:fixed==4?409:415;''', ''),
        ('if(fixed && d && sn==156)growthCurve=fixed==1 || fixed==5?26:fixed==4?37:60;',
         'if(fixed && d && sn==156)growthCurve=26;'),
    ])
    retry = cpp/'igs_orbit_refine.inl'
    if retry.exists():
        patch(retry, [
            ('        auto R2=initR;', '''        OH_LOG_Print(LOG_APP, LOG_INFO, 0x3200, "OrbitAudit", "IGS_ORBIT retry points=%{public}d obs=%{public}d",int(xyz.size()),int(clean.size()));
        auto R2=initR;'''),
            ('        if (!check.valid ||', '''        OH_LOG_Print(LOG_APP, LOG_INFO, 0x3200, "OrbitAudit", "IGS_ORBIT retry med=%{public}f orig=%{public}f maxRot=%{public}f maxMotion=%{public}f",check.medErr,fixedSnap.medErr,check.maxRot,check.maxMotion);
        if (!check.valid ||'''),
        ])
    patch(cpp/'gs_frontend_ar_sfm.inc.h', [
        ('#include <algorithm>', '#include <hilog/log.h>\n#include <algorithm>'),
        ('        if (inliers * 5 < 4 * static_cast<int>(obs.size())) return false;',
         '''        OH_LOG_Print(LOG_APP, LOG_INFO, 0x3200, "OrbitAudit", "IGS_ORBIT n=%{public}d obs=%{public}d inliers=%{public}d seed=%{public}d",nc,int(obs.size()),inliers,int(visualSeed));
        if (inliers * 5 < 4 * static_cast<int>(obs.size())) return false;'''),
        ('        if (groups[main] < required) return false;',
         '''        std::ostringstream supportLog;
        for(int i=0;i<nc;i++)supportLog<<counts[i]<<"/"<<root(i)<<" ";
        OH_LOG_Print(LOG_APP, LOG_INFO, 0x3200, "OrbitAudit", "IGS_ORBIT n=%{public}d supported=%{public}d component=%{public}d need=%{public}d median=%{public}d min=%{public}d counts=%{public}s",
            nc,int(supported.size()),groups[main],required,medianIntCopy(counts),minMedianSupport,supportLog.str().c_str());
        if (groups[main] < required) return false;'''),
        ('        const bool largeSpanChange = stats.arBaAngleRatio',
         '''        OH_LOG_Print(LOG_APP, LOG_INFO, 0x3200, "OrbitAudit", "IGS_ORBIT motion=%{public}f rot=%{public}f ar=%{public}f ba=%{public}f med=%{public}f",maxMotion,maxRotation,stats.arSpanDeg,stats.baSpanDeg,medianError);
        const bool largeSpanChange = stats.arBaAngleRatio'''),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
