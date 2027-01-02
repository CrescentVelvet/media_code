"""Replay selected Stream124 arrival schedules and export paired viewer controls."""
from pathlib import Path
import sys
from instrument_idle import patch


def instrument(scratch, *, timing_only=False):
    main = scratch.resolve()/'entry/src/main'
    if (scratch/'.git').exists() or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf8'):
        raise ValueError('Expected isolated replay')
    cpp = main/'cpp/runtime'
    timing = [
        ('if(n==10)return fixed==1 || fixed==3?230:244;',
         'if(n==10)return fixed==1?253:fixed==2?240:fixed==3?224:fixed==4?240:252;'),
        ('if(n==24)return fixed==1 || fixed==4?320:341;',
         'if(n==24)return fixed==1?342:fixed==2?346:fixed==3?323:fixed==4?335:344;'),
        ('return fixed==1 || fixed==5?389:420;',
         'return fixed==1?408:fixed==2?428:fixed==3?404:fixed==4?409:415;'),
        ('if(curve && d) {', '''if(fixed && d && sn==156)growthCurve=fixed==1 || fixed==5?26:fixed==4?37:60;
                    if(curve && d) {'''),
    ]
    patch(cpp/'instantgs_mobile.cpp', timing)
    if timing_only:
        return
    patch(cpp/'instantgs_mobile.cpp', [
        ('if(session->local.enabled) {', '''session->paired=fixed && j.name.find("_COMPARE")!=std::string::npos;
            if(session->local.enabled) {'''),
        ('        layers.enabled=layers.soften=softFront;', '''        if(fixed && softFront) {
            std::vector<GaussianSplat> temp;
            if(!PackStudioSplats(model,false,true,true,temp,nullptr))return fail("Cannot pack prefilter control");
            ClampStudioAxes(temp,views);
            SceneMeta header;
            auto file=j.scene+"/raw.ply";
            std::string err;
            if(!WriteGaussianPly(file,temp,&header.plyBytes,err) || !model.writeHigher(file,temp.size()))
                return fail("Cannot export prefilter control");
        }
        layers.enabled=layers.soften=softFront;'''),
    ])
    patch(cpp/'vk_igs/igs_refine.inl', [
        ('    IdleDepth layers;', '    bool paired=false;\n    IdleDepth layers;'),
        ('if(trust==1 && fit)', 'if((trust==1 || trust==3) && fit)'),
        ('if(weight && (trust==2 || (stalled>=3 && 2*stalled>=seen)))*weight=1.f;',
         '''if(weight && (trust==2 || (stalled>=3 && 2*stalled>=seen)))*weight=1.f;
        if(weight && trust==3 && stalled>=2 && 3*stalled>=seen)*weight=1.f;'''),
        ('        if(done>80)local.publish(model,state,cover,done);', '''
        if(paired && done==240 && layers.enabled) {
            std::vector<std::pair<V,float>> points;
            for(const auto& g:model.gs)points.emplace_back(g.p,g.alpha);
            int mode=local.trust;
            auto control=[&](int flag,const std::string& tag) {
                local.trust=flag;
                local.publish(model,state,cover,done);
                layers.publish(model,cover,depth);
                std::vector<GaussianSplat> temp;
                if(!PackStudioSplats(model,false,true,true,temp,nullptr))return false;
                ClampStudioAxes(temp,cameras);
                SceneMeta header;
                auto file=scene+"/"+tag+".ply";
                // writeHigher skips alpha-pruned rows. Restore only after
                // appearance and geometry have consumed the same keep mask.
                bool ok=WriteGaussianPly(file,temp,&header.plyBytes,error) && model.writeHigher(file,temp.size());
                for(size_t i=0;i<points.size();++i) {
                    model.gs[i].p=points[i].first;
                    model.gs[i].alpha=points[i].second;
                }
                return ok;
            };
            if(!control(0,"raw") || !control(2,"wide") || !control(3,"local"))return false;
            local.trust=mode;
        }
        if(done>80)local.publish(model,state,cover,done);'''),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
