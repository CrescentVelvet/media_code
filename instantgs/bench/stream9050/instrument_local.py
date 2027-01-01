"""Export matched 240-step controls inside the isolated fixed-timing build."""
from pathlib import Path
import sys
from instrument_idle import patch


def instrument(project):
    main = project.resolve() / "entry/src/main"
    runtime = main / 'cpp/runtime'
    if (project / '.git').exists() or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding="utf-8"):
        raise ValueError("Expected isolated replay")
    patch(runtime/'instantgs_mobile.cpp', [
        ('session->layers.enabled=session->local.enabled',
         'session->paired=j.name.find("_FIX02")!=std::string::npos;\n            session->layers.enabled=session->local.enabled'),
    ])
    trainer = runtime/'vk_igs/igs_refine.inl'
    patch(trainer, [
        ('    IdleDepth layers;', '    bool paired=false;\n    IdleDepth layers;'),
        ('    struct Patch {','    bool wide=false;\n    struct Patch {'),
        ('g.p=g.p*.4f+a.p*.6f;', 'g.p=wide?a.p:g.p*.4f+a.p*.6f;'),
        ('        if(done>80)local.publish(model,state,cover,done);', """
        auto control=[&](const std::string& tag) {
            std::vector<GaussianSplat> temp;
            if(!PackStudioSplats(model,false,true,true,temp,nullptr))return false;
            ClampStudioAxes(temp,cameras);
            SceneMeta header;
            auto file=scene+"/"+tag+".ply";
            return WriteGaussianPly(file,temp,&header.plyBytes,error) && model.writeHigher(file,temp.size());
        };
        bool audit=paired && done==240 && layers.enabled;
        if(audit) {
            if(!control("raw"))return false;
            local.wide=true;
            local.publish(model,state,cover,done);
            local.wide=false;
            if(!control("wide"))return false;
            TrainFor(int(state.size()),[&](int i,int) {
                model.unpackGpu(i,state[i]);
                cover.publish(model.gs[i]);
                for(uint32_t k=0;k<12;++k) {
                    const auto v=gpu->ReadSH(i,k);
                    model.extra[i].coeff[k]=V{v.x,v.y,v.z};
                }
            });
        }
        if(done>80)local.publish(model,state,cover,done);
        if(audit && !control("local"))return false;"""),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
