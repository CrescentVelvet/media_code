"""Pin Stream126 timing, export paired footprints and report compacted stop counts."""
from pathlib import Path
import sys
from instrument_curve import instrument as pin
from instrument_idle import patch


def instrument(scratch):
    pin(scratch, timing_only=True)  # includes the replay sandbox guard
    cpp = scratch.resolve()/'entry/src/main/cpp/runtime'
    patch(cpp/'instantgs_mobile.cpp', [
        ('            session->local.enabled=', '''            session->pairAxes=fixed && j.name.find("_PAIRAX")!=std::string::npos;
            session->checkRest=fixed && j.name.find("_CHECKREST")!=std::string::npos;
            session->local.enabled='''),
        ('        layers.publish(model,*primary,model.depthUnit);', '''        if(fixed && sheet && litGap) {
            // The same SH bank and ordered rows serve all three exports.
            const auto saved=model.gs;
            auto emit=[&](float amount,const char* file) {
                IdleDepth control;
                control.enabled=control.soften=true;
                control.extent=amount;
                control.balance=areaDC;
                control.publish(model,*primary,model.depthUnit);
                std::vector<GaussianSplat> temp;
                if(!PackStudioSplats(model,false,true,true,temp,nullptr))return false;
                ClampStudioAxes(temp,views);
                SceneMeta header;
                std::string err;
                auto path=j.scene+"/"+file;
                bool ok=WriteGaussianPly(path,temp,&header.plyBytes,err) && model.writeHigher(path,temp.size());
                model.gs=saved;
                return ok;
            };
            if(!emit(0,"raw.ply") || !emit(layers.extent,"wide.ply"))return fail("Cannot export controls");
        }
        layers.publish(model,*primary,model.depthUnit);'''),
    ])
    patch(cpp/'vk_igs/igs_refine.inl', [
        ('        if(done>80)local.publish(model,state,cover,done);', '''
        if(pairAxes && done==240) {
            const auto saved=model.gs;
            const auto original=layers;
            auto emit=[&](bool axis,const char *name) {
                local.keepScale=axis;
                layers.extent=0;
                local.publish(model,state,cover,done);
                layers.publish(model,cover,depth);
                std::vector<GaussianSplat> temp;
                if(!PackStudioSplats(model,false,true,true,temp,nullptr))return false;
                ClampStudioAxes(temp,cameras);
                SceneMeta header;
                auto file=scene+"/"+name;
                bool ok=WriteGaussianPly(file,temp,&header.plyBytes,error) && model.writeHigher(file,temp.size());
                model.gs=saved;
                return ok;
            };
            if(!emit(false,"raw.ply") || !emit(true,"wide.ply"))return false;
            layers=original;
        }
        if(done>80)local.publish(model,state,cover,done);'''),
        ('    IdleLocal local;', '''    IdleLocal local;
    bool pairAxes=false;
    bool checkRest=false;
    using Frozen=std::array<float,62>;
    std::vector<Frozen> previous;
    unsigned checked=0,changed=0;'''),
        ('        if(cover.feedback && done<endStep) {', '''        checked=changed=0;
        if(checkRest) {
            if(done==80)previous.resize(state.size());
            for(size_t i=0;i<state.size();++i) {
                const auto& g=state[i];
                unsigned id=g.flags[3]&~IdleLocal::stopBit;
                if(!id || id>previous.size())return false;
                Frozen v{};
                unsigned n=0;
                for(int j=0;j<4;++j) {
                    v[n++]=g.pSigma[j];v[n++]=g.colorAlpha[j];v[n++]=g.quat[j];
                }
                v[n++]=g.axes[0];v[n++]=g.axes[1];
                for(int j=0;j<3;++j)for(int k=0;k<3;++k)v[n++]=g.sh[j][k];
                for(int j=0;j<12;++j) {
                    auto p=model.extra[i].coeff[j];
                    v[n++]=p.x;v[n++]=p.y;v[n++]=p.z;
                }
                v[n++]=g.corr[0];v[n++]=g.corr[1];
                if(g.flags[3]&IdleLocal::stopBit) {
                    ++checked;
                    changed+=v!=previous[id-1];
                }
                previous[id-1]=v;
            }
        }
        if(cover.feedback && done<endStep) {'''),
        ("<<(done%80?0:local.protectedCount)<<",
         "<<(done%80?0:local.protectedCount)<<','<<(done%80?0:local.stopped)<<','"
         "<<(done%80?0:local.resumed)<<','<<(done%80?0:layers.extended)<<','"
         "<<(done%80?0:checked)<<','<<(done%80?0:changed)<<"),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
