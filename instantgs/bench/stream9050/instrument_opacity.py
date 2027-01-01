"""Export matched PLYs without opacity compensation in fixed replay only."""
from pathlib import Path
import sys
from instrument_idle import patch


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main'
    if (scratch/'.git').exists() or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf-8'):
        raise ValueError('Expected isolated replay')
    cpp = main/'cpp/runtime'
    patch(cpp/'instantgs_mobile.cpp', [
        ('        layers.compensation=.01f*layerGain;', '''        if(fixed && !WriteOpacityControl(model,views,j.scene+"/raw.ply"))
            return fail("Failed to export primary control");
        layers.compensation=.01f*layerGain;'''),
        ('            session->layers.compensation=', '''            session->control=fixed && layerGain;
            session->layers.compensation='''),
    ])
    patch(cpp/'vk_igs/igs_refine.inl', [
        ('struct ViewerTraining {', '''template<class Cameras>
static bool WriteOpacityControl(Trainer& model,const Cameras& views,const std::string& path) {
    std::vector<GaussianSplat> temp;
    if(!PackStudioSplats(model,false,true,true,temp,nullptr))return false;
    ClampStudioAxes(temp,views);
    SceneMeta header;
    std::string err;
    return WriteGaussianPly(path,temp,&header.plyBytes,err) && model.writeHigher(path,temp.size());
}
struct ViewerTraining {
    bool control=false;'''),
        ('        layers.publish(model,cover,depth);', '''        std::vector<std::pair<float,V>> backup;
        if(control && done==240) {
            backup.reserve(model.gs.size());
            for(const auto& g:model.gs)backup.emplace_back(g.alpha,g.color);
        }
        layers.publish(model,cover,depth);
        if(!backup.empty()) {
            auto exchange=[&]() {
                for(size_t i=0;i<backup.size();++i) {
                    auto& g=model.gs[i];
                    if(g.alpha<.04f)continue;
                    std::swap(g.alpha,backup[i].first);
                    std::swap(g.color,backup[i].second);
                }
            };
            exchange();
            if(!WriteOpacityControl(model,cameras,scene+"/plain.ply"))return false;
            exchange();
        }'''),
    ])


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
