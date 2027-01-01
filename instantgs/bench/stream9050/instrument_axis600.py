"""Compile and select 336-only FP32 raster variants in an isolated replay build."""
import sys
from pathlib import Path

shader = Path(__file__).resolve().parents[2]/'InstantGS-Studio/vk_igs'
sys.path.insert(0,str(shader))
import build_shaders


def instrument(scratch):
    main = scratch.resolve()/'entry/src/main'
    if (scratch/'.git').exists() or 'studio_stream60' not in (main/'ets/services/StudioStore.ets').read_text(encoding='utf8'):
        raise ValueError('Use the isolated replay project')
    runtime = main/'cpp/runtime'
    header = runtime/'vk_igs/igs_vk_trainer.h'
    build_shaders.generate('igs_train.comp', ['mask_axis','backward_axis'],
                           header.with_name('spirv_igs_axis.h'))
    h = header.read_text(encoding='utf8')
    for old,new in [
        ('#include "spirv_igs_train.h"', '#include "spirv_igs_train.h"\n#include "spirv_igs_axis.h"'),
        ('    void SetMaskLast(', '''    bool axisFront=false, axisBack=false;
    void SetMaskLast('''),
        ('P_ONE_B, P_COUNT', 'P_ONE_B, P_MASK_AXIS, P_BACK_AXIS, P_COUNT'),
        ('        if(i==P_WEAVE)', '''        if(i==P_MASK_AXIS || i==P_BACK_AXIS)return high_back_==24u && dual_ && mask_last_;
        if(i==P_WEAVE)'''),
        ('        // One interval spans both eyes', '''        PipelineSlot actual=slot;
        if(slot==P_MASK_LAST && pc.u0==336u && axisFront)actual=P_MASK_AXIS;
        if(slot==P_WEAVE && axisBack)actual=P_BACK_AXIS;
        // One interval spans both eyes'''),
        ('op_order_.push_back(slot);','op_order_.push_back(actual);'),
        ('VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[slot]);','VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[actual]);'),
        ('"one_b" },','''"one_b" },
            { vk::kSpv_igs_train_mask_axis, vk::kSpv_igs_train_mask_axis_Bytes, "mask_axis" },
            { vk::kSpv_igs_train_backward_axis, vk::kSpv_igs_train_backward_axis_Bytes, "backward_axis" },''')]:
        if h.count(old)!=1:
            raise ValueError(old)
        h=h.replace(old,new)
    header.write_text(h, encoding='utf8', newline='\n')
    cpp=runtime/'instantgs_mobile.cpp'
    s=cpp.read_text(encoding='utf8')
    marker='        vkTrainer->SetMaskLast(maskLast);'
    if s.count(marker)!=1:
        raise ValueError(marker)
    s=s.replace(marker,marker+'''
        vkTrainer->axisFront=j.name.find("_AXF")!=std::string::npos;
        vkTrainer->axisBack=j.name.find("_AXB")!=std::string::npos;''')
    cpp.write_text(s, encoding='utf8', newline='\n')


if __name__ == '__main__':
    instrument(Path(sys.argv[1]))
