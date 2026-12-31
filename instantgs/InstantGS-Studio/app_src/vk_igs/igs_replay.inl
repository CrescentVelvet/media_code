// Included by IgsVkTrainer. A completed dual segment owns two independent
// sets of projection, job, mask, checkpoint and loss buffers. Until the next
// projection these are immutable. The two output buffers are dead scratch:
// Adam has already consumed the gradients through the compact eye handoff.
bool ReplayBackward(const StepDesc& step, std::string& err) {
    const bool low=replay_->side!=336;
    const unsigned tiles=(replay_->side+kTrainTile-1u)/kTrainTile;
    if(!TimestampSupported() || !dual_ || !compact_pair_ || high_back_!=(low?24u:5u) ||
       !(options_&128u) || (options_&32u) ||
       high_slots_ || tile_cut_!=128u || !block_backward_ || capacity_!=kTrainMaxGauss) {
        err="Replay needs a timestamp-capable balanced pair";
        return false;
    }
    struct Kernel { PipelineSlot slot; const char* name; bool check; };
    static constexpr Kernel middle[]={
        {P_ROW,"full",true}, {P_REPLAY168_MASK,"mask",false},
        {P_REPLAY168_READ,"read",false}, {P_REPLAY168_MATH,"math",false},
        {P_REPLAY168_SUM,"sum",false}, {P_REPLAY168_STORE,"store",true},
        {P_ROW_MIRROR,"mirror",true}, {P_ROW_FOLD,"fold",true},
        {P_VEC2,"vec2",true}, {P_MIRROR,"vMirror",true}, {P_FOLD,"vFold",true},
    };
    static constexpr Kernel high[]={
        {P_VEC2,"full",true}, {P_REPLAY_MASK,"mask",false},
        {P_REPLAY_READ,"read",false}, {P_REPLAY_MATH,"math",false},
        {P_REPLAY_SUM,"sum",false}, {P_REPLAY_STORE,"store",true},
        {P_FOLD,"fold",true},
        {P_LINEAR,"linear",true},
        {P_NEIGHBOR,"neighbor",true},
        {P_MIRROR,"mirror",true},
        {P_SELECT,"select",true},
        {P_INDEXED,"indexed",true},
        {P_ROTATE,"rotate",true},
    };
    constexpr unsigned nMid=sizeof(middle)/sizeof(Kernel), nHigh=sizeof(high)/sizeof(Kernel);
    const Kernel* kernels=low?middle:high;
    const unsigned count=low?nMid:nHigh;
    static_assert(nMid*2<=64 && nHigh*2<=64 && kMaxJobs<kTrainMaxGauss);
    struct Eye {
        uint32_t jobs=0;
        std::vector<unsigned char> degree;
        std::vector<float> grad;
        std::vector<uint32_t> flags;
    } eyes[2];
    // Capture the real training output, including which private slots are
    // valid. Unpublished slots contain arbitrary scratch from earlier steps.
    for(unsigned eye=0;eye<2;++eye) {
        auto& b=eye?second_:bufs_;
        if(!InvalidateWhole(b[B_TILE_GRAD]) || !InvalidateWhole(b[B_SLOTS]) ||
           !InvalidateWhole(b[B_TILE_ENTRY])) { err="Replay snapshot invalidate"; return false; }
        auto meta=static_cast<const uint32_t*>(b[B_TILE_META].mapped);
        auto keys=static_cast<const uint32_t*>(b[B_TILE_ENTRY].mapped);
        auto tg=static_cast<const float*>(b[B_TILE_GRAD].mapped);
        auto flags=static_cast<const uint32_t*>(b[B_SLOTS].mapped)+capacity_;
        auto& ref=eyes[eye];
        ref.jobs=meta[OverflowIndex()+16];
        if(!ref.jobs || ref.jobs>kMaxJobs || meta[MetaTotal()]>kTrainMaxEntries) {
            err="Invalid replay dispatch"; return false;
        }
        // At 84px the last tile row/column is only half full. Check the real
        // job list against every nonempty tile, including partial edge tiles.
        if(replay_->side==84) {
            const unsigned n=tiles*tiles;
            std::vector<unsigned> offsets(n+1);
            for(unsigned t=0;t<n;++t) {
                if(meta[t]>meta[MetaTotal()]) { err="Invalid 84px tile size";return false; }
                offsets[t+1]=offsets[t]+(meta[t]+63u)/64u;
            }
            if(offsets[n]!=ref.jobs) { err="Missing 84px checkpoint jobs";return false; }
            std::vector<unsigned char> seen(ref.jobs);
            for(unsigned i=0;i<ref.jobs;++i) {
                const unsigned job=meta[3u*kTrainMaxTiles+64u+i], t=job&2047u, k=job>>11u;
                if(t>=n || k>=offsets[t+1]-offsets[t] || seen[offsets[t]+k]++) {
                    err="Invalid 84px checkpoint job";return false;
                }
            }
        }
        ref.degree.resize(capacity_);
        for(unsigned i=0;i<meta[MetaTotal()];++i) {
            unsigned id=keys[i]&0x1ffffu;
            if(id>=capacity_ || ++ref.degree[id]>25) { err="Invalid replay key";return false; }
        }
        ref.grad.assign(tg,tg+36u*capacity_);
        ref.flags.assign(flags,flags+4u*capacity_);
    }
    auto check=[&](const Kernel& kernel) {
        double sq=0.0, norm=0.0, peak=0.0;
        unsigned mismatches=0, rows=0;
        for(unsigned eye=0;eye<2;++eye) {
            auto& b=eye?second_:bufs_;
            if(!InvalidateWhole(b[B_TILE_GRAD]) || !InvalidateWhole(b[B_SLOTS]))return false;
            auto tg=static_cast<const float*>(b[B_TILE_GRAD].mapped);
            auto flags=static_cast<const uint32_t*>(b[B_SLOTS].mapped)+capacity_;
            auto& ref=eyes[eye];
            for(unsigned id=0;id<capacity_;++id) {
                unsigned n=ref.degree[id];
                for(unsigned k=0;k<(n>4?1u:n);++k) {
                    unsigned pos=k*capacity_+id;
                    if(n<=4) {
                        mismatches+=flags[pos]!=ref.flags[pos];
                        if(!ref.flags[pos])continue;
                    }
                    ++rows;
                    for(unsigned j=pos*9;j<pos*9+9;++j) {
                        double x=ref.grad[j], delta=tg[j]-x;
                        norm+=x*x; sq+=delta*delta;
                        peak=std::max(peak,std::abs(delta));
                    }
                }
            }
        }
        if(!rows || !(norm>0) || !std::isfinite(norm+sq))return false;
        replay_->checks.push_back({step.token,rows,mismatches,kernel.name,std::sqrt(sq/norm),peak});
        return true;
    };
    Push pc{};
    pc.u0=pc.u1=replay_->side;
    pc.u2=pc.u3=tiles;
    pc.f3=low?0.f:float(tile_cut_);
    pc.alpha=0.003f; pc.trans=0.002f;
    pc.options=options_;
    pc.f2=float(geometry_ | (stream_flags_ & ~256u) | (atomic_?8192u:0u) | quality_flags_);
    auto barrier=[&]() {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
            0,1,&mb,0,nullptr,0,nullptr);
    };
    auto launch=[&](PipelineSlot slot) {
        vkCmdBindPipeline(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pipes_[slot]);
        vkCmdPushConstants(cmd_,pl_,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);
        for(unsigned eye=0;eye<2;++eye) {
            BindEye(eye!=0);
            if(slot==P_REPLAY_RESET)vkCmdDispatch(cmd_,(4u*capacity_+63)/64,1,1);
            else vkCmdDispatchIndirect(cmd_,(eye?second_:bufs_)[B_TILE_META].buf,
                                       (OverflowIndex()+16u)*sizeof(uint32_t));
        }
    };
    // Warm up once, then rotate the order. One separate, untimed validation
    // pass per complete kernel avoids readbacks between timed dispatches.
    auto pass=[&](unsigned round, unsigned size) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if(vkBeginCommandBuffer(cmd_,&bi)!=VK_SUCCESS)return false;
        vkCmdResetQueryPool(cmd_,query_pool_,0,2*size);
        barrier();
        for(unsigned i=0;i<size;++i) {
            launch(P_REPLAY_RESET);
            barrier();
            vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,query_pool_,2*i);
            launch(kernels[(i+round)%count].slot);
            vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,query_pool_,2*i+1);
            barrier();
        }
        HostReadBarrier(cmd_);
        if(vkEndCommandBuffer(cmd_)!=VK_SUCCESS || vkResetFences(device_,1,&fence_)!=VK_SUCCESS)return false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;si.pCommandBuffers=&cmd_;
        if(vkQueueSubmit(queue_,1,&si,fence_)!=VK_SUCCESS ||
           vkWaitForFences(device_,1,&fence_,VK_TRUE,60000000000ULL)!=VK_SUCCESS)return false;
        if(size==1)return check(kernels[round]);
        uint64_t ts[64]{};
        if(vkGetQueryPoolResults(device_,query_pool_,0,2*size,sizeof(ts),ts,sizeof(uint64_t),
             VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)!=VK_SUCCESS)return false;
        const uint64_t mask=~uint64_t(0)>>(64-timestamp_valid_bits_);
        for(unsigned i=0;i<size;++i) {
            double ms=double((ts[2*i+1]-ts[2*i])&mask)*double(timestamp_period_)*1e-6;
            replay_->samples.push_back({step.token,step.viewA,step.viewB,eyes[0].jobs,
                eyes[1].jobs,round,kernels[(i+round)%count].name,ms});
        }
        return true;
    };
    for(unsigned j=0;j<=count;++j)if(!pass(j,count)) {err="Replay submission failed";return false;}
    for(unsigned i=0;i<count;++i)if(kernels[i].check && !pass(i,1)) {
        err="Replay validation failed";return false;
    }
    return true;
}
