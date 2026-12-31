// Included by IgsVkTrainer. B_GAUSS swaps with B_TILE_GRAD during density control.
// Capture immediately before the last paired update, with the actual resident bank.
AdamLog* adam_log_=nullptr;
Buf frozen_;
void AdamCopy(bool capture) {
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    m.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,1,&m,0,nullptr,0,nullptr);
    VkBufferCopy region{0,0,StateBytes()};
    VkBuffer live=bufs_[B_GAUSS].buf;
    vkCmdCopyBuffer(cmd_,capture?live:frozen_.buf,capture?frozen_.buf:live,1,&region);
    m.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    m.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_HOST_BIT,
                         0,1,&m,0,nullptr,0,nullptr);
}

bool ReplayAdam(const StepDesc& step,Push a,Push b,std::string& err) {
    const uint32_t terms=HigherTerms(step.token);
    const bool planes=step.high && sh_planes_ && terms==12u;
    struct Test {const char* name; PipelineSlot kernel; Push pc; bool second;};
    Push base=b;
    base.options&=~(15u<<24u);
    const Test tests[]={
        {"eyeA",P_COMPACT_A,a,false}, {"reduceB",P_GRAD_B,b,true},
        {"baseB",P_COMPACT_B,base,true}, {"genericB",P_COMPACT_B,b,true},
        {"oneB",terms==12u?P_ONE_B:BandKernel(terms),b,true},
        {"bandB",BandKernel(terms),b,true},
        {"fullB",planes?P_PLANES_B:P_COMPACT_B,b,true}
    };
    constexpr unsigned count=sizeof(tests)/sizeof(Test);
    static_assert(count*2<=64);
    auto& state=bufs_[B_GAUSS];
    if(!InvalidateWhole(state)) {err="Adam replay readback";return false;}
    // A fresh, byte-identical update is required before continuing training.
    std::vector<uint8_t> expected(StateBytes());
    std::memcpy(expected.data(),state.mapped,expected.size());
    auto run=[&](unsigned round) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if(vkBeginCommandBuffer(cmd_,&bi)!=VK_SUCCESS)return false;
        vkCmdResetQueryPool(cmd_,query_pool_,0,2*count);
        for(unsigned j=0;j<count;++j) {
            const Test& t=tests[(round+j)%count];
            // Projection, both tile gradient sets, flags and view data are immutable.
            // A rewrites the same five handoff planes with the same token.
            AdamCopy(false);
            BindEye(t.second);
            vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,query_pool_,2*j);
            Dispatch(t.kernel,(b.u0+63)/64,1u,1u,t.pc);
            vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,query_pool_,2*j+1);
        }
        HostReadBarrier(cmd_);
        if(vkEndCommandBuffer(cmd_)!=VK_SUCCESS || vkResetFences(device_,1,&fence_)!=VK_SUCCESS)return false;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1;si.pCommandBuffers=&cmd_;
        if(vkQueueSubmit(queue_,1,&si,fence_)!=VK_SUCCESS ||
           vkWaitForFences(device_,1,&fence_,VK_TRUE,60000000000ULL)!=VK_SUCCESS)return false;
        // Last dispatch in these two rotations is oneB / bandB respectively.
        if(round==count-2 || round==count-1) {
            if(!InvalidateWhole(state))return false;
            auto& diff=round==count-2?adam_log_->oneDiff:adam_log_->bandDiff;
            uint32_t words=0;
            double peak=0;
            const auto* actual=static_cast<const uint8_t*>(state.mapped);
            if(std::memcmp(expected.data(),actual,expected.size())!=0) {
                ++diff;
                for(size_t j=0;j<expected.size();j+=4) {
                    if(std::memcmp(expected.data()+j,actual+j,4)==0)continue;
                    // The flags plane is integer state, never accept a bit change.
                    if(j<352u*capacity_ && (j/512u)%22u==7u)return false;
                    float left,right;
                    std::memcpy(&left,expected.data()+j,4);
                    std::memcpy(&right,actual+j,4);
                    if(!std::isfinite(left) || !std::isfinite(right))return false;
                    peak=std::max(peak,std::abs(double(left)-right));
                    ++words;
                }
            }
            adam_log_->deltas.push_back({step.token,words,tests[round-1].name,peak});
        }
        uint64_t ts[count*2]{};
        if(vkGetQueryPoolResults(device_,query_pool_,0,2*count,sizeof(ts),ts,sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)!=VK_SUCCESS)return false;
        const uint64_t mask=~uint64_t(0)>>(64-timestamp_valid_bits_);
        for(unsigned j=0;j<count;++j) {
            double ms=double((ts[2*j+1]-ts[2*j])&mask)*double(timestamp_period_)*1e-6;
            adam_log_->samples.push_back({step.token,step.high?336u:step.quarter?84u:168u,
                step.viewA,step.viewB,b.u0,terms,round,tests[(round+j)%count].name,ms});
        }
        return true;
    };
    for(unsigned r=0;r<=count;++r)if(!run(r)) {err="Adam replay dispatch";return false;}
    if(!InvalidateWhole(state) || !InvalidateWhole(second_[B_TILE_META]) ||
       static_cast<uint32_t*>(second_[B_TILE_META].mapped)[OverflowIndex()] ||
       std::memcmp(expected.data(),state.mapped,expected.size())!=0) {
        err="Adam replay failed to reproduce the complete updated bank";return false;
    }
    ++adam_log_->next;
    return true;
}
