// Reuse visibility accumulated by the trainer. Use the current pose
// solution for all projections, even for the common cameras.
static std::vector<float> RetainLive(const std::vector<IgsGaussGpu>& states,
        const std::vector<View>& now,const std::vector<int>& common,
        std::ostringstream& report) {
    const double tic=MonoNowMs();
    // One disjoint row per view. RebaseLive already checked for >= 4 matches.
    constexpr int grid=6,side=W/grid;
    static_assert(W%grid==0 && side*side<=65535);
    const int n=int(states.size());
    if(common.size()<2 || !n)return {};
    const int samples=std::min(6,int(common.size()));
    struct Evidence {float match=0,space=0,z=0,mismatch=0,width=0;uint16_t cell=0;};
    // Cell zero is reserved for invalid and off-screen projections.
    std::vector<Evidence> obs(n*samples);
    TrainFor(samples,[&](int k,int){
        const auto& view=now[common[k*(common.size()-1)/(samples-1)]];
        std::vector<float> mass(side*side+1),depth(side*side+1);
        auto* row=obs.data()+k*n;
        for(int i=0;i<n;++i) {
            const auto& g=states[i];
            V p=view.camera({g.pSigma[0],g.pSigma[1],g.pSigma[2]});
            if(p.z<=.01f)continue;
            float x=view.fx*p.x/p.z+view.cx,y=view.fy*p.y/p.z+view.cy;
            if(!(x>=0 && y>=0 && x<W && y<W))continue;
            int bin=1+int(y)/grid*side+int(x)/grid;
            row[i].cell=bin;
            mass[bin]+=g.colorAlpha[3];
            depth[bin]+=p.z*g.colorAlpha[3];
            row[i].z=p.z;
            float radius=std::max(g.pSigma[3],std::max(g.axes[0],g.axes[1]))*view.fx/p.z;
            row[i].width=std::min(1.f,radius*.25f);
            // Compare the learned base color against half-resolution RGB.
            V rgb=view.lo[int(y/2)*(W/2)+int(x/2)];
            float e=Sad(rgb,{g.colorAlpha[0],g.colorAlpha[1],g.colorAlpha[2]});
            row[i].match=std::max(0.f,1.f-e*3.f);
        }
        for(int i=0;i<n;++i)if(row[i].cell) {
            auto& o=row[i];
            float total=mass[o.cell];
            o.space=4.f/(4.f+total);
            // Compare against the local opacity-weighted depth only when
            // there is more mass than two opaque points in this cell.
            o.mismatch=total>2.f && o.z*total<.75f*depth[o.cell]?1.f-o.match:0.f;
        }
    });
    std::vector<float> ranks(n);
    int matched=0,seen=0;
    for(int i=0;i<n;++i) {
        const auto& g=states[i];
        float best=0,second=0,nearMismatch=0,broad=0;
        for(int j=0;j<samples;++j) {
            const auto& o=obs[j*n+i];
            if(!o.cell)continue;
            nearMismatch+=o.mismatch;
            broad=std::max(broad,o.width*o.space*(.7f+.3f*o.match));
            if(o.match>best){second=best;best=o.match;}
            else if(o.match>second)second=o.match;
        }
        // Votes are per training pass, not unique cameras. Cap the
        // count to limit the advantage of long-lived points.
        float vis=std::min(1.f,g.flags[0]*(1.f/32.f));
        float a=g.colorAlpha[3];
        // Use angular size as a bounded proxy for the area lost by eviction.
        float bonus=.38f*broad*(.70f+.30f*vis)*(.8f+.2f*second);
        // A nearer layer is only suspect if it also disagrees in color.
        float penalty=std::min(1.f,nearMismatch*.5f)*(1.f-.7f*second);
        ranks[i]=a+(bonus-.10f*penalty);
        matched+=second>.25f;
        seen+=g.flags[0]>0;
    }
    report<<R"(,"match2":)"<<matched<<R"(,"seen":)"<<seen<<R"(,"retainMs":)"<<MonoNowMs()-tic;
    return ranks;
}
