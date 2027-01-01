// Use an opacity-weighted harmonic depth to split each cell. A lone
// low-opacity outlier should not split a continuous surface.
struct LiveLayer {
    float mass=0,depth=0,support=0;
};
struct LiveCell {
    float inv=0;
    LiveLayer front,back;
    bool separated=false,occluded=false;
    LiveLayer& layer(float z,float mass) {return z*inv<mass?front:back;}
    void resolve() {
        separated=front.mass>=.65f && back.mass>=.40f &&
            back.depth*front.mass>1.28f*front.depth*back.mass;
        occluded=separated && front.mass>=1.6f && front.support>=.65f;
    }
};

struct LiveVotes {
    enum Plane:uint8_t { Shared, Front, Back, Hidden, WeakFront };
    struct Evidence {float match=0,space=0,z=0,mismatch=0,width=0;uint16_t cell=0;Plane layer=Shared;};
    std::vector<Evidence> obs;
    struct Counts {int matched=0,seen=0,front=0,far=0,hidden=0;};
};

// Reuse visibility accumulated by the trainer. Use the current pose
// solution for all projections, even for the common cameras.
template<class Row=IgsGaussGpu>
static std::vector<float> RetainLive(const std::vector<Row>& states,
        const std::vector<View>& now,const std::vector<int>& common,
        std::ostringstream& report,bool layers=false,LiveVotes* scratch=nullptr) {
    const double tic=MonoNowMs();
    // One disjoint row per view. RebaseLive already checked for >= 4 matches.
    constexpr int grid=6,side=W/grid;
    static_assert(W%grid==0 && side*side<=65535);
    const int n=int(states.size());
    if(common.size()<2 || !n)return {};
    const int samples=std::min(6,int(common.size()));
    constexpr auto Shared=LiveVotes::Shared,Front=LiveVotes::Front,Back=LiveVotes::Back;
    constexpr auto WeakFront=LiveVotes::WeakFront,Hidden=LiveVotes::Hidden;
    // A zero cell invalidates every other field in the row.
    LiveVotes temp;
    auto& obs=(scratch?*scratch:temp).obs;
    if(scratch && obs.empty())obs.reserve(64000*6);
    obs.resize(n*samples);
    TrainFor(samples,[&](int k,int){
        const auto& view=now[common[k*(common.size()-1)/(samples-1)]];
        std::vector<float> mass(side*side+1),depth(side*side+1);
        std::vector<LiveCell> cells(layers?mass.size():0);
        auto* row=obs.data()+k*n;
        for(int i=0;i<n;++i) {
            const auto& g=states[i];
            row[i].cell=0;
            row[i].layer=Shared;
            V p=view.camera({g.pSigma[0],g.pSigma[1],g.pSigma[2]});
            if(p.z<=.01f)continue;
            float x=view.fx*p.x/p.z+view.cx,y=view.fy*p.y/p.z+view.cy;
            if(!(x>=0 && y>=0 && x<W && y<W))continue;
            int bin=1+int(y)/grid*side+int(x)/grid;
            row[i].cell=bin;
            mass[bin]+=g.colorAlpha[3];
            depth[bin]+=p.z*g.colorAlpha[3];
            if(layers)cells[bin].inv+=g.colorAlpha[3]/p.z;
            row[i].z=p.z;
            float radius=std::max(g.pSigma[3],std::max(g.axes[0],g.axes[1]))*view.fx/p.z;
            row[i].width=std::min(1.f,radius*.25f);
            // Compare the learned base color against half-resolution RGB.
            V rgb=view.lo[int(y/2)*(W/2)+int(x/2)];
            float e=Sad(rgb,{g.colorAlpha[0],g.colorAlpha[1],g.colorAlpha[2]});
            row[i].match=std::max(0.f,1.f-e*3.f);
        }
        if(layers) {
            for(int i=0;i<n;++i)if(row[i].cell) {
                auto& o=row[i];
                auto& layer=cells[o.cell].layer(o.z,mass[o.cell]);
                float a=states[i].colorAlpha[3];
                layer.mass+=a;
                layer.depth+=a*o.z;
                layer.support+=a*o.match;
            }
            for(auto& c:cells)c.resolve();
        }
        for(int i=0;i<n;++i)if(row[i].cell) {
            auto& o=row[i];
            float total=mass[o.cell];
            o.space=4.f/(4.f+total);
            // Compare against the local opacity-weighted depth only when
            // there is more mass than two opaque points in this cell.
            o.mismatch=total>2.f && o.z*total<.75f*depth[o.cell]?1.f-o.match:0.f;
            if(layers && cells[o.cell].separated) {
                auto& c=cells[o.cell];
                auto& layer=c.layer(o.z,total);
                o.layer=(&layer==&c.front)?Front:Back;
                float space=4.f/(4.f+layer.mass);
                float mismatch=layer.mass>2.f && o.z*layer.mass<.75f*layer.depth?1.f-o.match:0.f;
                if(o.layer==Back && c.occluded) {
                    // A hidden projection cannot vote with the foreground's
                    // color. Other unblocked cameras can still save the point.
                    o.layer=Hidden;
                    o.match=mismatch=0;
                }
                if(o.layer==Front) {
                    if(c.occluded) {
                        // Only let a supported foreground surface claim
                        // its own coverage. Weak near points keep the
                        // original whole-cell color and depth test.
                        o.space+=.35f*(space-o.space);
                        o.mismatch=std::min(o.mismatch,mismatch);
                    } else if(c.back.support>=.50f && c.back.mass>=1.2f && o.match<.25f) {
                        o.layer=WeakFront;
                    }
                } else {
                    // Occlusion removes the color vote. Preserve the shared
                    // coverage floor until another camera exposes the rear.
                    if(o.layer==Back)o.space+=o.match*(space-o.space);
                    o.mismatch=mismatch;
                }
            }
        }
    });
    std::vector<float> ranks(n);
    // Reduce in contiguous point ranges. The six camera contributions
    // are still accumulated in exactly the original order for each row.
    auto score=[&](int i,LiveVotes::Counts& stats) {
        const auto& g=states[i];
        int weak=0;
        float best=0,second=0,nearMismatch=0,broad=0;
        for(int j=0;j<samples;++j) {
            const auto& o=obs[j*n+i];
            if(!o.cell)continue;
            stats.front+=(o.layer==Front || o.layer==WeakFront);
            weak+=o.layer==WeakFront;
            stats.far+=o.layer==Back;
            stats.hidden+=o.layer==Hidden;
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
        // Two independent weak votes saturate the discount. Strong
        // matches in two other cameras override it.
        ranks[i]-=.32f*std::min(1.f,.5f*weak)*(1.f-second);
        stats.matched+=second>.25f;
        stats.seen+=g.flags[0]>0;
    };
    LiveVotes::Counts total;
    if(scratch) {
        constexpr int chunk=512;
        std::vector<LiveVotes::Counts> parts((n+chunk-1)/chunk);
        TrainFor(int(parts.size()),[&](int k,int){
            LiveVotes::Counts local;
            for(int i=k*chunk;i<std::min(n,(k+1)*chunk);++i)score(i,local);
            parts[k]=local;
        });
        for(const auto& part:parts) {
            total.front+=part.front; total.far+=part.far; total.hidden+=part.hidden;
            total.matched+=part.matched; total.seen+=part.seen;
        }
    } else for(int i=0;i<n;++i)score(i,total);
    const auto& [matched,seen,front,far,hidden]=total;
    report<<R"(,"layerMode":)"<<(layers?17:0)<<R"(,"frontObs":)"<<front
          <<R"(,"backObs":)"<<far<<R"(,"hiddenObs":)"<<hidden;
    report<<R"(,"match2":)"<<matched<<R"(,"seen":)"<<seen<<R"(,"retainMs":)"<<MonoNowMs()-tic;
    return ranks;
}
