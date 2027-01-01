// Build only from a private snapshot. GPU state is touched by the training
// thread after the future is ready, never by the image/seed worker.
struct LiveBatch {
    Input input;
    std::vector<View> views;
    std::vector<V> points;
    std::vector<float> depths;
    std::vector<Gaussian> candidates;
    std::vector<uint32_t> order;
    size_t fresh=0;
    double buildMs=0;
};

static std::string LiveLeaf(const std::string& path) {
    return path.substr(path.find_last_of('/')+1);
}

static LiveBatch BuildLive(Input next,std::vector<std::string> previous,bool inject,bool dump,bool preRank,bool novel,
                           bool guardHorizon) {
    const double start=MonoNowMs();
    LiveBatch b;
    if(dump)DumpInput(next,next.directory);
    const int count=int(next.cameras.size());
    b.views.resize(count);
    TrainFor(count,[&](int i,int) {
        b.views[i].init(next.cameras[i],next.rgb[i]);
        b.views[i].makeQuarter();
    });
    next.rgb.clear();
    for(auto& p:next.landmarks) {
        V v{p[0],p[1],p[2]};
        if(!std::isfinite(v.dot(v)))continue;
        b.points.push_back(v);
        float d=b.views[count/2].camera(v).z;
        if(d>.01f)b.depths.push_back(d);
    }
    if(inject && b.depths.size()>=12) {
        std::vector<int> fresh,known;
        for(int i=0;i<count;++i) {
            const auto leaf=LiveLeaf(next.rawPaths[i]);
            if(std::none_of(previous.begin(),previous.end(),[&](const std::string& p){
                return LiveLeaf(p)==leaf;
            }))fresh.push_back(i);
            else if(novel)known.push_back(i);
        }
        b.fresh=fresh.size();
        std::vector<std::vector<Gaussian>> sets(fresh.size());
        TrainFor(int(fresh.size()),[&](int i,int){
            Seed(b.views,b.points,fresh[i],sets[i],true,true,84000.f,true,false,false,false,true,guardHorizon);
            if(!novel)return;
            // All cameras must be in the new pose solution. Count interior
            // projections as a coverage proxy, not a test of occlusion.
            for(auto& g:sets[i]) {
                int seen=0;
                for(auto it=known.rbegin();it!=known.rend() && seen<3;++it) {
                    const auto& v=b.views[*it];
                    V p=v.camera(g.p);
                    if(p.z<=.01f)continue;
                    float x=v.fx*p.x/p.z+v.cx,y=v.fy*p.y/p.z+v.cy;
                    if(x>=6 && y>=6 && x<W-6 && y<W-6)++seen;
                }
                // Prefer newly exposed regions within the existing quota.
                const float uncovered=1.f-seen/3.f;
                const float weight=uncovered*(g.alpha>.5f?1.f:.35f);
                g.score+=.45f*weight;
            }
        });
        for(auto& group:sets)b.candidates.insert(b.candidates.end(),group.begin(),group.end());
    }
    if(preRank)b.order=RankByPosition(b.candidates,true);
    b.input=std::move(next);
    b.buildMs=MonoNowMs()-start;
    return b;
}

#include "igs_retention.inl"

// Register the two pose solutions using shared camera identities. Geometry
// lives in the solver frame, so never infer scale from the depth histogram
// of a moving camera. Splat order and the higher-order SH planes stay fixed.
static bool RebaseLive(const Input& a,const Input& b,const std::vector<View>& old,
                       const std::vector<View>& now,IgsVkTrainer& gpu,std::ostringstream& report,
                       LiveBatch& batch,bool inject,bool retain,bool parallelCopy,bool layers) {
    if(a.rawPaths.size()!=old.size() || b.rawPaths.size()!=now.size())return false;
    struct Match {int src,dst;};
    std::vector<Match> matches;
    for(int i=0;i<int(old.size());++i)for(int j=0;j<int(now.size());++j)
        if(LiveLeaf(a.rawPaths[i])==LiveLeaf(b.rawPaths[j])) {
            // Different directories may contain other clips with the same names.
            for(size_t p=0;p<old[i].hi.size();p+=1021)
                if(Sad(old[i].hi[p],now[j].hi[p])>1.e-6f)return false;
            matches.push_back({i,j});
            break;
        }
    if(matches.size()<4)return false;
    const auto len=[](V v){return std::sqrt(v.dot(v));};
    const auto cross=[](V u,V v){return V{u.y*v.z-u.z*v.y,u.z*v.x-u.x*v.z,u.x*v.y-u.y*v.x};};
    std::vector<float> scales;
    V sum{},before{},after{};
    float real=0;
    for(auto [i,j]:matches) {
        const auto& x=old[i];
        const auto& y=now[j];
        before+=x.eye; after+=y.eye;
        float trace=x.right.dot(y.right)+x.down.dot(y.down)+x.z.dot(y.z);
        if(!(trace>2.7f))return false;
        real+=1.f+trace;
        sum+=cross(x.right,y.right)+cross(x.down,y.down)+cross(x.z,y.z);
        for(auto [u,v]:matches)if(u<i) {
            float base=len(old[u].eye-x.eye);
            if(base>.01f)scales.push_back(len(now[v].eye-y.eye)/base);
        }
    }
    if(scales.size()<3)return false;
    float scale=Med(scales);
    if(!(scale>.5f && scale<2.f))return false;
    const float inv=1.f/std::sqrt(sum.dot(sum)+real*real);
    const V q=sum*inv;
    const float w=real*inv;
    const auto rotate=[&](V u){return u+cross(q,u*w+cross(q,u))*2.f;};
    V t=(after-rotate(before)*scale)*(1.f/matches.size());
    if(!std::isfinite(t.dot(t)))return false;
    float rms=0;
    for(auto [i,j]:matches) {
        auto error=rotate(old[i].eye)*scale+t-now[j].eye;
        rms+=error.dot(error);
    }
    std::vector<IgsGaussGpu> states;
    std::string err;
    report<<R"(,"pbank":)"<<int(parallelCopy);
    IgsVkTrainer::BankDispatch dispatch=nullptr;
    if(parallelCopy)dispatch=[](int n,const std::function<void(int,int)>& fn){ TrainFor(n,fn); };
    if(!gpu.ReadState(states,err,false,dispatch))return false;
    TrainFor(int(states.size()),[&](int i,int){
        auto& g=states[i];
        auto transform=[&](float* arr,float f,V offset){
            V r=rotate({arr[0],arr[1],arr[2]})*f+offset;
            arr[0]=r.x; arr[1]=r.y; arr[2]=r.z;
        };
        transform(g.pSigma,scale,t);
        g.pSigma[3]*=scale;
        g.axes[0]*=scale; g.axes[1]*=scale;
        transform(g.m,1.f/scale,{});
        transform(g.intervalGrad,1.f/scale,{});
        for(int k=0;k<3;++k)g.v[k]/=(scale*scale);
        V h{g.quat[1],g.quat[2],g.quat[3]};
        V v=h*w+q*g.quat[0]+cross(q,h);
        g.quat[0]=w*g.quat[0]-q.dot(h);
        g.quat[1]=v.x; g.quat[2]=v.y; g.quat[3]=v.z;
    });
    report<<R"(,"common":)"<<matches.size()<<R"(,"scale":)"<<scale
          <<R"(,"angle":)"<<2.f*std::asin(len(q))*57.29578f<<R"(,"translation":)"<<len(t)
          <<R"(,"rms":)"<<std::sqrt(rms/matches.size())<<R"(,"corrected":)"<<states.size();
    // Change which slots are replaced, without enlarging the pool or
    // skipping any scheduled density event.
    std::vector<uint32_t> replaced;
    if(inject) {
        auto& candidates=batch.candidates;
        const size_t quota=std::min(states.size()/3,44000*batch.fresh/now.size());
        if(quota && !candidates.empty()) {
            if(batch.order.empty())OrderByPosition(candidates,quota,true);
            else KeepRanked(candidates,quota,std::move(batch.order));
            std::vector<uint32_t> ids(states.size());
            std::iota(ids.begin(),ids.end(),0u);
            const size_t count=std::min(candidates.size(),quota);
            std::vector<float> ranks;
            if(retain) {
                std::vector<int> common;
                common.reserve(matches.size());
                for(const auto& m:matches)common.push_back(m.dst);
                ranks=RetainLive(states,now,common,report,layers);
            }
            std::nth_element(ids.begin(),ids.begin()+count,ids.end(),[&](auto u,auto v) {
                if(!ranks.empty())return ranks[u]<ranks[v];
                return states[u].colorAlpha[3]<states[v].colorAlpha[3];
            });
            replaced.assign(ids.begin(),ids.begin()+count);
            std::sort(replaced.begin(),replaced.end());
            for(size_t i=0;i<count;++i) {
                const auto& g=candidates[i];
                auto& row=states[replaced[i]];
                row=ToGpu(g);
                row.axes[0]=g.sigma;
                row.axes[1]=g.sigma*.42f;
                V axis=now[g.slot].z;
                if(axis.z<0)axis=axis*(-1.f);
                const float f=1.f/std::sqrt(2.f*(1.f+axis.z));
                row.quat[0]=(1.f+axis.z)*f;
                row.quat[1]=-axis.y*f;
                row.quat[2]=axis.x*f;
            }
        }
        report<<R"(,"injected":)"<<replaced.size();
    }
    return gpu.RestoreGeometry(states,replaced,dispatch);
}
