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

// Correct only very broad depth distributions, once, in final coordinates.
// A central training camera anchors directions. The inverse-depth change
// is bounded by an estimated parallax budget, not an absolute depth in metres.
template<class Row>
static void LimitFarTail(std::vector<Row>& states,const std::vector<View>& cameras,
                         int shift,std::ostringstream& report,int gain=0,int separate=0) {
    if((shift<=0 && gain<=0 && separate<=0) || cameras.size()!=40 || states.empty())return;
    const auto& ref=cameras[cameras.size()/2];
    auto inFrame=[&](const Row& g) {
        const V p=ref.camera({g.pSigma[0],g.pSigma[1],g.pSigma[2]});
        if(!(p.z>.01f) || !std::isfinite(p.z))return 0.f;
        float x=ref.fx*p.x/p.z+ref.cx,y=ref.fy*p.y/p.z+ref.cy;
        return x>=0 && x<W && y>=0 && y<W?p.z:0.f;
    };
    std::vector<float> sample;
    sample.reserve(states.size()/13+1);
    for(size_t i=0;i<states.size();i+=13) {
        float z=inFrame(states[i]);
        if(z>0)sample.push_back(z);
    }
    if(sample.size()<128)return;
    const float mid=Med(sample);
    const int far=int(std::count_if(sample.begin(),sample.end(),[&](float z){return z>4.f*mid;}));
    const float fraction=float(far)/sample.size();
    float span=0;
    for(const auto& v:cameras) {
        const V delta=v.eye-ref.eye;
        span=std::max(span,std::sqrt(delta.dot(delta))*std::max(v.fx,v.fy));
    }
    int moved=0,boosted=0,attenuated=0;
    if(fraction>=.10f && span>.01f) {
        const float h=2.5f*mid, allowance=float(shift)/span;
        for(auto& g:states) {
            const float z=inFrame(g);
            // Reinforce established background surfaces only. Leave weak
            // floaters, unseen rows and foreground opacity unchanged.
            if(gain>0 && z>1.25f*mid && g.flags[0]>=3 && g.colorAlpha[3]>.08f) {
                const float taper=std::min(1.f,z/mid-1.25f);
                float& alpha=g.colorAlpha[3];
                const float strength=.02f*gain*taper*std::min(1.f,(alpha-.08f)*5.f);
                alpha=std::min(.98f,alpha+strength*alpha*(1.f-alpha));
                ++boosted;
            }
            // Prefer a distinct surface to several weak translucent layers.
            // Keep the near field and never combine two opacity policies.
            if(separate>0 && gain==0 && z>.65f*mid && g.flags[0]>=3) {
                const float taper=std::min(1.f,(z/mid-.65f)*2.f);
                float& alpha=g.colorAlpha[3];
                float old=alpha;
                alpha=std::clamp(old+.04f*separate*taper*old*(1.f-old)*(old-.36f),.005f,.98f);
                boosted+=alpha>old;
                attenuated+=alpha<old;
            }
            if(shift<=0 || z<=h)continue;
            const float target=std::max(h*(2.f-h/z),z/(1.f+z*allowance));
            const float scale=target/z;
            if(!(scale>0 && scale<1))continue;
            const V p{g.pSigma[0],g.pSigma[1],g.pSigma[2]};
            const V q=ref.eye+(p-ref.eye)*scale;
            g.pSigma[0]=q.x; g.pSigma[1]=q.y; g.pSigma[2]=q.z;
            g.pSigma[3]*=scale;
            g.axes[0]*=scale; g.axes[1]*=scale;
            for(int j=0;j<3;++j) {
                g.m[j]/=scale; g.intervalGrad[j]/=scale; g.v[j]/=(scale*scale);
            }
            ++moved;
        }
    }
    report<<R"(,"tailFraction":)"<<fraction<<R"(,"tailMoved":)"<<moved
          <<R"(,"tailMedian":)"<<mid<<R"(,"tailSpan":)"<<span<<R"(,"tailBoost":)"<<boosted<<R"(,"tailFaint":)"<<attenuated;
}

// Optional sparse training-frame detections. No wait on the training path:
// the detector atomically publishes a complete file or we skip this update.
struct LiveFaceGuard {
    struct Box {float x=0,y=0,w=0,h=0;};
    Box boxes[9]{};
    bool loaded=false;
    int elapsed=0,errors=0;
    void read(const std::string& window) {
        if(loaded)return;
        FILE* file=std::fopen((window+"/face_weights.txt").c_str(),"r");
        if(!file)return;
        int n=0;
        bool ok=std::fscanf(file,"%d%d%d",&n,&elapsed,&errors)==3 && n==9;
        for(auto& b:boxes) {
            if(!ok || std::fscanf(file,"%f%f%f%f",&b.x,&b.y,&b.w,&b.h)!=4 ||
               !(b.x>=0 && b.y>=0 && b.w>=0 && b.h>=0 && b.x+b.w<=1.001f && b.y+b.h<=1.001f)) {
                ok=false;break;
            }
        }
        std::fclose(file);
        loaded=ok;
    }

    template<class Row>
    void apply(const Input& next,const std::vector<View>& views,
               const std::vector<Row>& states,std::vector<float>& ranks,
               float boost,std::ostringstream& report) const {
        int ids[9]{},count=0;
        if(loaded && ranks.size()==states.size())for(int k=0;k<9;++k) {
            char name[32];
            std::snprintf(name,sizeof(name),"raw_%04d.rgb",3*k);
            if(3*k>=int(views.size()) || LiveLeaf(next.rawPaths[3*k])!=name) {
                count=0;break;
            }
            if(boxes[k].w>0 && boxes[k].h>0)ids[count++]=k;
        }
        std::array<int,Threads> tally{};
        if(count>=3)TrainFor(int(states.size()),[&](int i,int tid) {
            const auto& g=states[i];
            if(g.flags[0]<2)return;
            int votes=0;
            for(int j=0;j<count;++j) {
                int k=ids[j];
                const auto& b=boxes[k];
                const auto& v=views[3*k];
                V p=v.camera({g.pSigma[0],g.pSigma[1],g.pSigma[2]});
                if(p.z<=.01f)continue;
                float x=(v.fx*p.x/p.z+v.cx)/W,y=(v.fy*p.y/p.z+v.cy)/W;
                if(x>=b.x && x<b.x+b.w && y>=b.y && y<b.y+b.h && ++votes==3) {
                    ranks[i]+=boost;
                    ++tally[tid];
                    break;
                }
            }
        });
        report<<R"(,"shieldBoxes":)"<<count<<R"(,"shieldMs":)"<<elapsed
              <<R"(,"shielded":)"<<std::accumulate(tally.begin(),tally.end(),0);
    }
};


// Register the two pose solutions using shared camera identities. Geometry
// lives in the solver frame, so never infer scale from the depth histogram
// of a moving camera. Splat order and the higher-order SH planes stay fixed.
template<class Row>
static bool RebaseLive(const Input& a,const Input& b,const std::vector<View>& old,
                       const std::vector<View>& now,IgsVkTrainer& gpu,std::ostringstream& report,
                       LiveBatch& batch,bool inject,bool retain,bool parallelCopy,bool layers,
                       std::vector<Row>& states,LiveVotes* votes,int farShift,int backGain,int separate,
                       bool protectObserved,const LiveFaceGuard& faceGuard,int shield) {
    constexpr bool compact=std::is_same_v<Row,IgsRebaseRow>;
    report<<R"(,"compact":)"<<int(compact);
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
    std::string err;
    report<<R"(,"pbank":)"<<int(parallelCopy);
    IgsVkTrainer::BankDispatch dispatch=nullptr;
    if(parallelCopy)dispatch=[](int n,const std::function<void(int,int)>& fn){ TrainFor(n,fn); };
    const double readStart=MonoNowMs();
    if constexpr(compact) {
        if(!gpu.ReadRebase(states))return false;
    } else if(!gpu.ReadState(states,err,false,dispatch))return false;
    const double movedStart=MonoNowMs();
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
    LimitFarTail(states,now,farShift,report,backGain,separate);
    const double scoreStart=MonoNowMs();
    report<<R"(,"common":)"<<matches.size()<<R"(,"scale":)"<<scale
          <<R"(,"angle":)"<<2.f*std::asin(len(q))*57.29578f<<R"(,"translation":)"<<len(t)
          <<R"(,"rms":)"<<std::sqrt(rms/matches.size())<<R"(,"corrected":)"<<states.size();
    // Change which slots are replaced, without enlarging the pool or
    // skipping any scheduled density event.
    std::vector<uint32_t> replaced;
    std::vector<IgsGaussGpu> born;
    double selectMs=0, replaceMs=0, protectMs=0;
    if(inject) {
        auto& candidates=batch.candidates;
        const size_t quota=std::min(states.size()/3,44000*batch.fresh/now.size());
        if(quota && !candidates.empty()) {
            double selectStart=MonoNowMs();
            if(batch.order.empty())OrderByPosition(candidates,quota,true);
            else KeepRanked(candidates,quota,std::move(batch.order));
            std::vector<uint32_t> ids(states.size());
            std::iota(ids.begin(),ids.end(),0u);
            const size_t count=std::min(candidates.size(),quota);
            std::vector<float> ranks;
            selectMs=MonoNowMs()-selectStart;
            if(retain) {
                std::vector<int> common;
                common.reserve(matches.size());
                for(const auto& m:matches)common.push_back(m.dst);
                ranks=RetainLive(states,now,common,report,layers,votes);
                const double protectStart=MonoNowMs();
                if(shield>0)faceGuard.apply(b,now,states,ranks,shield*.01f,report);
                protectMs=MonoNowMs()-protectStart;
            }
            if(protectObserved && ranks.empty()) {
                // Keep low-opacity surfaces with repeated support. Saturate
                // the vote so the initial ten cameras cannot monopolise it.
                ranks.resize(states.size());
                TrainFor(int(states.size()),[&](int i,int) {
                    const auto& g=states[i];
                    const float support=std::min(1.f,float(g.flags[0])*(1.f/16.f));
                    ranks[i]=g.colorAlpha[3]+.08f*support;
                });
            }
            const double replaceStart=MonoNowMs();
            std::nth_element(ids.begin(),ids.begin()+count,ids.end(),[&](auto u,auto v) {
                if(!ranks.empty())return ranks[u]<ranks[v];
                return states[u].colorAlpha[3]<states[v].colorAlpha[3];
            });
            replaced.assign(ids.begin(),ids.begin()+count);
            std::sort(replaced.begin(),replaced.end());
            if constexpr(compact)born.resize(count);
            for(size_t i=0;i<count;++i) {
                const auto& g=candidates[i];
                auto& row=[&]() -> IgsGaussGpu& {
                    if constexpr(compact)return born[i];
                    else return states[replaced[i]];
                }();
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
            replaceMs=MonoNowMs()-replaceStart;
        }
        report<<R"(,"injected":)"<<replaced.size();
    }
    const double writeStart=MonoNowMs();
    if constexpr(compact) {
        if(!gpu.WriteRebase(states,replaced,born,backGain>0 || separate>0))return false;
    } else if(!gpu.RestoreGeometry(states,replaced,dispatch))return false;
    const double done=MonoNowMs();
    report<<R"(,"readMs":)"<<movedStart-readStart<<R"(,"transformMs":)"<<scoreStart-movedStart
          <<R"(,"selectMs":)"<<selectMs<<R"(,"protectMs":)"<<protectMs
          <<R"(,"replaceMs":)"<<replaceMs<<R"(,"writeMs":)"<<done-writeStart;
    return true;
}
