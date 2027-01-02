// Serial ownership follows the same busy flag as Execute. No background loop
// here: the viewer grants exactly one pair per idle request.
bool PackStudioSplats(const Trainer &model,bool fixedPool,bool aniso,bool rotate,
                      std::vector<GaussianSplat> &splats,std::vector<float> *axes) {
    for (auto &g:model.gs) {
        if (!fixedPool && g.alpha<.04f) continue;
        if (!std::isfinite(g.p.dot(g.p)+g.color.dot(g.color)+g.sigma+g.alpha+g.sigmaY+g.sigmaZ)) return false;
        if(!(g.alpha>0.f && g.alpha<1.f && g.sigma>0.f) ||
           (aniso && !(g.sigmaY>0.f && g.sigmaZ>0.f))) return false;
        GaussianSplat s;
        s.x=g.p.x; s.y=g.p.y; s.z=g.p.z;
        if(axes) { axes[0].push_back(s.x); axes[1].push_back(s.y); axes[2].push_back(s.z); }
        if (aniso) {
            s.log_scale[0]=std::log(g.sigma);
            s.log_scale[1]=std::log(g.sigmaY);
            s.log_scale[2]=std::log(g.sigmaZ);
            if (rotate) {
                // Canonicalize the equivalent q/-q pair for viewers that
                // reconstruct the nonnegative scalar part from xyz.
                const auto &q=model.rotations[g.slot].q;
                float sign=q.w<0.f?-1.f:1.f;
                s.rot[0]=sign*q.w; s.rot[1]=sign*q.xyz.x;
                s.rot[2]=sign*q.xyz.y; s.rot[3]=sign*q.xyz.z;
            }
        } else std::fill_n(s.log_scale,3,std::log(g.sigma));
        s.opacity_logit=std::log(g.alpha/(1-g.alpha));
        V dc=(g.color-V{.5f,.5f,.5f})*3.5449077f;
        s.f_dc[0]=dc.x; s.f_dc[1]=dc.y; s.f_dc[2]=dc.z;
        s.f_rest[0]=g.sh[0].x; s.f_rest[1]=g.sh[0].y; s.f_rest[2]=g.sh[0].z;
        s.f_rest[3]=g.sh[1].x; s.f_rest[4]=g.sh[1].y; s.f_rest[5]=g.sh[1].z;
        s.f_rest[6]=g.sh[2].x; s.f_rest[7]=g.sh[2].y; s.f_rest[8]=g.sh[2].z;
        splats.push_back(s);
    }
    return true;
}

template<class Cameras>
int ClampStudioAxes(std::vector<GaussianSplat> &splats,const Cameras &views) {
    std::vector<uint8_t> changed(splats.size());
    TrainFor(int(splats.size()),[&](int i,int) {
        auto &s=splats[i];
        V p{s.x,s.y,s.z};
        float d2=1e30f;
        for(const auto &v:views) {
            const V d=p-v.eye;
            d2=std::min(d2,d.dot(d));
        }
        const float limit=std::log(.04f*std::sqrt(std::max(1e-12f,d2)));
        for(int k=0;k<3;++k) if(s.log_scale[k]>limit) {
            s.log_scale[k]=limit;
            changed[i]=1;
        }
    });
    return int(std::count(changed.begin(),changed.end(),uint8_t(1)));
}

// Protect well-fitted neighbourhoods at export. Only the row ID travels
// through the optimiser. The terminal density pass can compact survivors.
struct IdleLocal {
    static constexpr int side=42;
    struct Patch {
        std::array<float,side*side> anchor{}, current{};
        bool ready=false;
    };
    struct Anchor { V p; float alpha; };
    std::array<Patch,8> patches{};
    std::vector<Anchor> saved;
    std::vector<V> savedAxes;
    bool keepScale=false;
    // Keep half the log-scale shrink. Expansion and colour fitting remain free.
    static float floorScale(float current,float prior) {
        return current>0 && prior>current?std::sqrt(current*prior):current;
    }
    bool enabled=false;
    unsigned protectedCount=0;
    int trust=0;
    static constexpr uint32_t stopBit=0x80000000u;
    int rest=0;
    std::array<Patch,8> previous{};
    unsigned stopped=0,resumed=0;

    // Compare the same camera at two sweeps. Don't stop an occluded,
    // under-covered or still improving patch on a single good observation.
    template<class Coverage>
    bool converged(const Coverage& cover,V point,unsigned step) const {
        unsigned seen=0,votes=0;
        for(size_t n=0;n<patches.size();++n) {
            const auto& s=cover.samples[n];
            const auto& e=patches[n];
            if(!s.ready || !e.ready || (step==80 && !previous[n].ready))continue;
            float z;
            const int k=project(s.camera,point,z);
            if(k<0)continue;
            ++seen;
            if(s.trans[k]>.06f)continue;
            float old=step==80?previous[n].current[k]:e.anchor[k], now=e.current[k];
            const float ceiling=rest==1?.001f:.0025f;
            if(now<=ceiling && now>=.75f*old && now<=1.35f*old+.0001f)++votes;
        }
        return votes>=3 && (rest==1?3*votes>=2*seen:2*votes>=seen);
    }

    template<class Coverage>
    void pause(const Trainer& model,std::vector<IgsGaussGpu>& state,const Coverage& cover,unsigned step) {
        stopped=resumed=0;
        if(!rest || (step!=80 && step!=160))return;
        std::vector<uint8_t> changes(state.size());
        TrainFor(int(state.size()),[&](int i,int) {
            auto& flag=state[i].flags[3];
            const bool was=(flag&stopBit)!=0;
            flag&=~stopBit;
            const auto& g=model.gs[i];
            if(flag && flag<=saved.size() && g.alpha>=.10f && converged(cover,g.p,step)) {
                flag|=stopBit;
                changes[i]=1;
            } else if(was)changes[i]=2;
        });
        stopped=unsigned(std::count(changes.begin(),changes.end(),1));
        resumed=unsigned(std::count(changes.begin(),changes.end(),2));
    }

    void observe(const IgsVkTrainer &gpu,unsigned view,bool second,unsigned step,
                 std::array<float,42*42>* deficit=nullptr) {
        if(!enabled || view>=40 || view%5!=2)return;
        if(step<40 && rest) {
            auto& p=previous[view/5];
            p.ready=gpu.IdlePatchError(view,second,p.current);
            return;
        }
        auto& patch=patches[view/5];
        bool ok=gpu.IdlePatchError(view,second,patch.current,deficit);
        if(!ok && deficit)deficit->fill(0.f);
        if(step<80) {
            patch.ready=ok;
            if(ok)patch.anchor=patch.current;
        } else if(!ok)patch.ready=false;
    }

    static int project(const IgsVkTrainer::GuardView &c,V point,float &z) {
        const V p=point-V{c.eye.x,c.eye.y,c.eye.z};
        auto dot=[&](IgsFloat4 a){return p.x*a.x+p.y*a.y+p.z*a.z;};
        z=dot(c.z);
        if(!(z>0))return -1;
        float u=dot(c.right)*c.right.w/z+c.z.w;
        float v=dot(c.down)*c.down.w/z+c.eye.w;
        if(!(u>=0 && v>=0 && u<W && v<W))return -1;
        return int(v)/8*side+int(u)/8;
    }

    template<class Coverage>
    bool settled(const Coverage& cover,V point,float* weight=nullptr) const {
        unsigned seen=0,good=0,stalled=0;
        for(size_t n=0;n<patches.size();++n) {
            const auto &s=cover.samples[n];
            const auto &e=patches[n];
            if(!e.ready || !s.ready)continue;
            float z;
            int k=project(s.camera,point,z);
            if(k<0)continue;
            ++seen;
            // Keep the 8px boundary of a fitted surface with its interior.
            if(s.trans[k]>.08f)continue;
            bool fit=false;
            for(int y=std::max(0,k/side-1);y<=std::min(side-1,k/side+1) && !fit;++y)
                for(int x=std::max(0,k%side-1);x<=std::min(side-1,k%side+1);++x) {
                    int j=y*side+x;
                    if(e.anchor[j]<.001f && e.current[j]>=.65f*e.anchor[j]) { fit=true; break; }
                }
            good+=fit;
            if(trust==1 && fit) {
                // A fitted neighbour is not enough to freeze this surface.
                // Require a low residual and little gain on this very patch.
                float ref=e.anchor[k], now=e.current[k];
                if(ref<.0025f && now>=.75f*ref)++stalled;
            }
        }
        if(weight && (trust==2 || (stalled>=3 && 2*stalled>=seen)))*weight=1.f;
        return good>=3 && 2*good>=seen;
    }

    template<class Coverage>
    void publish(Trainer& model,std::vector<IgsGaussGpu>& state,const Coverage& cover,unsigned step) {
        protectedCount=0;
        if(!enabled)return;
        if(step==80) {
            saved.resize(state.size());
            if(keepScale)savedAxes.resize(state.size());
            TrainFor(int(state.size()),[&](int i,int) {
                const auto& g=model.gs[i];
                auto& a=saved[i];
                state[i].flags[3]=uint32_t(i+1);
                a={g.p,g.alpha};
                if(keepScale)savedAxes[i]={g.sigma,g.sigmaY,g.sigmaZ};
            });
            return;
        }
        std::vector<uint8_t> kept(state.size());
        TrainFor(int(state.size()),[&](int i,int) {
            unsigned id=state[i].flags[3]&~stopBit;
            auto& g=model.gs[i];
            if(!id || id>saved.size() || g.alpha<.04f)return;
            const auto& a=saved[id-1];
            float weight=.6f;
            if(a.alpha<.04f || !settled(cover,a.p,&weight))return;
            // Export only. Leave the resident Adam state unchanged.
            g.p=weight==1.f?a.p:g.p*.4f+a.p*.6f;
            if(keepScale && weight==1.f && id<=savedAxes.size()) {
                const auto& axes=savedAxes[id-1];
                g.sigma=floorScale(g.sigma,axes.x);
                g.sigmaY=floorScale(g.sigmaY,axes.y);
                g.sigmaZ=floorScale(g.sigmaZ,axes.z);
            }
            kept[i]=1;
        });
        protectedCount=unsigned(std::count(kept.begin(),kept.end(),uint8_t(1)));
    }
};

// Look for a translucent obstruction in front of a well-supported surface.
// Per-camera votes use projected area, not raw splat counts. A far layer
// behind a nearer occluder is not evidence against that background.
struct IdleDepth {
    static constexpr int bins=48, side=IdleLocal::side;
    struct Histogram {
        float mass[bins]{};
        float total=0;
        int mode=-1;
        float window(int i) const {
            return mass[i]+(i?mass[i-1]:0)+(i+1<bins?mass[i+1]:0);
        }
        void finish() {
            if(total<=0)return;
            float best=.45f*total;
            for(int i=0;i<bins;++i) {
                float w=window(i);
                if(w>best) { mode=i; best=w; }
            }
        }
    };
    struct Vote {
        uint8_t seen=0,front=0,support=0,thin=0;
        uint8_t surface=0,peripheral=0,dark=0;
        float gap=0;
        void add(const Histogram& h,int b,float trans) {
            ++seen;
            thin+=trans>.14f;
            front+=h.mode>=b+3;
            support+=h.window(b)>=.3f*h.total;
        }
        void observeSurface(const Histogram& h,int b,float trans,int cell) {
            // Exclude the central subject, isolated foreground and empty cells.
            if(std::abs(cell%side-20.5f)<9.f && std::abs(cell/side-20.5f)<10.f)return;
            if(h.mode<0 || std::abs(h.mode-b)>1 || h.window(b)<.55f*h.total)return;
            if(!(trans>=.055f && trans<.55f))return;
            ++surface;
            gap+=trans;
        }
        bool reject(float alpha) const {
            return alpha<.22f && front>=3 && 4*front>=3*seen && support<=1 && 2*thin<seen;
        }
    };
    bool enabled=false;
    unsigned removed=0,filled=0;
    float compensation=0;
    bool soften=false;
    unsigned softened=0,extended=0;
    float extent=0;
    bool needDark=false,balance=false;
    // Expand along the two longer local axes, keeping the narrow axis,
    // orientation and centre. Never grow a weak foreground obstruction.
    bool extend(Gaussian& g,const Vote& v) const {
        if(!(extent>0) || v.front || v.surface<3 || 2*v.surface<v.seen ||
           g.alpha<.16f || (needDark && (v.dark<2 || 2*v.dark<v.surface)))return false;
        const float factor=1.f+extent*std::clamp(4.f*v.gap/v.surface,.35f,1.f);
        float* a=&g.sigma;
        float* b=&g.sigmaY;
        float* c=&g.sigmaZ;
        if(*a<*c)std::swap(a,c);
        if(*b<*c)std::swap(b,c);
        *a*=factor;
        *b*=factor;
        // A larger footprint adds light even at fixed opacity. Approximate
        // the training-view DC correction without changing SH1..3 or Adam.
        if(balance)g.color=g.color*(1.f-.75f*(factor-1.f));
        return true;
    }

    static int bin(float z) {
        return int(std::clamp(std::floor(std::log2(z)*4.f)+16.f,0.f,float(bins-1)));
    }
    template<class Coverage>
    void publish(Trainer& model,const Coverage& cover,float unit) {
        removed=filled=softened=extended=0;
        if((!enabled && compensation<=0) || !(unit>0 && std::isfinite(unit)))return;
        const size_t count=model.gs.size();
        // Keep private per-eye votes. No atomic updates or GPU readbacks.
        std::array<std::vector<Vote>,8> votes;
        TrainFor(int(votes.size()),[&](int n,int) {
            const auto& sample=cover.samples[n];
            if(!sample.ready)return;
            const auto& c=sample.camera;
            auto& out=votes[n];
            out.resize(count);
            std::vector<Histogram> grid(side*side);
            std::vector<int> index(count,-1);
            for(size_t i=0;i<count;++i) {
                const auto& g=model.gs[i];
                if(g.alpha<.04f)continue;
                float z;
                int k=IdleLocal::project(c,g.p,z);
                if(k<0)continue;
                int b=bin(z/unit);
                index[i]=k*bins+b;
                float area=std::max({g.sigma*g.sigmaY,g.sigmaY*g.sigmaZ,g.sigmaZ*g.sigma});
                float w=std::clamp(c.right.w*c.down.w*g.alpha*area/(z*z),.01f,3.f);
                grid[k].mass[b]+=w;
                grid[k].total+=w;
            }
            for(auto& h:grid)h.finish();
            for(size_t i=0;i<count;++i) {
                int j=index[i];
                if(j<0 || (extent<=0 && compensation<=0 && model.gs[i].alpha>=.22f))continue;
                int k=j/bins,b=j%bins;
                float trans=sample.trans[k];
                out[i].add(grid[k],b,trans);
                if(soften && (std::abs(k%side-20.5f)>=9.f || std::abs(k/side-20.5f)>=10.f))
                    ++out[i].peripheral;
                if(compensation>0 || extent>0) {
                    out[i].observeSurface(grid[k],b,trans,k);
                    if(out[i].surface && sample.deficit[k]>.006f)++out[i].dark;
                }
            }
        });
        for(size_t i=0;i<count;++i) {
            auto& g=model.gs[i];
            if(g.alpha<.04f || (extent<=0 && compensation<=0 && g.alpha>=.22f))continue;
            Vote v;
            for(const auto& eye:votes)if(!eye.empty()) {
                v.seen+=eye[i].seen;
                v.front+=eye[i].front;
                v.support+=eye[i].support;
                v.thin+=eye[i].thin;
                v.surface+=eye[i].surface;
                v.dark+=eye[i].dark;
                v.peripheral+=eye[i].peripheral;
                v.gap+=eye[i].gap;
            }
            if(extend(g,v))++extended;
            if(enabled && v.reject(g.alpha)) {
                if(!soften) { g.alpha=0; ++removed; }
                else if(!v.thin && v.peripheral>=3 && 2*v.peripheral>=v.seen && g.alpha>.04f) {
                    // Preserve thin and central surfaces. Keep the affected
                    // rows in the file and leave the live GPU bank untouched.
                    g.alpha=std::max(.04f,.25f*g.alpha);
                    ++softened;
                }
            }
            else if(compensation>0 && v.surface>=3 && 2*v.surface>=v.seen && !v.front) {
                // DC correction offsets the increase in accumulated light.
                // Keep the optimiser state and view-dependent SH untouched.
                const float t=v.gap/v.surface;
                const float gain=compensation*std::min(1.f,.5f+2.f*t);
                g.alpha+=gain*g.alpha*(1.f-g.alpha);
                g.color=g.color*(1.f-.8f*t*gain);
                ++filled;
            }
        }
    }
};

// Every 20 idle steps visit all 40 cameras exactly once. Compare two
// complete sweeps with the preceding two, never two unrelated camera pairs.
struct IdleProgress {
    float errors[4][40]{};
    float confidence[40]{};

    void observe(uint32_t step,uint32_t a,uint32_t b,const std::vector<double>& mse) {
        const unsigned row=(step/20)%4;
        if(mse.size()!=2) return;
        errors[row][a]=float(mse[0]);
        errors[row][b]=float(mse[1]);
        if(step<79 || step%20!=19)return;
        for(unsigned v=0;v<40;++v) {
            const float old=errors[(row+1)%4][v]+errors[(row+2)%4][v];
            const float x=errors[(row+3)%4][v],y=errors[row][v];
            // Discounts apparent progress if consecutive visits disagree.
            const float gain=(old-x-y-.5f*std::abs(y-x))/std::max(old,1.e-9f);
            const float score=std::isfinite(gain)?std::clamp(gain*12.5f,0.f,1.f):0.f;
            confidence[v]=step==79?score:.5f*(confidence[v]+score);
        }
    }

    uint32_t rates(uint32_t a,uint32_t b) const {
        // Shared Adam step: the more settled eye limits positional drift.
        // Leave the colour and SH rates unchanged. Units follow igs_train.comp.
        const float k=std::min(confidence[a],confidence[b]);
        const uint32_t xyz=3+uint32_t(16*k), size=11+uint32_t(15*k);
        const uint32_t rotation=8+uint32_t(12*k);
        return (xyz<<14)|(size<<3)|(rotation<<26);
    }
};

// Sample the transmittance that the forward pass already wrote. Only the
// last sweep is needed. Normal replay uses 336, and two independent eyes.
struct IdleCoverage {
    static constexpr int side=42;
    struct Sample {
        IgsVkTrainer::GuardView camera;
        std::array<float,side*side> trans{},deficit{};
        bool ready=false;
    };
    std::array<Sample,8> samples{};
    bool enabled=false,steady=false,feedback=false,measureGap=false;

    void observe(const IgsVkTrainer &gpu,unsigned view,bool second) {
        if(!enabled || view%5!=2 || view>=40)return;
        auto& sample=samples[view/5];
        sample.ready=gpu.IdleTransmittance(second,sample.trans,view,measureGap?&sample.deficit:nullptr);
    }

    void publish(Gaussian &g) const {
        // Do not fill holes behind a closer opaque layer. Require evidence
        // from several cameras, and avoid increasing isolated front floaters.
        int seen=0,thin=0,front=0;
        float gap=0.f;
        for(const auto& sample:samples) {
            if(!sample.ready)continue;
            const auto &c=sample.camera;
            const V p=g.p-V{c.eye.x,c.eye.y,c.eye.z};
            auto dot=[&](IgsFloat4 a){return p.x*a.x+p.y*a.y+p.z*a.z;};
            float z=dot(c.z);
            if(!(z>0))continue;
            float u=dot(c.right)*c.right.w/z+c.z.w;
            float v=dot(c.down)*c.down.w/z+c.eye.w;
            if(!(u>=0 && v>=0 && u<W && v<W))continue;
            ++seen;
            float anchor=c.depth[int(v)/32*11+int(u)/32];
            if(anchor>0 && z<.65f*anchor) { ++front; continue; }
            const float t=sample.trans[int(v)/8*side+int(u)/8];
            if(t<.065f || t>.75f)continue;
            if(std::abs(u-W*.5f)<.22f*W && std::abs(v-W*.5f)<.24f*W)continue;
            ++thin;
            gap+=t;
        }
        const bool backed=thin>=3 && thin*2>=seen && !front && g.vis>=8;
        if(!backed && g.alpha<.045f) { g.alpha=0; return; }
        if(front>=3 && front*4>=seen*3 && g.alpha<.35f) {
            g.alpha*=.82f;
        } else if(backed) {
            // Small optical thickness gain. Approximate the corresponding
            // DC compensation, without feeding display changes into Adam.
            const float t=gap/thin;
            const float boost=steady ? std::min(.23f,.105f+.4f*t) : std::min(.15f,.055f+.32f*t);
            g.alpha+=boost*g.alpha*(1.f-g.alpha);
            g.color=g.color*(1.f-.7f*boost*t);
        }
    }
};

struct ViewerTraining {
    IdleDepth layers;
    IdleLocal local;
    IdleCoverage cover;
    IdleProgress progress;
    bool adaptive=false;
    std::string scene;
    std::unique_ptr<IgsVkTrainer> gpu;
    struct Camera { V eye; };
    std::array<Camera,40> cameras;
    std::array<uint32_t,40> order{};
    std::mt19937 rng{9050};
    uint32_t base=0,done=0,limit=0;
    uint32_t endStep=80;
    float depth=0;
    double gpuMs=0;

    bool snapshot(uint32_t &count,std::string &error) {
        // The base clock has already passed the final split and reset. Apply
        // the terminal pruning, radius guard and EMA at each published level.
        IgsVkTrainer::Density cfg;
        cfg.capacity=limit;
        cfg.minRadius=.0007f*depth;
        cfg.warm=true;
        // Keep a narrow rescue band until the export visibility test.
        cfg.alphaCut=cover.enabled ? .04f : .045f;
        cfg.limitRadius=6;
        cfg.commitEma=true;
        IgsVkTrainer::DensityResult moved;
        if(!gpu->ApplyDensity(cfg,moved,error)) return false;
        gpuMs+=moved.gpuMs;
        // Keep the density/EMA trajectory identical to the three-snapshot
        // experiment, but avoid the transient quality dip on balanced models.
        if(base==600 && done<80) return true;
        std::vector<IgsGaussGpu> state;
        if(!gpu->ReadState(state,error,!cover.feedback || done==endStep)) return false;
        Trainer model;
        model.gs.resize(state.size());
        model.enableRotation();
        model.enableHigher(3);
        TrainFor(int(state.size()),[&](int i,int) {
            model.unpackGpu(i,state[i]);
            if(cover.enabled)cover.publish(model.gs[i]);
            for(uint32_t k=0;k<12;++k) {
                const auto v=gpu->ReadSH(i,k);
                model.extra[i].coeff[k]=V{v.x,v.y,v.z};
            }
        });
        if(done==80)local.publish(model,state,cover,done);
        if(cover.feedback && done<endStep) {
            local.pause(model,state,cover,done);
            // Let the next 80 pairs re-fit colours to the changed opacity.
            // Export-only omissions stay resident for the next density test.
            for(size_t i=0;i<state.size();++i) {
                const float a=model.gs[i].alpha;
                auto &g=state[i];
                if((g.flags[3]&IdleLocal::stopBit) || a<.04f || a==g.colorAlpha[3])continue;
                g.colorAlpha[3]=a;
                // Zero is also the sentinel for uninitialised axis averages.
                // Activating it without valid axes would collapse unseen points.
                if(g.corr[2]>0.f)g.corr[2]=a;
            }
            if(!gpu->RestoreGeometry(state,{})) {
                error="Cannot restore idle coverage"; return false;
            }
        }
        if(done>80)local.publish(model,state,cover,done);
        layers.publish(model,cover,depth);
        std::vector<GaussianSplat> splats;
        if(!PackStudioSplats(model,false,true,true,splats,nullptr) || splats.empty()) return false;
        ClampStudioAxes(splats,cameras);
        count=uint32_t(splats.size());
        const auto path=scene+"/refine"+std::to_string(done)+".ply";
        const auto tmp=path+".part";
        SceneMeta meta;
        if(WriteGaussianPly(tmp,splats,&meta.plyBytes,error) && model.writeHigher(tmp,count) &&
           std::rename(tmp.c_str(),path.c_str())==0) return true;
        std::remove(tmp.c_str());
        return false;
    }

    bool next(Job &j,std::string &error) {
        if(done>=endStep) { error="Idle training already complete"; return false; }
        const auto i=(done%20)*2;
        if(!i) {
            for(uint32_t k=0;k<40;++k) order[k]=k;
            std::shuffle(order.begin(),order.end(),rng);
        }
        IgsVkTrainer::StepDesc d;
        d.viewA=order[i];
        d.viewB=order[i+1];
        d.token=base+done+1;
        // Continue from the 0.45 terminal rate. A restart at 1.2 caused
        // visible regressions in the first two 004 face checkpoints.
        d.decay=.45f-.15f*float(done+1)/80;
        // Keep the first published 80 steps identical. Continue the same
        // Adam clock, halving the terminal rate over eight more sweeps.
        if(done>=80) d.decay=.30f-.15f*float(done+1-80)/160;
        if(adaptive && done>=80)d.rateOverride=progress.rates(d.viewA,d.viewB);
        // Keep weak, already fitted background support from crossing the
        // terminal cut on a few difficult training views (base rate 0.016).
        if(cover.steady)d.rateOverride|=5u<<9;
        IgsVkTrainer::Timings tm;
        uint32_t overflow=0,count=0;
        std::vector<double> mse;
        std::vector<IgsGaussGpu> unused;
        if(gpu->HigherTerms(d.token)!=12 ||
           !gpu->RunSegment({}, {d},depth,tm,overflow,mse,unused,error,true,true) || overflow) return false;
        if(adaptive)progress.observe(done,d.viewA,d.viewB,mse);
        if(local.rest && done>=20 && done<40) {
            local.observe(*gpu,d.viewA,false,done);
            local.observe(*gpu,d.viewB,true,done);
        }
        if(cover.enabled && done%80>=60) {
            cover.observe(*gpu,d.viewA,false);
            cover.observe(*gpu,d.viewB,true);
            auto gap=[&](uint32_t view) {
                return layers.needDark && !cover.measureGap && view<40 && view%5==2
                       ? &cover.samples[view/5].deficit : nullptr;
            };
            local.observe(*gpu,d.viewA,false,done,gap(d.viewA));
            local.observe(*gpu,d.viewB,true,done,gap(d.viewB));
        }
        ++done;
        gpuMs+=tm.gpuMs;
        if((done==20 || done==40 || done%80==0) && !snapshot(count,error)) return false;
        std::ostringstream result;
        result<<R"({"ok":true,"steps":)"<<done<<R"(,"points":)"<<count
              <<R"(,"gpuMs":)"<<gpuMs<<R"(,"a":)"<<d.viewA<<R"(,"b":)"<<d.viewB<<'}';
        j.result=result.str();
        return true;
    }
};
std::unique_ptr<ViewerTraining> viewerTraining;
