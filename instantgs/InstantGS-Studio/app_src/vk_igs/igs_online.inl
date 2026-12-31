// Register the two pose solutions using shared camera identities. Geometry
// lives in the solver frame, so never infer scale from the depth histogram
// of a moving camera. Splat order and the higher-order SH planes stay fixed.
static bool RebaseLive(const Input& a,const Input& b,const std::vector<View>& old,
                       const std::vector<View>& now,IgsVkTrainer& gpu,std::ostringstream& report) {
    auto leaf=[](const std::string& path){return path.substr(path.find_last_of('/')+1);};
    if(a.rawPaths.size()!=old.size() || b.rawPaths.size()!=now.size())return false;
    struct Match {int src,dst;};
    std::vector<Match> matches;
    for(int i=0;i<int(old.size());++i)for(int j=0;j<int(now.size());++j)
        if(leaf(a.rawPaths[i])==leaf(b.rawPaths[j])) {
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
    if(!gpu.ReadState(states,err))return false;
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
    return gpu.RestoreGeometry(states);
}
