// The camera bank, pose solver, stereo seed pool and viewer retain the full
// sequence. Only the shuffled RGB-loss pairs are drawn from this subset.
static std::vector<int> TrainingViews(const std::vector<View>& views,bool thin) {
    const int n=int(views.size());
    std::vector<int> all(n);
    std::iota(all.begin(),all.end(),0);
    if(!thin || n<24)return all;
    // Least squares closest point to optical axes: sum(I - zz') (c - eye) = 0.
    double a[3][4]{};
    for(const auto& v:views) {
        const double z[]={v.z.x,v.z.y,v.z.z}, e[]={v.eye.x,v.eye.y,v.eye.z};
        const double d=v.z.dot(v.z);
        if(!(d>.99 && d<1.01))return all;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++) {
            double w=(i==j?1.:0.)-z[i]*z[j]/d;
            a[i][j]+=w;
            a[i][3]+=w*e[j];
        }
    }
    for(int i=0;i<3;i++) {
        int p=i;
        for(int j=i+1;j<3;j++)if(std::abs(a[j][i])>std::abs(a[p][i]))p=j;
        if(std::abs(a[p][i])<.001*n)return all;
        for(int j=i;j<4;j++)std::swap(a[p][j],a[i][j]);
        double pivot=a[i][i];
        for(int j=i;j<4;j++)a[i][j]/=pivot;
        for(int k=0;k<3;k++)if(k!=i) {
            double q=a[k][i];
            for(int j=i;j<4;j++)a[k][j]-=q*a[i][j];
        }
    }
    V center{float(a[0][3]),float(a[1][3]),float(a[2][3])};
    std::vector<V> orbit;
    for(const auto& v:views) {
        V delta=center-v.eye;
        float len=std::sqrt(delta.dot(delta));
        if(!(len>1e-5f && delta.dot(v.z)>.5f*len))return all;
        orbit.push_back(delta*(1.f/len));
    }
    auto cosine=[&](int i,int j){return orbit[i].dot(orbit[j]);};
    float widest=1.f;
    for(int i=1;i<n;i++)widest=std::min(widest,cosine(i-1,i));
    const float limit=std::cos(2.f*3.14159265f/180.f);
    std::vector<int> keep{0};
    for(int i=1;i<n;i++) {
        if(i+1<n && cosine(keep.back(),i)>limit)continue;
        if(i-1>keep.back() && cosine(keep.back(),i)<widest-1e-6f)keep.push_back(i-1);
        keep.push_back(i);
    }
    // A very narrow arc or nearly pure rotation is unsafe to thin.
    return int(keep.size())*4>=n*3?keep:all;
}

static std::string SampleReport(const std::vector<int>& ids) {
    std::ostringstream s;
    s<<",\"trainViews\":"<<ids.size()<<",\"trainIds\":[";
    for(size_t i=0;i<ids.size();i++)s<<(i?",":"")<<ids[i];
    return s.str()+"]";
}
