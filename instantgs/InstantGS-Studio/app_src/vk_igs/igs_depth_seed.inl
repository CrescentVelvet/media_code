// Research-only bridge. The app never runs the PC network. Accept an external
// point set only when it matches the camera order, calibration and source RGB.
static bool LoadPcSeeds(const std::string& path,const Input& input,const std::vector<View>& views,
                        std::vector<Gaussian>& seeds) {
    std::unique_ptr<FILE,decltype(&std::fclose)> f(std::fopen(path.c_str(),"rb"),&std::fclose);
    if(!f || views.size()!=40 || input.rgb.size()!=40)return false;
    auto read=[&](void* data,size_t n){return std::fread(data,1,n,f.get())==n;};
    char magic[8]; uint32_t n=0,count=0;
    if(!read(magic,8) || std::memcmp(magic,"IGSDP201",8) ||
       !read(&n,4) || !read(&count,4) || n!=40 || count!=44000)return false;
    auto same=[&](const float* expected,int size) {
        float v[16];
        if(!read(v,size*4))return false;
        for(int i=0;i<size;i++)if(!(std::abs(v[i]-expected[i])<=1.e-6f))return false;
        return true;
    };
    for(const auto& c:input.cameras)if(!same(c.c2w,16) || !same(c.K,9))return false;
    for(const auto& rgb:input.rgb) {
        std::array<uint8_t,(3*W*W+210)/211> key;
        if(rgb.size()!=3*W*W || !read(key.data(),key.size()))return false;
        for(size_t j=0;j<key.size();j++)if(key[j]!=rgb[j*211])return false;
    }
    std::vector<std::array<float,8>> rows(count);
    if(!read(rows.data(),rows.size()*sizeof(rows[0])) || std::fgetc(f.get())!=EOF ||
       std::ferror(f.get()))return false;
    seeds.reserve(count);
    for(const auto& r:rows) {
        for(float x:r)if(!std::isfinite(x))return false;
        if(r[3]<0 || r[3]>=n || r[4]<0 || r[4]>=W || r[5]<0 || r[5]>=W ||
           r[6]<0 || r[6]>1 || r[7]<0 || r[7]>1)return false;
        const int id=int(r[3]), x=int(r[4]), y=int(r[5]);
        if(r[3]!=id || r[4]!=x || r[5]!=y)return false;
        const auto& view=views[id];
        V p{r[0],r[1],r[2]}, q=view.camera(p);
        if(!(q.z>.01f && q.z<1000.f &&
             std::abs(view.fx*q.x/q.z+view.cx-x-.5f)<.1f &&
             std::abs(view.fy*q.y/q.z+view.cy-y-.5f)<.1f))return false;
        Gaussian g{p,view.hi[y*W+x],q.z*3.5f/view.fx,.22f+.33f*r[6]};
        g.slot=id;
        seeds.push_back(g);
    }
    return true;
}
