// Called by the pose worker, never by the camera callback. The saver appends
// the record only after closing its RGB file. Snapshot a completed prefix.
bool SnapshotRollingClip(const std::string& path, int count) {
    if(count!=10 && count!=12 && count!=16 && count!=24 && count!=32 && count!=36)return false;
    std::vector<ArFrameMetaRecord> frames;
    std::string clip;
    {
        std::lock_guard<std::mutex> lock(g_arCap.mu);
        clip=g_arCap.workDir;
        if(!g_arCap.recording || clip.empty() || path!=clip+"/rolling" ||
           g_arCap.records.size()<size_t(count))return false;
        frames=g_arCap.records;
    }
    std::sort(frames.begin(),frames.end(),[](auto& a,auto& b){return a.frameIdx<b.frameIdx;});
    frames.resize(count);
    EnsureDirRecursiveCommon(path+"/raw");
    for(int i=0;i<count;++i) {
        if(frames[i].frameIdx!=i)return false;
        char leaf[32];
        std::snprintf(leaf,sizeof(leaf),"/raw/raw_%04d.rgb",i);
        const auto src=clip+leaf,dst=path+leaf;
        if(::access(dst.c_str(),F_OK)==0)continue;
        if(::link(src.c_str(),dst.c_str())!=0) {
            // Some filesystems disallow hard links. Publish after a full copy.
            std::ifstream in(src,std::ios::binary);
            std::ofstream out(dst+".part",std::ios::binary);
            if(!in || !out)return false;
            out<<in.rdbuf();
            if(out.tellp()!=std::streampos(16+1008*1008*3))return false;
            out.close();
            if(!out || std::rename((dst+".part").c_str(),dst.c_str())!=0)return false;
        }
    }
    return WriteArFramesMeta(path+"/ar_frames_meta.bin",frames);
}
