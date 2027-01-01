// Issued from the pose worker only. A capture directory is append-only and
// unique to the take. Never carry reconstructed poses, tracks or BA weights
// across prefixes. Only reuse observations from the *same* ordered frames.
struct IgsPosePrefix {
    std::string clip;
    float fov = 0;
    std::vector<ArFrameMetaRecord> meta;
    std::vector<FrameFeatures> features;
    std::unordered_map<uint64_t, StreamedArPairEntry> pairs;

    bool matches(const std::string& path, float degrees,
                 const std::vector<ArFrameMetaRecord>& current) const {
        return !meta.empty() && clip == path && degrees == fov &&
            features.size() == meta.size() && meta.size() < current.size() &&
            std::memcmp(meta.data(), current.data(), meta.size()*sizeof(meta[0])) == 0;
    }
    void remember(const std::vector<arsfm::ArMatchedPair>& raw) {
        for (const auto& m : raw) {
            if (m.i < 0 || m.i >= m.j || size_t(m.j) >= features.size() ||
                features[m.i].kpts1008.empty() || features[m.j].kpts1008.empty()) continue;
            auto& e = pairs[PackOverlapPairKey(m.i,m.j)];
            e.valid = true;
            e.srcI = m.i;
            e.srcJ = m.j;
            e.kpI = m.kpI;
            e.kpJ = m.kpJ;
            for (int r=0;r<3;++r) for (int c=0;c<3;++c) e.F[3*r+c] = m.F(r,c);
        }
    }
};

// One producer and one consuming call per prefix. Invalidation is a miss,
// including skipped prefixes, reordered frames or a different capture.
static std::mutex igsPrefixMutex;
static IgsPosePrefix igsLastPrefix;
