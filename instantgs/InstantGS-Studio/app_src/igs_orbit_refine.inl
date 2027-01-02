// Included in RefineArWithPriors after the first solution failed validation.
// Retain a raw-AR fallback unless the full set is supported in one component.
if (orbitRetry && nc == 40 && N == nc && !focalCfg && fixedSnap.valid &&
    fixedSnap.medErr < 2. && fixedSnap.maxRot < 8. && fixedSnap.maxMotion < .18 &&
    fixedSnap.scaleRatio > .85 && fixedSnap.scaleRatio < 1.15 &&
    fixedSnap.inliers * 5 < 4 * int(obs.size())) {
    const double retryStart = MonoNowMs();
    auto solveOrbit = [&]() {
        // Detect a returning trajectory by camera centres, not the yaw range:
        // a downward-looking camera can sweep a loop with little rotation.
        double length = 0;
        for (int i = 1; i < nc; ++i)
            length += fe::Norm(arPriorsOrig[i].C - arPriorsOrig[i-1].C);
        if (length < 3.*baseline || fe::Norm(arPriorsOrig.front().C-arPriorsOrig.back().C) > baseline)
            return false;

        const auto& refined = arPriorsOrig;
        auto initR=Rs;
        auto initT=ts;
        for (int i=0; i<nc; ++i) {
            initR[i]=refined[i].R;
            initT[i]=initR[i].mul(refined[i].C)*(-1.);
        }
        // Build a fresh, disjoint two-view set from verified correspondences.
        // Prefer short arcs, avoid recycling a feature across competing depths.
        std::vector<std::vector<uint8_t>> used(nc);
        for (int i = 0; i < nc; ++i) used[i].resize(kpts[frames[i]].size());
        // Keep the verified observation graph. A nearly stationary frame
        // can observe an existing landmark without triangulating it alone.
        using Link = std::pair<int,int>;
        std::vector<std::vector<std::vector<Link>>> links(nc);
        for(int i=0; i<nc; ++i) links[i].resize(used[i].size());
        for (const auto& p : pairs) {
            if (unsigned(p.i)>=unsigned(N) || unsigned(p.j)>=unsigned(N) || p.i==p.j ||
                p.kpI.size()!=p.kpJ.size()) continue;
            for (size_t j=0; j<p.kpI.size(); ++j) {
                const int a=p.kpI[j], b=p.kpJ[j];
                if (size_t(a)>=links[p.i].size() || size_t(b)>=links[p.j].size()) continue;
                links[p.i][a].emplace_back(p.j,b);
                links[p.j][b].emplace_back(p.i,a);
            }
        }
        std::vector<Vec3> xyz;
        std::vector<WeightedBAObservation> clean;
        std::vector<uint8_t> isPair;
        std::vector<int> counts(nc);
        auto add = [&](ArFeatureTrack tr, double gate) {
            Vec3 X;
            if (!IntersectArRays(tr,camera,refined,KsOrig,kpts,X)) return false;
            if (tr.obs.size()==2) {
                // A third independent camera can make a short baseline useful.
                // Never add an unmatched feature, even if it projects nearby.
                bool seen[40]{};
                for(const auto& [f,k]:tr.obs) seen[f]=true;
                for (int v=0; v<2; ++v) {
                    auto [f,k]=tr.obs[v];
                    for (const auto& [u,j] : links[f][k]) {
                        if (seen[u] || used[u][j] || tr.obs.size()>=kMaxTrack) continue;
                        Pt2 p;
                        auto uv=kpts[u][j];
                        if (fe::ProjectPoint(initR[u],initT[u],KsOrig[u],X,p)>.04*baseline &&
                            std::hypot(uv.x-p.x,uv.y-p.y)<2.0) {
                            tr.obs.emplace_back(u,j);
                            seen[u]=true;
                        }
                    }
                }
                if (tr.obs.size()>2 && !IntersectArRays(tr,camera,refined,KsOrig,kpts,X)) return false;
            }
            Vec3 first{};
            bool parallax = false;
            for (const auto& [f,k] : tr.obs) {
                const int i = camera[f];
                if (used[i][k]) return false;
                const auto uv = kpts[f][k];
                Pt2 pred;
                const double z = fe::ProjectPoint(initR[i],initT[i],KsOrig[i],X,pred);
                if (!(z > .04*baseline && z < 120.*baseline &&
                      std::hypot(uv.x-pred.x,uv.y-pred.y) <= gate)) return false;
                Vec3 ray = X-refined[i].C;
                if (f == tr.obs.front().first) first = ray;
                else if (fe::NormSq(fe::Cross(first,ray)) >
                         (tr.obs.size()==2 ? kTwoViewSinSq3Deg : .0003046)*fe::NormSq(first)*fe::NormSq(ray))
                    parallax = true;
            }
            if (!parallax) return false;
            const bool two = tr.obs.size()==2;
            for (const auto& [f,k] : tr.obs) {
                int i = camera[f];
                const auto uv = kpts[f][k];
                clean.push_back({i,int(xyz.size()),uv.x,uv.y,two?.5f:1.f});
                used[i][k] = 1;
                ++counts[i];
            }
            xyz.push_back(X);
            isPair.push_back(two);
            return true;
        };
        // Long tracks crossing the seam can contain one incompatible match.
        // Pick the pair whose triangulation agrees with the most other views,
        // then refit all those rays together. Count a feature at most once.
        for (const auto& tr : tracks3) {
            if (tr.obs.size() <= kMaxTrack && add(tr,2.4)) continue;
            ArFeatureTrack best;
            const int size=int(tr.obs.size());
            for (int a=0; a<size; ++a) {
                for (int b=a+1; b<size; ++b) {
                    ArFeatureTrack seed;
                    seed.obs={tr.obs[a],tr.obs[b]};
                    Vec3 X;
                    if (!IntersectArRays(seed,camera,refined,KsOrig,kpts,X)) continue;
                    ArFeatureTrack part;
                    for (const auto& [f,k] : tr.obs) {
                        if (used[f][k]) continue;
                        Pt2 p;
                        const auto uv=kpts[f][k];
                        if (fe::ProjectPoint(initR[f],initT[f],KsOrig[f],X,p)>.04*baseline &&
                            std::hypot(p.x-uv.x,p.y-uv.y)<=2.4) part.obs.emplace_back(f,k);
                        if (part.obs.size()==kMaxTrack) break;
                    }
                    if (part.obs.size()>best.obs.size()) best=std::move(part);
                }
            }
            if (best.obs.size()>=3) add(best,2.4);
        }
        // End cameras have only one side of the temporal neighbourhood.
        // Give both ends access to matches before interior pairs consume them.
        for (int pass = 0; pass < 3; ++pass) {
            for (const auto& p : pairs) {
                if (unsigned(p.i)>=unsigned(N) || unsigned(p.j)>=unsigned(N) || p.i==p.j ||
                    p.kpI.size()!=p.kpJ.size()) continue;
                const bool edge=p.i==0 || p.j==0 || p.i==nc-1 || p.j==nc-1;
                if ((edge ? 0 : std::abs(p.j-p.i)<=3 ? 1 : 2) != pass) continue;
                int taken = 0;
                for (size_t j=0; j<p.kpI.size() && taken<64; ++j) {
                    const int a=p.kpI[j], b=p.kpJ[j];
                    if (size_t(a)>=used[p.i].size() || size_t(b)>=used[p.j].size() ||
                        used[p.i][a] || used[p.j][b]) continue;
                    ArFeatureTrack pair;
                    pair.obs={{p.i,a},{p.j,b}};
                    if (add(pair,2.4)) ++taken;
                }
            }
        }
        if (medianIntCopy(counts)<minMedianSupport || clean.size()<obs.size()/2) return false;
        // The first fit already tested the readout-time model. Use the
        // pinhole model consumed by the trainer for this independent fit.
        // Two-view landmarks have a scale ambiguity. Anchor all centres to
        // the capture coordinate frame, including across the closing seam.
        auto anchors = arPriorsOrig;
        for (auto& p : anchors) {
            p.weightC = 90000. / (baseline * baseline);
            p.weightR = 300000.;
        }
        auto R2=initR;
        auto t2=initT;
        if (!RunArPriorBundleAdjustmentSchur(nc,int(xyz.size()),R2,t2,KsOrig,xyz,clean,
                                            anchors,relEdges,anisoCfg,1.5,8,2,6)) return false;
        obs.swap(clean);
        const auto check=evalBaSnap(R2,t2,xyz,KsOrig);
        if (!check.valid || check.maxRot>5. || check.maxMotion>.1 || check.medErr>1. ||
            check.scaleRatio<.95 || check.scaleRatio>1.05) return false;
        ptIsTwoView.swap(isPair);
        usedTwoViewRescue=true;
        retrying=true;
        if (!validateAndPublish(R2,t2,xyz,KsOrig,0.,false,"orbit_retry")) return false;
        out.stats.rollingShutterActive=false;
        return true;
    };
    const bool recovered=solveOrbit();
    out.stats.baMs+=MonoNowMs()-retryStart;
    return recovered;
}
