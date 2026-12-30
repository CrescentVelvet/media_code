#pragma once
// Runs after feature matching, before the InstantGS pose/image handoff.
// All scores below are measured on the current clip at the 704-pixel feature
// resolution. No external camera, test image or reference point cloud is used.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace loopgs::studio {
struct TrajectoryScore {
    double arMedian = -1.;
    double baMedian = -1.;
    int pairs = 0;
    int supported = 0;
    int goodPairs = 0;
    int matches = 0;
    bool usePrior = false;
    std::vector<std::array<float, 3>> points;
    std::vector<int> tracks;
};

inline double medianResidual(std::vector<double>& a) {
    if (a.empty()) return -1.;
    auto mid = a.begin() + a.size()/2;
    std::nth_element(a.begin(), mid, a.end());
    return *mid;
}

inline double reprojection(const fe::Mat3& R1, const fe::Vec3& t1, const fe::Mat3& K1,
                           const fe::Mat3& R2, const fe::Vec3& t2, const fe::Mat3& K2,
                           const fe::Pt2& u, const fe::Pt2& v, double base, fe::Vec3& p) {
    if (!(base > .001)) return 999.;
    p = fe::TriangulateTwoView(R1,t1,K1,u,R2,t2,K2,v);
    fe::Pt2 a{}, b{};
    const double z1 = fe::ProjectPoint(R1,t1,K1,p,a);
    const double z2 = fe::ProjectPoint(R2,t2,K2,p,b);
    if (!(z1>.06 && z2>.06 && std::max(z1,z2)<std::min(60., base*80.))) return 999.;
    const double e1 = std::hypot(a.x-u.x,a.y-u.y), e2 = std::hypot(b.x-v.x,b.y-v.y);
    return (std::isfinite(e1) && std::isfinite(e2)) ? std::max(e1,e2) : 999.;
}

inline TrajectoryScore compareTrajectory(
        const std::vector<arsfm::ArInputFrame>& frames,
        const std::vector<arsfm::ArMatchedPair>& pairs,
        const std::vector<std::vector<fe::Pt2>>& keypoints,
        const std::vector<uint8_t>& registered,
        const std::vector<fe::Mat3>& rotations, const std::vector<fe::Vec3>& offsets,
        const std::vector<fe::Mat3>& intrinsics) {
    TrajectoryScore r;
    const size_t n = frames.size();
    r.tracks.resize(n, 0);
    if (n < 10 || keypoints.size()!=n || registered.size()!=n ||
        rotations.size()!=n || offsets.size()!=n || intrinsics.size()!=n) return r;
    std::vector<double> rawCosts, baCosts;
    for (const auto& pair : pairs) {
        const size_t i=pair.i, j=pair.j;
        if (i>=n || j>=n || i==j || !frames[i].hasArPose || !frames[j].hasArPose) continue;
        const auto& a=frames[i];
        const auto& b=frames[j];
        const auto arBase = fe::Norm(a.R_ar_w2c.T().mul(a.t_ar_w2c) - b.R_ar_w2c.T().mul(b.t_ar_w2c));
        const bool hasBa = registered[i] && registered[j];
        const auto baBase = hasBa ? fe::Norm(rotations[i].T().mul(offsets[i]) -
                                               rotations[j].T().mul(offsets[j])) : 0.;
        const size_t count=std::min(pair.kpI.size(),pair.kpJ.size());
        std::vector<double> arErr, baErr;
        std::vector<std::array<float,3>> candidates;
        for (size_t m=0; m<count; m+=std::max<size_t>(1,(count+79)/80)) {
            size_t ia=pair.kpI[m], ib=pair.kpJ[m];
            if (ia>=keypoints[i].size() || ib>=keypoints[j].size()) continue;
            auto u=keypoints[i][ia], v=keypoints[j][ib];
            fe::Vec3 p{};
            const double ar=reprojection(a.R_ar_w2c,a.t_ar_w2c,a.K704,
                                         b.R_ar_w2c,b.t_ar_w2c,b.K704,u,v,arBase,p);
            if (ar<=1.5) candidates.push_back({float(p.x),float(p.y),float(p.z)});
            if (hasBa) {
                const double ba=reprojection(rotations[i],offsets[i],intrinsics[i],
                                             rotations[j],offsets[j],intrinsics[j],u,v,baBase,p);
                if (ba>=999. && ar>=999.) continue;
                baErr.push_back(ba);
            } else if (ar>=999.) continue;
            arErr.push_back(ar);
        }
        // Equal weight per pair prevents one highly textured object from
        // dominating the choice of poses for the whole recording.
        if (arErr.size()<5) continue;
        double ar=medianResidual(arErr);
        if (ar<=1. && candidates.size()>=5) {
            r.tracks[i]+=int(candidates.size());
            r.tracks[j]+=int(candidates.size());
            ++r.goodPairs;
            // Re-triangulate in the chosen frame, never combine AR cameras
            // with bundle-adjusted points in a different coordinate frame.
            const size_t take=std::min<size_t>(24,candidates.size());
            for (size_t k=0;k<take;++k) {
                r.points.push_back(candidates[k*candidates.size()/take]);
            }
        }
        r.matches+=int(arErr.size());
        ++r.pairs;
        if (baErr.size()>=5) {
            rawCosts.push_back(ar);
            baCosts.push_back(medianResidual(baErr));
        }
    }
    r.arMedian=medianResidual(rawCosts);
    r.baMedian=medianResidual(baCosts);
    r.supported=int(std::count_if(r.tracks.begin(),r.tracks.end(),[](int items){return items>=5;}));
    // If visual tracking refines a drifting trajectory, keep the BA solution.
    // Switch back only with global evidence, sufficient parallax and coverage.
    r.usePrior=r.supported>=10 && 5*r.supported>=4*int(n) && r.points.size()>=96 &&
               r.matches>=140 && r.goodPairs*5>=r.pairs*3 &&
               rawCosts.size()>=6 && r.arMedian>=0. && r.arMedian<=.85 &&
               r.arMedian<=r.baMedian+.18;
    return r;
}
}  // namespace loopgs::studio
