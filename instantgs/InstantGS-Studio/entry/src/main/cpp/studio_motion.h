#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace loopgs::studio {
// Pose validity and motion are computed over the frames *actually saved*.
// A missed camera acquisition or a pause in tracking must not be subtracted
// from the number of photos on disk a second time.
struct Motion {
    int valid = 0;
    float lateral = 0.f;
    float span = 0.f;
};

template<typename Frames>
Motion captureMotion(const Frames& frames, unsigned poseBit) {
    Motion result;
    std::vector<float> distances, lateral;
    const float* first = nullptr;
    for (const auto& f : frames) {
        if (!(f.flags & poseBit)) continue;
        const float* m = f.arC2wCv;
        if (!std::all_of(m,m+16,[](float v) { return std::isfinite(v); })) continue;
        if (!first) first = m;
        const float dx = m[3]-first[3], dy = m[7]-first[7], dz = m[11]-first[11];
        const float x = dx*first[0]+dy*first[4]+dz*first[8];
        const float y = dx*first[1]+dy*first[5]+dz*first[9];
        const float d = std::sqrt(dx*dx+dy*dy+dz*dz);
        const float side = std::hypot(x,y);
        if (!std::isfinite(d) || !std::isfinite(side)) continue;
        distances.push_back(d);
        lateral.push_back(side);
    }
    result.valid = static_cast<int>(distances.size());
    if (result.valid > 0) {
        // A single drifted AR frame should not clear the motion hint.
        const int i = 9 * (result.valid-1) / 10;
        std::nth_element(distances.begin(), distances.begin()+i, distances.end());
        std::nth_element(lateral.begin(), lateral.begin()+i, lateral.end());
        result.span = distances[i];
        result.lateral = lateral[i];
    }
    return result;
}
}  // namespace loopgs::studio
