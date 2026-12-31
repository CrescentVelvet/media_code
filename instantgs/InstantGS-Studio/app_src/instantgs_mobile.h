#pragma once
#include "gs_ply.h"
#ifndef IGS_STANDALONE
#include <napi/native_api.h>
#endif
#include <array>

namespace loopgs::igs {
constexpr int Side = 336;
struct Input {
    std::string directory;
    std::vector<CameraPose> cameras;
    std::vector<std::vector<uint8_t>> rgb;
    // Keep source order even when registration rejects or permutes cameras.
    std::vector<std::string> rawPaths;
    std::vector<std::array<float, 3>> landmarks;
    // BA inlier landmark IDs per retained camera. Empty for AR-only inputs.
    std::vector<std::vector<int>> observed;
};
// Single-use handoff from the AR-SfM worker, keyed by capture directory.
void Publish(Input data);
void Cancel();
#ifndef IGS_STANDALONE
napi_value Start(napi_env env, napi_callback_info info);
napi_value WarmBalanced(napi_env env, napi_callback_info info);
napi_value ForgetPreview(napi_env env, napi_callback_info info);
#endif
}
