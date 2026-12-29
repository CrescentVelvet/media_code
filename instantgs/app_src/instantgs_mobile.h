#pragma once
#include "gs_ply.h"
#include <napi/native_api.h>
#include <array>

namespace loopgs::igs {
constexpr int Side = 336;
struct Input {
    std::string directory;
    std::vector<CameraPose> cameras;
    std::vector<std::vector<uint8_t>> rgb;
    std::vector<std::array<float, 3>> landmarks;
};
// Single-use handoff from the AR-SfM worker, keyed by capture directory.
void Publish(Input data);
void Cancel();
napi_value Start(napi_env env, napi_callback_info info);
}