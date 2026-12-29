#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "spirv_igs_train.h"

namespace loopgs::igs {

inline constexpr uint32_t kTrainMaxGauss = 120000u;
inline constexpr uint32_t kTrainMaxTiles = 1764u;
inline constexpr uint32_t kTrainMaxEntries = 1000000u;
inline constexpr uint32_t kTrainSlotsPerGauss = 25u;
inline constexpr uint32_t kTrainMaxViews = 32u;
inline constexpr uint32_t kTrainMaxN = 336u * 336u;
inline constexpr uint32_t kTrainLowN = 168u * 168u;
inline constexpr uint32_t kTrainMaxCalls = 4096u;
inline constexpr uint32_t kTrainTile = 8u;

struct alignas(16) IgsGaussGpu {
    float pSigma[4];
    float colorAlpha[4];
    float sh[3][4];
    float stats0[4];
    float intervalGrad[4];
    uint32_t flags[4];
    float m[18];
    float v[18];
    float corr[4];
};
static_assert(sizeof(IgsGaussGpu) == 288, "IgsGaussGpu layout");

struct alignas(16) IgsTrainProjGpu {
    float uvIa[4];
    float rgbWide[4];
    int32_t bbox[4];
    float geo[4];
    float basis[4];
};
static_assert(sizeof(IgsTrainProjGpu) == 80, "IgsTrainProjGpu layout");

struct alignas(16) IgsTrainViewGpu {
    float right[4];
    float down[4];
    float zdir[4];
    float eye[4];
    float intr[4];
};
static_assert(sizeof(IgsTrainViewGpu) == 80, "IgsTrainViewGpu layout");

struct alignas(16) IgsPParamGpu {
    float dp[4];
    float dcolor[4];
    float dsh[3][4];
    float gradDir[4];
    float misc[4];
    uint32_t flags[4];
};
static_assert(sizeof(IgsPParamGpu) == 128, "IgsPParamGpu layout");

struct alignas(16) IgsFloat4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};
static_assert(sizeof(IgsFloat4) == 16, "IgsFloat4 layout");

class IgsVkTrainer {
public:
    struct StepDesc {
        uint32_t viewA = 0;
        uint32_t viewB = 0;
        uint32_t token = 1;
        bool high = true;
        float decay = 1.0f;
    };
    struct Timings {
        double uploadMs = 0.0;
        double recordMs = 0.0;
        double gpuMs = 0.0;
        double readbackMs = 0.0;
    };
    struct ForwardStats {
        uint32_t tiles = 0;
        uint32_t entries = 0;
        uint32_t maxTileCount = 0;
        uint32_t overflow = 0;
        Timings timings;
    };

    IgsVkTrainer() = default;
    ~IgsVkTrainer() { Shutdown(); }
    IgsVkTrainer(const IgsVkTrainer&) = delete;
    IgsVkTrainer& operator=(const IgsVkTrainer&) = delete;

    bool IsReady() const { return ready_; }
    const std::string& DeviceName() const { return device_name_; }
    uint32_t SubgroupSize() const { return subgroup_size_; }
    uint32_t SegmentCount() const { return segments_; }
    double DebugFinalX() const { return dbg_final_x_; }
    double DebugMsePixel() const { return dbg_mse_pixel_; }
    double DebugLossX() const { return dbg_loss_x_; }
    double DebugViewMse() const { return dbg_view_mse_; }
    double DebugTargetX() const { return dbg_target_x_; }
    double DebugTileGrad0() const { return dbg_tilegrad0_; }
    void SetProfile(bool on) { profile_ = on; }
    const std::vector<double>& ProfileMs() const { return profile_ms_; }
    bool TimestampSupported() const { return timestamp_valid_bits_ != 0u && query_pool_ != VK_NULL_HANDLE; }
    const IgsFloat4* WorkData() const { return static_cast<const IgsFloat4*>(bufs_[B_WORK].mapped); }
    const IgsPParamGpu* PParamData() const { return static_cast<const IgsPParamGpu*>(bufs_[B_PPARAM].mapped); }

    bool Init(std::string& err) {
        if (ready_) return true;
        Shutdown();
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "IgsVkTrainer";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
            err = "vkCreateInstance failed";
            return false;
        }
        uint32_t ndev = 0;
        if (vkEnumeratePhysicalDevices(instance_, &ndev, nullptr) != VK_SUCCESS || ndev == 0) {
            err = "no Vulkan physical device";
            Shutdown();
            return false;
        }
        std::vector<VkPhysicalDevice> devs(ndev);
        vkEnumeratePhysicalDevices(instance_, &ndev, devs.data());
        phys_dev_ = devs[0];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys_dev_, &props);
        device_name_ = props.deviceName;
        non_coherent_atom_ = std::max<VkDeviceSize>(1u, props.limits.nonCoherentAtomSize);
        timestamp_period_ = props.limits.timestampPeriod;
        if (props.limits.maxPerStageDescriptorStorageBuffers < 11u) {
            err = "device needs >=11 compute storage buffers";
            Shutdown();
            return false;
        }

        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(phys_dev_, &p2);
        subgroup_size_ = sg.subgroupSize;
        if (subgroup_size_ != 32u ||
            (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0u) {
            err = "subgroup shuffle 32 required (got size " + std::to_string(subgroup_size_) + ")";
            Shutdown();
            return false;
        }

        uint32_t qf_cnt = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_cnt, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_cnt);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_cnt, qfs.data());
        bool found_q = false;
        for (uint32_t i = 0; i < qf_cnt; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                queue_family_ = i;
                found_q = true;
                break;
            }
        }
        timestamp_valid_bits_ = qfs[queue_family_].timestampValidBits;
        if (!found_q) {
            err = "no compute queue family";
            Shutdown();
            return false;
        }

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family_;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (vkCreateDevice(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) {
            err = "vkCreateDevice failed";
            Shutdown();
            return false;
        }
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
        vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);

        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family_;
        if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
            err = "vkCreateCommandPool failed";
            Shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &cbai, &cmd_) != VK_SUCCESS) {
            err = "vkAllocateCommandBuffers failed";
            Shutdown();
            return false;
        }
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) {
            err = "vkCreateFence failed";
            Shutdown();
            return false;
        }
        if (timestamp_valid_bits_ != 0u) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = 64u;
            if (vkCreateQueryPool(device_, &qpci, nullptr, &query_pool_) != VK_SUCCESS) {
                timestamp_valid_bits_ = 0u;
                query_pool_ = VK_NULL_HANDLE;
            }
        }
        if (!CreatePipelines(err) || !AllocateBuffers(err)) {
            Shutdown();
            return false;
        }
        UpdateDescriptors();
        ready_ = true;
        return true;
    }

    void Shutdown() {
        if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
        for (Buf& b : bufs_) DestroyBuffer(b);
        if (device_ != VK_NULL_HANDLE) {
            for (VkPipeline& p : pipes_) {
                if (p != VK_NULL_HANDLE) { vkDestroyPipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
            }
            if (pl_ != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, pl_, nullptr); pl_ = VK_NULL_HANDLE; }
            if (dsl_ != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device_, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
            if (desc_pool_ != VK_NULL_HANDLE) { vkDestroyDescriptorPool(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
            if (query_pool_ != VK_NULL_HANDLE) { vkDestroyQueryPool(device_, query_pool_, nullptr); query_pool_ = VK_NULL_HANDLE; }
            if (fence_ != VK_NULL_HANDLE) { vkDestroyFence(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
            if (cmd_pool_ != VK_NULL_HANDLE) { vkDestroyCommandPool(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }
        cmd_ = VK_NULL_HANDLE;
        desc_set_ = VK_NULL_HANDLE;
        queue_ = VK_NULL_HANDLE;
        phys_dev_ = VK_NULL_HANDLE;
        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }
        ready_ = false;
        n_views_ = 0;
        segments_ = 0;
    }

    bool UploadScene(const std::vector<IgsTrainViewGpu>& views,
                     const std::vector<IgsFloat4>& hi_targets,
                     const std::vector<IgsFloat4>& lo_targets,
                     std::string& err) {
        if (!ready_) { err = "not initialized"; return false; }
        const size_t n = views.size();
        if (n == 0 || n > kTrainMaxViews) { err = "views count out of range"; return false; }
        if (hi_targets.size() != n * size_t(kTrainMaxN) ||
            lo_targets.size() != n * size_t(kTrainLowN)) {
            err = "target buffer size mismatch";
            return false;
        }
        std::memcpy(bufs_[B_VIEW].mapped, views.data(), views.size() * sizeof(IgsTrainViewGpu));
        auto* dst = static_cast<IgsFloat4*>(bufs_[B_TARGET].mapped);
        std::memcpy(dst, hi_targets.data(), hi_targets.size() * sizeof(IgsFloat4));
        std::memcpy(dst + n * size_t(kTrainMaxN), lo_targets.data(), lo_targets.size() * sizeof(IgsFloat4));
        if (!FlushWhole(bufs_[B_VIEW]) || !FlushWhole(bufs_[B_TARGET])) {
            err = "scene input flush failed";
            return false;
        }
        n_views_ = static_cast<uint32_t>(n);
        return true;
    }

    bool RunSegment(const std::vector<IgsGaussGpu>& gauss,
                    const std::vector<StepDesc>& steps,
                    float depth_unit,
                    Timings& timings,
                    uint32_t& overflow,
                    std::vector<double>& out_view_mse,
                    std::vector<IgsGaussGpu>& out_gauss,
                    std::string& err) {
        if (!ready_) { err = "not initialized"; return false; }
        if (steps.empty()) { err = "empty segment"; return false; }
        if (gauss.size() > kTrainMaxGauss) { err = "too many gaussians"; return false; }
        const uint32_t n_gauss = static_cast<uint32_t>(gauss.size());
        const uint32_t groups_g = (n_gauss + 63u) / 64u;

        const double t0 = NowMs();
        if (!gauss.empty()) std::memcpy(bufs_[B_GAUSS].mapped, gauss.data(), gauss.size() * sizeof(IgsGaussGpu));
        auto* meta = static_cast<uint32_t*>(bufs_[B_TILE_META].mapped);
        meta[kMetaOverflow] = 0u;
        if (!FlushWhole(bufs_[B_GAUSS]) || !FlushWhole(bufs_[B_TILE_META])) {
            err = "segment upload flush failed";
            return false;
        }
        const double t1 = NowMs();

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) {
            err = "vkBeginCommandBuffer failed";
            return false;
        }
        profile_ms_.clear();
        profile_count_ = 0u;
        if (profile_ && query_pool_ != VK_NULL_HANDLE && timestamp_valid_bits_ != 0u) {
            vkCmdResetQueryPool(cmd_, query_pool_, 0u, 64u);
        }
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &desc_set_, 0, nullptr);
        const double tr0 = NowMs();

        uint32_t call_index = 0u;
        for (const StepDesc& step : steps) {
            const uint32_t vids[2] = { step.viewA, step.viewB };
            for (int vi = 0; vi < 2; ++vi) {
                const uint32_t vid = vids[vi];
                if (vid >= n_views_) { err = "view index out of range"; vkEndCommandBuffer(cmd_); return false; }
                const uint32_t width = step.high ? 336u : 168u;
                const float f = step.high ? 1.0f : 0.5f;
                const uint32_t tiles_x = width / kTrainTile;
                const uint32_t tiles_y = tiles_x;
                const uint32_t num_tiles = tiles_x * tiles_y;
                const uint32_t n_pix = width * width;
                const uint32_t groups_p = (n_pix + 63u) / 64u;
                const uint32_t target_base = step.high
                    ? vid * kTrainMaxN
                    : n_views_ * kTrainMaxN + vid * kTrainLowN;

                Push pc{};
                pc.u0 = num_tiles; Dispatch(P_CLEAR, 1u, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = vid; pc.u2 = width; pc.f0 = f; pc.f1 = depth_unit;
                Dispatch(P_PROJECT, groups_g, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_y;
                Dispatch(P_BIN_COUNT, groups_g, 1u, 1u, pc);
                pc = Push{}; pc.u0 = num_tiles; Dispatch(P_PREFIX, 1u, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_y; pc.f0 = depth_unit;
                Dispatch(P_BIN_FILL, groups_g, 1u, 1u, pc);
                pc = Push{}; pc.u0 = num_tiles; Dispatch(P_SORT, num_tiles, 1u, 1u, pc);
                pc = Push{}; pc.u0 = width; pc.u1 = width; pc.u2 = tiles_x; pc.u3 = tiles_y;
                Dispatch(P_FORWARD, tiles_x, tiles_y, 1u, pc);
                pc = Push{}; pc.u0 = width; pc.u1 = target_base;
                Dispatch(P_LOSS_BASE, groups_p, 1u, 1u, pc);
                Dispatch(P_LOSS_SSIM1, groups_p, 1u, 1u, pc);
                Dispatch(P_LOSS_SSIM2, groups_p, 1u, 1u, pc);
                pc = Push{}; pc.u0 = width; pc.u1 = call_index;
                Dispatch(P_REDUCE_MSE, 1u, 1u, 1u, pc);
                pc = Push{}; pc.u0 = width; pc.u1 = width; pc.u2 = tiles_x; pc.u3 = tiles_y;
                Dispatch(P_BACKWARD, num_tiles, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = vid; pc.u2 = width; pc.u3 = step.token;
                pc.f0 = f; pc.f1 = depth_unit;
                Dispatch(P_REDUCE_PARAMS, groups_g, 1u, 1u, pc);
                ++call_index;
            }
            Push pc{};
            pc.u0 = n_gauss; pc.u1 = step.token; pc.u2 = 2u; pc.f0 = step.decay; pc.f1 = depth_unit;
            Dispatch(P_ADAM, groups_g, 1u, 1u, pc);
        }
        HostReadBarrier(cmd_);
        const double tr1 = NowMs();
        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
            err = "vkEndCommandBuffer failed";
            return false;
        }

        vkResetFences(device_, 1, &fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        const double tg0 = NowMs();
        if (vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) {
            err = "vkQueueSubmit failed";
            return false;
        }
        VkResult vr = vkWaitForFences(device_, 1, &fence_, VK_TRUE, 60ULL * 1000000000ULL);
        if (vr != VK_SUCCESS) {
            err = "vkWaitForFences failed/timeout (" + std::to_string(static_cast<int>(vr)) + ")";
            return false;
        }
        const double tg1 = NowMs();
        if (profile_ && query_pool_ != VK_NULL_HANDLE && timestamp_valid_bits_ != 0u && profile_count_ >= 2u) {
            std::vector<uint64_t> ts(profile_count_, 0u);
            VkResult qr = vkGetQueryPoolResults(device_, query_pool_, 0u, profile_count_,
                ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (qr == VK_SUCCESS) {
                const size_t pairs = ts.size() / 2u;
                profile_ms_.resize(pairs);
                for (size_t pi = 0; pi < pairs; ++pi) {
                    const uint64_t dt = ts[2u * pi + 1u] >= ts[2u * pi]
                        ? ts[2u * pi + 1u] - ts[2u * pi] : 0u;
                    profile_ms_[pi] = double(dt) * double(timestamp_period_) / 1e6;
                }
            }
        }

        if (!InvalidateWhole(bufs_[B_WORK]) || !InvalidateWhole(bufs_[B_GAUSS]) || !InvalidateWhole(bufs_[B_TILE_META]) || !InvalidateWhole(bufs_[B_TILE_GRAD]) || !InvalidateWhole(bufs_[B_PPARAM])) {
            err = "segment readback invalidate failed";
            return false;
        }
        overflow = meta[kMetaOverflow];
        const auto* work = static_cast<const IgsFloat4*>(bufs_[B_WORK].mapped);
        dbg_final_x_ = double(work[0].x);
        dbg_loss_x_ = double(work[size_t(kTrainMaxN)].x);
        dbg_mse_pixel_ = double(work[size_t(7u * kTrainMaxN)].x);
        dbg_view_mse_ = double(work[size_t(kWorkViewMseOffset)].x);
        const auto* tg = static_cast<const float*>(bufs_[B_TILE_GRAD].mapped);
        dbg_tilegrad0_ = double(tg[0]);
        const auto* tgt = static_cast<const IgsFloat4*>(bufs_[B_TARGET].mapped);
        dbg_target_x_ = double(tgt[0].x);
        const size_t mse_base = size_t(kWorkViewMseOffset);
        out_view_mse.resize(size_t(call_index));
        for (uint32_t i = 0; i < call_index; ++i) out_view_mse[i] = double(work[mse_base + i].x);
        if (overflow == 0u) {
            out_gauss.resize(gauss.size());
            if (!gauss.empty()) std::memcpy(out_gauss.data(), bufs_[B_GAUSS].mapped, gauss.size() * sizeof(IgsGaussGpu));
        } else {
            out_gauss.clear();
        }
        const double tr2 = NowMs();
        timings.uploadMs = t1 - t0;
        timings.recordMs = tr1 - tr0;
        timings.gpuMs = tg1 - tg0;
        timings.readbackMs = tr2 - tg1;
        ++segments_;
        if (overflow != 0u) {
            err = "GPU binning overflow " + std::to_string(overflow);
            return false;
        }
        return true;
    }

    bool RunForward(const std::vector<IgsGaussGpu>& gauss,
                    uint32_t view_index, bool high, float depth_unit,
                    std::vector<float>& out_rgba,
                    ForwardStats& stats,
                    std::string& err) {
        if (!ready_) { err = "not initialized"; return false; }
        if (view_index >= n_views_) { err = "view index out of range"; return false; }
        const uint32_t n_gauss = static_cast<uint32_t>(gauss.size());
        if (n_gauss > kTrainMaxGauss) { err = "too many gaussians"; return false; }
        const uint32_t groups_g = (n_gauss + 63u) / 64u;
        const uint32_t width = high ? 336u : 168u;
        const float f = high ? 1.0f : 0.5f;
        const uint32_t tiles_x = width / kTrainTile;
        const uint32_t num_tiles = tiles_x * tiles_x;

        const double t0 = NowMs();
        if (!gauss.empty()) std::memcpy(bufs_[B_GAUSS].mapped, gauss.data(), gauss.size() * sizeof(IgsGaussGpu));
        auto* meta = static_cast<uint32_t*>(bufs_[B_TILE_META].mapped);
        meta[kMetaOverflow] = 0u;
        if (!FlushWhole(bufs_[B_GAUSS]) || !FlushWhole(bufs_[B_TILE_META])) {
            err = "forward upload flush failed";
            return false;
        }
        const double t1 = NowMs();

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) { err = "vkBeginCommandBuffer failed"; return false; }
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &desc_set_, 0, nullptr);
        const double tr0 = NowMs();
        Push pc{};
        pc.u0 = num_tiles; Dispatch(P_CLEAR, 1u, 1u, 1u, pc);
        pc = Push{}; pc.u0 = n_gauss; pc.u1 = view_index; pc.u2 = width; pc.f0 = f; pc.f1 = depth_unit;
        Dispatch(P_PROJECT, groups_g, 1u, 1u, pc);
        pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_x;
        Dispatch(P_BIN_COUNT, groups_g, 1u, 1u, pc);
        pc = Push{}; pc.u0 = num_tiles; Dispatch(P_PREFIX, 1u, 1u, 1u, pc);
        pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_x; pc.f0 = depth_unit;
        Dispatch(P_BIN_FILL, groups_g, 1u, 1u, pc);
        pc = Push{}; pc.u0 = num_tiles; Dispatch(P_SORT, num_tiles, 1u, 1u, pc);
        pc = Push{}; pc.u0 = width; pc.u1 = width; pc.u2 = tiles_x; pc.u3 = tiles_x;
        Dispatch(P_FORWARD, tiles_x, tiles_x, 1u, pc);
        HostReadBarrier(cmd_);
        const double tr1 = NowMs();
        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) { err = "vkEndCommandBuffer failed"; return false; }

        vkResetFences(device_, 1, &fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        const double tg0 = NowMs();
        if (vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) { err = "vkQueueSubmit failed"; return false; }
        VkResult vr = vkWaitForFences(device_, 1, &fence_, VK_TRUE, 60ULL * 1000000000ULL);
        if (vr != VK_SUCCESS) { err = "vkWaitForFences failed/timeout"; return false; }
        const double tg1 = NowMs();
        if (!InvalidateWhole(bufs_[B_WORK]) || !InvalidateWhole(bufs_[B_TILE_META])) {
            err = "forward readback invalidate failed";
            return false;
        }
        stats.overflow = meta[kMetaOverflow];
        stats.tiles = num_tiles;
        stats.entries = meta[kMetaTotal];
        stats.maxTileCount = 0u;
        for (uint32_t t = 0; t < num_tiles; ++t) stats.maxTileCount = std::max(stats.maxTileCount, meta[t]);
        const auto* work = static_cast<const IgsFloat4*>(bufs_[B_WORK].mapped);
        dbg_final_x_ = double(work[0].x);
        dbg_loss_x_ = double(work[size_t(kTrainMaxN)].x);
        dbg_mse_pixel_ = double(work[size_t(7u * kTrainMaxN)].x);
        dbg_view_mse_ = double(work[size_t(kWorkViewMseOffset)].x);
        const auto* tg = static_cast<const float*>(bufs_[B_TILE_GRAD].mapped);
        dbg_tilegrad0_ = double(tg[0]);
        const auto* tgt = static_cast<const IgsFloat4*>(bufs_[B_TARGET].mapped);
        dbg_target_x_ = double(tgt[0].x);
        out_rgba.resize(size_t(width) * width * 4u);
        std::memcpy(out_rgba.data(), work, out_rgba.size() * sizeof(float));
        const double tr2 = NowMs();
        stats.timings.uploadMs = t1 - t0;
        stats.timings.recordMs = tr1 - tr0;
        stats.timings.gpuMs = tg1 - tg0;
        stats.timings.readbackMs = tr2 - tg1;
        return stats.overflow == 0u;
    }

private:
    enum BufferSlot {
        B_GAUSS = 0, B_PROJ, B_VIEW, B_TARGET, B_WORK,
        B_TILE_META, B_TILE_ENTRY, B_SLOTS, B_TILE_GRAD, B_PPARAM, B_LOOKUP, B_COUNT
    };
    enum PipelineSlot {
        P_CLEAR = 0, P_PROJECT, P_BIN_COUNT, P_PREFIX, P_BIN_FILL, P_SORT,
        P_FORWARD, P_LOSS_BASE, P_LOSS_SSIM1, P_LOSS_SSIM2,
        P_REDUCE_MSE, P_BACKWARD, P_REDUCE_PARAMS, P_ADAM, P_COUNT
    };
    static constexpr uint32_t kMetaTotal = 3u * kTrainMaxTiles;
    static constexpr uint32_t kMetaOverflow = 3u * kTrainMaxTiles + 1u;
    static constexpr uint32_t kWorkViewMseOffset = 9u * kTrainMaxN;

    struct Push { uint32_t u0, u1, u2, u3; float f0, f1, f2, f3; };
    static_assert(sizeof(Push) == 32, "push constants layout");
    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkDeviceSize capacity = 0;
        void* mapped = nullptr;
        bool coherent = false;
    };
    static double NowMs() {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    }
    static VkDeviceSize AlignUp(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1u) & ~(a - 1u); }

    void Dispatch(PipelineSlot slot, uint32_t gx, uint32_t gy, uint32_t gz, const Push& pc) {
        const bool record_ts = profile_ && query_pool_ != VK_NULL_HANDLE &&
            timestamp_valid_bits_ != 0u && profile_count_ + 2u <= 64u;
        if (record_ts) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, profile_count_++);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[slot]);
        vkCmdPushConstants(cmd_, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &pc);
        vkCmdDispatch(cmd_, gx, gy, gz);
        if (record_ts) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, profile_count_++);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void HostReadBarrier(VkCommandBuffer cb) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    bool CreatePipelines(std::string& err) {
        VkDescriptorSetLayoutBinding binds[B_COUNT]{};
        for (uint32_t i = 0; i < B_COUNT; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = B_COUNT;
        dslci.pBindings = binds;
        if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &dsl_) != VK_SUCCESS) {
            err = "vkCreateDescriptorSetLayout failed";
            return false;
        }
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(Push);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl_;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(device_, &plci, nullptr, &pl_) != VK_SUCCESS) {
            err = "vkCreatePipelineLayout failed";
            return false;
        }
        struct Spv { const uint32_t* words; size_t bytes; const char* name; };
        const Spv spvs[P_COUNT] = {
            { vk::kSpv_igs_train_clear_counts, vk::kSpv_igs_train_clear_counts_Bytes, "clear_counts" },
            { vk::kSpv_igs_train_project, vk::kSpv_igs_train_project_Bytes, "project" },
            { vk::kSpv_igs_train_bin_count, vk::kSpv_igs_train_bin_count_Bytes, "bin_count" },
            { vk::kSpv_igs_train_prefix, vk::kSpv_igs_train_prefix_Bytes, "prefix" },
            { vk::kSpv_igs_train_bin_fill, vk::kSpv_igs_train_bin_fill_Bytes, "bin_fill" },
            { vk::kSpv_igs_train_sort, vk::kSpv_igs_train_sort_Bytes, "sort" },
            { vk::kSpv_igs_train_forward, vk::kSpv_igs_train_forward_Bytes, "forward" },
            { vk::kSpv_igs_train_loss_base, vk::kSpv_igs_train_loss_base_Bytes, "loss_base" },
            { vk::kSpv_igs_train_loss_ssim1, vk::kSpv_igs_train_loss_ssim1_Bytes, "loss_ssim1" },
            { vk::kSpv_igs_train_loss_ssim2, vk::kSpv_igs_train_loss_ssim2_Bytes, "loss_ssim2" },
            { vk::kSpv_igs_train_reduce_mse, vk::kSpv_igs_train_reduce_mse_Bytes, "reduce_mse" },
            { vk::kSpv_igs_train_backward, vk::kSpv_igs_train_backward_Bytes, "backward" },
            { vk::kSpv_igs_train_reduce_params, vk::kSpv_igs_train_reduce_params_Bytes, "reduce_params" },
            { vk::kSpv_igs_train_adam, vk::kSpv_igs_train_adam_Bytes, "adam" }
        };
        for (uint32_t i = 0; i < P_COUNT; ++i) {
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            smci.codeSize = spvs[i].bytes;
            smci.pCode = spvs[i].words;
            VkShaderModule sm = VK_NULL_HANDLE;
            VkResult vr = vkCreateShaderModule(device_, &smci, nullptr, &sm);
            if (vr != VK_SUCCESS) {
                err = std::string("vkCreateShaderModule failed: ") + spvs[i].name;
                return false;
            }
            VkComputePipelineCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpci.stage.module = sm;
            cpci.stage.pName = "main";
            cpci.layout = pl_;
            vr = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipes_[i]);
            vkDestroyShaderModule(device_, sm, nullptr);
            if (vr != VK_SUCCESS) {
                err = std::string("vkCreateComputePipelines failed: ") + spvs[i].name +
                      " (" + std::to_string(static_cast<int>(vr)) + ")";
                return false;
            }
        }
        VkDescriptorPoolSize psize{};
        psize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        psize.descriptorCount = B_COUNT;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &psize;
        if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
            err = "vkCreateDescriptorPool failed";
            return false;
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = desc_pool_;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl_;
        if (vkAllocateDescriptorSets(device_, &dsai, &desc_set_) != VK_SUCCESS) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }
        return true;
    }

    bool AllocateBuffers(std::string& err) {
        const VkDeviceSize target_bytes =
            VkDeviceSize(kTrainMaxViews) * (VkDeviceSize(kTrainMaxN) + kTrainLowN) * sizeof(IgsFloat4);
        const bool ok =
            EnsureBuffer(bufs_[B_GAUSS], VkDeviceSize(kTrainMaxGauss) * sizeof(IgsGaussGpu), false, err) &&
            EnsureBuffer(bufs_[B_PROJ], VkDeviceSize(kTrainMaxGauss) * sizeof(IgsTrainProjGpu), false, err) &&
            EnsureBuffer(bufs_[B_VIEW], VkDeviceSize(kTrainMaxViews) * sizeof(IgsTrainViewGpu), false, err) &&
            EnsureBuffer(bufs_[B_TARGET], target_bytes, false, err) &&
            EnsureBuffer(bufs_[B_WORK], (VkDeviceSize(9) * kTrainMaxN + kTrainMaxCalls) * sizeof(IgsFloat4), true, err) &&
            EnsureBuffer(bufs_[B_TILE_META], (VkDeviceSize(3) * kTrainMaxTiles + 4) * sizeof(uint32_t), false, err) &&
            EnsureBuffer(bufs_[B_TILE_ENTRY], VkDeviceSize(kTrainMaxEntries) * sizeof(uint32_t), false, err) &&
            EnsureBuffer(bufs_[B_SLOTS], VkDeviceSize(kTrainMaxGauss) * kTrainSlotsPerGauss * sizeof(uint32_t), false, err) &&
            EnsureBuffer(bufs_[B_TILE_GRAD], VkDeviceSize(kTrainMaxEntries) * 7u * sizeof(float), true, err) &&
            EnsureBuffer(bufs_[B_PPARAM], VkDeviceSize(kTrainMaxGauss) * sizeof(IgsPParamGpu), true, err) &&
            EnsureBuffer(bufs_[B_LOOKUP], 4096u * sizeof(float), false, err);
        if (!ok) return false;
        std::memset(bufs_[B_PPARAM].mapped, 0, size_t(bufs_[B_PPARAM].size));
        auto* lut = static_cast<float*>(bufs_[B_LOOKUP].mapped);
        for (int q = 0; q < 4096; ++q) {
            const float hi = float(q + 1) / 4096.0f;
            if (hi <= 0.003f) { lut[q] = 0.0f; continue; }
            const float d2 = std::min(10.0f, 2.0f * std::log(hi / 0.003f));
            lut[q] = std::sqrt(std::max(0.0f, d2));
        }
        if (!FlushWhole(bufs_[B_PPARAM]) || !FlushWhole(bufs_[B_LOOKUP])) {
            err = "pparam init flush failed";
            return false;
        }
        return true;
    }

    void UpdateDescriptors() {
        VkDescriptorBufferInfo bi[B_COUNT]{};
        VkWriteDescriptorSet writes[B_COUNT]{};
        for (uint32_t i = 0; i < B_COUNT; ++i) {
            bi[i].buffer = bufs_[i].buf;
            bi[i].offset = 0;
            bi[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = desc_set_;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &bi[i];
        }
        vkUpdateDescriptorSets(device_, B_COUNT, writes, 0, nullptr);
    }

    void DestroyBuffer(Buf& b) {
        if (b.mapped && b.mem && device_ != VK_NULL_HANDLE) vkUnmapMemory(device_, b.mem);
        if (b.buf && device_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, b.buf, nullptr);
        if (b.mem && device_ != VK_NULL_HANDLE) vkFreeMemory(device_, b.mem, nullptr);
        b = Buf{};
    }

    bool EnsureBuffer(Buf& b, VkDeviceSize bytes, bool output_mode, std::string& err) {
        if (bytes == 0) bytes = 4;
        if (bytes <= b.capacity) { b.size = bytes; return true; }
        DestroyBuffer(b);
        const VkDeviceSize req_size = AlignUp(std::max<VkDeviceSize>(256, bytes), non_coherent_atom_);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = req_size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &bci, nullptr, &b.buf) != VK_SUCCESS) {
            err = "vkCreateBuffer failed";
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, b.buf, &req);
        int32_t best = -1;
        int best_score = -1000;
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) == 0u) continue;
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            const bool hc = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            const bool ca = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
            const bool dl = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            int score = 0;
            if (output_mode) score = (dl ? 4 : 0) + (ca ? 16 : 0) + (hc ? 4 : 0);
            else score = (dl ? 4 : 0) + (hc ? 8 : 0) + (!ca ? 2 : 0);
            if (score > best_score) { best_score = score; best = static_cast<int32_t>(i); }
        }
        if (best < 0) { err = "no HOST_VISIBLE memory type"; DestroyBuffer(b); return false; }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(best);
        if (vkAllocateMemory(device_, &mai, nullptr, &b.mem) != VK_SUCCESS) {
            err = "vkAllocateMemory failed"; DestroyBuffer(b); return false;
        }
        if (vkBindBufferMemory(device_, b.buf, b.mem, 0) != VK_SUCCESS) {
            err = "vkBindBufferMemory failed"; DestroyBuffer(b); return false;
        }
        if (vkMapMemory(device_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped) != VK_SUCCESS) {
            err = "vkMapMemory failed"; DestroyBuffer(b); return false;
        }
        b.size = bytes;
        b.capacity = req_size;
        b.coherent = (mem_props_.memoryTypes[best].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        return true;
    }

    bool FlushWhole(const Buf& b) {
        if (b.coherent || !b.mem) return true;
        VkMappedMemoryRange mr{};
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = b.mem;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        return vkFlushMappedMemoryRanges(device_, 1, &mr) == VK_SUCCESS;
    }

    bool InvalidateWhole(const Buf& b) {
        if (b.coherent || !b.mem) return true;
        VkMappedMemoryRange mr{};
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = b.mem;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        return vkInvalidateMappedMemoryRanges(device_, 1, &mr) == VK_SUCCESS;
    }

    bool ready_ = false;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkDeviceSize non_coherent_atom_ = 1;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout pl_ = VK_NULL_HANDLE;
    VkPipeline pipes_[P_COUNT]{};
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_set_ = VK_NULL_HANDLE;
    Buf bufs_[B_COUNT]{};
    std::string device_name_;
    uint32_t subgroup_size_ = 0;
    uint32_t n_views_ = 0;
    uint32_t segments_ = 0;
    double dbg_final_x_ = 0.0, dbg_mse_pixel_ = 0.0, dbg_loss_x_ = 0.0;
    double dbg_view_mse_ = 0.0, dbg_target_x_ = 0.0, dbg_tilegrad0_ = 0.0;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    uint32_t timestamp_valid_bits_ = 0u;
    float timestamp_period_ = 1.0f;
    bool profile_ = false;
    uint32_t profile_count_ = 0u;
    std::vector<double> profile_ms_;
};

}  // namespace loopgs::igs
