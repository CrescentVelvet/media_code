#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>
#include "flash_copy.h"

namespace prism_studio {

// Maleoon 955 Vulkan 1.1+ FP16 FlashAttention-2 Runner (Head Dim D = 64).
// Executes exact scaled dot-product attention on [H, 64, L] FP16 tensors:
//   O = softmax((Q^T @ K) * scale) @ V^T
// Wave 1: dedicated HOST_CACHED o_raw_ readback buffer, 4-thread scatter/gather,
// and optional SubTimings split (copy_in_ms / gpu_ms / copy_out_ms).
class VulkanFlashAttnRunner {
public:
    struct SubTimings {
        double copy_in_ms = 0.0;
        double gpu_ms = 0.0;
        double copy_out_ms = 0.0;
    };

    VulkanFlashAttnRunner() = default;
    ~VulkanFlashAttnRunner();

    bool Init(std::string& err_out);
    void Shutdown();
    void ReuseCopyWorkers(bool enabled) { copies_.reuse(enabled); }
    bool IsReady() const { return ready_; }

    // Exclusive use after Init. Mappings remain valid until resize/shutdown.
    // Submit as one view of identical dimensions with the same head_major flag.
    // Default input: [C,L]. token_major_in: [L,C] (views == 1).
    // head_major: [C/64,roundUp(L,64),64]. Padding is ignored.
    // A new map or a non-mapped call ends the lease. The caller may touch
    // them again only after RunAttentionGroupFp16 returns success (fenced).
    bool MapAttentionFp16(size_t C, size_t L, uint16_t*& q, uint16_t*& k,
                          uint16_t*& v, uint16_t*& context, std::string& err_out,
                          bool head_major = false);

    // Runs multi-view attention group directly on Maleoon GPU (supports views == 1 or views > 1).
    // Except for head-major mappings, each pointer in q_ptrs/k_ptrs/v_ptrs/ctx_ptrs has layout [C, L_per_view] FP16
    // by default, or [L_per_view, C] when token_major_in is true (token_major_in requires views == 1).
    // Safe to call sequentially from a single worker thread after Init() completes.
    bool RunAttentionGroupFp16(
        size_t C,
        size_t L_per_view,
        size_t views,
        float scale,
        const std::vector<const uint16_t*>& q_ptrs,
        const std::vector<const uint16_t*>& k_ptrs,
        const std::vector<const uint16_t*>& v_ptrs,
        const std::vector<uint16_t*>& ctx_ptrs,
        double* out_gpu_ms,
        std::string& err_out,
        SubTimings* out_sub = nullptr,
        bool head_major = false,
        bool token_major_out = false,
        bool token_major_in = false);

    // Independent views packed as extra heads: each view is [C, L] FP16 and
    // attends only within its own L tokens. This raises GPU occupancy for
    // Stage-1 (10 independent views) without changing cross-view semantics.
    // Input views default to [C,L], or [L,C] when token_major_in is true.
    // Each output view is token-major [L, C] FP16, ready for the next NPU post.
    bool RunBatchedAttentionFp16(
        size_t C,
        size_t L,
        size_t batch_views,
        float scale,
        const std::vector<const uint16_t*>& q_ptrs,
        const std::vector<const uint16_t*>& k_ptrs,
        const std::vector<const uint16_t*>& v_ptrs,
        const std::vector<uint16_t*>& ctx_ptrs,
        double* out_gpu_ms,
        std::string& err_out,
        SubTimings* out_sub = nullptr,
        bool token_major_in = false);

    bool RunRectAttentionGroupFp16(
        size_t C,
        size_t L_q_per_view,
        size_t L_kv_per_view,
        size_t views,
        float scale,
        const std::vector<const uint16_t*>& q_ptrs,
        const std::vector<const uint16_t*>& k_ptrs,
        const std::vector<const uint16_t*>& v_ptrs,
        const std::vector<uint16_t*>& ctx_ptrs,
        double* out_gpu_ms,
        std::string& err_out,
        SubTimings* out_sub = nullptr);

    bool RunRectAttentionGroupFp16Split(
        size_t C,
        size_t L_q_per_view,
        size_t L_kv_per_view,
        size_t q_views,
        size_t kv_views,
        float scale,
        bool reuse_kv,
        uint64_t kv_gen_id,
        const std::vector<const uint16_t*>& q_ptrs,
        const std::vector<const uint16_t*>& k_ptrs,
        const std::vector<const uint16_t*>& v_ptrs,
        const std::vector<uint16_t*>& ctx_ptrs,
        double* out_gpu_ms,
        std::string& err_out,
        SubTimings* out_sub = nullptr);

private:
    FlashCopy copies_;
    enum class MemUsage {
        DeviceLocal,
        HostWrite,
        HostReadCached,
    };

    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
        bool coherent = false;
        bool cached = false;
    };

    struct Pipe {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
    };

    bool CreateBuffer(VkDeviceSize bytes, MemUsage usage, Buf& out, std::string& err_out);
    void DestroyBuffer(Buf& b);
    bool FlushRange(const Buf& b, VkDeviceSize bytes);
    bool InvalidateRange(const Buf& b, VkDeviceSize bytes);
    bool EnsureCapacity(VkDeviceSize raw_bytes, VkDeviceSize trans_bytes, std::string& err_out);
    bool CreatePipeline(const uint32_t* spv, size_t spv_bytes, uint32_t num_bindings,
                        uint32_t push_bytes, Pipe& out, std::string& err_out);
    void DestroyPipeline(Pipe& p);
    void BindBuffers(VkDescriptorSet ds, const std::vector<const Buf*>& bufs);
    void BindBufferRange(VkDescriptorSet ds, uint32_t binding, const Buf& buf,
                         VkDeviceSize offset, VkDeviceSize range);
    void BindBatchBuffers(size_t C, size_t L, size_t batch_views);

    bool ready_ = false;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkDeviceSize non_coherent_atom_ = 1;

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    Pipe pipe_tin_;
    Pipe pipe_tin_token_;
    Pipe pipe_attn_;
    Pipe pipe_attn_rect_;
    Pipe pipe_tout_;
    Pipe pipe_tout_token_;

    // Pre-allocated descriptor sets for the 5 dispatches in one command buffer:
    //   0: tin(q), 1: tin(k), 2: tin(v), 3: attn(qt,kt,vt->ot), 4: tout(ot->o_raw)
    VkDescriptorSet ds_tin_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet ds_tin_token_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    static constexpr size_t kMaxBatchViews = 10;
    std::array<std::vector<VkDescriptorSet>, 3> ds_tin_batch_;
    std::array<std::vector<VkDescriptorSet>, 3> ds_tin_token_batch_;
    std::vector<VkDescriptorSet> ds_tout_batch_;
    VkDescriptorSet ds_attn_ = VK_NULL_HANDLE;
    // Same pipeline and push constants, directly bound to host-visible Q/K/V/O.
    VkDescriptorSet ds_heads_ = VK_NULL_HANDLE;
    size_t mapped_heads_c_ = 0, mapped_heads_l_ = 0;
    VkDescriptorSet ds_attn_rect_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_tout_ = VK_NULL_HANDLE;
    VkDescriptorSet ds_tout_token_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> ds_tout_token_batch_;

    Buf q_raw_, k_raw_, v_raw_, o_raw_;
    Buf q_t_, k_t_, v_t_, o_t_;
    VkDeviceSize cap_raw_ = 0;
    VkDeviceSize cap_trans_ = 0;
    bool cached_kv_valid_ = false;
    uint32_t cached_kv_H_ = 0;
    uint32_t cached_kv_L_ = 0;
    uint64_t cached_kv_gen_ = 0;
};

}  // namespace prism_studio
