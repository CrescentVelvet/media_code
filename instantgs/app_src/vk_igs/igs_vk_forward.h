#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "spirv_igs_forward.h"

namespace loopgs::igs {

struct alignas(16) IgsProjGpu {
    float u, v, z, invVar;
    float scaleFrac, alpha, pad0, pad1;
    int32_t x0, x1, y0, y1;
    float colorR, colorG, colorB, pad2;
};
static_assert(sizeof(IgsProjGpu) == 64, "IgsProjGpu must match GLSL std430 layout");

struct IgsTileMeta {
    uint32_t offset;
    uint32_t count;
};
static_assert(sizeof(IgsTileMeta) == 8, "IgsTileMeta layout");

// Experimental Vulkan compute forward rasterizer for InstantGS (16x16 tiles).
// The CPU builds depth-sorted per-tile compact ids in this first stage; the
// shader does the alpha compositing and writes RGBA float output.
class IgsVkForward {
public:
    struct Timings {
        double uploadMs = 0.0;
        double gpuMs = 0.0;
        double readbackMs = 0.0;
    };

    IgsVkForward() = default;
    ~IgsVkForward() { Shutdown(); }
    IgsVkForward(const IgsVkForward&) = delete;
    IgsVkForward& operator=(const IgsVkForward&) = delete;

    bool IsReady() const { return ready_; }
    const std::string& DeviceName() const { return device_name_; }
    bool AtomicFloatBuffer() const { return atomic_float_buffer_; }
    uint32_t MaxWorkGroupInvocations() const { return max_wg_invocations_; }
    uint32_t MaxSharedMemoryBytes() const { return max_shared_bytes_; }
    uint32_t MaxStorageBufferRange() const { return max_storage_range_; }
    uint32_t SubgroupSize() const { return subgroup_size_; }

    bool Init(std::string& err) {
        if (ready_) return true;
        Shutdown();
        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "IgsVkForwardProbe";
        ai.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
            err = "vkCreateInstance failed";
            return false;
        }

        uint32_t n_dev = 0;
        if (vkEnumeratePhysicalDevices(instance_, &n_dev, nullptr) != VK_SUCCESS || n_dev == 0) {
            err = "no Vulkan physical device";
            Shutdown();
            return false;
        }
        std::vector<VkPhysicalDevice> devs(n_dev);
        vkEnumeratePhysicalDevices(instance_, &n_dev, devs.data());
        phys_dev_ = devs[0];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys_dev_, &props);
        device_name_ = props.deviceName;
        non_coherent_atom_ = std::max<VkDeviceSize>(1u, props.limits.nonCoherentAtomSize);
        max_wg_invocations_ = props.limits.maxComputeWorkGroupInvocations;
        max_shared_bytes_ = props.limits.maxComputeSharedMemorySize;
        max_storage_range_ = props.limits.maxStorageBufferRange;

        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{};
        af.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &af;
        vkGetPhysicalDeviceFeatures2(phys_dev_, &f2);
        atomic_float_buffer_ = (af.shaderBufferFloat32AtomicAdd == VK_TRUE);

        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(phys_dev_, &p2);
        subgroup_size_ = sg.subgroupSize;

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

        if (!CreatePipeline(err)) {
            Shutdown();
            return false;
        }
        ready_ = true;
        return true;
    }

    void Shutdown() {
        if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
        DestroyBuffer(proj_buf_);
        DestroyBuffer(ids_buf_);
        DestroyBuffer(meta_buf_);
        DestroyBuffer(out_buf_);
        if (device_ != VK_NULL_HANDLE) {
            if (pipe_) { vkDestroyPipeline(device_, pipe_, nullptr); pipe_ = VK_NULL_HANDLE; }
            if (pl_) { vkDestroyPipelineLayout(device_, pl_, nullptr); pl_ = VK_NULL_HANDLE; }
            if (dsl_) { vkDestroyDescriptorSetLayout(device_, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
            if (desc_pool_) { vkDestroyDescriptorPool(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
            if (fence_) { vkDestroyFence(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
            if (cmd_pool_) { vkDestroyCommandPool(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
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
    }

    bool Run(const std::vector<IgsProjGpu>& proj,
             const std::vector<uint32_t>& tile_ids,
             const std::vector<IgsTileMeta>& tile_meta,
             int width, int height, int tiles_x, int tiles_y,
             std::vector<float>& out_rgba,
             Timings& timings, std::string& err, uint32_t repeats = 1u) {
        if (!ready_) { err = "not initialized"; return false; }
        struct Push { uint32_t width, height, tiles_x, tiles_y; };
        const VkDeviceSize proj_bytes = proj.size() * sizeof(IgsProjGpu);
        const VkDeviceSize ids_bytes = tile_ids.size() * sizeof(uint32_t);
        const VkDeviceSize meta_bytes = tile_meta.size() * sizeof(IgsTileMeta);
        const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(width) * height * 4u * sizeof(float);

        const double t0 = NowMs();
        if (!EnsureBuffer(proj_buf_, proj_bytes, false, err) ||
            !EnsureBuffer(ids_buf_, ids_bytes, false, err) ||
            !EnsureBuffer(meta_buf_, meta_bytes, false, err) ||
            !EnsureBuffer(out_buf_, out_bytes, true, err)) {
            return false;
        }
        if (!proj.empty()) std::memcpy(proj_buf_.mapped, proj.data(), static_cast<size_t>(proj_bytes));
        if (!tile_ids.empty()) std::memcpy(ids_buf_.mapped, tile_ids.data(), static_cast<size_t>(ids_bytes));
        if (!tile_meta.empty()) std::memcpy(meta_buf_.mapped, tile_meta.data(), static_cast<size_t>(meta_bytes));
        if (!FlushWhole(proj_buf_) || !FlushWhole(ids_buf_) || !FlushWhole(meta_buf_)) {
            err = "input flush failed";
            return false;
        }
        if (desc_dirty_) {
            VkDescriptorBufferInfo bi[4]{};
            const Buf* bufs[4] = { &proj_buf_, &ids_buf_, &meta_buf_, &out_buf_ };
            VkWriteDescriptorSet writes[4]{};
            for (uint32_t i = 0; i < 4; ++i) {
                bi[i].buffer = bufs[i]->buf;
                bi[i].offset = 0;
                bi[i].range = VK_WHOLE_SIZE;
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = desc_set_;
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &bi[i];
            }
            vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);
            desc_dirty_ = false;
        }
        const double t1 = NowMs();

        VkCommandBufferBeginInfo bi_cmd{};
        bi_cmd.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi_cmd.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_, &bi_cmd) != VK_SUCCESS) {
            err = "vkBeginCommandBuffer failed";
            return false;
        }
        Push pc{ static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                 static_cast<uint32_t>(tiles_x), static_cast<uint32_t>(tiles_y) };
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
        vkCmdPushConstants(cmd_, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &desc_set_, 0, nullptr);
        for (uint32_t rep = 0; rep < repeats; ++rep) {
            vkCmdDispatch(cmd_, static_cast<uint32_t>(tiles_x), static_cast<uint32_t>(tiles_y), 1u);
            if (rep + 1u < repeats) {
                VkMemoryBarrier cb{};
                cb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                cb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                cb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cb,
                                     0, nullptr, 0, nullptr);
            }
        }
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        if (vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
            err = "vkEndCommandBuffer failed";
            return false;
        }
        vkResetFences(device_, 1, &fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd_;
        VkResult vr = vkQueueSubmit(queue_, 1, &si, fence_);
        if (vr != VK_SUCCESS) {
            err = "vkQueueSubmit failed (" + std::to_string(static_cast<int>(vr)) + ")";
            return false;
        }
        vr = vkWaitForFences(device_, 1, &fence_, VK_TRUE, 30ULL * 1000000000ULL);
        if (vr != VK_SUCCESS) {
            err = "vkWaitForFences failed/timeout (" + std::to_string(static_cast<int>(vr)) + ")";
            return false;
        }
        const double t2 = NowMs();
        if (!InvalidateWhole(out_buf_)) {
            err = "output invalidate failed";
            return false;
        }
        out_rgba.resize(static_cast<size_t>(width) * height * 4u);
        std::memcpy(out_rgba.data(), out_buf_.mapped, static_cast<size_t>(out_bytes));
        const double t3 = NowMs();
        timings.uploadMs = t1 - t0;
        timings.gpuMs = (t2 - t1) / static_cast<double>(std::max(1u, repeats));
        timings.readbackMs = t3 - t2;
        return true;
    }

private:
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
    static VkDeviceSize AlignUp(VkDeviceSize v, VkDeviceSize a) {
        return (v + a - 1u) & ~(a - 1u);
    }

    bool CreatePipeline(std::string& err) {
        VkDescriptorSetLayoutBinding binds[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            binds[i].binding = i;
            binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            binds[i].descriptorCount = 1;
            binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 4;
        dslci.pBindings = binds;
        if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &dsl_) != VK_SUCCESS) {
            err = "vkCreateDescriptorSetLayout failed";
            return false;
        }
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = 16;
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
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = vk::kSpv_igs_raster_forward_Bytes;
        smci.pCode = vk::kSpv_igs_raster_forward;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &smci, nullptr, &sm) != VK_SUCCESS) {
            err = "vkCreateShaderModule failed";
            return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = pl_;
        VkResult vr = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe_);
        vkDestroyShaderModule(device_, sm, nullptr);
        if (vr != VK_SUCCESS) {
            err = "vkCreateComputePipelines failed (" + std::to_string(static_cast<int>(vr)) + ")";
            return false;
        }
        VkDescriptorPoolSize size{};
        size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        size.descriptorCount = 16;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &size;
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
        desc_dirty_ = true;
        return true;
    }

    void DestroyBuffer(Buf& b) {
        if (b.mapped && b.mem && device_ != VK_NULL_HANDLE) vkUnmapMemory(device_, b.mem);
        if (b.buf && device_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, b.buf, nullptr);
        if (b.mem && device_ != VK_NULL_HANDLE) vkFreeMemory(device_, b.mem, nullptr);
        b = Buf{};
    }

    bool EnsureBuffer(Buf& b, VkDeviceSize bytes, bool output_mode, std::string& err) {
        if (bytes == 0) bytes = 4;
        if (bytes <= b.capacity) {
            b.size = bytes;
            return true;
        }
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
            if ((req.memoryTypeBits & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
            if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            const bool hc = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            const bool ca = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
            const bool dl = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            int score = 0;
            if (output_mode) {
                score = (dl ? 4 : 0) + (ca ? 16 : 0) + (hc ? 4 : 0);
            } else {
                score = (dl ? 4 : 0) + (hc ? 8 : 0) + (!ca ? 2 : 0);
            }
            if (score > best_score) { best_score = score; best = static_cast<int32_t>(i); }
        }
        if (best < 0) {
            err = "no HOST_VISIBLE memory type";
            DestroyBuffer(b);
            return false;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(best);
        if (vkAllocateMemory(device_, &mai, nullptr, &b.mem) != VK_SUCCESS) {
            err = "vkAllocateMemory failed";
            DestroyBuffer(b);
            return false;
        }
        if (vkBindBufferMemory(device_, b.buf, b.mem, 0) != VK_SUCCESS) {
            err = "vkBindBufferMemory failed";
            DestroyBuffer(b);
            return false;
        }
        if (vkMapMemory(device_, b.mem, 0, VK_WHOLE_SIZE, 0, &b.mapped) != VK_SUCCESS) {
            err = "vkMapMemory failed";
            DestroyBuffer(b);
            return false;
        }
        b.size = bytes;
        b.capacity = req_size;
        b.coherent = (mem_props_.memoryTypes[best].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        desc_dirty_ = true;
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
    VkPipeline pipe_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet desc_set_ = VK_NULL_HANDLE;
    bool desc_dirty_ = true;
    Buf proj_buf_, ids_buf_, meta_buf_, out_buf_;
    std::string device_name_;
    bool atomic_float_buffer_ = false;
    uint32_t max_wg_invocations_ = 0;
    uint32_t max_shared_bytes_ = 0;
    uint32_t max_storage_range_ = 0;
    uint32_t subgroup_size_ = 0;
};

}  // namespace loopgs::igs
