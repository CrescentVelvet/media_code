#include "vk_flash_attn.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#if defined(__OHOS__)
#include <hilog/log.h>
#else
#define OH_LOG_INFO(...) ((void)0)
#endif

#include "spirv_flash_attn.h"

#undef LOG_DOMAIN
#undef LOG_TAG
#define LOG_DOMAIN 0xD003D88
#define LOG_TAG "PrismVkFA"

namespace prism_studio {

namespace {

inline double NowMs() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

bool HasExt(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) return true;
    }
    return false;
}

inline VkDeviceSize AlignUp(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

struct PushTranspose {
    uint32_t H;
    uint32_t L;
    uint32_t L_pad;
    uint32_t _pad;
};

struct PushFlashAttn {
    uint32_t H;
    uint32_t L;
    uint32_t L_pad;
    float scale;
};

struct PushFlashAttnRect {
    uint32_t H;
    uint32_t L_q;
    uint32_t L_q_pad;
    uint32_t L_kv;
    uint32_t L_kv_pad;
    float scale;
};

}  // namespace

VulkanFlashAttnRunner::~VulkanFlashAttnRunner() { Shutdown(); }

void VulkanFlashAttnRunner::DestroyBuffer(Buf& b) {
    if (device_ == VK_NULL_HANDLE) return;
    if (b.mapped && b.mem) {
        vkUnmapMemory(device_, b.mem);
        b.mapped = nullptr;
    }
    if (b.buf) { vkDestroyBuffer(device_, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
    if (b.mem) { vkFreeMemory(device_, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
    b.size = 0;
    b.coherent = false;
    b.cached = false;
}

bool VulkanFlashAttnRunner::FlushRange(const Buf& b, VkDeviceSize bytes) {
    if (b.coherent || bytes == 0) return true;
    const VkDeviceSize atom = std::max<VkDeviceSize>(1u, non_coherent_atom_);
    VkMappedMemoryRange mr{};
    mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mr.memory = b.mem;
    mr.offset = 0;
    mr.size = std::min(b.size, AlignUp(bytes, atom));
    return mr.size == 0 || vkFlushMappedMemoryRanges(device_, 1, &mr) == VK_SUCCESS;
}

bool VulkanFlashAttnRunner::InvalidateRange(const Buf& b, VkDeviceSize bytes) {
    if (b.coherent || bytes == 0) return true;
    const VkDeviceSize atom = std::max<VkDeviceSize>(1u, non_coherent_atom_);
    VkMappedMemoryRange mr{};
    mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mr.memory = b.mem;
    mr.offset = 0;
    mr.size = std::min(b.size, AlignUp(bytes, atom));
    return mr.size == 0 || vkInvalidateMappedMemoryRanges(device_, 1, &mr) == VK_SUCCESS;
}

void VulkanFlashAttnRunner::DestroyPipeline(Pipe& p) {
    if (device_ == VK_NULL_HANDLE) return;
    if (p.pipe) { vkDestroyPipeline(device_, p.pipe, nullptr); p.pipe = VK_NULL_HANDLE; }
    if (p.pl)   { vkDestroyPipelineLayout(device_, p.pl, nullptr); p.pl = VK_NULL_HANDLE; }
    if (p.dsl)  { vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
}

void VulkanFlashAttnRunner::Shutdown() {
    copies_.reuse(false);
    mapped_heads_c_ = mapped_heads_l_ = 0;
    cached_kv_valid_ = false;
    cached_kv_H_ = 0;
    cached_kv_L_ = 0;
    cached_kv_gen_ = 0;
    for (auto &v : ds_tin_batch_) v.clear();
    for (auto &v : ds_tin_token_batch_) v.clear();
    ds_tout_batch_.clear();
    ds_tout_token_batch_.clear();
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        DestroyBuffer(q_raw_); DestroyBuffer(k_raw_); DestroyBuffer(v_raw_); DestroyBuffer(o_raw_);
        DestroyBuffer(q_t_); DestroyBuffer(k_t_); DestroyBuffer(v_t_); DestroyBuffer(o_t_);
        cap_raw_ = 0;
        cap_trans_ = 0;
        DestroyPipeline(pipe_tin_);
        DestroyPipeline(pipe_tin_token_);
        DestroyPipeline(pipe_attn_);
        DestroyPipeline(pipe_attn_rect_);
        DestroyPipeline(pipe_tout_);
        DestroyPipeline(pipe_tout_token_);
        if (desc_pool_) { vkDestroyDescriptorPool(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
        if (fence_)     { vkDestroyFence(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
        if (cmd_pool_)  { vkDestroyCommandPool(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    ready_ = false;
}

bool VulkanFlashAttnRunner::CreateBuffer(VkDeviceSize bytes, MemUsage usage, Buf& out, std::string& err_out) {
    DestroyBuffer(out);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = AlignUp(std::max<VkDeviceSize>(256, bytes),
                       std::max<VkDeviceSize>(1u, non_coherent_atom_));
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &out.buf) != VK_SUCCESS) {
        err_out = "vkCreateBuffer failed";
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buf, &req);

    const bool host_visible = (usage != MemUsage::DeviceLocal);
    const VkMemoryPropertyFlags must_flags = host_visible
        ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    int32_t best = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & must_flags) != must_flags) continue;
        const bool dl = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        const bool hc = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        const bool ca = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
        int score = 0;
        if (usage == MemUsage::DeviceLocal) {
            score = (!host_visible && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 10 : 1) + (dl ? 5 : 0);
        } else if (usage == MemUsage::HostWrite) {
            // Prefer write-combining uncached coherent (t0 ~31 GB/s) for CPU->GPU writes.
            score = (dl ? 4 : 0) + (hc ? 8 : 0) + (!ca ? 2 : 0);
        } else {
            // Prefer HOST_CACHED (t1 ~18.8 GB/s) for GPU->CPU reads.
            score = (dl ? 4 : 0) + (ca ? 16 : 0) + (hc ? 2 : 0);
        }
        if (score > best_score) {
            best_score = score;
            best = static_cast<int32_t>(i);
        }
    }
    const int32_t mem_idx = best;
    {
        // 2026-12-24：GPU 注意力耗时从 1.5 s 漂到 3.6 s，怀疑选到的内存类型不是 HOST_CACHED；打出来核对
        OH_LOG_INFO(LOG_APP, "VulkanFA2 alloc usage=%{public}d bytes=%{public}zu memType=%{public}d flags=0x%{public}x (cached=%{public}d coherent=%{public}d deviceLocal=%{public}d)",
                    static_cast<int>(usage), static_cast<size_t>(req.size), mem_idx,
                    static_cast<unsigned>(mem_props_.memoryTypes[mem_idx].propertyFlags),
                    (mem_props_.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ? 1 : 0,
                    (mem_props_.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) ? 1 : 0,
                    (mem_props_.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? 1 : 0);
    }
    if (mem_idx < 0) {
        err_out = "No suitable Vulkan memory type";
        DestroyBuffer(out);
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = static_cast<uint32_t>(mem_idx);
    if (vkAllocateMemory(device_, &mai, nullptr, &out.mem) != VK_SUCCESS) {
        err_out = "vkAllocateMemory failed";
        DestroyBuffer(out);
        return false;
    }
    if (vkBindBufferMemory(device_, out.buf, out.mem, 0) != VK_SUCCESS) {
        err_out = "vkBindBufferMemory failed";
        DestroyBuffer(out);
        return false;
    }
    out.size = bci.size;
    out.coherent = (mem_props_.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    out.cached = (mem_props_.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    if (host_visible) {
        if (vkMapMemory(device_, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS) {
            err_out = "vkMapMemory failed";
            DestroyBuffer(out);
            return false;
        }
    }
    return true;
}

bool VulkanFlashAttnRunner::CreatePipeline(const uint32_t* spv, size_t spv_bytes, uint32_t num_bindings,
                                           uint32_t push_bytes, Pipe& out, std::string& err_out) {
    std::vector<VkDescriptorSetLayoutBinding> binds(num_bindings);
    for (uint32_t i = 0; i < num_bindings; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_bindings;
    dslci.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &out.dsl) != VK_SUCCESS) {
        err_out = "vkCreateDescriptorSetLayout failed";
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_bytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out.dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &out.pl) != VK_SUCCESS) {
        err_out = "vkCreatePipelineLayout failed";
        return false;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode = spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &sm) != VK_SUCCESS) {
        err_out = "vkCreateShaderModule failed";
        return false;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "main";
    cpci.layout = out.pl;
    VkResult vr = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &out.pipe);
    vkDestroyShaderModule(device_, sm, nullptr);
    if (vr != VK_SUCCESS) {
        err_out = "vkCreateComputePipelines failed (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }
    return true;
}

void VulkanFlashAttnRunner::BindBuffers(VkDescriptorSet ds, const std::vector<const Buf*>& bufs) {
    std::vector<VkDescriptorBufferInfo> infos(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
        infos[i].buffer = bufs[i]->buf;
        infos[i].offset = 0;
        infos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void VulkanFlashAttnRunner::BindBufferRange(VkDescriptorSet ds, uint32_t binding, const Buf& buf,
                                            VkDeviceSize offset, VkDeviceSize range) {
    VkDescriptorBufferInfo info{};
    info.buffer = buf.buf;
    info.offset = offset;
    info.range = range;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = ds;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
}

void VulkanFlashAttnRunner::BindBatchBuffers(size_t C, size_t L, size_t batch_views) {
    const size_t H = C / 64u;
    const VkDeviceSize raw_view = static_cast<VkDeviceSize>(C) * L * sizeof(uint16_t);
    const VkDeviceSize raw_stride = AlignUp(raw_view, 256u);
    const size_t L_pad = (L + 63u) & ~size_t(63u);
    const VkDeviceSize trans_view = static_cast<VkDeviceSize>(H) * L_pad * 64u * sizeof(uint16_t);
    const VkDeviceSize trans_stride = AlignUp(trans_view, 256u);
    for (size_t v = 0; v < batch_views; ++v) {
        const VkDeviceSize ro = static_cast<VkDeviceSize>(v) * raw_stride;
        const VkDeviceSize to = static_cast<VkDeviceSize>(v) * trans_stride;
        BindBufferRange(ds_tin_batch_[0][v], 0, q_raw_, ro, raw_view);
        BindBufferRange(ds_tin_batch_[0][v], 1, q_t_,   to, trans_view);
        BindBufferRange(ds_tin_batch_[1][v], 0, k_raw_, ro, raw_view);
        BindBufferRange(ds_tin_batch_[1][v], 1, k_t_,   to, trans_view);
        BindBufferRange(ds_tin_batch_[2][v], 0, v_raw_, ro, raw_view);
        BindBufferRange(ds_tin_batch_[2][v], 1, v_t_,   to, trans_view);
        BindBufferRange(ds_tin_token_batch_[0][v], 0, q_raw_, ro, raw_view);
        BindBufferRange(ds_tin_token_batch_[0][v], 1, q_t_,   to, trans_view);
        BindBufferRange(ds_tin_token_batch_[1][v], 0, k_raw_, ro, raw_view);
        BindBufferRange(ds_tin_token_batch_[1][v], 1, k_t_,   to, trans_view);
        BindBufferRange(ds_tin_token_batch_[2][v], 0, v_raw_, ro, raw_view);
        BindBufferRange(ds_tin_token_batch_[2][v], 1, v_t_,   to, trans_view);
        BindBufferRange(ds_tout_batch_[v],   0, o_t_,   to, trans_view);
        BindBufferRange(ds_tout_batch_[v],   1, o_raw_, ro, raw_view);
        BindBufferRange(ds_tout_token_batch_[v], 0, o_t_,   to, trans_view);
        BindBufferRange(ds_tout_token_batch_[v], 1, o_raw_, ro, raw_view);
    }
}

bool VulkanFlashAttnRunner::Init(std::string& err_out) {
    if (ready_) return true;

    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "PrismFlashAttn";
    ai.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        err_out = "vkCreateInstance failed";
        return false;
    }

    uint32_t n_dev = 0;
    vkEnumeratePhysicalDevices(instance_, &n_dev, nullptr);
    if (n_dev == 0) {
        err_out = "No Vulkan GPU found";
        Shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> devs(n_dev);
    vkEnumeratePhysicalDevices(instance_, &n_dev, devs.data());
    phys_dev_ = devs[0];
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);

    uint32_t n_ext = 0;
    vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &n_ext, nullptr);
    std::vector<VkExtensionProperties> exts(n_ext);
    if (n_ext > 0) vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &n_ext, exts.data());

    if (!HasExt(exts, VK_KHR_16BIT_STORAGE_EXTENSION_NAME) ||
        !HasExt(exts, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) {
        err_out = "GPU lacks VK_KHR_16bit_storage or VK_KHR_shader_float16_int8";
        Shutdown();
        return false;
    }

    // Query subgroup & FP16 features
    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_dev_, &props2);
    non_coherent_atom_ = std::max<VkDeviceSize>(
        1u, props2.properties.limits.nonCoherentAtomSize);
    if (sg_props.subgroupSize < 4 || (sg_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0) {
        err_out = "GPU lacks subgroup shuffle support";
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
    if (!found_q) {
        err_out = "No compute queue family";
        Shutdown();
        return false;
    }

    VkPhysicalDevice16BitStorageFeatures f16_stor{};
    f16_stor.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    f16_stor.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceShaderFloat16Int8Features f16_alu{};
    f16_alu.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    f16_alu.shaderFloat16 = VK_TRUE;
    f16_alu.pNext = &f16_stor;

    const char* dev_exts[] = {
        VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
        VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
    };

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &f16_alu;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = dev_exts;
    if (vkCreateDevice(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) {
        err_out = "vkCreateDevice(fp16) failed";
        Shutdown();
        return false;
    }
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        err_out = "vkCreateCommandPool failed";
        Shutdown();
        return false;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &cbai, &cmd_buf_) != VK_SUCCESS) {
        err_out = "vkAllocateCommandBuffers failed";
        Shutdown();
        return false;
    }
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) {
        err_out = "vkCreateFence failed";
        Shutdown();
        return false;
    }

    if (!CreatePipeline(kSpv_flash_attn_transpose_in, kSpv_flash_attn_transpose_in_Bytes,
                        2, sizeof(PushTranspose), pipe_tin_, err_out) ||
        !CreatePipeline(kSpv_flash_attn_transpose_in_token, kSpv_flash_attn_transpose_in_token_Bytes,
                        2, sizeof(PushTranspose), pipe_tin_token_, err_out) ||
        // 2026-12-24 实测：同样的调用方式下 v2 核比 v1 慢 2–5 倍（stage3 5800 段 230 ms → 1115 ms），已退回 v1；同事的 v2 应配合 head_major 布局/其运行时使用，见 README 约束 37
        !CreatePipeline(kSpv_flash_attn_d64_fp16, kSpv_flash_attn_d64_fp16_Bytes,
                        4, sizeof(PushFlashAttn), pipe_attn_, err_out) ||
        !CreatePipeline(kSpv_flash_attn_d64_fp16_v1_rect, kSpv_flash_attn_d64_fp16_v1_rect_Bytes,
                        4, sizeof(PushFlashAttnRect), pipe_attn_rect_, err_out) ||
        !CreatePipeline(kSpv_flash_attn_transpose_out, kSpv_flash_attn_transpose_out_Bytes,
                        2, sizeof(PushTranspose), pipe_tout_, err_out) ||
        !CreatePipeline(kSpv_flash_attn_transpose_out_token, kSpv_flash_attn_transpose_out_token_Bytes,
                        2, sizeof(PushTranspose), pipe_tout_token_, err_out)) {
        Shutdown();
        return false;
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = 256;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 128;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        err_out = "vkCreateDescriptorPool failed";
        Shutdown();
        return false;
    }

    VkDescriptorSetLayout layouts[8] = {
        pipe_tin_.dsl, pipe_tin_.dsl, pipe_tin_.dsl, pipe_attn_.dsl, pipe_attn_rect_.dsl, pipe_tout_.dsl,
        pipe_attn_.dsl, pipe_tout_token_.dsl
    };
    VkDescriptorSet sets[8] = {};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 8;
    dsai.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(device_, &dsai, sets) != VK_SUCCESS) {
        err_out = "vkAllocateDescriptorSets failed";
        Shutdown();
        return false;
    }
    ds_tin_[0] = sets[0];
    ds_tin_[1] = sets[1];
    ds_tin_[2] = sets[2];
    ds_attn_ = sets[3];
    ds_attn_rect_ = sets[4];
    ds_tout_ = sets[5];
    ds_heads_ = sets[6];
    ds_tout_token_ = sets[7];

    VkDescriptorSetLayout tin_token_layouts[3] = {
        pipe_tin_token_.dsl, pipe_tin_token_.dsl, pipe_tin_token_.dsl
    };
    VkDescriptorSet tin_token_sets[3] = {};
    VkDescriptorSetAllocateInfo ttai{};
    ttai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ttai.descriptorPool = desc_pool_;
    ttai.descriptorSetCount = 3;
    ttai.pSetLayouts = tin_token_layouts;
    if (vkAllocateDescriptorSets(device_, &ttai, tin_token_sets) != VK_SUCCESS) {
        err_out = "vkAllocateDescriptorSets(tin token) failed";
        Shutdown();
        return false;
    }
    ds_tin_token_[0] = tin_token_sets[0];
    ds_tin_token_[1] = tin_token_sets[1];
    ds_tin_token_[2] = tin_token_sets[2];

    // Per-view transpose descriptor sets for RunBatchedAttentionFp16. Each set
    // binds a subrange of q_raw_/q_t_ so views stay independent while sharing
    // one FA2 dispatch (H_total = views * H).
    VkDescriptorSetLayout batch_tin_layouts[kMaxBatchViews];
    VkDescriptorSet batch_sets[kMaxBatchViews] = {};
    for (size_t i = 0; i < kMaxBatchViews; ++i) batch_tin_layouts[i] = pipe_tin_.dsl;
    for (size_t b = 0; b < 3; ++b) {
        VkDescriptorSetAllocateInfo bai{};
        bai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        bai.descriptorPool = desc_pool_;
        bai.descriptorSetCount = static_cast<uint32_t>(kMaxBatchViews);
        bai.pSetLayouts = batch_tin_layouts;
        if (vkAllocateDescriptorSets(device_, &bai, batch_sets) != VK_SUCCESS) {
            err_out = "vkAllocateDescriptorSets(batch tin) failed";
            Shutdown();
            return false;
        }
        ds_tin_batch_[b].assign(batch_sets, batch_sets + kMaxBatchViews);
    }
    VkDescriptorSetLayout batch_tin_token_layouts[kMaxBatchViews];
    for (size_t i = 0; i < kMaxBatchViews; ++i) batch_tin_token_layouts[i] = pipe_tin_token_.dsl;
    for (size_t b = 0; b < 3; ++b) {
        VkDescriptorSetAllocateInfo bai{};
        bai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        bai.descriptorPool = desc_pool_;
        bai.descriptorSetCount = static_cast<uint32_t>(kMaxBatchViews);
        bai.pSetLayouts = batch_tin_token_layouts;
        if (vkAllocateDescriptorSets(device_, &bai, batch_sets) != VK_SUCCESS) {
            err_out = "vkAllocateDescriptorSets(batch tin token) failed";
            Shutdown();
            return false;
        }
        ds_tin_token_batch_[b].assign(batch_sets, batch_sets + kMaxBatchViews);
    }
    VkDescriptorSetLayout batch_tout_layouts[kMaxBatchViews];
    for (size_t i = 0; i < kMaxBatchViews; ++i) batch_tout_layouts[i] = pipe_tout_.dsl;
    VkDescriptorSetAllocateInfo bai{};
    bai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    bai.descriptorPool = desc_pool_;
    bai.descriptorSetCount = static_cast<uint32_t>(kMaxBatchViews);
    bai.pSetLayouts = batch_tout_layouts;
    if (vkAllocateDescriptorSets(device_, &bai, batch_sets) != VK_SUCCESS) {
        err_out = "vkAllocateDescriptorSets(batch tout) failed";
        Shutdown();
        return false;
    }
    ds_tout_batch_.assign(batch_sets, batch_sets + kMaxBatchViews);

    VkDescriptorSetLayout batch_tout_token_layouts[kMaxBatchViews];
    for (size_t i = 0; i < kMaxBatchViews; ++i) batch_tout_token_layouts[i] = pipe_tout_token_.dsl;
    VkDescriptorSetAllocateInfo btai{};
    btai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    btai.descriptorPool = desc_pool_;
    btai.descriptorSetCount = static_cast<uint32_t>(kMaxBatchViews);
    btai.pSetLayouts = batch_tout_token_layouts;
    if (vkAllocateDescriptorSets(device_, &btai, batch_sets) != VK_SUCCESS) {
        err_out = "vkAllocateDescriptorSets(batch tout token) failed";
        Shutdown();
        return false;
    }
    ds_tout_token_batch_.assign(batch_sets, batch_sets + kMaxBatchViews);

    ready_ = true;
    OH_LOG_INFO(LOG_APP, "VulkanFlashAttnRunner ready on %{public}s (subgroup=%{public}u, FP16 ALU+Storage ON)",
                props2.properties.deviceName, sg_props.subgroupSize);
    return true;
}

bool VulkanFlashAttnRunner::EnsureCapacity(VkDeviceSize raw_bytes, VkDeviceSize trans_bytes, std::string& err_out) {
    mapped_heads_c_ = mapped_heads_l_ = 0;
    if (raw_bytes <= cap_raw_ && trans_bytes <= cap_trans_) return true;
    cached_kv_valid_ = false;
    vkDeviceWaitIdle(device_);
    if (raw_bytes > cap_raw_) {
        cap_raw_ = 0;  // A partial resize invalidates the previous descriptor bindings.
        if (!CreateBuffer(raw_bytes, MemUsage::HostWrite, q_raw_, err_out) ||
            !CreateBuffer(raw_bytes, MemUsage::HostWrite, k_raw_, err_out) ||
            !CreateBuffer(raw_bytes, MemUsage::HostWrite, v_raw_, err_out) ||
            !CreateBuffer(raw_bytes, MemUsage::HostReadCached, o_raw_, err_out)) {
            return false;
        }
        cap_raw_ = raw_bytes;
        BindBuffers(ds_heads_, {&q_raw_, &k_raw_, &v_raw_, &o_raw_});
        OH_LOG_INFO(LOG_APP, "Vulkan FA2 buffers cap_raw=%{public}llu o_raw(cached=%{public}d,coherent=%{public}d) q_raw(cached=%{public}d,coherent=%{public}d)",
                    static_cast<unsigned long long>(cap_raw_), o_raw_.cached ? 1 : 0, o_raw_.coherent ? 1 : 0,
                    q_raw_.cached ? 1 : 0, q_raw_.coherent ? 1 : 0);
    }
    if (trans_bytes > cap_trans_) {
        cap_trans_ = 0;
        if (!CreateBuffer(trans_bytes, MemUsage::DeviceLocal, q_t_, err_out) ||
            !CreateBuffer(trans_bytes, MemUsage::DeviceLocal, k_t_, err_out) ||
            !CreateBuffer(trans_bytes, MemUsage::DeviceLocal, v_t_, err_out) ||
            !CreateBuffer(trans_bytes, MemUsage::DeviceLocal, o_t_, err_out)) {
            return false;
        }
        cap_trans_ = trans_bytes;
    }
    if (!cap_trans_) return true;  // No temporary device buffers on a heads-only runner.
    BindBuffers(ds_tin_[0], {&q_raw_, &q_t_});
    BindBuffers(ds_tin_[1], {&k_raw_, &k_t_});
    BindBuffers(ds_tin_[2], {&v_raw_, &v_t_});
    BindBuffers(ds_tin_token_[0], {&q_raw_, &q_t_});
    BindBuffers(ds_tin_token_[1], {&k_raw_, &k_t_});
    BindBuffers(ds_tin_token_[2], {&v_raw_, &v_t_});
    BindBuffers(ds_attn_,      {&q_t_, &k_t_, &v_t_, &o_t_});
    BindBuffers(ds_attn_rect_, {&q_t_, &k_t_, &v_t_, &o_t_});
    BindBuffers(ds_tout_,      {&o_t_, &o_raw_});
    BindBuffers(ds_tout_token_, {&o_t_, &o_raw_});
    return true;
}

bool VulkanFlashAttnRunner::MapAttentionFp16(size_t C, size_t L, uint16_t*& q, uint16_t*& k,
        uint16_t*& v, uint16_t*& context, std::string& err_out, bool head_major) {
    if (!ready_ || !C || C%64 || !L || C>UINT32_MAX || L>UINT32_MAX-63 ||
        C>UINT32_MAX/((L+63u)&~size_t(63))) {
        err_out="Invalid mapped attention dimensions";
        return false;
    }
    const auto row_bytes=VkDeviceSize(C)*sizeof(uint16_t);
    const auto padded_bytes=row_bytes*((L+63u)&~size_t(63));
    if (!EnsureCapacity(head_major?padded_bytes:row_bytes*L,head_major?0:padded_bytes,err_out))
        return false;
    if (head_major) {
        mapped_heads_c_ = C;
        mapped_heads_l_ = L;
    }
    cached_kv_valid_=false;
    q=static_cast<uint16_t*>(q_raw_.mapped);
    k=static_cast<uint16_t*>(k_raw_.mapped);
    v=static_cast<uint16_t*>(v_raw_.mapped);
    context=static_cast<uint16_t*>(o_raw_.mapped);
    return true;
}

bool VulkanFlashAttnRunner::RunAttentionGroupFp16(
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
    SubTimings* out_sub,
    bool head_major,
    bool token_major_out,
    bool token_major_in) {
    if (!ready_ || !C || (C % 64u) != 0 || !L_per_view || !views ||
        (token_major_in && (head_major || views != 1)) ||
        L_per_view > (UINT32_MAX-63u)/views ||
        C > UINT32_MAX/((L_per_view*views+63u)&~size_t(63)) ||
        q_ptrs.size()!=views || k_ptrs.size()!=views || v_ptrs.size()!=views ||
        ctx_ptrs.size()!=views) {
        err_out = "Invalid FlashAttention params or runner not ready";
        return false;
    }
    cached_kv_valid_ = false;
    const uint32_t H = static_cast<uint32_t>(C / 64u);
    const uint32_t L = static_cast<uint32_t>(L_per_view * views);
    const uint32_t L_pad = ((L + 63u) / 64u) * 64u;
    const VkDeviceSize raw_bytes = static_cast<VkDeviceSize>(C) * L * sizeof(uint16_t);
    const VkDeviceSize padded_bytes = static_cast<VkDeviceSize>(C) * L_pad * sizeof(uint16_t);
    const VkDeviceSize trans_bytes = static_cast<VkDeviceSize>(H) * L_pad * 64u * sizeof(uint16_t);

    // Check the lease before any resize can invalidate caller pointers.
    if (head_major) {
        if (views != 1 || C != mapped_heads_c_ || L != mapped_heads_l_ ||
            q_ptrs[0] != q_raw_.mapped || k_ptrs[0] != k_raw_.mapped ||
            v_ptrs[0] != v_raw_.mapped || ctx_ptrs[0] != o_raw_.mapped) {
            err_out = "Expected matching head-major Q/K/V/O mapping";
            return false;
        }
    } else {
        if (mapped_heads_c_ && (q_ptrs[0] == q_raw_.mapped || k_ptrs[0] == k_raw_.mapped ||
                                v_ptrs[0] == v_raw_.mapped || ctx_ptrs[0] == o_raw_.mapped)) {
            err_out = "Head-major mapping used as channel-major";
            return false;
        }
        if (!EnsureCapacity(raw_bytes, trans_bytes, err_out)) return false;
    }

    const double t0 = NowMs();

    // 1. Copy Q, K, V directly into HOST_VISIBLE Vulkan SSBOs (zero extra staging!)
    auto* dq = static_cast<uint16_t*>(q_raw_.mapped);
    auto* dk = static_cast<uint16_t*>(k_raw_.mapped);
    auto* dv = static_cast<uint16_t*>(v_raw_.mapped);
    const bool direct = views == 1 && q_ptrs[0] == dq && k_ptrs[0] == dk &&
                        v_ptrs[0] == dv && ctx_ptrs[0] == o_raw_.mapped;
    if (!direct)
        copies_.upload(C, L_per_view, L_per_view, q_ptrs, k_ptrs, v_ptrs, dq, dk, dv, false, false);

    const VkDeviceSize io_bytes = head_major ? padded_bytes : raw_bytes;
    if (!FlushRange(q_raw_, io_bytes) || !FlushRange(k_raw_, io_bytes) || !FlushRange(v_raw_, io_bytes)) {
        err_out="FlashAttention input flush failed";
        return false;
    }

    const double t1 = NowMs();
    // 2. One submission: FA2 only for head-major, otherwise 3 transposes + FA2 + transpose.
    if (vkResetCommandBuffer(cmd_buf_, 0) != VK_SUCCESS) {
        err_out = "FlashAttention command buffer reset failed";
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &bi) != VK_SUCCESS) {
        err_out = "FlashAttention command recording failed";
        return false;
    }

    const PushTranspose pc_t{H, L, L_pad, 0u};
    const uint32_t t_gx = (L_pad + 15u) / 16u;
    const uint32_t t_gy = 4u;  // 64 / 16
    const Pipe &tin = token_major_in ? pipe_tin_token_ : pipe_tin_;
    const uint32_t tin_gx = token_major_in ? 1u : t_gx;
    const uint32_t tin_gy = token_major_in ? (L_pad + 7u) / 8u : t_gy;

    VkMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    if (!head_major) {
        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, tin.pipe);
        vkCmdPushConstants(cmd_buf_, tin.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_t), &pc_t);
        for (int i = 0; i < 3; ++i) {
            const VkDescriptorSet ds = token_major_in ? ds_tin_token_[i] : ds_tin_[i];
            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, tin.pl, 0, 1, &ds, 0, nullptr);
            vkCmdDispatch(cmd_buf_, tin_gx, tin_gy, H);
        }

        vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);
    }

    const PushFlashAttn pc_fa{H, L, L_pad, scale};
    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_.pipe);
    vkCmdPushConstants(cmd_buf_, pipe_attn_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_fa), &pc_fa);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_.pl, 0, 1,
                            head_major ? &ds_heads_ : &ds_attn_, 0, nullptr);
    vkCmdDispatch(cmd_buf_, (L + 63u) / 64u, 1u, H);

    if (!head_major) {
        vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &bar, 0, nullptr, 0, nullptr);

        const Pipe &tout = token_major_out ? pipe_tout_token_ : pipe_tout_;
        const VkDescriptorSet tout_ds = token_major_out ? ds_tout_token_ : ds_tout_;
        vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, tout.pipe);
        vkCmdPushConstants(cmd_buf_, tout.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_t), &pc_t);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, tout.pl, 0, 1, &tout_ds, 0, nullptr);
        if (token_major_out) {
            vkCmdDispatch(cmd_buf_, 1u, (L + 7u) / 8u, H);
        } else {
            vkCmdDispatch(cmd_buf_, t_gx, t_gy, H);
        }
    }

    VkMemoryBarrier host_bar{};
    host_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host_bar, 0, nullptr, 0, nullptr);

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS ||
        vkResetFences(device_, 1, &fence_) != VK_SUCCESS) {
        err_out = "FlashAttention command completion or fence reset failed";
        return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;
    VkResult vr = vkQueueSubmit(queue_, 1, &si, fence_);
    if (vr != VK_SUCCESS) {
        err_out = "vkQueueSubmit(FlashAttn) failed (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }
    // The software Vulkan regression test can take minutes for L=7850.
#if defined(HD896_TEST_LAVAPIPE) && !defined(__OHOS__)
    constexpr uint64_t timeout_seconds = 600;
#else
    constexpr uint64_t timeout_seconds = 30;
#endif
    vr = vkWaitForFences(device_, 1, &fence_, VK_TRUE, timeout_seconds * 1000000000ULL);
    if (vr != VK_SUCCESS) {
        ready_ = false;  // Never reuse potentially in-flight mappings. Shutdown waits idle.
        err_out = "vkWaitForFences(FlashAttn) failed/timeout (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }

    const double t2 = NowMs();
    if (!InvalidateRange(o_raw_, head_major ? padded_bytes : raw_bytes)) {
        err_out="FlashAttention output invalidate failed";
        return false;
    }

    // 3. Copy result back out of dedicated HOST_CACHED o_raw_
    const auto* d_out = static_cast<const uint16_t*>(o_raw_.mapped);
    if (!direct) copies_.download(C, L_per_view, d_out, ctx_ptrs);

    const double t3 = NowMs();
    if (out_gpu_ms) *out_gpu_ms = t3 - t0;
    if (out_sub) {
        out_sub->copy_in_ms = t1 - t0;
        out_sub->gpu_ms = t2 - t1;
        out_sub->copy_out_ms = t3 - t2;
    }
    return true;
}

bool VulkanFlashAttnRunner::RunBatchedAttentionFp16(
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
    SubTimings* out_sub,
    bool token_major_in) {
    if (!ready_ || !C || (C % 64u) != 0 || !L || !batch_views ||
        batch_views > kMaxBatchViews ||
        q_ptrs.size() != batch_views || k_ptrs.size() != batch_views ||
        v_ptrs.size() != batch_views || ctx_ptrs.size() != batch_views) {
        err_out = "Invalid batched FlashAttention params or runner not ready";
        return false;
    }
    const size_t H = C / 64u;
    const size_t L_pad = (L + 63u) & ~size_t(63u);
    const VkDeviceSize raw_view = static_cast<VkDeviceSize>(C) * L * sizeof(uint16_t);
    const VkDeviceSize raw_stride = AlignUp(raw_view, 256u);
    const VkDeviceSize trans_view = static_cast<VkDeviceSize>(H) * L_pad * 64u * sizeof(uint16_t);
    const VkDeviceSize trans_stride = AlignUp(trans_view, 256u);
    if (!EnsureCapacity(raw_stride * batch_views, trans_stride * batch_views, err_out)) return false;
    BindBatchBuffers(C, L, batch_views);
    cached_kv_valid_ = false;

    const double t0 = NowMs();
    auto* dq = static_cast<uint16_t*>(q_raw_.mapped);
    auto* dk = static_cast<uint16_t*>(k_raw_.mapped);
    auto* dv = static_cast<uint16_t*>(v_raw_.mapped);
    const VkDeviceSize raw_view_elems = raw_stride / sizeof(uint16_t);
    for (size_t v = 0; v < batch_views; ++v) {
        std::memcpy(dq + v * raw_view_elems, q_ptrs[v], static_cast<size_t>(raw_view));
        std::memcpy(dk + v * raw_view_elems, k_ptrs[v], static_cast<size_t>(raw_view));
        std::memcpy(dv + v * raw_view_elems, v_ptrs[v], static_cast<size_t>(raw_view));
    }
    const VkDeviceSize io_bytes = (batch_views - 1) * raw_stride + raw_view;
    if (!FlushRange(q_raw_, io_bytes) || !FlushRange(k_raw_, io_bytes) || !FlushRange(v_raw_, io_bytes)) {
        err_out = "Batched FlashAttention input flush failed";
        return false;
    }

    const double t1 = NowMs();
    if (vkResetCommandBuffer(cmd_buf_, 0) != VK_SUCCESS) {
        err_out = "Batched FlashAttention command buffer reset failed";
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd_buf_, &bi) != VK_SUCCESS) {
        err_out = "Batched FlashAttention command recording failed";
        return false;
    }

    const PushTranspose pc_t{
        static_cast<uint32_t>(H), static_cast<uint32_t>(L),
        static_cast<uint32_t>(L_pad), 0u};
    const uint32_t t_gx = static_cast<uint32_t>((L_pad + 15u) / 16u);
    const uint32_t t_gy = 4u;
    VkMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    const Pipe &tin = token_major_in ? pipe_tin_token_ : pipe_tin_;
    const uint32_t tin_gx = token_major_in ? 1u : t_gx;
    const uint32_t tin_gy = token_major_in ? static_cast<uint32_t>((L_pad + 7u) / 8u) : t_gy;
    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, tin.pipe);
    vkCmdPushConstants(cmd_buf_, tin.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_t), &pc_t);
    for (size_t v = 0; v < batch_views; ++v) {
        for (int i = 0; i < 3; ++i) {
            VkDescriptorSet ds = token_major_in
                ? ds_tin_token_batch_[static_cast<size_t>(i)][v]
                : ds_tin_batch_[static_cast<size_t>(i)][v];
            vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, tin.pl,
                                    0, 1, &ds, 0, nullptr);
            vkCmdDispatch(cmd_buf_, tin_gx, tin_gy, static_cast<uint32_t>(H));
        }
    }
    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &bar, 0, nullptr, 0, nullptr);

    const uint32_t H_total = static_cast<uint32_t>(H * batch_views);
    const PushFlashAttn pc_fa{H_total, static_cast<uint32_t>(L), static_cast<uint32_t>(L_pad), scale};
    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_.pipe);
    vkCmdPushConstants(cmd_buf_, pipe_attn_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_fa), &pc_fa);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_.pl,
                            0, 1, &ds_attn_, 0, nullptr);
    vkCmdDispatch(cmd_buf_, static_cast<uint32_t>((L + 63u) / 64u), 1u, H_total);
    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &bar, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tout_token_.pipe);
    vkCmdPushConstants(cmd_buf_, pipe_tout_token_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_t), &pc_t);
    for (size_t v = 0; v < batch_views; ++v) {
        VkDescriptorSet ds = ds_tout_token_batch_[v];
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tout_token_.pl,
                                0, 1, &ds, 0, nullptr);
        vkCmdDispatch(cmd_buf_, 1u, static_cast<uint32_t>((L + 7u) / 8u), static_cast<uint32_t>(H));
    }

    VkMemoryBarrier host_bar{};
    host_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host_bar, 0, nullptr, 0, nullptr);

    if (vkEndCommandBuffer(cmd_buf_) != VK_SUCCESS ||
        vkResetFences(device_, 1, &fence_) != VK_SUCCESS) {
        err_out = "Batched FlashAttention command completion or fence reset failed";
        return false;
    }
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;
    VkResult vr = vkQueueSubmit(queue_, 1, &si, fence_);
    if (vr != VK_SUCCESS) {
        err_out = "vkQueueSubmit(batched FlashAttn) failed (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }
#if defined(HD896_TEST_LAVAPIPE) && !defined(__OHOS__)
    constexpr uint64_t timeout_seconds = 600;
#else
    constexpr uint64_t timeout_seconds = 30;
#endif
    vr = vkWaitForFences(device_, 1, &fence_, VK_TRUE, timeout_seconds * 1000000000ULL);
    if (vr != VK_SUCCESS) {
        ready_ = false;
        err_out = "vkWaitForFences(batched FlashAttn) failed/timeout (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }

    const double t2 = NowMs();
    if (!InvalidateRange(o_raw_, io_bytes)) {
        err_out = "Batched FlashAttention output invalidate failed";
        return false;
    }
    const auto* d_out = static_cast<const uint16_t*>(o_raw_.mapped);
    for (size_t v = 0; v < batch_views; ++v) {
        std::memcpy(ctx_ptrs[v], d_out + v * raw_view_elems, static_cast<size_t>(raw_view));
    }

    const double t3 = NowMs();
    if (out_gpu_ms) *out_gpu_ms = t3 - t0;
    if (out_sub) {
        out_sub->copy_in_ms = t1 - t0;
        out_sub->gpu_ms = t2 - t1;
        out_sub->copy_out_ms = t3 - t2;
    }
    return true;
}


bool VulkanFlashAttnRunner::RunRectAttentionGroupFp16(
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
    SubTimings* out_sub) {
    return RunRectAttentionGroupFp16Split(
        C, L_q_per_view, L_kv_per_view, views, views, scale,
        /*reuse_kv=*/false, /*kv_gen_id=*/0,
        q_ptrs, k_ptrs, v_ptrs, ctx_ptrs, out_gpu_ms, err_out, out_sub);
}

bool VulkanFlashAttnRunner::RunRectAttentionGroupFp16Split(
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
    SubTimings* out_sub) {
    if (!ready_ || !C || (C % 64u) != 0 || q_views == 0 || kv_views == 0 ||
        L_q_per_view == 0 || L_kv_per_view == 0 ||
        L_q_per_view > (UINT32_MAX - 63u) / q_views || L_kv_per_view > (UINT32_MAX - 63u) / kv_views ||
        C > UINT32_MAX / ((L_q_per_view * q_views + 63u) & ~size_t(63)) ||
        C > UINT32_MAX / ((L_kv_per_view * kv_views + 63u) & ~size_t(63)) ||
        q_ptrs.size() != q_views || ctx_ptrs.size() != q_views) {
        cached_kv_valid_ = false;
        err_out = "Invalid split rect FlashAttention params or runner not ready";
        return false;
    }
    const uint32_t H = static_cast<uint32_t>(C / 64u);
    const uint32_t L_q = static_cast<uint32_t>(L_q_per_view * q_views);
    const uint32_t L_kv = static_cast<uint32_t>(L_kv_per_view * kv_views);
    const uint32_t L_q_pad = ((L_q + 63u) / 64u) * 64u;
    const uint32_t L_kv_pad = ((L_kv + 63u) / 64u) * 64u;
    const VkDeviceSize raw_q_bytes = static_cast<VkDeviceSize>(C) * L_q * sizeof(uint16_t);
    const VkDeviceSize raw_kv_bytes = static_cast<VkDeviceSize>(C) * L_kv * sizeof(uint16_t);
    const VkDeviceSize trans_q_bytes = static_cast<VkDeviceSize>(H) * L_q_pad * 64u * sizeof(uint16_t);
    const VkDeviceSize trans_kv_bytes = static_cast<VkDeviceSize>(H) * L_kv_pad * 64u * sizeof(uint16_t);

    if (!EnsureCapacity(std::max(raw_q_bytes, raw_kv_bytes), std::max(trans_q_bytes, trans_kv_bytes), err_out)) {
        cached_kv_valid_ = false;
        return false;
    }

    const bool skip_kv = reuse_kv && kv_gen_id != 0 && cached_kv_valid_ &&
                         cached_kv_H_ == H && cached_kv_L_ == L_kv && cached_kv_gen_ == kv_gen_id;
    if (!skip_kv && (k_ptrs.size() != kv_views || v_ptrs.size() != kv_views)) {
        cached_kv_valid_ = false;
        err_out = "Split rect FlashAttention missing K/V pointers on cache miss";
        return false;
    }

    const double t0 = NowMs();
    auto* dq = static_cast<uint16_t*>(q_raw_.mapped);
    copies_.upload(C, L_q_per_view, L_kv_per_view, q_ptrs, k_ptrs, v_ptrs, dq,
                   static_cast<uint16_t*>(k_raw_.mapped), static_cast<uint16_t*>(v_raw_.mapped), skip_kv, true);

    auto flush_if_needed = [&](const Buf& b) {
        if (!b.coherent) {
            VkMappedMemoryRange mr{};
            mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            mr.memory = b.mem;
            mr.offset = 0;
            mr.size = VK_WHOLE_SIZE;
            vkFlushMappedMemoryRanges(device_, 1, &mr);
        }
    };
    flush_if_needed(q_raw_);
    if (!skip_kv) {
        flush_if_needed(k_raw_);
        flush_if_needed(v_raw_);
    }

    const double t1 = NowMs();
    vkResetCommandBuffer(cmd_buf_, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd_buf_, &bi);

    const PushTranspose pc_tq{H, L_q, L_q_pad, 0u};
    const PushTranspose pc_tkv{H, L_kv, L_kv_pad, 0u};
    const uint32_t tq_gx = (L_q_pad + 15u) / 16u;
    const uint32_t tkv_gx = (L_kv_pad + 15u) / 16u;
    const uint32_t t_gy = 4u;

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tin_.pipe);
    vkCmdPushConstants(cmd_buf_, pipe_tin_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_tq), &pc_tq);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tin_.pl, 0, 1, &ds_tin_[0], 0, nullptr);
    vkCmdDispatch(cmd_buf_, tq_gx, t_gy, H);

    if (!skip_kv) {
        vkCmdPushConstants(cmd_buf_, pipe_tin_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_tkv), &pc_tkv);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tin_.pl, 0, 1, &ds_tin_[1], 0, nullptr);
        vkCmdDispatch(cmd_buf_, tkv_gx, t_gy, H);
        vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tin_.pl, 0, 1, &ds_tin_[2], 0, nullptr);
        vkCmdDispatch(cmd_buf_, tkv_gx, t_gy, H);
    }

    VkMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &bar, 0, nullptr, 0, nullptr);

    const PushFlashAttnRect pc_fa{H, L_q, L_q_pad, L_kv, L_kv_pad, scale};
    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_rect_.pipe);
    vkCmdPushConstants(cmd_buf_, pipe_attn_rect_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_fa), &pc_fa);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_attn_rect_.pl, 0, 1, &ds_attn_rect_, 0, nullptr);
    vkCmdDispatch(cmd_buf_, (L_q + 63u) / 64u, 1u, H);

    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &bar, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tout_.pipe);
    vkCmdPushConstants(cmd_buf_, pipe_tout_.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_tq), &pc_tq);
    vkCmdBindDescriptorSets(cmd_buf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_tout_.pl, 0, 1, &ds_tout_, 0, nullptr);
    vkCmdDispatch(cmd_buf_, tq_gx, t_gy, H);

    VkMemoryBarrier host_bar{};
    host_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd_buf_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host_bar, 0, nullptr, 0, nullptr);

    vkEndCommandBuffer(cmd_buf_);

    if (!skip_kv) cached_kv_valid_ = false;
    vkResetFences(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;
    VkResult vr = vkQueueSubmit(queue_, 1, &si, fence_);
    if (vr != VK_SUCCESS) {
        cached_kv_valid_ = false;
        err_out = "vkQueueSubmit(RectFlashAttn) failed (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }
    vr = vkWaitForFences(device_, 1, &fence_, VK_TRUE, 30ULL * 1000000000ULL);
    if (vr != VK_SUCCESS) {
        cached_kv_valid_ = false;
        err_out = "vkWaitForFences(RectFlashAttn) failed/timeout (" + std::to_string(static_cast<int>(vr)) + ")";
        return false;
    }
    if (kv_gen_id != 0) {
        cached_kv_valid_ = true;
        cached_kv_H_ = H;
        cached_kv_L_ = L_kv;
        cached_kv_gen_ = kv_gen_id;
    }

    const double t2 = NowMs();
    if (!o_raw_.coherent) {
        VkMappedMemoryRange mr{};
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = o_raw_.mem;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(device_, 1, &mr);
    }

    const auto* d_out = static_cast<const uint16_t*>(o_raw_.mapped);
    copies_.download(C, L_q_per_view, d_out, ctx_ptrs);

    const double t3 = NowMs();
    if (out_gpu_ms) *out_gpu_ms = t3 - t0;
    if (out_sub) {
        out_sub->copy_in_ms = t1 - t0;
        out_sub->gpu_ms = t2 - t1;
        out_sub->copy_out_ms = t3 - t2;
    }
    return true;
}

}  // namespace prism_studio
