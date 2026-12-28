// B005（FineSplat 2Xplat 外观分支，Kirin 9050 专用 .omc）端侧基准与数值比对。
//
// 手机端单 .omc 鉴权上限 ≈192 MiB（实测 192 过 / 200 MiB 失败），整图 505 MB 拆成 6 段，
// 由本文件在 CPU 侧串起来（段间中间张量 memcpy）。分段定义与 finesplat/98_export_b005_k9050.py
// 的 PART_SPECS 一致：
//   p0: image,fxfycxcy,c2w      -> x1, s1
//   p1: x1,fxfycxcy,c2w         -> x2, s2
//   p2: x2,fxfycxcy,c2w         -> x3
//   p3: x3,fxfycxcy,c2w         -> s3
//   p4: s2,s3                   -> r2out
//   p5: r2out,s1,fxfycxcy,c2w   -> xyz, feature, scale, rotation, opacity（未激活）
// 测试向量由 98 号写出（raw fp32），通过 rawfile/bundle 解压到 files/b005/。
#include <unistd.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "gs_npu_common.h"
#include "gs_ar_capture.h"  // ArOverlapDrainAndReleaseAllModels（释放前端/采集 worker 持有的 NPU 模型）
#include "gs_frontend.h"   // ReadFrontendPosesPayload（采集前端的 10 视角位姿 + K504）
#include "gs_ply.h"        // GaussianSplat / WriteGaussianPly / WriteSceneJson
#include "gs_renderer.h"   // ViewerNotifyTierReady（逐段进度回调给界面）
#include "vk_fa2/vk_flash_attn.h"  // 同事的 Maleoon 955 Vulkan FP16 FlashAttention-2（GPU 注意力模式）

#include <napi/native_api.h>
#include <hilog/log.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <deque>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <sys/stat.h>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#undef LOG_DOMAIN
#undef LOG_TAG
#define LOG_DOMAIN 0x3200
#define LOG_TAG "B005Bench"

namespace loopgs {
namespace {

enum SrcType { SRC_FILE, SRC_PREV, SRC_FILE_SLICE, SRC_PREV_SLICE, SRC_STORE };
struct Src {
    SrcType type;
    const char *file;  // SRC_FILE: files/b005/<file>；SRC_STORE: store 里的键
    int prevPart;      // SRC_PREV: 第几段的第几个输出
    int prevOut;
    int views;         // *_SLICE: 按 dim0 切成 views 份，每次喂第 v 份（DPT 段按单视角跑，省 NPU 特征图内存）
};
struct PartSpec {
    std::string omc;
    std::vector<Src> inputs;
    std::vector<const char *> outNames;
    bool perView = false;
    // 批量 NPU 段（Stage-2=2、Stage-3=5）：一次调用处理 batchViews 个视角，共 kViews/batchViews 次。
    // 与 perView 互斥；0 表示整批/单次。
    int batchViews = 0;
    // GPU 注意力步（omc 为空）：取 store 里的 q,k,v（token-major [views,L,C] FP16，C=heads·64）→ Vulkan FA2 → ctx（[views,L,C] FP16）
    bool gpu = false;
    int gpuHeads = 0;
    int gpuL = 0;
    int gpuViews = 0;
    // q/k/v 在 store 中每块已拼好的视角数：1=逐视角 [10,Lv,C]；2=Stage-2 PRoPE [5,2Lv,C]；5=Stage-3 PRoPE [2,5Lv,C]
    int gpuPack = 1;
    // CPU 高斯解码步（omc 为空）：store["g_raw"]（DPT raw [views,h1²,368] fp32）→ 五元组
    // （像素重排 + tanh/射线/scale/opacity；替代旧 p5 图内的 0213 permute 与 CPU 子图）
    bool dptDecode = false;
};

// ---- FP32 ↔ FP16（round-to-nearest-even），GPU 注意力步的 CPU 侧转换 ----
static inline uint16_t F32ToF16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);          // inf
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);                 // 下溢为 0
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t half = mant >> shift;
        if (((mant >> (shift - 1)) & 1u) && ((half & 0x3ffu) != 0x3ffu)) half++;  // RNE
        return static_cast<uint16_t>(sign | half);
    }
    uint16_t half = static_cast<uint16_t>((exp << 10) | (mant >> 13));
    if ((mant >> 12) & 1u && (half & 0x3ffu) != 0x3ffu) half++;
    return static_cast<uint16_t>(sign | half);
}

static inline float F16ToF32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) { x = sign; }
        else {  // 次正规
            int e = -1;
            uint32_t m = mant;
            do { m <<= 1; e++; } while ((m & 0x400u) == 0);
            x = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// ---- 大块内存多线程 memcpy（同事 nnrt_segment.cpp 的 MemcpyPool 思路：ION 张量 >= 2 MiB 的拷入/拷出用 4 路并行，
// 单线程 memcpy 到 ION 只有几百 MB/s，整链搬运要 2.6 s；并行后约 0.5 s）。小块仍走 std::memcpy（线程同步开销不划算）。
class MemcpyPool {
public:
    static MemcpyPool &Instance() {
        static MemcpyPool inst;
        return inst;
    }
    void Copy(void *dst, const void *src, size_t n) {
        if (n < kMinBytes) {
            std::memcpy(dst, src, n);
            return;
        }
        EnsureWorkers();
        {
            std::lock_guard<std::mutex> lk(mu_);
            dst_ = static_cast<uint8_t *>(dst);
            src_ = static_cast<const uint8_t *>(src);
            bytes_ = n;
            chunk_ = (n + kWorkers - 1) / kWorkers;
            done_ = 0;
            gen_++;
        }
        cv_.notify_all();
        RunChunk(0);   // 调用线程自己干一份
        std::unique_lock<std::mutex> lk(mu_);
        doneCv_.wait(lk, [this] { return done_ == kWorkers - 1; });
    }

private:
    static constexpr size_t kMinBytes = 2u << 20;
    static constexpr size_t kWorkers = 4;
    void RunChunk(size_t w) {
        const size_t off = w * chunk_;
        if (off < bytes_) std::memcpy(dst_ + off, src_ + off, std::min(chunk_, bytes_ - off));
    }
    void Worker(size_t w) {
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                RunChunk(w);
                ++done_;
                doneCv_.notify_all();
            }
        }
    }
    void EnsureWorkers() {
        if (ready_) return;
        for (size_t w = 1; w < kWorkers; ++w) std::thread(&MemcpyPool::Worker, this, w).detach();
        ready_ = true;
    }
    std::mutex mu_;
    std::condition_variable cv_, doneCv_;
    uint8_t *dst_ = nullptr;
    const uint8_t *src_ = nullptr;
    size_t bytes_ = 0, chunk_ = 0, done_ = 0;
    uint64_t gen_ = 0;
    bool ready_ = false;
};

// 2026-12-24 实测：4 线程并行拷 ION 张量比单线程 memcpy 更慢（搬运 2.6 s → 4.4 s），先退回单线程，线程池代码保留
static inline void MemcpyMt(void *dst, const void *src, size_t n) { std::memcpy(dst, src, n); }

// NPU/GPU 流水：NNRt 只能由主线程串行调用，Vulkan runner 则由独立线程独占。
// 主线程在 NPU 跑下一视角/下一组时把已算好的 q/k/v 指针交给这里，GPU 完成后直接写回
// store["ctx"] 的不重叠切片；依赖该切片的 NPU 段在运行前等待对应 job。
class AsyncGpuAttentionWorker {
public:
    struct Job {
        size_t C = 0;
        size_t L = 0;
        float scale = 0.125f;
        const uint16_t *q = nullptr;
        const uint16_t *k = nullptr;
        const uint16_t *v = nullptr;
        uint16_t *ctx = nullptr;          // [L, C] FP16，写入调用方预分配的 ctx 切片
        size_t batchViews = 1;            // >1: independent views packed as extra heads
        std::vector<const uint16_t *> qs;
        std::vector<const uint16_t *> ks;
        std::vector<const uint16_t *> vs;
        std::vector<uint16_t *> ctxs;
        std::vector<uint16_t> qbuf;       // 仅 Stage-3 PRoPE 拼接时拥有
        std::vector<uint16_t> kbuf;
        std::vector<uint16_t> vbuf;
        size_t resizeHint = 0;            // 当前 GPU 步的 n·Vw·2，用于进入下一阶段时释放大缓冲
        double ms = 0.0;
        double copyInMs = 0.0;
        double gpuMs = 0.0;
        double copyOutMs = 0.0;
        bool done = false;
        bool ok = false;
        std::string err;
    };
    using JobPtr = std::shared_ptr<Job>;

    AsyncGpuAttentionWorker() {
        thread_ = std::thread([this] { WorkerLoop(); });
    }
    ~AsyncGpuAttentionWorker() { Stop(); }

    JobPtr Submit(JobPtr job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_ || !job) return nullptr;
            queue_.push_back(job);
        }
        cv_.notify_one();
        return job;
    }

    bool Wait(const JobPtr &job, std::string &err) {
        std::unique_lock<std::mutex> lk(mu_);
        doneCv_.wait(lk, [&] { return job->done || stop_; });
        if (!job->done) { err = "GPU worker stopped"; return false; }
        err = job->err;
        return job->ok;
    }

    bool WaitAll(std::string &err) {
        std::unique_lock<std::mutex> lk(mu_);
        doneCv_.wait(lk, [&] { return queue_.empty() && !busy_; });
        if (!lastErr_.empty()) { err = lastErr_; return false; }
        return true;
    }

    void Stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
        }
        cv_.notify_all();
        doneCv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    void WorkerLoop() {
        for (;;) {
            JobPtr job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_) break;
                job = std::move(queue_.front());
                queue_.pop_front();
                busy_ = true;
            }
            RunJob(*job);
            {
                std::lock_guard<std::mutex> lk(mu_);
                job->done = true;
                busy_ = false;
                if (!job->ok && lastErr_.empty()) lastErr_ = job->err;
            }
            doneCv_.notify_all();
        }
        fa2_.Shutdown();
        ready_ = false;
    }

    void RunJob(Job &job) {
        const double wall0 = MonoNowMs();
        std::string e;
        const bool shrink = ready_ && job.resizeHint > 0 && job.resizeHint < capHint_;
        if (shrink) {
            fa2_.Shutdown();
            ready_ = false;
        }
        if (!ready_) {
            if (!fa2_.Init(e)) {
                job.ok = false;
                job.err = "Vulkan FA2 init: " + e;
                job.ms = MonoNowMs() - wall0;
                return;
            }
            ready_ = true;
            capHint_ = job.resizeHint;
            OH_LOG_INFO(LOG_APP, "B005 Vulkan FA2 ready (pipeline resizeHint=%{public}zu MB)",
                        capHint_ >> 20);
        } else if (job.resizeHint > capHint_) {
            capHint_ = job.resizeHint;
        }
        const size_t batch = job.batchViews > 0 ? job.batchViews : 1;
        double ms = 0.0;
        prism_studio::VulkanFlashAttnRunner::SubTimings sub;
        if (batch > 1) {
            if (job.qs.size() != batch || job.ks.size() != batch ||
                job.vs.size() != batch || job.ctxs.size() != batch) {
                job.ok = false;
                job.err = "Batched GPU job pointer count mismatch";
                job.ms = MonoNowMs() - wall0;
                return;
            }
            std::vector<uint16_t *> cp(batch);
            for (size_t v = 0; v < batch; ++v) cp[v] = job.ctxs[v];
            if (!fa2_.RunBatchedAttentionFp16(job.C, job.L, batch, job.scale,
                                              job.qs, job.ks, job.vs, cp,
                                              &ms, e, &sub, /*token_major_in=*/true)) {
                job.ok = false;
                job.err = e;
                job.ms = MonoNowMs() - wall0;
                return;
            }
        } else {
            std::vector<const uint16_t *> qp = {job.q};
            std::vector<const uint16_t *> kp = {job.k};
            std::vector<const uint16_t *> vp = {job.v};
            std::vector<uint16_t *> cp = {job.ctx};
            if (!fa2_.RunAttentionGroupFp16(job.C, job.L, 1, job.scale, qp, kp, vp, cp,
                                            &ms, e, &sub, false, true, true)) {
                job.ok = false;
                job.err = e;
                job.ms = MonoNowMs() - wall0;
                return;
            }
        }
        job.ok = true;
        job.err.clear();
        job.ms = MonoNowMs() - wall0;
        job.copyInMs = sub.copy_in_ms;
        job.gpuMs = sub.gpu_ms;
        job.copyOutMs = sub.copy_out_ms;
    }

    prism_studio::VulkanFlashAttnRunner fa2_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_, doneCv_;
    std::deque<JobPtr> queue_;
    bool stop_ = false;
    bool busy_ = false;
    bool ready_ = false;
    size_t capHint_ = 0;
    std::string lastErr_;
};

const Src FX = {SRC_FILE, "b005_in_fxfycxcy.f32", -1, -1, 1};
const Src C2W = {SRC_FILE, "b005_in_c2w.f32", -1, -1, 1};
const Src FXV = {SRC_FILE_SLICE, "b005_in_fxfycxcy.f32", -1, -1, 10};
const Src C2WV = {SRC_FILE_SLICE, "b005_in_c2w.f32", -1, -1, 10};
const Src IMG = {SRC_FILE_SLICE, "b005_in_image.f32", -1, -1, 10};
// PRoPE 相机投影矩阵 P / P_inv：NPU 上算这两个矩阵会出错（104 号探针），改在 CPU 侧算好放 store
const Src PM = {SRC_STORE, "Pm", -1, -1, 1};
const Src PIM = {SRC_STORE, "Pim", -1, -1, 1};
const Src X1 = {SRC_PREV, nullptr, 0, 0, 1};
const Src S1V = {SRC_PREV_SLICE, nullptr, 0, 1, 10};
const Src X2 = {SRC_PREV, nullptr, 1, 0, 1};
const Src S2V = {SRC_PREV_SLICE, nullptr, 1, 1, 10};
const Src X3A = {SRC_PREV, nullptr, 2, 0, 1};
const Src X3 = {SRC_PREV, nullptr, 3, 0, 1};
const Src X3B = {SRC_PREV, nullptr, 4, 0, 1};
const Src S3V = {SRC_PREV_SLICE, nullptr, 5, 0, 10};
const Src R2 = {SRC_PREV_SLICE, nullptr, 6, 0, 10};

// GPU 注意力模式的链（与 137 号批量导出一致）。相邻 post(i-1)+pre(i) 合并为 mid 段（输出 q/k/v/x），
constexpr int kFastSide = 640;
// stage1 逐视角，stage2 每批 2 视角、stage3 每批 V/2 视角；GPU 步在整批/分组视角上做。
// 链共 31 个注意力段 + DPT：Stage-1 5 项（0..4）、Stage-2 9 项（5..13）、Stage-3 17 项（14..30）、DPT 31+。
// GPU 步的 store 键固定为 q/k/v → ctx；x 为阶段内预分配的残差流缓冲，mid 段按单元原地读写。
static std::vector<PartSpec> MakeChainGpu(int R, int views) {
   const int batch3 = views / 2;
   const std::string s = "b005_k9050_v" + std::to_string(views) + "_r" + std::to_string(R) + "_";
   const int L1 = 4 + (R / 8) * (R / 8);     // stage1 序列长（register + patch token）
   const int L2 = (R / 16) * (R / 16);       // stage2 每视角 token 数
   const int L3 = (R / 32) * (R / 32);       // stage3 每视角 token 数
   std::vector<PartSpec> c;
   auto add = [&](PartSpec p) { c.push_back(std::move(p)); return static_cast<int>(c.size()) - 1; };
   auto pv = [&](const std::string &n, std::vector<Src> in, std::vector<const char *> out) {
       return add(PartSpec{s + n + "_omc.omc", in, out, true});
   };
   auto bt = [&](const std::string &n, std::vector<Src> in, std::vector<const char *> out) {
       return add(PartSpec{s + n + "_omc.omc", in, out, false});
   };
    auto gpu = [&](int heads, int L, int views, int pack = 1) {
       PartSpec g;
       g.gpu = true;
       g.gpuHeads = heads;
       g.gpuL = L;
       g.gpuViews = views;
        g.gpuPack = pack;
       g.outNames = {"ctx"};   // srcBytes 按输出名取 store；不填会在 mid 段喂输入时越界（真机 SIGSEGV）
       return add(g);
   };
    auto bv = [&](int batch, const std::string &n, std::vector<Src> in, std::vector<const char *> out) {
        PartSpec p;
        p.omc = s + n + "_omc.omc";
        p.inputs = std::move(in);
        p.outNames = std::move(out);
        p.batchViews = batch;
        return add(std::move(p));
    };
   auto sl = [views](int part, int out) { return Src{SRC_PREV_SLICE, nullptr, part, out, views}; };   // 逐视角切片
   auto whole = [](int part, int out) { return Src{SRC_PREV, nullptr, part, out, 1}; };
   // ---- stage1（2 块）：tok+pre0 → [GPU] → mid1（post0+pre1）→ [GPU] → end ----
   const int x0 = pv("g_s1_tok_pre0", {{SRC_FILE_SLICE, "raymap", -1, -1, views}}, {"q", "k", "v", "x"});
   int g = gpu(4, L1, views);
   const int s1Mid1 = pv("g_s1_mid1", {sl(g, 0), sl(x0, 3)}, {"q", "k", "v", "x"});
   g = gpu(4, L1, views);
   const int s1 = pv("g_s1_end", {sl(g, 0), sl(s1Mid1, 3)}, {"x1", "s1"});
   (void)s1;
    // Stage 2 以 2 视角为一批，交替处理 V 条单视角序列和 V/2 条双视角序列。
    const Src PMv = {SRC_STORE, "Pm", -1, -1, views}, PIMv = {SRC_STORE, "Pim", -1, -1, views};
   const int x1w = s1;  // x1 整批在 store["x1"]
     const int pre2 = bv(2, "g_s2b_pre0", {sl(x1w, 0), PMv, PIMv}, {"q", "k", "v"});
   (void)pre2;
    g = gpu(8, L2 + 4, views, 1);
     // 每个 Transformer 块 = mid 段（post(i-1)+pre(i) 合并，输出 q/k/v/x）→ GPU 注意力。
     // x 消费者与输出走 _tap/_tap2 两个独立旁路，避免真机 LayerNorm 原地写回污染输出；
     // 阶段开始时预分配 store["x"]，每个 batch 先读 x 切片再写回同一片，省掉 xa/xb 交替。
    int xp = x1w, xo = 0;
    for (int i = 1; i < 4; ++i) {
         const int mid = bv(2, "g_s2b_mid" + std::to_string(i), {sl(g, 0), sl(xp, xo), PMv, PIMv}, {"q", "k", "v", "x"});
        xp = mid;
        xo = 3;
         g = (i % 2 == 1) ? gpu(8, 2 * (L2 + 4), views / 2, 2) : gpu(8, L2 + 4, views, 1);
    }
    const int x2 = bv(2, "g_s2b_end", {sl(g, 0), sl(xp, xo), PMv, PIMv}, {"x2", "s2"});
    (void)x2;
    // Stage 3 以 V/2 视角为一批，全局注意力时拼成一条 V*L3n 序列。
   const int L3n = L3 + 4;
     bv(batch3, "g_s3b_pre0", {sl(x2, 0), PMv, PIMv}, {"q", "k", "v"});
    g = gpu(16, L3n, views, 1);
       xp = x2;
    xo = 0;
    for (int i = 1; i < 8; ++i) {
         const int mid = bv(batch3, "g_s3b_mid" + std::to_string(i), {sl(g, 0), sl(xp, xo), PMv, PIMv}, {"q", "k", "v", "x"});
        xp = mid;
        xo = 3;
         g = (i % 2 == 1) ? gpu(16, views * L3n, 1, batch3) : gpu(16, L3n, views, 1);
    }
    const int s3 = bv(batch3, "g_s3b_end", {sl(g, 0), sl(xp, xo), PMv, PIMv}, {"s3"});
    (void)s3;
   // ---- DPT（单视角循环，与 NPU 链相同）----
   const int p4 = add(PartSpec{s + "p4_dpt_a_v1_omc.omc", {sl(x2, 1), sl(s3, 0)}, {"r2out"}, true});  // DPT 单视角模型：输入按视角切片
   (void)p4;
   if (R == kFastSide || R >= 768) {
       // 快速和高清档：p5 用 136 号截断的纯 DPT raw 段（INT8 编译，无相机输入、无 0213 permute），
       // 像素重排 + 相机/高斯解码在 CPU（dptDecode 步）。
       add(PartSpec{s + "p5_dpt_raw_v1_omc.omc", {sl(p4, 0), sl(s1, 1)}, {"g_raw"}, true});
       PartSpec dec;
       dec.dptDecode = true;
       dec.outNames = {"xyz", "feature", "scale", "rotation", "opacity"};
       add(dec);
   } else {
       add(PartSpec{s + "p5_dpt_b_v1_omc.omc", {sl(p4, 0), sl(s1, 1), {SRC_FILE_SLICE, "b005_in_fxfycxcy.f32", -1, -1, views}, {SRC_FILE_SLICE, "b005_in_c2w.f32", -1, -1, views}},
                         {"xyz", "feature", "scale", "rotation", "opacity"}, true});
   }
   return c;
}
std::vector<PartSpec> MakeChain(int R) {
    const std::string stem = "b005_k9050_v10_r" + std::to_string(R) + "_";
    // ≥384² 时 stage2 拆成 p1a/p1b/p1c/p1d 四段（与 98 号 PART_SPECS_SPLIT_S2 一致；整段 6 块的内存估算超配额）
    const bool splitS2 = R >= 384;
    std::vector<PartSpec> c;
    // p0 单视角模型（stage1 打分矩阵按 10 视角一次性算会超第三方 ION 配额），循环 10 次
    // p0 单视角：输入是 CPU 侧算好的 Plücker raymap（按通道广播乘除在 NPU 单视角形状下会报错）
    c.push_back({stem + "p0_tok_s1_v1_omc.omc", {{SRC_FILE_SLICE, "raymap", -1, -1, 10}}, {"x1", "s1"}, true});
    const int x2Part = splitS2 ? 4 : 1;   // x2 由哪一段产出
    if (splitS2) {
        c.push_back({stem + "p1a_s2_omc.omc", {X1, PM, PIM}, {"x2a"}});
        c.push_back({stem + "p1b_s2_omc.omc", {{SRC_PREV, nullptr, 1, 0, 1}, PM, PIM}, {"x2b"}});
        c.push_back({stem + "p1c_s2_omc.omc", {{SRC_PREV, nullptr, 2, 0, 1}, PM, PIM}, {"x2c"}});
        c.push_back({stem + "p1d_s2_omc.omc", {{SRC_PREV, nullptr, 3, 0, 1}, PM, PIM}, {"x2", "s2"}});
        c.push_back({stem + "p1d_s2_omc.omc", {{SRC_PREV, nullptr, 3, 0, 1}, PM, PIM}, {"x2", "s2"}});
    } else {
        c.push_back({stem + "p1_s2_omc.omc", {X1, PM, PIM}, {"x2", "s2"}});
    }
    const Src X2n = {SRC_PREV, nullptr, x2Part, 0, 1};
    const int x3aPart = x2Part + 1, x3Part = x2Part + 2, x3bPart = x2Part + 3;
    c.push_back({stem + "p2_s3a_omc.omc", {X2n, PM, PIM}, {"x3a"}});
    c.push_back({stem + "p3_s3b_omc.omc", {{SRC_PREV, nullptr, x3aPart, 0, 1}, PM, PIM}, {"x3"}});
    c.push_back({stem + "p3b_s3c_omc.omc", {{SRC_PREV, nullptr, x3Part, 0, 1}, PM, PIM}, {"x3b"}});
    c.push_back({stem + "p3c_s3d_omc.omc", {{SRC_PREV, nullptr, x3bPart, 0, 1}, PM, PIM}, {"s3"}});
    const Src S3Vn = {SRC_PREV_SLICE, nullptr, x2Part + 4, 0, 10};
    const Src R2n = {SRC_PREV_SLICE, nullptr, x2Part + 5, 0, 10};
    c.push_back({stem + "p4_dpt_a_v1_omc.omc", {S2V, S3Vn}, {"r2out"}, true});
    if (R >= 768) {
        c.push_back({stem + "p5_dpt_raw_v1_omc.omc", {R2n, S1V}, {"g_raw"}, true});
        PartSpec dec;
        dec.dptDecode = true;
        dec.outNames = {"xyz", "feature", "scale", "rotation", "opacity"};
        c.push_back(dec);
    } else {
        c.push_back({stem + "p5_dpt_b_v1_omc.omc", {R2n, S1V, FXV, C2WV}, {"xyz", "feature", "scale", "rotation", "opacity"}, true});
    }
    return c;
}
const char *kRefFile = "b005_ref_outputs.f32";
constexpr int kViews = 10;  // 前端与查看器始终用完整的十个相机
constexpr int kFastViews = 10;   // 快速档只降分辨率，不减视角：4 视角会让未输入的中间视角掉约 4 dB（APP_CHANGES §15）

static int InferenceViews(int res) { return res == kFastSide ? kFastViews : kViews; }
static int SourceView(int res, int v) { return res == kFastSide ? (kViews / kFastViews) * v : v; }

struct B005Ctx {
    std::string modelsDir;
    std::string filesDir;
    int warmup = 1;
    int times = 3;
    bool dump = false;  // 把每段输出落到 files/b005/dump_<name>.f32，供 PC 侧 FP32 复算定位
    // 相机接入：从采集产物（workDir/imgs_01.bin + frontend_poses.bin）重建，结果写成 scenes/<id>/scene.ply
    bool recon = false;
    std::string workDir;
    std::string sceneDir;
    std::string sceneName;
    bool gpuAttn = false;     // GPU 注意力模式（同事 Vulkan FA2 路线）
    int res = 256;            // 模型分辨率（决定 omc 文件名、raymap/相机矩阵的归一化尺寸）
    std::string inDir;        // 测试向量目录（相对 filesDir），默认 b005
    double preprocMs = 0.0;
    double startedMs = 0.0;
    std::string result;
    std::string error;
};

struct WorkWrap {
    B005Ctx *ctx;
    napi_deferred deferred;
};

// /proc/meminfo 里的 ION 池用量（kB），拼成 "ionUsed=.. ionCache=.." 便于在 hilog 里看加载前的内存状态
std::string IonSummary() {
    std::ifstream f("/proc/meminfo");
    std::string line, out;
    while (std::getline(f, line)) {
        if (line.rfind("IonTotalUsed:", 0) == 0 || line.rfind("IonTotalCache:", 0) == 0) {
            const size_t sp = line.find(' ');
            const size_t val = line.find_first_of("0123456789");
            if (val != std::string::npos) {
                if (!out.empty()) out += " ";
                out += line.substr(0, sp) + "=" + line.substr(val, line.find(' ', val) - val) + "kB";
            }
        }
    }
    return out.empty() ? "ion=?" : out;
}

bool ReadFileBytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    std::streamoff n = f.tellg();
    if (n <= 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    f.read(reinterpret_cast<char *>(out.data()), n);
    return static_cast<bool>(f);
}

std::string ShapeJson(const NN_TensorDesc *desc) {
    int32_t *shape = nullptr;
    size_t n = 0;
    std::string s = "[";
    if (desc && OH_NNTensorDesc_GetShape(desc, &shape, &n) == OH_NN_SUCCESS) {
        for (size_t i = 0; i < n; ++i) s += (i ? "," : "") + std::to_string(shape[i]);
    }
    return s + "]";
}

struct OutStats {
    size_t n = 0, nans = 0;
    float vmin = INFINITY, vmax = -INFINITY;
    double mean = 0;
    double cos = NAN, mae = NAN;
};

OutStats Analyze(const float *p, size_t n, const float *ref) {
    OutStats s;
    s.n = n;
    double dot = 0, na = 0, nb = 0, ad = 0;
    for (size_t i = 0; i < n; ++i) {
        float v = p[i];
        if (std::isnan(v) || std::isinf(v)) { ++s.nans; continue; }
        s.vmin = std::min(s.vmin, v);
        s.vmax = std::max(s.vmax, v);
        s.mean += v;
        if (ref) {
            dot += static_cast<double>(v) * ref[i];
            na += static_cast<double>(v) * v;
            nb += static_cast<double>(ref[i]) * ref[i];
            ad += std::fabs(static_cast<double>(v) - ref[i]);
        }
    }
    if (s.n > s.nans) s.mean /= static_cast<double>(s.n - s.nans);
    if (ref && na > 0 && nb > 0) {
        s.cos = dot / (std::sqrt(na) * std::sqrt(nb));
        s.mae = ad / static_cast<double>(n);
    }
    return s;
}

// ---- 相机接入：采集产物 → B005 输入（256²，与 100 号 build_b005_device_inputs 的预处理一致）----
//   imgs_01.bin [10,3,W,W] fp32 [0,1]（W = frontend 的 504）；frontend_poses.bin 的 c2w（OpenCV，AR 世界系）与 K504。
//   内参按 256/W 缩放；位姿按 2Xplat _normalize_poses_to_input_frame：转到平均输入相机系，平移按 max|t| 归一。
// 面积滤波下采样：RGB interleaved uint8 → planar [3,R,R] fp32 [0,1]（盒式平均，与原流程 1008→504 的 2×2 平均同口径）
static void DownsampleRgbAreaToPlanar(const uint8_t *rgb, int W, int H, int R, float *dst) {
    const float sx = static_cast<float>(W) / R, sy = static_cast<float>(H) / R;
    for (int c = 0; c < 3; ++c) {
        float *dstC = dst + static_cast<size_t>(c) * R * R;
        for (int y = 0; y < R; ++y) {
            const float y0 = y * sy, y1 = (y + 1) * sy;
            const int iy0 = static_cast<int>(y0), iy1 = std::min(H - 1, static_cast<int>(std::ceil(y1)) - 1);
            for (int x = 0; x < R; ++x) {
                const float x0 = x * sx, x1 = (x + 1) * sx;
                const int ix0 = static_cast<int>(x0), ix1 = std::min(W - 1, static_cast<int>(std::ceil(x1)) - 1);
                double acc = 0.0;
                for (int iy = iy0; iy <= iy1; ++iy) {
                    const float wy = std::min(y1, static_cast<float>(iy + 1)) - std::max(y0, static_cast<float>(iy));
                    for (int ix = ix0; ix <= ix1; ++ix) {
                        const float wx = std::min(x1, static_cast<float>(ix + 1)) - std::max(x0, static_cast<float>(ix));
                        acc += static_cast<double>(rgb[(static_cast<size_t>(iy) * W + ix) * 3u + c]) * static_cast<double>(wx * wy);
                    }
                }
                dstC[y * R + x] = static_cast<float>(acc / (sx * sy * 255.0));
            }
        }
    }
}

bool LoadSceneInputs(B005Ctx *ctx, std::map<std::string, std::vector<uint8_t>> &store,
                     std::vector<uint8_t> &fxbuf, std::vector<uint8_t> &c2wbuf, double &ms, std::string &err) {
    const double t0 = MonoNowMs();
    const int R = ctx->res;   // B005 端侧模型分辨率
    FrontendPosesPayload pl;
    if (!ReadFrontendPosesPayload(ctx->workDir + "/frontend_poses.bin", pl) || pl.magic != kFrontendPosesMagic) {
        err = "读取 frontend_poses.bin 失败（场景尚未完成位姿解算？）";
        return false;
    }
    if (pl.numViews != kViews || pl.numPosed < kViews) {
        err = "位姿视角数不足：" + std::to_string(pl.numPosed) + "/" + std::to_string(kViews);
        return false;
    }
    for (int v = 0; v < kViews; ++v) {
        if (!pl.poseMask[v]) { err = "第 " + std::to_string(v + 1) + " 个视角没有位姿"; return false; }
    }
    store["image"].assign(static_cast<size_t>(InferenceViews(R)) * 3 * R * R * sizeof(float), 0);
    float *out = reinterpret_cast<float *>(store["image"].data());
    int W = pl.width > 0 ? pl.width : 504;
    int H = pl.height > 0 ? pl.height : 504;
    std::vector<uint8_t> imgBytes;
    const bool hasImgs = ReadFileBytes(ctx->workDir + "/imgs_01.bin", imgBytes) &&
                         imgBytes.size() == static_cast<size_t>(kViews) * 3 * W * H * sizeof(float);
    if (!hasImgs) {
        // 回退：原始帧 raw/raw_%04d.rgb（16 字节头 magic,w,h,ch；RGB uint8；按 frontend 的 srcIndices 取视角）→ 面积滤波到 256²
        for (int v = 0; v < InferenceViews(R); ++v) {
            char fn[64];
            std::snprintf(fn, sizeof(fn), "/raw/raw_%04d.rgb", pl.srcIndices[SourceView(R, v)]);
            FILE *fp = std::fopen((ctx->workDir + fn).c_str(), "rb");
            if (!fp) { err = std::string("缺少原始帧：") + fn; return false; }
            struct { uint32_t magic, w, h, ch; } hdr{};
            const bool okHdr = std::fread(&hdr, sizeof(hdr), 1, fp) == 1 && hdr.magic == 0x31424752u && hdr.ch == 3u &&
                                hdr.w > 0 && hdr.h > 0 && hdr.w <= 4096 && hdr.h <= 4096;
            if (!okHdr) { std::fclose(fp); err = std::string("原始帧头无效：") + fn; return false; }
            std::vector<uint8_t> rgb(static_cast<size_t>(hdr.w) * hdr.h * 3u);
            const bool okData = std::fread(rgb.data(), 1, rgb.size(), fp) == rgb.size();
            std::fclose(fp);
            if (!okData) { err = std::string("原始帧读取不全：") + fn; return false; }
            DownsampleRgbAreaToPlanar(rgb.data(), static_cast<int>(hdr.w), static_cast<int>(hdr.h), R,
                                      out + static_cast<size_t>(v) * 3 * R * R);
        }
        OH_LOG_INFO(LOG_APP, "B005 scene inputs: raw frames (area filter) -> %d", R);
    } else {
        // imgs_01.bin [10,3,W,W] fp32 [0,1]：双线性缩放 W×W → R×R（像素中心对齐）
        const float *img = reinterpret_cast<const float *>(imgBytes.data());
        const float scale = static_cast<float>(W) / static_cast<float>(R);
        for (int v = 0; v < InferenceViews(R); ++v) {
        for (int c = 0; c < 3; ++c) {
            const float *src = img + (static_cast<size_t>(SourceView(R, v)) * 3 + c) * W * H;
            float *dst = out + (static_cast<size_t>(v) * 3 + c) * R * R;
            for (int y = 0; y < R; ++y) {
                const float fy = std::min((y + 0.5f) * scale - 0.5f, static_cast<float>(H - 1));
                const int y0 = std::max(0, static_cast<int>(std::floor(fy)));
                const int y1 = std::min(H - 1, y0 + 1);
                const float wy = fy - static_cast<float>(y0);
                for (int x = 0; x < R; ++x) {
                    const float fx = std::min((x + 0.5f) * scale - 0.5f, static_cast<float>(W - 1));
                    const int x0 = std::max(0, static_cast<int>(std::floor(fx)));
                    const int x1 = std::min(W - 1, x0 + 1);
                    const float wx = fx - static_cast<float>(x0);
                    const float v00 = src[y0 * W + x0], v01 = src[y0 * W + x1], v10 = src[y1 * W + x0], v11 = src[y1 * W + x1];
                    dst[y * R + x] = (1 - wy) * ((1 - wx) * v00 + wx * v01) + wy * ((1 - wx) * v10 + wx * v11);
                }
            }
        }
        }
    }
    // 内参：K504 → 256²（像素坐标按比例缩放）
    fxbuf.assign(static_cast<size_t>(kViews) * 4 * sizeof(float), 0);
    float *fxp = reinterpret_cast<float *>(fxbuf.data());
    const float ks = static_cast<float>(R) / static_cast<float>(W);
    for (int v = 0; v < kViews; ++v) {
        const float *K = pl.K504 + v * 9;
        fxp[v * 4] = K[0] * ks;  fxp[v * 4 + 1] = K[4] * ks;  fxp[v * 4 + 2] = K[2] * ks;  fxp[v * 4 + 3] = K[5] * ks;
    }
    // 平均输入相机系（Gram-Schmidt）：right = down × fwd
    float posAvg[3] = {0, 0, 0}, fwdAvg[3] = {0, 0, 0}, downRaw[3] = {0, 0, 0};
    for (int v = 0; v < kViews; ++v) {
        const float *T = pl.c2w + v * 16;
        for (int i = 0; i < 3; ++i) {
            posAvg[i] += T[i * 4 + 3] / kViews;
            fwdAvg[i] += T[i * 4 + 2] / kViews;
            downRaw[i] += T[i * 4 + 1] / kViews;
        }
    }
    auto normalize3 = [](float *a) { const float n = 1.0f / std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); a[0] *= n; a[1] *= n; a[2] *= n; };
    normalize3(fwdAvg);
    const float dot = downRaw[0] * fwdAvg[0] + downRaw[1] * fwdAvg[1] + downRaw[2] * fwdAvg[2];
    float downAvg[3] = {downRaw[0] - dot * fwdAvg[0], downRaw[1] - dot * fwdAvg[1], downRaw[2] - dot * fwdAvg[2]};
    normalize3(downAvg);
    float right[3] = {downAvg[1] * fwdAvg[2] - downAvg[2] * fwdAvg[1],
                      downAvg[2] * fwdAvg[0] - downAvg[0] * fwdAvg[2],
                      downAvg[0] * fwdAvg[1] - downAvg[1] * fwdAvg[0]};
    normalize3(right);
    // world_to_avg = inverse(avg)：R^T，-R^T t（avg 的列即 right/down/fwd/pos）
    // Rᵀ_avg：第 i 行 = 第 i 个轴（right / down / fwd）→ Rw2a[i*3+j] = axis_i[j]
    const float Rw2a[9] = {right[0], right[1], right[2], downAvg[0], downAvg[1], downAvg[2], fwdAvg[0], fwdAvg[1], fwdAvg[2]};
    float tw2a[3];
    for (int i = 0; i < 3; ++i) tw2a[i] = -(Rw2a[i * 3] * posAvg[0] + Rw2a[i * 3 + 1] * posAvg[1] + Rw2a[i * 3 + 2] * posAvg[2]);
    c2wbuf.assign(static_cast<size_t>(kViews) * 16 * sizeof(float), 0);
    float *cw = reinterpret_cast<float *>(c2wbuf.data());
    float tmax = 0.f;
    for (int v = 0; v < kViews; ++v) {
        const float *T = pl.c2w + v * 16;
        float *dst = cw + v * 16;
        dst[15] = 1.f;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j)
                dst[i * 4 + j] = Rw2a[i * 3] * T[j] + Rw2a[i * 3 + 1] * T[4 + j] + Rw2a[i * 3 + 2] * T[8 + j];
            dst[i * 4 + 3] = Rw2a[i * 3] * T[3] + Rw2a[i * 3 + 1] * T[7] + Rw2a[i * 3 + 2] * T[11] + tw2a[i];
            tmax = std::max(tmax, std::fabs(dst[i * 4 + 3]));
        }
    }
    const float ts = tmax > 1e-9f ? 1.0f / tmax : 1.0f;   // scene_scale_factor = 1.0
    for (int v = 0; v < kViews; ++v)
        for (int i = 0; i < 3; ++i) cw[v * 16 + i * 4 + 3] *= ts;
    store["fxfycxcy"] = fxbuf;
    store["c2w"] = c2wbuf;
    ms = MonoNowMs() - t0;
    OH_LOG_INFO(LOG_APP, "B005 scene inputs: %dx%d -> %d, K[0] fx=%.1f cx=%.1f, t_norm_max=%.3f, preproc %.0f ms",
                W, H, R, fxp[0], fxp[2], tmax * ts, ms);
    return true;
}

// ---- 把 8 段链的输出（未激活的高斯参数，10 视角 × 16384）转成 App 的 GaussianSplat，写 scene.ply + cameras.json ----
bool WriteB005Scene(B005Ctx *ctx, std::map<std::string, std::vector<uint8_t>> &store,
                    const std::vector<uint8_t> &fxbuf, const std::vector<uint8_t> &c2wbuf,
                    double totalMs, std::string &err) {
    const float *xyz = reinterpret_cast<const float *>(store["xyz"].data());
    const float *feat = reinterpret_cast<const float *>(store["feature"].data());
    const float *scl = reinterpret_cast<const float *>(store["scale"].data());
    const float *rot = reinterpret_cast<const float *>(store["rotation"].data());
    const float *opa = reinterpret_cast<const float *>(store["opacity"].data());
    const size_t N = store["xyz"].size() / (sizeof(float) * 3);
    if (N != static_cast<size_t>(InferenceViews(ctx->res)) * ctx->res * ctx->res / 4 ||
        store["feature"].size() != N * 12 * sizeof(float) || store["scale"].size() != N * 3 * sizeof(float) ||
        store["rotation"].size() != N * 4 * sizeof(float) || store["opacity"].size() != N * sizeof(float)) {
        err = "B005 output size mismatch";
        return false;
    }
    std::vector<GaussianSplat> splats(N);
    for (size_t i = 0; i < N; ++i) {
        GaussianSplat &g = splats[i];
        g.x = xyz[i * 3];  g.y = xyz[i * 3 + 1];  g.z = xyz[i * 3 + 2];
        // feature [N,4,3] = [系数, 通道]（与训练侧 gsplat 的 shs 同布局）：feat[3 + k*3 + c] 是第 k+1 阶、通道 c。
        // App 的 f_rest 按通道排列 [R1..R3, G1..G3, B1..B3]，即 f_rest[c*3 + k]。
        // 2026-12-24 修正：此前写成 f_rest[3c+k] = feat[3+3c+k]，把系数当通道（转置），查看器颜色只有 ~14 dB
        // （PC 正确 29.3 dB），写出的 PLY 也不是 INRIA 布局。
        g.f_dc[0] = feat[i * 12 + 0];  g.f_dc[1] = feat[i * 12 + 1];  g.f_dc[2] = feat[i * 12 + 2];
        for (int k = 0; k < 3; ++k) {
            g.f_rest[0 * 3 + k] = feat[i * 12 + 3 + k * 3 + 0];   // R 的 3 个高阶项
            g.f_rest[1 * 3 + k] = feat[i * 12 + 3 + k * 3 + 1];   // G
            g.f_rest[2 * 3 + k] = feat[i * 12 + 3 + k * 3 + 2];   // B
        }
        g.log_scale[0] = std::clamp(scl[i * 3], -12.f, 8.f);
        g.log_scale[1] = std::clamp(scl[i * 3 + 1], -12.f, 8.f);
        g.log_scale[2] = std::clamp(scl[i * 3 + 2], -12.f, 8.f);
        g.rot[0] = rot[i * 4];  g.rot[1] = rot[i * 4 + 1];  g.rot[2] = rot[i * 4 + 2];  g.rot[3] = rot[i * 4 + 3];
        g.opacity_logit = opa[i];
    }
    for (const char *key : {"xyz", "feature", "scale", "rotation", "opacity"}) {
        const auto &buf = store[key];
        const auto *p = reinterpret_cast<const float *>(buf.data());
        if (!std::all_of(p, p + buf.size() / sizeof(float), [](float f) { return std::isfinite(f); })) {
            err = std::string("non-finite Gaussian ") + key;
            return false;
        }
    }
    mkdir(ctx->sceneDir.c_str(), 0755);
    const std::string plyPath = ctx->sceneDir + "/scene.ply";
    uint64_t plyBytes = 0;
    if (!WriteGaussianPly(plyPath, splats, &plyBytes, err)) return false;
    SceneMeta meta;
    const size_t slash = ctx->sceneDir.find_last_of('/');
    meta.id = slash == std::string::npos ? ctx->sceneDir : ctx->sceneDir.substr(slash + 1);
    meta.name = ctx->sceneName.empty() ? meta.id : ctx->sceneName;
    meta.createdAtMs = static_cast<int64_t>(std::time(nullptr)) * 1000LL;
    meta.numInputViews = InferenceViews(ctx->res);
    meta.numSplats = static_cast<int>(N);
    meta.plyBytes = plyBytes;
    meta.preset = ctx->gpuAttn ? "b005_" + std::to_string(ctx->res) + "_gpu" : "b005_" + std::to_string(ctx->res);
    // 相机（归一化坐标系，K 为 res² 下的内参）：供查看页取景
    std::vector<CameraPose> cams(kViews);
    const float *fxp = reinterpret_cast<const float *>(fxbuf.data());
    const float *cw = reinterpret_cast<const float *>(c2wbuf.data());
    for (int v = 0; v < kViews; ++v) {
        std::memcpy(cams[v].c2w, cw + v * 16, 16 * sizeof(float));
        float *K = cams[v].K;
        K[0] = fxp[v * 4];  K[2] = fxp[v * 4 + 2];  K[4] = fxp[v * 4 + 1];  K[5] = fxp[v * 4 + 3];
        K[1] = K[3] = K[6] = K[7] = 0.f;  K[8] = 1.f;
        // K 是 res² 下的内参：写明宽高，查看器才能按真实视野取景（否则用 2*max(cx,cy)=763 反推，焦距偏大 0.6%）
        cams[v].width = static_cast<float>(ctx->res);
        cams[v].height = static_cast<float>(ctx->res);
    }
    // 边界取高斯位置的 5%–95% 分位（与原流程一致的做法）
    {
        std::vector<float> xs(N), ys(N), zs(N);
        for (size_t i = 0; i < N; ++i) { xs[i] = splats[i].x; ys[i] = splats[i].y; zs[i] = splats[i].z; }
        auto q = [](std::vector<float> &v, float p) { const size_t k = static_cast<size_t>(p * static_cast<float>(v.size() - 1)); std::nth_element(v.begin(), v.begin() + k, v.end()); return v[k]; };
        meta.boundsMin[0] = q(xs, 0.05f); meta.centroid[0] = q(xs, 0.5f); meta.boundsMax[0] = q(xs, 0.95f);
        meta.boundsMin[1] = q(ys, 0.05f); meta.centroid[1] = q(ys, 0.5f); meta.boundsMax[1] = q(ys, 0.95f);
        meta.boundsMin[2] = q(zs, 0.05f); meta.centroid[2] = q(zs, 0.5f); meta.boundsMax[2] = q(zs, 0.95f);
    }
    meta.totalMs = MonoNowMs() - ctx->startedMs;
    meta.hostMs = meta.totalMs - totalMs;
    meta.stageCMs = totalMs;
    if (!WriteSceneJson(ctx->sceneDir, meta, cams, err)) return false;
    std::ostringstream js;
    js << "{\"ok\":true,\"plyPath\":\"" << JsonEscapeCommon(plyPath) << "\",\"camPath\":\"" << JsonEscapeCommon(ctx->sceneDir + "/cameras.json")
       << "\",\"sceneDir\":\"" << JsonEscapeCommon(ctx->sceneDir) << "\",\"numSplats\":" << N << ",\"plyBytes\":" << plyBytes
       << ",\"resolution\":" << ctx->res << ",\"chainMs\":" << totalMs
       << ",\"totalMs\":" << (MonoNowMs() - ctx->startedMs) << ",\"preprocMs\":" << ctx->preprocMs << "}";
    ctx->result = js.str();
    OH_LOG_INFO(LOG_APP, "B005 scene written: %s (%zu splats, %llu bytes, %.0f ms)", plyPath.c_str(), N,
                static_cast<unsigned long long>(plyBytes), totalMs);
    return true;
}

// ---- 768² DPT raw → 五元组（复刻 98 号 p5_dpt_b_decode 的像素重排与解码；136 号 numpy 版已对拍 cos=1.0）----
//   g_raw: [V, h1*h1, 368] fp32，通道 = (ph=4, pw=4, 23)，23 = depth(1) off(2) feat(12) scale(3) rot(4) opa(1)
//   B005 常量：patch=8 → h1=R/8；gaussian_side=4；gaussian_stride=2 → gh=R/2 = h1*4
static void DecodeDptRaw(const float *gRaw, int R, int views, const float *fx, const float *c2w,
                         std::vector<uint8_t> &xyzOut, std::vector<uint8_t> &featOut,
                         std::vector<uint8_t> &scaleOut, std::vector<uint8_t> &rotOut,
                         std::vector<uint8_t> &opaOut) {
    constexpr int kGs = 4, kDd = 23, kStride = 2, kRawCh = kGs * kGs * kDd;   // 368
    constexpr float kScaleBias = -6.9f, kScaleMax = -1.2f;
    constexpr float kOpacityBias = -2.0f, kC0 = 0.28209479177387814f, kMaxDist = 500.0f;
    const int h1 = R / 8, gh = h1 * kGs, N = gh * gh, rawStride = h1 * h1 * kRawCh;
    xyzOut.assign(static_cast<size_t>(views) * N * 3 * sizeof(float), 0);
    featOut.assign(static_cast<size_t>(views) * N * 12 * sizeof(float), 0);
    scaleOut.assign(static_cast<size_t>(views) * N * 3 * sizeof(float), 0);
    rotOut.assign(static_cast<size_t>(views) * N * 4 * sizeof(float), 0);
    opaOut.assign(static_cast<size_t>(views) * N * sizeof(float), 0);
    float *xyz = reinterpret_cast<float *>(xyzOut.data());
    float *feat = reinterpret_cast<float *>(featOut.data());
    float *scl = reinterpret_cast<float *>(scaleOut.data());
    float *rot = reinterpret_cast<float *>(rotOut.data());
    float *opa = reinterpret_cast<float *>(opaOut.data());
    for (int v = 0; v < views; ++v) {
        const float *rawV = gRaw + static_cast<size_t>(v) * rawStride;
        const float fx0 = fx[v * 4], fy0 = fx[v * 4 + 1], cx0 = fx[v * 4 + 2], cy0 = fx[v * 4 + 3];
        const float *T = c2w + v * 16;
        const float ox = T[3], oy = T[7], oz = T[11];
        float *xyzV = xyz + static_cast<size_t>(v) * N * 3;
        float *featV = feat + static_cast<size_t>(v) * N * 12;
        float *sclV = scl + static_cast<size_t>(v) * N * 3;
        float *rotV = rot + static_cast<size_t>(v) * N * 4;
        float *opaV = opa + static_cast<size_t>(v) * N;
        for (int r = 0; r < h1; ++r) {
            for (int c = 0; c < h1; ++c) {
                const float *tok = rawV + static_cast<size_t>(r * h1 + c) * kRawCh;
                for (int ph = 0; ph < kGs; ++ph) {
                    for (int pw = 0; pw < kGs; ++pw) {
                        const size_t i = static_cast<size_t>(r * kGs + ph) * gh + (c * kGs + pw);
                        const float *a = tok + (ph * kGs + pw) * kDd;
                        const float depth = a[0];
                        const float ix = (static_cast<float>(c * kGs + pw) + 0.5f) * kStride;
                        const float iy = (static_cast<float>(r * kGs + ph) + 0.5f) * kStride;
                        const float r0 = (ix + 0.5f * kStride * std::tanh(a[1]) - cx0) / fx0;
                        const float r1 = (iy + 0.5f * kStride * std::tanh(a[2]) - cy0) / fy0;
                        const float invN = 1.0f / std::sqrt(r0 * r0 + r1 * r1 + 1.0f);
                        const float ux = r0 * invN, uy = r1 * invN, uz = invN;
                        // ray_d = R @ u（c2w 行主序 R = T[0..2;4..6;8..10]）
                        const float dx = T[0] * ux + T[1] * uy + T[2] * uz;
                        const float dy = T[4] * ux + T[5] * uy + T[6] * uz;
                        const float dz = T[8] * ux + T[9] * uy + T[10] * uz;
                        const float ds = (1.0f / (1.0f + std::exp(-depth))) * kMaxDist;
                        xyzV[i * 3 + 0] = ds * dx + ox;
                        xyzV[i * 3 + 1] = ds * dy + oy;
                        xyzV[i * 3 + 2] = ds * dz + oz;
                        for (int k = 0; k < 3; ++k) {
                            const float s = a[15 + k] + kScaleBias;
                            sclV[i * 3 + k] = s < kScaleMax ? s : kScaleMax;
                        }
                        for (int k = 0; k < 4; ++k) rotV[i * 4 + k] = a[18 + k];
                        opaV[i] = (a[22] + kOpacityBias) * kC0;
                        // raw feat 为 [c=3, k=4]（通道优先），App 侧 feature 为 [k=4, c=3]
                        for (int k = 0; k < 4; ++k)
                            for (int ch = 0; ch < 3; ++ch)
                                featV[i * 12 + k * 3 + ch] = a[3 + ch * 4 + k];
                    }
                }
            }
        }
    }
}

void Execute(napi_env env, void *data) {
    auto *ctx = static_cast<WorkWrap *>(data)->ctx;
    std::ostringstream js;
    std::string err;
    size_t devId = 0;
    if (ctx->recon) {
        // 相机接入：先停掉前端/采集的 overlap worker 并释放它们持有的 NPU 模型（原作者的 LoopGS 重建路径会调这一步，
        // B005 路径之前没调）。一站式里这些 worker 让 hiai 为本进程保留 1.3 GB、系统 ION 常驻 1.1 GB，
        // 768² 链在 g_s2_mid2 分配 24 MB 输出都失败（独立入口 B005 前 ION 仅 135 MB）
        // 调试：files/b005/dump_on 存在时，重建路径也逐段落盘（与 B005_DUMP_GPU 相同的 dump_<段号>_<名>.f32）
        ctx->dump = (access((ctx->filesDir + "/b005/dump_on").c_str(), F_OK) == 0);
        OH_LOG_INFO(LOG_APP, "B005 recon: ION before ArOverlapDrain: %{public}s", IonSummary().c_str());
        ArOverlapDrainAndReleaseAllModels();
        OH_LOG_INFO(LOG_APP, "B005 recon: ION after ArOverlapDrain: %{public}s", IonSummary().c_str());
    }
    const int views = InferenceViews(ctx->res);
    auto chain = ctx->gpuAttn ? MakeChainGpu(ctx->res, views) : MakeChain(ctx->res);
    const size_t NP = chain.size();
    const size_t NV = static_cast<size_t>(views);
    // NPU 权重内存有进程级预算（实测 4 段常驻 252 MB 后再加载 140 MB 失败），
    // 最多相邻两段共存；加载失败时回退为单段。
    std::map<std::string, std::vector<uint8_t>> store;
    std::map<std::string, bool> storeF16;     // store 里各张量是否 FP16（g_* 段的 FP16 输出、GPU 的 ctx）
    std::vector<uint8_t> cvtBuf;              // srcBytes 的 dtype 转换缓冲
    std::vector<double> loadMs(NP, 0.0), partMs(NP, 0.0), ioMs(NP, 0.0);
    // 每次最多保留相邻两段。工作线程只加载，RunSync 始终在当前线程串行执行。
    using Model = std::unique_ptr<NpuModelRunner>;
    std::future<Model> preload;
    size_t pending = NP;
    bool prefetch = ctx->gpuAttn;   // 768² 从 Stage 2 起同样预加载下一段（Stage 1 两段共存会耗尽 ION，k >= 5 才开始）
    std::unique_ptr<AsyncGpuAttentionWorker> gpuWorker;
    if (ctx->gpuAttn) gpuWorker.reset(new AsyncGpuAttentionWorker());
    double lastGpuWaitMs = 0.0, lastGpuJobMs = 0.0, lastOverlapMs = 0.0;
    js << "{\"ok\":true,\"parts\":[";
    std::vector<std::string> partJson(NP);

    auto fail = [&](const std::string &msg) {
        ctx->error = msg;
        OH_LOG_ERROR(LOG_APP, "B005 failed: %{public}s", msg.c_str());
        for (size_t k = 0; k < NP; ++k) js << (k ? "," : "") << partJson[k];
        js << ",\"ok\":false,\"error\":\"" << JsonEscapeCommon(msg) << "\"}";
        ctx->result = js.str();
    };
    if (ctx->res == kFastSide && !ctx->gpuAttn) { fail("640 requires GPU attention"); return; }
    if (!ResolveNpuDeviceCommon(devId, err)) { fail(err); return; }

    std::vector<uint8_t> fxbuf, c2wbuf, allFx, allC2w;
    if (ctx->recon) {
        if (!LoadSceneInputs(ctx, store, fxbuf, c2wbuf, ctx->preprocMs, err)) { fail(err); return; }
        // 先在十视角下归一化，保留十个相机用于预设。推理的 RGB、内参、位姿用同一索引。
        if (views != kViews) {
            allFx = fxbuf;
            allC2w = c2wbuf;
            fxbuf.resize(NV * 4 * sizeof(float));
            c2wbuf.resize(NV * 16 * sizeof(float));
            for (int v = 0; v < views; ++v) {
                const int src = SourceView(ctx->res, v);
                std::memcpy(fxbuf.data() + v * 16, allFx.data() + src * 16, 16);
                std::memcpy(c2wbuf.data() + v * 64, allC2w.data() + src * 64, 64);
            }
        }
    } else {
        ReadFileBytes(ctx->filesDir + "/" + ctx->inDir + "/b005_in_fxfycxcy.f32", fxbuf);
        ReadFileBytes(ctx->filesDir + "/" + ctx->inDir + "/b005_in_c2w.f32", c2wbuf);
        store["image"] = {};
        ReadFileBytes(ctx->filesDir + "/" + ctx->inDir + "/b005_in_image.f32", store["image"]);
        store["fxfycxcy"] = fxbuf;
        store["c2w"] = c2wbuf;
    }
    if (fxbuf.size() != NV * 4 * sizeof(float) || c2wbuf.size() != NV * 16 * sizeof(float) ||
        store["image"].size() != NV * 3 * ctx->res * ctx->res * sizeof(float)) {
        fail("B005 input size mismatch");
        return;
    }
    {   // ---- CPU 侧构建 raymap [ray_o(3), ray_d(3), ray_o×ray_d(3), image*2-1(3)]，与 98 号 plucker_raymap 一致 ----
        const int R = ctx->res, C = 12;
        const float *img = reinterpret_cast<const float *>(store["image"].data());
        const float *fxp = reinterpret_cast<const float *>(fxbuf.data());
        const float *cw = reinterpret_cast<const float *>(c2wbuf.data());
        store["raymap"].assign(static_cast<size_t>(views) * C * R * R * sizeof(float), 0);
        float *rm = reinterpret_cast<float *>(store["raymap"].data());
        for (int v = 0; v < views; ++v) {
            const float fx = fxp[v * 4], fy = fxp[v * 4 + 1], cx = fxp[v * 4 + 2], cy = fxp[v * 4 + 3];
            const float *T = cw + v * 16;  // 行主序 c2w
            const float *im = img + static_cast<size_t>(v) * 3 * R * R;
            float *out = rm + static_cast<size_t>(v) * C * R * R;
            float *ro = out, *rd = out + 3 * R * R, *oxd = out + 6 * R * R, *imn = out + 9 * R * R;
            for (int y = 0; y < R; ++y) {
                for (int x = 0; x < R; ++x) {
                    const size_t i = static_cast<size_t>(y) * R + x;
                    const float dx = (x + 0.5f - cx) / fx, dy = (y + 0.5f - cy) / fy;
                    float wx = T[0] * dx + T[1] * dy + T[2];
                    float wy = T[4] * dx + T[5] * dy + T[6];
                    float wz = T[8] * dx + T[9] * dy + T[10];
                    const float n = 1.0f / std::sqrt(wx * wx + wy * wy + wz * wz);
                    wx *= n; wy *= n; wz *= n;
                    const float ox = T[3], oy = T[7], oz = T[11];
                    ro[0 * R * R + i] = ox; ro[1 * R * R + i] = oy; ro[2 * R * R + i] = oz;
                    rd[0 * R * R + i] = wx; rd[1 * R * R + i] = wy; rd[2 * R * R + i] = wz;
                    oxd[0 * R * R + i] = oy * wz - oz * wy;
                    oxd[1 * R * R + i] = oz * wx - ox * wz;
                    oxd[2 * R * R + i] = ox * wy - oy * wx;
                    for (int c = 0; c < 3; ++c) {
                        imn[c * R * R + i] = im[(static_cast<size_t>(c) * R + y) * R + x] * 2.0f - 1.0f;
                    }
                }
            }
        }
        OH_LOG_INFO(LOG_APP, "B005 raymap built on CPU (%{public}zu bytes)", store["raymap"].size());
    }
    {   // ---- CPU 侧算 PRoPE 相机投影矩阵（与 98 号 proj_mats 一致）：P = lift(K_norm)·w2c，P_inv = w2c⁻¹·lift(K_norm⁻¹) ----
        const int W = ctx->res, H = ctx->res;
        using M4 = float[16];
        auto mm4 = [](const M4 &a, const M4 &b, M4 &c) {
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) {
                    float s = 0.f;
                    for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
                    c[i * 4 + j] = s;
                }
        };
        store["Pm"].assign(static_cast<size_t>(views) * 16 * sizeof(float), 0);
        store["Pim"].assign(static_cast<size_t>(views) * 16 * sizeof(float), 0);
        const float *fxp2 = reinterpret_cast<const float *>(fxbuf.data());
        const float *cw2 = reinterpret_cast<const float *>(c2wbuf.data());
        float *pm = reinterpret_cast<float *>(store["Pm"].data());
        float *pim = reinterpret_cast<float *>(store["Pim"].data());
        for (int v = 0; v < views; ++v) {
            const float fx = fxp2[v * 4] / W, fy = fxp2[v * 4 + 1] / H;
            const float cx = fxp2[v * 4 + 2] / W - 0.5f, cy = fxp2[v * 4 + 3] / H - 0.5f;
            const float *T = cw2 + v * 16;  // c2w 行主序
            // w2c = invert_SE3(c2w)：R^T，-R^T t
            M4 w2c{};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) w2c[i * 4 + j] = T[j * 4 + i];
                float s = 0.f;
                for (int k = 0; k < 3; ++k) s += w2c[i * 4 + k] * T[k * 4 + 3];
                w2c[i * 4 + 3] = -s;
            }
            w2c[15] = 1.f;
            M4 liftK{}, liftKinv{}, w2cInv{};
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) liftK[i * 4 + j] = 0.f;
            liftK[0] = fx; liftK[2] = cx; liftK[5] = fy; liftK[6] = cy; liftK[10] = 1.f; liftK[15] = 1.f;
            liftKinv[0] = 1.f / fx; liftKinv[2] = -cx / fx; liftKinv[5] = 1.f / fy; liftKinv[6] = -cy / fy; liftKinv[10] = 1.f; liftKinv[15] = 1.f;
            mm4(liftK, w2c, *reinterpret_cast<M4 *>(pm + v * 16));
            // w2c⁻¹ = invert_SE3(w2c)
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) w2cInv[i * 4 + j] = w2c[j * 4 + i];
                float s = 0.f;
                for (int k = 0; k < 3; ++k) s += w2cInv[i * 4 + k] * w2c[k * 4 + 3];
                w2cInv[i * 4 + 3] = -s;
            }
            w2cInv[15] = 1.f;
            M4 tmp{};
            mm4(w2cInv, liftKinv, tmp);
            std::memcpy(pim + v * 16, tmp, sizeof(tmp));
        }
        OH_LOG_INFO(LOG_APP, "B005 projmats built on CPU: P[0]=%.4f %.4f %.4f %.4f", pm[0], pm[1], pm[2], pm[3]);
    }

    auto srcBytes = [&](const Src &s, int v, int batch, size_t bytes, const uint8_t *&p, bool dstF16) -> bool {
        // 返回第 v 个视角/第 v 批（batch 个连续视角）的源指针；bytes = 目标 tensor 字节数
        const std::vector<uint8_t> *buf = nullptr;
        size_t off = 0;
        if (s.type == SRC_STORE) {
            auto it = store.find(s.file);
            if (it == store.end()) { err = std::string("missing store ") + s.file; return false; }
            buf = &it->second;
        } else if (s.type == SRC_FILE || s.type == SRC_FILE_SLICE) {
            buf = (std::strstr(s.file, "raymap") != nullptr) ? &store["raymap"]
                  : (std::strstr(s.file, "image") != nullptr) ? &store["image"]
                  : (std::strstr(s.file, "fxfycxcy") != nullptr) ? &fxbuf : &c2wbuf;
        } else {
            const char *nm = chain[s.prevPart].outNames[s.prevOut];
            auto it = store.find(nm);
            if (it == store.end()) { err = "store missing " + std::string(nm); return false; }
            buf = &it->second;
        }
        // 源 dtype：文件 / Pm / Pim / raymap / image 都是 FP32；store 里的段输出按 storeF16
        bool srcF16 = false;
        if (s.type == SRC_STORE) srcF16 = storeF16[s.file];
        else if (s.type == SRC_PREV || s.type == SRC_PREV_SLICE) srcF16 = storeF16[chain[s.prevPart].outNames[s.prevOut]];
        const size_t srcEs = srcF16 ? 2u : 4u, dstEs = dstF16 ? 2u : 4u;
        if (batch < 1 || bytes % (dstEs * static_cast<size_t>(batch)) != 0) {
            err = "tensor bytes not multiple of dtype*batch";
            return false;
        }
        const size_t elems = bytes / dstEs;                       // 本次调用（batch 个视角或整块）的元素数
        const size_t perElems = elems / static_cast<size_t>(batch);  // 单视角元素数
        // SRC_STORE 带 views>1：按视角切（相机矩阵 P/P_inv 是 [V,4,4] 连续存放，第 v 个视角 = 偏移 v·64 字节）
        if (s.type == SRC_FILE_SLICE || s.type == SRC_PREV_SLICE || (s.type == SRC_STORE && s.views > 1)) {
            if (buf->size() != perElems * srcEs * NV) {
                err = "slice size mismatch store " + std::to_string(buf->size()) + " vs " + std::to_string(perElems * srcEs * NV);
                return false;
            }
            off = perElems * srcEs * static_cast<size_t>(v * batch);
        } else if (batch != 1 || buf->size() != elems * srcEs) {
            err = "size mismatch: store " + std::to_string(buf->size()) + " vs tensor " + std::to_string(elems * srcEs);
            return false;
        }
        if (srcF16 == dstF16) { p = buf->data() + off; return true; }
        // dtype 不同：转换到临时缓冲（输入紧接着就 memcpy 进 NPU 张量，复用一块即可）
        cvtBuf.resize(bytes);
        if (srcF16) {
            const uint16_t *h = reinterpret_cast<const uint16_t *>(buf->data() + off);
            float *f = reinterpret_cast<float *>(cvtBuf.data());
            for (size_t i = 0; i < elems; ++i) f[i] = F16ToF32(h[i]);
        } else {
            const float *f = reinterpret_cast<const float *>(buf->data() + off);
            uint16_t *h = reinterpret_cast<uint16_t *>(cvtBuf.data());
            for (size_t i = 0; i < elems; ++i) h[i] = F32ToF16(f[i]);
        }
        p = cvtBuf.data();
        return true;
    };

    // 加载第 k 个 NPU 段一次，按整批/逐视角/逐组执行 reps 次。
    // beforeUnit/afterUnit 是流水钩子：每算完一个视角/批就提交 GPU 任务，下一段 mid 在写该单元前
    // 先等待上一 GPU 步完成；reuseQkv=true 时 q/k/v/x 写入 prepareStage 预分配的整块 store，
    // 避免 assign 清零/重分配把仍在排队的 GPU 输入或尚未消费的 x 切片覆盖掉。
    auto runNpuPart = [&](size_t k,
                          const std::function<bool(int)> &beforeUnit,
                          const std::function<bool(int)> &afterUnit,
                          bool reuseQkv) -> bool {
        const std::string path = ctx->modelsDir + "/" + chain[k].omc;
        loadMs[k] = 0;
        ioMs[k] = 0;
        partMs[k] = 0;
        const std::string ionBefore = IonSummary();
        const double loadStart = MonoNowMs();
        Model model;
        if (preload.valid()) {
            auto ready = preload.get();
            if (pending == k) model = std::move(ready);
            // 配额不足、模型加载失败或重试时，退回单段串行路径。
            if (!model) prefetch = false;
        }
        if (!model) {
            model = std::make_unique<NpuModelRunner>();
            if (!model->Load(path, devId, OH_NN_PERFORMANCE_EXTREME, false, loadMs[k], err)) {
                fail(std::string("load ") + chain[k].omc + ": " + err);
                return false;
            }
        }
        loadMs[k] = MonoNowMs() - loadStart;
        auto &runner = *model;
        size_t next = k + 1;
        while (next < NP && chain[next].gpu) ++next;
        // 采集后 Stage 1 的工作区与下一段同时驻留会耗尽 ION，Stage 2 起才预取。
        if (prefetch && k >= 5 && next < NP && !chain[next].dptDecode) {
            pending = next;
            const std::string nextPath = ctx->modelsDir + "/" + chain[next].omc;
            preload = std::async(std::launch::async, [nextPath, devId]() -> Model {
                Model staged = std::make_unique<NpuModelRunner>();
                double ms = 0.0;
                std::string error;
                if (!staged->Load(nextPath, devId, OH_NN_PERFORMANCE_EXTREME, false, ms, error)) {
                    OH_LOG_WARN(LOG_APP, "B005 prefetch fallback: %{public}s", error.c_str());
                    return nullptr;
                }
                return staged;
            });
        }
        std::ostringstream pj;
        pj << "{\"name\":\"" << chain[k].omc << "\",\"loadMs\":" << loadMs[k] << ",\"inputs\":[";
        for (size_t i = 0; i < runner.inCount; ++i) {
            NN_TensorDesc *d = OH_NNExecutor_CreateInputTensorDesc(runner.exec, i);
            OH_NN_DataType dt = OH_NN_UNKNOWN;
            if (d) OH_NNTensorDesc_GetDataType(d, &dt);
            pj << (i ? "," : "") << "{\"dtype\":" << static_cast<int>(dt) << ",\"shape\":" << ShapeJson(d)
               << ",\"bytes\":" << runner.inBytes[i] << "}";
            if (d) OH_NNTensorDesc_Destroy(&d);
        }
        pj << "],\"outputs\":[";
        for (size_t i = 0; i < runner.outCount; ++i) {
            NN_TensorDesc *d = OH_NNExecutor_CreateOutputTensorDesc(runner.exec, i);
            OH_NN_DataType dt = OH_NN_UNKNOWN;
            if (d) OH_NNTensorDesc_GetDataType(d, &dt);
            pj << (i ? "," : "") << "{\"name\":\"" << chain[k].outNames[i] << "\",\"dtype\":" << static_cast<int>(dt)
               << ",\"shape\":" << ShapeJson(d) << ",\"bytes\":" << runner.outBytes[i] << "}";
            if (d) OH_NNTensorDesc_Destroy(&d);
        }
        pj << "]}";
        partJson[k] = pj.str();
        OH_LOG_INFO(LOG_APP,
                    "B005 p%{public}zu load=%{public}.0fms (build=%{public}.0f exec=%{public}.0f tensor=%{public}.0f) %{public}s",
                    k, loadMs[k], runner.tBuildMs, runner.tExecMs, runner.tTensorMs, ionBefore.c_str());
        // GPU 模式下纯 RoPE 段不消费相机输入（导出时被剪掉），图输入是 spec 输入的前缀；只校验不多不少
        if (runner.inCount > chain[k].inputs.size() || chain[k].outNames.size() != runner.outCount) {
            fail(std::string("io count mismatch in ") + chain[k].omc);
            runner.Destroy();
            return false;
        }
        // q/k/v/x 由 prepareStage 预分配，逐单元复用；其余输出在第 0 次输入拷贝之后再分配。
        // mid 段的输入 x 与输出 x 同名同片：先 memcpy 输入到 NPU 张量，RunOnce 后再写回该切片，
        // 因此同一缓冲原地读写是顺序安全的（真机旧写法先 assign 清零会把后续切片抹掉）。
        const int batch = chain[k].batchViews > 0 ? chain[k].batchViews : 1;
        const int reps = chain[k].perView ? views : (chain[k].batchViews > 0 ? views / chain[k].batchViews : 1);
        if (views % batch != 0) {
            fail("batchViews must divide views");
            runner.Destroy();
            return false;
        }
        for (int v = 0; v < reps; ++v) {
            if (beforeUnit && !beforeUnit(v)) {
                runner.Destroy();
                return false;
            }
            double t0 = MonoNowMs();
            for (size_t i = 0; i < runner.inCount; ++i) {
                const uint8_t *p = nullptr;
                if (!srcBytes(chain[k].inputs[i], v, batch, runner.inBytes[i], p, runner.inF16[i])) {
                    fail(err);
                    runner.Destroy();
                    return false;
                }
                MemcpyMt(runner.inPtrs[i], p, runner.inBytes[i]);
            }
            if (v == 0) {
                for (size_t i = 0; i < runner.outCount; ++i) {
                    const char *nm = chain[k].outNames[i];
                    const bool reuse = reuseQkv &&
                                       (std::strcmp(nm, "q") == 0 || std::strcmp(nm, "k") == 0 ||
                                        std::strcmp(nm, "v") == 0 || std::strcmp(nm, "x") == 0);
                    const size_t need = runner.outBytes[i] * static_cast<size_t>(reps);
                    if (reuse) {
                        if (store[nm].size() != need || !storeF16[nm]) {
                            fail(std::string("pipeline reuse buffer mismatch: ") + nm + " got=" +
                                 std::to_string(store[nm].size()) + " need=" + std::to_string(need));
                            runner.Destroy();
                            return false;
                        }
                    } else {
                        store[nm].assign(need, 0);
                        storeF16[nm] = runner.outF16[i];
                    }
                }
            }
            double ms = 0;
            if (v == 0 && (!ctx->recon || ctx->dump)) {
                for (size_t i = 0; i < runner.inCount; ++i) {
                    if (runner.inF16[i]) continue;
                    OutStats st = Analyze(static_cast<const float *>(runner.inPtrs[i]), runner.inBytes[i] / sizeof(float), nullptr);
                    OH_LOG_INFO(LOG_APP, "B005 p%{public}zu in[%{public}zu]: nans=%{public}zu min=%{public}.3f max=%{public}.3f mean=%{public}.4f",
                                k, i, st.nans, st.vmin, st.vmax, st.mean);
                }
            }
            if (!runner.RunOnce(ms, err)) {
                fail(chain[k].omc + (": run " + err));
                runner.Destroy();
                return false;
            }
            for (size_t i = 0; i < runner.outCount; ++i) {
                MemcpyMt(store[chain[k].outNames[i]].data() + runner.outBytes[i] * static_cast<size_t>(v),
                         runner.outPtrs[i], runner.outBytes[i]);
            }
            ioMs[k] += MonoNowMs() - t0 - ms;
            partMs[k] += ms;
            if (afterUnit && !afterUnit(v)) {
                runner.Destroy();
                return false;
            }
        }
        for (size_t i = 0; i < runner.outCount; ++i) {
            if (runner.outF16[i] || (ctx->recon && !ctx->dump)) continue;
            OutStats st = Analyze(reinterpret_cast<const float *>(store[chain[k].outNames[i]].data()),
                                  store[chain[k].outNames[i]].size() / sizeof(float), nullptr);
            OH_LOG_INFO(LOG_APP, "B005 p%{public}zu out %{public}s: n=%{public}zu nans=%{public}zu min=%{public}.3f max=%{public}.3f mean=%{public}.4f",
                        k, chain[k].outNames[i], st.n, st.nans, st.vmin, st.vmax, st.mean);
        }
        ViewerNotifyTierReady(1, static_cast<double>(k + 1) * 100.0 / static_cast<double>(chain.size()),
                              (std::string("第 ") + std::to_string(k + 1) + "/" + std::to_string(chain.size()) + " 段").c_str());
        runner.Destroy();
        if (ctx->dump) {
            for (size_t i = 0; i < chain[k].outNames.size(); ++i) {
                const std::string p = ctx->filesDir + "/b005/dump_" + (ctx->gpuAttn ? std::to_string(k) + "_" : "") + chain[k].outNames[i] + ".f32";
                const std::vector<uint8_t> &sb = store[chain[k].outNames[i]];
                std::vector<float> tmp;
                const void *dp = sb.data(); size_t dn = sb.size() / 4;
                if (storeF16[chain[k].outNames[i]]) {
                    const uint16_t *h = reinterpret_cast<const uint16_t *>(sb.data());
                    tmp.resize(sb.size() / 2);
                    for (size_t j = 0; j < tmp.size(); ++j) tmp[j] = F16ToF32(h[j]);
                    dp = tmp.data(); dn = tmp.size();
                }
                FILE *fp = std::fopen(p.c_str(), "wb");
                if (fp) { std::fwrite(dp, 4, dn, fp); std::fclose(fp); }
            }
        }
        return true;
    };

    // 加载第 k 段、记录 IO 信息、按整批/逐视角运行、把输出写回 store、卸载
    auto runPart = [&](size_t k) -> bool {
        const std::string path = ctx->modelsDir + "/" + chain[k].omc;
        // loadMs / ioMs 在 Load()/运行里是 += 累加，必须每段每次清零，否则跨轮累计把"每轮耗时"越算越大
        loadMs[k] = 0;
        ioMs[k] = 0;
        partMs[k] = 0;   // 同理：partMs 也是 += 累加，不清零会把多轮算进"最后一轮"（实测 4 轮合计被当成单轮）
        if (chain[k].dptDecode) {   // ---- CPU 高斯解码：g_raw → xyz/feature/scale/rotation/opacity ----
            const int R = ctx->res;
            const int h1 = R / 8;
            const size_t need = static_cast<size_t>(NV) * h1 * h1 * 368u * sizeof(float);
            auto it = store.find("g_raw");
            if (it == store.end() || it->second.size() != need) {
                fail("dpt decode: g_raw size mismatch");
                return false;
            }
            const double t0 = MonoNowMs();
            const float *gRaw = reinterpret_cast<const float *>(it->second.data());
            const float *fxp = reinterpret_cast<const float *>(fxbuf.data());
            const float *cwp = reinterpret_cast<const float *>(c2wbuf.data());
            DecodeDptRaw(gRaw, R, static_cast<int>(NV), fxp, cwp,
                         store["xyz"], store["feature"], store["scale"], store["rotation"], store["opacity"]);
            for (const char *n : chain[k].outNames) storeF16[n] = false;
            partMs[k] = MonoNowMs() - t0;
            if (ctx->dump) {
                for (const char *n : chain[k].outNames) {
                    FILE *fp = std::fopen((ctx->filesDir + "/b005/dump_" + std::to_string(k) + "_" + n + ".f32").c_str(), "wb");
                    if (fp) { std::fwrite(store[n].data(), 1, store[n].size(), fp); std::fclose(fp); }
                }
            }
            ViewerNotifyTierReady(1, static_cast<double>(k + 1) * 100.0 / static_cast<double>(chain.size()),
                                  (std::string("第 ") + std::to_string(k + 1) + "/" + std::to_string(chain.size()) + " 段").c_str());
            OH_LOG_INFO(LOG_APP, "B005 dpt decode: views=%d h1=%d N=%d %.1f ms", static_cast<int>(NV), h1, (h1 * 4) * (h1 * 4), partMs[k]);
            partJson[k] = "{\"name\":\"dpt_decode\",\"loadMs\":0,\"inputs\":[],\"outputs\":[]}";
            return true;
        }
        if (chain[k].gpu) {   // ---- GPU 注意力步：store q/k/v（token-major [views,L,C] FP16）→ Vulkan FA2 → ctx（[views,L,C] FP16）----
            const int H = chain[k].gpuHeads, L = chain[k].gpuL, Vw = chain[k].gpuViews;
            const size_t C = static_cast<size_t>(H) * 64u, n = C * static_cast<size_t>(L);
            static prism_studio::VulkanFlashAttnRunner fa2;
            static bool fa2Ready = false;
            // FA2 运行器按历史最大尺寸常驻 4 块缓冲（stage1 L=9220×10 视角时每块 94 MB，共 ~377 MB，GPU 内存走 ION）。
            // 全系统 ION 在亮屏时基线就有 ~1.1 GB，这些缓冲带到 stage2/3 会让后面的段分配失败，
            // 所以尺寸明显变小（进入下一阶段）时重建运行器释放它们
            static size_t fa2Raw = 0;
            const size_t rawNow = n * static_cast<size_t>(Vw) * 2u;
            if (fa2Ready && rawNow * 2u <= fa2Raw) {   // 尺寸缩小到 1/2 及以下（stage1 L=9220 → stage2 2308/4616 → stage3）
                fa2.Shutdown();
                fa2Ready = false;
                OH_LOG_INFO(LOG_APP, "B005 Vulkan FA2 re-init for smaller buffers (%{public}zu -> %{public}zu MB)", fa2Raw * 4u >> 20, rawNow * 4u >> 20);
            }
            if (!fa2Ready) {
                std::string e;
                if (!fa2.Init(e)) { fail("Vulkan FA2 init: " + e); return false; }
                fa2Ready = true;
                fa2Raw = rawNow;
                OH_LOG_INFO(LOG_APP, "B005 Vulkan FA2 ready");
            }
            // store 里的 q/k/v 来自 token-major 批量 NPU 段：每块已拼好 gpuPack 个视角（1=逐视角、2=Stage-2 PRoPE、5=Stage-3 PRoPE）。
            // GPU 注意力步按「序列」工作：RoPE 块每序列 1 个视角（Vw=10），PRoPE 块每序列 grp 个视角拼成一条长序列
            // （stage2 两组视角 Vw=5、stage3 整批 Vw=1）。gpuPack==grp 时直接使用，否则沿 token 维拼接 chunksPerSeq 块。
            const int NVi = static_cast<int>(NV);
            const int grp = NVi / Vw;               // 每条序列包含的视角数
            const int pack = chain[k].gpuPack;      // store 每块已拼好的视角数
            if (pack < 1 || grp % pack != 0) { fail("GPU attn: invalid gpuPack"); return false; }
            const size_t Lv = n / C / static_cast<size_t>(grp);   // 单视角 token 数（L 是整条序列的长度 = grp·Lv）
            const size_t nv = n / static_cast<size_t>(grp);         // 单视角的 [C, Lv] 元素数：store 里每个视角占这么多
            const size_t esz = storeF16["q"] ? 2u : 4u;
            if (store["q"].size() != nv * NV * esz || store["k"].size() != nv * NV * esz || store["v"].size() != nv * NV * esz) {
                fail("GPU attn: q/k/v size mismatch q=" + std::to_string(store["q"].size()) + " expect=" + std::to_string(nv * NV * esz));
                return false;
            }
            std::vector<uint16_t> q16, k16, v16, qg, kg, vg, c16(n * Vw);
            const uint16_t *qs = nullptr, *ks = nullptr, *vs = nullptr;
            if (esz == 2) {
                qs = reinterpret_cast<const uint16_t *>(store["q"].data());
                ks = reinterpret_cast<const uint16_t *>(store["k"].data());
                vs = reinterpret_cast<const uint16_t *>(store["v"].data());
            } else {
                q16.resize(nv * NV); k16.resize(nv * NV); v16.resize(nv * NV);
                const float *qp = reinterpret_cast<const float *>(store["q"].data());
                const float *kp = reinterpret_cast<const float *>(store["k"].data());
                const float *vp = reinterpret_cast<const float *>(store["v"].data());
                for (size_t i = 0; i < nv * NV; ++i) { q16[i] = F32ToF16(qp[i]); k16[i] = F32ToF16(kp[i]); v16[i] = F32ToF16(vp[i]); }
                qs = q16.data(); ks = k16.data(); vs = v16.data();
            }
            if (pack == grp) {
                // 每块正好是一条 GPU 序列（RoPE 逐视角 pack=1=grp；Stage-2 PRoPE pack=2=grp），直接拷贝
                qg.assign(qs, qs + nv * NV); kg.assign(ks, ks + nv * NV); vg.assign(vs, vs + nv * NV);
            } else {
                // token-major 下每个存储块已是连续 [pack·Lv, C]，直接按 token 行拼成 [grp·Lv, C]。
                const int chunksPerSeq = grp / pack;
                const size_t chunkElems = C * static_cast<size_t>(pack) * Lv;
                qg.resize(n * Vw); kg.resize(n * Vw); vg.resize(n * Vw);
                for (int gi = 0; gi < Vw; ++gi) {
                    for (int j = 0; j < chunksPerSeq; ++j) {
                        const size_t chunk = static_cast<size_t>(gi) * chunksPerSeq + j;
                        const size_t dofs = n * gi + static_cast<size_t>(j) * chunkElems;
                        std::memcpy(qg.data() + dofs, qs + chunk * chunkElems, chunkElems * sizeof(uint16_t));
                        std::memcpy(kg.data() + dofs, ks + chunk * chunkElems, chunkElems * sizeof(uint16_t));
                        std::memcpy(vg.data() + dofs, vs + chunk * chunkElems, chunkElems * sizeof(uint16_t));
                    }
                }
            }
            std::vector<const uint16_t *> qv, kv, vv;
            std::vector<uint16_t *> cv;
            for (int v = 0; v < Vw; ++v) {
                qv.push_back(qg.data() + n * v);
                kv.push_back(kg.data() + n * v);
                vv.push_back(vg.data() + n * v);
                cv.push_back(c16.data() + n * v);
            }
            double gpuMs = 0, subCopyIn = 0, subGpu = 0, subCopyOut = 0;
            std::string e;
            // 每条序列单独调用（序列之间不互相 attend）
            for (int v = 0; v < Vw; ++v) {
                double ms = 0;
                std::vector<const uint16_t *> q1 = {qv[static_cast<size_t>(v)]}, k1 = {kv[static_cast<size_t>(v)]}, v1 = {vv[static_cast<size_t>(v)]};
                std::vector<uint16_t *> c1 = {cv[static_cast<size_t>(v)]};
                prism_studio::VulkanFlashAttnRunner::SubTimings sub;
                if (!fa2.RunAttentionGroupFp16(C, L, 1, 0.125f, q1, k1, v1, c1, &ms, e, &sub,
                                               false, /*token_major_out=*/true, /*token_major_in=*/true)) {
                    fail("GPU attn: " + e);
                    return false;
                }
                subCopyIn += sub.copy_in_ms; subGpu += sub.gpu_ms; subCopyOut += sub.copy_out_ms;
                gpuMs += ms;
            }
            // ctx 已由 shader 直接写成 token-major [Vw, grp·Lv, C]，无需 CPU 转置。
            store["ctx"].resize(n * Vw * 2);
            storeF16["ctx"] = true;
            std::memcpy(store["ctx"].data(), c16.data(), n * Vw * sizeof(uint16_t));
            if (ctx->dump) {   // GPU 步：落盘输入 q/k/v 与输出 ctx，PC 侧与 gpu_emulate 逐点比
                const char *names[4] = {"q", "k", "v", "ctx"};
                const std::vector<uint8_t> *bufs[4] = {&store["q"], &store["k"], &store["v"], &store["ctx"]};
                for (int i = 0; i < 4; ++i) {
                    // dump 统一落 FP32（102 号按 f32 读）；store 里的 FP16 在这里展开
                    std::vector<float> tmp;
                    const void *dp = bufs[i]->data(); size_t dn = bufs[i]->size() / 4;
                    if (storeF16[names[i]]) {
                        const uint16_t *h = reinterpret_cast<const uint16_t *>(bufs[i]->data());
                        tmp.resize(bufs[i]->size() / 2);
                        for (size_t j = 0; j < tmp.size(); ++j) tmp[j] = F16ToF32(h[j]);
                        dp = tmp.data(); dn = tmp.size();
                    }
                    FILE *fp = std::fopen((ctx->filesDir + "/b005/dump_" + std::to_string(k) + "_" + names[i] + ".f32").c_str(), "wb");
                    if (fp) { std::fwrite(dp, 4, dn, fp); std::fclose(fp); }
                }
            }
            partMs[k] = gpuMs;
            // 进度回调：readyMs 字段借用为百分比（0-100），label 给界面显示「第 k/N 段」
            ViewerNotifyTierReady(1, static_cast<double>(k + 1) * 100.0 / static_cast<double>(chain.size()),
                                  (std::string("第 ") + std::to_string(k + 1) + "/" + std::to_string(chain.size()) + " 段").c_str());
            OH_LOG_INFO(LOG_APP, "B005 gpu attn: H=%{public}d L=%{public}d views=%{public}d gpu=%{public}.1f ms", H, L, Vw, gpuMs);
            OH_LOG_INFO(LOG_APP, "B005 gpu attn sub: copyIn=%{public}.1f ms gpuKernel=%{public}.1f ms copyOut=%{public}.1f ms", subCopyIn, subGpu, subCopyOut);
            partJson[k] = "{\"name\":\"gpu_attn\",\"loadMs\":0,\"inputs\":[],\"outputs\":[]}";
            return true;
        }
        return runNpuPart(k, {}, {}, false);
    };

    auto partHas = [&](size_t i, const char *needle) -> bool {
        return i < NP && chain[i].omc.find(needle) != std::string::npos;
    };
    const bool gpuPipelineSupported =
        ctx->gpuAttn && NP >= 31 &&
        partHas(0, "g_s1_tok_pre0") && chain[1].gpu &&
        partHas(2, "g_s1_mid1") && chain[3].gpu && partHas(4, "g_s1_end") &&
        partHas(5, "g_s2b_pre0") && chain[6].gpu && partHas(13, "g_s2b_end") &&
        partHas(14, "g_s3b_pre0") && chain[15].gpu && partHas(30, "g_s3b_end");

    // NPU/GPU 流水调度：
    //   Stage-1：逐视角提交 GPU，tok_pre0 / mid1 每视角跑完立刻提交下一块 GPU；
    //   Stage-2：每 2 视角一组，mid 段每组先等上一 GPU 步的对应组，再算 post+pre 并提交下一 GPU 步；
    //   Stage-3：每 5 视角一组，RoPE 按视角提交；PRoPE 需两组拼成 10 视角长序列，只提交一次。
    // NNRt 始终只由当前线程串行调用；Vulkan 由 gpuWorker 的独立线程独占。
    auto runGpuPipeline = [&](bool allowRetry) -> bool {
        for (size_t k = 0; k < NP; ++k) {
            loadMs[k] = 0.0;
            partMs[k] = 0.0;
            ioMs[k] = 0.0;
            if (chain[k].gpu) partJson[k] = "{\"name\":\"gpu_attn\",\"loadMs\":0,\"inputs\":[],\"outputs\":[]}";
        }
        double gpuWaitMs = 0.0;
        using JobPtr = AsyncGpuAttentionWorker::JobPtr;
        std::vector<std::vector<JobPtr>> partJobs(NP);
        std::vector<std::vector<std::vector<JobPtr>>> unitJobs(NP);

        auto clearGpuJobs = [&](int g) {
            if (g < 0) return;
            partJobs[static_cast<size_t>(g)].clear();
            unitJobs[static_cast<size_t>(g)].clear();
        };
        auto waitJob = [&](const JobPtr &job) -> bool {
            if (!job) return true;
            const double t0 = MonoNowMs();
            std::string e;
            const bool ok = gpuWorker->Wait(job, e);
            gpuWaitMs += MonoNowMs() - t0;
            if (!ok) { fail("GPU attn: " + e); return false; }
            return true;
        };
        auto waitJobs = [&](const std::vector<JobPtr> &jobs) -> bool {
            for (const JobPtr &job : jobs) if (!waitJob(job)) return false;
            return true;
        };
        auto waitAllGpu = [&]() -> bool {
            const double t0 = MonoNowMs();
            std::string e;
            const bool ok = gpuWorker->WaitAll(e);
            gpuWaitMs += MonoNowMs() - t0;
            if (!ok) { fail("GPU attn: " + e); return false; }
            return true;
        };

        // 每个阶段开始时等上一阶段 GPU 全部结束，再一次性准备 q/k/v/ctx/x 整块缓冲。
        // 同一阶段内各 NPU 段按单元原位覆盖切片，不再 assign/重分配，避免覆盖仍在排队的 GPU 输入。
        auto prepareStage = [&](int gpuK) -> bool {
            if (!waitAllGpu()) return false;
            const PartSpec &g = chain[static_cast<size_t>(gpuK)];
            const size_t C = static_cast<size_t>(g.gpuHeads) * 64u;
            const size_t total = C * static_cast<size_t>(g.gpuL) * static_cast<size_t>(g.gpuViews) * 2u;
            for (const char *nm : {"q", "k", "v", "ctx", "x"}) {
                store[nm].assign(total, 0);
                storeF16[nm] = true;
            }
            OH_LOG_INFO(LOG_APP, "B005 pipeline stage buffers: q/k/v/ctx/x each %{public}zu MB",
                        total >> 20);
            return true;
        };

        auto submitUnitJobs = [&](int preK, int gpuK, int unit) -> bool {
            const PartSpec &pre = chain[static_cast<size_t>(preK)];
            const PartSpec &gp = chain[static_cast<size_t>(gpuK)];
            const int batch = pre.batchViews > 0 ? pre.batchViews : 1;
            const int preReps = pre.perView ? views : views / batch;
            if (unitJobs[static_cast<size_t>(gpuK)].empty()) {
                unitJobs[static_cast<size_t>(gpuK)].resize(static_cast<size_t>(preReps));
            }
            if (!storeF16["q"] || !storeF16["k"] || !storeF16["v"]) {
                fail("GPU pipeline expects FP16 q/k/v");
                return false;
            }
            const size_t C = static_cast<size_t>(gp.gpuHeads) * 64u;
            const int Vw = gp.gpuViews;
            const int grp = views / Vw;
            const int pack = gp.gpuPack;
            const size_t L = static_cast<size_t>(gp.gpuL);
            if (Vw <= 0 || grp <= 0 || pack <= 0 || pack > grp || (L % static_cast<size_t>(grp)) != 0) {
                fail("GPU pipeline: invalid gpuPack/Vw/L");
                return false;
            }
            const size_t Lv = L / static_cast<size_t>(grp);
            const size_t n = C * L;
            const size_t viewElems = C * Lv;
            const size_t totalElems = n * static_cast<size_t>(Vw);
            const uint16_t *qBase = reinterpret_cast<const uint16_t *>(store["q"].data());
            const uint16_t *kBase = reinterpret_cast<const uint16_t *>(store["k"].data());
            const uint16_t *vBase = reinterpret_cast<const uint16_t *>(store["v"].data());
            uint16_t *ctxBase = reinterpret_cast<uint16_t *>(store["ctx"].data());
            if (store["q"].size() < totalElems * 2u || store["k"].size() < totalElems * 2u ||
                store["v"].size() < totalElems * 2u || store["ctx"].size() < totalElems * 2u) {
                fail("GPU pipeline: stage buffer size mismatch");
                return false;
            }
            const size_t resizeHint = n * static_cast<size_t>(Vw) * 2u;
            auto makeJob = [&]() -> JobPtr {
                auto job = std::make_shared<AsyncGpuAttentionWorker::Job>();
                job->C = C;
                job->L = L;
                job->scale = 0.125f;
                job->resizeHint = ctx->res == kFastSide ? 0 : resizeHint;
                return job;
            };
            auto submit = [&](const JobPtr &job, int attachFrom, int attachTo) -> bool {
                if (!gpuWorker->Submit(job)) {
                    fail("GPU pipeline: submit failed");
                    return false;
                }
                partJobs[static_cast<size_t>(gpuK)].push_back(job);
                for (int u = attachFrom; u <= attachTo; ++u) {
                    if (u >= 0 && u < static_cast<int>(unitJobs[static_cast<size_t>(gpuK)].size()))
                        unitJobs[static_cast<size_t>(gpuK)][static_cast<size_t>(u)].push_back(job);
                }
                return true;
            };
            if (pack == grp) {
                if (batch % pack != 0) { fail("GPU pipeline: batch not divisible by pack"); return false; }
                const int seqsPerUnit = batch / pack;
                for (int j = 0; j < seqsPerUnit; ++j) {
                    const size_t seqIdx = static_cast<size_t>(unit * seqsPerUnit + j);
                    const size_t off = (static_cast<size_t>(unit * batch) + static_cast<size_t>(j * pack)) * viewElems;
                    if (seqIdx >= static_cast<size_t>(Vw) || off + n > totalElems) {
                        fail("GPU pipeline: sequence slice out of range");
                        return false;
                    }
                    JobPtr job = makeJob();
                    job->q = qBase + off;
                    job->k = kBase + off;
                    job->v = vBase + off;
                    job->ctx = ctxBase + seqIdx * n;
                    if (!submit(job, unit, unit)) return false;
                }
            } else {
                if (grp % pack != 0 || batch % pack != 0 || grp % batch != 0) {
                    fail("GPU pipeline: incompatible grp/pack/batch");
                    return false;
                }
                const int chunksPerSeq = grp / pack;
                const int unitsPerSeq = grp / batch;
                if ((unit + 1) % unitsPerSeq != 0) return true;
                const int seqIdx = unit / unitsPerSeq;
                if (seqIdx < 0 || seqIdx >= Vw) { fail("GPU pipeline: seqIdx out of range"); return false; }
                const size_t chunkElems = C * static_cast<size_t>(pack) * Lv;
                JobPtr job = makeJob();
                job->qbuf.resize(n);
                job->kbuf.resize(n);
                job->vbuf.resize(n);
                for (int j = 0; j < chunksPerSeq; ++j) {
                    const size_t chunk = static_cast<size_t>(seqIdx * chunksPerSeq + j);
                    const size_t dofs = static_cast<size_t>(j) * chunkElems;
                    std::memcpy(job->qbuf.data() + dofs, qBase + chunk * chunkElems, chunkElems * sizeof(uint16_t));
                    std::memcpy(job->kbuf.data() + dofs, kBase + chunk * chunkElems, chunkElems * sizeof(uint16_t));
                    std::memcpy(job->vbuf.data() + dofs, vBase + chunk * chunkElems, chunkElems * sizeof(uint16_t));
                }
                job->q = job->qbuf.data();
                job->k = job->kbuf.data();
                job->v = job->vbuf.data();
                job->ctx = ctxBase + static_cast<size_t>(seqIdx) * n;
                const int attachFrom = seqIdx * unitsPerSeq;
                const int attachTo = (seqIdx + 1) * unitsPerSeq - 1;
                if (!submit(job, attachFrom, attachTo)) return false;
            }
            return true;
        };

        // Stage-1 的 10 个视角彼此独立。把每 kStage1GpuBatch 个视角当作额外
        // head 打包进一次 FA2 dispatch，提高 GPU occupancy 并减少提交次数；
        // 每个视角仍只 attend 自己的 L 个 token。
        constexpr int kStage1GpuBatch = 2;
        auto submitStage1Batched = [&](int gpuK, int unit) -> bool {
            if ((unit + 1) % kStage1GpuBatch != 0) return true;
            const PartSpec &gp = chain[static_cast<size_t>(gpuK)];
            const size_t C = static_cast<size_t>(gp.gpuHeads) * 64u;
            const size_t L = static_cast<size_t>(gp.gpuL);
            const int Vw = gp.gpuViews;
            const size_t n = C * L;
            const size_t totalElems = n * static_cast<size_t>(Vw);
            if (Vw != views || C == 0 || L == 0 ||
                store["q"].size() < totalElems * 2u ||
                store["k"].size() < totalElems * 2u ||
                store["v"].size() < totalElems * 2u ||
                store["ctx"].size() < totalElems * 2u) {
                fail("GPU pipeline: invalid Stage-1 batch buffers");
                return false;
            }
            if (unitJobs[static_cast<size_t>(gpuK)].empty())
                unitJobs[static_cast<size_t>(gpuK)].resize(static_cast<size_t>(views));
            const uint16_t *qBase = reinterpret_cast<const uint16_t *>(store["q"].data());
            const uint16_t *kBase = reinterpret_cast<const uint16_t *>(store["k"].data());
            const uint16_t *vBase = reinterpret_cast<const uint16_t *>(store["v"].data());
            uint16_t *ctxBase = reinterpret_cast<uint16_t *>(store["ctx"].data());
            JobPtr job = std::make_shared<AsyncGpuAttentionWorker::Job>();
            job->C = C;
            job->L = L;
            job->scale = 0.125f;
            job->batchViews = static_cast<size_t>(kStage1GpuBatch);
            job->resizeHint = n * static_cast<size_t>(Vw) * 2u;
            const int first = unit + 1 - kStage1GpuBatch;
            for (int j = 0; j < kStage1GpuBatch; ++j) {
                const size_t off = static_cast<size_t>(first + j) * n;
                job->qs.push_back(qBase + off);
                job->ks.push_back(kBase + off);
                job->vs.push_back(vBase + off);
                job->ctxs.push_back(ctxBase + off);
            }
            if (!gpuWorker->Submit(job)) {
                fail("GPU pipeline: Stage-1 batch submit failed");
                return false;
            }
            partJobs[static_cast<size_t>(gpuK)].push_back(job);
            for (int u = first; u <= unit; ++u)
                unitJobs[static_cast<size_t>(gpuK)][static_cast<size_t>(u)].push_back(job);
            return true;
        };

        auto notifyGpuPart = [&](int gpuK) {
            ViewerNotifyTierReady(1, static_cast<double>(gpuK + 1) * 100.0 / static_cast<double>(NP),
                                  (std::string("第 ") + std::to_string(gpuK + 1) + "/" + std::to_string(NP) + " 段").c_str());
        };

        auto runNpuRetry = [&](size_t k, int clearGpuK,
                               const std::function<bool(int)> &before,
                               const std::function<bool(int)> &after,
                               bool reuseQkv, bool inPlaceX = false) -> bool {
            int started = -1;
            auto trackBefore = [&](int u) {
                started = u;
                return before ? before(u) : true;
            };
            if (runNpuPart(k, trackBefore, after, reuseQkv)) return true;
            if (!allowRetry) return false;
            // mid 段的 x 是原地读写：失败在 unit>0 时前几片已被 post 结果覆盖，重跑会把 post 再算一次
            if (inPlaceX && started > 0) {
                fail(std::string("pipeline retry unsafe after partial in-place x p") + std::to_string(k));
                return false;
            }
            OH_LOG_WARN(LOG_APP, "B005 pipeline retry p%{public}zu after %{public}s", k, err.c_str());
            if (!waitAllGpu()) return false;
            ctx->error.clear();
            err.clear();
            clearGpuJobs(clearGpuK);
            return runNpuPart(k, before, after, reuseQkv);
        };

        // ---- Stage-1：逐视角（10 条独立序列）----
        const int s1TokPre0 = 0, s1Gpu0 = 1, s1Mid1 = 2, s1Gpu1 = 3, s1End = 4;
        if (!prepareStage(s1Gpu0)) return false;
        if (!runNpuRetry(static_cast<size_t>(s1TokPre0), s1Gpu0, {},
                         [&](int u) { return submitStage1Batched(s1Gpu0, u); }, true)) return false;
        notifyGpuPart(s1Gpu0);
        if (!runNpuRetry(static_cast<size_t>(s1Mid1), s1Gpu1,
                         [&](int u) { return waitJobs(unitJobs[static_cast<size_t>(s1Gpu0)][static_cast<size_t>(u)]); },
                         [&](int u) { return submitStage1Batched(s1Gpu1, u); }, true, true)) return false;
        notifyGpuPart(s1Gpu1);
        if (!runNpuRetry(static_cast<size_t>(s1End), -1,
                         [&](int u) { return waitJobs(unitJobs[static_cast<size_t>(s1Gpu1)][static_cast<size_t>(u)]); },
                         {}, false)) return false;

        // ---- Stage-2：每 2 视角一组（5 组）----
        const int s2Pre0 = 5, s2Gpu0 = 6, s2End = 13;
        if (!prepareStage(s2Gpu0)) return false;
        if (!runNpuRetry(static_cast<size_t>(s2Pre0), s2Gpu0, {},
                         [&](int u) { return submitUnitJobs(s2Pre0, s2Gpu0, u); }, true)) return false;
        notifyGpuPart(s2Gpu0);
        int prevGpu = s2Gpu0;
        for (int i = 1; i <= 3; ++i) {
            const int mid = 7 + 2 * (i - 1);
            const int gpu = 8 + 2 * (i - 1);
            if (!runNpuRetry(static_cast<size_t>(mid), gpu,
                             [&](int u) { return waitJobs(unitJobs[static_cast<size_t>(prevGpu)][static_cast<size_t>(u)]); },
                             [&](int u) { return submitUnitJobs(mid, gpu, u); }, true, true)) return false;
            notifyGpuPart(gpu);
            prevGpu = gpu;
        }
        if (!runNpuRetry(static_cast<size_t>(s2End), -1,
                         [&](int u) { return waitJobs(unitJobs[static_cast<size_t>(prevGpu)][static_cast<size_t>(u)]); },
                         {}, false)) return false;

        // ---- Stage-3：每 5 视角一组（2 组）；奇数块 PRoPE 需两组拼 10 视角长序列 ----
        const int s3Pre0 = 14, s3Gpu0 = 15, s3End = 30;
        if (!prepareStage(s3Gpu0)) return false;
        if (!runNpuRetry(static_cast<size_t>(s3Pre0), s3Gpu0, {},
                         [&](int u) { return submitUnitJobs(s3Pre0, s3Gpu0, u); }, true)) return false;
        notifyGpuPart(s3Gpu0);
        prevGpu = s3Gpu0;
        for (int i = 1; i <= 7; ++i) {
            const int mid = 16 + 2 * (i - 1);
            const int gpu = 17 + 2 * (i - 1);
            if (!runNpuRetry(static_cast<size_t>(mid), gpu,
                             [&](int u) { return waitJobs(unitJobs[static_cast<size_t>(prevGpu)][static_cast<size_t>(u)]); },
                             [&](int u) { return submitUnitJobs(mid, gpu, u); }, true, true)) return false;
            notifyGpuPart(gpu);
            prevGpu = gpu;
        }
        if (!runNpuRetry(static_cast<size_t>(s3End), -1,
                         [&](int u) { return waitJobs(unitJobs[static_cast<size_t>(prevGpu)][static_cast<size_t>(u)]); },
                         {}, false)) return false;

        // ---- DPT / 高斯解码 ----
        for (size_t k = 31; k < NP; ++k) {
            if (!runPart(k)) {
                if (!allowRetry) return false;
                OH_LOG_WARN(LOG_APP, "B005 pipeline retry p%{public}zu after %{public}s", k, err.c_str());
                ctx->error.clear();
                err.clear();
                if (!runPart(k)) return false;
            }
        }
        if (!waitAllGpu()) return false;

        double gpuTotal = 0.0;
        for (size_t k = 0; k < NP; ++k) {
            if (!chain[k].gpu) continue;
            double sum = 0.0, ci = 0.0, cg = 0.0, co = 0.0;
            for (const JobPtr &job : partJobs[k]) {
                sum += job->ms;
                ci += job->copyInMs;
                cg += job->gpuMs;
                co += job->copyOutMs;
            }
            partMs[k] = sum;
            gpuTotal += sum;
            OH_LOG_INFO(LOG_APP, "B005 pipeline gpu p%{public}zu: jobs=%{public}zu total=%{public}.1f ms (copyIn=%{public}.1f kernel=%{public}.1f copyOut=%{public}.1f)",
                        k, partJobs[k].size(), sum, ci, cg, co);
        }
        lastGpuWaitMs = gpuWaitMs;
        lastGpuJobMs = gpuTotal;
        return true;
    };

    // 按顺序逐段：p0 → p1 → p2 → p3 → p4(×10 视角) → p5(×10 视角)
    // allowRetry: 预热轮里"加载后首次执行"偶发 0x56060020，允许对该段重试一次；计时轮不允许
    auto runChain = [&](double &totalMs, bool allowRetry) -> bool {
        totalMs = 0;
        const double wall0 = MonoNowMs();
        if (gpuPipelineSupported) {
            if (!runGpuPipeline(allowRetry)) return false;
        } else {
            for (size_t k = 0; k < NP; ++k) {
                if (!runPart(k)) {
                    if (!allowRetry) return false;
                    OH_LOG_WARN(LOG_APP, "B005 retry p%{public}zu after %{public}s", k, err.c_str());
                    ctx->error.clear();
                    if (!runPart(k)) return false;
                }
                totalMs += loadMs[k] + partMs[k] + ioMs[k];
            }
        }
        totalMs = MonoNowMs() - wall0;  // 以墙钟为准；分项之和只用于拆解
        if (gpuPipelineSupported) {
            double npuSum = 0.0, gpuSum = 0.0, loadSum = 0.0, ioSum = 0.0;
            for (size_t k = 0; k < NP; ++k) {
                if (chain[k].gpu) gpuSum += partMs[k]; else npuSum += partMs[k];
                loadSum += loadMs[k];
                ioSum += ioMs[k];
            }
            lastGpuJobMs = gpuSum;
            lastOverlapMs = std::max(0.0, npuSum + gpuSum + loadSum + ioSum - totalMs);
            OH_LOG_INFO(LOG_APP,
                        "B005 pipeline: wall=%{public}.1f ms npu=%{public}.1f gpu=%{public}.1f load=%{public}.1f io=%{public}.1f gpuWait=%{public}.1f overlap=%{public}.1f",
                        totalMs, npuSum, gpuSum, loadSum, ioSum, lastGpuWaitMs, lastOverlapMs);
        }
        return true;
    };

    double total = 0, firstMs = 0;
    if (ctx->recon) {   // 相机接入：只跑一次（允许首跑重试），结果写成场景
        if (!runChain(total, /*allowRetry=*/true)) return;
        if (!WriteB005Scene(ctx, store, allFx.empty() ? fxbuf : allFx, allC2w.empty() ? c2wbuf : allC2w, total, err)) { fail(err); return; }
        if (ctx->dump) {   // 落盘实际喂给模型的输入，供 PC 侧复现对拍
            auto dumpF = [&](const char *name, const std::vector<uint8_t> &buf) {
                FILE *fp = std::fopen((ctx->filesDir + "/b005/dump_" + name + ".f32").c_str(), "wb");
                if (fp) { std::fwrite(buf.data(), 1, buf.size(), fp); std::fclose(fp); }
            };
            dumpF("image256", store["image"]);
            dumpF("fx256", fxbuf);
            dumpF("c2w256", c2wbuf);
        }
        return;
    }
    int retries = 0;
    for (int i = 0; i < std::max(ctx->warmup, 0); ++i) {
        if (!runChain(total, /*allowRetry=*/true)) return;
        if (i == 0) firstMs = total;
    }
    std::vector<double> runs;
    for (int i = 0; i < std::max(ctx->times, 1); ++i) {
        if (!runChain(total, /*allowRetry=*/false)) return;
        runs.push_back(total);
        OH_LOG_INFO(LOG_APP, "B005 run %{public}d: %{public}.1f ms wall (npu %{public}.1f, load %{public}.1f, io %{public}.1f)", i + 1, total,
                    std::accumulate(partMs.begin(), partMs.end(), 0.0), std::accumulate(loadMs.begin(), loadMs.end(), 0.0),
                    std::accumulate(ioMs.begin(), ioMs.end(), 0.0));
    }
    double sum = 0, mn = INFINITY, mx = 0;
    for (double r : runs) { sum += r; mn = std::min(mn, r); mx = std::max(mx, r); }
    for (size_t k = 0; k < NP; ++k) js << (k ? "," : "") << partJson[k];
    js << "],\"firstRunMs\":" << firstMs << ",\"warmup\":" << ctx->warmup << ",\"times\":" << ctx->times << ",\"runsMs\":[";
    for (size_t i = 0; i < runs.size(); ++i) js << (i ? "," : "") << runs[i];
    js << "],\"meanMs\":" << (runs.empty() ? 0.0 : sum / static_cast<double>(runs.size()))
       << ",\"minMs\":" << (runs.empty() ? 0.0 : mn) << ",\"maxMs\":" << mx;
    js << ",\"lastPartMs\":[";     // 最后一次：各段 NPU 计算时间（p4/p5 为 10 视角之和）
    for (size_t k = 0; k < NP; ++k) js << (k ? "," : "") << partMs[k];
    js << "],\"lastLoadMs\":[";
    for (size_t k = 0; k < NP; ++k) js << (k ? "," : "") << loadMs[k];
    js << "],\"lastIoMs\":[";
    for (size_t k = 0; k < NP; ++k) js << (k ? "," : "") << ioMs[k];
    js << "],\"lastGpuWaitMs\":" << lastGpuWaitMs
       << ",\"lastGpuJobMs\":" << lastGpuJobMs
       << ",\"lastOverlapMs\":" << lastOverlapMs;

    // ---- 最终输出统计 + cos ----
    std::vector<uint8_t> refBuf;
    size_t refTotal = 0;
    std::vector<std::vector<uint8_t> *> outs;
    for (const char *n : chain[NP - 1].outNames) { outs.push_back(&store[n]); refTotal += store[n].size(); }
    const bool hasRef = ReadFileBytes(ctx->filesDir + "/" + ctx->inDir + "/" + kRefFile, refBuf) && refBuf.size() == refTotal;
    js << ",\"hasRef\":" << (hasRef ? "true" : "false") << ",\"outStats\":[";
    size_t off = 0;
    for (size_t i = 0; i < outs.size(); ++i) {
        const size_t n = outs[i]->size() / sizeof(float);
        const float *outp = reinterpret_cast<const float *>(outs[i]->data());
        const float *ref = hasRef ? reinterpret_cast<const float *>(refBuf.data() + off) : nullptr;
        OutStats st = Analyze(outp, n, ref);
        js << (i ? "," : "") << "{\"name\":\"" << chain[NP - 1].outNames[i] << "\",\"n\":" << st.n
           << ",\"nans\":" << st.nans << ",\"min\":" << st.vmin << ",\"max\":" << st.vmax << ",\"mean\":" << st.mean
           << ",\"cos\":" << (std::isnan(st.cos) ? std::string("null") : std::to_string(st.cos))
           << ",\"mae\":" << (std::isnan(st.mae) ? std::string("null") : std::to_string(st.mae)) << "}";
        off += outs[i]->size();
    }
    js << "]}";
    ctx->result = js.str();
}


void CompleteWrap(napi_env env, napi_status status, void *data) {
    auto *w = static_cast<WorkWrap *>(data);
    napi_value resolve, reject;
    if (w->ctx->error.empty()) {
        napi_create_string_utf8(env, w->ctx->result.c_str(), NAPI_AUTO_LENGTH, &resolve);
        napi_resolve_deferred(env, w->deferred, resolve);
    } else {
        napi_create_string_utf8(env, w->ctx->result.empty() ? w->ctx->error.c_str() : w->ctx->result.c_str(),
                                NAPI_AUTO_LENGTH, &reject);
        napi_reject_deferred(env, w->deferred, reject);
    }
    delete w->ctx;
    delete w;
}

}  // namespace

bool GetStringArgB005(napi_env env, napi_value val, std::string &out) {
    size_t len = 0;
    if (napi_get_value_string_utf8(env, val, nullptr, 0, &len) != napi_ok) return false;
    out.resize(len + 1);
    size_t written = 0;
    if (napi_get_value_string_utf8(env, val, out.data(), out.size(), &written) != napi_ok) return false;
    out.resize(written);
    return true;
}

napi_value RunB005Bench(napi_env env, napi_callback_info info) {
    // (modelsDir, filesDir, warmup, times, dump?, inDir?, res?)：inDir 为测试向量目录（相对 filesDir），res 决定 omc 文件名
    size_t argc = 9;
    napi_value args[9] = {nullptr};
    if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 4) {
        napi_throw_error(env, nullptr, "runB005Bench expects (modelsDir, filesDir, warmup, times)");
        return nullptr;
    }
    auto *ctx = new B005Ctx();
    ctx->inDir = "b005";
    bool ok = GetStringArgB005(env, args[0], ctx->modelsDir) && GetStringArgB005(env, args[1], ctx->filesDir);
    ok = ok && (napi_get_value_int32(env, args[2], &ctx->warmup) == napi_ok);
    ok = ok && (napi_get_value_int32(env, args[3], &ctx->times) == napi_ok);
    if (argc >= 5) { napi_get_value_bool(env, args[4], &ctx->dump); }
    if (argc >= 6) { GetStringArgB005(env, args[5], ctx->inDir); }
    if (argc >= 7) { napi_get_value_int32(env, args[6], &ctx->res); }
    // 第 8 参 perfHints：是否开 performance/band hints（默认关；同事实测开了反而慢）
    if (argc >= 8) { bool ph = false; napi_get_value_bool(env, args[7], &ph); g_nnPerfHints = ph; }
    if (argc >= 9) { napi_get_value_bool(env, args[8], &ctx->gpuAttn); }
    if (!ok) {
        delete ctx;
        napi_throw_error(env, nullptr, "invalid runB005Bench arguments");
        return nullptr;
    }
    napi_deferred deferred;
    napi_value promise;
    napi_create_promise(env, &deferred, &promise);
    auto *w = new WorkWrap{ctx, deferred};
    napi_value name;
    napi_create_string_utf8(env, "B005BenchWork", NAPI_AUTO_LENGTH, &name);
    napi_async_work work;
    napi_create_async_work(env, nullptr, name, Execute, CompleteWrap, w, &work);
    napi_queue_async_work(env, work);
    return promise;
}

napi_value RunB005Recon(napi_env env, napi_callback_info info) {
    // (modelsDir, filesDir, workDir, sceneDir, sceneName[, res[, gpuAttn]])：用采集产物跑 B005，写 scenes/<id>/scene.ply + cameras.json
    size_t argc = 7;
    napi_value args[7] = {nullptr};
    if (napi_get_cb_info(env, info, &argc, args, nullptr, nullptr) != napi_ok || argc < 5) {
        napi_throw_error(env, nullptr, "runB005Recon expects (modelsDir, filesDir, workDir, sceneDir, sceneName)");
        return nullptr;
    }
    auto *ctx = new B005Ctx();
    ctx->recon = true;
    ctx->startedMs = MonoNowMs();
    // 默认 768² + GPU 注意力链（同事架构：19 段 NPU + Vulkan FA2）；传 res=256, gpuAttn=false 可退回 NPU 整段链
    ctx->res = 768;
    ctx->gpuAttn = true;
    ctx->dump = true;   // 重建时总是落盘实际输入（image/fx/c2w），供 PC 侧对拍
    ctx->warmup = 0;
    ctx->times = 1;
    bool ok = GetStringArgB005(env, args[0], ctx->modelsDir) && GetStringArgB005(env, args[1], ctx->filesDir) &&
              GetStringArgB005(env, args[2], ctx->workDir) && GetStringArgB005(env, args[3], ctx->sceneDir) &&
              GetStringArgB005(env, args[4], ctx->sceneName);
    if (argc >= 6) { napi_get_value_int32(env, args[5], &ctx->res); }
    if (argc >= 7) { napi_get_value_bool(env, args[6], &ctx->gpuAttn); }
    if (!ok) {
        delete ctx;
        napi_throw_error(env, nullptr, "invalid runB005Recon arguments");
        return nullptr;
    }
    napi_deferred deferred;
    napi_value promise;
    napi_create_promise(env, &deferred, &promise);
    auto *w = new WorkWrap{ctx, deferred};
    napi_value name;
    napi_create_string_utf8(env, "B005ReconWork", NAPI_AUTO_LENGTH, &name);
    napi_async_work work;
    napi_create_async_work(env, nullptr, name, Execute, CompleteWrap, w, &work);
    napi_queue_async_work(env, work);
    return promise;
}

}  // namespace loopgs
