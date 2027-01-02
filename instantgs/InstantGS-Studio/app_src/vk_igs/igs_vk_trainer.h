#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <functional>
#include <string>
#include <vector>
#include <map>

#include "spirv_igs_train.h"

namespace loopgs::igs {

inline constexpr uint32_t kTrainMaxGauss = 120000u;
inline constexpr uint32_t kTrainFineGauss = 160000u;
inline constexpr uint32_t kTrainDenseGauss = 192000u;
static_assert(kTrainFineGauss%32u==0 && kTrainFineGauss<kTrainDenseGauss);
// Density prefix scans at most three blocks per lane. Four slots need two tag bits.
static_assert(kTrainDenseGauss%32u==0 && kTrainDenseGauss<(1u<<18) && kTrainDenseGauss<=256u*256u*3u);
inline constexpr uint32_t kTrainMaxTiles = 1764u;
inline constexpr uint32_t kTrainMaxEntries = 1000000u;
inline constexpr uint32_t kTrainSlotsPerGauss = 25u;
inline constexpr uint32_t kTrainMaxViews = 32u; // Legacy two-level allocation
// A single packed level reuses the same target buffer for all Studio cameras.
inline constexpr uint32_t kPackedMaxViews = 40u;
inline constexpr uint32_t kTrainMaxN = 336u * 336u;
inline constexpr uint32_t kTrainDetailSide = 432u;
inline constexpr uint32_t kTrainUltraSide = 480u;
static_assert(kTrainUltraSide%48u==0 && kTrainUltraSide<=512u);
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
    float axes[4]; // sigma Y/Z, mZ, vZ. Y moments use m/v[17].
    float quat[4], quatM[4], quatV[4]; // wxyz
};
static_assert(sizeof(IgsGaussGpu) == 352, "IgsGaussGpu layout");

// A 32-row bank stores each 16-byte field as a separate plane. Scoring
// reads visibility and can update the opacity lane on the final handoff.
// The first three v moments straddle the m[16..17]/v[0..1] boundary.
struct alignas(16) IgsRebaseRow {
    float pSigma[4],colorAlpha[4],intervalGrad[4];
    uint32_t flags[4];
    float m[4],endM[2],v[6],axes[4],quat[4];

    static constexpr uint32_t fields[]={0,1,6,7,8,12,13,18,19};
    template<bool store>
    static void Copy(unsigned char* bank,void* rows,size_t n,bool opacity=false) {
        auto* cpu=static_cast<unsigned char*>(rows);
        for(size_t base=0;base<n;base+=32) {
            const size_t count=std::min<size_t>(32,n-base);
            for(size_t k=0;k<9;++k) {
                if(store && (k==3 || (!opacity && k==1)))continue;
                auto* plane=bank+16*(base*22+fields[k]*32);
                for(size_t j=0;j<count;++j) {
                    auto* field=cpu+sizeof(IgsRebaseRow)*(base+j)+16*k;
                    if constexpr(store)std::memcpy(plane+16*j,field,16);
                    else std::memcpy(field,plane+16*j,16);
                }
            }
        }
    }
    static void Insert(unsigned char* bank,uint32_t index,const IgsGaussGpu& row) {
        auto* src=reinterpret_cast<const unsigned char*>(&row);
        auto* lane=bank+16*((index&~31u)*22+(index&31u));
        for(size_t k=0;k<22;++k)std::memcpy(lane+16*32*k,src+16*k,16);
    }
};
static_assert(sizeof(IgsRebaseRow)==144 && offsetof(IgsGaussGpu,v)==200 &&
              offsetof(IgsGaussGpu,quat)==304 && offsetof(IgsRebaseRow,v)==88);

// Allocation size and optional legacy shader layout only. Current shaders
// use a 64-byte raster record and separate 16-byte geometry and SH arrays.
// B_PROJ is private to the GPU, never mapped into this host structure.
struct alignas(16) IgsTrainProjGpu {
    float uvIa[4];
    float rgbWide[4];
    int32_t bbox[4];
    float geo[4];
    float basis[4];
    float conic[4];
};
static_assert(sizeof(IgsTrainProjGpu) == 96, "IgsTrainProjGpu layout");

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
        bool quarter = false, solo = false, phase = false;
        bool refineColor=false, fullSupport=false;
        uint32_t rateOverride=0;
        float guardStrength=0.f,axisPixels=0.f;
        float visibility=0.f,transmittance=0.f;
        int scoreA=-1,scoreB=-1; // Original camera IDs, independent of segment-local slots.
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
    uint32_t SubgroupOps() const { return subgroup_ops_; }
    uint32_t SharedMemoryBytes() const { return shared_bytes_; }
    uint32_t DescriptorLimit() const { return descriptor_limit_; }
    void PreferDeviceMemory(bool on) { prefer_local_=on; }
    uint32_t ModelMemory() const { return bufs_[B_GAUSS].properties; }
    uint32_t ScratchMemory() const { return bufs_[B_PROJ].properties; }
    uint32_t TargetMemory() const { return bufs_[B_TARGET].properties; }
    uint64_t AllocatedBytes() const {
        uint64_t bytes=0;
        for (const auto &b:bufs_) bytes+=b.capacity;
        for (const auto &b:second_) bytes+=b.capacity;
        return bytes;
    }
    uint32_t ShaderFeatures() const { return shader_features_; }
    void SetAtom(bool on) { atomic_=on; }
    void SetMoment(bool on) { moment_=on; }
    void SetCompactPair(bool on) { compact_pair_=on; }
    void SetDual(bool on) { dual_=on; }
    uint32_t DualSteps() const { return dual_steps_; }
    void SetFinePool(bool on,uint32_t side=336u,bool dense=false) {
        if(ready_)return;
        capacity_=on?(dense?kTrainDenseGauss:kTrainFineGauss):kTrainMaxGauss;
        high_side_=(side==kTrainDetailSide || side==kTrainUltraSide)?side:336u;
    }
    void SetBank(bool on) { bank_=on; }
    // Configure before Init. Regression runs reserve the largest variant
    // once and can subsequently switch to a lower degree.
    void SetHigher(int degree,uint32_t first2=1,uint32_t first3=1,bool grouped=false) {
        higher_=degree==3?12u:degree==2?5u:0u;
        grouped_=degree==3 && grouped;
        if(!ready_) reserved_sh_=SHPlanes(higher_);
        sh2_=first2;sh3_=first3;
    }
    uint32_t SHPlanes(uint32_t active) const {return grouped_?3u*((active+3u)/4u):active;}
    uint32_t HigherTerms(uint32_t token) const {
        return !higher_ || token<sh2_ ? 0u : (higher_==12u && token>=sh3_ ? 12u : 5u);
    }
    // Available after ReadState / a synchronous nonresident segment.
    IgsFloat4 ReadSH(uint32_t i,uint32_t k,uint32_t field=0) const {
        IgsFloat4 v{};
        if(i<capacity_ && k<higher_ && SHPlanes(higher_)<=reserved_sh_ && field<3u) {
            if(grouped_) {
                float col[3];
                for(uint32_t c=0;c<3;++c) {
                    size_t n=(22u+3u*(3u*(k/4u)+c)+field)*capacity_+i;
                    std::memcpy(col+c,static_cast<const uint8_t*>(bufs_[B_GAUSS].mapped)+16*n+4*(k&3u),4);
                }
                return {col[0],col[1],col[2],0.f};
            }
            size_t n=(22u+k*3u+field)*capacity_+i;
            std::memcpy(&v,static_cast<const uint8_t*>(bufs_[B_GAUSS].mapped)+16*n,sizeof(v));
        }
        return v;
    }
    // Right, down, forward and eye with intrinsics in lane w, then 11x11 depths.
    struct GuardView { IgsFloat4 right,down,z,eye; float depth[121]{},padding[3]{}; };
    static_assert(sizeof(GuardView)==140*sizeof(float));
    void SetGuard(std::vector<GuardView> frames) { guard_=std::move(frames); }
    void SetQualityViews(uint32_t n,bool dualQuality=false) {
        quality_views_=n;
        dual_quality_=dualQuality;
        quality_eye_.assign(n,0);
    }
    static constexpr uint32_t kQualityCells=16u*12u;
    const IgsFloat4* QualityRow(uint32_t view) const {
        const auto& buffer=quality_eye_[view]?second_[B_WORK]:bufs_[B_WORK];
        return static_cast<const IgsFloat4*>(buffer.mapped)+quality_base_+view*kQualityCells;
    }
    void SetAffine(bool on) {affine_=on;}
    void SetSweep(uint32_t v) {sweep_=v;}
    void SetStrip(uint32_t mode) {strip_=mode;}
    void SetContraction(uint32_t mode) {contract_=mode;}
    void SetRates(uint32_t bits) {rates_=bits&~7u;}
    void SetEyes(bool pair) {eye_=pair;}
    void SetTrainingWindow(uint32_t options,uint32_t tail,float ema,float alpha,float trans) {
        options_=options; tail_=tail; ema_=ema; train_alpha_=alpha; train_trans_=trans;
    }
    void SetOrder(uint32_t flags) {order_=flags;}
    void SetLight(uint32_t maxCount,uint32_t joinFrom=0u) {light_=maxCount;joint_=joinFrom;}
    void SetHighReduce(bool on,bool four=false,bool planes=false) {
        high_reduce_=on; four_slots_=four; sh_planes_=planes;
    }
    void SetHighSlots(uint32_t n) { high_slots_=std::min(n,8u); }
    void SetBandAdam(bool on,bool one=false) { band_adam_=on; one_adam_=one; }
    void SetMaskLast(bool on) { mask_last_=on; }
    void SetHighSort(uint32_t mode,bool mid=false) { high_sort_=mode; mid_bins_=mid; }
    struct AdamLog {
        unsigned targets[5]{}, next=0, bandDiff=0, oneDiff=0;
        struct Delta {uint32_t token, words; const char* kernel; double peak;};
        std::vector<Delta> deltas;
        struct Sample { uint32_t token,side,a,b,count,terms,round; const char* kernel; double ms; };
        std::vector<Sample> samples;
        template<class Stream> void Write(Stream& out) const {
            if(samples.empty())return;
            out<<",\"adamReplay\":[";
            for(const auto& v:samples) {
                if(&v!=&samples.front())out<<",";
                out<<"{\"step\":"<<v.token<<",\"side\":"<<v.side<<",\"a\":"<<v.a<<",\"b\":"<<v.b
                   <<",\"live\":"<<v.count<<",\"terms\":"<<v.terms<<",\"round\":"<<v.round
                   <<",\"kernel\":\""<<v.kernel<<"\",\"ms\":"<<v.ms<<"}";
            }
            out<<"],\"adamVerified\":"<<next<<",\"bandDiff\":"<<bandDiff<<",\"oneDiff\":"<<oneDiff;
            out<<",\"adamDeltas\":[";
            for(const auto& v:deltas) {
                if(&v!=&deltas.front())out<<",";
                out<<"{\"step\":"<<v.token<<",\"kernel\":\""<<v.kernel
                   <<"\",\"words\":"<<v.words<<",\"peak\":"<<v.peak<<"}";
            }
            out<<"]";
        }
    };
    void SetAdamReplay(AdamLog* log) { adam_log_=log; }
    struct ReplayLog {
        struct Sample {
            uint32_t step, a, b, jobsA, jobsB, repeat;
            std::string kernel;
            double ms;
        };
        struct Check {
            uint32_t step, rows, mismatches;
            std::string kernel;
            double relL2, maxAbs;
        };
        std::vector<Sample> samples;
        std::vector<Check> checks;
        unsigned segments=0, side=336, targets[3]{};
        bool Capture(const StepDesc& step) {
            if((step.high?336u:step.quarter?84u:168u)!=side)return false;
            if(step.high) {
                unsigned i=segments++;
                return i==0 || i==2 || i==4;
            }
            if(segments==3 || step.token<targets[segments])return false;
            ++segments;
            return true;
        }
        template<class Stream> void Write(Stream& out) const {
            if(samples.empty())return;
            out<<",\"replaySide\":"<<side<<",\"replay\":[";
            bool comma=false;
            for(auto& v:samples) {
                if(comma)out<<",";
                out<<"["<<v.step<<","<<v.a<<","<<v.b<<","<<v.jobsA<<","<<v.jobsB
                   <<","<<v.repeat<<",\""<<v.kernel<<"\","<<v.ms<<"]";
                comma=true;
            }
            out<<"],\"replayCheck\":[";
            comma=false;
            for(auto& v:checks) {
                if(comma)out<<",";
                out<<"["<<v.step<<",\""<<v.kernel<<"\","<<v.rows<<","<<v.mismatches
                   <<","<<v.relL2<<","<<v.maxAbs<<"]";
                comma=true;
            }
            out<<"]";
        }
    };
    void SetReplay(ReplayLog* log) { replay_=log; }
    enum ScaleBackward : uint32_t { MidRow=0, MidMirror=1, MidFold=2, MidVectorFold=3 };
    void SetMidBackward(ScaleBackward mode) { mid_back_=mode; }
    void SetLowBackward(ScaleBackward mode) { low_back_=mode; }
    void SetHighBackward(uint32_t mode,bool weave=false) { high_back_=mode; weave_=weave; }
    void SetTileCut(uint32_t threshold) { tile_cut_=threshold; }
    void SetRaster(uint32_t waveUntil,uint32_t lane) {wave_until_=waveUntil;lane_=lane;}
    void SetVariants(bool reg,bool duo,bool dot) { reg_=reg; duo_=duo; dot_=dot; }
    // Compact row-major 64-column input, overwritten by six moments per
    // row. Configure before initialization so no buffer is charged to the
    // ordinary Vulkan path. The callback owns accelerator resources.
    using MomentReducer=std::function<bool(void*,uint32_t,std::string&)>;
    void SetMomentReducer(MomentReducer fn,bool half) {
        reducer_=std::move(fn); half_rows_=half;
    }
    double MomentBridgeMs() const { return bridge_ms_; }
    double MomentWaitMs() const { return bridge_wait_ms_; }
    void SetQuality(bool absRank,bool slowXYZ=false,bool logit=false,bool slowRGB=false,
                    bool touched=false,bool normalized=false,bool dssim=false,bool stretch=false,bool cool=false) {
        abs_rank_=absRank;
        quality_flags_=uint32_t(absRank)*16384u | uint32_t(slowXYZ)*32768u |
            uint32_t(logit)*65536u | uint32_t(slowRGB)*131072u |
            uint32_t(touched)*262144u | uint32_t(normalized)*524288u | uint32_t(dssim)*1048576u |
            uint32_t(stretch)*2097152u | uint32_t(cool)*4194304u;
    }
    void SetPatchLoss(bool on) { patch_loss_=on; }
    // Rasterization streams no more than 32 targets at once. The optional
    // final scale bound uses the whole training path (positions only).
    bool SetCenters(const std::vector<IgsFloat4>& in) {
        if(ready_ || in.size()>65535u) return false;
        centers_=in;
        return true;
    }
    // Called after the segment fence. Keep the allocation and layout fixed.
    bool RefreshCenters(const std::vector<IgsFloat4>& in) {
        if(!ready_ || in.size()!=centers_.size() || in.empty())return false;
        centers_=in;
        auto* dst=static_cast<float*>(bufs_[B_LOOKUP].mapped)+4096;
        std::memcpy(dst,in.data(),in.size()*sizeof(IgsFloat4));
        return FlushWhole(bufs_[B_LOOKUP]);
    }
    void SetLoss(uint32_t win,float l1=0,float ss=0) {
        pool_=win;l1_weight_=l1;ssim_weight_=ss;
    }
    bool SupportsAtom() const { return StreamSupported() && (shader_features_&32u); }
    // Preview runs do not call the diagnostic trainer. Keep all pipelines
    // available by default to support the regression and probe APIs.
    void SetPreviewMode(bool density,bool tune) {
        preview_mode_=true; need_density_=density; tune_=tune;
    }
    uint32_t PipelineCount() const {
        uint32_t n=0; for (auto p:pipes_) if (p) ++n; return n;
    }
    uint32_t SegmentCount() const { return segments_; }
    uint32_t DenseTileMax() const { return dense_tile_max_; }
    double DebugFinalX() const { return dbg_final_x_; }
    double DebugMsePixel() const { return dbg_mse_pixel_; }
    double DebugLossX() const { return dbg_loss_x_; }
    double DebugViewMse() const { return dbg_view_mse_; }
    double DebugTargetX() const { return dbg_target_x_; }
    double DebugTileGrad0() const { return dbg_tilegrad0_; }
    void SetProfile(bool on) { profile_ = on; }
    struct OpTime { double ms=0; uint32_t calls=0; };
    using OpTimes = std::map<std::string,OpTime>;
    void SetOpTimes(OpTimes* out) { op_times_=out; }
    bool RankSupported() const { return StreamSupported() && shared_bytes_>=24576u; }
    void SetRankSort(bool on,bool adaptive=false) { rank_sort_=on; adaptive_rank_=adaptive; }
    void SetFusion(bool on,bool merge=false,uint32_t lean=0) {
        fused_=on; merged_adam_=merge; lean_=lean;
    }
    void SetStream(bool early, bool sparse, bool telemetry=false,bool warp=false,bool block=false,uint32_t cache=0) {
        block_backward_=block&&early;
        cache_mode_=early?cache:0;
        stream_flags_ = uint32_t(early)*64u | uint32_t(sparse)*128u | uint32_t(telemetry)*256u |
            uint32_t(warp && (early||sparse))*512u | uint32_t(block_backward_)*1024u;
    }
    bool StreamSupported() const {
        return shuffle32_ && (subgroup_ops_ & VK_SUBGROUP_FEATURE_VOTE_BIT) &&
               (subgroup_ops_ & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
    }
    uint32_t ResidentCount() const { return resident_count_; }
    // Only after a completed, paired 336² segment. RunSegment has already
    // invalidated both mapped work buffers. Average 16 samples per 8x8 cell.
    bool IdleTransmittance(bool second,std::array<float,42*42>& cells,
                           unsigned view=0,std::array<float,42*42>* deficit=nullptr) const {
        if(!ready_ || !dual_ || packed_width_!=336u || high_side_!=336u)return false;
        const auto *pixels=static_cast<const IgsFloat4*>((second?second_:bufs_)[B_WORK].mapped);
        if(!pixels || (deficit && (view>=n_views_ || !bufs_[B_TARGET].mapped)))return false;
        const auto* target=deficit?static_cast<const IgsFloat4*>(bufs_[B_TARGET].mapped)+view*336u*336u:nullptr;
        for(int y=0;y<42;++y)for(int x=0;x<42;++x) {
            float sum=0,delta=0;
            for(int j=1;j<8;j+=2)for(int i=1;i<8;i+=2) {
                unsigned k=(y*8+j)*336+x*8+i;
                const auto& a=pixels[k];
                sum+=a.w;
                if(target) {
                    const auto& b=target[k];
                    delta+=(b.x-a.x)+2.f*(b.y-a.y)+(b.z-a.z);
                }
            }
            if(deficit) {
                if(!std::isfinite(delta))return false;
                (*deficit)[y*42+x]=delta/64.f;
            }
            if(!(sum>=0 && sum<=16.f))return false;
            cells[y*42+x]=sum/16.f;
        }
        return true;
    }
    // The GPU reduction reuses the per-pixel MSE plane. Read the final
    // colours and the packed training target after RunSegment invalidation.
    bool IdlePatchError(unsigned view,bool second,std::array<float,42*42>& cells,
                        std::array<float,42*42>* deficit=nullptr) const {
        if(!ready_ || !dual_ || view>=n_views_ || packed_width_!=336u || high_side_!=336u)return false;
        const auto *pixels=static_cast<const IgsFloat4*>((second?second_:bufs_)[B_WORK].mapped);
        const auto *targets=static_cast<const IgsFloat4*>(bufs_[B_TARGET].mapped);
        if(!pixels || !targets)return false;
        targets+=view*336u*336u;
        for(int y=0;y<42;++y)for(int x=0;x<42;++x) {
            float sum=0,delta=0;
            for(int j=0;j<8;++j)for(int i=0;i<8;++i) {
                unsigned k=(y*8+j)*336+x*8+i;
                const auto &a=pixels[k], &b=targets[k];
                float r=a.x-b.x,g=a.y-b.y,t=a.z-b.z;
                sum+=r*r+g*g+t*t;
                // Same 16 samples as IdleTransmittance, with the RGB data already in registers.
                if(deficit && (i&1) && (j&1))delta-=r+2.f*g+t;
            }
            if(!std::isfinite(sum) || !std::isfinite(delta))return false;
            if(deficit)(*deficit)[y*42+x]=delta/64.f;
            cells[y*42+x]=sum/192.f;
        }
        return true;
    }
    // For validation after a completed segment. Retain the resident data
    // for the subsequent density pass. Does not transfer the full model.
    bool InspectResidentSH(std::vector<IgsGaussGpu>* snapshot=nullptr) {
        if (!ready_ || !resident_count_ || !higher_ || !InvalidateWhole(bufs_[B_GAUSS])) return false;
        if(snapshot) {
            snapshot->resize(resident_count_);
            DownloadGauss(*snapshot);
        }
        return true;
    }
    bool UploadState(const std::vector<IgsGaussGpu>& in, std::string& err) {
        if (!ready_ || resident_count_ || in.empty() || in.size()>capacity_) {
            err="Invalid initial model"; return false;
        }
        UploadGauss(in);
        if (!FlushWhole(bufs_[B_GAUSS])) { err="Initial model flush failed"; return false; }
        resident_count_=uint32_t(in.size());
        return true;
    }
    // The dispatcher must finish every chunk before the Vulkan flush.
    using BankDispatch=void (*)(int,const std::function<void(int,int)>&);
    // Unlike UploadState, retain the SH2/3 parameters and moment planes.
    bool ReadRebase(std::vector<IgsRebaseRow>& rows) {
        if(!ready_ || !bank_ || !resident_count_ || !InvalidateWhole(bufs_[B_GAUSS]))return false;
        rows.resize(resident_count_);
        IgsRebaseRow::Copy<false>(static_cast<unsigned char*>(bufs_[B_GAUSS].mapped),
                                   rows.data(),rows.size());
        resident_count_=0;
        return true;
    }
    bool WriteRebase(std::vector<IgsRebaseRow>& rows,const std::vector<uint32_t>& replaced,
                     const std::vector<IgsGaussGpu>& born,bool opacity) {
        if(!ready_ || !bank_ || resident_count_ || rows.empty() || rows.size()>capacity_ ||
           replaced.size()!=born.size())return false;
        auto* bank=static_cast<unsigned char*>(bufs_[B_GAUSS].mapped);
        IgsRebaseRow::Copy<true>(bank,rows.data(),rows.size(),opacity);
        for(size_t i=0;i<replaced.size();++i) {
            if(replaced[i]>=rows.size())return false;
            IgsRebaseRow::Insert(bank,replaced[i],born[i]);
        }
        return FinishGeometry(rows.size(),replaced);
    }
    bool RestoreGeometry(const std::vector<IgsGaussGpu>& state,const std::vector<uint32_t>& replaced,
                         BankDispatch dispatch=nullptr) {
        if(!ready_ || !bank_ || resident_count_ || state.empty() || state.size()>capacity_)return false;
        CopyBank<true>(static_cast<unsigned char*>(bufs_[B_GAUSS].mapped),
                       reinterpret_cast<const unsigned char*>(state.data()),state.size(),dispatch);
        return FinishGeometry(state.size(),replaced);
    }
private:
    bool FinishGeometry(size_t count,const std::vector<uint32_t>& replaced) {
        // Only new rows need zero SH2/3 parameters and Adam moments.
        auto* bank=static_cast<IgsFloat4*>(bufs_[B_GAUSS].mapped);
        for(uint32_t plane=0;plane<3u*SHPlanes(higher_);++plane)
            for(auto i:replaced)bank[(22u+plane)*capacity_+i]={};
        if(!FlushWhole(bufs_[B_GAUSS]))return false;
        resident_count_=uint32_t(count);
        return true;
    }
public:
    bool ReadState(std::vector<IgsGaussGpu>& out, std::string& err, bool keep=false,
                   BankDispatch dispatch=nullptr) {
        if (!ready_ || !resident_count_ || !InvalidateWhole(bufs_[B_GAUSS])) {
            err="No readable resident state"; return false;
        }
        out.resize(resident_count_);
        DownloadGauss(out,dispatch);
        if(!keep) resident_count_=0;
        return true;
    }
    uint32_t StreamCount(unsigned stat) const {
        return stat<3u ? static_cast<const uint32_t*>(bufs_[B_TILE_META].mapped)[OverflowIndex()+2u+stat] : 0;
    }
    // Segment counters at 25..31, between the moment count and the job list.
    uint32_t TileStat(uint32_t bin) const {
        return bin<7u ? static_cast<const uint32_t*>(bufs_[B_TILE_META].mapped)[OverflowIndex()+25u+bin] : 0u;
    }
    struct Density {
        uint32_t capacity=0, cap=0;
        bool reset=false,warm=false,recycle=false,rebalance=false,commitEma=false,restart=false;
        float rate=0,alphaCut=0,minRadius=0;
        uint32_t limitRadius=0;
    };
    struct DensityResult {
        uint32_t added=0,replaced=0,pruned=0;
        double gpuMs=0;
    };
    // The last gradient tile is dead after Adam. Use that allocation as the
    // next state buffer, then swap both the host view and the descriptor set.
    // Only scalar event metadata crosses the device boundary.
    bool ApplyDensity(const Density& d,DensityResult& out,std::string& err) {
        if(d.limitRadius && (d.limitRadius>99u || centers_.empty() || d.cap)) {
            err="Camera scale limit needs centres and a prune-only event";return false;
        }
        if (!ready_ || !resident_count_ || resident_count_>d.capacity ||
            d.capacity>capacity_ || !(geometry_&1u) || d.rate<0.f || d.rate>1.f) {
            err="Invalid density event"; return false;
        }
        auto* m=static_cast<uint32_t*>(bufs_[B_TILE_META].mapped)+OverflowIndex()+5u;
        std::fill_n(m,11u,0u);
        if (!FlushWhole(bufs_[B_TILE_META])) { err="Density counters flush failed"; return false; }
        VkCommandBufferBeginInfo begin{};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd_,&begin)!=VK_SUCCESS) { err="Begin density failed"; return false; }
        vkCmdBindDescriptorSets(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pl_,0,1,&desc_set_,0,nullptr);
        Push pc{};
        pc.u0=resident_count_; pc.u1=d.capacity; pc.u2=d.cap;
        pc.u3=uint32_t(d.reset)|uint32_t(d.warm)*2u|uint32_t(d.recycle)*4u|8u|uint32_t(d.rebalance)*16u|
              uint32_t(d.commitEma)*32u|uint32_t(d.restart)*64u;
        pc.f0=d.alphaCut; pc.f1=d.minRadius; pc.f3=d.rate;
        uint32_t blocks=(resident_count_+255u)/256u;
        const bool oldProfile=profile_;
        profile_=false;
        Dispatch(bank_?P_BANK_MARK:P_DENS_MARK,blocks,1,1,pc);
        Dispatch(P_DENS_CUT,1,1,1,pc);
        Dispatch(P_DENS_SCAN,blocks,1,1,pc);
        Dispatch(P_DENS_PREFIX,1,1,1,pc);
        if(d.limitRadius) pc.u3|=uint32_t(centers_.size())<<16u;
        pc.options=(SHPlanes(higher_)<<24u)|(d.limitRadius<<8u);
        Dispatch(higher_?P_SH_APPLY:bank_?P_BANK_APPLY:P_DENS_APPLY,blocks,1,1,pc);
        profile_=oldProfile;
        HostReadBarrier(cmd_);
        if (vkEndCommandBuffer(cmd_)!=VK_SUCCESS || vkResetFences(device_,1,&fence_)!=VK_SUCCESS) {
            err="Record density failed"; return false;
        }
        VkSubmitInfo si{}; si.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount=1; si.pCommandBuffers=&cmd_;
        double t=NowMs();
        if (vkQueueSubmit(queue_,1,&si,fence_)!=VK_SUCCESS ||
            vkWaitForFences(device_,1,&fence_,VK_TRUE,60ULL*1000000000ULL)!=VK_SUCCESS ||
            !InvalidateWhole(bufs_[B_TILE_META])) { err="Density submit/read failed"; return false; }
        out.gpuMs=NowMs()-t;
        if (!m[9] || m[10] || m[0]>resident_count_ || m[9]>d.capacity || m[7]<m[8] ||
            m[7]>m[1] || m[8]>m[2] || m[9]!=m[0]+m[7]-m[8]) {
            err="Invalid GPU density counts live/split/replaced/out/error="+std::to_string(m[0])+
                "/"+std::to_string(m[7])+"/"+std::to_string(m[8])+"/"+std::to_string(m[9])+
                "/"+std::to_string(m[10]); return false;
        }
        out.pruned=resident_count_-m[0]; out.added=m[7]-m[8]; out.replaced=m[8];
        resident_count_=m[9];
        std::swap(bufs_[B_GAUSS],bufs_[B_TILE_GRAD]);
        std::swap(desc_set_,alt_set_);
        if(dual_)std::swap(second_set_,second_alt_);
        return true;
    }
    void SetGeometry(bool aniso, bool rotate, bool cut, bool mip, bool cull=false, bool scatter=false) {
        geometry_ = uint32_t(aniso) | (uint32_t(rotate)<<1) | (uint32_t(cut)<<2) | (uint32_t(mip)<<3)
            | (uint32_t(cull && aniso)<<4) | (uint32_t(scatter && aniso)<<5);
    }
    void SetPipelineBackward(bool on) { pipeline_backward_ = on; }
    void SetPortableBackward(bool on) { portable_backward_ = on; }
    bool PortableBackward() const { return portable_backward_ || !shuffle32_; }
    const std::vector<double>& ProfileMs() const { return profile_ms_; }
    bool TimestampSupported() const { return timestamp_valid_bits_ != 0u && query_pool_ != VK_NULL_HANDLE; }
    const IgsFloat4* WorkData() const { return static_cast<const IgsFloat4*>(bufs_[B_WORK].mapped); }
    const IgsPParamGpu* PParamData() const { return compact_pair_?nullptr:static_cast<const IgsPParamGpu*>(bufs_[B_PPARAM].mapped); }

    // Compile exactly the balanced Studio pipeline set on a background worker.
    // No scene, camera, descriptor contents or training buffers are retained.
    bool PrepareBalanced(std::string& err) {
        SetQualityViews(1);
        SetStream(true,true,false,true);
        SetFusion(true,true,3);
        SetRankSort(true,true);
        SetAtom(true);
        SetBank(true);
        SetCompactPair(true);
        SetDual(true);
        SetHigher(3,1,1,true);
        SetVariants(false,true,false);
        SetLight(128);
        SetRaster(168,0);
        SetHighBackward(24); // GPU-30, match the balanced recipe.
        SetMidBackward(MidVectorFold); // GPU-34 shares the high-resolution pipeline.
        SetLowBackward(MidVectorFold); // GPU-38 at 84px.
        SetHighSort(3,true);
        SetMaskLast(true);
        SetBandAdam(true,true); // Prewarm GPU-45 and GPU-47 for both balanced presets.
        SetHighReduce(false,false,true);
        SetTrainingWindow(16|64|128,1,0,0,0);
        SetAffine(true);
        SetPreviewMode(true,true);
        if (!InitPipelines(err)) return false;
        for(uint32_t i=0;i<P_COUNT;++i) preparedSet_[i]=Needed(i);
        prepared_=true;
        return true;
    }
    bool ReusedPipelines() const { return reused_; }
    bool Init(std::string& err) {
        if (ready_) return true;
        // All real setters have run. Recheck specialization, descriptor count
        // and shader selection so a changed recipe safely takes the cold path.
        reused_=prepared_ && dual_ && capacity_==kTrainMaxGauss && high_side_==336u;
        for(uint32_t i=0;reused_ && i<P_COUNT;++i) reused_=preparedSet_[i]==Needed(i);
        prepared_=false;
        if (!reused_ && !InitPipelines(err)) return false;
        if (!AllocateBuffers(err)) { Shutdown(); return false; }
        UpdateDescriptors();
        ready_=true;
        return true;
    }
private:
    bool InitPipelines(std::string& err) {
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
        if(props.limits.maxStorageBufferRange<std::max(StateBytes(),VkDeviceSize(kPackedMaxViews)*PixelCapacity()*sizeof(IgsFloat4))) {
            err="Insufficient storage buffer range for selected Gaussian pool or target size";
            Shutdown();
            return false;
        }
        if (props.apiVersion < VK_API_VERSION_1_1 ||
            props.limits.maxPerStageDescriptorStorageBuffers < 11u ||
            props.limits.maxDescriptorSetStorageBuffers < 11u ||
            props.limits.maxComputeWorkGroupInvocations < 256 ||
            props.limits.maxComputeWorkGroupSize[0] < 256) {
            err = "need Vulkan 1.1, 11 storage descriptors and 256 compute threads";
            Shutdown();
            return false;
        }

        VkPhysicalDeviceSubgroupProperties sg{};
        sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(phys_dev_, &p2);
        shader_features_=0;
        uint32_t extensionCount=0;
        if (vkEnumerateDeviceExtensionProperties(phys_dev_,nullptr,&extensionCount,nullptr)==VK_SUCCESS) {
            std::vector<VkExtensionProperties> ext(extensionCount);
            if (vkEnumerateDeviceExtensionProperties(phys_dev_,nullptr,&extensionCount,ext.data())==VK_SUCCESS) {
                for (const auto &e:ext) {
                    if (!std::strcmp(e.extensionName,"VK_KHR_shader_float16_int8")) shader_features_|=1;
                    if (!std::strcmp(e.extensionName,"VK_EXT_shader_atomic_float")) shader_features_|=2;
                    if (!std::strcmp(e.extensionName,"VK_KHR_shader_subgroup_extended_types")) shader_features_|=4;
                    if (!std::strcmp(e.extensionName,"VK_KHR_16bit_storage")) shader_features_|=8;
                }
            }
        }
#ifdef VK_KHR_shader_float16_int8
        if (shader_features_&1u) {
            VkPhysicalDeviceShaderFloat16Int8FeaturesKHR fp16{};
            fp16.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES_KHR;
            VkPhysicalDeviceFeatures2 features{};
            features.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; features.pNext=&fp16;
            vkGetPhysicalDeviceFeatures2(phys_dev_,&features);
            if (fp16.shaderFloat16) shader_features_|=16u;
        }
#endif
#ifdef VK_EXT_shader_atomic_float
        if (shader_features_&2u) {
            VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atom{};
            atom.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
            VkPhysicalDeviceFeatures2 features{};
            features.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2; features.pNext=&atom;
            vkGetPhysicalDeviceFeatures2(phys_dev_,&features);
            if (atom.shaderBufferFloat32AtomicAdd) shader_features_|=32u;
        }
#endif
        subgroup_size_ = sg.subgroupSize;
        subgroup_ops_ = sg.supportedOperations;
        shared_bytes_ = props.limits.maxComputeSharedMemorySize;
        descriptor_limit_ = std::min(props.limits.maxPerStageDescriptorStorageBuffers,
                                     props.limits.maxDescriptorSetStorageBuffers);
        shuffle32_ = subgroup_size_ == 32u &&
            (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
            (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u;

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

        timestamp_valid_bits_ = qfs[queue_family_].timestampValidBits;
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
#ifdef VK_EXT_shader_atomic_float
        const char* atomicName=VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomConfig{};
        if (SupportsAtom() && (atomic_ || !preview_mode_)) {
            atomConfig.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
            atomConfig.shaderBufferFloat32AtomicAdd=VK_TRUE;
            dci.enabledExtensionCount=1; dci.ppEnabledExtensionNames=&atomicName;
            dci.pNext=&atomConfig;
        }
#endif
        if(Needed(P_NEIGHBOR) && !(subgroup_ops_ & VK_SUBGROUP_FEATURE_QUAD_BIT)) {
            err="GPU28 needs subgroup quad operations"; Shutdown();return false;
        }
        if (atomic_ && !SupportsAtom()) { err="FP32 buffer atomic add unavailable"; Shutdown(); return false; }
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
        if (!CreatePipelines(err)) {
            Shutdown();
            return false;
        }
        return true;
    }

public:
    void Shutdown() {
        prepared_=false;
        reused_=false;
        if (device_ != VK_NULL_HANDLE) vkDeviceWaitIdle(device_);
        for (Buf& b : bufs_) DestroyBuffer(b);
        for (Buf& b : second_) DestroyBuffer(b);
        DestroyBuffer(frozen_);
        if (device_ != VK_NULL_HANDLE) {
            for (VkPipeline& p : pipes_) {
                if (p != VK_NULL_HANDLE) { vkDestroyPipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
            }
            if (pl_ != VK_NULL_HANDLE) { vkDestroyPipelineLayout(device_, pl_, nullptr); pl_ = VK_NULL_HANDLE; }
            if (dsl_ != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(device_, dsl_, nullptr); dsl_ = VK_NULL_HANDLE; }
            if (desc_pool_ != VK_NULL_HANDLE) { vkDestroyDescriptorPool(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
            if (op_pool_) { vkDestroyQueryPool(device_,op_pool_,nullptr); op_pool_=VK_NULL_HANDLE; }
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
        resident_count_ = 0;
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
        packed_width_ = 0;
        return true;
    }

    // Stream just the requested level, directly into the host-visible buffer.
    // A segment may not straddle a change of resolution in this mode.
    template<class Fill, class Each>
    bool UploadLevelWith(uint32_t count, uint32_t width, Fill fill, std::string& err, Each each) {
        if (!ready_ || count == 0 || count > kPackedMaxViews ||
            VkDeviceSize(count)*width*width*sizeof(IgsFloat4)>bufs_[B_TARGET].size ||
            (width != high_side_ && width != 336 && width != 168 && width != 84)) {
            err = "invalid packed scene"; return false;
        }
        auto* views = static_cast<IgsTrainViewGpu*>(bufs_[B_VIEW].mapped);
        auto* pixels = static_cast<IgsFloat4*>(bufs_[B_TARGET].mapped);
        // The host waits for the preceding fence before entering this method.
        // Each worker owns one entire camera and a disjoint output range.
        // Join the workers before flushing non-coherent mappings or submitting.
        each(count,[&](uint32_t i) {
            views[i] = {};
            fill(i,views[i],pixels + size_t(i)*width*width);
        });
        if (!FlushWhole(bufs_[B_VIEW]) || !FlushWhole(bufs_[B_TARGET])) {
            err = "level upload failed"; return false;
        }
        n_views_ = count;
        packed_width_ = width;
        return true;
    }

    template<class Fill>
    bool UploadLevel(uint32_t count, uint32_t width, Fill fill, std::string& err) {
        return UploadLevelWith(count,width,fill,err,[](uint32_t n,auto fn) {
            for (uint32_t i=0;i<n;++i) fn(i);
        });
    }

    // Host-only snapshot after a segment fence. No instrumentation in the
    // splat loop. Count writers independently per eye, before Adam combines them.
    struct BackwardStats {
        uint64_t eyes=0, pixels[65]{}, lanes[33]{}, depth[257]{}, writers[26]{};
        uint64_t pairedHits=0, repeats8=0, repeats32=0, privatePairs=0;

        template<class Stream> void Write(Stream& out) const {
            if (!eyes) return;
            out<<",\"backwardStats\":{\"eyes\":"<<eyes<<",\"pairedHits\":"<<pairedHits
               <<",\"repeats8\":"<<repeats8<<",\"repeats32\":"<<repeats32
               <<",\"privatePairs\":"<<privatePairs;
            auto hist=[&](const char* key,const auto& counts) {
                out<<",\""<<key<<"\":["; bool comma=false;
                for(auto n:counts) { if(comma)out<<","; out<<n; comma=true; }
                out<<"]";
            };
            hist("pixels",pixels); hist("lanes",lanes);
            hist("depth",depth); hist("writers",writers);
            out<<"}";
        }
    };

    bool RunSegment(const std::vector<IgsGaussGpu>& gauss,
                    const std::vector<StepDesc>& steps,
                    float depth_unit,
                    Timings& timings,
                    uint32_t& overflow,
                    std::vector<double>& out_view_mse,
                    std::vector<IgsGaussGpu>& out_gauss,
                    std::string& err, bool resume=false, bool keep=false,
                    BackwardStats* stats=nullptr) {
        if (!ready_) { err = "not initialized"; return false; }
        if(compact_pair_ && (!grouped_ || !higher_ || !merged_adam_ || !bank_ ||
            std::any_of(steps.begin(),steps.end(),[](const StepDesc& d){return d.solo;}))) {
            err="Compact handoff needs two grouped SH3 eyes";return false;
        }
        if (steps.empty() || steps.size() > kTrainMaxCalls/2u) { err = "invalid segment size"; return false; }
        if (fused_ && !StreamSupported()) { err="Fused loss requires 32-lane subgroups"; return false; }
        if((pool_ && pool_!=1u && pool_!=2u && pool_!=4u) ||
            (affine_ && pool_) || ((pool_ || l1_weight_ || ssim_weight_) && (!fused_ || patch_loss_))) {
            err="Invalid window loss settings";return false;
        }
        if (sweep_ && (!affine_ || sweep_>2u)) {err="Invalid sweep mode";return false;}
        if (affine_ && (patch_loss_ || !fused_)) {err="Affine loss needs FUSE and no PATCH";return false;}
        if (patch_loss_ && (!RankSupported() || !fused_)) { err="Patch loss requires FUSE + 24 KiB shared"; return false; }
        if (atomic_ && (!SupportsAtom() || lean_!=3u || !(stream_flags_&512u))) {
            err="Atomic mode requires WARP and MASK"; return false;
        }
        if((options_&96u) && (!atomic_ || !fused_ || !(geometry_&16u) || eye_ ||
            lane_ || abs_rank_ || dot_ || moment_ || strip_ || contract_ || reducer_)) {
            err="ROW and UNIQUE need direct, fused, culled atomics without EYES";return false;
        }
        if((high_reduce_ || four_slots_ || sh_planes_) && (!compact_pair_ || !(options_&128u) || (options_&32u) ||
                            !atomic_ || !(geometry_&1u) || abs_rank_)) {
            err="High reduction needs compact anisotropic private gradients";return false;
        }
        if(high_back_>24u) {err="Invalid high-resolution backward mode";return false;}
        if(high_sort_ && (!rank_sort_ || reg_ || order_ || light_!=128u)) {
            err="High-resolution sort requires plain LIGHT128 RANK";return false;
        }
        if(light_ && (!atomic_ || !rank_sort_ || reg_ || order_ || !duo_ || reducer_ || light_>128u)) {
            err="LIGHT requires ATOM PICK DUO without REG, ORDER or external reduction";return false;
        }
        if((wave_until_ && (!duo_ || !StreamSupported())) ||
           (lane_ && (!atomic_ || reducer_ || moment_ || strip_ || contract_ || abs_rank_ || dot_ || lane_>4u))) {
            err="WAVE needs DUO and LANE needs direct ATOM";return false;
        }
        if (abs_rank_ && !atomic_) { err="Absolute-gradient ranking requires ATOM"; return false; }
        if (moment_ && (!atomic_ || abs_rank_)) { err="Moment mode needs ATOM without ABS"; return false; }
        if (contract_ && (contract_>2u || !atomic_ || strip_ || reducer_ || dot_ || abs_rank_ || (contract_==1u)!=moment_)) {
            err="Invalid paired moment / preload configuration"; return false;
        }
        if(strip_ && (strip_>2u || !atomic_ || dot_ || moment_ || abs_rank_)) {err="Invalid strip mode";return false;}
        if(eye_ && (!atomic_ || !bank_ || !merged_adam_ || reducer_)) {err="EYES requires banked ATOM without external reductions";return false;}
        if((order_ && (reg_ || !rank_sort_)) || order_>3u){err="ORDER / BINS needs RANK without REG";return false;}
        if ((reg_ && !rank_sort_) || (duo_ && lean_!=3u) || (dot_ && (!atomic_ || abs_rank_ || moment_))) {
            err="Invalid REG, DUO or DOT mode";return false;
        }
        if (bank_ && !merged_adam_) { err="Banked state needs MERGE";return false; }
        if(higher_ && (!bank_ || eye_ || SHPlanes(higher_)>reserved_sh_)) {
            err="Higher SH needs banked state and matching capacity";return false;
        }
        if (reducer_ && (!moment_ || profile_)) {err="External moments require MOMENT without TRACE"; return false;}
        if (rank_sort_ && (!RankSupported() || !(stream_flags_&512u))) { err="Rank sort requires WARP + 24 KiB shared"; return false; }
        if (lean_ && ((stream_flags_&192u)!=192u || (cache_mode_&2u))) {
            err="Lean backward needs OCC, SPARSE and no backward cache"; return false;
        }
        if (op_times_) {
            if (!TimestampSupported() || steps.size()>16 || profile_ || reducer_ || replay_) {
                err="Invalid full-segment profiling configuration"; return false;
            }
            if (!op_pool_) {
                VkQueryPoolCreateInfo info{};
                info.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                info.queryType=VK_QUERY_TYPE_TIMESTAMP;
                info.queryCount=kOpQueries;
                if (vkCreateQueryPool(device_,&info,nullptr,&op_pool_)!=VK_SUCCESS) {
                    err="Cannot allocate operator timestamps"; return false;
                }
            }
            op_order_.clear();
        }
        if (gauss.size() > capacity_) { err = "too many gaussians"; return false; }
        if ((stream_flags_&192u) && (!StreamSupported() || PortableBackward() || pipeline_backward_ ||
                !(geometry_&1u))) { err="Stream requires 32-lane compute arithmetic, vote and shuffle"; return false; }
        if (resume && !resident_count_) { err="Missing resident Gaussians"; return false; }
        const uint32_t n_gauss = resume ? resident_count_ : static_cast<uint32_t>(gauss.size());
        resident_count_=0;
        const uint32_t groups_g = (n_gauss + 63u) / 64u;
        bool captureAdam=false;
        Push savedA{},savedB{};
        if(adam_log_ && (!TimestampSupported() || !compact_pair_ || !dual_ || profile_ ||
                         replay_ || op_times_ || !EnsureBuffer(frozen_,StateBytes(),true,err))) {
            err="Adam replay needs a dedicated paired trainer with timestamps"; return false;
        }

        const double t0 = NowMs();
        if (!resume && n_gauss) UploadGauss(gauss);
        auto* meta = static_cast<uint32_t*>(bufs_[B_TILE_META].mapped);
        if(dual_) {
            if(!packed_width_ || !atomic_ || !grouped_ || !higher_ || !bank_ || !merged_adam_ || !affine_ ||
               sweep_ || patch_loss_ || pool_ || reducer_ || moment_ || eye_) {
                err="Dual pass requires Studio packed SH3 ATOM AFFINE";return false;
            }
            auto* otherMeta=static_cast<uint32_t*>(second_[B_TILE_META].mapped)+OverflowIndex();
            std::fill_n(otherMeta,5u,0u);
            if(profile_)std::fill_n(otherMeta+25u,7u,0u);
            if(!FlushWhole(second_[B_TILE_META])) {err="Dual meta upload failed";return false;}
        }
        std::fill_n(meta+OverflowIndex(),5u,0u);
        if(profile_)std::fill_n(meta+OverflowIndex()+25u,7u,0u);
        if ((!resume && !FlushWhole(bufs_[B_GAUSS])) || !FlushWhole(bufs_[B_TILE_META])) {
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
        profile_empty_=0u;
        if(op_times_)vkCmdResetQueryPool(cmd_,op_pool_,0,kOpQueries);
        if (profile_ && query_pool_ != VK_NULL_HANDLE && timestamp_valid_bits_ != 0u) {
            vkCmdResetQueryPool(cmd_, query_pool_, 0u, 64u);
        }
        vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &desc_set_, 0, nullptr);
        const double tr0 = NowMs();

        double splitTime=0, splitWait=0;
        uint32_t call_index = 0u;
        // Each eye already owns an equally sized work buffer. Pair the final
        // quality passes too, but keep single-sided scores on the serial path.
        auto paired=[&](const StepDesc& s) {
            return dual_ && !s.solo && ((s.scoreA<0 && s.scoreB<0) ||
                (dual_quality_ && s.scoreA>=0 && s.scoreB>=0 && uint32_t(s.scoreB)<quality_views_));
        };
        for (const StepDesc& step : steps) {
            const bool dual=paired(step);
            if(dual)++dual_steps_;
            const uint32_t vids[2] = { step.viewA, step.viewB };
            for (int vi = 0; vi < (step.solo ? 1 : 2); ++vi) {
                const uint32_t vid = vids[vi];
                if (vid >= n_views_) { err = "view index out of range"; vkEndCommandBuffer(cmd_); return false; }
                // The allocation and SPIR-V offsets stay at high_side_.
                // A missing raw target falls back to the packed 336² set.
                const uint32_t width = step.high ? (packed_width_==336u?336u:high_side_)
                                                 : step.quarter ? 84u : 168u;
                if (packed_width_ ? packed_width_ != width : width == 84u) {
                    err="missing target resolution"; vkEndCommandBuffer(cmd_); return false;
                }
                const float f = float(width)/336.f;
                const uint32_t tiles_x = (width+kTrainTile-1u) / kTrainTile;
                const uint32_t tiles_y = tiles_x;
                const uint32_t num_tiles = tiles_x * tiles_y;
                const uint32_t n_pix = width * width;
                const uint32_t groups_p = (n_pix + 63u) / 64u;
                const uint32_t target_base = packed_width_ ? vid*n_pix : step.high
                    ? vid * kTrainMaxN
                    : n_views_ * kTrainMaxN + vid * kTrainLowN;

                // Two independent dispatches share one dependency barrier per stage.
                // Indirect job counts can differ between eyes, so use separate indirect buffers.
                auto stage=[&](PipelineSlot op,uint32_t x,uint32_t y,uint32_t z,Push p) {
                    // Project, bin and shade both eyes against the same
                    // cutoff. The backward pass consumes the exact hit mask.
                    if(step.visibility>0.f && (op==P_GROUP_PROJECT || op==P_MASK_LAST)) {
                        p.alpha=step.visibility;
                        p.trans=step.transmittance;
                    }
                    if(!dual) {Dispatch(op,x,y,z,p);return;}
                    // The first slot measures both dispatches. Reserve a zero for
                    // eye B so serial scoring steps use the same timing layout.
                    if(vi!=0) {if(profile_)EmptyProfile(); return;}
                    Dispatch(op,x,y,z,p,true,1);
                    if(op==P_GROUP_PROJECT)p.u1=vids[1];
                    if(op==P_AFFINE1 || op==P_AFFINE2)p.u1=vids[1]*n_pix;
                    if(op==P_QUALITY) {
                        p.u1=vids[1]*n_pix;
                        p.u2=quality_base_+uint32_t(step.scoreB)*kQualityCells;
                    }
                    if(op==P_REDUCE_MSE)++p.u1;
                    Dispatch(op,x,y,z,p,true,2);
                };
                if(dual && vids[1]>=n_views_) {
                    err="Dual view index out of range"; vkEndCommandBuffer(cmd_);return false;
                }
                Push pc{};
                pc.u0 = num_tiles; stage(P_CLEAR, 1u, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = vid; pc.u2 = width; pc.f0 = f; pc.f1 = depth_unit;
                pc.f3=step.phase?0.025f:0.f;
                const uint32_t viewSH=(HigherTerms(step.token)<<24u)|(step.viewA<<16u);
                if(higher_) pc.options=viewSH;
                // The projected record carries its actual degree to binning and
                // reduction. Only the high-resolution projection needs the cutoff.
                if(step.high)pc.options|=high_slots_<<8u;
                if(step.high && high_back_==14u)pc.options|=4096u;
                if(step.fullSupport) pc.options|=0x80000000u;
                stage(grouped_?P_GROUP_PROJECT:higher_?P_SH_PROJECT:bank_?P_BANK_PROJECT:fused_?P_PF:P_PROJECT, groups_g, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_y;
                // All banked projections already count their own tiles. Keep
                // portable SSIM available for short-subgroup regressions.
                if (!fused_ && !bank_) stage(P_BIN_COUNT, groups_g, 1u, 1u, pc); else EmptyProfile();
                const bool wave=width<=wave_until_ && block_backward_;
                const auto compact=wave && (!joint_ || width<joint_)?0u:light_;
                pc = Push{}; pc.u0 = num_tiles; pc.u1=compact;
                // With no joint kernel the threshold is zero: put all
                // nonempty lists <=256 into the small shared-memory sort.
                const bool splitSort=step.high || (mid_bins_ && width==168u);
                if(splitSort && high_sort_==3u) pc.u2=256u;
                stage(P_PREFIX, 1u, 1u, 1u, pc);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_y; pc.f0 = depth_unit;
                stage(P_BIN_FILL, groups_g, 1u, 1u, pc);
                pc = Push{}; pc.u0 = num_tiles; pc.u1 = tiles_x; pc.u2=splitSort && high_sort_ ? high_sort_ : order_; pc.u3=(width==168u && mid_bins_)?1u:compact; stage(order_?P_COOP:reg_?P_REG:rank_sort_?P_RANK:stream_flags_ & 512u ? P_WARP:P_SORT, num_tiles, 1u, 1u, pc);
                pc = Push{}; pc.u0 = width; pc.u1 = width; pc.u2 = tiles_x; pc.u3 = tiles_y;
                if(compact)pc.u3=compact;
                const auto front=wave?(compact?P_JOINT:P_WAVE):compact?(mask_last_?P_MASK_LAST:P_LIGHT):duo_?P_DUO:lean_==3u?((cache_mode_&1u)?P_FCM:P_FM):
                    (cache_mode_&1u)?P_FC:block_backward_?P_FB:P_FORWARD;
                // Only 336 DUO/LIGHT uses the adaptive list. Both producers and
                // consumers must agree on the transition to 64-record jobs.
                if(step.high)pc.f3=float(tile_cut_);
                stage(front, tiles_x, tiles_y, 1u, pc);
                pc = Push{}; pc.u0 = width; pc.u1 = target_base;
                if (!fused_) stage(P_LOSS_BASE, groups_p, 1u, 1u, pc); else EmptyProfile();
                pc.f0=l1_weight_;pc.f1=ssim_weight_;
                if (sweep_) {
                    if (sweep_==1u) EmptyProfile();
                    else stage(P_AFFINE1,groups_p,1u,1u,pc);
                    stage(sweep_==1u?P_BAND:P_AXIS,width/28u,width/6u,1u,pc);
                } else if(pool_) {
                    pc.u3=pool_;
                    EmptyProfile();
                    stage(P_POOL,groups_p,1u,1u,pc);
                } else if (patch_loss_) {
                    stage(P_PATCH,(width+15u)/16u,tiles_y,1u,pc);
                    EmptyProfile();
                } else {
                    stage(affine_?P_AFFINE1:P_LOSS_SSIM1, groups_p, 1u, 1u, pc);
                    stage(affine_?P_AFFINE2:fused_?P_LF:P_LOSS_SSIM2, groups_p, 1u, 1u, pc);
                }
                pc = Push{}; pc.u0 = width; pc.u1 = call_index;
                if (fused_) pc.u2=sweep_?(width/28u)*(width/6u):patch_loss_?((width+15u)/16u)*tiles_y*4u:groups_p*2u;
                if(step.high && high_back_==17u)pc.u3=4u;
                stage(P_REDUCE_MSE, 1u, 1u, 1u, pc);
                const int score=vi==0?step.scoreA:step.scoreB;
                if (score>=0) {
                    if (!step.high || uint32_t(score)>=quality_views_) {
                        err="Quality camera out of bounds"; vkEndCommandBuffer(cmd_); return false;
                    }
                    pc=Push{}; pc.u1=target_base; pc.u2=quality_base_+score*kQualityCells; pc.u3=step.token;
                    quality_eye_[score]=uint8_t(dual && vi==1);
                    stage(P_QUALITY,kQualityCells,1u,1u,pc);
                }
                pc = Push{}; pc.u0 = width; pc.u1 = width; pc.u2 = tiles_x; pc.u3 = tiles_y;
                if(step.high)pc.f3=float(tile_cut_);
                const auto scaleBack=step.quarter?low_back_:mid_back_;
                const auto backward = !step.high && scaleBack!=MidRow ? ScaleKernel(scaleBack) :
                    step.high && weave_ ? P_WEAVE :
                    step.high && high_back_ ? static_cast<PipelineSlot>(P_HI+high_back_-1u) : (options_&96u)?P_ROW:lane_==1u?P_LANE:lane_==2u?P_ADD:lane_==3u?P_TWIN:lane_==4u?P_SPAN:contract_==1u?P_PAIR:contract_==2u?P_FETCH:strip_==2u?P_PIXEL:strip_?P_STRIP:dot_?P_DOT:moment_?P_MOMENT:abs_rank_?P_ABS:atomic_?P_ATOM:lean_==3u?P_BM:lean_?P_LEAN:(cache_mode_&2u)?P_BC:block_backward_? P_BB : (stream_flags_&192u) ? P_STREAM : PortableBackward() ? P_PORTABLE :
                    (pipeline_backward_ ? P_PIPE : P_BACKWARD);
                if (!reducer_) stage(backward, num_tiles, 1u, 1u, pc);
                else {
                    pc.f0=half_rows_?-1.f:1.f;
                    stage(P_PACK,num_tiles,1u,1u,pc);
                    double before=NowMs();
                    if (!RunMomentBridge(bi,pc,err,splitWait)) return false;
                    splitTime+=NowMs()-before;
                }
                // Eye A must publish its gradient before B performs the one shared Adam update.
                if(dual)BindEye(vi==1);
                pc = Push{}; pc.u0 = n_gauss; pc.u1 = vid; pc.u2 = width; pc.u3 = step.token;
                pc.f0 = f; pc.f1 = depth_unit;
                bool merge=merged_adam_ && (step.solo || vi==1);
                if (merge) {
                    pc.u2=(step.solo?1u:2u) | (keep?0u:4u) | (step.rateOverride?step.rateOverride:rates_);
                    pc.f3=step.decay;
                }
                if(higher_ && merge) pc.options=viewSH;
                if(merge && step.refineColor) pc.options|=0x80000000u;
                if(adam_log_ && dual && &step==&steps.back() && adam_log_->next<5 &&
                   step.token>=adam_log_->targets[adam_log_->next]) {
                    if(!merge)savedA=pc;
                    else {savedB=pc;captureAdam=true;AdamCopy(true);}
                }
                if(band_adam_ && merge)
                    Dispatch(BandKernel(HigherTerms(step.token)),groups_g,1u,1u,pc);
                else if(sh_planes_ && merge && step.high && HigherTerms(step.token)==12u)
                    Dispatch(P_PLANES_B,groups_g,1u,1u,pc);
                else if(four_slots_ && step.high && HigherTerms(step.token)==12u)
                    Dispatch(merge?P_FOUR_B:P_FOUR_A,groups_g,1u,1u,pc);
                else if(high_reduce_ && step.high && HigherTerms(step.token)==12u)
                    Dispatch(merge?P_HIRED_B:P_HIRED_A,groups_g,1u,1u,pc);
                else if(compact_pair_)Dispatch(merge?P_COMPACT_B:P_COMPACT_A,groups_g,1u,1u,pc);
                else Dispatch((higher_ && merge)?(grouped_?P_GROUP_ADAM:P_SH_ADAM):eye_?(merge?P_EYE_B:P_EYE_A):bank_?(merge?P_BANK_ADAM:P_BANK_REDUCE):(merge?P_RA:P_REDUCE_PARAMS), groups_g, 1u, 1u, pc);
                if(dual && vi==1)BindEye(false);
                ++call_index;
            }
            Push pc{};
            pc.u0 = n_gauss; pc.u1 = step.token; pc.u2 = step.solo ? 1u : 2u; pc.f0 = step.decay; pc.f1 = depth_unit;
            if (!merged_adam_) Dispatch(P_ADAM, groups_g, 1u, 1u, pc); else EmptyProfile();
            // After Adam, before the next projection or density pass. No additional fence.
            if((step.guardStrength>0.f || step.axisPixels>0.f) && !guard_.empty()) {
                pc=Push{}; pc.u0=n_gauss; pc.u1=uint32_t(guard_.size());
                pc.u2=4096u+4u*uint32_t(centers_.size()); pc.f0=step.guardStrength; pc.f1=step.axisPixels;
                Dispatch(P_GUARD,groups_g,1u,1u,pc);
            }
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
        if (op_times_) {
            std::vector<uint64_t> ticks(profile_count_);
            if (profile_count_!=2*op_order_.size() || !profile_count_ ||
                vkGetQueryPoolResults(device_,op_pool_,0,profile_count_,ticks.size()*sizeof(uint64_t),
                    ticks.data(),sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)!=VK_SUCCESS) {
                err="Incomplete operator timestamps"; return false;
            }
            const uint64_t mask=~uint64_t(0)>>(64u-timestamp_valid_bits_);
            for(size_t i=0;i<op_order_.size();++i) {
                auto& value=(*op_times_)[op_names_[op_order_[i]]];
                value.ms+=double((ticks[2*i+1]-ticks[2*i])&mask)*double(timestamp_period_)/1e6;
                ++value.calls;
            }
        }
        if (profile_ && query_pool_ != VK_NULL_HANDLE && timestamp_valid_bits_ != 0u && profile_count_ >= 2u) {
            std::vector<uint64_t> ts(profile_count_, 0u);
            VkResult qr = vkGetQueryPoolResults(device_, query_pool_, 0u, profile_count_,
                ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (qr == VK_SUCCESS) {
                const size_t pairs = ts.size() / 2u;
                profile_ms_.resize(pairs);
                for (size_t pi = 0; pi < pairs; ++pi) {
                    const uint64_t mask=~uint64_t(0)>>(64u-timestamp_valid_bits_);
                    const uint64_t dt=(profile_empty_&(1u<<pi)) ? 0u :
                        (ts[2u*pi+1u]-ts[2u*pi]) & mask;
                    profile_ms_[pi] = double(dt) * double(timestamp_period_) / 1e6;
                }
            }
        }

        if (!InvalidateWhole(bufs_[B_WORK]) || !InvalidateWhole(bufs_[B_TILE_META]) ||
            (!keep && (!InvalidateWhole(bufs_[B_GAUSS]) || !InvalidateWhole(bufs_[B_TILE_GRAD]) || !InvalidateWhole(bufs_[B_PPARAM])))) {
            err = "segment readback invalidate failed";
            return false;
        }
        overflow = meta[OverflowIndex()];
        if(dual_) {
            if(!InvalidateWhole(second_[B_TILE_META]) || !InvalidateWhole(second_[B_WORK])) {
                err="Dual readback failed";return false;
            }
            const auto* m=static_cast<const uint32_t*>(second_[B_TILE_META].mapped)+OverflowIndex();
            overflow|=m[0];
            if(profile_) {
                for(unsigned k=2;k<=4;++k) meta[OverflowIndex()+k]+=m[k];
                for(unsigned k=25;k<=31;++k) meta[OverflowIndex()+k]+=m[k];
            }
        }
        if(captureAdam && !overflow && !ReplayAdam(steps.back(),savedA,savedB,err))return false;
        if(replay_ && !overflow && paired(steps.back()) && replay_->Capture(steps.back()) &&
           !ReplayBackward(steps.back(),err))return false;
        if(stats && steps.back().high && !overflow) {
            if(!ReadBackward(*stats,false) || (paired(steps.back()) && !ReadBackward(*stats,true))) {
                err="Invalid backward tile snapshot"; return false;
            }
        }
        dense_tile_max_ = std::max(dense_tile_max_, meta[OverflowIndex()+1]);
        const auto* work = static_cast<const IgsFloat4*>(bufs_[B_WORK].mapped);
        dbg_final_x_ = double(work[0].x);
        dbg_loss_x_ = double(work[size_t(PixelCapacity())].x);
        dbg_mse_pixel_ = double(work[size_t(7u * PixelCapacity())].x);
        dbg_view_mse_ = double(work[size_t(ViewMseOffset())].x);
        const auto* tg = static_cast<const float*>(bufs_[B_TILE_GRAD].mapped);
        dbg_tilegrad0_ = keep ? 0. : double(tg[0]);
        const auto* tgt = static_cast<const IgsFloat4*>(bufs_[B_TARGET].mapped);
        dbg_target_x_ = double(tgt[0].x);
        const size_t mse_base = size_t(ViewMseOffset());
        out_view_mse.resize(size_t(call_index));
        const auto* other=static_cast<const IgsFloat4*>(second_[B_WORK].mapped);
        size_t pos=0;
        for(const auto& s:steps) {
            out_view_mse[pos]=work[mse_base+pos].x;
            if(!s.solo)out_view_mse[pos+1]=(paired(s)?other:work)[mse_base+pos+1].x;
            pos+=s.solo?1u:2u;
        }
        if (overflow == 0u && !keep) {
            out_gauss.resize(n_gauss);
            if (n_gauss) DownloadGauss(out_gauss);
        } else {
            out_gauss.clear();
            if (!overflow) resident_count_=n_gauss;
        }
        const double tr2 = NowMs();
        timings.uploadMs = t1 - t0;
        timings.recordMs = tr1 - tr0 - splitTime;
        timings.gpuMs = tg1 - tg0 + splitWait;
        bridge_ms_+=splitTime-splitWait;
        bridge_wait_ms_+=splitWait;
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
        if (resident_count_) { err="Read resident model before one-off rendering"; return false; }
        if ((stream_flags_&512u) && !StreamSupported()) { err="Warp sort requires 32-lane subgroups"; return false; }
        if (rank_sort_ && (!RankSupported() || !(stream_flags_&512u))) { err="Rank sort requires WARP + 24 KiB shared"; return false; }
        const uint32_t n_gauss = static_cast<uint32_t>(gauss.size());
        if (n_gauss > capacity_) { err = "too many gaussians"; return false; }
        const uint32_t groups_g = (n_gauss + 63u) / 64u;
        const uint32_t width = high ? 336u : 168u;
        const float f = high ? 1.0f : 0.5f;
        const uint32_t tiles_x = width / kTrainTile;
        const uint32_t num_tiles = tiles_x * tiles_x;

        const double t0 = NowMs();
        if (!gauss.empty()) std::memcpy(bufs_[B_GAUSS].mapped, gauss.data(), gauss.size() * sizeof(IgsGaussGpu));
        auto* meta = static_cast<uint32_t*>(bufs_[B_TILE_META].mapped);
        meta[OverflowIndex()] = meta[OverflowIndex()+1] = 0u;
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
        Dispatch(P_PROJECT, groups_g, 1u, 1u, pc, false);
        pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_x;
        Dispatch(P_BIN_COUNT, groups_g, 1u, 1u, pc);
        pc = Push{}; pc.u0 = num_tiles; Dispatch(P_PREFIX, 1u, 1u, 1u, pc);
        pc = Push{}; pc.u0 = n_gauss; pc.u1 = tiles_x; pc.u2 = tiles_x; pc.f0 = depth_unit;
        Dispatch(P_BIN_FILL, groups_g, 1u, 1u, pc);
        pc = Push{}; pc.u0 = num_tiles; pc.u1 = tiles_x; pc.u2=order_; Dispatch(order_?P_COOP:reg_?P_REG:rank_sort_?P_RANK:stream_flags_ & 512u ? P_WARP:P_SORT, num_tiles, 1u, 1u, pc);
        pc = Push{}; pc.u0 = width; pc.u1 = width; pc.u2 = tiles_x; pc.u3 = tiles_x;
        Dispatch(P_FORWARD, tiles_x, tiles_x, 1u, pc, false);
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
        stats.overflow = meta[OverflowIndex()];
        stats.tiles = num_tiles;
        stats.entries = meta[MetaTotal()];
        stats.maxTileCount = 0u;
        for (uint32_t t = 0; t < num_tiles; ++t) stats.maxTileCount = std::max(stats.maxTileCount, meta[t]);
        const auto* work = static_cast<const IgsFloat4*>(bufs_[B_WORK].mapped);
        dbg_final_x_ = double(work[0].x);
        dbg_loss_x_ = double(work[size_t(PixelCapacity())].x);
        dbg_mse_pixel_ = double(work[size_t(7u * PixelCapacity())].x);
        dbg_view_mse_ = double(work[size_t(ViewMseOffset())].x);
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
        P_REDUCE_MSE, P_BACKWARD, P_REDUCE_PARAMS, P_ADAM, P_PIPE, P_PORTABLE, P_STREAM,
        P_DENS_MARK, P_DENS_CUT, P_DENS_SCAN, P_DENS_PREFIX, P_DENS_APPLY, P_WARP, P_FB, P_BB,
        P_FC, P_BC, P_PF, P_LF, P_RA, P_LEAN, P_RANK, P_FM, P_FCM, P_BM, P_ATOM, P_PATCH, P_ABS, P_MOMENT,
        P_PACK, P_MOMENT_APPLY, P_BANK_PROJECT, P_BANK_REDUCE, P_BANK_ADAM, P_BANK_MARK, P_BANK_APPLY, P_REG, P_DUO, P_DOT, P_AFFINE1, P_AFFINE2, P_STRIP, P_PIXEL, P_PAIR, P_FETCH, P_COOP, P_EYE_A, P_EYE_B,
        P_SH_PROJECT, P_SH_ADAM, P_SH_APPLY, P_WAVE, P_LANE, P_ADD, P_POOL, P_LIGHT,
        P_GROUP_PROJECT, P_GROUP_ADAM, P_JOINT, P_ROW, P_TWIN, P_SPAN, P_BAND, P_AXIS, P_QUALITY, P_GUARD, P_COMPACT_A, P_COMPACT_B, P_HI, P_HIDOT, P_RESID, P_XOR9, P_VEC2, P_HIT2, P_GATHER, P_IDS, P_SINGLE, P_X3, P_PRESS, P_STRIDE, P_SCATTER, P_MIXED, P_AHEAD, P_TAIL, P_QUADS, P_ROTATE, P_INDEXED, P_SELECT, P_MIRROR, P_NEIGHBOR, P_LINEAR, P_FOLD, P_WEAVE, P_ROW_MIRROR, P_ROW_FOLD, P_HIRED_A, P_HIRED_B, P_FOUR_A, P_FOUR_B, P_MID, P_PLANES_B,
        P_REPLAY_RESET, P_REPLAY_MASK, P_REPLAY_READ, P_REPLAY_MATH, P_REPLAY_SUM, P_REPLAY_STORE,
        P_REPLAY168_MASK, P_REPLAY168_READ, P_REPLAY168_MATH, P_REPLAY168_SUM, P_REPLAY168_STORE, P_MASK_LAST, P_GRAD_B, P_BASE_B, P_FIVE_B, P_ONE_B, P_COUNT
    };
    // Mirrors hitStart(), kLast and the 64-entry checkpoint list. Positions
    // beyond last are undefined (forward stops writing at early termination).
    bool ReadBackward(BackwardStats& st,bool right) {
        auto& set=right?second_:bufs_;
        if(!InvalidateWhole(set[B_TILE_ENTRY]))return false;
        auto m=static_cast<const uint32_t*>(set[B_TILE_META].mapped);
        auto keys=static_cast<const uint32_t*>(set[B_TILE_ENTRY].mapped);
        auto last=static_cast<const IgsFloat4*>(set[B_WORK].mapped)+8u*kTrainMaxN;
        constexpr uint32_t jobs=3*kTrainMaxTiles+64, idMask=(1u<<17)-1;
        uint32_t total=m[MetaTotal()], n=m[OverflowIndex()+16];
        if(total>kTrainMaxEntries || n>kMaxJobs || capacity_!=kTrainMaxGauss)return false;
        struct Counts { unsigned degree=0, writes=0, prev=~0u; };
        std::vector<Counts> counts(capacity_);
        std::vector<uint64_t> masks(total);
        for(unsigned i=0;i<total;++i) {
            unsigned id=keys[i]&idMask;
            if(id>=capacity_ || ++counts[id].degree>25)return false;
        }
        for(unsigned t=0;t<kTrainMaxTiles;++t) {
            unsigned off=m[kTrainMaxTiles+t], size=m[t];
            if(off>total || size>total-off)return false;
            for(unsigned p=0;p<64;++p) {
                unsigned pix=(t/42*8+p/8)*336+t%42*8+p%8;
                float end=last[pix].x;
                if(!(end>=0 && end<=size))return false;
                unsigned depth=0;
                for(unsigned b=0;b<unsigned(end);b+=32) {
                    unsigned bits=m[jobs+kMaxJobs+(off/32+t+b/32)*64+p];
                    if(unsigned(end)-b<32)bits&=(1u<<(unsigned(end)-b))-1u;
                    depth+=__builtin_popcount(bits);
                    for(;bits;bits&=bits-1)masks[off+b+__builtin_ctz(bits)]|=uint64_t(1)<<p;
                }
                ++st.depth[std::min(depth,256u)];
            }
        }
        unsigned seen=0;
        for(unsigned j=0;j<n;++j) {
            unsigned col=j%32;
            unsigned index=high_back_==12u ? col*(n/32)+std::min(col,n%32)+j/32 : j;
            unsigned job=m[jobs+index], t=job&2047u, begin=(job>>11)*64;
            if(t>=kTrainMaxTiles || begin>=m[t])return false;
            unsigned end=m[t]>128?std::min(m[t],begin+64):m[t];
            for(unsigned k=begin;k<end;++k) {
                unsigned i=m[kTrainMaxTiles+t]+k;
                ++seen;
                uint64_t mask=masks[i];
                uint32_t lo=uint32_t(mask), hi=uint32_t(mask>>32);
                ++st.pixels[__builtin_popcountll(mask)];
                ++st.lanes[__builtin_popcount(lo|hi)];
                if(!mask)continue;
                st.pairedHits+=(lo&hi)!=0;
                auto& c=counts[keys[i]&idMask];
                if(c.degree<=4) { ++st.privatePairs; continue; }
                ++c.writes;
                // Indirect dispatch order is a locality proxy, not a GPU clock.
                st.repeats8+=(c.prev/8==j/8);
                st.repeats32+=(c.prev/32==j/32);
                c.prev=j;
            }
        }
        for(auto& c:counts)if(c.degree>4)++st.writers[c.writes];
        ++st.eyes;
        return seen==total;
    }

    uint32_t high_side_=336u;
    uint32_t TileCapacity() const {return (high_side_/8u)*(high_side_/8u);}
    uint32_t MetaTotal() const {return 3u*TileCapacity();}
    uint32_t OverflowIndex() const {return MetaTotal()+1u;}
    uint32_t PixelCapacity() const {return high_side_*high_side_;}
    static constexpr uint32_t kMomentRows = 393216u;

    // Transpose only at import and export. The density kernels also read
    // and write in this layout, so neither Adam state nor splats move back
    // to the CPU during resident training. The last bank may be partial.
    static_assert(kTrainMaxGauss%32u==0u && sizeof(IgsGaussGpu)==22u*16u,"bank layout");
    template<bool upload>
    void CopyBank(unsigned char* dst,const unsigned char* src,size_t n,BankDispatch dispatch=nullptr) const {
        // Start on a full 32-row block. Only the last worker may see a
        // partial block. Both layouts occupy 352 bytes per complete row.
        constexpr size_t chunk=1024;
        static_assert(chunk%32==0);
        if(dispatch && bank_ && n>chunk) {
            dispatch(int((n+chunk-1)/chunk),[&](int i,int) {
                size_t begin=size_t(i)*chunk,offset=begin*sizeof(IgsGaussGpu);
                CopyBank<upload>(dst+offset,src+offset,std::min(chunk,n-begin));
            });
            return;
        }
        if (!bank_) { std::memcpy(dst,src,n*sizeof(IgsGaussGpu)); return; }
        for(size_t block=0;block<n;block+=32) {
            size_t count=std::min<size_t>(32,n-block);
            for(size_t field=0;field<22;++field) for(size_t j=0;j<count;++j) {
                const size_t a=((block+j)*22+field)*16;
                const size_t b=(block*22+field*32+j)*16;
                std::memcpy(dst+(upload?b:a),src+(upload?a:b),16);
            }
        }
    }
    VkDeviceSize StateBytes() const {
        return VkDeviceSize(capacity_)*(sizeof(IgsGaussGpu)+48u*reserved_sh_);
    }
    void UploadGauss(const std::vector<IgsGaussGpu>& in) {
        CopyBank<true>(static_cast<unsigned char*>(bufs_[B_GAUSS].mapped),
                       reinterpret_cast<const unsigned char*>(in.data()),in.size());
        for(uint32_t plane=0;plane<3u*SHPlanes(higher_);++plane) {
            const size_t offset=size_t(22u+plane)*capacity_*16;
            std::memset(static_cast<uint8_t*>(bufs_[B_GAUSS].mapped)+offset,0,in.size()*16);
        }
    }
    void DownloadGauss(std::vector<IgsGaussGpu>& out,BankDispatch dispatch=nullptr) {
        CopyBank<false>(reinterpret_cast<unsigned char*>(out.data()),
                        static_cast<const unsigned char*>(bufs_[B_GAUSS].mapped),out.size(),dispatch);
    }
    uint32_t ViewMseOffset() const {return 9u*PixelCapacity();}
    static constexpr uint32_t kMaxJobs = (kTrainMaxEntries+63u)/64u+kTrainMaxTiles;
    static constexpr uint32_t kMaskWords = ((kTrainMaxEntries+31u)/32u+kTrainMaxTiles)*64u;

    struct Push {
        uint32_t u0, u1, u2, u3; float f0, f1, f2, f3;
        uint32_t options; float ema,alpha,trans;
    };
    static_assert(sizeof(Push) == 48, "push constants layout");
    struct Buf {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkDeviceSize capacity = 0;
        void* mapped = nullptr;
        bool coherent = false;
        uint32_t properties=0;
    };
    static double NowMs() {
        using clock = std::chrono::steady_clock;
        return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
    }
    static VkDeviceSize AlignUp(VkDeviceSize v, VkDeviceSize a) { return (v + a - 1u) & ~(a - 1u); }

    // Two identical timestamp slots preserve the trace layout for fused passes.
    void EmptyProfile() {
        if (!profile_ || !TimestampSupported() || profile_count_+2u>54u) return;
        profile_empty_|=1u<<(profile_count_/2u);
        for (int k=0;k<2;++k)
            vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,query_pool_,profile_count_++);
    }
    PipelineSlot BandKernel(uint32_t terms) const {
        return terms==12u?(one_adam_?P_ONE_B:P_PLANES_B):terms==5u?P_FIVE_B:P_BASE_B;
    }
    void BindEye(bool second) {
        auto set=second?second_set_:desc_set_;
        vkCmdBindDescriptorSets(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pl_,0,1,&set,0,nullptr);
    }
    void Dispatch(PipelineSlot slot, uint32_t gx, uint32_t gy, uint32_t gz, Push pc,
                  bool training=true,int eyeBatch=0) {
        if(eyeBatch)BindEye(eyeBatch==2);
        const VkBuffer indirect=eyeBatch==2?second_[B_TILE_META].buf:bufs_[B_TILE_META].buf;
        pc.options=training?(pc.options|options_):0u;
        pc.ema=training && pc.u3>=tail_?ema_:0.f;
        if(!training || (slot!=P_GROUP_PROJECT && slot!=P_MASK_LAST) || !(pc.alpha>0.f)) {
            pc.alpha=0.003f;pc.trans=0.002f;
        }
        if(training && (slot==P_BANK_PROJECT || slot==P_SH_PROJECT || slot==P_GROUP_PROJECT || slot==P_LIGHT || slot==P_MASK_LAST || slot==P_WAVE || slot==P_JOINT || slot==P_DUO)) {
            const auto width=(slot==P_DUO || slot==P_WAVE || slot==P_JOINT || slot==P_LIGHT || slot==P_MASK_LAST)?pc.u0:pc.u2;
            if(width<336u) {
                const float taper=width==84u?1.f:0.5f;
                pc.alpha=std::max(pc.alpha,taper*train_alpha_);
                pc.trans=std::max(pc.trans,taper*train_trans_);
            }
        }
        pc.f2 = float(training ? geometry_ | stream_flags_ | (lean_==2u?2048u:0u) |
            (adaptive_rank_?4096u:0u) | (atomic_?8192u:0u) | quality_flags_ : geometry_ & (3u | 16u));
        // Sample only the first pair, always 13 slots per eye + one update.
        // A diagnostic draw is optional and must not shift the second eye's slots.
        const bool record_ts = profile_ && slot!=P_QUALITY && slot!=P_GUARD &&
                               TimestampSupported() && profile_count_+(eyeBatch==2?1u:2u)<=54u;
        // One interval spans both eyes for paired work, or one eye during scoring.
        if(op_times_ && eyeBatch!=2) {
            op_order_.push_back(slot);
            if(profile_count_<kOpQueries)
                vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,op_pool_,profile_count_++);
        }
        if (record_ts && eyeBatch!=2) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, profile_count_++);
        vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipes_[slot]);
        vkCmdPushConstants(cmd_, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &pc);
        if (slot==P_RANK && pc.u3!=0u) {
            // Two disjoint sets of tiles. Keep a single timestamp interval
            // and the existing final barrier, including both eyes.
            if(pc.u2==3u) {
                vkCmdBindPipeline(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pipes_[P_MID]);
                vkCmdDispatchIndirect(cmd_,indirect,(OverflowIndex()+32u)*sizeof(uint32_t));
                vkCmdBindPipeline(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pipes_[P_RANK]);
            }
            vkCmdDispatchIndirect(cmd_,indirect,(OverflowIndex()+20u)*sizeof(uint32_t));
        } else if (slot==P_BB || ((slot==P_BC || slot==P_LEAN || slot==P_BM || slot==P_ATOM || slot==P_ABS || slot==P_MOMENT || slot==P_PACK || slot==P_DOT || slot==P_STRIP || slot==P_PIXEL || slot==P_PAIR || slot==P_FETCH || slot==P_LANE || slot==P_ADD || slot==P_ROW || (slot>=P_HI && slot<=P_ROW_FOLD) || slot==P_TWIN || slot==P_SPAN) && block_backward_)) {
            vkCmdDispatchIndirect(cmd_,indirect,(OverflowIndex()+16u)*sizeof(uint32_t));
        } else vkCmdDispatch(cmd_, gx, gy, gz);
        if(eyeBatch==1)return;
        if(op_times_ && profile_count_<kOpQueries)
            vkCmdWriteTimestamp(cmd_,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,op_pool_,profile_count_++);
        if (record_ts) vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, profile_count_++);
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        VkPipelineStageFlags dst=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if ((slot==P_REDUCE_MSE && pc.u3==4u) ||
            (light_ && slot==P_BIN_FILL) || slot==P_LIGHT || slot==P_MASK_LAST || slot==P_FB || ((slot==P_FC || slot==P_FM || slot==P_FCM || slot==P_DUO || slot==P_WAVE || slot==P_JOINT) && block_backward_)) {
            mb.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            dst |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        }
        vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst,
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

    bool RunMomentBridge(const VkCommandBufferBeginInfo& bi,Push pc,std::string& err,double& waitMs) {
        HostReadBarrier(cmd_);
        if(vkEndCommandBuffer(cmd_)!=VK_SUCCESS || vkResetFences(device_,1,&fence_)!=VK_SUCCESS) {
            err="Moment bridge end/reset failed"; return false;
        }
        VkSubmitInfo submit{};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount=1;submit.pCommandBuffers=&cmd_;
        double t0=NowMs();
        if(vkQueueSubmit(queue_,1,&submit,fence_)!=VK_SUCCESS ||
           vkWaitForFences(device_,1,&fence_,VK_TRUE,60000000000ull)!=VK_SUCCESS) {
            err="Moment bridge submit/wait failed"; return false;
        }
        waitMs+=NowMs()-t0;
        if(!InvalidateWhole(bufs_[B_TILE_META]) || !InvalidateWhole(bufs_[B_SLOTS])) {
            err="Moment bridge invalidate failed"; return false;
        }
        auto* meta=static_cast<const uint32_t*>(bufs_[B_TILE_META].mapped);
        auto rows=meta[OverflowIndex()+24u];
        if(rows>kMomentRows || meta[OverflowIndex()]) {err="Moment bridge overflow";return false;}
        auto* data=static_cast<uint32_t*>(bufs_[B_SLOTS].mapped)+kMomentRows;
        if(rows && !reducer_(data,rows,err)) return false;
        if(!FlushWhole(bufs_[B_SLOTS]) || vkBeginCommandBuffer(cmd_,&bi)!=VK_SUCCESS) {
            err="Moment bridge resume failed"; return false;
        }
        vkCmdBindDescriptorSets(cmd_,VK_PIPELINE_BIND_POINT_COMPUTE,pl_,0,1,&desc_set_,0,nullptr);
        pc.u0=rows;
        if(rows) Dispatch(P_MOMENT_APPLY,(rows+63u)/64u,1u,1u,pc);
        return true;
    }
    ReplayLog* replay_=nullptr;
#include "igs_replay.inl"
#include "igs_adam_replay.inl"

    ScaleBackward mid_back_=MidRow, low_back_=MidRow;
    static PipelineSlot ScaleKernel(ScaleBackward mode) {
        // Both reduced scales use their own grid and zero checkpoint cutoff.
        if(mode==MidVectorFold)return P_FOLD;
        if(mode==MidFold)return P_ROW_FOLD;
        return mode==MidMirror ? P_ROW_MIRROR : P_ROW;
    }
    bool Needed(uint32_t i) const {
        if((mid_back_!=MidRow && i==ScaleKernel(mid_back_)) ||
           (low_back_!=MidRow && i==ScaleKernel(low_back_)))return true;
        if(replay_ && replay_->side!=336 && (i==P_VEC2 || i==P_MIRROR || i==P_FOLD))return true;
        if(i==P_ROW_MIRROR || i==P_ROW_FOLD)return replay_ && replay_->side!=336;
        if(i==P_REPLAY_RESET)return replay_!=nullptr;
        if(i>=P_REPLAY_MASK && i<=P_REPLAY_STORE)return replay_ && replay_->side==336;
        if(i>=P_REPLAY168_MASK && i<=P_REPLAY168_STORE)return replay_ && replay_->side!=336;
        if(replay_ && replay_->side==336 && i>=P_ROTATE && i<=P_FOLD)return true;
        if(i==P_WEAVE)return high_back_==24u && dual_;
        if(i==P_ONE_B)return one_adam_ || adam_log_;
        if(i==P_BASE_B || i==P_FIVE_B)return band_adam_ || adam_log_;
        if(i==P_GRAD_B)return adam_log_!=nullptr;
        if(i==P_MASK_LAST)return mask_last_;
        if(i==P_MID)return high_sort_==3u;
        if(i==P_PLANES_B)return sh_planes_;
        if(i==P_FOUR_A || i==P_FOUR_B)return four_slots_;
        if(i==P_HIRED_A || i==P_HIRED_B)return high_reduce_;
        if(i>=P_HI && i<=P_FOLD) return high_back_==1u+i-P_HI;
        if(i==P_COMPACT_A || i==P_COMPACT_B)return compact_pair_;
        if(compact_pair_ && (i==P_BANK_REDUCE || i==P_GROUP_ADAM))return false;
        if(i==P_GUARD)return !guard_.empty();
        if(i==P_QUALITY)return quality_views_!=0u;
        if(i==P_GROUP_PROJECT || i==P_GROUP_ADAM) return grouped_ || (!preview_mode_ && reserved_sh_>=9);
        if(preview_mode_ && grouped_ && (i==P_SH_PROJECT || i==P_SH_ADAM)) return false;
        if(i>=P_SH_PROJECT && i<=P_SH_APPLY) return reserved_sh_ && (i!=P_SH_APPLY || !preview_mode_ || need_density_);
        if (i==P_PACK || i==P_MOMENT_APPLY) return bool(reducer_);
        if (!preview_mode_) return true;
        if(higher_ && (i==P_BANK_PROJECT || i==P_BANK_ADAM || i==P_BANK_APPLY)) return false;
        if(i==P_EYE_A || i==P_EYE_B) return eye_;
        if(eye_ && (i==P_BANK_REDUCE || i==P_BANK_ADAM)) return false;
        if(i>=P_BANK_PROJECT && i<=P_BANK_APPLY) return bank_ && (i<P_BANK_MARK || need_density_);
        if(bank_ && (i==P_PF || i==P_RA || i==P_REDUCE_PARAMS || i==P_DENS_MARK || i==P_DENS_APPLY)) return false;
        if (i>=P_DENS_MARK && i<=P_DENS_APPLY) return need_density_;
        switch (i) {
            case P_PF: return fused_;
            case P_BAND: return sweep_==1u;
            case P_AXIS: return sweep_==2u;
            case P_AFFINE1: return affine_ && sweep_!=1u;
            case P_AFFINE2: return affine_ && !sweep_;
            case P_LF: return fused_ && !patch_loss_ && !affine_ && !pool_;
            case P_LOSS_SSIM1: return !patch_loss_ && !affine_ && !pool_;
            case P_POOL: return pool_!=0u;
            case P_PATCH: return patch_loss_;
            case P_PROJECT: case P_BIN_COUNT: case P_LOSS_BASE: case P_LOSS_SSIM2: return !fused_;
            case P_RA: return merged_adam_;
            case P_ADAM: return !merged_adam_;
            case P_WARP: return (stream_flags_&512u) && !rank_sort_;
            case P_RANK: return rank_sort_ && !reg_ && !order_;
            case P_COOP: return order_!=0u;
            case P_REG: return reg_;
            case P_DUO: return duo_ && (!light_ || wave_until_);
            case P_LIGHT: return light_!=0u && !mask_last_;
            case P_WAVE:return wave_until_!=0 && (!joint_ || joint_>84u);
            case P_JOINT:return joint_!=0;
            case P_LANE:return lane_==1u;
            case P_ADD:return lane_==2u;
            case P_TWIN:return lane_==3u;
            case P_SPAN:return lane_==4u;
            case P_DOT: return dot_;
            case P_SORT: return !(stream_flags_&512u);
            case P_FM: return !duo_ && lean_==3u && (tune_ || !(cache_mode_&1u));
            case P_FCM: return !duo_ && lean_==3u && (tune_ || (cache_mode_&1u));
            case P_BM: return lean_==3u && !atomic_;
            case P_PAIR: return contract_==1u;
            case P_FETCH: return contract_==2u;
            case P_STRIP: return strip_==1u;
            case P_PIXEL: return strip_==2u;
            case P_ROW:return (options_&96u)!=0u;
            case P_ATOM: return !(options_&96u) && !lane_ && !contract_ && !strip_ && !dot_ && atomic_ && !abs_rank_ && !moment_;
            case P_ABS: return abs_rank_;
            case P_MOMENT: return !contract_ && moment_ && !reducer_;
            case P_FORWARD: return lean_!=3u && (tune_ || (!(cache_mode_&1u) && !block_backward_));
            case P_FB: return lean_!=3u && (tune_ || (!(cache_mode_&1u) && block_backward_));
            case P_FC: return lean_!=3u && (tune_ || (cache_mode_&1u));
            case P_BC: return (cache_mode_&2u)!=0;
            case P_BB: return !lean_ && (tune_ || (!(cache_mode_&2u) && block_backward_));
            case P_STREAM: return !lean_ && (stream_flags_&192u) && (tune_ || (!(cache_mode_&2u) && !block_backward_));
            case P_LEAN: return lean_==1u || lean_==2u;
            case P_PIPE: case P_PORTABLE: case P_BACKWARD: return !(stream_flags_&192u);
            default: return true;
        }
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
        Spv spvs[P_COUNT] = {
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
            { vk::kSpv_igs_train_adam, vk::kSpv_igs_train_adam_Bytes, "adam" },
            { vk::kSpv_igs_train_backward_pipe, vk::kSpv_igs_train_backward_pipe_Bytes, "backward_pipe" },
            { vk::kSpv_igs_train_backward_portable, vk::kSpv_igs_train_backward_portable_Bytes, "backward_portable" },
            { vk::kSpv_igs_train_backward_stream, vk::kSpv_igs_train_backward_stream_Bytes, "backward_stream" },
            { vk::kSpv_igs_train_dens_mark, vk::kSpv_igs_train_dens_mark_Bytes, "dens_mark" },
            { vk::kSpv_igs_train_dens_cut, vk::kSpv_igs_train_dens_cut_Bytes, "dens_cut" },
            { vk::kSpv_igs_train_dens_scan, vk::kSpv_igs_train_dens_scan_Bytes, "dens_scan" },
            { vk::kSpv_igs_train_dens_prefix, vk::kSpv_igs_train_dens_prefix_Bytes, "dens_prefix" },
            { vk::kSpv_igs_train_dens_apply, vk::kSpv_igs_train_dens_apply_Bytes, "dens_apply" },
            { vk::kSpv_igs_train_sort_warp, vk::kSpv_igs_train_sort_warp_Bytes, "sort_warp" },
            { vk::kSpv_igs_train_forward_block, vk::kSpv_igs_train_forward_block_Bytes, "forward_block" },
            { vk::kSpv_igs_train_backward_block, vk::kSpv_igs_train_backward_block_Bytes, "backward_block" },
            { vk::kSpv_igs_train_forward_cache, vk::kSpv_igs_train_forward_cache_Bytes, "forward_cache" },
            { vk::kSpv_igs_train_backward_cache, vk::kSpv_igs_train_backward_cache_Bytes, "backward_cache" },
            { vk::kSpv_igs_train_project_fused, vk::kSpv_igs_train_project_fused_Bytes, "project_fused" },
            { vk::kSpv_igs_train_loss_fused, vk::kSpv_igs_train_loss_fused_Bytes, "loss_fused" },
            { vk::kSpv_igs_train_reduce_adam, vk::kSpv_igs_train_reduce_adam_Bytes, "reduce_adam" },
            { vk::kSpv_igs_train_backward_lean, vk::kSpv_igs_train_backward_lean_Bytes, "backward_lean" },
            { vk::kSpv_igs_train_sort_rank, vk::kSpv_igs_train_sort_rank_Bytes, "sort_rank" },
            { vk::kSpv_igs_train_forward_mask, vk::kSpv_igs_train_forward_mask_Bytes, "forward_mask" },
            { vk::kSpv_igs_train_forward_cache_mask, vk::kSpv_igs_train_forward_cache_mask_Bytes, "forward_cache_mask" },
            { vk::kSpv_igs_train_backward_mask, vk::kSpv_igs_train_backward_mask_Bytes, "backward_mask" },
            { vk::kSpv_igs_train_backward_atom, vk::kSpv_igs_train_backward_atom_Bytes, "backward_atom" },
            { vk::kSpv_igs_train_loss_patch, vk::kSpv_igs_train_loss_patch_Bytes, "loss_patch" },
            { vk::kSpv_igs_train_backward_abs, vk::kSpv_igs_train_backward_abs_Bytes, "backward_abs" },
            { vk::kSpv_igs_train_backward_moment, vk::kSpv_igs_train_backward_moment_Bytes, "backward_moment" },
            { vk::kSpv_igs_train_backward_pack, vk::kSpv_igs_train_backward_pack_Bytes, "backward_pack" },
            { vk::kSpv_igs_train_moment_apply, vk::kSpv_igs_train_moment_apply_Bytes, "moment_apply" },
            { vk::kSpv_igs_train_bank_project, vk::kSpv_igs_train_bank_project_Bytes, "bank_project" },
            { vk::kSpv_igs_train_bank_reduce, vk::kSpv_igs_train_bank_reduce_Bytes, "bank_reduce" },
            { vk::kSpv_igs_train_bank_adam, vk::kSpv_igs_train_bank_adam_Bytes, "bank_adam" },
            { vk::kSpv_igs_train_bank_mark, vk::kSpv_igs_train_bank_mark_Bytes, "bank_mark" },
            { vk::kSpv_igs_train_bank_apply, vk::kSpv_igs_train_bank_apply_Bytes, "bank_apply" },
            { vk::kSpv_igs_train_sort_reg, vk::kSpv_igs_train_sort_reg_Bytes, "sort_reg" },
            { vk::kSpv_igs_train_forward_duo, vk::kSpv_igs_train_forward_duo_Bytes, "forward_duo" },
            { vk::kSpv_igs_train_backward_dot, vk::kSpv_igs_train_backward_dot_Bytes, "backward_dot" },
            { vk::kSpv_igs_train_affine_ssim, vk::kSpv_igs_train_affine_ssim_Bytes, "affine_ssim" },
            { vk::kSpv_igs_train_affine_loss, vk::kSpv_igs_train_affine_loss_Bytes, "affine_loss" },
            { vk::kSpv_igs_train_backward_strip, vk::kSpv_igs_train_backward_strip_Bytes, "backward_strip" },
            { vk::kSpv_igs_train_backward_pixel, vk::kSpv_igs_train_backward_pixel_Bytes, "backward_pixel" },
            { vk::kSpv_igs_train_backward_pair, vk::kSpv_igs_train_backward_pair_Bytes, "backward_pair" },
            { vk::kSpv_igs_train_backward_fetch, vk::kSpv_igs_train_backward_fetch_Bytes, "backward_fetch" },
            { vk::kSpv_igs_train_sort_coop, vk::kSpv_igs_train_sort_coop_Bytes, "sort_coop" },
            { vk::kSpv_igs_train_eye_a, vk::kSpv_igs_train_eye_a_Bytes, "eye_a" },
            { vk::kSpv_igs_train_eye_b, vk::kSpv_igs_train_eye_b_Bytes, "eye_b" },
            { vk::kSpv_igs_train_sh_project, vk::kSpv_igs_train_sh_project_Bytes, "sh_project" },
            { vk::kSpv_igs_train_sh_adam, vk::kSpv_igs_train_sh_adam_Bytes, "sh_adam" },
            { vk::kSpv_igs_train_sh_apply, vk::kSpv_igs_train_sh_apply_Bytes, "sh_apply" },
            { vk::kSpv_igs_train_forward_wave, vk::kSpv_igs_train_forward_wave_Bytes, "forward_wave" },
            { vk::kSpv_igs_train_backward_lane, vk::kSpv_igs_train_backward_lane_Bytes, "backward_lane" },
            { vk::kSpv_igs_train_backward_add, vk::kSpv_igs_train_backward_add_Bytes, "backward_add" },
            { vk::kSpv_igs_train_loss_pool, vk::kSpv_igs_train_loss_pool_Bytes, "loss_pool" },
            { vk::kSpv_igs_train_forward_light, vk::kSpv_igs_train_forward_light_Bytes, "forward_light" },
            { vk::kSpv_igs_train_group_project, vk::kSpv_igs_train_group_project_Bytes, "group_project" },
            { vk::kSpv_igs_train_group_adam, vk::kSpv_igs_train_group_adam_Bytes, "group_adam" },
            { vk::kSpv_igs_train_forward_joint, vk::kSpv_igs_train_forward_joint_Bytes, "forward_joint" },
            { vk::kSpv_igs_train_backward_row, vk::kSpv_igs_train_backward_row_Bytes, "backward_row" },
            { vk::kSpv_igs_train_backward_twin, vk::kSpv_igs_train_backward_twin_Bytes, "backward_twin" },
            { vk::kSpv_igs_train_backward_span, vk::kSpv_igs_train_backward_span_Bytes, "backward_span" },
            { vk::kSpv_igs_train_loss_band, vk::kSpv_igs_train_loss_band_Bytes, "loss_band" },
            { vk::kSpv_igs_train_loss_axis, vk::kSpv_igs_train_loss_axis_Bytes, "loss_axis" },
            { vk::kSpv_igs_train_quality, vk::kSpv_igs_train_quality_Bytes, "quality" },
            { vk::kSpv_igs_train_guard, vk::kSpv_igs_train_guard_Bytes, "guard" },
            { vk::kSpv_igs_train_compact_a, vk::kSpv_igs_train_compact_a_Bytes, "compact_a" },
            { vk::kSpv_igs_train_compact_b, vk::kSpv_igs_train_compact_b_Bytes, "compact_b" },
            { vk::kSpv_igs_train_backward_hi, vk::kSpv_igs_train_backward_hi_Bytes, "backward_hi" },
            { vk::kSpv_igs_train_backward_hidot, vk::kSpv_igs_train_backward_hidot_Bytes, "backward_hidot" },
            { vk::kSpv_igs_train_backward_resid, vk::kSpv_igs_train_backward_resid_Bytes, "backward_resid" },
            { vk::kSpv_igs_train_backward_xor9, vk::kSpv_igs_train_backward_xor9_Bytes, "backward_xor9" },
            { vk::kSpv_igs_train_backward_vec2, vk::kSpv_igs_train_backward_vec2_Bytes, "backward_vec2" },
            { vk::kSpv_igs_train_backward_hit2, vk::kSpv_igs_train_backward_hit2_Bytes, "backward_hit2" },
            { vk::kSpv_igs_train_backward_gather, vk::kSpv_igs_train_backward_gather_Bytes, "backward_gather" },
            { vk::kSpv_igs_train_backward_ids, vk::kSpv_igs_train_backward_ids_Bytes, "backward_ids" },
            { vk::kSpv_igs_train_backward_single, vk::kSpv_igs_train_backward_single_Bytes, "backward_single" },
            { vk::kSpv_igs_train_backward_x3, vk::kSpv_igs_train_backward_x3_Bytes, "backward_x3" },
            { vk::kSpv_igs_train_backward_press, vk::kSpv_igs_train_backward_press_Bytes, "backward_press" },
            { vk::kSpv_igs_train_backward_stride, vk::kSpv_igs_train_backward_stride_Bytes, "backward_stride" },
            { vk::kSpv_igs_train_backward_scatter, vk::kSpv_igs_train_backward_scatter_Bytes, "backward_scatter" },
            { vk::kSpv_igs_train_backward_mixed, vk::kSpv_igs_train_backward_mixed_Bytes, "backward_mixed" },
            { vk::kSpv_igs_train_backward_ahead, vk::kSpv_igs_train_backward_ahead_Bytes, "backward_ahead" },
            { vk::kSpv_igs_train_backward_tail, vk::kSpv_igs_train_backward_tail_Bytes, "backward_tail" },
            { vk::kSpv_igs_train_backward_quads, vk::kSpv_igs_train_backward_quads_Bytes, "backward_quads" },
            { vk::kSpv_igs_train_backward_rotate, vk::kSpv_igs_train_backward_rotate_Bytes, "backward_rotate" },
            { vk::kSpv_igs_train_backward_indexed, vk::kSpv_igs_train_backward_indexed_Bytes, "backward_indexed" },
            { vk::kSpv_igs_train_backward_select, vk::kSpv_igs_train_backward_select_Bytes, "backward_select" },
            { vk::kSpv_igs_train_backward_mirror, vk::kSpv_igs_train_backward_mirror_Bytes, "backward_mirror" },
            { vk::kSpv_igs_train_backward_neighbor, vk::kSpv_igs_train_backward_neighbor_Bytes, "backward_neighbor" },
            { vk::kSpv_igs_train_backward_linear, vk::kSpv_igs_train_backward_linear_Bytes, "backward_linear" },
            { vk::kSpv_igs_train_backward_fold, vk::kSpv_igs_train_backward_fold_Bytes, "backward_fold" },
            { vk::kSpv_igs_train_backward_weave, vk::kSpv_igs_train_backward_weave_Bytes, "backward_weave" },
            { vk::kSpv_igs_train_backward_row_mirror, vk::kSpv_igs_train_backward_row_mirror_Bytes, "backward_row_mirror" },
            { vk::kSpv_igs_train_backward_row_fold, vk::kSpv_igs_train_backward_row_fold_Bytes, "backward_row_fold" },
            { vk::kSpv_igs_train_hired_a, vk::kSpv_igs_train_hired_a_Bytes, "hired_a" },
            { vk::kSpv_igs_train_hired_b, vk::kSpv_igs_train_hired_b_Bytes, "hired_b" },
            { vk::kSpv_igs_train_four_a, vk::kSpv_igs_train_four_a_Bytes, "four_a" },
            { vk::kSpv_igs_train_four_b, vk::kSpv_igs_train_four_b_Bytes, "four_b" },
            { vk::kSpv_igs_train_sort_mid, vk::kSpv_igs_train_sort_mid_Bytes, "sort_mid" },
            { vk::kSpv_igs_train_planes_b, vk::kSpv_igs_train_planes_b_Bytes, "planes_b" },
            { vk::kSpv_igs_train_replay_reset, vk::kSpv_igs_train_replay_reset_Bytes, "replay_reset" },
            { vk::kSpv_igs_train_replay_mask, vk::kSpv_igs_train_replay_mask_Bytes, "replay_mask" },
            { vk::kSpv_igs_train_replay_read, vk::kSpv_igs_train_replay_read_Bytes, "replay_read" },
            { vk::kSpv_igs_train_replay_math, vk::kSpv_igs_train_replay_math_Bytes, "replay_math" },
            { vk::kSpv_igs_train_replay_sum, vk::kSpv_igs_train_replay_sum_Bytes, "replay_sum" },
            { vk::kSpv_igs_train_replay_store, vk::kSpv_igs_train_replay_store_Bytes, "replay_store" },
            { vk::kSpv_igs_train_replay168_mask, vk::kSpv_igs_train_replay168_mask_Bytes, "replay168_mask" },
            { vk::kSpv_igs_train_replay168_read, vk::kSpv_igs_train_replay168_read_Bytes, "replay168_read" },
            { vk::kSpv_igs_train_replay168_math, vk::kSpv_igs_train_replay168_math_Bytes, "replay168_math" },
            { vk::kSpv_igs_train_replay168_sum, vk::kSpv_igs_train_replay168_sum_Bytes, "replay168_sum" },
            { vk::kSpv_igs_train_replay168_store, vk::kSpv_igs_train_replay168_store_Bytes, "replay168_store" },
            { vk::kSpv_igs_train_mask_last, vk::kSpv_igs_train_mask_last_Bytes, "mask_last" },
            { vk::kSpv_igs_train_grad_b, vk::kSpv_igs_train_grad_b_Bytes, "grad_b" },
            { vk::kSpv_igs_train_base_b, vk::kSpv_igs_train_base_b_Bytes, "base_b" },
            { vk::kSpv_igs_train_five_b, vk::kSpv_igs_train_five_b_Bytes, "five_b" },
            { vk::kSpv_igs_train_one_b, vk::kSpv_igs_train_one_b_Bytes, "one_b" },
        };
        // Prepared-set equality also checks P_MIXED and P_QUADS, so a switch
        // of job format forces the matching producer pipelines to be rebuilt.
        if(Needed(P_MIXED)) {
            spvs[P_GROUP_PROJECT]={vk::kSpv_igs_train_mixed_project,vk::kSpv_igs_train_mixed_project_Bytes,"mixed_project"};
            spvs[P_BIN_FILL]={vk::kSpv_igs_train_mixed_fill,vk::kSpv_igs_train_mixed_fill_Bytes,"mixed_fill"};
        }
        if(Needed(P_QUADS))
            spvs[P_REDUCE_MSE]={vk::kSpv_igs_train_quads_mse,vk::kSpv_igs_train_quads_mse_Bytes,"quads_mse"};
        for (uint32_t i = 0; i < P_COUNT; ++i) {
            if (!shuffle32_ && (i == P_PIPE || i == P_BACKWARD)) continue;
            // Banked density shaders do not require a 32-lane subgroup.
            if (!StreamSupported() && (i == P_STREAM || i==P_JOINT || i==P_LIGHT || i==P_MASK_LAST || i==P_WAVE || i==P_DUO || i==P_BAND || i==P_AXIS || i==P_POOL || i==P_AFFINE2 || (i>=P_WARP && i<=P_MOMENT_APPLY && i!=P_RA))) continue;
            if ((i==P_COOP || i==P_REG || i==P_RANK || i==P_PATCH) && !RankSupported()) continue;
            if (((i==P_PAIR || i==P_FETCH || i==P_LANE || i==P_ADD || i==P_ROW || (i>=P_HI && i<=P_ROW_FOLD) || i==P_TWIN || i==P_SPAN || i==P_STRIP || i==P_PIXEL || i==P_DOT || i==P_ATOM || i==P_ABS || i==P_MOMENT || i==P_PACK || i==P_MOMENT_APPLY) && !SupportsAtom()) || !Needed(i)) continue;
            VkShaderModuleCreateInfo smci{};
            smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            op_names_[i]=spvs[i].name;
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
            // Keep the existing 120k allocation on fast and balanced. The
            // larger SH3 bank, plane strides and packed IDs change together.
            const uint32_t params[]={capacity_,high_side_};
            const VkSpecializationMapEntry entries[]={{0,0,4},{1,4,4}};
            const VkSpecializationInfo sizes{2,entries,sizeof(params),params};
            if(capacity_!=kTrainMaxGauss || high_side_!=336u) cpci.stage.pSpecializationInfo=&sizes;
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
        psize.descriptorCount = (dual_?4u:2u)*B_COUNT;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = dual_?4u:2u;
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
        if (vkAllocateDescriptorSets(device_, &dsai, &desc_set_) != VK_SUCCESS ||
            vkAllocateDescriptorSets(device_, &dsai, &alt_set_) != VK_SUCCESS ||
            (dual_ && (vkAllocateDescriptorSets(device_,&dsai,&second_set_)!=VK_SUCCESS ||
                       vkAllocateDescriptorSets(device_,&dsai,&second_alt_)!=VK_SUCCESS))) {
            err = "vkAllocateDescriptorSets failed";
            return false;
        }
        return true;
    }

    bool AllocateBuffers(std::string& err) {
        static_assert(kPackedMaxViews*kTrainMaxN<=kTrainMaxViews*(kTrainMaxN+kTrainLowN));
        static_assert(kPackedMaxViews<=64u, "SH view A uses six bits");
        const uint32_t extraTiles=TileCapacity()-kTrainMaxTiles;
        const uint32_t jobs=kMaxJobs+extraTiles;
        const uint32_t maskWords=kMaskWords+64u*extraTiles;
        quality_base_=ViewMseOffset()+kTrainMaxCalls+
            (StreamSupported() && (!preview_mode_ || tune_ || block_backward_) ?64u*jobs:0u);
        const VkDeviceSize target_bytes=VkDeviceSize(kPackedMaxViews)*PixelCapacity()*sizeof(IgsFloat4);
        const bool ok =
            EnsureBuffer(bufs_[B_GAUSS], StateBytes(), true, err) &&
            EnsureBuffer(bufs_[B_PROJ], VkDeviceSize(capacity_) * sizeof(IgsTrainProjGpu), false, err) &&
            EnsureBuffer(bufs_[B_VIEW], VkDeviceSize(kPackedMaxViews) * sizeof(IgsTrainViewGpu), false, err) &&
            EnsureBuffer(bufs_[B_TARGET], target_bytes, false, err) &&
            EnsureBuffer(bufs_[B_WORK], (VkDeviceSize(quality_base_)+quality_views_*kQualityCells) * sizeof(IgsFloat4), true, err) &&
            EnsureBuffer(bufs_[B_TILE_META], (VkDeviceSize(3) * TileCapacity() + 64 + jobs +
                         (StreamSupported() && (!preview_mode_ || lean_==3u)?maskWords:0u)) * sizeof(uint32_t), false, err) &&
            EnsureBuffer(bufs_[B_TILE_ENTRY], VkDeviceSize(kTrainMaxEntries) * sizeof(uint32_t), false, err) &&
            EnsureBuffer(bufs_[B_SLOTS], (reducer_ ? VkDeviceSize(kMomentRows)*(half_rows_?33u:65u)
                        : VkDeviceSize(capacity_)*kTrainSlotsPerGauss)*sizeof(uint32_t), false, err) &&
            EnsureBuffer(bufs_[B_TILE_GRAD], StateBytes(), true, err) &&
            EnsureBuffer(bufs_[B_PPARAM], VkDeviceSize(capacity_) *
                         (compact_pair_?5u*sizeof(IgsFloat4):sizeof(IgsPParamGpu)), true, err) &&
            EnsureBuffer(bufs_[B_LOOKUP], 4096u * sizeof(float)+centers_.size()*sizeof(IgsFloat4)
                         +guard_.size()*sizeof(GuardView), false, err);
        if (!ok) return false;
        if(dual_) {
            // Only scratch is private. The optimizer, model, cameras, targets and LUT stay shared.
            for(auto b:{B_PROJ,B_WORK,B_TILE_META,B_TILE_ENTRY,B_SLOTS,B_TILE_GRAD}) {
                VkDeviceSize bytes=bufs_[b].size;
                const auto slots=std::max(4u,high_slots_);
                if(b==B_TILE_GRAD)bytes=((options_&128u)?9u*slots:11u)*capacity_*sizeof(float);
                if(b==B_SLOTS)bytes=((options_&128u)?1u+slots:2u)*capacity_*sizeof(uint32_t);
                if(!EnsureBuffer(second_[b],bytes,b==B_WORK,err))return false;
            }
        }
        std::memset(bufs_[B_PPARAM].mapped, 0, size_t(bufs_[B_PPARAM].size));
        auto* lut = static_cast<float*>(bufs_[B_LOOKUP].mapped);
        if(!centers_.empty()) std::memcpy(lut+4096u,centers_.data(),centers_.size()*sizeof(IgsFloat4));
        if(!guard_.empty()) std::memcpy(lut+4096u+4*centers_.size(),guard_.data(),guard_.size()*sizeof(GuardView));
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
        static_assert(sizeof(IgsGaussGpu)*kTrainMaxGauss >= sizeof(float)*kTrainMaxEntries*9u,
                      "both model buffers must fit the tile gradient scratch");
        UpdateSet(desc_set_,false);
        UpdateSet(alt_set_,true);
        if(dual_) {
            UpdateSet(second_set_,false,true);
            UpdateSet(second_alt_,true,true);
        }
    }
    void UpdateSet(VkDescriptorSet set,bool swapModel,bool second=false) {
        VkDescriptorBufferInfo bi[B_COUNT]{};
        VkWriteDescriptorSet writes[B_COUNT]{};
        for (uint32_t i = 0; i < B_COUNT; ++i) {
            const uint32_t j=swapModel && i==B_GAUSS ? uint32_t(B_TILE_GRAD) :
                swapModel && i==B_TILE_GRAD ? uint32_t(B_GAUSS):i;
            bi[i].buffer = second && second_[i].buf ? second_[i].buf : bufs_[j].buf;
            bi[i].offset = 0;
            bi[i].range = VK_WHOLE_SIZE;
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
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
        if(adam_log_ && (&b==&bufs_[B_GAUSS] || &b==&bufs_[B_TILE_GRAD] || &b==&frozen_))
            bci.usage|=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (&b==&bufs_[B_TILE_META] || &b==&second_[B_TILE_META]) bci.usage|=VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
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
            if (prefer_local_) score=(dl?32:0)+(hc?8:0)+(!ca?4:0);
            else if (output_mode) score = (dl ? 4 : 0) + (ca ? 16 : 0) + (hc ? 4 : 0);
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
        b.properties=mem_props_.memoryTypes[best].propertyFlags;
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

    uint32_t quality_base_=0, quality_views_=0;
    std::vector<uint8_t> quality_eye_;
    bool dual_quality_=false;
    bool ready_ = false;
    bool prepared_=false,reused_=false;
    bool preparedSet_[P_COUNT]{};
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
    VkDescriptorSet alt_set_ = VK_NULL_HANDLE;
    Buf bufs_[B_COUNT]{},second_[B_COUNT]{};
    VkDescriptorSet second_set_=VK_NULL_HANDLE,second_alt_=VK_NULL_HANDLE;
    bool dual_=false, compact_pair_=false;
    uint32_t dual_steps_=0;
    std::string device_name_;
    uint32_t subgroup_size_ = 0;
    uint32_t subgroup_ops_ = 0, shared_bytes_ = 0, descriptor_limit_ = 0;
    uint32_t n_views_ = 0;
    uint32_t packed_width_ = 0, geometry_ = 0;
    uint32_t resident_count_ = 0, stream_flags_ = 0;
    bool block_backward_=false;
    uint32_t cache_mode_=0;
    bool fused_=false,merged_adam_=false;
    uint32_t lean_=0;
    bool rank_sort_=false,adaptive_rank_=false;
    bool prefer_local_=false;
    bool atomic_=false, preview_mode_=false, need_density_=false, tune_=false;
    bool patch_loss_=false;
    bool abs_rank_=false;
    bool moment_=false;
    bool bank_=false, affine_=false;
    uint32_t sweep_=0;
    bool high_reduce_=false,four_slots_=false,sh_planes_=false;
    bool mask_last_=false, band_adam_=false, one_adam_=false;
    bool mid_bins_=false;
    bool weave_=false;
    uint32_t high_back_=0,high_sort_=0,high_slots_=0;
    uint32_t tile_cut_=0,wave_until_=0,lane_=0,light_=0,joint_=0;
    uint32_t pool_=0;
    std::vector<IgsFloat4> centers_;
    std::vector<GuardView> guard_;
    float l1_weight_=0,ssim_weight_=0;
    uint32_t capacity_=kTrainMaxGauss;
    uint32_t higher_=0,reserved_sh_=0,sh2_=1,sh3_=1;
    bool grouped_=false;
    bool eye_=false;
    uint32_t options_=0,tail_=0;
    float ema_=0,train_alpha_=0,train_trans_=0;
    uint32_t order_=0;
    bool reg_=false, duo_=false, dot_=false;
    uint32_t strip_=0,contract_=0;
    MomentReducer reducer_;
    bool half_rows_=false;
    double bridge_ms_=0, bridge_wait_ms_=0;
    uint32_t quality_flags_=0;
    uint32_t rates_=0;
    uint32_t shader_features_=0;
    uint32_t segments_ = 0;
    uint32_t dense_tile_max_ = 0;
    double dbg_final_x_ = 0.0, dbg_mse_pixel_ = 0.0, dbg_loss_x_ = 0.0;
    double dbg_view_mse_ = 0.0, dbg_target_x_ = 0.0, dbg_tilegrad0_ = 0.0;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    uint32_t timestamp_valid_bits_ = 0u;
    float timestamp_period_ = 1.0f;
    // Full-segment timing is opt-in. TRACE retains its legacy first-pair layout.
    static constexpr uint32_t kOpQueries=16u*64u;
    OpTimes* op_times_=nullptr;
    VkQueryPool op_pool_=VK_NULL_HANDLE;
    const char* op_names_[P_COUNT]{};
    std::vector<PipelineSlot> op_order_;
    bool profile_ = false;
    bool pipeline_backward_ = false;
    bool portable_backward_ = false, shuffle32_ = false;
    uint32_t profile_count_ = 0u;
    uint32_t profile_empty_=0u;
    std::vector<double> profile_ms_;
};

}  // namespace loopgs::igs
