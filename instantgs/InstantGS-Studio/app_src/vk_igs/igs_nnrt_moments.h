#pragma once
#include "igs_nnrt_matrix.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <sstream>

namespace loopgs::igs {
// The GPU retains visibility, RGB adjoints, Q and the optimizer state.
// Only the packed S times Phi multiply is delegated to the NNRt device.
struct NpuMoments {
    mmcheck::MM mm;
    uint32_t batch=32768;
    uint64_t views=0,rows=0,calls=0;
    double buildMs=0, runMs=0, copyMs=0, refNorm=0, diffNorm=0, maxAbs=0;
    uint64_t checked=0;
    bool verify=false, bitPlanes=false, fastHex=false;
    double packMs=0;
    uint64_t planes=0, planeErrors=0, checkedPlaneValues=0, roundedErrors=0;
    std::string name;
    void *input=nullptr,*output=nullptr;

    bool init(bool half,bool check,uint32_t block,std::string& err,bool bits=false,bool radix16=false) {
        const double t=MonoNowMs();
        const size_t* ids=nullptr;
        uint32_t n=0;
        if(OH_NNDevice_GetAllDevicesID(&ids,&n)!=OH_NN_SUCCESS || !ids) {
            err="NNRt enumeration failed";return false;
        }
        for(uint32_t i=0;i<n;++i) {
            OH_NN_DeviceType type{};
            if(OH_NNDevice_GetType(ids[i],&type)!=OH_NN_SUCCESS || type!=OH_NN_ACCELERATOR) continue;
            const char* label=nullptr;
            if(OH_NNDevice_GetName(ids[i],&label)==OH_NN_SUCCESS && label) name=label;
            bitPlanes=bits||radix16;
            mm.integerBasis=radix16;
            mm.halfIO=half||bitPlanes;
            mm.high=true;
            mm.interleaved=half && !bitPlanes;
            verify=check;
            batch=block;
            std::string stage;
            int rc=mm.build(ids[i],1,batch,6,2,mm.halfIO,stage,true);
            if(rc) {err="NPU Moment "+stage+" "+std::to_string(rc);return false;}
            input=OH_NNTensor_GetDataBuffer(mm.in[0]);
            output=OH_NNTensor_GetDataBuffer(mm.output);
            if(!input || !output){err="NPU buffers unavailable";return false;}
            std::memset(input,0,batch*(mm.halfIO?2:4)*64);
            buildMs=MonoNowMs()-t;
            return true;
        }
        err="NNRt accelerator unavailable";return false;
    }

    template<class T> bool checkRows(uint32_t n) {
        const auto *x=static_cast<const T*>(input),*y=static_cast<const T*>(output);
        for(uint32_t r=0;r<n;r+=std::max(1u,n/64u)){
            for(uint32_t j=0;j<6;++j) {
                double value=0;
                for(uint32_t k=0;k<64;++k) value+=double(x[r*64+k])*double(mm.constB[k*6+j]);
                double d=double(y[r*6+j])-value;
                if(!std::isfinite(d)) return false;
                refNorm+=value*value;
                diffNorm+=d*d;
                maxAbs=std::max(std::abs(d),maxAbs);
            }
            ++checked;
        }
        return true;
    }

    // Diagnostic high-precision implementation. Expand the exact bits of
    // each binary32 input into aligned signed binary planes. For every
    // plane Phi is a multiple of 1/4 and 4*sum(abs(Phi_j)) <= 1344 for
    // each column. The products and all partial sums are representable in
    // binary16. Reassemble the six moment columns in FP64, then round just
    // once at the Vulkan boundary. The extra work is reported explicitly.
    template<bool radix16>
    bool reduceBits(void* data,uint32_t size,std::string& err) {
        const double started=MonoNowMs();
        double accel=0;
        auto *src=static_cast<float*>(data);
        auto *packed=static_cast<__fp16*>(input);
        auto *result=static_cast<const __fp16*>(output);
        constexpr int powers=radix16?72:277;
        if(batch<powers) {err="Binary reducer batch too small";return false;}
        struct Row {uint32_t id;int exp;};
        std::vector<Row> map(batch);
        double pow2[powers];
        for(int e=0;e<powers;++e) pow2[e]=std::ldexp(1.0,e*(radix16?4:1)-149);
        std::vector<double> sum(size*6u,0.0);
        uint32_t used=0;
        auto flush=[&](){
            if(!used)return true;
            double t=MonoNowMs();
            int rc=mm.run();
            accel+=MonoNowMs()-t;
            if(rc){err="Binary MatMul RunSync "+std::to_string(rc);return false;}
            for(uint32_t i=0;i<used;++i) {
                auto* dst=sum.data()+6u*map[i].id;
                double f=pow2[map[i].exp];
                for(uint32_t j=0;j<6;++j) {
                    const double h=result[i*6+j];
                    if(verify && size<=256u) {
                        double want=0;
                        for(uint32_t k=0;k<64;++k) want+=double(packed[i*64+k])*mm.constB[k*6+j];
                        ++checkedPlaneValues;
                        if(want!=h) ++planeErrors;
                    }
                    dst[j]+=f*h;
                }
            }
            ++calls;planes+=used;used=0;
            return true;
        };
        int slot[powers];
        for(uint32_t r=0;r<size;++r) {
            if(used+powers>batch && !flush())return false;
            std::fill_n(slot,powers,-1);
            for(uint32_t k=0;k<64u;++k) {
                uint32_t x;
                std::memcpy(&x,src+r*64u+k,4);
                unsigned e=(x>>23u)&255u;
                if(e==255u) {err="Nonfinite spatial gradient";return false;}
                unsigned mant=(x&0x7fffffu)|(e?0x800000u:0u);
                // Positive normal numbers have a hidden leading bit.
                int from=e?int(e)-1:0;
                int sign=x>>31u ? -1:1;
                auto place=[&](int bit,int digit) {
                    int& p=slot[bit];
                    if(p<0) {
                        p=int(used++);
                        std::memset(packed+p*64,0,64*sizeof(__fp16));
                        map[p]={r,bit};
                    }
                    packed[p*64+k]=digit;
                };
                if constexpr(radix16) {
                    int q=sign*int(mant<<(from&3));
                    for(int i=from/4;q;++i) {
                        int digit=int((uint32_t(q)+8u)&15u)-8;
                        if(digit) place(i,digit);
                        q=(q-digit)/16;
                    }
                } else {
                    while(mant) {
                        place(from+__builtin_ctz(mant),sign);
                        mant&=mant-1;
                    }
                }
            }
        }
        if(!flush())return false;
        if constexpr(radix16) {
            for(uint32_t i=0;i<size;++i) {
                auto *h=sum.data()+6*i;
                h[4]+=.25*h[0]-.5*(h[1]+h[2]);
                h[1]-=.5*h[0];h[2]-=.5*h[0];
                h[3]=2*h[3]+4.25*h[0];h[5]=2*h[5]+4.25*h[0];
            }
        }
        if(verify) {
            for(uint32_t i=0;i<size;i+=std::max(1u,size/256u)) {
                for(uint32_t j=0;j<6;++j) {
                    double v=0;
                    for(uint32_t k=0;k<64;++k) {
                        double x=double(k%8)-3.5,y=double(k/8)-3.5;
                        const double phi[]={1,x,y,x*x,x*y,y*y};
                        v+=double(src[i*64+k])*phi[j];
                    }
                    double got=sum[6*i+j],d=got-v;
                    if(!std::isfinite(d)){err="Nonfinite binary moments";return false;}
                    if(float(got)!=float(v)) ++roundedErrors;
                    refNorm+=v*v;diffNorm+=d*d;maxAbs=std::max(maxAbs,std::abs(d));
                }
                ++checked;
            }
            if(planeErrors){err="Inexact plane outputs";return false;}
        }
        for(uint32_t i=0;i<size*6u;++i) src[i]=float(sum[i]);
        runMs+=accel;
        packMs+=MonoNowMs()-started-accel;
        ++views;rows+=size;
        return true;
    }

    // Parallel signed-digit decomposition: 8 disjoint slices of the NNRt
    // tensor. Each worker finishes the last whole source row in its slice.
    // Stale tail rows are independent and never read. The input stays
    // immutable until all batches have finished (nonmonotone row order).
    bool reduceParallel(void* data,uint32_t size,std::string& err) {
        const double started=MonoNowMs();
        constexpr uint32_t NT=8, NP=72;
        if(batch<NT*NP || !bitPlanes || !mm.integerBasis) {
            err="HEXFAST requires the integer basis and a sufficiently large batch";return false;
        }
        struct Group { uint32_t id,begin,end; };
        struct alignas(64) Slice {
            std::vector<Group> groups;
            uint32_t count=0;
            bool valid=true;
            uint64_t planeChecks=0,planeFails=0,outputErrors=0,sampled=0;
            double peak=0,norm=0,delta=0;
        } part[NT];
        const auto *src=static_cast<const float*>(data);
        auto *packed=static_cast<__fp16*>(input);
        auto *result=static_cast<const __fp16*>(output);
        std::vector<unsigned char> exponent(batch);
        std::vector<float> reduced(size*6u);
        std::atomic<uint32_t> next{0};
        double pow2[NP];
        for(uint32_t e=0;e<NP;++e)pow2[e]=std::ldexp(1.0,int(4*e)-149);
        double accel=0;
        while(next.load(std::memory_order_relaxed)<size) {
            ParallelForCommon(NT,NT,[&](int t,int) {
                Slice &s=part[t];
                s.groups.clear();
                uint32_t pos=batch*t/NT,end=batch*(t+1)/NT;
                int slot[NP];
                while(pos+NP<=end) {
                    const uint32_t r=next.fetch_add(1,std::memory_order_relaxed);
                    if(r>=size)break;
                    uint32_t base=pos;
                    std::fill_n(slot,NP,-1);
                    for(uint32_t k=0;k<64;++k) {
                        uint32_t x;
                        std::memcpy(&x,src+64*r+k,4);
                        if(!(x&0x7fffffffu)) continue;
                        uint32_t e=(x>>23u)&255u;
                        if(e==255u) {s.valid=false;return;}
                        uint32_t from=e?e-1u:0u;
                        uint32_t m=((x&0x7fffffu)|(e?0x800000u:0u))<<(from&3u);
                        // Bias all eight nibbles at once, including carries.
                        // XOR restores four-bit two's complement. Magnitude
                        // of m < 2^27, so eight balanced digits always fit.
                        uint32_t digits=(((x>>31u?0u-m:m)+0x88888888u)^0x88888888u);
                        for(uint32_t i=from>>2;digits!=0;digits>>=4,++i) {
                            int digit=int(digits&15u);
                            if(!digit) continue;
                            if(digit>=8)digit-=16;
                            int &p=slot[i];
                            if(p<0) {
                                p=int(pos++);
                                std::memset(packed+64*p,0,64*sizeof(__fp16));
                                exponent[p]=static_cast<unsigned char>(i);
                            }
                            packed[64*p+k]=digit;
                        }
                    }
                    s.groups.push_back({r,base,pos});
                }
                s.count=pos-batch*t/NT;
            });
            for(auto& s:part) {
                if(!s.valid){err="Nonfinite HEXFAST input";return false;}
                planes+=s.count;
            }
            double a=MonoNowMs();
            int rc=mm.run();
            accel+=MonoNowMs()-a;
            ++calls;
            if(rc){err="HEXFAST RunSync "+std::to_string(rc);return false;}
            ParallelForCommon(NT,NT,[&](int t,int) {
                Slice &s=part[t];
                for(const auto &g:s.groups) {
                    double h[6]={};
                    for(uint32_t i=g.begin;i<g.end;++i) {
                        const double f=pow2[exponent[i]];
                        for(uint32_t j=0;j<6;++j) {
                            double value=result[6*i+j];
                            if(verify && size<=256u) {
                                double want=0;
                                for(uint32_t k=0;k<64;++k) want+=double(packed[64*i+k])*mm.constB[6*k+j];
                                ++s.planeChecks;
                                if(want!=value)++s.planeFails;
                            }
                            h[j]+=f*value;
                        }
                    }
                    h[4]+=.25*h[0]-.5*(h[1]+h[2]);
                    h[1]-=.5*h[0];h[2]-=.5*h[0];
                    h[3]=2*h[3]+4.25*h[0];h[5]=2*h[5]+4.25*h[0];
                    for(uint32_t j=0;j<6;++j) {
                        reduced[6*g.id+j]=float(h[j]);
                        if(!std::isfinite(reduced[6*g.id+j]))s.valid=false;
                    }
                    if(verify && g.id%std::max(1u,size/256u)==0) {
                        double expected[6]={};
                        for(uint32_t k=0;k<64;++k) {
                            double v=src[64*g.id+k],x=double(k%8)-3.5,y=double(k/8)-3.5;
                            const double phi[]={1,x,y,x*x,x*y,y*y};
                            for(uint32_t j=0;j<6;++j)expected[j]+=v*phi[j];
                        }
                        for(uint32_t j=0;j<6;++j) {
                            double v=expected[j],d=h[j]-v;
                            s.norm+=v*v;s.delta+=d*d;s.peak=std::max(s.peak,std::abs(d));
                            if(float(v)!=reduced[6*g.id+j])++s.outputErrors;
                        }
                        ++s.sampled;
                    }
                }
            });
        }
        for(auto& s:part) {
            if(!s.valid){err="Nonfinite HEXFAST result";return false;}
            checkedPlaneValues+=s.planeChecks;planeErrors+=s.planeFails;
            checked+=s.sampled;roundedErrors+=s.outputErrors;
            maxAbs=std::max(maxAbs,s.peak);refNorm+=s.norm;diffNorm+=s.delta;
        }
        if(planeErrors){err="Inexact HEXFAST planes";return false;}
        std::memcpy(data,reduced.data(),size_t(size)*6*sizeof(float));
        runMs+=accel;packMs+=MonoNowMs()-started-accel;
        ++views;rows+=size;
        return true;
    }

    bool reduce(void* data,uint32_t size,std::string& err) {
        if(fastHex) return reduceParallel(data,size,err);
        if(bitPlanes) return mm.integerBasis?reduceBits<true>(data,size,err):reduceBits<false>(data,size,err);
        auto* p=static_cast<unsigned char*>(data);
        const size_t bytes=mm.halfIO?2u:4u;
        for(uint32_t off=0;off<size;off+=batch) {
            uint32_t take=std::min(batch,size-off);
            double a=MonoNowMs();
            // Padded rows are independent and never consumed. The smaller
            // six-column output cannot overwrite input of subsequent blocks.
            std::memcpy(input,p+off*64*bytes,take*64*bytes);
            double b=MonoNowMs();
            int rc=mm.run();
            double c=MonoNowMs();
            if(rc){err="NPU moment RunSync "+std::to_string(rc);return false;}
            std::memcpy(p+off*6*bytes,output,take*6*bytes);
            double d=MonoNowMs();
            runMs+=c-b;copyMs+=b-a+d-c;
            ++calls;
            if(verify && !(mm.halfIO?checkRows<__fp16>(take):checkRows<float>(take))) {
                err="Nonfinite NPU moments"; return false;
            }
        }
        ++views;rows+=size;
        return true;
    }
    void report(std::ostringstream& s) const {
        s<<R"(,"npuDevice":")"<<JsonEscapeCommon(name)<<R"(","npuBatch":)"<<batch
         <<R"(,"npuIOBits":)"<<(mm.halfIO?16:32)<<R"(,"npuBuildMs":)"<<buildMs
         <<R"(,"npuViews":)"<<views<<R"(,"npuCalls":)"<<calls<<R"(,"npuRows":)"<<rows
         <<R"(,"npuRunMs":)"<<runMs<<R"(,"npuCopyMs":)"<<copyMs
         <<R"(,"npuPlanes":)"<<planes<<R"(,"npuPlaneErrors":)"<<planeErrors
         <<R"(,"npuThreads":)"<<(fastHex?8:1)<<R"(,"npuRadix":)"<<(mm.integerBasis?16:bitPlanes?2:0)
         <<R"(,"npuCheckedPlaneValues":)"<<checkedPlaneValues<<R"(,"npuRoundedErrors":)"<<roundedErrors
         <<R"(,"npuPackMs":)"<<packMs
         <<R"(,"npuCheckedRows":)"<<checked<<R"(,"npuMaxAbs":)"<<maxAbs
         <<R"(,"npuRelativeL2":)"<<std::sqrt(diffNorm/std::max(1e-30,refNorm));
    }
};
} // namespace loopgs::igs
