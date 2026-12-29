// Experimental mobile optimizer. Isotropic Gaussians, SH0, multiscale RGB loss.
// A band owns its pixels. It accumulates projected derivatives in a private
// list so the backward pass needs no floating-point atomics.
#include "instantgs_mobile.h"
#include "gs_npu_common.h"
#include "gs_renderer.h"
#include "gs_pipeline.h"
#include "gs_ar_capture.h"
#include <atomic>
#include <array>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <vulkan/vulkan.h>

namespace loopgs::igs {
namespace {
constexpr int W = Side, Band = 14, Threads = 6;
std::mutex inputMutex;
Input pending;
std::atomic<bool> cancelled{false}, busy{false};
struct Job {
    std::string work, scene, name, result;
    napi_deferred deferred{};
    napi_async_work handle{};
};
struct V {
    float x, y, z;
    V operator+(V v) const { return {x+v.x, y+v.y, z+v.z}; }
    V operator-(V v) const { return {x-v.x, y-v.y, z-v.z}; }
    V operator*(float s) const { return {x*s,y*s,z*s}; }
    float dot(V v) const { return x*v.x+y*v.y+z*v.z; }
};
struct View {
    V right, down, z, eye;
    float fx, fy, cx, cy;
    std::vector<V> hi, lo;
    V camera(V p) const {
        V d = p-eye;
        return {right.dot(d), down.dot(d), z.dot(d)};
    }
    V ray(float u, float v) const {
        return right*((u-cx)/fx) + down*((v-cy)/fy) + z;
    }
    void init(const CameraPose &c, const std::vector<uint8_t> &rgb) {
        auto axis = [&](int i) { return V{c.c2w[i],c.c2w[i+4],c.c2w[i+8]}; };
        right=axis(0); down=axis(1); z=axis(2); eye=axis(3);
        fx=c.K[0]; fy=c.K[4]; cx=c.K[2]; cy=c.K[5];
        hi.resize(W*W); lo.resize(W*W/4);
        for (int i=0; i<W*W; ++i)
            hi[i]=V{float(rgb[3*i]),float(rgb[3*i+1]),float(rgb[3*i+2])}*(1.f/255);
        for (int y=0; y<W; y+=2) for (int x=0; x<W; x+=2) {
            int i=y*W+x;
            lo[(y/2)*(W/2)+x/2]=(hi[i]+hi[i+1]+hi[i+W]+hi[i+W+1])*0.25f;
        }
    }
};

struct Gaussian {
    V p, color;
    float sigma, alpha;
    float m[8]{}, v[8]{};
    float score=0;
};
float Med(std::vector<float> &a) {
    auto m=a.begin()+a.size()/2;
    std::nth_element(a.begin(),m,a.end());
    return *m;
}

float Sad(V a, V b) {
    V d=a-b;
    return std::abs(d.x)+std::abs(d.y)+std::abs(d.z);
}

// Coarse depth from the nearest BA point in the image, then a local
// inverse-depth search with two neighboring cameras. All views train.
void Seed(const std::vector<View> &views, const std::vector<V> &points,
          int index, std::vector<Gaussian> &out) {
    const View &ref=views[index];
    std::vector<V> samples;
    std::vector<float> depths;
    for (V p : points) {
        V q=ref.camera(p);
        if (q.z<=0.01f) continue;
        float u=ref.fx*q.x/q.z+ref.cx, v=ref.fy*q.y/q.z+ref.cy;
        if (u>=0 && u<W && v>=0 && v<W) {
            samples.push_back({u,v,q.z});
            depths.push_back(q.z);
        }
    }
    if (samples.size()<6) return;
    const float median=Med(depths);
    int n=int(views.size()), gap=std::max(1,n/9);
    int left=index>=gap ? index-gap : index+gap;
    int right=index+gap<n ? index+gap : index-gap;
    if (right==left) right=index<gap ? index+2*gap : index-2*gap;
    constexpr int stride=4;
    out.reserve(W*W/(stride*stride));
    for (int y=2; y<W-1; y+=stride) for (int x=2; x<W-1; x+=stride) {
        float best=1e9f, depth=median;
        for (V s : samples) {
            float d=(x-s.x)*(x-s.x)+(y-s.y)*(y-s.y);
            if (d<best && s.z>median*.2f && s.z<median*4) { best=d; depth=s.z; }
        }
        V ray=ref.ray(x+.5f,y+.5f);
        float cost=1e9f, chosen=depth;
        const int at=y*W+x;
        for (int t=-9; t<=12; ++t) {
            float z=depth/(1+t*.06f);
            V world=ref.eye+ray*z;
            float loss=.012f*std::abs(t);
            for (int j : {left,right}) {
                const View &other=views[j];
                V p=other.camera(world);
                if (p.z<=.01f) { loss+=1; continue; }
                int u=int(other.fx*p.x/p.z+other.cx), v=int(other.fy*p.y/p.z+other.cy);
                if (u<1 || u>=W-1 || v<1 || v>=W-1) { loss+=1; continue; }
                int b=v*W+u;
                float e=Sad(ref.hi[at],other.hi[b]);
                for (int k : {-W,-1,1,W}) e+=.35f*Sad(ref.hi[at+k],other.hi[b+k]);
                loss+=std::min(e,1.f);
            }
            if (loss<cost) { cost=loss; chosen=z; }
        }
        // Single-view guesses on occlusion boundaries become floating dots.
        // Require support outside the two views used for depth search.
        V world=ref.eye+ray*chosen;
        int support=0;
        for (int k=1;k<n && support<2;++k) {
            int j=index+(k%2 ? (k+1)/2 : -k/2);
            if (j<0 || j>=n || j==left || j==right) continue;
            const auto &other=views[j];
            V p=other.camera(world);
            if (p.z<=.01f) continue;
            float u=other.fx*p.x/p.z+other.cx, v=other.fy*p.y/p.z+other.cy;
            if (u>=0 && u<W && v>=0 && v<W &&
                Sad(ref.hi[at],other.hi[int(v)*W+int(u)])<.24f) ++support;
        }
        if (support==0 || (cost>1.f && support<2)) continue;
        out.push_back({world,ref.hi[at],chosen*1.75f/ref.fx,cost<.45f?.36f:.16f});
    }
}

struct Grad { V rgb{}; float u=0,v=0,s=0,a=0; };
struct Projected {
    float u,v,z,invVar,scaleFrac;
    int x0,x1,y0,y1;
};
struct Pixel { V rgb{}; float trans=1; };
struct Entry { int id; Grad grad; };

// Same front-to-back traversal twice. Given final color C and prefix P,
// dC/da = (T * rgb - (C - P)) / (1 - a), with P taken before the splat.
template<bool Back>
void Raster(const std::vector<Gaussian> &gs, const std::vector<Projected> &proj,
            std::vector<Entry> &items, int band, int width, Pixel *acc,
            const V *finalRgb, const V *lossGrad) {
    const int row=band*Band;
    for (auto &item:items) {
        const auto &p=proj[item.id];
        const auto &g=gs[item.id];
        Grad grad;
        for (int y=std::max(row,p.y0); y<std::min(row+Band,p.y1); ++y) {
            float dy=y+.5f-p.v;
            for (int x=p.x0; x<p.x1; ++x) {
                int ii=(y-row)*width+x;
                auto &dst=acc[ii];
                if (dst.trans<.002f) continue;
                float dx=x+.5f-p.u, d2=(dx*dx+dy*dy)*p.invVar;
                if (d2>10.f) continue;
                float kernel=std::exp(-.5f*d2), a=g.alpha*kernel;
                if (a<.003f) continue;
                float w=a*dst.trans;
                if constexpr (Back) {
                    V d=lossGrad[ii];
                    grad.rgb=grad.rgb+d*w;
                    float da=d.dot(g.color*dst.trans-(finalRgb[ii]-dst.rgb))/(1-a);
                    grad.a+=da*kernel;
                    grad.u+=da*a*dx*p.invVar;
                    grad.v+=da*a*dy*p.invVar;
                    grad.s+=da*a*d2*p.scaleFrac;
                }
                dst.rgb=dst.rgb+g.color*w;
                dst.trans*=1-a;
            }
        }
        if constexpr (Back) item.grad=grad;
    }
}

struct Trainer {
    std::vector<Gaussian> gs;
    std::vector<Projected> proj;
    std::vector<Grad> grads;
    std::vector<int> order, ids;
    std::vector<Entry> bands[W/Band];
    std::array<int,4096> count{};
    float depthUnit=1;
    double step(const View &view, bool high, float decay) {
        const int width=high?W:W/2, rows=width/Band, n=int(gs.size());
        const float f=high?1.f:.5f, fx=view.fx*f, fy=view.fy*f;
        const auto &target=high?view.hi:view.lo;
        proj.resize(n);
        ids.clear(); count.fill(0);
        for (int i=0; i<n; ++i) {
            const auto &g=gs[i];
            V c=view.camera(g.p);
            if (c.z<.05f*depthUnit) continue;
            float u=fx*c.x/c.z+view.cx*f, v=fy*c.y/c.z+view.cy*f;
            float s=g.sigma*fx/c.z;
            float var=s*s+.3f, radius=std::min(16.f,3.17f*std::sqrt(var));
            if (!(u>=-radius && u<width+radius && v>=-radius && v<width+radius)) continue;
            proj[i]={u,v,c.z,1.f/var,s*s/var,std::max(0,int(u-radius)),std::min(width,int(u+radius+1)),
                     std::max(0,int(v-radius)),std::min(width,int(v+radius+1))};
            ids.push_back(i);
        }
        // Stable counting sort by inverse depth, nearest first.
        auto key=[&](int i) { return int(4095.f/(1.f+depthUnit/proj[i].z)); };
        for (int i:ids) ++count[key(i)];
        int total=0;
        for (int &c:count) { int size=c; c=total; total+=size; }
        order.resize(total);
        for (int i:ids) order[count[key(i)]++]=i;
        for (auto &b:bands) b.clear();
        for (int i:order) {
            const auto &p=proj[i];
            for (int b=p.y0/Band; b*Band<p.y1; ++b) bands[b].push_back({i,{}});
        }
        double errors[W/Band]{};
        ParallelForCommon(Threads,rows,[&](int b,int) {
            Pixel acc[W*Band];
            V color[W*Band], grad[W*Band];
            Raster<false>(gs,proj,bands[b],b,width,acc,nullptr,nullptr);
            double error=0;
            for (int i=0; i<width*Band; ++i) {
                color[i]=acc[i].rgb;
                V diff=color[i]-target[b*width*Band+i];
                float d=diff.dot(diff);
                error+=d;
                grad[i]=diff*(1.f/std::sqrt(.0025f+d));
                acc[i]=Pixel{};
            }
            errors[b]=error;
            Raster<true>(gs,proj,bands[b],b,width,acc,color,grad);
        });
        grads.assign(n,Grad{});
        for (int b=0;b<rows;++b) for (auto &e:bands[b]) {
            auto &d=grads[e.id]; auto &h=e.grad;
            d.rgb=d.rgb+h.rgb; d.u+=h.u; d.v+=h.v; d.s+=h.s; d.a+=h.a;
        }
        ParallelForCommon(Threads,Threads,[&](int tid,int) {
            for (int j=total*tid/Threads; j<total*(tid+1)/Threads; ++j) {
                int i=ids[j]; auto &g=gs[i]; auto &p=proj[i]; auto &d=grads[i];
                if (d.a==0 && d.rgb.dot(d.rgb)==0) continue;
                float dz=-(d.u*(p.u-view.cx*f)+d.v*(p.v-view.cy*f)+d.s)/p.z;
                V dp=view.right*(d.u*fx/p.z)+view.down*(d.v*fy/p.z)+view.z*dz;
                // Adam moments with a short warm-up for newly visible splats.
                auto update=[&](int k,float v) {
                    g.m[k]=.8f*g.m[k]+.2f*v;
                    g.v[k]=.98f*g.v[k]+.02f*v*v;
                    return decay*g.m[k]/(std::sqrt(g.v[k])+1e-6f);
                };
                g.p=g.p-V{update(0,dp.x),update(1,dp.y),update(2,dp.z)}*(depthUnit*.00043f);
                g.color=g.color-V{update(3,d.rgb.x),update(4,d.rgb.y),update(5,d.rgb.z)}*.010f;
                auto clip=[](float x) { return std::clamp(x,0.f,1.f); };
                g.color={clip(g.color.x),clip(g.color.y),clip(g.color.z)};
                g.sigma=std::clamp(g.sigma*std::exp(-.017f*update(6,d.s)),.00045f*depthUnit,.05f*depthUnit);
                g.alpha=std::clamp(g.alpha-.016f*update(7,d.a),.005f,.98f);
                g.score+=std::abs(d.u)+std::abs(d.v);
            }
        });
        return std::accumulate(errors,errors+rows,0.)/(3.*width*width);
    }
    void refine() {
        std::vector<float> scores;
        for (auto &g:gs) scores.push_back(g.score);
        auto top=scores.begin()+scores.size()*4/5;
        std::nth_element(scores.begin(),top,scores.end());
        std::vector<Gaussian> next;
        next.reserve(gs.size()*5/4);
        std::mt19937 rng(42);
        std::normal_distribution<float> norm;
        for (auto g:gs) {
            if (g.alpha<.035f) continue;
            if (g.score>*top && g.sigma>.001f*depthUnit) {
                V offset=V{norm(rng),norm(rng),norm(rng)}*(g.sigma*.33f);
                g.sigma*=.8f; g.alpha*=.8f;
                g.p=g.p-offset;
                next.push_back(g);
                g.p=g.p+offset*2.f;
            }
            next.push_back(g);
        }
        gs.swap(next);
    }
};

static void DumpInput(const Input &input, const std::string &work) {
    FILE *fp=std::fopen((work + "/igs_mobile_input.bin").c_str(), "wb");
    if (!fp) return;
    const char magic[8]={'I','G','S','I','N','P','0','1'};
    const int32_t n=int32_t(input.cameras.size()), m=int32_t(input.landmarks.size()), w=int32_t(Side);
    std::fwrite(magic, 1, 8, fp);
    std::fwrite(&n, 4, 1, fp); std::fwrite(&m, 4, 1, fp); std::fwrite(&w, 4, 1, fp);
    for (const auto &c : input.cameras) {
        std::fwrite(c.c2w, sizeof(float), 16, fp);
        std::fwrite(c.K, sizeof(float), 9, fp);
        std::fwrite(&c.width, sizeof(float), 1, fp);
        std::fwrite(&c.height, sizeof(float), 1, fp);
    }
    const size_t rgbBytes=size_t(Side)*Side*3;
    std::vector<uint8_t> zeros(rgbBytes, 0);
    for (int32_t i=0;i<n;++i) {
        const auto &rgb=input.rgb[static_cast<size_t>(i)];
        if (rgb.size()>=rgbBytes) std::fwrite(rgb.data(), 1, rgbBytes, fp);
        else std::fwrite(zeros.data(), 1, rgbBytes, fp);
    }
    for (const auto &p : input.landmarks) std::fwrite(p.data(), sizeof(float), 3, fp);
    std::fclose(fp);
}

// Diagnostics only. The optimizer runs independently of the Vulkan driver.
std::string GpuInfo() {
    VkApplicationInfo a{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    a.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo=&a;
    VkInstance inst{};
    if (vkCreateInstance(&ci,nullptr,&inst)!=VK_SUCCESS) return "unavailable";
    VkPhysicalDevice dev{};
    uint32_t n=1;
    std::string name="unknown";
    if (vkEnumeratePhysicalDevices(inst,&n,&dev)>=0 && n) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(dev,&p);
        name=p.deviceName;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f.pNext=&af;
        vkGetPhysicalDeviceFeatures2(dev,&f);
        name+=af.shaderBufferFloat32AtomicAdd?" atomicAddF32=yes":" atomicAddF32=no";
    }
    vkDestroyInstance(inst,nullptr);
    return name;
}

void Execute(napi_env,void *ptr) {
    Job &j=*static_cast<Job*>(ptr);
    auto fail=[&](std::string msg) { j.result="{\"ok\":false,\"error\":\""+JsonEscapeCommon(msg)+"\"}"; };
    double start=MonoNowMs();
    Input input;
    {
        std::lock_guard<std::mutex> lock(inputMutex);
        if (pending.directory!=j.work) return fail("请重新进行 AR 采集，未取得稠密相机");
        input=std::move(pending);
        pending=Input{};
    }
    ArOverlapDrainAndReleaseAllModels();
    ReleaseEarlyStageAPreload();
    int n=int(input.cameras.size());
    if (n<10 || input.landmarks.size()<24)
        return fail("有效相机或三角点不足，请对准纹理清晰的静物平稳移动");
    if (j.name.find("DUMP_INPUT") != std::string::npos) DumpInput(input, j.work);
    std::string gpu=GpuInfo();
    ViewerNotifyTierReady(1,3,"多视角深度初始化");
    std::vector<View> views(n);
    ParallelForCommon(Threads,n,[&](int i,int) { views[i].init(input.cameras[i],input.rgb[i]); });
    input.rgb.clear();
    std::vector<V> points;
    std::vector<float> depths;
    for (auto &p:input.landmarks) {
        V v{p[0],p[1],p[2]};
        if (!std::isfinite(v.dot(v))) continue;
        points.push_back(v);
        float z=views[n/2].camera(v).z;
        if (z>.01f) depths.push_back(z);
    }
    if (depths.size()<12) return fail("稀疏深度不足，请重新采集");
    Trainer model;
    model.depthUnit=Med(depths);
    constexpr int anchors=8;
    std::array<std::vector<Gaussian>,anchors> seeds;
    ParallelForCommon(Threads,anchors,[&](int a,int) {
        Seed(views,points,a*(n-1)/(anchors-1),seeds[a]);
    });
    for (auto &v:seeds) model.gs.insert(model.gs.end(),v.begin(),v.end());
    if (model.gs.size()<5000) return fail("初始化失败，请增加视角重叠");
    const double init=MonoNowMs();
    std::vector<int> sequence(n);
    std::iota(sequence.begin(),sequence.end(),0);
    std::mt19937 rng(9050);
    const int epochs=4;
    double mse[epochs]{};
    for (int ep=0;ep<epochs;++ep) {
        std::shuffle(sequence.begin(),sequence.end(),rng);
        for (int k=0;k<n;++k) {
            if (cancelled.load()) return fail("已取消");
            if (k%5==0) {
                auto label=std::to_string(n)+" 帧 · 第 "+std::to_string(ep+1)+"/"+std::to_string(epochs)+" 轮";
                ViewerNotifyTierReady(1,8+86.*(ep*n+k)/(epochs*n),label.c_str());
            }
            mse[ep]+=model.step(views[sequence[k]],ep>0,1.f-.8f*(ep*n+k)/(epochs*n))/n;
        }
        if (!std::isfinite(mse[ep])) return fail("优化数值异常");
        if (ep==1) model.refine();
    }
    const double trained=MonoNowMs();
    ViewerNotifyTierReady(1,96,"写入高斯场景");
    std::vector<GaussianSplat> splats;
    std::vector<float> axes[3];
    for (auto &g:model.gs) {
        if (g.alpha<.04f) continue;
        if (!std::isfinite(g.p.dot(g.p)+g.color.dot(g.color)+g.sigma+g.alpha)) return fail("无效高斯");
        GaussianSplat s;
        s.x=g.p.x; s.y=g.p.y; s.z=g.p.z;
        axes[0].push_back(s.x); axes[1].push_back(s.y); axes[2].push_back(s.z);
        std::fill_n(s.log_scale,3,std::log(g.sigma));
        s.opacity_logit=std::log(g.alpha/(1-g.alpha));
        V dc=(g.color-V{.5f,.5f,.5f})*3.5449077f;
        s.f_dc[0]=dc.x; s.f_dc[1]=dc.y; s.f_dc[2]=dc.z;
        splats.push_back(s);
    }
    if (splats.empty() || cancelled.load()) return fail("重建终止");
    SceneMeta meta;
    meta.id=j.scene.substr(j.scene.find_last_of('/')+1);
    meta.name=j.name;
    meta.createdAtMs=std::time(nullptr)*1000LL;
    meta.preset="instantgs_lite_cpu";
    meta.numInputViews=n; meta.numSplats=int(splats.size());
    for (int i=0;i<3;++i) {
        auto &axis=axes[i]; std::sort(axis.begin(),axis.end());
        meta.boundsMin[i]=axis[axis.size()/20]; meta.boundsMax[i]=axis[axis.size()*19/20];
        meta.centroid[i]=axis[axis.size()/2];
    }
    mkdir(j.scene.c_str(),0755);
    std::string ply=j.scene+"/scene.ply",err;
    if (!WriteGaussianPly(ply,splats,&meta.plyBytes,err)) return fail(err);
    meta.totalMs=MonoNowMs()-start;
    meta.hostMs=init-start; meta.stageCMs=trained-init; meta.plyMs=MonoNowMs()-trained;
    if (!WriteSceneJson(j.scene,meta,input.cameras,err)) return fail(err);
    std::ostringstream r;
    r<<"{\"ok\":true,\"plyPath\":\""<<JsonEscapeCommon(ply)<<"\",\"camPath\":\""
     <<JsonEscapeCommon(j.scene+"/cameras.json")<<"\",\"sceneDir\":\""<<JsonEscapeCommon(j.scene)
     <<"\",\"engine\":\"InstantGS Lite CPU\",\"gpu\":\""<<JsonEscapeCommon(gpu)
     <<"\",\"numPosedViews\":"<<n<<",\"landmarks\":"<<points.size()<<",\"numSplats\":"<<splats.size()
     <<",\"steps\":"<<epochs*n<<",\"plyBytes\":"<<meta.plyBytes<<",\"chainMs\":"<<meta.stageCMs
     <<",\"totalMs\":"<<(MonoNowMs()-start)<<",\"preprocMs\":"<<meta.hostMs
     <<",\"firstFullMse\":"<<mse[1]<<",\"lastFullMse\":"<<mse[epochs-1]<<"}";
    j.result=r.str();
}
void Complete(napi_env env,napi_status status,void *ptr) {
    auto *j=static_cast<Job*>(ptr);
    napi_value value;
    if (status!=napi_ok || j->result.empty()) j->result=R"({"ok":false,"error":"优化任务中断"})";
    napi_create_string_utf8(env,j->result.c_str(),NAPI_AUTO_LENGTH,&value);
    napi_resolve_deferred(env,j->deferred,value);
    napi_delete_async_work(env,j->handle);
    delete j;
    busy=false;
}
} // namespace

void Publish(Input data) {
    std::lock_guard<std::mutex> lock(inputMutex);
    pending=std::move(data);
}
void Cancel() { cancelled=true; }

napi_value Start(napi_env env,napi_callback_info info) {
    size_t argc=3;
    napi_value argv[3],promise,label;
    napi_get_cb_info(env,info,&argc,argv,nullptr,nullptr);
    if (argc!=3 || busy.exchange(true)) {
        napi_throw_error(env,nullptr,"Invalid arguments or optimizer busy");
        return nullptr;
    }
    cancelled=false;
    auto *j=new Job();
    auto read=[&](napi_value arg,std::string &s) {
        size_t n=0;
        if (napi_get_value_string_utf8(env,arg,nullptr,0,&n)!=napi_ok || !n || n>4096) return false;
        s.resize(n+1);
        if (napi_get_value_string_utf8(env,arg,s.data(),s.size(),&n)!=napi_ok) return false;
        s.resize(n);
        return true;
    };
    if (!read(argv[0],j->work) || !read(argv[1],j->scene) || !read(argv[2],j->name) ||
        napi_create_promise(env,&j->deferred,&promise)!=napi_ok ||
        napi_create_string_utf8(env,"InstantGS",NAPI_AUTO_LENGTH,&label)!=napi_ok ||
        napi_create_async_work(env,nullptr,label,Execute,Complete,j,&j->handle)!=napi_ok ||
        napi_queue_async_work(env,j->handle)!=napi_ok) {
        if (j->handle) napi_delete_async_work(env,j->handle);
        delete j; busy=false;
        napi_throw_error(env,nullptr,"InstantGS startup failed");
        return nullptr;
    }
    return promise;
}
} // namespace loopgs::igs
