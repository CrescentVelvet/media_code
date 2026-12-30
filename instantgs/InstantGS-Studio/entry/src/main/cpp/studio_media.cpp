// InstantGS Studio. The MP4 and cover are previews of the exact calibrated
// RGB sequence. Re-training always uses the source frames with their poses.
#include "studio_media.h"
#include "studio_motion.h"
#include "gs_ar_capture.h"
#include "gs_npu_common.h"
#include <multimedia/player_framework/native_avcodec_videoencoder.h>
#include <multimedia/player_framework/native_avmuxer.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <unistd.h>
#include <zlib.h>

namespace loopgs::studio {
namespace {
constexpr int side=1008;
struct Image {
    std::vector<uint8_t> data;
    bool read(const std::string& work, int index) {
        if(index<0 || index>9999) return false;
        char part[40]{};
        std::snprintf(part,sizeof(part),"/raw/raw_%04d.rgb",index);
        std::ifstream f(work+part,std::ios::binary);
        uint32_t h[4];
        if(!f.read(reinterpret_cast<char*>(h),sizeof(h)) || h[0]!=0x31424752 ||
           h[1]!=side || h[2]!=side || h[3]!=3) return false;
        data.resize(3*side*side);
        return bool(f.read(reinterpret_cast<char*>(data.data()),data.size()));
    }

    // Limited-range BT.601 with a 2x2 box filter for interleaved chroma.
    void nv12(uint8_t* out,int stride,int height) const {
        uint8_t* uv=out+stride*height;
        for(int y=0;y<side;y+=2) {
            for(int x=0;x<side;x+=2) {
                int r=0,g=0,b=0;
                for(int j=0;j<2;++j) {
                    const auto* row=data.data()+3*((y+j)*side+x);
                    for(int k=0;k<2;++k) {
                        const auto* p=row+3*k;
                        r+=p[0];g+=p[1];b+=p[2];
                        out[(y+j)*stride+x+k]=16+((66*p[0]+129*p[1]+25*p[2]+128)>>8);
                    }
                }
                uv[x]=128+((-38*r-74*g+112*b+512)>>10);
                uv[x+1]=128+((112*r-94*g-18*b+512)>>10);
            }
            uv+=stride;
        }
    }
    bool cover(const std::string& work) const {
        constexpr int n=side/3;
        std::vector<uint8_t> rows(n*(n*3+1));
        for(int y=0;y<n;++y) for(int x=0;x<n;++x) {
            for(int c=0;c<3;++c) {
                int value=0;
                for(int j=0;j<3;++j) for(int i=0;i<3;++i)
                    value+=data[3*((3*y+j)*side+3*x+i)+c];
                rows[y*(3*n+1)+1+3*x+c]=uint8_t((value+4)/9);
            }
        }
        uLongf size=compressBound(rows.size());
        std::vector<uint8_t> z(size);
        if(compress2(z.data(),&size,rows.data(),rows.size(),3)!=Z_OK) return false;
        std::string dest=work+"/cover.png",tmp=dest+".part";
        std::ofstream f(tmp,std::ios::binary);
        auto be=[&](uint32_t a){for(int i=24;i>=0;i-=8) f.put(char(a>>i));};
        auto chunk=[&](const char* type,const uint8_t* data,uint32_t count) {
            be(count);f.write(type,4);
            uLong crc=crc32(0,reinterpret_cast<const Bytef*>(type),4);
            if(count) {f.write(reinterpret_cast<const char*>(data),count);crc=crc32(crc,data,count);}
            be(uint32_t(crc));
        };
        f.write("\x89PNG\r\n\x1a\n",8);
        uint8_t wh[]={0,0,uint8_t(n>>8),uint8_t(n),0,0,uint8_t(n>>8),uint8_t(n),8,2,0,0,0};
        chunk("IHDR",wh,sizeof(wh));chunk("IDAT",z.data(),uint32_t(size));chunk("IEND",nullptr,0);
        f.close();
        if(f && std::rename(tmp.c_str(),dest.c_str())==0) return true;
        std::remove(tmp.c_str());
        return false;
    }
};

struct Item {uint32_t index; OH_AVBuffer* buffer; bool output;};
struct Encoder {
    std::mutex mu;
    std::condition_variable ready;
    std::deque<Item> events;
    int error=0, stride=side, height=side;
    int32_t track=-1;
    unsigned samples=0;
    int fd=-1;
    OH_AVCodec* enc=nullptr;
    OH_AVMuxer* mux=nullptr;
    bool encoding=false,started=false;
    ~Encoder() {
        if(encoding) OH_VideoEncoder_Stop(enc);
        if(enc) OH_VideoEncoder_Destroy(enc);
        if(started) OH_AVMuxer_Stop(mux);
        if(mux) OH_AVMuxer_Destroy(mux);
        if(fd>=0) close(fd);
    }
    void queue(Item item) {
        std::lock_guard<std::mutex> lock(mu);
        events.push_back(item);
        ready.notify_one();
    }
    static Encoder& self(void* p){return *static_cast<Encoder*>(p);}
    static void onError(OH_AVCodec*,int32_t code,void* p) {
        auto& s=self(p);
        std::lock_guard<std::mutex> lock(s.mu);
        s.error=code?code:-1; s.ready.notify_one();
    }
    static void onStream(OH_AVCodec*,OH_AVFormat*,void*) {}
    static void onInput(OH_AVCodec*,uint32_t idx,OH_AVBuffer* buffer,void* p) {
        self(p).queue({idx,buffer,false});
    }
    static void onOutput(OH_AVCodec*,uint32_t idx,OH_AVBuffer* buffer,void* p) {
        self(p).queue({idx,buffer,true});
    }
    std::string encode(const std::string& work,const std::vector<ArFrameMetaRecord>& frames,
                       const std::vector<int64_t>& times) {
        if(frames.empty()) return "empty";
        fd=open((work+"/preview.mp4.part").c_str(),O_RDWR|O_CREAT|O_TRUNC,0600);
        if(fd<0) return "open";
        mux=OH_AVMuxer_Create(fd,AV_OUTPUT_FORMAT_MPEG_4);
        enc=OH_VideoEncoder_CreateByMime(OH_AVCODEC_MIMETYPE_VIDEO_AVC);
        if(!mux || !enc) return "codec";
        OH_AVCodecCallback cb{onError,onStream,onInput,onOutput};
        if(OH_VideoEncoder_RegisterCallback(enc,cb,this)!=AV_ERR_OK) return "callback";
        using Format=std::unique_ptr<OH_AVFormat,decltype(&OH_AVFormat_Destroy)>;
        Format fmt(OH_AVFormat_CreateVideoFormat(OH_AVCODEC_MIMETYPE_VIDEO_AVC,side,side),OH_AVFormat_Destroy);
        if(!fmt) return "format";
        double fps=times.back()>0?std::clamp(1e6*(times.size()-1)/times.back(),1.,30.):10.;
        OH_AVFormat_SetIntValue(fmt.get(),OH_MD_KEY_PIXEL_FORMAT,AV_PIXEL_FORMAT_NV12);
        OH_AVFormat_SetDoubleValue(fmt.get(),OH_MD_KEY_FRAME_RATE,fps);
        OH_AVFormat_SetLongValue(fmt.get(),OH_MD_KEY_BITRATE,4800000);
        OH_AVFormat_SetIntValue(fmt.get(),OH_MD_KEY_I_FRAME_INTERVAL,1000);
        if(OH_VideoEncoder_Configure(enc,fmt.get())!=AV_ERR_OK) return "configure";
        if(OH_AVMuxer_AddTrack(mux,&track,fmt.get())!=AV_ERR_OK) return "track";
        if(OH_AVMuxer_Start(mux)!=AV_ERR_OK) return "mux";
        started=true;
        if(OH_VideoEncoder_Prepare(enc)!=AV_ERR_OK || OH_VideoEncoder_Start(enc)!=AV_ERR_OK) return "start";
        encoding=true;
        Format layout(OH_VideoEncoder_GetInputDescription(enc),OH_AVFormat_Destroy);
        if(layout) {
            OH_AVFormat_GetIntValue(layout.get(),OH_MD_KEY_VIDEO_STRIDE,&stride);
            OH_AVFormat_GetIntValue(layout.get(),OH_MD_KEY_VIDEO_SLICE_HEIGHT,&height);
        }
        if(!stride)stride=side;
        if(!height)height=side;
        if(stride<side || height<side || stride>4096 || height>4096) return "stride";
        size_t next=0;
        Image rgb;
        // All calls which return buffers to the codec happen outside callbacks
        // and outside the lock. A blocked codec cannot hang the UI.
        for(;;) {
            Item e{};
            {
                std::unique_lock<std::mutex> lock(mu);
                if(!ready.wait_for(lock,std::chrono::seconds(6),[&]{return error||!events.empty();}))
                    return "timeout";
                if(error) return "encoder "+std::to_string(error);
                e=events.front();events.pop_front();
            }
            OH_AVCodecBufferAttr a{};
            if(e.output) {
                if(OH_AVBuffer_GetBufferAttr(e.buffer,&a)!=AV_ERR_OK) return "attributes";
                // Some encoders return a recycled image for the empty drain
                // buffer. It has the synthetic EOS timestamp, not a capture.
                const bool config=(a.flags&AVCODEC_BUFFER_FLAGS_CODEC_DATA)!=0;
                if(a.size>0 && samples<frames.size() && (config || (a.pts>=0 && a.pts<=times.back()))) {
                    if(OH_AVMuxer_WriteSampleBuffer(mux,uint32_t(track),e.buffer)!=AV_ERR_OK) return "sample";
                    if(!config) ++samples;
                }
                if(OH_VideoEncoder_FreeOutputBuffer(enc,e.index)!=AV_ERR_OK) return "release";
                if(a.flags&AVCODEC_BUFFER_FLAGS_EOS) break;
            } else if(next<=frames.size()) {
                if(next==frames.size()) {
                    a.flags=AVCODEC_BUFFER_FLAGS_EOS;
                    a.pts=times.back()+int64_t(1e6/fps);
                } else {
                    a.pts=times[next];
                    a.size=stride*height*3/2;
                    auto* dst=OH_AVBuffer_GetAddr(e.buffer);
                    if(!dst || OH_AVBuffer_GetCapacity(e.buffer)<a.size) return "capacity";
                    if(!rgb.read(work,frames[next].frameIdx)) return "read "+std::to_string(next);
                    if(stride!=side || height!=side) std::memset(dst,0,a.size);
                    rgb.nv12(dst,stride,height);
                }
                if(OH_AVBuffer_SetBufferAttr(e.buffer,&a)!=AV_ERR_OK ||
                   OH_VideoEncoder_PushInputBuffer(enc,e.index)!=AV_ERR_OK) return "input";
                ++next;
            }
        }
        if(next!=frames.size()+1 || samples!=frames.size()) return "incomplete";
        if(OH_AVMuxer_Stop(mux)!=AV_ERR_OK) return "finish";
        started=false;
        return {};
    }
};

struct Clip {
    std::string work,result;
    napi_deferred promise{};
    napi_async_work job{};
    void prepare() {
        std::vector<ArFrameMetaRecord> frames;
        if(!ReadArFramesMeta(work+"/ar_frames_meta.bin",frames) || frames.empty() || frames.size()>180) {
            result=R"({"ok":false,"error":"相机记录不完整，请重新拍摄"})";return;
        }
        std::stable_sort(frames.begin(),frames.end(),[](const auto& a,const auto& b){return a.frameIdx<b.frameIdx;});
        Image center;
        if(!center.read(work,frames[frames.size()/2].frameIdx) || !center.cover(work)) {
            result=R"({"ok":false,"error":"无法写入封面，请检查存储空间和拍摄帧"})";return;
        }
        std::vector<int64_t> times;
        const auto motion=captureMotion(frames,kArFlagHasPose);
        for(size_t i=0;i<frames.size();++i) {
            const auto& f=frames[i];
            double ms=f.timestampMs-frames.front().timestampMs;
            int64_t pts=std::isfinite(ms) && ms>=0 && ms<=180000 ? int64_t(ms*1000.+.5) : 0;
            if(i && pts<=times.back()) pts=times.back()+83333;
            times.push_back(pts);
        }
        std::string error;
        unsigned samples=0;
        {
            Encoder video;
            error=video.encode(work,frames,times);
            samples=video.samples;
        }
        const auto dest=work+"/preview.mp4",temp=dest+".part";
        if(error.empty() && std::rename(temp.c_str(),dest.c_str())) error="publish";
        if(!error.empty()) std::remove(temp.c_str());
        std::ostringstream o;
        o<<R"({"ok":true,"count":)"<<frames.size()<<R"(,"valid":)"<<motion.valid
         <<R"(,"span":)"<<motion.span<<R"(,"lateral":)"<<motion.lateral
         <<R"(,"duration":)"<<times.back()/1000<<R"(,"samples":)"<<samples
         <<R"(,"video":)"<<(error.empty()?"true":"false")<<R"(,"codecError":")"<<JsonEscapeCommon(error)<<"\"}";
        result=o.str();
    }
};
void prepare(napi_env,void* data) {
    auto& c=*static_cast<Clip*>(data);
    try {c.prepare();}
    catch(...) {c.result=R"({"ok":false,"error":"视频处理失败，原始数据未改动"})";}
}
void complete(napi_env env,napi_status status,void* data) {
    std::unique_ptr<Clip> c(static_cast<Clip*>(data));
    if(status!=napi_ok || c->result.empty()) c->result=R"({"ok":false,"error":"视频任务已停止"})";
    napi_value value{};
    napi_create_string_utf8(env,c->result.c_str(),NAPI_AUTO_LENGTH,&value);
    napi_resolve_deferred(env,c->promise,value);
    napi_delete_async_work(env,c->job);
}
} // namespace

napi_value PrepareClip(napi_env env,napi_callback_info info) {
    size_t argc=1,n=0;
    napi_value argv[1],result{},label{};
    napi_get_cb_info(env,info,&argc,argv,nullptr,nullptr);
    char path[1024]{};
    if(argc!=1 || napi_get_value_string_utf8(env,argv[0],path,sizeof(path),&n)!=napi_ok ||
       !n || n>=sizeof(path)-1 || std::strlen(path)!=n || std::strstr(path,"..") ||
       !std::strstr(path,"/files/igs_studio/")) {
        napi_throw_error(env,nullptr,"Invalid capture directory");return nullptr;
    }
    auto clip=std::make_unique<Clip>();
    clip->work=path;
    if(napi_create_promise(env,&clip->promise,&result)!=napi_ok ||
       napi_create_string_utf8(env,"InstantGSVideo",NAPI_AUTO_LENGTH,&label)!=napi_ok ||
       napi_create_async_work(env,nullptr,label,prepare,complete,clip.get(),&clip->job)!=napi_ok ||
       napi_queue_async_work(env,clip->job)!=napi_ok) {
        if(clip->job) napi_delete_async_work(env,clip->job);
        napi_throw_error(env,nullptr,"Cannot start clip processing");return nullptr;
    }
    clip.release();
    return result;
}
} // namespace loopgs::studio
