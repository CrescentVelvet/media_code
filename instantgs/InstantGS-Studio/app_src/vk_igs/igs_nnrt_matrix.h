#pragma once
// HarmonyOS NNRt bridge used only in explicitly enabled builds.
#include <neural_network_runtime/neural_network_core.h>
#include <neural_network_runtime/neural_network_runtime.h>
#include <string>
#include <vector>

namespace loopgs::igs::mmcheck {
struct MM {
    OH_NN_Format format=OH_NN_FORMAT_ND;
    std::vector<float> constB;
    std::vector<__fp16> halfB;
    bool halfIO=false, high=false, interleaved=false, integerBasis=false;
    MM()=default;
    MM(const MM&)=delete;
    OH_NNModel* model=nullptr;
    OH_NNCompilation* compilation=nullptr;
    OH_NNExecutor* executor=nullptr;
    NN_Tensor* in[2]{},*output=nullptr;
    NN_TensorDesc* desc[3]{};
    ~MM() {
        for(auto& v:in) if(v) OH_NNTensor_Destroy(&v);
        if(output) OH_NNTensor_Destroy(&output);
        for(auto& d:desc) if(d) OH_NNTensorDesc_Destroy(&d);
        if(executor) OH_NNExecutor_Destroy(&executor);
        if(compilation) OH_NNCompilation_Destroy(&compilation);
        if(model) OH_NNModel_Destroy(&model);
    }
    int tensor(int index,const std::vector<int32_t>& dims,OH_NN_DataType dt,
               OH_NN_TensorType role=OH_NN_TENSOR, const void* val=nullptr,size_t bytes=0) {
        NN_TensorDesc* d=OH_NNTensorDesc_Create();
        if (!d) return -1;
        int e=OH_NNTensorDesc_SetDataType(d,dt);
        if (!e) e=OH_NNTensorDesc_SetShape(d,dims.data(),dims.size());
        if (!e) e=OH_NNTensorDesc_SetFormat(d,role==OH_NN_TENSOR?format:OH_NN_FORMAT_ND);
        if (!e) e=OH_NNTensorDesc_SetName(d,("mm"+std::to_string(index)).c_str());
        if (!e) e=OH_NNModel_AddTensorToModel(model,d);
        OH_NNTensorDesc_Destroy(&d);
        if (!e && role!=OH_NN_TENSOR) e=OH_NNModel_SetTensorType(model,index,role);
        if (!e && val) e=OH_NNModel_SetTensorData(model,index,val,bytes);
        return e;
    }
    int build(size_t id,uint32_t batch,uint32_t m,uint32_t n,int rank,bool fp16,std::string& stage,
              bool fixed=false,bool control=false) {
        const uint32_t k=64;
        auto dataType=halfIO?OH_NN_FLOAT16:OH_NN_FLOAT32;
        stage="model";
        if (!(model=OH_NNModel_Construct())) return -1;
        auto shape=[=](int rows,int cols){
            std::vector<int32_t> s;
            if (rank==4) s.push_back(1);
            if (rank>=3) s.push_back(int(batch));
            s.push_back(rows);s.push_back(cols);return s;
        };
#define MM_TRY(S,F) do {stage=(S);int rc=(F);if(rc) return rc;} while(false)
        MM_TRY("A",tensor(0,shape(m,k),dataType));
        if (control) {
            MM_TRY("C",tensor(1,shape(m,k),dataType));
            uint32_t a=0,b=1;
            OH_NN_UInt32Array inputs{&a,1},outputs{&b,1},params{nullptr,0};
            MM_TRY("ReLU",OH_NNModel_AddOperation(model,OH_NN_OPS_RELU,&params,&inputs,&outputs));
            MM_TRY("io",OH_NNModel_SpecifyInputsAndOutputs(model,&inputs,&outputs));
            MM_TRY("finish",OH_NNModel_Finish(model));
            if (!(compilation=OH_NNCompilation_Construct(model))) return -3;
            MM_TRY("device",OH_NNCompilation_SetDevice(compilation,id));
            MM_TRY("compile",OH_NNCompilation_Build(compilation));
            stage="compiled";
            return 0;
        }
        MM_TRY("B",tensor(1,shape(k,n),dataType));
        if (fixed) {
            constB.resize(batch*k*n);
            for (uint32_t j=0;j<batch*k*n;++j) {
                int p=(j/n)%64;
                if(interleaved) p=(p>>1)+32*(p&1);
                float x=(p%8)-3.5f,y=(p/8)-3.5f;
                float basis[6]={1,x,y,x*x,x*y,y*y};
                if (integerBasis) {
                    // U,V in [-3,4]. Each integral column has L1 norm
                    // <= 256. Products with digits in [-8,7] and every
                    // possible partial sum are thus exact in binary16.
                    float u=x+.5f,v=y+.5f;
                    basis[1]=u; basis[2]=v;
                    basis[3]=.5f*u*(u-1.f)-2.f;
                    basis[4]=u*v;
                    basis[5]=.5f*v*(v-1.f)-2.f;
                }
                constB[j]=j%n<6?basis[j%n]:0;
            }
            if (halfIO) {
                halfB.assign(constB.begin(),constB.end());
                MM_TRY("constant",OH_NNModel_SetTensorData(model,1,halfB.data(),sizeof(__fp16)*halfB.size()));
            } else MM_TRY("constant",OH_NNModel_SetTensorData(model,1,constB.data(),sizeof(float)*constB.size()));
        }
        MM_TRY("C",tensor(2,shape(m,n),dataType));
        bool no=false;
        int8_t none=OH_NN_FUSED_NONE;
        MM_TRY("tx",tensor(3,{1},OH_NN_BOOL,OH_NN_MATMUL_TRANSPOSE_A,&no,sizeof(no)));
        MM_TRY("ty",tensor(4,{1},OH_NN_BOOL,OH_NN_MATMUL_TRANSPOSE_B,&no,sizeof(no)));
        MM_TRY("act",tensor(5,{1},OH_NN_INT8,OH_NN_MATMUL_ACTIVATION_TYPE,&none,sizeof(none)));
        uint32_t a[]={0,1},b[]={2},p[]={3,4,5};
        OH_NN_UInt32Array inputs{a,2},outputs{b,1},params{p,3};
        MM_TRY("MatMul",OH_NNModel_AddOperation(model,OH_NN_OPS_MATMUL,&params,&inputs,&outputs));
        if (fixed) inputs.size=1;
        MM_TRY("io",OH_NNModel_SpecifyInputsAndOutputs(model,&inputs,&outputs));
        MM_TRY("finish",OH_NNModel_Finish(model));
        // Directly request an on-device build. GetAvailableOperations was
        // unreliable on this runtime. A compiled, verified run is stronger.
        stage="compilation";
        if (!(compilation=OH_NNCompilation_Construct(model))) return -3;
        MM_TRY("device",OH_NNCompilation_SetDevice(compilation,id));
        if(high) MM_TRY("performance",OH_NNCompilation_SetPerformanceMode(compilation,OH_NN_PERFORMANCE_HIGH));
        MM_TRY("precision",OH_NNCompilation_EnableFloat16(compilation,fp16));
        MM_TRY("compile",OH_NNCompilation_Build(compilation));
        stage="executor";
        if (!(executor=OH_NNExecutor_Construct(compilation))) return -4;
        for(int i=0;i<3;++i) {
            if (fixed && i==1) continue;
            stage="tensor"+std::to_string(i);
            desc[i]=i==2?OH_NNExecutor_CreateOutputTensorDesc(executor,0):
                OH_NNExecutor_CreateInputTensorDesc(executor,i);
            if (!desc[i]) return -5;
            NN_Tensor*& v=i==2?output:in[i];
            v=OH_NNTensor_Create(id,desc[i]);
            if (!v || !OH_NNTensor_GetDataBuffer(v)) return -6;
            size_t size=0;
            MM_TRY("size",OH_NNTensor_GetSize(v,&size));
            if (size<(halfIO?sizeof(__fp16):sizeof(float))*batch*(i==2?m*n:i==1?k*n:m*k)) return -7;
        }
        stage="ready";return 0;
#undef MM_TRY
    }
    int run(){return OH_NNExecutor_RunSync(executor,in,constB.empty()?2:1,&output,1);}
};
} // namespace loopgs::igs::mmcheck
