// TP2 per-token INT8 exchange. Double buffering protects a rank still reading the prior step.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
struct alignas(16) Vec { __hip_bfloat16 x[8]; };
struct alignas(8) Code { signed char x[8]; };
constexpr int N=768;
struct Slot { Code data[72][N]; float scales[72]; };
struct Mail { Slot slot[2]; unsigned step[36], ready[36]; };
extern "C" int allocate(Mail** ptr,hipIpcMemHandle_t* handle){
    hipError_t e=hipExtMallocWithFlags((void**)ptr,sizeof(Mail),hipDeviceMallocUncached);
    if(e!=hipSuccess)return e;
    e=hipMemset(*ptr,0,sizeof(Mail));
    if(e!=hipSuccess)return e;
    return hipIpcGetMemHandle(handle,*ptr);
}
extern "C" int open_peer(Mail** ptr,hipIpcMemHandle_t* h){
    return hipIpcOpenMemHandle((void**)ptr,*h,hipIpcMemLazyEnablePeerAccess);
}
extern "C" int release(Mail* p,bool own){return own?hipFree(p):hipIpcCloseMemHandle(p);}
__global__ void send_quant(const Vec* x,int rank,Mail* me,Mail* peer,Code* out,float* scales){
    int t=threadIdx.x,r=blockIdx.x,d=rank*gridDim.x+r;
    unsigned step=me->step[r]+1;
    Slot& slot=peer->slot[step&1];
    float peak=0;
    Vec data[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        data[j]=x[r*N+j*256+t];
        #pragma unroll
        for(int i=0;i<8;i++)peak=fmaxf(peak,fabsf(float(data[j].x[i])));
    }
    using Reduce=hipcub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage tmp;
    __shared__ float factor;
    peak=Reduce(tmp).Reduce(peak,hipcub::Max{});
    if(!t){
        peak=fmaxf(peak,1.e-10f);
        factor=127.f/peak;
        slot.scales[r]=scales[d]=peak/127.f;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<3;j++){
        Code q;
        #pragma unroll
        for(int i=0;i<8;i++)q.x[i]=(signed char)nearbyintf(float(data[j].x[i])*factor);
        slot.data[r][j*256+t]=out[d*N+j*256+t]=q;
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        me->step[r]=step;
        ((volatile Mail*)peer)->ready[r]=step;
    }
    return;
}
__global__ void receive_quant(Mail* me,int offset,uint4* q,float* scales){
    int r=blockIdx.x/3,row=offset+r,t=blockIdx.x%3*128+threadIdx.x;
    unsigned step=me->step[r];
    if(!threadIdx.x){
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[r]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    Slot& slot=me->slot[step&1];
    if(!t)scales[row]=slot.scales[r];
    q[row*384+t]=reinterpret_cast<const uint4*>(slot.data[r])[t];
}
extern "C" int exchange(Mail* me,Mail* peer,int rank,int rows,const Vec* x,Code* q,float* s,hipStream_t stream){
    send_quant<<<rows,256,0,stream>>>(x,rank,me,peer,q,s);
    receive_quant<<<rows*3,128,0,stream>>>(me,(1-rank)*rows,reinterpret_cast<uint4*>(q),s);
    return hipGetLastError();
}
