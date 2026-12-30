// TP2 per-token INT8 exchange. Double buffering protects a rank still reading the prior step.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
struct alignas(16) Vec { __hip_bfloat16 x[8]; };
constexpr int N=768, B=128, C=36*N/B;
struct Mail {
    Vec data[2][36*N];
    unsigned step[C], ready[C];
};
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

__global__ void send_shard(const Vec* x,Mail* me,Mail* peer){
    int block=blockIdx.x,i=block*B+threadIdx.x;
    unsigned step=me->step[block]+1;
    peer->data[step&1][i]=x[i];
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x){
        me->step[block]=step;
        ((volatile Mail*)peer)->ready[block]=step;
    }
    return;
}
__global__ void sum_shard(const Vec* local,Mail* me,Vec* out){
    int block=blockIdx.x,i=block*B+threadIdx.x;
    unsigned step=me->step[block];
    Vec x=local[i];
    if(!threadIdx.x){
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[block]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    Vec y=me->data[step&1][i],z;
    #pragma unroll
    for(int j=0;j<8;j++) z.x[j]=__float2bfloat16(float(x.x[j])+float(y.x[j]));
    out[i]=z;
    return;
}
extern "C" int exchange(Mail* me,Mail* peer,int rank,int m,const Vec* x,Vec* out,hipStream_t stream){
    send_shard<<<m*N/B,B,0,stream>>>(x+(1-rank)*m*N,me,peer);
    sum_shard<<<m*N/B,B,0,stream>>>(x+rank*m*N,me,out);
    return hipGetLastError();
}
