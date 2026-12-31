// TP2 per-token INT8 exchange. Double buffering protects a rank still reading the prior step.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
struct alignas(16) Vec { __hip_bfloat16 x[8]; };
constexpr int N=768, B=768, C=45*N/B;
struct Mail {
    Vec data[2][45*N];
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

__global__ void __launch_bounds__(768) exchange_shard(const Vec* send,const Vec* local,Mail* me,Mail* peer,Vec* out){
    int block=blockIdx.x,i=block*B+threadIdx.x;
    Vec x=local[i];
    Vec read=send[i];
    unsigned step=me->step[block]+1;
    peer->data[step&1][i]=read;
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x){
        me->step[block]=step;
        ((volatile Mail*)peer)->ready[block]=step;
    }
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
    exchange_shard<<<m*N/B,B,0,stream>>>(x+(1-rank)*m*N,x+rank*m*N,me,peer,out);
    return hipGetLastError();
}
