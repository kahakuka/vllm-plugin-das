// TP2 per-token INT8 exchange. Double buffering protects a rank still reading the prior step.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
struct alignas(16) Vec { __hip_bfloat16 x[8]; };
struct alignas(8) Code { signed char x[8]; };
constexpr int N=768;
struct Slot { Vec data[45][N]; };
struct Mail { Slot slot[2]; unsigned step[45], ready[45]; };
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

__global__ void collect(const Vec* x,int rank,int rows,Mail* me,Mail* peer,Vec* full,Code* out,float* scales){
    // Publish the remote rows first. Other blocks can quantize local rows
    // independently while the publishing blocks wait for the matching peer.
    int r=blockIdx.x%rows,t=threadIdx.x;
    bool send=blockIdx.x<rows;
    int d=(rank^int(send))*rows+r;
    const Vec* src=x+r*N;
    if(send){
        unsigned step=me->step[r]+1;
        #pragma unroll
        for(int j=0;j<3;j++)peer->slot[step&1].data[r][j*256+t]=x[r*N+j*256+t];
        __threadfence_system();
        __syncthreads();
        if(!t){
            me->step[r]=step;
            ((volatile Mail*)peer)->ready[r]=step;
        }
        if(!threadIdx.x){
            unsigned long long start=__builtin_amdgcn_s_memrealtime();
            while(((volatile Mail*)me)->ready[r]<step){
                unsigned long long now=__builtin_amdgcn_s_memrealtime();
                if(now>=start && now-start>200000000ull)__builtin_trap();
            }
        }
        __syncthreads();
        src=me->slot[step&1].data[r];
    }
    float peak=0;
    Vec data[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        full[d*N+j*256+t]=data[j]=src[j*256+t];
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
        scales[d]=peak/127.f;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<3;j++){
        Code q;
        #pragma unroll
        for(int i=0;i<8;i++)q.x[i]=(signed char)nearbyintf(float(data[j].x[i])*factor);
        out[d*N+j*256+t]=q;
    }

}
extern "C" int exchange(Mail* me,Mail* peer,int rank,int rows,const Vec* x,Vec* full,Code* q,float* s,hipStream_t stream){
    collect<<<2*rows,256,0,stream>>>(x,rank,rows,me,peer,full,q,s);
    return hipGetLastError();
}
