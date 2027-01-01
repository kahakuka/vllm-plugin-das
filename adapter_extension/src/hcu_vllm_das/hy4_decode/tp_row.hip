// TP2 per-token INT8 exchange. Double buffering protects a rank still reading the prior step.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
struct alignas(16) Vec { __hip_bfloat16 x[8]; };
struct alignas(8) Code { signed char x[8]; };
constexpr int N=768;
struct Slot { Code data[90][N]; float scales[90]; };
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
__global__ void __launch_bounds__(768) send_quant(const Vec* x,int rank,Mail* me,Mail* peer,Code* out,float* scales){
    int t=threadIdx.x,r=blockIdx.x,d=rank*gridDim.x+r;
    unsigned step=me->step[r]+1;
    Slot& slot=peer->slot[step&1];
    float peak=0;
    Vec data=x[r*N+t];
    #pragma unroll
    for(int i=0;i<8;i++)peak=fmaxf(peak,fabsf(float(data.x[i])));
    // Twelve wave64 maxima. Replicate the final reduction in each wave
    // so all lanes can quantize without a second block-wide barrier.
    __shared__ float maxima[12];
    #pragma unroll
    for(int d=32;d;d>>=1)peak=fmaxf(peak,__shfl_xor(peak,d));
    if(!(t%64))maxima[t/64]=peak;
    __syncthreads();
    peak=t%64<12?maxima[t%64]:0.f;
    #pragma unroll
    for(int d=8;d;d>>=1)peak=fmaxf(peak,__shfl_xor(peak,d));
    peak=fmaxf(__shfl(peak,0),1.e-10f);
    if(!t)slot.scales[r]=scales[d]=peak/127.f;
    float factor=127.f/peak;
    Code q;
    #pragma unroll
    for(int i=0;i<8;i++)q.x[i]=(signed char)nearbyintf(float(data.x[i])*factor);
    slot.data[r][t]=out[d*N+t]=q;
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
    int row=(1-rank)*gridDim.x+r;
    const Slot& inbox=me->slot[step&1];
    if(!t)scales[row]=inbox.scales[r];
    out[row*N+t]=inbox.data[r][t];
}
extern "C" int exchange(Mail* me,Mail* peer,int rank,int rows,const Vec* x,Code* q,float* s,hipStream_t stream){
    send_quant<<<rows,768,0,stream>>>(x,rank,me,peer,q,s);
    return hipGetLastError();
}
