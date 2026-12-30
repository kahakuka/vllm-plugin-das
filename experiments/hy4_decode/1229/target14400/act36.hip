// Preserve the BF16 activation rounding before symmetric INT8 quantization.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
using B=__hip_bfloat16;
struct alignas(16) Vec { B v[8]; };
struct alignas(8) Quant { signed char v[8]; };

template<int Mode>
__global__ void act(const Vec* gate,Quant* q,float* s){
    int t=threadIdx.x, r=blockIdx.x;
    Vec a=gate[r*512+t],b=gate[r*512+t+256],y;
    float peak=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        float x=float(a.v[i]), d=1.f+expf(-x);
        float u=Mode&2 ? x*(1.f/d) : x/d;
        y.v[i]=B((Mode&1 ? float(B(u)) : u)*float(b.v[i]));
        peak=fmaxf(peak,fabsf(float(y.v[i])));
    }
    using Reduce=hipcub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage shared;
    __shared__ float factor;
    peak=Reduce(shared).Reduce(peak,hipcub::Max{});
    if(!t){
        s[r]=peak/127.f;
        factor=peak==0 ? 0.f : 127.f/peak;
    }
    __syncthreads();
    Quant code;
    #pragma unroll
    for(int i=0;i<8;i++) code.v[i]=(signed char)nearbyintf(float(y.v[i])*factor);
    q[r*256+t]=code;
}
extern "C" int launch(const Vec* x,Quant* q,float* s,int mode,hipStream_t stream){
    switch(mode){
#define RUN(i) case i: act<i><<<36,256,0,stream>>>(x,q,s); break
        RUN(0); RUN(1); RUN(2); RUN(3);
#undef RUN
        default: return -1;
    }
    return hipGetLastError();
}
