// HY4 combined Q/KV RMSNorm. Match vLLM vector loads and LightOp INT8.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>
using B = __hip_bfloat16;
struct alignas(16) Vec { B data[8]; };
struct alignas(8) Codes { signed char data[8]; };

__global__ void pair_rms(const Vec* x,const Vec* wq,const Vec* wk,Vec* q,Vec* k,
                         Codes* codes,float* scales,int rows,int stride) {
    bool query=blockIdx.x<rows;
    int r=query ? blockIdx.x : blockIdx.x-rows;
    int threads=query ? 256 : 64;
    int i=threadIdx.x;
    Vec v, w, y;
    float sum=0;
    if (i<threads) {
        v=x[r*stride+(query?0:256)+i];
        w=(query?wq:wk)[i];
        #pragma unroll
        for(int j=0;j<8;j++){
            float a=float(v.data[j]);
            sum+=a*a;
        }
    }
    using Reduce=hipcub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage storage;
    __shared__ float inv, factor;
    // Inactive KV lanes contribute zero to the full-block sum.
    sum=Reduce(storage).Sum(sum);
    if(i==0) inv=rsqrtf(sum/(threads*8)+1.e-5f);
    __syncthreads();
    float peak=0;
    if(i<threads) {
        #pragma unroll
        for(int j=0;j<8;j++){
            y.data[j]=__float2bfloat16(float(v.data[j])*inv*float(w.data[j]));
            peak=fmaxf(peak,fabsf(float(y.data[j])));
        }
        (query?q:k)[r*threads+i]=y;
    }
    if(!query) return;
    peak=Reduce(storage).Reduce(peak,hipcub::Max{});
    if(i==0) {
        peak=fmaxf(peak,1.e-10f);
        factor=127.f/peak;
        scales[r]=peak/127.f;
    }
    __syncthreads();
    Codes packed;
    #pragma unroll
    for(int j=0;j<8;j++) packed.data[j]=(signed char)nearbyintf(float(y.data[j])*factor);
    codes[r*256+i]=packed;
}
extern "C" int apply(const Vec* x,const Vec* wq,const Vec* wk,Vec* q,Vec* k,
                     Codes* codes,float* scales,int rows,int stride,hipStream_t stream) {
    pair_rms<<<2*rows,256,0,stream>>>(x,wq,wk,q,k,codes,scales,rows,stride/8);
    return hipGetLastError();
}
