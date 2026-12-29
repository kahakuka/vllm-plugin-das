#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

// One token per destination expert. Check the reciprocal instruction and scale rounding separately.
__global__ void modes(const __hip_bfloat16* x,const float* peak,const float* scale,const signed char* ref,int* err){
    int row=blockIdx.x;
    float p=peak[row],s=scale[row];
    float factors[]={127.f/p,127.f*(1.f/p),1.f/s,__builtin_amdgcn_rcpf(s),
                     127.f*__builtin_amdgcn_rcpf(p),__builtin_amdgcn_rcpf(p/127.f),1.f/(p/127.f)};
    for(int j=threadIdx.x;j<6144;j+=blockDim.x){
        int i=row*6144+j;
        float v=float(x[i]);
        #pragma unroll
        for(int k=0;k<7;k++){
            if((signed char)nearbyintf(v*factors[k])!=ref[i]) atomicAdd(err+k,1);
        }
        if((signed char)nearbyintf(v/s)!=ref[i]) atomicAdd(err+7,1);
        if((signed char)nearbyintf((v*127.f)/p)!=ref[i]) atomicAdd(err+8,1);
    }
    return;
}
extern "C" int test_modes(const __hip_bfloat16* x,const float* peak,const float* scale,const signed char* ref,int* err,hipStream_t stream){
    modes<<<256,256,0,stream>>>(x,peak,scale,ref,err);
    return hipGetLastError();
}
