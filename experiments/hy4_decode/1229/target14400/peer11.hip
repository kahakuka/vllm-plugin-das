// Standalone TP2/EP16 mailbox transport probe, 6144 BF16 elements and eight routes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>

using B=__hip_bfloat16;
struct alignas(16) Vec { B x[8]; };
struct alignas(8) Code { signed char x[8]; };
struct Route { int e[8]; };
constexpr int R=16, T=72, V=768;
struct Mail {
    unsigned int signals[R], step;
    Route route[R*T];
    float scale[R*T];
    Code payload[R*T][V];
    Vec received[T*8][V];
    Code local[T][V];
    float local_scale[T];
};
struct Peers { Mail* p[R]; };

extern "C" int allocate(Mail** ptr,hipIpcMemHandle_t* handle) {
    hipError_t err=hipExtMallocWithFlags((void**)ptr,sizeof(Mail),hipDeviceMallocUncached);
    if(err!=hipSuccess) return err;
    err=hipMemset(*ptr,0,sizeof(Mail));
    if(err!=hipSuccess) return err;
    return hipIpcGetMemHandle(handle,*ptr);
}
extern "C" int open_peer(Mail** ptr,hipIpcMemHandle_t* handle){
    return hipIpcOpenMemHandle((void**)ptr,*handle,hipIpcMemLazyEnablePeerAccess);
}
extern "C" int release(Mail* ptr,bool own){
    return own?hipFree(ptr):hipIpcCloseMemHandle(ptr);
}
__global__ void sync_all(Peers peers,int rank){
    int j=threadIdx.x;
    Mail* me=peers.p[rank];
    unsigned int step=me->step+1;
    __syncthreads();
    if(j<R){
        volatile unsigned int* send=peers.p[j]->signals;
        volatile unsigned int* recv=me->signals;
        send[rank]=step;
        __threadfence_system();
        auto start=clock64();
        while(recv[j]<step){
            if(clock64()-start>10000000000ull) __builtin_trap();
        }
    }
    if(j==0) me->step=step;
}

__global__ void routes(Peers peers,int rank,int rows,const long* ids,int* counts){
    int t=threadIdx.x;
    if(blockIdx.x>=R){
        int row=(blockIdx.x-R)/8,k=(blockIdx.x-R)%8;
        int target=(int)ids[row*8+k]>>4;
        if(target<0 || target>=R) return;
        for(int j=0;j<k;j++) if(((int)ids[row*8+j]>>4)==target) return;
        Mail* peer=peers.p[target];
        int off=rank*T+row;
        if(!t) peer->scale[off]=peers.p[rank]->local_scale[row];
        #pragma unroll
        for(int j=0;j<6;j++) peer->payload[off][128*j+t]=peers.p[rank]->local[row][128*j+t];
        return;
    }
    if(blockIdx.x==0 && t<R) counts[t]=0;
    for(int i=t;i<T*8;i+=blockDim.x){
        peers.p[blockIdx.x]->route[rank*T+i/8].e[i%8]=i<rows*8?(int)ids[i]:-1;
    }
    return;
}

__global__ void dispatch(Peers peers,int rank,const Vec* x,const long* ids){
    int r=blockIdx.x,i=threadIdx.x;
    Vec data[3];
    float peak=0;
    #pragma unroll
    for(int j=0;j<3;j++){
        data[j]=x[r*V+j*256+i];
        #pragma unroll
        for(int u=0;u<8;u++) peak=fmaxf(peak,fabsf(float(data[j].x[u])));
    }
    using Reduce=hipcub::BlockReduce<float,256>;
    __shared__ Reduce::TempStorage shared;
    __shared__ float scale;
    __shared__ float factor;
    peak=Reduce(shared).Reduce(peak,hipcub::Max{});
    if(!i){
        peak=fmaxf(peak,1.e-6f);
        factor=127.f/peak;
        scale=peak*(1.f/127.f);
        peers.p[rank]->local_scale[r]=scale;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<3;j++){
        Code q;
        #pragma unroll
        for(int u=0;u<8;u++) q.x[u]=(signed char)nearbyintf(float(data[j].x[u])*factor);
        peers.p[rank]->local[r][j*256+i]=q;
    }
    return;
}

// Each block owns one source token. Record the exact inverse permutation locally.
__global__ void unpack(Mail* me,int rank,int cap,Code* q,float* scale,int* counts,Route* pos){
    int r=blockIdx.x,i=threadIdx.x;
    __shared__ int dst[8];
    if(i<8){
        int e=me->route[r].e[i]-rank*16;
        int idx=-1;
        if(e>=0 && e<16){
            idx=e*cap+atomicAdd(counts+e,1);
            scale[idx]=me->scale[r];
        }
        dst[i]=idx;
        pos[r].e[i]=idx;
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<8;k++) if(dst[k]>=0){
        #pragma unroll
        for(int j=0;j<6;j++) q[dst[k]*V+128*j+i]=me->payload[r][128*j+i];
    }
    return;
}
__global__ void combine(Peers peers,const Vec* y,const Route* pos){
    int r=blockIdx.x,i=threadIdx.x;
    Route p=pos[r];
    #pragma unroll
    for(int k=0;k<8;k++) if(p.e[k]>=0){
        auto dst=peers.p[r/T]->received[(r%T)*8+k];
        #pragma unroll
        for(int j=0;j<6;j++) dst[128*j+i]=y[p.e[k]*V+128*j+i];
    }
    return;
}
__global__ void reduce(Mail* me,const long* ids,const float* w,Vec* out){
    int r=blockIdx.x/6, i=blockIdx.x%6*128+threadIdx.x;
    float acc[8]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        int index=r*8+k;
        if(ids[index]>=0){
            Vec v=me->received[index][i];
            #pragma unroll
            for(int j=0;j<8;j++) acc[j]=fmaf(float(v.x[j]),w[index],acc[j]);
        }
    }
    Vec result;
    #pragma unroll
    for(int j=0;j<8;j++) result.x[j]=__float2bfloat16(acc[j]);
    out[r*V+i]=result;
    return;
}
extern "C" int scatter(Peers* peers,int rank,int rows,const Vec* x,const long* ids,int* counts,hipStream_t stream){
    dispatch<<<rows,256,0,stream>>>(*peers,rank,x,ids);
    routes<<<16+rows*8,128,0,stream>>>(*peers,rank,rows,ids,counts);
    return hipGetLastError();
}
extern "C" int received(Peers* peers,int rank,int cap,Code* q,float* scales,int* counts,Route* pos,hipStream_t stream){
    sync_all<<<1,64,0,stream>>>(*peers,rank);
    unpack<<<R*T,128,0,stream>>>(peers->p[rank],rank,cap,q,scales,counts,pos);
    return hipGetLastError();
}
extern "C" int gather_ep(Peers* peers,const Vec* y,const Route* pos,hipStream_t stream){
    combine<<<R*T,128,0,stream>>>(*peers,y,pos);
    return hipGetLastError();
}
extern "C" int finish(Peers* peers,int rank,int rows,const long* ids,const float* w,Vec* out,hipStream_t stream){
    sync_all<<<1,64,0,stream>>>(*peers,rank);
    reduce<<<rows*6,128,0,stream>>>(peers->p[rank],ids,w,out);
    return hipGetLastError();
}
