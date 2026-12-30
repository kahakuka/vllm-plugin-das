// Standalone TP2/EP16 mailbox transport probe, 6144 BF16 elements and eight routes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>

using B=__hip_bfloat16;
struct alignas(16) Vec { B x[8]; };
struct alignas(8) Code { signed char x[8]; };
struct alignas(16) Route { int e[8]; };
constexpr int R=16, T=72, V=768;
struct Mail {
    unsigned int signals[R], step;
    int active[R];
    Route route[R*T];
    float scale[R*T];
    alignas(16) Code payload[R*T][V];
    Vec received[T*8][V];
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
__global__ void notify_all(Peers peers,int rank){
    int j=threadIdx.x;
    Mail* me=peers.p[rank];
    unsigned int step=me->step+1;
    __syncthreads();
    if(j<R){
        volatile unsigned int* send=peers.p[j]->signals;
        send[rank]=step;
        __threadfence_system();
    }
    if(j==0) me->step=step;
    return;
}

__device__ void wait_for(Mail* me,int j){
    const volatile unsigned int* recv=me->signals;
    unsigned int step=me->step;
    unsigned long long start=__builtin_amdgcn_s_memrealtime();
    while(recv[j]<step){
        unsigned long long now=__builtin_amdgcn_s_memrealtime();
        if(now>=start && now-start>200000000ull) __builtin_trap();
    }
}

__global__ void send(Peers peers,int rank,int rows,const Vec* x,const long* ids,const long* slots,int* counts,Code* local,float* shared_scale){
    int i=threadIdx.x;
    if(blockIdx.x<R){
        if(blockIdx.x==0 && i<R) counts[i]=0;
        Mail* dest=peers.p[blockIdx.x];
        if(!i) dest->active[rank]=rows;
        for(int j=i;j<rows*8;j+=blockDim.x)
            dest->route[rank*T+j/8].e[j%8]=ids[j]<0 ? -1 : (int)slots[ids[j]];
        return;
    }
    int r=blockIdx.x-R;
    __shared__ int target_rank[8];
    if(i<8){
        long e=ids[r*8+i];
        target_rank[i]=e<0 ? -1 : (int)slots[e]>>4;
    }
    __shared__ uint4 packets[384];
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
    __shared__ float local_factor;
    peak=Reduce(shared).Reduce(peak,hipcub::Max{});
    if(!i){
        if(local){
            float a=fmaxf(peak,1.e-10f);
            local_factor=127.f/a;
            shared_scale[r]=a/127.f;
        }
        peak=fmaxf(peak,1.e-6f);
        factor=127.f/peak;
        scale=peak*(1.f/127.f);

    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<3;j++){
        Code q;
        #pragma unroll
        for(int u=0;u<8;u++) q.x[u]=(signed char)nearbyintf(float(data[j].x[u])*factor);
        reinterpret_cast<Code*>(packets)[j*blockDim.x+i]=q;
        if(local){
            if(local_factor!=factor){
                #pragma unroll
                for(int u=0;u<8;u++) q.x[u]=(signed char)nearbyintf(float(data[j].x[u])*local_factor);
            }
            local[r*V+j*256+i]=q;
        }
    }
    __syncthreads();
    const int lane=i%64,off=rank*T+r;
    for(int k=i/64;k<8;k+=blockDim.x/64){
        int target=target_rank[k];
        if(target<0 || target>=R) continue;
        bool first=true;
        #pragma unroll
        for(int u=0;u<7;u++)
            if(u<k && target_rank[u]==target) first=false;
        if(!first) continue;
        auto* peer=peers.p[target];
        if(!lane) peer->scale[off]=scale;
        auto* dst=reinterpret_cast<uint4*>(peer->payload[off]);
        #pragma unroll
        for(int j=0;j<6;j++) dst[j*64+lane]=packets[j*64+lane];
    }
}

// Each block owns one source token. Record the exact inverse permutation locally.
__global__ void unpack(Mail* me,int rank,int cap,Code* q,float* scale,int* counts,Route* pos){
    int src=blockIdx.x%R, i=threadIdx.x;
    if(i==0) wait_for(me,src);
    __syncthreads();
    int rows=me->active[src];
    for(int row=blockIdx.x/R;row<rows;row+=T/2){
        int r=src*T+row;
        int idx=-1;
        if(i<8){
            int e=me->route[r].e[i]-rank*16;
            if(e>=0 && e<16){
                idx=e*cap+atomicAdd(counts+e,1);
                scale[idx]=me->scale[r];
            }
            pos[r].e[i]=idx;
        }
        unsigned mask=(unsigned)__ballot(idx>=0);
        if(!mask) continue;
        const auto* src=reinterpret_cast<const uint4*>(me->payload[r]);
        uint4 packet[6];
        #pragma unroll
        for(int j=0;j<6;j++) packet[j]=src[64*j+i];
        while(mask){
            int k=__ffs(mask)-1;
            int slot=__shfl(idx,k,64);
            auto* dst=reinterpret_cast<uint4*>(q+slot*V);
            #pragma unroll
            for(int j=0;j<6;j++) dst[64*j+i]=packet[j];
            mask&=mask-1;
        }
    }
}
__global__ void combine(Peers peers,int rank,const Vec* y,const Route* pos){
    int src=blockIdx.x%R, i=threadIdx.x;
    int rows=peers.p[rank]->active[src];
    for(int row=blockIdx.x/R;row<rows;row+=T/2){
        int r=src*T+row;
        int idx=(i%64)<8?pos[r].e[i%64]:-1;
        unsigned mask=(unsigned)__ballot(idx>=0);
        while(mask){
            int k=__ffs(mask)-1;
            int slot=__shfl(idx,k,64);
            auto* dst=peers.p[r/T]->received[(r%T)*8+k];
            #pragma unroll
            for(int j=0;j<3;j++) dst[256*j+i]=y[slot*V+256*j+i];
            mask&=mask-1;
        }
    }
}
template<bool ADD> __global__ void reduce(Mail* me,const long* ids,const float* w,Vec* out,const Vec* shared){
    int r=blockIdx.x/3, i=blockIdx.x%3*256+threadIdx.x;
    if(threadIdx.x<R) wait_for(me,threadIdx.x);
    __syncthreads();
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
    if constexpr(ADD){
        Vec term=shared[r*V+i];
        #pragma unroll
        for(int j=0;j<8;j++)
            result.x[j]=__float2bfloat16(float(term.x[j])+float(result.x[j]));
    }
    out[r*V+i]=result;
    return;
}
extern "C" int scatter(Peers* peers,int rank,int rows,const Vec* x,const long* ids,const long* slots,int* counts,Code* local,float* shared_scale,hipStream_t stream){
    send<<<R+rows,256,0,stream>>>(*peers,rank,rows,x,ids,slots,counts,local,shared_scale);
    notify_all<<<1,64,0,stream>>>(*peers,rank);
    return hipGetLastError();
}
extern "C" int received(Peers* peers,int rank,int cap,Code* q,float* scales,int* counts,Route* pos,hipStream_t stream){
    unpack<<<R*T/2,64,0,stream>>>(peers->p[rank],rank,cap,q,scales,counts,pos);
    return hipGetLastError();
}
extern "C" int gather_ep(Peers* peers,int rank,const Vec* y,const Route* pos,hipStream_t stream){
    combine<<<R*T/2,256,0,stream>>>(*peers,rank,y,pos);
    notify_all<<<1,64,0,stream>>>(*peers,rank);
    return hipGetLastError();
}
extern "C" int finish(Peers* peers,int rank,int rows,const long* ids,const float* w,Vec* out,hipStream_t stream){
    reduce<false><<<rows*3,256,0,stream>>>(peers->p[rank],ids,w,out,nullptr);
    return hipGetLastError();
}

__global__ void timer_samples(unsigned long long* p) {
    p[0]=__builtin_amdgcn_s_memrealtime();
    p[1]=clock64();
}
extern "C" int sample_timers(unsigned long long* dst,hipStream_t stream) {
    timer_samples<<<1,1,0,stream>>>(dst);
    return hipGetLastError();
}

extern "C" int finish_shared(Peers* peers,int rank,int rows,const long* ids,const float* w,Vec* out,const Vec* shared,hipStream_t stream){
    reduce<true><<<rows*3,256,0,stream>>>(peers->p[rank],ids,w,out,shared);
    return hipGetLastError();
}
