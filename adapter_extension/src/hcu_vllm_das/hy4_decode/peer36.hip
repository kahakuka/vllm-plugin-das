// Standalone TP2/EP mailbox transport probe, 6144 BF16 elements and eight routes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>

using B=__hip_bfloat16;
struct alignas(16) Vec { B x[8]; };
struct alignas(8) Code { signed char x[8]; };
struct alignas(16) Route { int e[8]; };
constexpr int R=HY4_EP_SIZE, E=256/R, DP=R/2, T=90, V=768;
struct Mail {
    unsigned int signals[R], step;
    int active[R];
    Route route[R*T];
    float scale[R*T];
    alignas(16) Code payload[R*T][V];
    Vec received[T*8][V];
};
static_assert(offsetof(Mail,route)==(2*R+4)*sizeof(int));
static_assert(offsetof(Mail,scale)==(2*R+4+R*720)*sizeof(int));
static_assert(offsetof(Mail,payload)==(2*R+4+R*810)*sizeof(int));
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
        if(blockIdx.x==0 && i<E) counts[i]=0;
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
        target_rank[i]=e<0 ? -1 : (int)slots[e]>>(R==8 ? 5 : 4);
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
    int rows=((volatile Mail*)me)->active[src];
    if((unsigned)rows>T) __builtin_trap();
    if(blockIdx.x<R && !i) pos[R*T+src/8].e[src%8]=rows;
    for(int row=blockIdx.x/R;row<rows;row+=T/2){
        int r=src*T+row;
        const auto* payload=reinterpret_cast<const uint4*>(me->payload[r]);
        uint4 packet[6];
        #pragma unroll
        for(int j=0;j<6;j++) packet[j]=payload[64*j+i];
        float s=me->scale[r];
        int e=me->route[r].e[i%8]-rank*E;
        int idx=-1;
        if(i<8){
            if(e>=0 && e<E){
                int j=atomicAdd(counts+e,1); if((unsigned)j>=cap)__builtin_trap(); idx=e*cap+j;
                scale[idx]=s;
            }
            pos[r].e[i]=idx;
        }
        unsigned mask=(unsigned)__ballot(idx>=0);
        if(!mask) continue;
        while(mask){
            int k=__ffs(mask)-1;
            int slot=__shfl(idx,k,64);
            if((unsigned)slot>=E*cap) __builtin_trap();
            auto* dst=reinterpret_cast<uint4*>(q+slot*V);
            #pragma unroll
            for(int j=0;j<6;j++) dst[64*j+i]=packet[j];
            mask&=mask-1;
        }
    }
}
// One block per route avoids serializing tokens with multiple local experts.
__global__ void combine(Peers peers,int rank,const Vec* y,const Route* pos,int cap){
    constexpr int BLOCK=128;
    int src=blockIdx.x%R, i=threadIdx.x, k=blockIdx.x/R%8;
    int rows=pos[R*T+src/8].e[src%8];
    if((unsigned)rows>T) __builtin_trap();
    for(int row=blockIdx.x/(R*8);row<rows;row+=T/2){
        int slot=pos[src*T+row].e[k];
        if(slot<0) continue;
        if((unsigned)slot>=E*cap) __builtin_trap();
        auto* dst=peers.p[src]->received[row*8+k];
        #pragma unroll
        for(int j=0;j<V/BLOCK;j++) dst[j*BLOCK+i]=y[slot*V+j*BLOCK+i];
    }
}
template<bool ADD> __global__ __launch_bounds__(768) void reduce(Mail* me,const long* ids,const float* w,Vec* out,const Vec* shared){
    int r=blockIdx.x, i=threadIdx.x;
    Vec term;
    if constexpr(ADD) term=shared[r*V+i];
    float weights[8];
    bool valid[8];
    #pragma unroll
    for(int k=0;k<8;k++){
        valid[k]=ids[r*8+k]>=0;
        weights[k]=w[r*8+k];
    }
    if(threadIdx.x<R) wait_for(me,threadIdx.x);
    __syncthreads();
    Vec values[8];
    #pragma unroll
    for(int k=0;k<8;k++) values[k]=me->received[r*8+k][i];
    float acc[8]={};
    #pragma unroll
    for(int k=0;k<8;k++){
        if(valid[k]){
            Vec v=values[k];
            #pragma unroll
            for(int j=0;j<8;j++) acc[j]=fmaf(float(v.x[j]),weights[k],acc[j]);
        }
    }
    Vec result;
    #pragma unroll
    for(int j=0;j<8;j++) result.x[j]=__float2bfloat16(acc[j]);
    if constexpr(ADD){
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
extern "C" int gather_ep(Peers* peers,int rank,const Vec* y,const Route* pos,int cap,hipStream_t stream){
    combine<<<R*T/2*8,128,0,stream>>>(*peers,rank,y,pos,cap);
    notify_all<<<1,64,0,stream>>>(*peers,rank);
    return hipGetLastError();
}
extern "C" int finish(Peers* peers,int rank,int rows,const long* ids,const float* w,Vec* out,hipStream_t stream){
    reduce<false><<<rows,768,0,stream>>>(peers->p[rank],ids,w,out,nullptr);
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
    reduce<true><<<rows,768,0,stream>>>(peers->p[rank],ids,w,out,shared);
    return hipGetLastError();
}

// The existing EP mailbox is idle between final-layer combine and the next
// target forward. Use disjoint payload/received regions for the two phases.
__global__ void distribute_hidden(Peers peers,int rank,int batch,const Vec* x){
    int dst=2*(blockIdx.x%DP)+(rank%2), row=blockIdx.x/DP;
    Vec* y=reinterpret_cast<Vec*>(peers.p[dst]->payload);
    int j=row*V+threadIdx.x;
    #pragma unroll
    for(int k=0;k<3;k++,j+=256) y[rank/2*batch*V+j]=x[j];
}
__global__ void read_hidden(Mail* me,int rank,int batch,Vec* y){
    int j=blockIdx.x*V+threadIdx.x;
    if(threadIdx.x<2) wait_for(me,2*(blockIdx.x/batch)+threadIdx.x);
    __syncthreads();
    auto* x=reinterpret_cast<const Vec*>(me->payload);
    #pragma unroll
    for(int k=0;k<3;k++,j+=256) y[j]=x[j];
}
__global__ void distribute_pair(Peers peers,int rank,int batch,const float* scores,const long* ids){
    int dst=blockIdx.x, i=threadIdx.x;
    auto* pairs=reinterpret_cast<float2*>(peers.p[dst]->received);
    int offset=rank%2*DP+rank/2;
    if(i<batch){
        int j=dst/2*batch+i;
        pairs[i*R+offset]=make_float2(scores[j],float(ids[j]+offset*(120832/R)));
    }
}
__global__ void read_pair(Mail* me,int batch,long* out){
    int i=threadIdx.x;
    if(i<R)wait_for(me,i);
    __syncthreads();
    if(i<batch){
        auto* p=reinterpret_cast<const float2*>(me->received)+i*R;
        float2 best=p[0];
        #pragma unroll
        for(int k=1;k<R;k++){
            float2 b=p[k];
            if(!isnan(best.x)&&(isnan(b.x)||b.x>best.x)) best=b;
        }
        out[i]=long(best.y);
    }
}
extern "C" int wide_in(Peers* p,int rank,int batch,const Vec* x,Vec* y,hipStream_t s){
    distribute_hidden<<<DP*batch,256,0,s>>>(*p,rank,batch,x);
    notify_all<<<1,64,0,s>>>(*p,rank);
    read_hidden<<<DP*batch,256,0,s>>>(p->p[rank],rank,batch,y);
    return hipGetLastError();
}
extern "C" int wide_out(Peers* p,int rank,int batch,const float* scores,const long* ids,long* out,hipStream_t s){
    distribute_pair<<<R,64,0,s>>>(*p,rank,batch,scores,ids);
    notify_all<<<1,64,0,s>>>(*p,rank);
    read_pair<<<1,64,0,s>>>(p->p[rank],batch,out);
    return hipGetLastError();
}

// A single wave selects eight experts from 256 biased sigmoid scores.
// Contiguous lane assignments preserve the lower-id tie break.
template<class Id>
__global__ void hy4_pick(const float* x,const float* bias,float* weights,Id* ids,const bool* pad,float scale) {
    int lane=threadIdx.x,row=blockIdx.x;
    float p[4],priority[4];
    float4 logits=reinterpret_cast<const float4*>(x)[row*64+lane];
    float4 correction=reinterpret_cast<const float4*>(bias)[lane];
    #pragma unroll
    for(int i=0;i<4;i++) {
        p[i]=1.f/(1.f+__expf(-reinterpret_cast<float*>(&logits)[i]));
        priority[i]=p[i]+reinterpret_cast<float*>(&correction)[i];
    }
    float sum=0.f,own=0.f;
    int id=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        float best=priority[0];
        int ix=0;
        #pragma unroll
        for(int j=1;j<4;j++) {
            if(priority[j]>best){best=priority[j];ix=j;}
        }
        float peak=best;
        // Reduce groups of 2, 4, 8 and 16 with DPP, then merge the four rows.
        peak=fmaxf(peak,__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(peak),0xb1,15,15,false)));
        peak=fmaxf(peak,__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(peak),0x4e,15,15,false)));
        peak=fmaxf(peak,__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(peak),0x141,15,15,false)));
        peak=fmaxf(peak,__int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(peak),0x140,15,15,false)));
        peak=fmaxf(peak,__int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(peak),0x401f)));
        peak=fmaxf(peak,__shfl_xor(peak,32));
        int winner=__ffsll(__ballot(best==peak))-1;
        float value=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            if(ix==j){value=p[j];if(lane==winner)priority[j]=-INFINITY;}
        }
        float v=__int_as_float(__builtin_amdgcn_readlane(__float_as_int(value),winner));
        int expert=winner*4+__builtin_amdgcn_readlane(ix,winner);
        sum+=v;
        if(k==lane){id=expert;own=v;}
    }
    if(lane<8) {
        int off=row*8+lane;
        ids[off]=pad&&pad[row]?-1:id;
        weights[off]=sum>0.f?own*(scale/sum):0.f;
    }
}
extern "C" int hy4_pick8(int bytes,int rows,const float* x,const float* b,float* w,void* ids,const bool* pad,float scale,hipStream_t s){
    if(bytes==4)hy4_pick<<<rows,64,0,s>>>(x,b,w,(int*)ids,pad,scale);
    else hy4_pick<<<rows,64,0,s>>>(x,b,w,(long long*)ids,pad,scale);
    return hipGetLastError();
}

extern "C" int signal_peer(Peers* peers,int rank,hipStream_t stream){
    notify_all<<<1,64,0,stream>>>(*peers,rank);
    return hipGetLastError();
}
extern "C" Vec* receive_base(Mail* p){return &p->received[0][0];}
