#include <hip/hip_runtime.h>
using Vec=uint4;
struct Slot { Vec data[45][2304]; };
struct Mail { Vec merged[90][2048]; Slot slot[2]; unsigned step[45*8], ready[45*8], issued, seen; };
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

__global__ void __launch_bounds__(256,3) post_short(Mail* me, Mail* peer, int rank, int rows,
        int stride, const Vec* x, Vec* y){
    // Same four blocks per row as the 576-wide query exchange.
    int id=blockIdx.x, r=id/4, j=(id%4)*256+threadIdx.x;
    unsigned step=me->step[id]+1;
    peer->slot[step&1].data[r][j]=x[((1-rank)*rows+r)*stride+j];
    y[(2*r+rank)*1024+j]=x[(rank*rows+r)*stride+j];
    __threadfence_system();
    __syncthreads();
    if(!threadIdx.x){
        me->step[id]=step;
        ((volatile Mail*)peer)->ready[id]=step;
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[id]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    y[(2*r+1-rank)*1024+j]=me->slot[step&1].data[r][j];
}

extern "C" int compact(Mail* me,Mail* peer,int rank,int rows,int stride,const Vec* x,Vec* y,hipStream_t s){
    post_short<<<rows*4,256,0,s>>>(me,peer,rank,rows,stride,x,y);
    return hipGetLastError();
}

template<bool Q, int B> __global__ void __launch_bounds__(256,3) post(Mail* me, Mail* peer, int rank, int rows,
        const Vec* x,const Vec* m,const Vec* l,Vec* y,Vec* om,Vec* ol){
    int id=blockIdx.x, r=id/B, b=id%B, t=threadIdx.x;
    constexpr int N=Q?2304:2048;
    unsigned step=me->step[id]+1;
    int local=rank*rows+r, other=(1-rank)*rows+r;
    int lo=2*r+rank, hi=2*r+1-rank;
    Vec* buf=peer->slot[step&1].data[r];
    #pragma unroll
    for(int j=b*256+t;j<N;j+=256*B){
        buf[j]=x[(Q?other:hi)*N+j];
        y[(Q?lo:local)*N+j]=x[(Q?local:lo)*N+j];
    }
    if(!Q && b==0 && t<8){
        buf[2048+t]=m[hi*8+t];buf[2056+t]=l[hi*8+t];
        om[local*8+t]=m[lo*8+t];ol[local*8+t]=l[lo*8+t];
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        me->step[id]=step;
        ((volatile Mail*)peer)->ready[id]=step;
        if constexpr(Q && B==4){
            unsigned long long start=__builtin_amdgcn_s_memrealtime();
            while(((volatile Mail*)me)->ready[id]<step){
                unsigned long long now=__builtin_amdgcn_s_memrealtime();
                if(now>=start && now-start>200000000ull)__builtin_trap();
            }
        }
    }
    // At most 45*4 blocks, within the same residency bound as finish.
    if constexpr(Q && B==4){
        __syncthreads();
        const Vec* src=me->slot[step&1].data[r];
        #pragma unroll
        for(int j=b*256+t;j<N;j+=256*B)y[hi*N+j]=src[j];
    }
}
template<bool Q, int B> __global__ void readback(Mail* me,int rank,int rows,Vec* y,Vec* om,Vec* ol){
    int id=blockIdx.x, r=id/B, b=id%B, t=threadIdx.x;
    constexpr int N=Q?2304:2048;
    unsigned step=me->step[id];
    if(!t){
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[id]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    int dst=Q?2*r+1-rank:(1-rank)*rows+r;
    const Vec* buf=me->slot[step&1].data[r];
    #pragma unroll
    for(int j=b*256+t;j<N;j+=256*B)y[dst*N+j]=buf[j];
    if(!Q && b==0 && t<8){
        om[dst*8+t]=buf[2048+t];ol[dst*8+t]=buf[2056+t];
    }
}
extern "C" int exchange(Mail* me, Mail* peer,int rank, int rows, int blocks,
        const Vec* x,const Vec* m,const Vec* l,Vec* y,Vec* om,Vec* ol,hipStream_t s){
#define RUN(Q,B) {post<Q,B><<<rows*B,256,0,s>>>(me,peer,rank,rows,x,m,l,y,om,ol);if constexpr(!(Q && B==4))readback<Q,B><<<rows*B,256,0,s>>>(me,rank,rows,y,om,ol);}
#define CASE(B) if(blocks==B){if(m) RUN(false,B) else RUN(true,B)}
    CASE(2) else CASE(4) else CASE(8) else return -1;
    return hipGetLastError();
}

// Each rank writes its own half of both buffers in the preceding merge.
// The next ordered query exchange protects these rows until projection ends.
__global__ void merged_ready(Mail* me, Mail* peer) {
    if(threadIdx.x==0){
        unsigned step=++me->issued;
        __threadfence_system();
        ((volatile Mail*)peer)->seen=step;
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->seen<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
}
extern "C" int wait_merged(Mail* me,Mail* peer,hipStream_t stream){
    merged_ready<<<1,64,0,stream>>>(me,peer);
    return hipGetLastError();
}

// Both ranks finish reading this mailbox before the next ordered query exchange.
// Each producer has already written the other rank's V rows in _cache_merge.
template<int B>
__global__ void __launch_bounds__(256,3) finish(Mail* me,Mail* peer,int rank,int rows,
        const Vec* m,const Vec* l,Vec* y,Vec* om,Vec* ol){
    int id=blockIdx.x,r=id/B,b=id%B,t=threadIdx.x;
    unsigned step=me->step[id]+1;
    int local=rank*rows+r, dst=(1-rank)*rows+r;
    int lo=2*r+rank, hi=2*r+1-rank;
    Vec* buf=peer->slot[step&1].data[r];
    if(m && b==0 && t<8){
        buf[t]=m[hi*8+t];buf[8+t]=l[hi*8+t];
        om[local*8+t]=m[lo*8+t];ol[local*8+t]=l[lo*8+t];
    }
    __threadfence_system();
    __syncthreads();
    if(!t){
        me->step[id]=step;
        ((volatile Mail*)peer)->ready[id]=step;
        unsigned long long start=__builtin_amdgcn_s_memrealtime();
        while(((volatile Mail*)me)->ready[id]<step){
            unsigned long long now=__builtin_amdgcn_s_memrealtime();
            if(now>=start && now-start>200000000ull)__builtin_trap();
        }
    }
    __syncthreads();
    #pragma unroll
    for(int j=b*256+t;j<2048;j+=256*B)y[dst*2048+j]=me->merged[r][j];
    const Vec* inbox=me->slot[step&1].data[r];
    if(m && b==0 && t<8){
        om[dst*8+t]=inbox[t];ol[dst*8+t]=inbox[8+t];
    }
}
extern "C" int collect(Mail* me,Mail* peer,int rank,int rows,int blocks,
        const Vec* m,const Vec* l,Vec* y,Vec* om,Vec* ol,hipStream_t s){
#define DIRECT(B) if(blocks==B)finish<B><<<rows*B,256,0,s>>>(me,peer,rank,rows,m,l,y,om,ol)
    DIRECT(1);else DIRECT(2);else DIRECT(3);else DIRECT(4);else return -1;
    return hipGetLastError();
}
