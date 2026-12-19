// Synthetic probe: sync-per-step vs queue-ahead CUDA graph chain.
// Mimics draft s0 (69 small kernels) + s1 (34) + verify (40 larger kernels),
// token dependency carried in device memory, same stream ordering.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define CK(x) do{auto _e=(x); if(_e){printf("CUDA ERR %s %d\n",cudaGetErrorString(_e),__LINE__);exit(1);}}while(0)
__device__ int g_token; __device__ int g_pos; __device__ float g_sink;
__global__ void small(int iters, int seed){
    float x = seed + threadIdx.x;
    for(int i=0;i<iters;i++) x = x*1.000001f + 0.000001f;
    if(x==12345.678f) g_sink=x;
}
__global__ void write_tok(){ if(threadIdx.x==0) g_token = (g_token+1)&1023; }
__global__ void accept_k(){ if(threadIdx.x==0){ int nacc = g_token%3; g_pos += nacc+1; } }
static cudaGraphExec_t capture(cudaStream_t s, int nk, int iters, int grid, int tail){
    cudaGraph_t g; CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    for(int i=0;i<nk;i++) small<<<grid,128,0,s>>>(iters,i);
    if(tail==1) write_tok<<<1,32,0,s>>>();
    if(tail==2) accept_k<<<1,32,0,s>>>();
    CK(cudaStreamEndCapture(s,&g));
    cudaGraphExec_t e; CK(cudaGraphInstantiate(&e,g,nullptr,nullptr,0));
    cudaGraphDestroy(g); return e;
}
static double now_us(){ return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void host_work(int us){ double t0=now_us(); volatile double x=0; while(now_us()-t0<us){ x+=1.0; } (void)x; }
int main(int argc,char**argv){
    int rounds = argc>1?atoi(argv[1]):2000;
    cudaStream_t s; CK(cudaStreamCreate(&s));
    // calibrate: small kernel iters -> aim ~2.5us/kernel at grid 8
    auto gA = capture(s,69,3000,8,1);    // draft s0
    auto gB = capture(s,34,3000,8,1);    // draft s1
    auto gV = capture(s,40,60000,64,2);  // verify-like busy
    // merged graph: recapture kernels directly (graph launch not capturable)
    cudaGraph_t g; CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
    for(int i=0;i<69;i++) small<<<8,128,0,s>>>(3000,i); write_tok<<<1,32,0,s>>>();
    for(int i=0;i<34;i++) small<<<8,128,0,s>>>(3000,i); write_tok<<<1,32,0,s>>>();
    for(int i=0;i<40;i++) small<<<64,128,0,s>>>(60000,i); accept_k<<<1,32,0,s>>>();
    CK(cudaStreamEndCapture(s,&g)); cudaGraphExec_t gM;
    CK(cudaGraphInstantiate(&gM,g,nullptr,nullptr,0)); cudaGraphDestroy(g);
    int h_tok=0;
    auto bench=[&](const char*name, auto fn){
        fn(50); CK(cudaStreamSynchronize(s));
        double t0=now_us(); fn(rounds); CK(cudaStreamSynchronize(s));
        double dt=(now_us()-t0)/rounds;
        printf("%-28s %9.1f us/round\n",name,dt); return dt;
    };
    // draft-only segment (A+B), sync between steps + D2H token (current shape)
    bench("draft sync-per-step",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaStreamSynchronize(s));
        CK(cudaMemcpyFromSymbol(&h_tok,g_token,4));
        CK(cudaGraphLaunch(gB,s)); CK(cudaStreamSynchronize(s));
        CK(cudaMemcpyFromSymbol(&h_tok,g_token,4));}});
    bench("draft queue-ahead",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaGraphLaunch(gB,s));
        CK(cudaStreamSynchronize(s));}});
    bench("draft queue 8 rounds",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaGraphLaunch(gB,s));
        if(i%8==7) CK(cudaStreamSynchronize(s));}});
    // full round A+B+V
    bench("full sync-per-step",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaStreamSynchronize(s));
        CK(cudaGraphLaunch(gB,s)); CK(cudaStreamSynchronize(s));
        CK(cudaGraphLaunch(gV,s)); CK(cudaStreamSynchronize(s));}});
    bench("full sync+hostwork150x2",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaStreamSynchronize(s)); host_work(150);
        CK(cudaGraphLaunch(gB,s)); CK(cudaStreamSynchronize(s)); host_work(150);
        CK(cudaGraphLaunch(gV,s)); CK(cudaStreamSynchronize(s));}});
    bench("full queue-ahead",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaGraphLaunch(gB,s)); CK(cudaGraphLaunch(gV,s));
        CK(cudaStreamSynchronize(s));}});
    bench("full queue 8 rounds",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gA,s)); CK(cudaGraphLaunch(gB,s)); CK(cudaGraphLaunch(gV,s));
        if(i%8==7) CK(cudaStreamSynchronize(s));}});
    bench("full merged graph",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gM,s)); CK(cudaStreamSynchronize(s));}});
    bench("full merged queue 8",[&](int n){for(int i=0;i<n;i++){
        CK(cudaGraphLaunch(gM,s));
        if(i%8==7) CK(cudaStreamSynchronize(s));}});
    // no-graph reference: 103 raw launches + sync
    bench("draft raw launches sync",[&](int n){for(int i=0;i<n;i++){
        for(int k=0;k<69;k++) small<<<8,128,0,s>>>(3000,k);
        CK(cudaStreamSynchronize(s));
        for(int k=0;k<34;k++) small<<<8,128,0,s>>>(3000,k);
        CK(cudaStreamSynchronize(s));}});
    printf("h_tok=%d\n",h_tok);
    return 0;
}
