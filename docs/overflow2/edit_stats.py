#!/usr/bin/env python3
def sub(path, old, new):
    s=open(path).read(); assert s.count(old)==1,(path,s.count(old),old[:70])
    open(path,"w").write(s.replace(old,new)); print("edited",old[:60].replace("\n"," "))
p="ggml/src/ggml-cuda/internal-ops.cu"
sub(p,"""    // overflow entries read the zero sentinel, so warn on new overflow without needing a""",
"""    // diagnostic (LLAMA_KV_TIERED_RESOLVE_STATS=1): per grouped resolve, sync and
    // report epoch, list size, pinned slots, overflow rows used and counter deltas
    if (tiered_fill_env("LLAMA_KV_TIERED_RESOLVE_STATS") && dst->op_params[GGML_INTERNAL_OP_PARAMS + 2] == 0 && n > 10000) {
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        int32_t now[8] = {};
        CUDA_CHECK(cudaMemcpy(now, clock, sizeof(now), cudaMemcpyDeviceToHost));
        std::vector<int32_t> age(enc_rows);
        CUDA_CHECK(cudaMemcpy(age.data(), dst->src[4]->data, enc_rows*sizeof(int32_t), cudaMemcpyDeviceToHost));
        int64_t pinned_slots = 0, pinned_ovf = 0;
        for (int i = 0; i < cache_rows; ++i) { if (age[i] == now[0]) { pinned_slots++; } }
        for (int i = cache_rows; i < cache_rows + ovf_rows && i < enc_rows; ++i) { if (age[i] == now[0]) { pinned_ovf++; } }
        struct prev { int32_t hits = 0; int32_t misses = 0; int32_t overflow = 0; };
        static std::map<int32_t *, prev> by_clock;
        prev & pr = by_clock[clock];
        fprintf(stderr,"resolve_stats clock=%p epoch=%d n=%d cache_rows=%d ovf_rows=%d ovf_used=%d pinned_slots=%lld pinned_ovf=%lld hits_delta=%d misses_delta=%d overflow_delta=%d\\n",
                (void *) clock, now[0], n, cache_rows, ovf_rows, now[7],
                (long long) pinned_slots, (long long) pinned_ovf,
                now[2] - pr.hits, now[3] - pr.misses, now[4] - pr.overflow);
        pr.hits = now[2]; pr.misses = now[3]; pr.overflow = now[4];
    }

    // overflow entries read the zero sentinel, so warn on new overflow without needing a""")
sub(p,"#include <mutex>","#include <mutex>\n#include <vector>")
print("STATS_OK")
