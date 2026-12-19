#!/usr/bin/env python3
def sub(path, old, new):
    s=open(path).read(); assert s.count(old)==1,(path,s.count(old),old[:70])
    open(path,"w").write(s.replace(old,new)); print("edited",old[:60].replace("\n"," "))
p="ggml/src/ggml-cuda/internal-ops.cu"
# kernel signature + retry entry decode
sub(p,"""static __global__ void tiered_cache_resolve(
        int32_t * list_ptr, int32_t * misses_ptr, int32_t * slot_of_cell_ptr,
        int32_t * cell_of_slot_ptr, int32_t * age_ptr, int32_t * clock_ptr,
        const int n, const int cache_rows, const int kv_size, const int ovf_rows, const int enc_rows) {""",
"""static __global__ void tiered_cache_resolve(
        int32_t * list_ptr, int32_t * misses_ptr, int32_t * slot_of_cell_ptr,
        int32_t * cell_of_slot_ptr, int32_t * age_ptr, int32_t * clock_ptr,
        const int n, const int cache_rows, const int kv_size, const int ovf_rows, const int enc_rows,
        const int retry = 0) {""")
sub(p,"""    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const int c = list[i];
        if (c < 0) {
            continue; // padding stays -1, flash attention reads the sentinel row
        }
        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            atomicAdd(&clock[8], 1);
            continue;
        }""",
"""    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        int c = list[i];
        if (retry) {
            // second pass over the entries the first pass left marked -(cell + 2)
            // when their attempts ran out racing a duplicate claim: the winners
            // have published by the kernel boundary, so these resolve or hit now
            if (c >= -1) {
                continue;
            }
            c = -c - 2;
        } else if (c < 0) {
            continue; // padding stays -1, flash attention reads the sentinel row
        }
        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            atomicAdd(&clock[8], 1);
            continue;
        }""")
sub(p,"""        if (!done) {
            list[i] = -1; // attempts exhausted: read the sentinel, count it
            atomicAdd(&clock[4], 1);
            atomicAdd(&clock[10], 1);""",
"""        if (!done) {
            if (retry) {
                list[i] = -1; // attempts exhausted again: read the sentinel, count it
                atomicAdd(&clock[4], 1);
            } else {
                list[i] = -(c + 2); // mark for the retry pass, not yet a sentinel read
            }
            atomicAdd(&clock[10], 1);""")
# host launch: second pass, same epoch
sub(p,"""    } else {
        ggml_cuda_kernel_launch(tiered_cache_resolve,
            ggml_cuda_kernel_launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream()),
            (int32_t *) dst->data, (int32_t *) dst->src[1]->data, (int32_t *) dst->src[2]->data,
            (int32_t *) dst->src[3]->data, (int32_t *) dst->src[4]->data, clock,
            n, cache_rows, kv_size, ovf_rows, enc_rows);
    }""",
"""    } else {
        ggml_cuda_kernel_launch(tiered_cache_resolve,
            ggml_cuda_kernel_launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream()),
            (int32_t *) dst->data, (int32_t *) dst->src[1]->data, (int32_t *) dst->src[2]->data,
            (int32_t *) dst->src[3]->data, (int32_t *) dst->src[4]->data, clock,
            n, cache_rows, kv_size, ovf_rows, enc_rows, 0);
        // retry pass for attempts-exhausted entries, same epoch: pins and overflow
        // rows of the first pass stay valid, miss/overflow counters keep counting
        ggml_cuda_kernel_launch(tiered_cache_resolve,
            ggml_cuda_kernel_launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream()),
            (int32_t *) dst->data, (int32_t *) dst->src[1]->data, (int32_t *) dst->src[2]->data,
            (int32_t *) dst->src[3]->data, (int32_t *) dst->src[4]->data, clock,
            n, cache_rows, kv_size, ovf_rows, enc_rows, 1);
    }""")
print("RETRY_OK")
