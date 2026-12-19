#include "internal-ops.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"
#include "fattn-common.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops
#define CUDA_CACHE_MAX_SMEM (32*1024)

static_assert(CUDA_CACHE_FILL_STREAMS + 1 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const unsigned int m = __ballot_sync(0xffffffff, empty);
    if (m != 0) {
        return __shfl_sync(0xffffffff, s, __ffs(m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(0xffffffff, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(0xffffffff, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(0xffffffff, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

// one block, the list updates are serial
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, const cache_state st,
        const int il, const int n_ids, const int n_tokens) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;

    int32_t * map = st.map + (int64_t) il*st.n_expert;

    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        s_slot[e]      = map[e];
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // the CRF of the misses, the hits are left to the book kernel
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        if (s_slot[s_uniq[k]] < 0) {
            cache_use(st, il, il*st.n_expert + s_uniq[k]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }
        // the misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > 0 && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = 0; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i) + 1] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
    }

    if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_hit  = st.log[0];
    const int n_miss = st.log[1];

    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += st.log[2];
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay
// params: layer, n_slots, n_class
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == 4 && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[0];
    const int32_t       il  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, st, il, (int) ggml_nelements(ids), (int) ggml_nrows(ids));
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// identity dst rows and a second host/dst pair in the same launch (tiered KV stages K and V
// together): fills[k] is the host row for list entry k, -1 for padding. the list holds one
// group list per staging slice of slice_len entries: a live entry is staged at row
// k + k/slice_len + 1 (each slice starts with a sentinel row) and fills[k] is overwritten with
// its row within the slice, k % slice_len + 1. padding stays -1 and is not touched:
// flash attention reads row 0 for negative entries (the staging row 0 is a zero sentinel that
// is never written) and the q8->f16 row conversion skips negative entries. the list length is
// the group capacity (n_group selections), most of it padding, so touching padding rows here
// would write almost the whole staging buffer on every fill
// LANES threads copy one row, a warp covers 32/LANES rows. at LANES=32 a 544 B q8 row is two
// int4 loads per lane (the second only 2 lanes wide) and the warp load is one contiguous 512 B
// span, i.e. four 128 B sectors: coalescing is already exact, so what can still vary is how many
// independent host reads each warp keeps in flight. smaller LANES gives each lane more loads
// (all issued before the stores) and fewer, busier warps. LLAMA_KV_TIERED_FILL_LANES=8|16|32
// picks at launch for A/B; live_counter (timing only) counts non-padding entries
template <int LANES>
static __global__ void cache_fill_rows2(
        int32_t * fills_ptr, const char * host0_ptr, char * dst0_ptr,
        const char * host1_ptr, char * dst1_ptr, const int n, const int64_t row_size,
        const int slice_len, int * live_counter) {
    int32_t    * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char * GGML_CUDA_RESTRICT host0 = host0_ptr;
    char       * GGML_CUDA_RESTRICT dst0  = dst0_ptr;
    const char * GGML_CUDA_RESTRICT host1 = host1_ptr;
    char       * GGML_CUDA_RESTRICT dst1  = dst1_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int lane   = threadIdx.x % LANES;
    const int group  = (blockIdx.x*blockDim.x + threadIdx.x)/LANES;
    const int n_group = gridDim.x*blockDim.x/LANES;

    for (int k = group; k < n; k += n_group) {
        if (k % slice_len == 0) {
            // zero this slice's sentinel row: the slice layout follows the list length, which
            // changes with context size, so a sentinel row can hold a live row staged under a
            // previous layout instead of the zero from allocation time
            char * z0 = dst0 + (k + k/slice_len)*row_size;
            char * z1 = dst1 + (k + k/slice_len)*row_size;
            for (int64_t i = lane; i < row_size; i += LANES) {
                z0[i] = 0;
                z1[i] = 0;
            }
        }
        const int32_t src_row = fills[k];
        if (src_row < 0) {
            continue; // padding, see above: no copy, no zeroing, the entry stays -1
        }
        const int dst_row = k + k/slice_len + 1;
        if (lane == 0) {
            fills[k] = k % slice_len + 1;
            if (live_counter != nullptr) {
                atomicAdd(live_counter, 1);
            }
        }
        const char * s0 = host0 + src_row*row_size;
        char       * d0 = dst0  + dst_row*row_size;
        const char * s1 = host1 + src_row*row_size;
        char       * d1 = dst1  + dst_row*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s0 | (uintptr_t) d0 | (uintptr_t) s1 | (uintptr_t) d1) & 15) == 0) {
            const int4 * s04 = (const int4 *) s0;
            int4       * d04 = (int4 *) d0;
            const int4 * s14 = (const int4 *) s1;
            int4       * d14 = (int4 *) d1;
            n_vec = row_size/16;
            // issue every host read before any store: the reads are the long-latency part
            // (pinned host over PCIe), the stores drain into L2
            int4 a[8];
            int4 b[8];
            int  m = 0;
            for (int64_t i = lane; i < n_vec && m < 8; i += LANES, ++m) {
                a[m] = s04[i];
                b[m] = s14[i];
            }
            m = 0;
            for (int64_t i = lane; i < n_vec && m < 8; i += LANES, ++m) {
                d04[i] = a[m];
                d14[i] = b[m];
            }
            for (int64_t i = lane + 8*LANES; i < n_vec; i += LANES) {
                d04[i] = s04[i];
                d14[i] = s14[i];
            }
        }
        for (int64_t i = 16*n_vec + lane; i < row_size; i += LANES) {
            d0[i] = s0[i];
            d1[i] = s1[i];
        }
    }
}


// mode 3 (indexer split raw gather): one dst, q8_0 host rows dequantized straight to F32
// staging rows 1..n in list order (row 0 zero sentinel, padding entries zeroed), so the
// caller views the staging instead of a get_rows convert. 128 elems = 4 q8_0 blocks.
static __global__ void cache_fill_raw_f32(
        int32_t * fills_ptr, const char * host_ptr, float * dst_ptr, const int n) {
    int32_t    * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char * GGML_CUDA_RESTRICT host  = host_ptr;
    float      * GGML_CUDA_RESTRICT dst   = dst_ptr;
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();
    const int k = blockIdx.x;
    if (k > n) return;
    const int t = threadIdx.x; // 128 threads, one per element
    if (k == 0) { dst[t] = 0.0f; return; }
    const int32_t src_row = fills[k - 1];
    float * d = dst + (int64_t) k*128;
    if (src_row < 0) { d[t] = 0.0f; return; }
    if (t == 0) fills[k - 1] = k;
    const char * blk = host + (int64_t) src_row*136 + (t/32)*34;
    const float scale = __half2float(*(const half *) blk);
    d[t] = scale * (float) (int8_t) blk[2 + t%32];
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// no verdict cache: a cached positive goes stale if the address is reused for pageable
// memory, a cached negative rejects an address probed before registration. one driver
// query per supported() probe (tens per decode step) is the price of a current verdict
static bool tiered_host_ptr_ok(const char * host) {
    cudaPointerAttributes attr;
    const bool ok = cudaPointerGetAttributes(&attr, host) == cudaSuccess &&
              attr.type == cudaMemoryTypeHost && attr.devicePointer == host;
    if (!ok) {
        (void) cudaGetLastError();
    }
    return ok;
}

static bool ggml_cuda_internal_cache_fill_supported(const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    // identity mode: fills is the host row list itself, src[2] is a second dst tensor whose host
    // address follows the first in the params, further srcs are ordering deps only
    // miss mode (2): fills is the resolved row list, src[1] the (dst row, host row) miss
    // pairs of a cache resolve, src[2]/src[3] the K/V cache tensors, src[4] the clock
    const int32_t       mode  = op->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const bool          ident = mode != 0;
    if (mode == 2) {
        const ggml_tensor * misses = op->src[1];
        const ggml_tensor * k_stg  = op->src[2];
        const ggml_tensor * v_stg  = op->src[3];
        const ggml_tensor * clock  = op->src[4];
        if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) ||
                misses == nullptr || misses->type != GGML_TYPE_I32 || !ggml_is_contiguous(misses) ||
                misses->ne[0] != ggml_nelements(fills) || misses->ne[1] != 2 ||
                k_stg == nullptr || !ggml_is_contiguous(k_stg) ||
                v_stg == nullptr || !ggml_is_contiguous(v_stg) || v_stg->nb[dim] != k_stg->nb[dim] ||
                clock == nullptr || clock->type != GGML_TYPE_I32 || !ggml_is_contiguous(clock)) {
            return false;
        }
        const char * hosts[2] = { ggml_cuda_internal_cache_fill_host(op), nullptr };
        int64_t addr;
        memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(addr));
        hosts[1] = (const char *) (intptr_t) addr;
        for (const char * host : hosts) {
            if (host != nullptr && !tiered_host_ptr_ok(host)) {
                return false;
            }
        }
        return true;
    }

    if (mode == 3) {
        // the op tensor itself is the F32 staging [128, n + 1] (src[0] is its inplace
        // source), src[1] the host row list. this must precede the generic check below,
        // which expects src[0] to be the I32 fills list of the other modes and would
        // reject every mode 3 op (reserve graph included) leaving it without a backend
        const ggml_tensor * list = op->src[1];
        if (dim != 1 || list == nullptr || list->type != GGML_TYPE_I32 || !ggml_is_contiguous(list) ||
                op->type != GGML_TYPE_F32 || op->ne[0] != 128 || !ggml_is_contiguous(op) ||
                op->ne[1] != ggml_nelements(list) + 1) {
            return false;
        }
        const char * host = ggml_cuda_internal_cache_fill_host(op);
        return host == nullptr || tiered_host_ptr_ok(host);
    }
    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < (ident ? 1 : 2) ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }
    if (ident && (op->src[2] == nullptr || !ggml_is_contiguous(op->src[2]) || op->src[2]->nb[dim] != rows->nb[dim])) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * hosts[2] = { ggml_cuda_internal_cache_fill_host(op), nullptr };
    if (ident) {
        int64_t addr;
        memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(addr));
        hosts[1] = (const char *) (intptr_t) addr;
    }
    for (const char * host : hosts) {
        if (host != nullptr && !tiered_host_ptr_ok(host)) {
            return false;
        }
    }
    return true;
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
}


// tiered KV diagnostics, identity fills only:
//   LLAMA_KV_TIERED_FILL_MAIN=1  launch on the main stream, no side stream and no event join:
//                                separates the join/sync cost from the copy itself
//   LLAMA_KV_TIERED_FILL_FAKE=1  copy each staging row onto itself (device to device, same
//                                kernel and sync, no bus traffic): separates bus from launch/join
//   LLAMA_KV_TIERED_TIMING=1     event-time the fill kernels, print aggregate every 200 fills
static __global__ void tiered_cache_fill_misses(
        const int32_t * misses_ptr, const int32_t * clock_ptr,
        const char * host0_ptr, char * dst0_ptr, const char * host1_ptr, char * dst1_ptr,
        const int n, const int64_t row_size,
        char * dst2_ptr = nullptr, char * dst3_ptr = nullptr, const int cache_rows = 0);

static bool tiered_fill_env(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && atoi(v) != 0;
}

struct tiered_fill_timing {
    struct pending { cudaEvent_t start; cudaEvent_t end; int64_t bytes; int64_t rows; int64_t row_size; };
    std::deque<pending> queue;
    int64_t n_done = 0;
    int64_t bytes_done = 0;
    int64_t rows_done = 0;
    double  ms_done = 0;
    int64_t n_reported = 0;
    // device counter of live (non-padding) entries, incremented by the kernel: capacity bytes
    // overstate the bus traffic by the padding share, live rows give the real figure
    int *   live_counter = nullptr;
    int64_t live_read    = 0; // counter value already attributed to finished fills
    int64_t live_done    = 0;
    int64_t live_bytes   = 0;
    int64_t n_launched   = 0; // fills queued for timing, done lags behind under load
    bool    quiet        = false; // scatter queue: caller prints its own line
    // interval buckets by list capacity: decode lists are small, prompt lists are the full
    // selection, cumulative averages over both hide where the time goes
    struct bucket { int64_t n = 0; double ms = 0; int64_t live = 0; int64_t rows = 0; };
    bucket  b_small, b_large;       // since the last report
    int64_t small_max = 8192;
};

static void tiered_fill_timing_poll(tiered_fill_timing & t) {
    while (!t.queue.empty()) {
        auto & p = t.queue.front();
        if (cudaEventQuery(p.end) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, p.start, p.end));
        CUDA_CHECK(cudaEventDestroy(p.start));
        CUDA_CHECK(cudaEventDestroy(p.end));
        t.queue.pop_front();
        t.n_done++;
        t.bytes_done += p.bytes;
        t.rows_done += p.rows;
        t.ms_done += ms;
        tiered_fill_timing::bucket & b = p.rows <= t.small_max ? t.b_small : t.b_large;
        b.n++;
        b.ms += ms;
        b.rows += p.rows;
        if (t.live_counter != nullptr) {
            // the end event is complete, so this read does not wait on the fill; fills still
            // in flight on other streams may already have added to the counter, which only
            // shifts attribution between neighbouring fills, not the aggregate
            int live_now = 0;
            CUDA_CHECK(cudaMemcpy(&live_now, t.live_counter, sizeof(live_now), cudaMemcpyDeviceToHost));
            const int64_t live = (int64_t) live_now - t.live_read;
            t.live_read = live_now;
            t.live_done += live;
            t.live_bytes += 2*live*p.row_size; // K and V
            (p.rows <= t.small_max ? t.b_small : t.b_large).live += live;
        }
    }
    if (!t.quiet && t.n_done - t.n_reported >= 200) {
        t.n_reported = t.n_done;
        GGML_LOG_INFO("tiered fill timing: %lld fills done of %lld launched (queue %lld), "
                "%.0f live rows/fill of %.0f capacity, "
                "kernel %.2f ms total, %.1f us/fill, live %.1f MiB, %.2f GiB/s effective\n",
                (long long) t.n_done, (long long) t.n_launched, (long long) t.queue.size(),
                (double) t.live_done/t.n_done, (double) t.rows_done/t.n_done,
                t.ms_done, 1000.0*t.ms_done/t.n_done, t.live_bytes/1024.0/1024.0,
                t.ms_done > 0 ? t.live_bytes/1024.0/1024.0/1024.0/(t.ms_done/1000.0) : 0.0);
        for (int i = 0; i < 2; ++i) {
            const tiered_fill_timing::bucket & b = i == 0 ? t.b_small : t.b_large;
            if (b.n > 0) {
                GGML_LOG_INFO("tiered fill timing interval %s: %lld fills, %.1f us/fill, %.0f live rows/fill of %.0f capacity\n",
                        i == 0 ? "small(decode)" : "large(prompt)", (long long) b.n,
                        1000.0*b.ms/b.n, (double) b.live/b.n, (double) b.rows/b.n);
            }
        }
        t.b_small = {};
        t.b_large = {};
    }
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

    const int32_t mode = dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const int  n     = mode == 2 ? (int) ggml_nelements(dst) : (int) dst->ne[0];
    const bool ident = mode != 0;
    if (mode == 2) {
        int64_t addr_v;
        memcpy(&addr_v, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(addr_v));
        const int blocks = std::min((n + 7)/8, 1024);
        ggml_cuda_kernel_launch(tiered_cache_fill_misses,
            ggml_cuda_kernel_launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream()),
            (const int32_t *) dst->src[1]->data, (const int32_t *) dst->src[4]->data,
            host, (char *) dst->src[2]->data,
            (const char *) (intptr_t) addr_v, (char *) dst->src[3]->data,
            n, (int64_t) dst->src[2]->nb[dim],
            dst->src[5] != nullptr ? (char *) dst->src[5]->data : nullptr,
            dst->src[6] != nullptr ? (char *) dst->src[6]->data : nullptr,
            dst->op_params[GGML_INTERNAL_OP_PARAMS + 6]);
        return;
    }
    // identity fills (tiered KV) always run on the main stream: flash attention reads the
    // staging right after, so a side stream overlaps nothing and only adds an event join per
    // layer, and a side stream launch during CUDA graph capture is not captured at all
    if (mode == 3) {
        const int n_list = (int) ggml_nelements(dst->src[1]);
        ggml_cuda_kernel_launch(cache_fill_raw_f32,
            ggml_cuda_kernel_launch_params(dim3(n_list + 1), dim3(128), 0, ctx.stream()),
            (int32_t *) dst->src[1]->data, host, (float *) dst->data, n_list);
        return;
    }
    const bool main_stream = ident;

    cudaStream_t side = ctx.stream();
    if (!main_stream) {
        side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
        cache_stream_wait(as, side, ctx.stream());
        as.fills.push_back(dst);
    }

    // the result is the list, in place
    if (ident) {
        int64_t addr_v;
        memcpy(&addr_v, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(addr_v));
        const bool fake = tiered_fill_env("LLAMA_KV_TIERED_FILL_FAKE");
        const char * host0 = fake ? (const char *) rows->data       : host;
        const char * host1 = fake ? (const char *) dst->src[2]->data : (const char *) (intptr_t) addr_v;

        static tiered_fill_timing timing;
        const bool do_timing = tiered_fill_env("LLAMA_KV_TIERED_TIMING");
        if (do_timing && timing.live_counter == nullptr) {
            CUDA_CHECK(cudaMalloc(&timing.live_counter, sizeof(int)));
            CUDA_CHECK(cudaMemset(timing.live_counter, 0, sizeof(int)));
        }
        cudaEvent_t ev_start = nullptr, ev_end = nullptr;
        if (do_timing) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(side, &capture));
            if (capture == cudaStreamCaptureStatusNone) {
                CUDA_CHECK(cudaEventCreate(&ev_start));
                CUDA_CHECK(cudaEventCreate(&ev_end));
                CUDA_CHECK(cudaEventRecord(ev_start, side));
            }
        }

        const int blocks = std::min((n + 7)/8, 1024);
        const ggml_cuda_kernel_launch_params launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
        int * live_counter = do_timing ? timing.live_counter : nullptr;
        const int slice_len = dst->op_params[GGML_INTERNAL_OP_PARAMS + 6] > 0 ?
            dst->op_params[GGML_INTERNAL_OP_PARAMS + 6] : n;
        const char * env_lanes = getenv("LLAMA_KV_TIERED_FILL_LANES");
        const int lanes = env_lanes != nullptr ? atoi(env_lanes) : 32;
        if (lanes == 8) {
            ggml_cuda_kernel_launch(cache_fill_rows2<8>, launch_params,
                (int32_t *) dst->data, host0, (char *) rows->data,
                host1, (char *) dst->src[2]->data, n, (int64_t) rows->nb[dim], slice_len, live_counter);
        } else if (lanes == 16) {
            ggml_cuda_kernel_launch(cache_fill_rows2<16>, launch_params,
                (int32_t *) dst->data, host0, (char *) rows->data,
                host1, (char *) dst->src[2]->data, n, (int64_t) rows->nb[dim], slice_len, live_counter);
        } else {
            ggml_cuda_kernel_launch(cache_fill_rows2<32>, launch_params,
                (int32_t *) dst->data, host0, (char *) rows->data,
                host1, (char *) dst->src[2]->data, n, (int64_t) rows->nb[dim], slice_len, live_counter);
        }

        if (ev_start != nullptr) {
            CUDA_CHECK(cudaEventRecord(ev_end, side));
            tiered_fill_timing::pending p;
            p.start = ev_start;
            p.end   = ev_end;
            p.bytes = 2*(int64_t) n*rows->nb[dim];
            p.rows  = n;
            p.row_size = (int64_t) rows->nb[dim];
            timing.queue.push_back(p);
            timing.n_launched++;
            tiered_fill_timing_poll(timing);
        }
    } else {
        // mode 0 is the MoE expert cache, upstream of the tiered modes: keep its serial
        // fill at every n, so flag-off behaviour is the upstream kernel and launch shape.
        // the tiered modes above (1/2/3) have their own warp-per-row kernels
        const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
        ggml_cuda_kernel_launch(cache_fill, launch_params,
            (const int32_t *) dst->data, host, (char *) rows->data, n, (int64_t) rows->nb[dim]);
    }
}

// set-associative staging cache set of a cell: multiplicative hash, top bits pick the
// set (cell ids are allocated near-sequentially, low bits would cluster conflicts)
static __device__ __forceinline__ int tiered_sa_set(const int c, const int shift) {
    return (int) (((uint32_t) c*2654435761u) >> shift);
}

static __device__ __forceinline__ int tiered_sa_shift(const int cache_rows) {
    int shift = 32;
    for (int s = cache_rows/4; s > 1; s >>= 1) {
        shift--;
    }
    return shift;
}

// ggml_internal_cache_scatter: copy rows of a device tensor to rows of host memory, the inverse
// of the fill. tiered KV writes new cache rows this way: a set_rows into the host cache tensor
// would be assigned to the CPU backend (the CUDA backend does not support the host buffer type),
// splitting the graph and synchronizing at every sparse layer
// args: rows [row_elems, n] any type, idxs I64 [n]: the host row of each, params: host address
// the result is rows, in place, so a node that must follow the writes can depend on it
// src1/host1 are the optional second pair (tiered KV writes K and V in one launch)
static __global__ void cache_scatter_rows(
        const char * src_ptr, const int64_t * idxs_ptr, char * host_ptr,
        const char * src1_ptr, char * host1_ptr,
        const int n, const int64_t row_size, const int64_t src_stride, const int64_t src1_stride,
        const int32_t * slot_of_cell_ptr = nullptr, const int32_t * clock_ptr = nullptr,
        char * cache0_ptr = nullptr, char * cache1_ptr = nullptr, const int cache_rows = 0,
        const int enc_rows = 0) {
    const char    * GGML_CUDA_RESTRICT src   = src_ptr;
    const char    * GGML_CUDA_RESTRICT src1  = src1_ptr;
    const int64_t * GGML_CUDA_RESTRICT idxs  = idxs_ptr;
    char          * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT host1 = host1_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int lane   = threadIdx.x % 32;
    const int warp   = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    const int n_warp = gridDim.x*blockDim.x/32;

    for (int k = warp; k < n; k += n_warp) {
        const char * s  = src  + k*src_stride;
        char       * d  = host + idxs[k]*row_size;
        const char * s1 = src1  != nullptr ? src1  + k*src1_stride : nullptr;
        char       * d1 = host1 != nullptr ? host1 + idxs[k]*row_size : nullptr;

        // a staged cell keeps its slot: write the new row there too, so the cache never
        // serves the overwritten content. the slot decode matches the resolve encoding
        char * c0 = nullptr;
        char * c1 = nullptr;
        if (slot_of_cell_ptr != nullptr && lane == 0) {
            const int gen = clock_ptr[5];
            int slot = -1;
            const int v = slot_of_cell_ptr[idxs[k]];
            if (v > 0 && (v - 1)/(enc_rows + 1) == gen) {
                const int s = (v - 1) % (enc_rows + 1);
                if (s < cache_rows) {
                    slot = s;
                }
            }
            if (slot >= 0) {
                c0 = cache0_ptr != nullptr ? cache0_ptr + (slot + 1)*row_size : nullptr;
                c1 = cache1_ptr != nullptr ? cache1_ptr + (slot + 1)*row_size : nullptr;
            }
        }
        c0 = (char *) (intptr_t) __shfl_sync(0xffffffff, (int64_t) (intptr_t) c0, 0);
        c1 = (char *) (intptr_t) __shfl_sync(0xffffffff, (int64_t) (intptr_t) c1, 0);

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) s1 | (uintptr_t) d1) & 15) == 0) {
            const int4 * s4  = (const int4 *) s;
            int4       * d4  = (int4 *) d;
            const int4 * s14 = (const int4 *) s1;
            int4       * d14 = (int4 *) d1;
            n_vec = row_size/16;
            int4       * c04 = (int4 *) c0;
            int4       * c14 = (int4 *) c1;
            const int4 * cs4 = (const int4 *) (s1 != nullptr ? s1 : s);
            for (int64_t i = lane; i < n_vec; i += 32) {
                d4[i] = s4[i];
                if (d14 != nullptr) {
                    d14[i] = s14[i];
                }
                if (c04 != nullptr) {
                    c04[i] = s4[i];
                }
                if (c14 != nullptr) {
                    c14[i] = cs4[i];
                }
            }
        }
        for (int64_t i = 16*n_vec + lane; i < row_size; i += 32) {
            d[i] = s[i];
            if (d1 != nullptr) {
                d1[i] = s1[i];
            }
            if (c0 != nullptr) {
                c0[i] = s[i];
            }
            if (c1 != nullptr) {
                c1[i] = s1 != nullptr ? s1[i] : s[i];
            }
        }
    }
}

// quantizing scatter for the indexer split raw write: F32 rows of 128, quantized to
// q8_0 host rows in the same launch, replacing a ggml_cpy quantize + scatter pair.
// the math is quantize_f32_q8_0_block from cpy-utils.cuh, one warp per row and one
// lane per element of a 32-wide block: amax over the block, d = amax/127 stored as
// half, qs = roundf(x/d). warp max is exact, so the bytes match the cpy path
static __global__ void cache_scatter_quant_q8_0(
        const float * src_ptr, const int64_t * idxs_ptr, char * host_ptr,
        const int n, const int64_t src_stride) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int lane   = threadIdx.x % 32;
    const int warp   = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    const int n_warp = gridDim.x*blockDim.x/32;

    for (int k = warp; k < n; k += n_warp) {
        const float * s = (const float *) ((const char *) src_ptr + k*src_stride);
        block_q8_0  * d = (block_q8_0 *) (host_ptr + idxs_ptr[k]*(int64_t) (4*sizeof(block_q8_0)));

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float v = s[b*QK8_0 + lane];
            float amax = fabsf(v);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
            }
            const float dd = amax / ((1 << 7) - 1);
            const float id = dd ? 1.0f/dd : 0.0f;
            if (lane == 0) {
                d[b].d = dd;
            }
            d[b].qs[lane] = (int8_t) roundf(v*id);
        }
    }
}

static bool ggml_cuda_internal_cache_scatter_supported(const ggml_tensor * op) {
    const ggml_tensor * rows = op->src[0];
    const ggml_tensor * idxs = op->src[1];
    const bool          pair = op->op_params[GGML_INTERNAL_OP_PARAMS + 4] != 0;
    const ggml_tensor * rows1 = pair ? op->src[2] : nullptr;
    const int32_t       cache_rows = op->op_params[GGML_INTERNAL_OP_PARAMS + 5];
    const bool          quant = op->op_params[GGML_INTERNAL_OP_PARAMS + 6] != 0;
    if (quant && (pair || cache_rows > 0 || rows == nullptr || rows->type != GGML_TYPE_F32 || rows->ne[0] != 128)) {
        return false;
    }
    if (cache_rows > 0) {
        const int base = pair ? 3 : 2;
        const ggml_tensor * slot_of_cell = op->src[base + 1];
        const ggml_tensor * clock        = op->src[base + 2];
        if (slot_of_cell == nullptr || slot_of_cell->type != GGML_TYPE_I32 || !ggml_is_contiguous(slot_of_cell) ||
                clock == nullptr || clock->type != GGML_TYPE_I32 || !ggml_is_contiguous(clock)) {
            return false;
        }
    }

    if (rows == nullptr || idxs == nullptr || idxs->type != GGML_TYPE_I64 || !ggml_is_contiguous(idxs) ||
            rows->ne[1] != idxs->ne[0] ||
            (pair && (rows1 == nullptr || rows1->ne[0] != rows->ne[0] || rows1->ne[1] != rows->ne[1]))) {
        return false;
    }
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    if (host == nullptr) {
        return true;
    }
    if (!tiered_host_ptr_ok(host)) {
        return false;
    }
    if (pair) {
        int64_t addr;
        memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(addr));
        const char * host1 = (const char *) (intptr_t) addr;
        if (host1 != nullptr && !tiered_host_ptr_ok(host1)) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_internal_cache_scatter(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * rows = dst->src[0];
    const ggml_tensor * idxs = dst->src[1];
    char * host = const_cast<char *>(ggml_cuda_internal_cache_fill_host(dst));
    GGML_ASSERT(host != nullptr);

    // on the main stream: the fill that reads these rows back waits for the main stream, and the
    // rows are few (one per new token), so there is nothing to overlap
    const int n = (int) rows->ne[1];
    const int blocks = std::min((n + 7)/8, 1024);
    const ggml_cuda_kernel_launch_params launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());

    // LLAMA_KV_TIERED_TIMING also event-times the scatter: it writes pinned host on the main
    // stream, so if it stalls, every sparse layer pays it in series
    static tiered_fill_timing timing = [] { tiered_fill_timing t; t.quiet = true; t.small_max = 8; return t; }();
    const bool do_timing = tiered_fill_env("LLAMA_KV_TIERED_TIMING");
    cudaEvent_t ev_start = nullptr, ev_end = nullptr;
    if (do_timing) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            CUDA_CHECK(cudaEventCreate(&ev_start));
            CUDA_CHECK(cudaEventCreate(&ev_end));
            CUDA_CHECK(cudaEventRecord(ev_start, ctx.stream()));
        }
    }

    const bool pair = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4] != 0;
    const ggml_tensor * rows1 = pair ? dst->src[2] : nullptr;
    char * host1 = nullptr;
    if (pair) {
        int64_t addr;
        memcpy(&addr, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(addr));
        host1 = (char *) (intptr_t) addr;
    }
    // diagnostic: LLAMA_KV_TIERED_SKIP_SCATTER=1 drops the host writes (stale KV, wrong output)
    // to price the scatter path in the decode increment
    if (!tiered_fill_env("LLAMA_KV_TIERED_SKIP_SCATTER")) {
        const int32_t cache_rows = dst->op_params[GGML_INTERNAL_OP_PARAMS + 5];
        const int base = pair ? 3 : 2;
        const int32_t * slot_of_cell = nullptr;
        const int32_t * clock        = nullptr;
        char * cache0 = nullptr;
        char * cache1 = nullptr;
        if (cache_rows > 0) {
            slot_of_cell = (const int32_t *) dst->src[base + 1]->data;
            clock        = (const int32_t *) dst->src[base + 2]->data;
            // src writes the first cache tensor given, the second pair (or the same src
            // for a single V scatter) the second: build_tiered_scatter passes nulls so
            // that cache0 always pairs with src and cache1 with src1-or-src
            cache0 = dst->src[base + 3] != nullptr ? (char *) dst->src[base + 3]->data : nullptr;
            cache1 = dst->src[base + 4] != nullptr ? (char *) dst->src[base + 4]->data : nullptr;
            if (!pair && cache0 == nullptr) {
                cache0 = cache1;
                cache1 = nullptr;
            }
        }
        if (dst->op_params[GGML_INTERNAL_OP_PARAMS + 6] != 0) {
            ggml_cuda_kernel_launch(cache_scatter_quant_q8_0, launch_params,
                (const float *) rows->data, (const int64_t *) idxs->data, host, n, (int64_t) rows->nb[1]);
        } else {
        ggml_cuda_kernel_launch(cache_scatter_rows, launch_params,
            (const char *) rows->data, (const int64_t *) idxs->data, host,
            rows1 ? (const char *) rows1->data : nullptr, host1, n,
            (int64_t) ggml_row_size(rows->type, rows->ne[0]), (int64_t) rows->nb[1],
            rows1 ? (int64_t) rows1->nb[1] : 0,
            slot_of_cell, clock, cache0, cache1, cache_rows,
            dst->op_params[GGML_INTERNAL_OP_PARAMS + 7]);
        }
    }

    if (ev_start != nullptr) {
        CUDA_CHECK(cudaEventRecord(ev_end, ctx.stream()));
        tiered_fill_timing::pending p;
        p.start = ev_start;
        p.end   = ev_end;
        p.bytes = (int64_t) n*ggml_row_size(rows->type, rows->ne[0]);
        p.rows  = n;
        p.row_size = 0; // live counter is fill-only, keep live_bytes at zero here
        timing.queue.push_back(p);
        const int64_t before = timing.n_done;
        tiered_fill_timing_poll(timing);
        if (timing.n_done/200 != before/200) {
            GGML_LOG_INFO("tiered scatter timing: %lld scatters, %.1f rows/scatter, kernel %.2f ms total, %.1f us/scatter\n",
                    (long long) timing.n_done, (double) timing.rows_done/timing.n_done,
                    timing.ms_done, 1000.0*timing.ms_done/timing.n_done);
            for (int i = 0; i < 2; ++i) {
                const tiered_fill_timing::bucket & b = i == 0 ? timing.b_small : timing.b_large;
                if (b.n > 0) {
                    GGML_LOG_INFO("tiered scatter timing interval %s: %lld scatters, %.1f us/scatter, %.1f rows/scatter\n",
                            i == 0 ? "small(decode)" : "large(prompt)", (long long) b.n,
                            1000.0*b.ms/b.n, (double) b.rows/b.n);
                }
            }
            timing.b_small = {};
            timing.b_large = {};
        }
    }
}

// tiered KV staging cache: one cache per sparse layer on the device. row 0 of the cache
// tensors is the zero sentinel, rows 1..cache_rows are the slots, rows after that are
// overflow staging for one chunk. slot_of_cell[cell] and cell_of_slot[slot] hold
// gen*(rows + 1) + index + 1, 0 for none: bumping the generation in the clock tensor
// invalidates the whole cache without clearing the tables. age[slot] is the epoch of the
// last resolve that used the slot, INT_MAX while an evictor claims it: a chunk pins the
// slots it resolves (age == epoch), so nothing it reads can be evicted under it, and the
// distinct cells past the slots go to overflow rows instead of corrupting a pinned slot
// clock: epoch, miss count of this resolve, hits, misses, overflow past the overflow rows,
//        generation, victim cursor, overflow count of this resolve
#define TIERED_CACHE_CLAIMED INT32_MAX

// slot_of_cell holds gen*(enc_rows + 1) + index + 1, index in [0, cache_rows) for a
// cache slot and [cache_rows, enc_rows) for an overflow row of some resolve
static __device__ __forceinline__ int tiered_cache_decode_slot(const int v, const int gen, const int enc_rows) {
    if (v <= 0 || (v - 1)/(enc_rows + 1) != gen) {
        return -1;
    }
    const int s = (v - 1) % (enc_rows + 1);
    return s < enc_rows ? s : -1;
}

static __device__ __forceinline__ int tiered_cache_decode_cell(const int v, const int gen, const int kv_size) {
    if (v <= 0 || (v - 1)/(kv_size + 1) != gen) {
        return -1;
    }
    const int c = (v - 1) % (kv_size + 1);
    return c < kv_size ? c : -1;
}

static __global__ void tiered_cache_epoch(int32_t * clock) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        clock[0]++; // epoch
        clock[1] = 0;
        clock[7] = 0;
    }
}

// one thread per list entry. hits pin their slot, misses claim a slot by sampled LRU
// (the oldest age of 32 candidates from the cursor) or take an overflow row. duplicate
// entries of one cell race on slot_of_cell: the winner fills, the losers hit its slot
static __global__ void tiered_cache_resolve(
        int32_t * list_ptr, int32_t * misses_ptr, int32_t * slot_of_cell_ptr,
        int32_t * cell_of_slot_ptr, int32_t * age_ptr, int32_t * clock_ptr,
        const int n, const int cache_rows, const int kv_size, const int ovf_rows, const int enc_rows,
        const int retry = 0) {
    int32_t * GGML_CUDA_RESTRICT list         = list_ptr;
    int32_t * GGML_CUDA_RESTRICT misses       = misses_ptr;
    int32_t * GGML_CUDA_RESTRICT slot_of_cell = slot_of_cell_ptr;
    int32_t * GGML_CUDA_RESTRICT cell_of_slot = cell_of_slot_ptr;
    int32_t * GGML_CUDA_RESTRICT age          = age_ptr;
    int32_t * GGML_CUDA_RESTRICT clock        = clock_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int epoch = clock[0];
    const int gen   = clock[5];

    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        int c = list[i];
        if (retry) {
            // second pass over the entries the first pass left marked -(cell + 2)
            // when their attempts ran out racing a duplicate claim: the winners
            // have published by the kernel boundary, so these resolve or hit now.
            // without it those entries read the zero sentinel at a race-dependent
            // set of positions, which is what made prefill nondeterministic even
            // when the chunk distinct count fit the staging capacity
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
            continue;
        }

        // overflow claim marker in slot_of_cell: one duplicate entry claims the cell
        // before taking an overflow row, the others wait and then hit its row. without
        // it every concurrent duplicate takes and fills its own overflow row
        const int claimed = gen*(enc_rows + 1) + enc_rows + 1;
        bool done = false;
        for (int attempt = 0; attempt < 128 && !done; ++attempt) {
            const int v = atomicAdd(&slot_of_cell[c], 0);
            if (v == claimed) {
                continue; // a duplicate is claiming an overflow row for this cell
            }
            const int s = tiered_cache_decode_slot(v, gen, enc_rows);
            if (s >= cache_rows && s < cache_rows + ovf_rows) {
                // overflow row of this resolve: duplicate entries hit the copy the
                // winner filled instead of each filling their own. a row from an
                // earlier resolve (age != epoch) or reused for another cell is stale
                if (atomicAdd(&age[s], 0) == epoch &&
                        tiered_cache_decode_cell(atomicAdd(&cell_of_slot[s], 0), gen, kv_size) == c) {
                    list[i] = s + 1;
                    atomicAdd(&clock[2], 1);
                    done = true;
                }
                // stale or mid-claim: fall through to the miss path below, which
                // republishes slot_of_cell for this cell
            } else if (s >= 0 && s < cache_rows) {
                const int a = atomicAdd(&age[s], 0);
                if (a == TIERED_CACHE_CLAIMED) {
                    continue; // an evictor is mid-flight on this slot, look again
                }
                if (a == epoch) {
                    if (tiered_cache_decode_cell(atomicAdd(&cell_of_slot[s], 0), gen, kv_size) == c) {
                        list[i] = s + 1;
                        atomicAdd(&clock[2], 1);
                        done = true;
                    }
                    continue;
                }
                if (atomicCAS(&age[s], a, epoch) == a) {
                    if (tiered_cache_decode_cell(atomicAdd(&cell_of_slot[s], 0), gen, kv_size) == c) {
                        list[i] = s + 1;
                        atomicAdd(&clock[2], 1);
                        done = true;
                    }
                    // else the mapping moved under the stale read: the slot stays pinned
                    // for this chunk, which only costs one slot, and the lookup retries
                    continue;
                }
                continue;
            }

            // miss: claim the oldest of 32 sampled unpinned slots
            const int start = atomicAdd(&clock[6], 1);
            int best      = -1;
            int best_age  = epoch;
            for (int j = 0; j < 32; ++j) {
                const int cand = (start + j) % cache_rows;
                const int a    = age[cand];
                if (a < best_age) {
                    best_age = a;
                    best     = cand;
                }
            }
            if (best < 0) {
                // every sampled slot is pinned by this chunk: stage in the overflow
                // rows past the slots, copied like a miss but not kept in the cache.
                // claim the cell first so duplicates hit this copy; age/cell_of_slot
                // mark the row valid for this epoch only
                if (atomicCAS(&slot_of_cell[c], v, claimed) != v) {
                    continue; // a duplicate won the cell, hit theirs on the next attempt
                }
                const int oi = atomicAdd(&clock[7], 1);
                if (oi < ovf_rows) {
                    const int s = cache_rows + oi;
                    cell_of_slot[s] = gen*(kv_size + 1) + c + 1;
                    atomicExch(&age[s], epoch);
                    __threadfence();
                    atomicExch(&slot_of_cell[c], gen*(enc_rows + 1) + s + 1);
                    const int mi = atomicAdd(&clock[1], 1);
                    misses[mi]     = s + 1;
                    misses[n + mi] = c;
                    list[i] = s + 1;
                } else {
                    atomicExch(&slot_of_cell[c], v); // restore, duplicates retry and count too
                    list[i] = -1; // past the overflow rows too: read the sentinel, count it
                    atomicAdd(&clock[4], 1);
                }
                atomicAdd(&clock[3], 1);
                done = true;
                break;
            }
            if (atomicCAS(&age[best], best_age, TIERED_CACHE_CLAIMED) != best_age) {
                continue;
            }
            const int old = tiered_cache_decode_cell(cell_of_slot[best], gen, kv_size);
            if (old >= 0) {
                atomicCAS(&slot_of_cell[old], gen*(enc_rows + 1) + best + 1, 0);
            }
            cell_of_slot[best] = gen*(kv_size + 1) + c + 1;
            __threadfence();
            if (atomicCAS(&slot_of_cell[c], v, gen*(enc_rows + 1) + best + 1) != v) {
                // a duplicate entry won the cell: release the slot and hit theirs
                cell_of_slot[best] = 0;
                __threadfence();
                atomicExch(&age[best], 0);
                continue;
            }
            atomicExch(&age[best], epoch);
            const int mi = atomicAdd(&clock[1], 1);
            misses[mi]     = best + 1;
            misses[n + mi] = c;
            list[i] = best + 1;
            atomicAdd(&clock[3], 1);
            done = true;
        }
        if (!done) {
            if (retry) {
                list[i] = -1; // attempts exhausted again: read the sentinel, count it
                atomicAdd(&clock[4], 1);
            } else {
                list[i] = -(c + 2); // mark for the retry pass, not yet a sentinel read
            }
            atomicAdd(&clock[3], 1);
        }
    }
}

// set-associative resolve: cache_rows/4 sets of 4 ways, the set from a multiplicative
// hash of the cell (cell ids are allocated near-sequentially, so low bits would cluster
// conflicts; the Knuth multiplier spreads them and the top bits pick the set). no
// slot_of_cell lookup: cell_of_slot is the tag array (gen encoded as in the row
// resolve), age pins a way for the chunk (age == epoch) or marks a claim in flight.
// a miss claims the oldest unpinned way of its set, eviction is implicit in the tag
// overwrite. duplicate entries of one cell can claim two ways and both fill: correct,
// the next resolve hits the first matching way. a claim also keeps slot_of_cell in
// sync, so the sampled-LRU resolve (grouped prefill lists) and the scatter find
// SA-placed rows and switching resolve per list shape needs no invalidation
static __global__ void tiered_cache_resolve_sa(
        int32_t * list_ptr, int32_t * misses_ptr, int32_t * slot_of_cell_ptr,
        int32_t * tags_ptr, int32_t * age_ptr, int32_t * clock_ptr,
        const int n, const int cache_rows, const int kv_size, const int ovf_rows, const int enc_rows) {
    int32_t * GGML_CUDA_RESTRICT list         = list_ptr;
    int32_t * GGML_CUDA_RESTRICT misses       = misses_ptr;
    int32_t * GGML_CUDA_RESTRICT slot_of_cell = slot_of_cell_ptr;
    int32_t * GGML_CUDA_RESTRICT tags         = tags_ptr;
    int32_t * GGML_CUDA_RESTRICT age          = age_ptr;
    int32_t * GGML_CUDA_RESTRICT clock        = clock_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int epoch = clock[0];
    const int gen   = clock[5];
    const int shift = tiered_sa_shift(cache_rows);

    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        const int c = list[i];
        if (c < 0) {
            continue;
        }
        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            continue;
        }
        const int want = gen*(kv_size + 1) + c + 1;
        const int base = tiered_sa_set(c, shift)*4;

        bool done = false;
        for (int attempt = 0; attempt < 128 && !done; ++attempt) {
            const int4 tg = __ldcg((const int4 *) &tags[base]);
            const int  tw[4] = { tg.x, tg.y, tg.z, tg.w };
            int hit = -1;
            for (int w = 0; w < 4; ++w) {
                if (tw[w] == want) {
                    hit = w;
                    break;
                }
            }
            if (hit >= 0) {
                const int s = base + hit;
                const int a = atomicAdd(&age[s], 0);
                if (a == TIERED_CACHE_CLAIMED) {
                    continue; // a claim on this way is mid-flight, look again
                }
                if (a != epoch && atomicCAS(&age[s], a, epoch) != a) {
                    continue;
                }
                // pinned: no evictor can claim the way now, but the tag read may predate
                // an eviction that finished before the pin, so recheck it
                if (atomicAdd(&tags[s], 0) == want) {
                    list[i] = s + 1;
                    atomicAdd(&clock[2], 1);
                    done = true;
                }
                continue;
            }

            // miss: claim the oldest unpinned way of the set
            const int4 ag = __ldcg((const int4 *) &age[base]);
            const int  aw[4] = { ag.x, ag.y, ag.z, ag.w };
            int best = -1;
            int best_age = epoch;
            for (int w = 0; w < 4; ++w) {
                if (aw[w] < best_age) {
                    best_age = aw[w];
                    best = w;
                }
            }
            if (best < 0) {
                break; // all 4 ways pinned by this chunk: overflow below
            }
            const int s = base + best;
            if (atomicCAS(&age[s], best_age, TIERED_CACHE_CLAIMED) != best_age) {
                continue;
            }
            // a duplicate may have claimed another way while we raced: prefer the
            // lower way so at most the duplicates already past this check also fill
            const int4 tg2 = __ldcg((const int4 *) &tags[base]);
            const int  tw2[4] = { tg2.x, tg2.y, tg2.z, tg2.w };
            int dup = -1;
            for (int w = 0; w < best; ++w) {
                if (tw2[w] == want) {
                    dup = w;
                    break;
                }
            }
            if (dup >= 0) {
                atomicExch(&age[s], 0);
                const int ds = base + dup;
                const int a = atomicAdd(&age[ds], 0);
                if (a != TIERED_CACHE_CLAIMED && (a == epoch || atomicCAS(&age[ds], a, epoch) == a) &&
                        atomicAdd(&tags[ds], 0) == want) {
                    list[i] = ds + 1;
                    atomicAdd(&clock[2], 1);
                    done = true;
                }
                continue;
            }
            const int old = tiered_cache_decode_cell(tw[best], gen, kv_size);
            if (old >= 0) {
                atomicCAS(&slot_of_cell[old], gen*(enc_rows + 1) + s + 1, 0);
            }
            tags[s] = want;
            __threadfence();
            atomicExch(&slot_of_cell[c], gen*(enc_rows + 1) + s + 1);
            atomicExch(&age[s], epoch);
            const int mi = atomicAdd(&clock[1], 1);
            misses[mi]     = s + 1;
            misses[n + mi] = c;
            list[i] = s + 1;
            atomicAdd(&clock[3], 1);
            done = true;
        }
        if (!done) {
            const int oi = atomicAdd(&clock[7], 1);
            if (oi < ovf_rows) {
                const int s    = cache_rows + oi;
                tags[s] = gen*(kv_size + 1) + c + 1;
                atomicExch(&age[s], epoch);
                const int mi   = atomicAdd(&clock[1], 1);
                misses[mi]     = s + 1;
                misses[n + mi] = c;
                list[i] = s + 1;
            } else {
                list[i] = -1;
                atomicAdd(&clock[4], 1);
            }
            atomicAdd(&clock[3], 1);
        }
    }
}

static bool ggml_cuda_internal_cache_resolve_supported(const ggml_tensor * op) {
    const ggml_tensor * misses       = op->src[1];
    const ggml_tensor * slot_of_cell = op->src[2];
    const ggml_tensor * cell_of_slot = op->src[3];
    const ggml_tensor * age          = op->src[4];
    const ggml_tensor * clock        = op->src[5];
    const int32_t cache_rows = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int32_t kv_size    = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int32_t sa         = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int32_t ovf_rows   = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int32_t enc_rows   = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    const int32_t sa_sets    = cache_rows/4;

    return op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        (sa == 0 || (cache_rows % 4 == 0 && sa_sets > 0 && (sa_sets & (sa_sets - 1)) == 0)) &&
        misses != nullptr && misses->type == GGML_TYPE_I32 && ggml_is_contiguous(misses) &&
        misses->ne[0] == ggml_nelements(op) && misses->ne[1] == 2 &&
        slot_of_cell != nullptr && slot_of_cell->type == GGML_TYPE_I32 && ggml_is_contiguous(slot_of_cell) &&
        slot_of_cell->ne[0] == kv_size &&
        cell_of_slot != nullptr && cell_of_slot->type == GGML_TYPE_I32 && ggml_is_contiguous(cell_of_slot) &&
        cell_of_slot->ne[0] == enc_rows &&
        age != nullptr && age->type == GGML_TYPE_I32 && ggml_is_contiguous(age) && age->ne[0] == enc_rows &&
        clock != nullptr && clock->type == GGML_TYPE_I32 && ggml_is_contiguous(clock) && clock->ne[0] >= 8 &&
        cache_rows > 0 && kv_size > 0 && ovf_rows > 0 && enc_rows >= cache_rows + ovf_rows;
}

static void ggml_cuda_internal_cache_resolve(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int n          = (int) ggml_nelements(dst);
    const int cache_rows = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int kv_size    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int ovf_rows   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    const int enc_rows   = dst->op_params[GGML_INTERNAL_OP_PARAMS + 4];
    int32_t * clock      = (int32_t *) dst->src[5]->data;

    ggml_cuda_kernel_launch(tiered_cache_epoch,
        ggml_cuda_kernel_launch_params(dim3(1), dim3(1), 0, ctx.stream()), clock);

    const int blocks = std::min((n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE, 1024);
    if (dst->op_params[GGML_INTERNAL_OP_PARAMS + 2] != 0) {
        ggml_cuda_kernel_launch(tiered_cache_resolve_sa,
            ggml_cuda_kernel_launch_params(dim3(blocks), dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream()),
            (int32_t *) dst->data, (int32_t *) dst->src[1]->data, (int32_t *) dst->src[2]->data,
            (int32_t *) dst->src[3]->data, (int32_t *) dst->src[4]->data, clock,
            n, cache_rows, kv_size, ovf_rows, enc_rows);
    } else {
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
    }

    // overflow entries read the zero sentinel, so warn on new overflow without needing a
    // diagnostics env. the counter read synchronizes: every 200 resolves, never in capture
    // (the cumulative count is reported at the next uncaptured check)
    {
        const bool want_stats = tiered_fill_env("LLAMA_KV_TIERED_CACHE_STATS") || tiered_fill_env("LLAMA_KV_TIERED_TIMING");
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            struct stats { int64_t launches = 0; int32_t hits = 0; int32_t misses = 0; int32_t overflow = 0; };
            static std::map<int32_t *, stats> by_clock;
            static std::mutex by_clock_mutex;
            const std::lock_guard<std::mutex> lock(by_clock_mutex);
            stats & st = by_clock[clock];
            // with stats on, report often so a benchmark can attribute overflow to a
            // request; the counter read synchronizes, so keep 200 for the warn-only path
            if (++st.launches % (want_stats ? 20 : 200) == 0) {
                int32_t now[8] = {};
                CUDA_CHECK(cudaMemcpy(now, clock, sizeof(now), cudaMemcpyDeviceToHost));
                const int64_t hits     = (int64_t) now[2] - st.hits;
                const int64_t misses   = (int64_t) now[3] - st.misses;
                const int64_t overflow = (int64_t) now[4] - st.overflow;
                st.hits = now[2]; st.misses = now[3]; st.overflow = now[4];
                if (overflow > 0) {
                    GGML_LOG_WARN("tiered cache:  %lld entries overflowed past the staging rows "
                            "and read the zero sentinel (cache_rows too small for the chunk distinct count)\n",
                            (long long) overflow);
                }
                if (want_stats) {
                    GGML_LOG_INFO("tiered cache stats: %lld hits, %lld misses (%.1f%% hit), %lld overflow past staging\n",
                            (long long) hits, (long long) misses,
                            hits + misses > 0 ? 100.0*hits/(hits + misses) : 0.0, (long long) overflow);
                }
            }
        }
    }
}

// the misses of a resolve: warp per miss, K and V from host memory to the cache row
static __global__ void tiered_cache_fill_misses(
        const int32_t * misses_ptr, const int32_t * clock_ptr,
        const char * host0_ptr, char * dst0_ptr, const char * host1_ptr, char * dst1_ptr,
        const int n, const int64_t row_size,
        char * dst2_ptr, char * dst3_ptr, const int cache_rows) {
    const int32_t * GGML_CUDA_RESTRICT misses = misses_ptr;
    const char    * GGML_CUDA_RESTRICT host0  = host0_ptr;
    char          * GGML_CUDA_RESTRICT dst0   = dst0_ptr;
    const char    * GGML_CUDA_RESTRICT host1  = host1_ptr;
    char          * GGML_CUDA_RESTRICT dst1   = dst1_ptr;
    char          * GGML_CUDA_RESTRICT dst2   = dst2_ptr;
    char          * GGML_CUDA_RESTRICT dst3   = dst3_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int n_miss = clock_ptr[1];
    const int lane   = threadIdx.x % 32;
    const int warp   = (blockIdx.x*blockDim.x + threadIdx.x)/32;
    const int n_warp = gridDim.x*blockDim.x/32;

    for (int k = warp; k < n_miss; k += n_warp) {
        const char * s0 = host0 + misses[n + k]*row_size;
        char       * d0 = dst0  + misses[k]*row_size;
        const char * s1 = host1 + misses[n + k]*row_size;
        char       * d1 = dst1  + misses[k]*row_size;
        // temporary staging: a claimed slot row also lands in the layer cache (dst2/dst3),
        // the resolve already published the slot in slot_of_cell, so the next chunk copy
        // of the layer slots must carry this row, not the evicted occupant
        char       * d2 = dst2 != nullptr && misses[k] <= cache_rows ? dst2 + misses[k]*row_size : nullptr;
        char       * d3 = dst3 != nullptr && misses[k] <= cache_rows ? dst3 + misses[k]*row_size : nullptr;

        int64_t n_vec = 0;
        if ((((uintptr_t) s0 | (uintptr_t) d0 | (uintptr_t) s1 | (uintptr_t) d1) & 15) == 0) {
            const int4 * s04 = (const int4 *) s0;
            int4       * d04 = (int4 *) d0;
            const int4 * s14 = (const int4 *) s1;
            int4       * d14 = (int4 *) d1;
            int4       * d24 = (int4 *) d2;
            int4       * d34 = (int4 *) d3;
            n_vec = row_size/16;
            int4 a[8];
            int4 b[8];
            int  m = 0;
            for (int64_t i = lane; i < n_vec && m < 8; i += 32, ++m) {
                a[m] = s04[i];
                b[m] = s14[i];
            }
            m = 0;
            for (int64_t i = lane; i < n_vec && m < 8; i += 32, ++m) {
                d04[i] = a[m];
                d14[i] = b[m];
                if (d24 != nullptr) {
                    d24[i] = a[m];
                }
                if (d34 != nullptr) {
                    d34[i] = b[m];
                }
            }
            for (int64_t i = lane + 8*32; i < n_vec; i += 32) {
                d04[i] = s04[i];
                d14[i] = s14[i];
                if (d24 != nullptr) {
                    d24[i] = s04[i];
                }
                if (d34 != nullptr) {
                    d34[i] = s14[i];
                }
            }
        }
        for (int64_t i = 16*n_vec + lane; i < row_size; i += 32) {
            d0[i] = s0[i];
            d1[i] = s1[i];
            if (d2 != nullptr) {
                d2[i] = s0[i];
            }
            if (d3 != nullptr) {
                d3[i] = s1[i];
            }
        }
    }
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(const ggml_tensor * op) {
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

// qwen4exp QSA indexer scoring fused with partial top-k, see qsa_fused_topk in qwen4exp.cpp
// q F32 [128, 4, n_tokens], pooled [128, 1, n_pool] (type K), pool_range F32 [2, n_tokens]
// dst F32 [2*n_seg*512, n_tokens]: per segment its top 512 scores, then their pool indexes as floats
// one block scores a segment of pools for 8 tokens, a warp owns one token and keeps the top 512
// in registers, 16 per lane. invisible pools score -inf, from pool_range, no mask tensor.
// ties at the cut resolve by arrival order, not by pool index.

template <ggml_type TYPE_K>
static __device__ __forceinline__ void qsa_topk_tile(
        const float * Q, const char * K, int start, int n_pool, int n_tokens, int token_block,
        float p0, float p1, bool stage_q,
        size_t nbq1, size_t nbq2, size_t nbk2,
        half2 (*k_shared)[65], float2 (*q_shared)[8][64],
        float * score, int * idx) {
    constexpr float scale = 0.08838834764831845f; // 1/sqrt(128), the head weight of every head
    const int lane = threadIdx.x;
    const int tl   = threadIdx.y;
    const int tid  = tl*32 + lane;

    // stage the key tile, rows past n_pool are zero
#pragma unroll
    for (int i = tid; i < 64*32; i += 256) {
        const int r  = i/32;
        const int c4 = i%32;
        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start + r < n_pool) {
            const char * k_row = K + (size_t) (start + r)*nbk2;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4*4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }
        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    if (stage_q) {
        // stage the queries of every head, tokens past n_tokens are zero
#pragma unroll
        for (int i = tid; i < 4*8*32; i += 256) {
            const int h  = i/(8*32);
            const int t  = i/32%8;
            const int c4 = i%32;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int tok = token_block + t;
            if (tok < n_tokens) {
                v = *(const float4 *) ((const char *) Q + h*nbq1 + (size_t) tok*nbq2 + c4*sizeof(float4));
            }
            q_shared[h][t][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][t][2*c4 + 1] = make_float2(v.z, v.w);
        }
    }
    __syncthreads();

    float qk[4][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f } };
#pragma unroll 8
    for (int c = 0; c < 64; ++c) {
        const float2 k0 = __half22float2(k_shared[lane][c]);
        const float2 k1 = __half22float2(k_shared[lane + 32][c]);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 qv = q_shared[h][tl][c];
            qk[h][0] = fmaf(k0.x, qv.x, qk[h][0]);
            qk[h][0] = fmaf(k0.y, qv.y, qk[h][0]);
            qk[h][1] = fmaf(k1.x, qv.x, qk[h][1]);
            qk[h][1] = fmaf(k1.y, qv.y, qk[h][1]);
        }
    }
    __syncthreads();

    score[0] = 0.0f;
    score[1] = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        score[0] += fmaxf(qk[h][0], 0.0f)*scale;
        score[1] += fmaxf(qk[h][1], 0.0f)*scale;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int g = start + lane + j*32;
        idx[j] = min(g, n_pool - 1);
        if (g >= n_pool || (float) g < p0 || (float) g >= p1) {
            score[j] = -INFINITY;
        }
    }
}

template <ggml_type TYPE_K>
static __global__ void qsa_topk_kernel(
        const float * Q, const char * K, const float * R, float * dst,
        int n_pool, int n_tokens, int seg_len,
        size_t nbq1, size_t nbq2, size_t nbk2, size_t nbr1, size_t nbd1) {
    constexpr int TOKENS = 8;
    constexpr int KEYS   = 64; // pools per tile, 2 per lane

    const int lane  = threadIdx.x;
    const int tl    = threadIdx.y;
    const int token = blockIdx.x*TOKENS + tl;
    const int seg0  = blockIdx.y*seg_len;
    const int seg1  = min(seg0 + seg_len, n_pool);

    __shared__ half2  k_shared[KEYS][65];
    __shared__ float2 q_shared[4][TOKENS][64];

    const float p0 = token < n_tokens ? R[token*nbr1/sizeof(float)] : 0.0f;
    const float p1 = token < n_tokens ? R[token*nbr1/sizeof(float) + 1] : 0.0f;

    float top_s[16];
    int   top_i[16];
    float score[2];
    int   idx[2];

    // fill the 512 slots with the first 512 pools of the segment
#pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        qsa_topk_tile<TYPE_K>(Q, K, seg0 + tile*KEYS, n_pool, n_tokens, blockIdx.x*TOKENS,
                p0, p1, tile == 0, nbq1, nbq2, nbk2, k_shared, q_shared, score, idx);
        top_s[2*tile]     = score[0];
        top_i[2*tile]     = idx[0];
        top_s[2*tile + 1] = score[1];
        top_i[2*tile + 1] = idx[1];
    }

    float lane_min = top_s[0];
    int   lane_slot = 0;
#pragma unroll
    for (int r = 1; r < 16; ++r) {
        if (top_s[r] < lane_min) {
            lane_min = top_s[r];
            lane_slot = r;
        }
    }
    float thr = lane_min;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        thr = fminf(thr, __shfl_xor_sync(0xffffffff, thr, o));
    }

    for (int start = seg0 + 8*KEYS; start < seg1; start += KEYS) {
        qsa_topk_tile<TYPE_K>(Q, K, start, n_pool, n_tokens, blockIdx.x*TOKENS,
                p0, p1, false, nbq1, nbq2, nbk2, k_shared, q_shared, score, idx);

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned mask = __ballot_sync(0xffffffff, score[j] > thr);
            while (mask != 0) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1;
                const float cs = __shfl_sync(0xffffffff, score[j], src);
                const int   ci = __shfl_sync(0xffffffff, idx[j], src);

                // the lane holding the smallest kept score gives up its slot
                const uint32_t bits = __float_as_uint(lane_min);
                uint64_t key = ((uint64_t) (bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u)) << 5) | (uint32_t) lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    key = min(key, __shfl_xor_sync(0xffffffff, key, o));
                }
                if (lane == (int) (key & 31)) {
#pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        if (r == lane_slot) {
                            top_s[r] = cs;
                            top_i[r] = ci;
                        }
                    }
                    lane_min = top_s[0];
                    lane_slot = 0;
#pragma unroll
                    for (int r = 1; r < 16; ++r) {
                        if (top_s[r] < lane_min) {
                            lane_min = top_s[r];
                            lane_slot = r;
                        }
                    }
                }
            }
        }
        // a stale thr only admits extra candidates, each still replaces the smallest kept
        thr = lane_min;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            thr = fminf(thr, __shfl_xor_sync(0xffffffff, thr, o));
        }
    }

    if (token >= n_tokens) {
        return;
    }
    float * out = dst + (size_t) token*nbd1/sizeof(float) + blockIdx.y*512 + lane*16;
    const int64_t n_cand = nbd1/sizeof(float)/2;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        out[r] = top_s[r];
        out[n_cand + r] = (float) top_i[r];
    }
}

static bool ggml_cuda_internal_qsa_topk_supported(const ggml_tensor * op) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(op);
    return false;
#else
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * r = op->src[2];
    return q != nullptr && k != nullptr && r != nullptr && op->type == GGML_TYPE_F32 &&
        q->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 &&
        k->ne[0] == 128 && k->ne[1] == 1 &&
        (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16 ||
         k->type == GGML_TYPE_F32  || k->type == GGML_TYPE_BF16) &&
        r->type == GGML_TYPE_F32 && r->ne[0] == 2 && r->ne[1] == q->ne[2] &&
        op->ne[1] == q->ne[2] && op->ne[0] % 1024 == 0;
#endif
}

static void ggml_cuda_internal_qsa_topk(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * r = dst->src[2];

    const int n_pool   = (int) k->ne[2];
    const int n_tokens = (int) q->ne[2];
    const int n_seg    = (int) (dst->ne[0]/1024);
    const int seg_len  = dst->op_params[GGML_INTERNAL_OP_PARAMS];

    dim3 grid((n_tokens + 7)/8, n_seg); // token blocks first: concurrent blocks share one segment of keys
    dim3 block(32, 8);

    const float * Q = (const float *) q->data;
    const char  * K = (const char *)  k->data;
    const float * R = (const float *) r->data;
    float * out = (float *) dst->data;

#define QSA_TOPK_CASE(type_K) \
    if (k->type == (type_K)) { \
        qsa_topk_kernel<type_K><<<grid, block, 0, ctx.stream()>>>( \
            Q, K, R, out, n_pool, n_tokens, seg_len, \
            q->nb[1], q->nb[2], k->nb[2], r->nb[1], dst->nb[1]); \
    } else
    QSA_TOPK_CASE(GGML_TYPE_Q8_0)
    QSA_TOPK_CASE(GGML_TYPE_F16)
    QSA_TOPK_CASE(GGML_TYPE_F32)
    QSA_TOPK_CASE(GGML_TYPE_BF16)
    GGML_ABORT("fatal error");
#undef QSA_TOPK_CASE
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(const ggml_tensor * op) {
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",        ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_qsa_topk",     ggml_cuda_internal_qsa_topk_supported,     ggml_cuda_internal_qsa_topk     },
    { "ggml_internal_top_k_rows",   ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign", ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign },
    { "ggml_internal_cache_book",   ggml_cuda_internal_cache_book_supported,   ggml_cuda_internal_cache_book   },
    { "ggml_internal_cache_fill",   ggml_cuda_internal_cache_fill_supported,   ggml_cuda_internal_cache_fill   },
    { "ggml_internal_cache_scatter", ggml_cuda_internal_cache_scatter_supported, ggml_cuda_internal_cache_scatter },
    { "ggml_internal_cache_resolve", ggml_cuda_internal_cache_resolve_supported, ggml_cuda_internal_cache_resolve },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
