#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // tiered storage: keep the full K/V in pinned host memory and stage only the selected rows on the
    // device. the staging is shared by the layers and holds 4 selection groups (8 query tokens each)
    // in separate slices, so one flash attention launch covers 4 groups as 4 streams with one list
    // per group: joining the lists into one would make every query iterate the other groups' lists
    // as mask padding, and one group per launch serializes 64 small attentions per prompt ubatch
    // the indexer cache borrows the MLA shape (no V tensor) and is excluded by is_mla, as is_indexer
    // is not set by its creator
    {
        const char * env_tiered = getenv("LLAMA_KV_TIERED");
        const bool   want       = env_tiered != nullptr && atoi(env_tiered) != 0;

        // n_stream == 1 stays: selection lists hold stream-local cells and the staging
        // cache tables are keyed by them, so several streams would alias cells and stage
        // stream 0 rows for all sequences. globalising the lists changes the shared QSA
        // selection path, not tiered alone
        tiered = want && !is_indexer && !hparams.is_mla() && offload && !v_trans && n_stream == 1 && other == nullptr &&
                 model.arch == LLM_ARCH_QWEN4EXP && hparams.indexer_top_k > 0 && hparams.indexer_kpool > 0;

        if (tiered) {
            tiered_stg_rows = 4*(8*GGML_PAD(hparams.indexer_top_k + hparams.indexer_kpool - 1, 256) + 1); // 4 slices, +1 sentinel row each
            // per-layer cache of staged rows: a selection that is already staged is not copied
            // again, only misses fill. 0 keeps the plain shared staging. the default holds
            // 4 selections: top_k/kpool blocks of kpool rows each, top_k rows per selection
            const uint32_t cache_rows_default = hparams.indexer_top_k > 0 && hparams.indexer_kpool > 0 ?
                    4*hparams.indexer_top_k : 8192;
            const char * env_cache = getenv("LLAMA_KV_TIERED_CACHE_ROWS");
            tiered_cache_rows = env_cache != nullptr ? (uint32_t) std::max(0, atoi(env_cache)) : cache_rows_default;
            // grouped prefill chunks stage into a temporary staging pair with this many
            // overflow rows past the cache slots. the default sizes slots + overflow
            // past the distinct bound of an 8-group chunk (64 tokens, the default):
            // 64*(top_k + kpool) = 131328 at top_k 2048, so capacity overflow cannot
            // happen at any context length. 6*cache_rows (57344 total) fit 128k
            // (measured staged max 52565) but not 256k, where the chunk distinct
            // count reaches the capacity and excess entries read the sentinel again.
            // one pair is shared by the layers and chunks, which attend one after
            // another; decode keeps the layer cache and its cache_rows overflow rows
            const char * env_ovf = getenv("LLAMA_KV_TIERED_OVF_ROWS");
            tiered_ovf_rows = env_ovf != nullptr ? (uint32_t) std::max(0, atoi(env_ovf)) : 16*tiered_cache_rows;
            // decode-shaped lists resolve set-associatively (4 ways, slot from a hash of
            // the cell: one tag read instead of the sampled-LRU table chain), grouped
            // prefill lists keep the sampled-LRU resolve, whose capacity use is better
            // when the working set far exceeds the slots. needs 4*power-of-two rows
            const uint32_t sa_sets = tiered_cache_rows/4;
            tiered_sa = tiered_cache_rows > 0 && tiered_cache_rows % 4 == 0 &&
                    (sa_sets & (sa_sets - 1)) == 0;
            if (tiered_cache_rows > 0 && !tiered_sa) {
                LLAMA_LOG_WARN("%s: tiered cache rows %u is not 4*power-of-two, keeping sampled-LRU resolve on decode lists\n",
                        __func__, tiered_cache_rows);
            }
            LLAMA_LOG_INFO("%s: tiered KV storage on: full K/V in pinned host memory, %u shared staging rows, %u cache rows per layer, %u temporary overflow rows%s\n",
                    __func__, tiered_stg_rows, tiered_cache_rows, tiered_ovf_rows,
                    tiered_sa ? ", set-associative staging cache (decode lists only)" : "");
            if (tiered_cache_rows > 0) {
                // a grouped chunk is 8 groups of 8 tokens by default, each token
                // selecting at most indexer_top_k + kpool cells, so its distinct live
                // cells are bounded by 64*(top_k + kpool). the resolve stages at most
                // slots + overflow distinct cells (overflow rows are per distinct
                // cell: duplicates hit the winner's row; the overflow counter is per
                // entry, so one unstaged cell counts once per duplicate entry); past
                // that the excess entries read the zero sentinel. the default
                // overflow sizing keeps capacity past this bound, so the warning
                // fires only when env shrinks the staging. warn at construction,
                // where the numbers are known, instead of only counting at resolve
                const uint64_t distinct_max = 64ull*(hparams.indexer_top_k + hparams.indexer_kpool);
                const uint64_t capacity = uint64_t(tiered_cache_rows) + tiered_ovf_rows;
                if (capacity < distinct_max) {
                    LLAMA_LOG_WARN("%s: tiered cache rows %u + overflow rows %u stage at most %llu entries per chunk, "
                            "but a chunk can select up to %llu distinct cells: excess entries will read the zero sentinel "
                            "(raise LLAMA_KV_TIERED_OVF_ROWS)\n",
                            __func__, tiered_cache_rows, tiered_ovf_rows,
                            (unsigned long long) capacity, (unsigned long long) distinct_max);
                }
            }
        } else if (want && !hparams.is_mla()) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_TIERED set but not usable here (indexer = %d, offload = %d, v_trans = %d, n_stream = %u, arch = %d), keeping device KV\n",
                    __func__, (int) is_indexer, (int) offload, (int) v_trans, n_stream, (int) model.arch);
        }
    }

    {
        // indexer split: pooled rows on the device, one per pool slot, raw rows in pinned
        // host memory. slots are partitioned by stream (unified = one stream, same
        // numbering); raw rows use global cells, matching the [raw, kv_size, n_stream]
        // host layout. arch-gated like tiered: is_mla + kpool_row == 2 is a borrowed
        // shape, not an identity
        const char * env_split = getenv("LLAMA_INDEXER_SPLIT");
        const bool   want_split = env_split != nullptr && atoi(env_split) != 0;
        indexer_split = want_split &&
                        model.arch == LLM_ARCH_QWEN4EXP &&
                        hparams.is_mla() && hparams.indexer_kpool > 0 && hparams.indexer_kpool_row == 2 &&
                        offload && other == nullptr;
        if (indexer_split) {
            // check host buffer types before allocating: a layer without one must disable
            // split as a whole, not fall back alone while the global flag stays on. a
            // pinned allocation failing later cannot fall back and throws there
            for (uint32_t il = 0; il < n_layer; ++il) {
                if (!hparams.has_kv(il) || (filter && !filter(il))) {
                    continue;
                }
                if (ggml_backend_dev_host_buffer_type(model.dev_layer(il)) == nullptr) {
                    LLAMA_LOG_WARN("%s: layer %u: device %s has no host buffer type, disabling indexer split, "
                            "keeping the combined indexer cache\n",
                            __func__, il, ggml_backend_dev_name(model.dev_layer(il)));
                    indexer_split = false;
                    break;
                }
            }
        }
        if (indexer_split) {
            indexer_pool_slots = kv_size/hparams.indexer_kpool;
            const uint64_t pool_rows = uint64_t(indexer_pool_slots)*n_stream + indexer_pad_rows;
            GGML_ASSERT(pool_rows <= INT32_MAX); // pool_cells addresses rows as I32
            GGML_ASSERT(uint64_t(kv_size)*n_stream <= UINT32_MAX); // global rep cell keys
            indexer_pool_rows = (uint32_t) pool_rows;
            LLAMA_LOG_INFO("%s: indexer split on: raw keys in pinned host memory, %u pooled rows per layer on the device "
                    "(%u slots x %u streams + %u pad)\n",
                    __func__, indexer_pool_rows, indexer_pool_slots, n_stream, indexer_pad_rows);
        } else if (want_split && hparams.is_mla()) {
            LLAMA_LOG_WARN("%s: LLAMA_INDEXER_SPLIT set but not usable here (kpool = %u, row = %u, offload = %d, arch = %d), keeping the combined indexer cache\n",
                    __func__, hparams.indexer_kpool, hparams.indexer_kpool_row, (int) offload, (int) model.arch);
        }
    }

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(16u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    // tiered host storage gets one context per layer: one pinned allocation for all layers is
    // close to 2 GiB and can fail on WSL2, falling back to pageable memory the fill op rejects
    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> tiered_ctxs;
    auto ctx_for_tiered_layer = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        ggml_init_params params = {
            /*.mem_size   =*/ size_t(4u*(1 + n_stream)*ggml_tensor_overhead()),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (ctx) {
            tiered_ctxs.emplace_back(buft, ctx);
        }
        return ctx;
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                // a copied tiered/split layer would alias the source cache's staging,
                // cache state and host tensors while this cache's tiered/split globals
                // (cache rows, staging rows, pool rows) are all zero: writes through it
                // would not update the source staging cache and reads would take shapes
                // this cache never allocated. fail closed instead of aliasing
                if (layer_share.tiered || layer_share.split) {
                    throw std::runtime_error("tiered KV / indexer split layers cannot be shared with another cache (draft/speculative sharing)");
                }

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft      = ggml_backend_cpu_buffer_type();
        ggml_backend_buffer_type_t buft_host = nullptr;

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);

            // the fill op reads the host rows at their host address, so the device must map host memory.
            // a meta device forwards the host buffer type of its simple devices, so do not filter by type
            if (tiered || indexer_split) {
                buft_host = ggml_backend_dev_host_buffer_type(dev);
                if (buft_host == nullptr) {
                    LLAMA_LOG_WARN("%s: layer %3d: device %s (type %d) has no host buffer type, keeping device KV\n",
                            __func__, il, dev_name, (int) ggml_backend_dev_type(dev));
                }
            }
        }

        // is_tiered() reports this per layer, so a layer without host storage never takes the fill path
        const bool layer_tiered = tiered && buft_host != nullptr;
        const bool layer_split  = indexer_split && buft_host != nullptr;

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        if (layer_tiered && tiered_buft_host == nullptr) {
            tiered_buft_host = buft_host;
        }

        ggml_context * ctx = (layer_tiered || layer_split) ? ctx_for_tiered_layer(buft_host) : ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        const uint32_t n_embd_k_alloc = layer_split ? n_embd_k_gqa/2 : n_embd_k_gqa;
        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_alloc, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        ggml_tensor * k_stg = nullptr;
        ggml_tensor * v_stg = nullptr;
        ggml_tensor * cache_slot_of_cell = nullptr;
        ggml_tensor * cache_cell_of_slot = nullptr;
        ggml_tensor * cache_age          = nullptr;
        ggml_tensor * cache_clock        = nullptr;

        if (layer_split) {
            // pooled rows on the device, one per pool slot plus pad rows. kept in k_stg so the
            // scatter/fill placement dep and the pinned-fallback check below apply as for tiered
            ggml_context * ctx_dev = ctx_for_buft(buft);
            if (!ctx_dev) {
                throw std::runtime_error("failed to create ggml context for indexer pooled rows");
            }
            k_stg = ggml_new_tensor_2d(ctx_dev, type_k, n_embd_k_gqa/2, indexer_pool_rows);
            ggml_format_name(k_stg, "cache_%sk_pooled_l%d", name_tag, il);
            if (tiered_k_stg == nullptr) {
                tiered_k_stg = k_stg;
            }
            if (tiered_buft_host == nullptr) {
                tiered_buft_host = buft_host;
            }
        } else if (layer_tiered && tiered_cache_rows > 0) {
            // one cache per layer: row 0 is the zero sentinel flash attention reads for the
            // negative padding entries, rows 1..cache_rows are the slots, and as many rows
            // again are overflow staging for the distinct cells of one chunk past the slots
            // (a chunk pins its slots, so it can need more rows than the cache holds).
            // the buffer is cleared on allocation and nothing writes row 0
            ggml_context * ctx_dev = ctx_for_buft(buft);
            if (!ctx_dev) {
                throw std::runtime_error("failed to create ggml context for kv cache staging");
            }
            const int64_t n_rows = 1 + 2*(int64_t) tiered_cache_rows;
            k_stg = ggml_new_tensor_2d(ctx_dev, type_k, n_embd_k_gqa, n_rows);
            v_stg = ggml_new_tensor_2d(ctx_dev, type_v, n_embd_v_gqa, n_rows);
            ggml_format_name(k_stg, "cache_%sk_stg_l%d", name_tag, il);
            ggml_format_name(v_stg, "cache_%sv_stg_l%d", name_tag, il);

            cache_slot_of_cell = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, kv_size);
            cache_cell_of_slot = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, get_tiered_enc_rows());
            cache_age          = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, get_tiered_enc_rows());
            cache_clock        = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, 8);
            ggml_format_name(cache_slot_of_cell, "cache_%stiered_slot_of_cell_l%d", name_tag, il);
            ggml_format_name(cache_cell_of_slot, "cache_%stiered_cell_of_slot_l%d", name_tag, il);
            ggml_format_name(cache_age,          "cache_%stiered_age_l%d",          name_tag, il);
            ggml_format_name(cache_clock,        "cache_%stiered_clock_l%d",        name_tag, il);

            if (tiered_k_stg == nullptr) {
                tiered_k_stg = k_stg;
                tiered_v_stg = v_stg;
            }
            if (tiered_ovf_rows > 0 && tiered_k_temp == nullptr) {
                const int64_t n_temp = 1 + (int64_t) tiered_cache_rows + tiered_ovf_rows;
                tiered_k_temp = ggml_new_tensor_2d(ctx_dev, type_k, n_embd_k_gqa, n_temp);
                tiered_v_temp = ggml_new_tensor_2d(ctx_dev, type_v, n_embd_v_gqa, n_temp);
                ggml_format_name(tiered_k_temp, "cache_%sk_temp", name_tag);
                ggml_format_name(tiered_v_temp, "cache_%sv_temp", name_tag);
            }
        } else if (layer_tiered) {
            // the layers attend one after another, so they share one staging pair
            if (tiered_k_stg == nullptr) {
                ggml_context * ctx_dev = ctx_for_buft(buft);
                if (!ctx_dev) {
                    throw std::runtime_error("failed to create ggml context for kv cache staging");
                }

                // each slice starts with a zero sentinel row flash attention reads for the
                // negative padding entries, live entries stage after it (cache_fill_rows2).
                // the buffer is cleared on allocation and the fill never writes a sentinel
                tiered_k_stg = ggml_new_tensor_2d(ctx_dev, type_k, n_embd_k_gqa, tiered_stg_rows);
                tiered_v_stg = ggml_new_tensor_2d(ctx_dev, type_v, n_embd_v_gqa, tiered_stg_rows);

                ggml_format_name(tiered_k_stg, "cache_%sk_stg", name_tag);
                ggml_format_name(tiered_v_stg, "cache_%sv_stg", name_tag);
            }
            GGML_ASSERT(tiered_k_stg->ne[0] == n_embd_k_gqa && tiered_v_stg->ne[0] == n_embd_v_gqa);

            k_stg = tiered_k_stg;
            v_stg = tiered_v_stg;
        }

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_alloc, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, nullptr, nullptr, k_stg, v_stg,
                cache_slot_of_cell, cache_cell_of_slot, cache_age, cache_clock, layer_tiered, layer_split });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }
    for (auto & [buft, ctx] : tiered_ctxs) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache tiered host");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (tiered_k_stg != nullptr) {
        // the fill/scatter ops are CUDA-only and their in-place results follow the staging buffer:
        // mark it as weights so the scheduler assigns them to the device backend in pass 1 instead
        // of leaving them to expansion, which can strand them on the CPU backend. also in the
        // no_alloc (--fit) probe, on its dummy buffer, so the probe graph places the ops on
        // the same backend and measures the same compute buffer as the real context
        ggml_backend_buffer_set_usage(tiered_k_stg->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    if (tiered_k_stg != nullptr && !ctxs_bufs.no_alloc) {

        // a failed pinned allocation falls back to pageable memory, which the fill/scatter ops
        // reject in supports_op and the scheduler then aborts on an unassignable node: detect the
        // fallback here and keep the host KV on the slow but correct set_rows path instead
        for (auto & layer : layers) {
            if ((layer.tiered || layer.split) && ggml_backend_buffer_get_type(layer.k->buffer) != tiered_buft_host) {
                LLAMA_LOG_WARN("%s: layer %3d: host KV buffer is %s, not pinned host memory, disabling tiered storage\n",
                        __func__, layer.il, ggml_backend_buffer_name(layer.k->buffer));
                for (auto & l : layers) {
                    l.k_stg = nullptr;
                    l.v_stg = nullptr;
                    l.cache_slot_of_cell = nullptr;
                    l.cache_cell_of_slot = nullptr;
                    l.cache_age          = nullptr;
                    l.cache_clock        = nullptr;
                    l.tiered = false;
                    l.split  = false;
                }
                tiered = false;
                tiered_cache_rows = 0;
                tiered_ovf_rows = 0;
                // the staging buffers stay allocated (and in the memory breakdown) but
                // nothing references them now; dropping the pointers keeps the accounting
                // below from reporting a tiered layout that was just disabled
                tiered_k_stg = nullptr;
                tiered_v_stg = nullptr;
                tiered_k_temp = nullptr;
                tiered_v_temp = nullptr;
                if (indexer_split) {
                    throw std::runtime_error("indexer split needs pinned host memory for the raw keys");
                }
                break;
            }
        }
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // diagnostic: LLAMA_KV_TIERED_PINNED_PROBE_MB=N leaks N MiB of pinned host memory once,
    // with or without tiered storage, to check whether nvidia-smi counts pinned allocations
    // as device memory (WSL2): run the baseline with and without and compare its total, and
    // against LLAMA_KV_TIERED_PINNED_PROBE_MB with a pageable allocation of the same size
    // (LLAMA_KV_TIERED_PINNED_PROBE_PAGEABLE=1)
    if (const char * env_probe = getenv("LLAMA_KV_TIERED_PINNED_PROBE_MB")) {
        static ggml_backend_buffer_t probe_buf = nullptr;
        static void *                probe_pageable = nullptr;
        const int64_t probe_mb = atoll(env_probe);
        const bool pageable = getenv("LLAMA_KV_TIERED_PINNED_PROBE_PAGEABLE") != nullptr;
        if (probe_mb > 0 && probe_buf == nullptr && probe_pageable == nullptr) {
            if (pageable) {
                probe_pageable = malloc(probe_mb*1024*1024);
                if (probe_pageable != nullptr) {
                    memset(probe_pageable, 1, probe_mb*1024*1024); // touch every page
                }
                LLAMA_LOG_WARN("%s: pinned probe: %lld MiB pageable at %p\n", __func__,
                        (long long) probe_mb, probe_pageable);
            } else {
                ggml_backend_buffer_type_t buft_probe = tiered_buft_host;
                if (buft_probe == nullptr && offload) {
                    buft_probe = ggml_backend_dev_host_buffer_type(model.dev_layer(0));
                }
                if (buft_probe != nullptr) {
                    probe_buf = ggml_backend_buft_alloc_buffer(buft_probe, probe_mb*1024*1024);
                    LLAMA_LOG_WARN("%s: pinned probe: %lld MiB pinned host (%s) at %p\n", __func__,
                            (long long) probe_mb, ggml_backend_buft_name(buft_probe),
                            probe_buf ? ggml_backend_buffer_get_base(probe_buf) : nullptr);
                }
            }
        }
    }

    if (tiered_cache_rows > 0 && !ctxs_bufs.no_alloc) {
        // the state buffers are cleared on allocation, which is generation 0 with no slots
        // taken: publish generation 1 so the encoded entries of a later invalidation differ
        for (auto & layer : layers) {
            if (layer.cache_clock != nullptr) {
                const int32_t gen = (int32_t) tiered_cache_gen;
                ggml_backend_tensor_set(layer.cache_clock, &gen, 5*sizeof(int32_t), sizeof(gen));
            }
        }
    }

    if (tiered_k_stg != nullptr) {
        // the accounting to compare against nvidia-smi and the compute buffer log: if the device
        // total does not drop by roughly host minus staging, the difference is in the compute
        // buffer or the driver counting pinned host memory as device memory (WSL2)
        const void * host_ptr = nullptr;
        for (const auto & layer : layers) {
            if (layer.tiered || layer.split) {
                host_ptr = layer.k->data;
                break;
            }
        }
        size_t staging_bytes = tiered_k_temp != nullptr ?
                ggml_nbytes(tiered_k_temp) + ggml_nbytes(tiered_v_temp) : 0;
        for (const auto & layer : layers) {
            if ((layer.tiered || layer.split) && (tiered_cache_rows > 0 || indexer_split || layer.k_stg == tiered_k_stg)) {
                // indexer split layers have no v_stg: k_stg holds the pooled rows
                staging_bytes += ggml_nbytes(layer.k_stg) + (layer.v_stg ? ggml_nbytes(layer.v_stg) : 0);
                if (tiered_cache_rows == 0 && !indexer_split) {
                    break; // shared staging, count it once
                }
            }
        }
        LLAMA_LOG_INFO("%s: tiered KV buffer size = %.2f MiB in pinned host memory (%s at %p), %.2f MiB device staging buffer size (%u rows, %u cache rows/layer)\n", __func__,
                (size_k_bytes() + size_v_bytes())/1024.0/1024.0,
                tiered_buft_host ? ggml_backend_buft_name(tiered_buft_host) : "none", host_ptr,
                staging_bytes/1024.0/1024.0, tiered_stg_rows, tiered_cache_rows);
        for (const auto & [buft, size] : ctxs_bufs.memory_breakdown()) {
            LLAMA_LOG_INFO("%s: tiered KV memory breakdown: %10s buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft), size/1024.0/1024.0);
        }
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            // tiered/split layers keep the cache in host memory, but the rotation runs on the
            // device: a host rotation matrix would strand its mul_mat on the CPU backend and
            // split the graph at every layer
            const auto buft = (layer.tiered || layer.split) && layer.k_stg != nullptr
                ? ggml_backend_buffer_get_type(layer.k_stg->buffer)
                : ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::tiered_cache_invalidate() {
    if (tiered_cache_rows == 0) {
        return;
    }
    // the encoded slot/cell entries carry the generation, so one word per layer drops the
    // whole cache without clearing the tables. the write is synchronous, which also orders
    // it against the resolves of the graphs computed so far
    tiered_cache_gen++;
    // entries are gen*(rows + 1) + index + 1, rows = enc_rows or kv_size, plus the
    // overflow claim marker (gen + 1)*(enc_rows + 1). with M = max(kv_size, enc_rows) + 1
    // the largest entry is at most (gen + 1)*M, which fits int32 iff
    // gen <= INT32_MAX/M - 1 = gen_max (gen == gen_max is safe). past it, zero the
    // tables and start over
    const uint64_t mult    = uint64_t(std::max(get_size(), get_tiered_enc_rows())) + 1;
    const uint32_t gen_max = (uint32_t) (uint64_t(INT32_MAX)/mult - 1);
    const bool wrap = tiered_cache_gen > gen_max;
    if (wrap) {
        tiered_cache_gen = 1;
    }
    for (auto & layer : layers) {
        if (layer.cache_clock != nullptr && layer.cache_clock->data != nullptr) {
            if (wrap) {
                const std::vector<int32_t> zeros(get_size(), 0);
                ggml_backend_tensor_set(layer.cache_slot_of_cell, zeros.data(), 0, zeros.size()*sizeof(int32_t));
                ggml_backend_tensor_set(layer.cache_cell_of_slot, zeros.data(), 0, get_tiered_enc_rows()*sizeof(int32_t));
                ggml_backend_tensor_set(layer.cache_age,          zeros.data(), 0, get_tiered_enc_rows()*sizeof(int32_t));
            }
            const int32_t gen = (int32_t) tiered_cache_gen;
            ggml_backend_tensor_set(layer.cache_clock, &gen, 5*sizeof(int32_t), sizeof(gen));
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }

    tiered_cache_invalidate();
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    tiered_cache_invalidate();
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    tiered_cache_invalidate();
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    tiered_cache_invalidate();
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    tiered_cache_invalidate();
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    tiered_cache_invalidate();
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        tiered_cache_invalidate();

        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

ggml_tensor * llama_kv_cache::get_pooled_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    GGML_ASSERT(indexer_split && layers[ikv].split && layers[ikv].k_stg != nullptr);
    return layers[ikv].k_stg;
}

// gather raw indexer rows from pinned host memory into a device staging tensor, then convert:
// the fill rewrites the list to staging rows, so the get_rows after it follows the copy.
// identity mode copies the same rows to a second dst, here the staging itself a second time
ggml_tensor * llama_kv_cache::build_indexer_raw_gather(ggml_context * ctx, ggml_tensor * idxs, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    const auto & layer = layers[ikv];
    GGML_ASSERT(indexer_split && layer.split && layer.k_stg != nullptr);
    GGML_ASSERT(idxs->type == GGML_TYPE_I32 && ggml_is_contiguous(idxs));

    const int64_t n = ggml_nelements(idxs);
    if (layer.k->type == GGML_TYPE_Q8_0 && layer.k->ne[0] == 128) {
        // mode 3: single-dst fill dequantizes q8_0 raw rows straight to F32 staging in
        // list order, so a view replaces the get_rows convert (one kernel per layer-step
        // instead of fill + get_rows, and no second-dst duplicate copy)
        ggml_tensor * stg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, n + 1);
        ggml_tensor * list = ggml_cont(ctx, ggml_reshape_1d(ctx, idxs, n));
        ggml_tensor * args[1] = { list };
        ggml_tensor * fill = ggml_custom_inplace(ctx, stg, args, 1, nullptr, 1,
                const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr = (intptr_t) layer.k->data;
        memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1; // rows are dimension 1
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 5] = 3; // single dst, dequant to F32
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) n;
        // staging rows 1..n hold the gathered rows in list order
        return ggml_view_2d(ctx, fill, 128, n, fill->nb[1], fill->nb[1]);
    }
    ggml_tensor * stg = ggml_new_tensor_2d(ctx, layer.k->type, layer.k->ne[0], n + 1);
    ggml_tensor * list = ggml_cont(ctx, ggml_reshape_1d(ctx, idxs, n));

    ggml_tensor * args[2] = { stg, stg };
    ggml_tensor * fill = ggml_custom_inplace(ctx, list, args, 2, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_fill"));
    const int64_t addr = (intptr_t) layer.k->data;
    memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS],     &addr, sizeof(addr));
    fill->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1; // rows are dimension 1
    memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS + 3], &addr, sizeof(addr));
    fill->op_params[GGML_INTERNAL_OP_PARAMS + 5] = 1; // identity dst rows
    fill->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) n; // one slice

    return ggml_get_rows(ctx, stg, fill);
}

bool llama_kv_cache::is_tiered(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    // explicit flag plus v_stg: a split layer has k_stg (pooled rows) and no v_stg and
    // must never take the tiered fill path
    return it != map_layer_ids.end() && layers[it->second].tiered && layers[it->second].v_stg != nullptr;
}

llama_kv_cache::tiered_temp llama_kv_cache::build_tiered_temp(ggml_context * ctx, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    const auto & layer = layers[ikv];

    GGML_ASSERT(layer.tiered && layer.k_stg != nullptr && layer.v_stg != nullptr);
    GGML_ASSERT(tiered_cache_rows > 0 && tiered_ovf_rows > 0);

    const int64_t n_rows = 1 + (int64_t) tiered_cache_rows + tiered_ovf_rows;
    const int64_t n_slot = 1 + (int64_t) tiered_cache_rows;

    GGML_ASSERT(tiered_k_temp != nullptr && tiered_v_temp != nullptr);
    GGML_ASSERT(tiered_k_temp->ne[1] == n_rows && tiered_v_temp->ne[1] == n_rows);

    tiered_temp temp;
    temp.k = tiered_k_temp;
    temp.v = tiered_v_temp;

    // copy the sentinel and the cache slots; the fill then overwrites the slots it
    // claims and writes the overflow area. hits read the copy, so the layer cache
    // itself is only read here and written by the scatter, never by the chunk fill
    temp.copy_k = ggml_cpy(ctx,
            ggml_view_2d(ctx, layer.k_stg, layer.k_stg->ne[0], n_slot, layer.k_stg->nb[1], 0),
            ggml_view_2d(ctx, temp.k, temp.k->ne[0], n_slot, temp.k->nb[1], 0));
    temp.copy_v = ggml_cpy(ctx,
            ggml_view_2d(ctx, layer.v_stg, layer.v_stg->ne[0], n_slot, layer.v_stg->nb[1], 0),
            ggml_view_2d(ctx, temp.v, temp.v->ne[0], n_slot, temp.v->nb[1], 0));

    return temp;
}

ggml_tensor * llama_kv_cache::get_k_tiered(ggml_context * ctx, int32_t il, int64_t n_res, int64_t n_chunk,
        ggml_tensor * temp) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k_stg = temp != nullptr ? temp : layers[ikv].k_stg;
    GGML_ASSERT(k_stg != nullptr);

    if (tiered_cache_rows > 0) {
        // the layer cache as one stream: sentinel, slots, overflow. the row list holds
        // absolute rows of it, shared by the groups of the chunk
        GGML_UNUSED(n_res);
        GGML_UNUSED(n_chunk);
        return ggml_view_4d(ctx, k_stg,
                hparams.n_embd_head_k(il), hparams.n_head_kv(il), k_stg->ne[1], 1,
                ggml_row_size(k_stg->type, hparams.n_embd_head_k(il)),
                ggml_row_size(k_stg->type, k_stg->ne[0]),
                ggml_row_size(k_stg->type, k_stg->ne[0]*k_stg->ne[1]),
                0);
    }
    GGML_ASSERT(n_chunk*(n_res + 1) <= tiered_stg_rows);
    // one slice per group in dim 3, +1 row per slice for the zero sentinel
    return ggml_view_4d(ctx, k_stg,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_res + 1, n_chunk,
            ggml_row_size(k_stg->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k_stg->type, k_stg->ne[0]),
            ggml_row_size(k_stg->type, k_stg->ne[0]*(n_res + 1)),
            0);
}

ggml_tensor * llama_kv_cache::get_v_tiered(ggml_context * ctx, int32_t il, int64_t n_res, int64_t n_chunk,
        ggml_tensor * temp) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v_stg = temp != nullptr ? temp : layers[ikv].v_stg;
    GGML_ASSERT(v_stg != nullptr && !v_trans);

    if (tiered_cache_rows > 0) {
        GGML_UNUSED(n_res);
        GGML_UNUSED(n_chunk);
        return ggml_view_4d(ctx, v_stg,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), v_stg->ne[1], 1,
                ggml_row_size(v_stg->type, hparams.n_embd_head_v(il)),
                ggml_row_size(v_stg->type, v_stg->ne[0]),
                ggml_row_size(v_stg->type, v_stg->ne[0]*v_stg->ne[1]),
                0);
    }
    GGML_ASSERT(n_chunk*(n_res + 1) <= tiered_stg_rows);
    return ggml_view_4d(ctx, v_stg,
            hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_res + 1, n_chunk,
            ggml_row_size(v_stg->type, hparams.n_embd_head_v(il)),
            ggml_row_size(v_stg->type, v_stg->ne[0]),
            ggml_row_size(v_stg->type, v_stg->ne[0]*(n_res + 1)),
            0);
}

ggml_tensor * llama_kv_cache::build_tiered_fill(ggml_context * ctx, ggml_tensor * sel_rows, int32_t il,
        ggml_tensor ** deps, int n_deps, const tiered_temp * temp) const {
    const int32_t ikv = map_layer_ids.at(il);
    const auto & layer = layers[ikv];

    GGML_ASSERT(layer.tiered && layer.k_stg != nullptr && layer.v_stg != nullptr);
    GGML_ASSERT(sel_rows->type == GGML_TYPE_I32);
    GGML_ASSERT(n_deps >= 0 && n_deps <= 2); // resolve op src limit, see ggml_custom_inplace

    const int64_t n_res   = sel_rows->ne[0];
    const int64_t n_group = sel_rows->ne[1];
    const int64_t n       = n_res*n_group;

    if (tiered_cache_rows > 0) {
        // resolve the list against the layer cache on the device: hits keep their slot, a
        // miss takes a slot (evicting the sampled oldest unpinned one) or an overflow row
        // when the chunk pins every slot, and only the misses are copied from host memory.
        // the resolve rewrites the list in place to absolute cache rows, -1 stays padding,
        // and writes the (dst row, host row) miss pairs the fill then copies
        GGML_ASSERT(ggml_is_contiguous(sel_rows));
        GGML_ASSERT(layer.cache_slot_of_cell != nullptr);
        GGML_ASSERT(temp == nullptr || (temp->k != nullptr && temp->v != nullptr &&
                temp->k->ne[1] == 1 + (int64_t) tiered_cache_rows + tiered_ovf_rows &&
                temp->v->ne[1] == temp->k->ne[1]));

        ggml_tensor * misses = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, 2);

        ggml_tensor * rargs[8] = { misses, layer.cache_slot_of_cell, layer.cache_cell_of_slot,
                layer.cache_age, layer.cache_clock, layer.k_stg, nullptr, nullptr };
        for (int i = 0; i < n_deps; ++i) {
            rargs[6 + i] = deps[i];
        }
        ggml_tensor * rows = ggml_custom_inplace(ctx, sel_rows, rargs, 6 + n_deps, nullptr, 1,
                const_cast<char *>("ggml_internal_cache_resolve"));
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 0] = (int32_t) tiered_cache_rows;
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) layer.cache_slot_of_cell->ne[0]; // kv_size
        // decode-shaped lists (ungrouped, one padded selection per token) resolve
        // set-associatively; grouped prefill lists keep the sampled-LRU resolve. the
        // SA claim maintains slot_of_cell, so both resolves share one consistent set
        // of tables and switching per list shape needs no invalidation
        const int64_t n_res_decode = GGML_PAD(hparams.indexer_top_k + hparams.indexer_kpool - 1, 256);
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 2] = tiered_sa && n_res == n_res_decode ? 1 : 0;
        // overflow rows past the slots: the temporary staging of a grouped chunk has
        // tiered_ovf_rows of them, the layer cache itself has cache_rows
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) (temp != nullptr ? tiered_ovf_rows : tiered_cache_rows);
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 4] = (int32_t) get_tiered_enc_rows();

        // the fill copies the misses into the cache rows the resolve picked, in place on
        // the row list so that attention, which reads the list, follows the copy
        // with the temporary staging the claimed slot rows are also written to the layer
        // cache: the resolve publishes them in slot_of_cell, so a later chunk copying the
        // layer slots into the temp pair must find the claimed row there
        ggml_tensor * fargs[6] = { misses,
                temp != nullptr ? temp->k : layer.k_stg,
                temp != nullptr ? temp->v : layer.v_stg,
                layer.cache_clock,
                temp != nullptr ? layer.k_stg : nullptr,
                temp != nullptr ? layer.v_stg : nullptr };
        ggml_tensor * fill = ggml_custom_inplace(ctx, rows, fargs, 6, nullptr, 1,
                const_cast<char *>("ggml_internal_cache_fill"));
        const int64_t addr_k = (intptr_t) layer.k->data;
        const int64_t addr_v = (intptr_t) layer.v->data;
        memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS],     &addr_k, sizeof(addr_k));
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1; // the cache rows are dimension 1
        memcpy(&fill->op_params[GGML_INTERNAL_OP_PARAMS + 3], &addr_v, sizeof(addr_v));
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 5] = 2; // miss pairs in src[1], count in the clock
        fill->op_params[GGML_INTERNAL_OP_PARAMS + 6] = temp != nullptr ? (int32_t) tiered_cache_rows : 0;

        return ggml_view_2d(ctx, fill, n_res, n_group, n_res*sizeof(int32_t), 0);
    }

    GGML_ASSERT(n + n_group <= tiered_stg_rows); // one sentinel row per group slice

    // one fill for K and V: the list is just the host rows in staging order (the staging row is
    // the list position), so no identity column has to be built per chunk. the host tensors are
    // not graph inputs, the scheduler would copy them whole: the fill op takes the host addresses
    // in its params and reads the rows itself (ggml_internal_cache_fill, as in the MoE cache).
    // deps are graph edges only, for work the fill must follow but does not read: the cache
    // writes of this layer and the previous attention over the shared staging
    // the caller hands over a private cont of this chunk's list, see build_attn_qsa for why
    // the chunks do not share one cont of the whole list
    GGML_ASSERT(ggml_is_contiguous(sel_rows));
    ggml_tensor * fills = ggml_reshape_2d(ctx, sel_rows, n, 1);

    ggml_tensor * args[6] = { layer.k_stg, layer.v_stg, nullptr, nullptr, nullptr, nullptr };
    for (int i = 0; i < n_deps; ++i) {
        args[2 + i] = deps[i];
    }
    ggml_tensor * res = ggml_custom_inplace(ctx, fills, args, 2 + n_deps, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_fill"));
    const int64_t addr_k = (intptr_t) layer.k->data;
    const int64_t addr_v = (intptr_t) layer.v->data;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS],     &addr_k, sizeof(addr_k));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1; // the cache rows are dimension 1
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 3], &addr_v, sizeof(addr_v));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = 1; // identity dst rows, second host/dst pair in src[2]
    res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) n_res; // list length per staging slice

    // live entries come back as rows 1..n_res of their group slice, padding stays -1
    return ggml_view_2d(ctx, res, n_res, n_group, n_res*sizeof(int32_t), 0);
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

// tiered write of new rows into the host cache, see ggml_internal_cache_scatter
// cur must already be in the cache type: the scatter copies raw rows, unlike set_rows it does not convert
// stg is an ordering/placement dep only: it pins the CUDA-only op to the device backend (see the
// weights usage on the staging buffer), the scatter does not read it
// with the staging cache the scatter also writes the device slot of a cell that is staged,
// so the cached row never goes stale when a cell is overwritten. the cache state tensors
// follow the placement dep: slot_of_cell, clock, k cache, v cache (null without the cache)
struct tiered_cache_state {
    ggml_tensor * slot_of_cell = nullptr;
    ggml_tensor * clock        = nullptr;
    ggml_tensor * k_stg        = nullptr;
    ggml_tensor * v_stg        = nullptr;
    int32_t       cache_rows   = 0;
    int32_t       enc_rows     = 0; // slot_of_cell encoding range, see get_tiered_enc_rows
};
// both resolves maintain slot_of_cell, so the scatter always finds the staged slot
// through it, whichever resolve placed the row

static ggml_tensor * build_tiered_scatter(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * idxs, ggml_tensor * host, ggml_tensor * stg,
        const tiered_cache_state & cache = {}, bool quant_q8_0 = false) {
    ggml_tensor * args[] = { idxs, stg, cache.slot_of_cell, cache.clock, cache.k_stg, cache.v_stg };
    const int n_args = cache.slot_of_cell != nullptr ? 6 : 2;
    ggml_tensor * res = ggml_custom_inplace(ctx, cur, args, n_args, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_scatter"));
    const int64_t addr = (intptr_t) host->data;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], &addr, sizeof(addr));
    if (cache.slot_of_cell != nullptr) {
        res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = cache.cache_rows; // update the staged slot
        res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = cache.enc_rows;
    }
    if (quant_q8_0) {
        res->op_params[GGML_INTERNAL_OP_PARAMS + 6] = 1; // F32 rows in, q8_0 host rows out
    }
    return res;
}

// K and V in one scatter launch: same idxs, second host address in the params, v rows as src[2]
static ggml_tensor * build_tiered_scatter2(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor * idxs, ggml_tensor * host_k, ggml_tensor * host_v, ggml_tensor * stg,
        const tiered_cache_state & cache = {}) {
    ggml_tensor * args[] = { idxs, v_cur, stg, cache.slot_of_cell, cache.clock, cache.k_stg, cache.v_stg };
    const int n_args = cache.slot_of_cell != nullptr ? 7 : 3;
    ggml_tensor * res = ggml_custom_inplace(ctx, k_cur, args, n_args, nullptr, 1,
            const_cast<char *>("ggml_internal_cache_scatter"));
    const int64_t addr_k = (intptr_t) host_k->data;
    const int64_t addr_v = (intptr_t) host_v->data;
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS],     &addr_k, sizeof(addr_k));
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS + 2], &addr_v, sizeof(addr_v));
    res->op_params[GGML_INTERNAL_OP_PARAMS + 4] = 1; // second src/host pair
    if (cache.slot_of_cell != nullptr) {
        res->op_params[GGML_INTERNAL_OP_PARAMS + 5] = cache.cache_rows; // update the staged slots
        res->op_params[GGML_INTERNAL_OP_PARAMS + 7] = cache.enc_rows;
    }
    return res;
}

ggml_tensor * llama_kv_cache::cpy_kv_tiered(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * v_cur,
        ggml_tensor * idxs, int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);
    ggml_tensor * k = layers[ikv].k;
    ggml_tensor * v = layers[ikv].v;
    GGML_ASSERT(layers[ikv].tiered && layers[ikv].k_stg != nullptr && layers[ikv].v_stg != nullptr && !v_trans);

    const int64_t n_tokens = k_cur->ne[2];
    GGML_ASSERT(v_cur->ne[2] == n_tokens);
    GGML_ASSERT(ggml_row_size(k_cur->type, k_cur->ne[0]) == k_cur->nb[1]);
    GGML_ASSERT(ggml_row_size(v_cur->type, v_cur->ne[0]) == v_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, k_cur->ne[0]*k_cur->ne[1], n_tokens, k_cur->nb[2], 0);
    v_cur = ggml_view_2d(ctx, v_cur, v_cur->ne[0]*v_cur->ne[1], n_tokens, v_cur->nb[2], 0);
    if (k_cur->type != k->type) {
        k_cur = ggml_cpy(ctx, k_cur, ggml_new_tensor_2d(ctx, k->type, k_cur->ne[0], n_tokens));
    }
    if (v_cur->type != v->type) {
        v_cur = ggml_cpy(ctx, v_cur, ggml_new_tensor_2d(ctx, v->type, v_cur->ne[0], n_tokens));
    }
    const auto & layer = layers[ikv];
    return build_tiered_scatter2(ctx, k_cur, v_cur, idxs, k, v, layer.k_stg,
            { layer.cache_slot_of_cell, layer.cache_clock, layer.k_stg, layer.v_stg, (int32_t) tiered_cache_rows, (int32_t) get_tiered_enc_rows() });
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    if (indexer_split) {
        // k_cur packs raw | pooled, only the raw half is stored, in pinned host memory.
        // the pooled half is written by scatter_pooled when the pool forms
        GGML_ASSERT(n_embd_gqa == 2*k->ne[0]);
        k_cur = ggml_view_2d(ctx, k_cur, k->ne[0], n_tokens, k_cur->nb[1], 0);
        if (k_cur->type == GGML_TYPE_F32 && k->type == GGML_TYPE_Q8_0 && k->ne[0] == 128) {
            // quantize in the scatter kernel, no separate cpy node
            return build_tiered_scatter(ctx, k_cur, k_idxs, k, layers[ikv].k_stg, {}, true);
        }
        if (k_cur->type != k->type) {
            k_cur = ggml_cpy(ctx, k_cur, ggml_new_tensor_2d(ctx, k->type, k->ne[0], n_tokens));
        } else {
            k_cur = ggml_cont(ctx, k_cur);
        }
        return build_tiered_scatter(ctx, k_cur, k_idxs, k, layers[ikv].k_stg);
    }

    if (layers[ikv].tiered) {
        if (k_cur->type != k->type) {
            ggml_tensor * k_q = ggml_new_tensor_2d(ctx, k->type, n_embd_gqa, n_tokens);
            k_cur = ggml_cpy(ctx, k_cur, k_q);
        }
        const auto & layer = layers[ikv];
        return build_tiered_scatter(ctx, k_cur, k_idxs, k, layer.k_stg,
                { layer.cache_slot_of_cell, layer.cache_clock, layer.k_stg, nullptr, (int32_t) tiered_cache_rows, (int32_t) get_tiered_enc_rows() });
    }

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (layers[ikv].tiered && layers[ikv].v_stg != nullptr) {
            if (v_cur->type != v->type) {
                ggml_tensor * v_q = ggml_new_tensor_2d(ctx, v->type, n_embd_gqa, n_tokens);
                v_cur = ggml_cpy(ctx, v_cur, v_q);
            }
            const auto & layer = layers[ikv];
            return build_tiered_scatter(ctx, v_cur, v_idxs, v, layer.v_stg,
                    { layer.cache_slot_of_cell, layer.cache_clock, nullptr, layer.v_stg, (int32_t) tiered_cache_rows, (int32_t) get_tiered_enc_rows() });
        }

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    // the idxs stay unallocated when the graph does not reference them (e.g. the tiered
    // K/V scatter writes both caches through k_idxs alone, leaving v_idxs unused)
    if (dst->buffer == nullptr) {
        return;
    }

    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    // see set_input_k_idxs: unallocated means the graph does not reference the idxs
    if (dst->buffer == nullptr) {
        return;
    }

    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    tiered_cache_invalidate();
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, k->ne[0]); // indexer split stores the raw half only
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, k->ne[0]);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    tiered_cache_invalidate();

    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, k->ne[0]);

        if (is_contiguous) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

bool llama_kv_cache_context::is_tiered(int32_t il) const {
    return kv->is_tiered(il);
}

uint32_t llama_kv_cache_context::get_tiered_stg_rows() const {
    return kv->get_tiered_stg_rows();
}

uint32_t llama_kv_cache_context::get_tiered_cache_rows() const {
    return kv->get_tiered_cache_rows();
}

uint32_t llama_kv_cache_context::get_tiered_ovf_rows() const {
    return kv->get_tiered_ovf_rows();
}

llama_kv_cache::tiered_temp llama_kv_cache_context::build_tiered_temp(ggml_context * ctx, int32_t il) const {
    return kv->build_tiered_temp(ctx, il);
}

ggml_tensor * llama_kv_cache_context::get_k_tiered(ggml_context * ctx, int32_t il, int64_t n_res, int64_t n_chunk,
        ggml_tensor * temp) const {
    return kv->get_k_tiered(ctx, il, n_res, n_chunk, temp);
}

ggml_tensor * llama_kv_cache_context::get_v_tiered(ggml_context * ctx, int32_t il, int64_t n_res, int64_t n_chunk,
        ggml_tensor * temp) const {
    return kv->get_v_tiered(ctx, il, n_res, n_chunk, temp);
}

ggml_tensor * llama_kv_cache_context::build_tiered_fill(ggml_context * ctx, ggml_tensor * sel_rows, int32_t il,
        ggml_tensor ** deps, int n_deps, const llama_kv_cache::tiered_temp * temp) const {
    return kv->build_tiered_fill(ctx, sel_rows, il, deps, n_deps, temp);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_kv_tiered(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * v_cur, ggml_tensor * idxs, int32_t il) const {
    return kv->cpy_kv_tiered(ctx, k_cur, v_cur, idxs, il);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
