#!/usr/bin/env python3
def sub(path, old, new):
    s=open(path).read(); assert s.count(old)==1,(path,s.count(old),old[:70])
    open(path,"w").write(s.replace(old,new)); print("edited",path,old[:60].replace("\n"," "))
p="src/models/qwen4exp.cpp"
sub(p,"""            // grouped (prefill) chunks stage into the temporary staging pair with a large
            // overflow area, so 16 groups fit without reading the sentinel; decode lists
            // (n_group == 1) and chunks of at most 4 groups keep the layer cache directly
            int64_t chunk_max = mctx_cur->get_tiered_cache_rows() > 0 ? 16 :""",
"""            // grouped (prefill) chunks stage into the temporary staging pair with a large
            // overflow area. 8 groups is the default: at 16 groups the chunk distinct
            // count passes the staging capacity on long prompts (128k: ~0.5M sentinel
            // entries) and the trajectory stays nondeterministic even when no entry
            // overflows at 32k; at 8 groups the distinct count fits the staging at
            // 128k and two runs are bit-identical (with the resolve retry pass for
            // attempts-exhausted entries, see ggml_internal_cache_resolve). decode
            // lists (n_group == 1) and chunks of at most 4 groups keep the layer
            // cache directly
            int64_t chunk_max = mctx_cur->get_tiered_cache_rows() > 0 ? 8 :""")
p="src/llama-kv-cache.cpp"
sub(p,"""            // grouped prefill chunks stage into a temporary staging pair with this many
            // overflow rows past the cache slots, so a 16-group chunk (128 tokens) does
            // not run past the staging and read the sentinel. one pair is shared by the""",
"""            // grouped prefill chunks stage into a temporary staging pair with this many
            // overflow rows past the cache slots, so an 8-group chunk (64 tokens, the
            // default) does not run past the staging and read the sentinel. one pair
            // is shared by the""")
sub(p,"""                // a grouped chunk is 16 groups of 8 tokens, each token selecting at most
                // indexer_top_k + kpool cells, so its distinct live cells are bounded by
                // 128*(top_k + kpool). the resolve can stage at most slots + overflow of
                // them (hits already in slots included, overflow rows are per entry, not
                // deduplicated); past that the excess reads the zero sentinel. warn at
                // construction, where the numbers are known, instead of only counting it
                // at resolve time. the bound is loose: selections overlap heavily, so the
                // measured overflow demand of a 16-group chunk is far below it
                const uint64_t distinct_max = 128ull*(hparams.indexer_top_k + hparams.indexer_kpool);""",
"""                // a grouped chunk is 8 groups of 8 tokens by default, each token
                // selecting at most indexer_top_k + kpool cells, so its distinct live
                // cells are bounded by 64*(top_k + kpool). the resolve can stage at
                // most slots + overflow of them (hits already in slots included,
                // overflow rows are per entry, not deduplicated); past that the excess
                // reads the zero sentinel. warn at construction, where the numbers are
                // known, instead of only counting it at resolve time. the bound is
                // loose: selections overlap heavily, and the measured distinct count
                // of an 8-group chunk fits the default staging even at 128k context
                const uint64_t distinct_max = 64ull*(hparams.indexer_top_k + hparams.indexer_kpool);""")
print("DEFAULT8_OK")
