#!/usr/bin/env python3
def sub(path, old, new):
    s=open(path).read(); assert s.count(old)==1,(path,s.count(old),old[:70])
    open(path,"w").write(s.replace(old,new)); print("edited",path,old[:60].replace("\n"," "))
p="src/llama-kv-cache.cpp"
sub(p,"""            // grouped prefill chunks stage into a temporary staging pair with this many
            // overflow rows past the cache slots, so an 8-group chunk (64 tokens, the
            // default) does not run past the staging and read the sentinel. one pair
            // is shared by the
            // layers and chunks, which attend one after another; decode keeps the layer
            // cache and its cache_rows overflow rows
            const char * env_ovf = getenv("LLAMA_KV_TIERED_OVF_ROWS");
            tiered_ovf_rows = env_ovf != nullptr ? (uint32_t) std::max(0, atoi(env_ovf)) : 6*tiered_cache_rows;""",
"""            // grouped prefill chunks stage into a temporary staging pair with this many
            // overflow rows past the cache slots. the default sizes slots + overflow
            // past the distinct bound of an 8-group chunk (64 tokens, the default):
            // 64*(top_k + kpool) = 131328 at top_k 2048, so capacity overflow cannot
            // happen at any context length. 6*cache_rows (57344 total) fit 128k
            // (measured staged max 52565) but not 256k, where the chunk distinct
            // count reaches the capacity and excess entries read the sentinel again.
            // one pair is shared by the layers and chunks, which attend one after
            // another; decode keeps the layer cache and its cache_rows overflow rows
            const char * env_ovf = getenv("LLAMA_KV_TIERED_OVF_ROWS");
            tiered_ovf_rows = env_ovf != nullptr ? (uint32_t) std::max(0, atoi(env_ovf)) : 16*tiered_cache_rows;""")
sub(p,"""                // a grouped chunk is 8 groups of 8 tokens by default, each token
                // selecting at most indexer_top_k + kpool cells, so its distinct live
                // cells are bounded by 64*(top_k + kpool). the resolve can stage at
                // most slots + overflow of them (hits already in slots included,
                // overflow rows are per entry, not deduplicated); past that the excess
                // reads the zero sentinel. warn at construction, where the numbers are
                // known, instead of only counting it at resolve time. the bound is
                // loose: selections overlap heavily, and the measured distinct count
                // of an 8-group chunk fits the default staging even at 128k context""",
"""                // a grouped chunk is 8 groups of 8 tokens by default, each token
                // selecting at most indexer_top_k + kpool cells, so its distinct live
                // cells are bounded by 64*(top_k + kpool). the resolve stages at most
                // slots + overflow distinct cells (overflow rows are per distinct
                // cell: duplicates hit the winner's row; the overflow counter is per
                // entry, so one unstaged cell counts once per duplicate entry); past
                // that the excess entries read the zero sentinel. the default
                // overflow sizing keeps capacity past this bound, so the warning
                // fires only when env shrinks the staging. warn at construction,
                // where the numbers are known, instead of only counting at resolve""")
print("OVF16_OK")
