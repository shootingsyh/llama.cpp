#!/usr/bin/env python3
import sys
def sub(path, old, new, cnt=1):
    s=open(path).read()
    assert s.count(old)==cnt, (path, s.count(old), old[:80])
    open(path,"w").write(s.replace(old,new))
    print("edited",path,old[:60].replace("\n"," "))
# clock 8 -> 16
sub("src/llama-kv-cache.cpp",
 "cache_clock        = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, 8);",
 "cache_clock        = ggml_new_tensor_1d(ctx_dev, GGML_TYPE_I32, 16);")
p="ggml/src/ggml-cuda/internal-ops.cu"
s=open(p).read()
# non-SA resolve: first three clock[4] sites in order c>=kv, oi past, attempts
# do contextual replacements
sub(p, """        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            continue;
        }

        // overflow claim marker""",
"""        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            atomicAdd(&clock[8], 1);
            continue;
        }

        // overflow claim marker""")
sub(p, """                    atomicExch(&slot_of_cell[c], v); // restore, duplicates retry and count too
                    list[i] = -1; // past the overflow rows too: read the sentinel, count it
                    atomicAdd(&clock[4], 1);""",
"""                    atomicExch(&slot_of_cell[c], v); // restore, duplicates retry and count too
                    list[i] = -1; // past the overflow rows too: read the sentinel, count it
                    atomicAdd(&clock[4], 1);
                    atomicAdd(&clock[9], 1);""")
sub(p, """        if (!done) {
            list[i] = -1; // attempts exhausted: read the sentinel, count it
            atomicAdd(&clock[4], 1);""",
"""        if (!done) {
            list[i] = -1; // attempts exhausted: read the sentinel, count it
            atomicAdd(&clock[4], 1);
            atomicAdd(&clock[10], 1);""")
# SA sites
sub(p, """        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            continue;
        }
        const int want""",
"""        if (c >= kv_size) {
            list[i] = -1;
            atomicAdd(&clock[4], 1);
            atomicAdd(&clock[11], 1);
            continue;
        }
        const int want""")
sub(p, """            } else {
                list[i] = -1;
                atomicAdd(&clock[4], 1);
            }""",
"""            } else {
                list[i] = -1;
                atomicAdd(&clock[4], 1);
                atomicAdd(&clock[12], 1);
            }""")
# stats readout: widen now and print reasons in warn
sub(p, "int32_t now[8] = {};", "int32_t now[16] = {};")
sub(p, """                    GGML_LOG_WARN("tiered cache:  %lld entries overflowed past the staging rows "
                            "and read the zero sentinel (cache_rows too small for the chunk distinct count)\\n",
                            (long long) overflow);""",
"""                    GGML_LOG_WARN("tiered cache:  %lld entries overflowed past the staging rows "
                            "and read the zero sentinel (cache_rows too small for the chunk distinct count) "
                            "reasons_cum c_ge_kv=%d oi_past=%d attempts=%d sa_c_ge=%d sa_oi_past=%d\\n",
                            (long long) overflow, now[8], now[9], now[10], now[11], now[12]);""")
print("REASONS_PATCH_OK")
