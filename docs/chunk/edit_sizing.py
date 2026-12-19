#!/usr/bin/env python3
def sub(path, old, new):
    s=open(path).read(); assert s.count(old)==1,(path,s.count(old),old[:70])
    open(path,"w").write(s.replace(old,new)); print("edited",path,old[:60].replace("\n"," "))
p="src/llama-kv-cache.cpp"
sub(p,"const int64_t n_rows = 1 + 2*(int64_t) tiered_cache_rows;",
      "const int64_t n_rows = 1 + (int64_t) get_tiered_enc_rows();")
sub(p,"""        // overflow rows past the slots: the temporary staging of a grouped chunk has
        // tiered_ovf_rows of them, the layer cache itself has cache_rows
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) (temp != nullptr ? tiered_ovf_rows : tiered_cache_rows);""",
"""        // overflow rows past the slots: the temporary staging of a grouped chunk has
        // tiered_ovf_rows of them; the layer cache is sized to enc_rows, so the
        // non-temp path gets the same overflow area (at least cache_rows)
        rows->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) (temp != nullptr ? tiered_ovf_rows :
                std::max(tiered_ovf_rows, tiered_cache_rows));""")
print("SIZING_OK")
