#!/usr/bin/env python3
p="src/models/qwen4exp.cpp"; s=open(p).read()
old="""            const bool use_temp = mctx_cur->get_tiered_cache_rows() > 0 &&
                    mctx_cur->get_tiered_ovf_rows() > 0 && n_group > 1 && chunk_max > 4;"""
new="""            const bool use_temp = mctx_cur->get_tiered_cache_rows() > 0 &&
                    mctx_cur->get_tiered_ovf_rows() > 0 && n_group > 1;"""
assert s.count(old)==1, s.count(old)
open(p,"w").write(s.replace(old,new)); print("TEMPFORCE_OK")
