#!/usr/bin/env python3
# Add draft-logit top1/top2 margin to the v1 head draft debug line.
import sys
path = sys.argv[1]
src = open(path).read()
old = '''                    if (getenv("LLAMA_MTP_HEAD_DEBUG")) {
                        fprintf(stderr, "head draft seq=%d pos=%d row=%d tok=%d\\n", seq_id, dp.pos0, idx, id);
                    }'''
new = '''                    if (getenv("LLAMA_MTP_HEAD_DEBUG")) {
                        const float * dlogits = llama_get_logits_ith(ctx_dft, idx);
                        float dl1 = -1e30f, dl2 = -1e30f; int dtop1 = -1;
                        if (dlogits) {
                            const int nv = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_dft)));
                            for (int t = 0; t < nv; t++) {
                                if (dlogits[t] > dl1) { dl2 = dl1; dl1 = dlogits[t]; dtop1 = t; }
                                else if (dlogits[t] > dl2) { dl2 = dlogits[t]; }
                            }
                        }
                        fprintf(stderr, "head draft seq=%d pos=%d row=%d tok=%d dtop1=%d dl1=%.9g dl2=%.9g dmargin=%.9g\\n",
                                seq_id, dp.pos0, idx, id, dtop1, (double) dl1, (double) dl2, (double) (dl1 - dl2));
                    }'''
assert src.count(old) == 1, src.count(old)
open(path, "w").write(src.replace(old, new))
print("EDIT_OK")
