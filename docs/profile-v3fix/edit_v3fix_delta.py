#!/usr/bin/env python3
# Transform probe-nokv-combined tree (v1 head + timing + probe, env-gated)
# into D2H v3fix semantics (fork qwen4-special 03956e53): head draft rows
# output=false, ctx_dft nextn unmasked in head mode, head_small flat readout,
# fake logits only for head_small (large catch-up: real lm_head, 0 output rows).
# Run from repo root after applying probe-nokv-combined.patch, before edit_spec.py.

def load(p):
    return open(p).read()

def rep(s, old, new, n=1):
    assert s.count(old) >= n, "ANCHOR MISSING: " + old[:140]
    return s.replace(old, new, n)

# --- common/speculative.cpp ---
p = "common/speculative.cpp"
s = load(p)
s = rep(s,
    "llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);\n"
    "        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);",
    "llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);\n"
    '        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !getenv("LLAMA_MTP_HEAD_FILE"));')
# head-mode draft rows only: replace first occurrences after the head-mode marker
mark = s.index("// hidden-only head mode")
head, tail = s[:mark], s[mark:]
tail = rep(tail,
    "const int32_t idx0 = batch.add(dp.id_last, dp.pos0, seq_id, true);",
    "const int32_t idx0 = batch.add(dp.id_last, dp.pos0, seq_id, false);")
tail = rep(tail,
    "const int32_t i1 = batch.add_embd({ cur0.data(), 1, (size_t) n_cur }, &pos1, seq_id, true);",
    "const int32_t i1 = batch.add_embd({ cur0.data(), 1, (size_t) n_cur }, &pos1, seq_id, false);")
tail = rep(tail,
    "const int32_t i2 = batch.add_embd({ cur0.data(), 1, (size_t) n_cur }, &pos2, seq_id, true);",
    "const int32_t i2 = batch.add_embd({ cur0.data(), 1, (size_t) n_cur }, &pos2, seq_id, false);")
open(p, "w").write(head + tail)

# --- src/models/qwen4exp.cpp ---
p = "src/models/qwen4exp.cpp"
s_full = load(p)
mark = s_full.index("llama_model_qwen4exp::graph_mtp::graph_mtp")
s_head, s = s_full[:mark], s_full[mark:]
s = rep(s,
    "    ggml_tensor * inp_out_ids = build_inp_out_ids();",
    "    // head mode small batches read cur0 from flat (all rows, output=false):\n"
    "    // skip out_ids entirely, else the unreachable input is never allocated\n"
    '    ggml_tensor * inp_out_ids = (getenv("LLAMA_MTP_HEAD_FILE") && !hw_b && n_tokens <= 64)\n'
    "        ? nullptr : build_inp_out_ids();")
s = rep(s,
    "    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),",
    '    const bool head_small = getenv("LLAMA_MTP_HEAD_FILE") && !hw_b && n_tokens <= 64;\n'
    "    ggml_tensor * head_in = head_small ? flat : flat_out;\n"
    "    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, head_in, n_embd, hc, head_in->ne[1]),")
s = rep(s,
    '    if (getenv("LLAMA_MTP_HEAD_FILE") && !hw_b) {\n'
    "        // pack cur0 into the first n_embd dims of t_h_nextn for host readout\n"
    "        // (draft h_nextn is otherwise unused in head mode)\n"
    "        ggml_tensor * rest = ggml_view_2d(ctx0, flat_out, n_embd*(hc-1), flat_out->ne[1],\n"
    "                                          flat_out->nb[1], n_embd*sizeof(float));",
    "    if (head_small) {\n"
    "        // pack cur0 into the first n_embd dims of t_h_nextn for host readout\n"
    "        // (draft h_nextn is otherwise unused in head mode; rows are unmasked)\n"
    "        ggml_tensor * rest = ggml_view_2d(ctx0, flat, n_embd*(hc-1), flat->ne[1],\n"
    "                                          flat->nb[1], n_embd*sizeof(float));")
s = rep(s,
    '    } else if (getenv("LLAMA_MTP_HEAD_FILE") || getenv("LLAMA_MTP_HEAD_FILE_B")) {',
    "    } else if (head_small) {\n"
    "        // fake logits only where inp_out_ids was skipped (v3fix 03956e53);\n"
    "        // large catch-up keeps real lm_head over flat_out, 0 output rows")
open(p, "w").write(s_head + s)
print("DELTA_OK")
