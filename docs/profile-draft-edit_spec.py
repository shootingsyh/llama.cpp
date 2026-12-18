#!/usr/bin/env python3
# Profile instrumentation for draft 2ms split (2026-12-18).
# Applied on top of probe-nokv-combined.patch tree. Env LLAMA_MTP_TIMING=1 prints.
import sys
p = "common/speculative.cpp"
s = open(p).read()
def rep(old, new, n=1):
    global s
    assert s.count(old) >= n, "ANCHOR MISSING: " + old[:120]
    s = s.replace(old, new, n)

# A. nvtx weak symbols at file scope
rep('#include "speculative.h"\n#include <cstdlib>\n',
    '#include "speculative.h"\n#include <cstdlib>\n'
    'extern "C" {\n'
    '__attribute__((weak)) int nvtxRangePushA(const char *);\n'
    '__attribute__((weak)) int nvtxRangePop();\n'
    '}\n'
    'static inline void prof_nvtx_push(const char * n) { if (nvtxRangePushA) nvtxRangePushA(n); }\n'
    'static inline void prof_nvtx_pop() { if (nvtxRangePop) nvtxRangePop(); }\n')

# B. sub-timers + span helper after tm_guard
rep('    };\n\n    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)',
    '    };\n'
    '    double tm_s0_proc = 0, tm_s0_sync = 0, tm_s1_proc = 0, tm_s1_sync = 0;\n'
    '    double tm_proc_decode = 0, tm_proc_fetch = 0, tm_accept_ms = 0;\n'
    '    int64_t tm_accept_calls = 0;\n'
    '    static double tm_now_ms() {\n'
    '        return std::chrono::duration<double, std::milli>(\n'
    '                std::chrono::steady_clock::now().time_since_epoch()).count();\n'
    '    }\n'
    '    struct tm_span {\n'
    '        double * acc; double t0;\n'
    '        tm_span(double * a, const char * nv) : acc(a), t0(tm_now_ms()) { prof_nvtx_push(nv); }\n'
    '        ~tm_span() { prof_nvtx_pop(); if (acc) *acc += tm_now_ms() - t0; }\n'
    '    };\n'
    '\n    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)')

# C. richer periodic print
rep('''                    SPC_INF("mtp-timing: draft_calls=%" PRId64 " draft_ms_avg=%.3f process_calls=%" PRId64 " process_ms_avg=%.3f\\n",
                            self->tm_draft_calls, self->tm_draft_ms / (double) self->tm_draft_calls,
                            self->tm_process_calls,
                            self->tm_process_calls ? self->tm_process_ms / (double) self->tm_process_calls : 0.0);''',
    '''                    const double dc = (double) self->tm_draft_calls;
                    const double pc = self->tm_process_calls ? (double) self->tm_process_calls : 1.0;
                    SPC_INF("mtp-timing: draft_calls=%" PRId64 " draft_ms_avg=%.3f s0_proc=%.3f s0_sync=%.3f s1_proc=%.3f s1_sync=%.3f process_calls=%" PRId64 " process_ms_avg=%.3f proc_decode=%.3f proc_fetch=%.3f accept_calls=%" PRId64 " accept_ms_avg=%.4f\\n",
                            self->tm_draft_calls, self->tm_draft_ms / dc,
                            self->tm_s0_proc / dc, self->tm_s0_sync / dc,
                            self->tm_s1_proc / dc, self->tm_s1_sync / dc,
                            self->tm_process_calls, self->tm_process_ms / pc,
                            self->tm_proc_decode / pc, self->tm_proc_fetch / pc,
                            self->tm_accept_calls,
                            self->tm_accept_calls ? self->tm_accept_ms / (double) self->tm_accept_calls : 0.0);''')

# D. nvtx whole process/draft
rep('        tm_guard tm{this, false, batch_in.size() <= 8, std::chrono::steady_clock::now()};',
    '        tm_guard tm{this, false, batch_in.size() <= 8, std::chrono::steady_clock::now()};\n'
    '        tm_span tm_nv{nullptr, batch_in.size() <= 8 ? "mtp_process" : "mtp_process_big"};')
rep('        tm_guard tm{this, true, true, std::chrono::steady_clock::now()};',
    '        tm_guard tm{this, true, true, std::chrono::steady_clock::now()};\n'
    '        tm_span tm_nv{nullptr, "mtp_draft"};')

# E. process: h fetch sync, catch-up decode, tail fetch
rep('            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);',
    '            const float * h_tgt;\n'
    '            { tm_span sp{batch_in.size() <= 8 ? &tm_proc_fetch : nullptr, "mtp_proc_hfetch"};\n'
    '              h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt); }')
rep('                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());',
    '                int32_t rc;\n'
    '                { tm_span sp{batch_in.size() <= 8 ? &tm_proc_decode : nullptr, "mtp_proc_decode"};\n'
    '                  rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()); }')
rep('''        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {''',
    '''        { tm_span sp_fetch{batch_in.size() <= 8 ? &tm_proc_fetch : nullptr, "mtp_proc_fetch"};
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {''')
rep('''            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;''',
    '''            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }
        } // sp_fetch

        return true;''')

# F. head draft step0/step1
rep('''                batch.set_embd_state(idx0, { pending_h[seq_id].data(), 1, (size_t) n_embd });
                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) continue;
                const float * cur0p = llama_get_embeddings_nextn_ith(ctx_dft, idx0); // cur0 packed in first n_cur dims
                if (!cur0p) continue;
                std::vector<float> cur0(cur0p, cur0p + n_cur);''',
    '''                batch.set_embd_state(idx0, { pending_h[seq_id].data(), 1, (size_t) n_embd });
                { tm_span sp{&tm_s0_proc, "mtp_s0_proc"};
                  if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) continue; }
                std::vector<float> cur0;
                { tm_span sp{&tm_s0_sync, "mtp_s0_sync"};
                  const float * cur0p = llama_get_embeddings_nextn_ith(ctx_dft, idx0);
                  if (!cur0p) continue;
                  cur0.assign(cur0p, cur0p + n_cur); }''')
rep('''                if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) continue;
                for (int32_t idx : { i1, i2 }) {''',
    '''                { tm_span sp{&tm_s1_proc, "mtp_s1_proc"};
                  if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) continue; }
                { tm_span sp{&tm_s1_sync, "mtp_s1_sync"};
                for (int32_t idx : { i1, i2 }) {''')
rep('''                    const llama_token id = (llama_token) packed[0];
                    if (getenv("LLAMA_MTP_HEAD_DEBUG")) {
                        fprintf(stderr, "head draft seq=%d pos=%d row=%d tok=%d\\n", seq_id, dp.pos0, idx, id);
                    }
                    dp.result->push_back(id);
                }
                if (dp.result->size() < (size_t) params.n_min) dp.result->clear();''',
    '''                    const llama_token id = (llama_token) packed[0];
                    if (getenv("LLAMA_MTP_HEAD_DEBUG")) {
                        fprintf(stderr, "head draft seq=%d pos=%d row=%d tok=%d\\n", seq_id, dp.pos0, idx, id);
                    }
                    dp.result->push_back(id);
                }
                } // s1_sync
                if (dp.result->size() < (size_t) params.n_min) dp.result->clear();''')

# G. base draft: step proc -> s0_proc, sample+sync -> s1_sync
rep('            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());',
    '            int ret;\n'
    '            { tm_span sp{&tm_s0_proc, "mtp_base_step_proc"};\n'
    '              ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()); }')
rep('''                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);''',
    '''                llama_token id_sampled; const float * h_row;
                { tm_span sp{&tm_s1_sync, "mtp_base_sample_sync"};
                  id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                  h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]); }''')

# H. accept
rep('''    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];''',
    '''    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        tm_span sp{&tm_accept_ms, "mtp_accept"}; tm_accept_calls++;
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];''')

open(p, "w").write(s)
print("EDIT_OK")
