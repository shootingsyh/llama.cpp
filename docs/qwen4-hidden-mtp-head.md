# Qwen4 hidden-only MTP head (experimental, qwen4-special)

Replaces the second blk40 draft step of `--spec-type draft-mtp --spec-draft-n-max 2`
with a small trained MLP head `f(cur0) -> cur1` that takes no token embedding
input: step0 runs blk40 once, then `[cur0, f(cur0)]` share one lm_head read in a
single verify-style draft batch (argmax ids are packed into `t_h_nextn` row heads,
so no full-logits D2H). Without the env var below, behavior is unchanged.

## Enabling / weights

Weights are **not in git** (67 MB flat binary). Point the env var at the file:

```
LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_stageA_scratch.bin
```

- `headA_stageA_scratch.bin` — scratch-trained head (preferred, see numbers below),
  md5 `745944b9df66a248a2201385e8e5bde1`, 67,117,072 bytes.
- `headA_stageA_ft.bin` — fine-tuned-init variant, md5 `985c256ebb7c666457c3cc0909c72b27`.
- Format: magic `HMTP`, u32 blocks/hidden/dim, then per block F16
  `norm[dim]`, `up[dim,hidden]`, `down[hidden,dim]` (export_head.py output;
  loader in `src/models/qwen4exp.cpp`, `mtp_head_load`). Loaded once into a
  static ggml context on the output tensor's buffer type.
- `LLAMA_MTP_HEAD_FILE_B` selects the variant-B path (head imputes `emb(d1)`,
  blk40 still runs as step1); `LLAMA_MTP_HEAD_DEBUG` prints draft ids.
- Default head mode is **v1** (masked ctx_dft nextn, output=true draft rows).
  The D2H v3 path is archived opt-in only: `LLAMA_MTP_HEAD_D2H=1` re-enables
  output=false head rows + unmasked ctx_dft; unset or `0` keeps v1. See the
  closure note at the end for why.

Training (Stage A, 2026-12-17): 3.67M draft-cur samples self-distilled from
WikiText + source code seeds, mixed prompt lengths 1k–32k, 4 epochs.
Offline p_pos1cond ~0.61 at 32k (break-even ~0.44). Seed corpus overlaps the
WikiText/code test slices, so out-of-distribution generalization is verified
separately after landing (commit-first rule); results appended here later.

## Measured (B1, 2026-12-17)

tiered+split, pool 262144, parallel 4, greedy seed 42, 32k prompts
(wikiA400k / wikiB900k / code5M) x 2048 tokens aggregated:

| variant | acceptance | mean_len | ms/round | decode tok/s |
|---|---|---|---|---|
| base1   | 0.792 | 2.585 | 12.69 | 203.8 |
| FT      | 0.797 | 2.597 | 11.80 | 220.1 |
| scratch | 0.816 | 2.633 | 11.70 | 225.0 |
| base2   | 0.772 | 2.546 | 12.22 | 208.3 |

short128 output hash identical across variants (`94c3845dadd4a038`).

## Out-of-distribution check (2026-12-17, after landing)

Same ABAB setup, 32k prompts x 2048 from corpora never used as seeds:
Honglou Meng (Chinese fiction), Pride and Prejudice (English fiction),
GSM8K (math). Run on the v1 integration build (see D2H note below).

| variant | acceptance | mean_len | ms/round | decode tok/s |
|---|---|---|---|---|
| base1   | 0.441 | 1.883 | 12.46 | 151.1 |
| scratch | 0.403 | 1.808 | 12.16 | 148.6 |
| FT      | 0.391 | 1.783 | 12.09 | 147.5 |
| base2   | 0.458 | 1.918 | 12.66 | 151.5 |

Verdict: the head's advantage does not generalize OOD. Rounds stay cheaper
(-0.3..-0.5 ms) but acceptance drops below base (base itself collapses from
~0.78 in-distribution to ~0.45 OOD), so decode ends ~2% under base. Per
prompt, scratch wins only on Honglou (acc 0.386 vs base 0.328/0.412, decode
144.0 vs 132.6/144.6); it loses on Pride (0.259 vs ~0.32) and GSM8K
(0.642 vs 0.74-0.79). Trajectory nondeterminism makes per-prompt numbers
noisy (base-base honglou acc spread 0.33-0.49 across runs). Next training
round needs broader seed corpora (fiction/dialogue/math/Chinese).

## D2H v3 status

The follow-up D2H commit (output=false head rows, unmasked ctx_dft) crashes
in head mode on the first 32k prompt: abort in
`llm_graph_input_out_ids::set_input` during `process()` catch-up prefill
(short prompts fine, base mode fine). Landed unvalidated per commit-first
rule; fix as a follow-up commit, do not enable head mode on that build for
long prompts until fixed. v1 build above is the validated one.

## Round 2 retrain (2026-12-17/18, engineering-weighted seed)

Seed `r2/seed_r2.txt`: 24,682,669 chars (sha256
`e64a18ea4072b06ce6ca4aec9e3ed0b6766252a8ef4db3c365f7547b0f914de9`),
~85% engineering (C++ llama.cpp common/src/include/tools, Python stdlib,
libstdc++ headers, RFCs, WikiText-2, GSM8K train) + ~15%
literature/Chinese/dialogue. Held-out sets frozen before training
(manifest with sha256 in WSL `~/hidden-mtp/r2/manifest.json`): eng =
ggml source / RFC 9000-9002 / GSM8K test; lit = Moby Dick / Jane Eyre /
Xiyouji. Extract 3,670,016 train samples (prompt 256/1k/4k/12k/28k mix),
scratch 4 epochs (best epoch2), FT from Stage A scratch 2 epochs
(best epoch1). Offline p_pos1cond on r2_eval: scratch 0.487, FT 0.515
(Stage A init was 0.327 there). ggml-vs-torch export cos ~1.0, row0
identity exact.

Weights (not in git, 67,117,072 bytes each):

```
LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_ft.bin
LLAMA_MTP_HEAD_FILE=/home/shootingsyh/hidden-mtp/headA_r2_scratch.bin
```

- `headA_r2_ft.bin` — md5 `ed7454f633822c33f95c2c1eb20c86b5`,
  sha256 `0ee80fdedce6a2fc1c7f2de38bdba695a2cbb6a456e9ee2939e98c779de20915`
- `headA_r2_scratch.bin` — md5 `73285bca37e36cdd548c1b2e2d9dea56`,
  sha256 `b83839991f73f0be679f19d1ed9879709756ecc61b98b7b5011bde700c510b95`

### Held-out bench (v1 patch, tiered+split pool 262144, parallel 4,
greedy seed 42, 32k prompts x 2048, aggregated per distribution)

Engineering (eng_code + eng_rfc9000 + eng_math_gsmtest):

| variant | acceptance | mean_len | ms/round | decode tok/s |
|---|---|---|---|---|
| base1 (partial, see note) | 0.761 | 2.524 | 12.19 | 207.0 |
| r2 scratch | 0.761 | 2.524 | 10.23 | 246.7 |
| r2 FT | 0.830 | 2.661 | 10.16 | 261.8 |
| base2 | 0.787 | 2.575 | 10.55 | 244.1 |
| base3 (rerun) | 0.805 | 2.611 | 10.67 | 244.8 |

Literature (lit_moby + lit_jane + lit_xiyou):

| variant | acceptance | mean_len | ms/round | decode tok/s |
|---|---|---|---|---|
| r2 scratch | 0.428 | 1.858 | 10.25 | 181.2 |
| r2 FT | 0.404 | 1.810 | 10.02 | 180.7 |
| base2 | 0.347 | 1.696 | 10.46 | 162.1 |
| base3 (rerun) | 0.463 | 1.927 | 10.62 | 181.5 |

All six held-out: scratch acc 0.569 / 208.9 tok/s, FT 0.576 / 213.8,
base2 0.522 / 194.8, base3 0.608 / 208.4. short128 hash identical
across variants (`94c3845dadd4a038`).

Notes: base1 aborted mid-bench (CUDA abort in
`ggml_cuda_internal_cache_resolve` on lit_jane; its eng numbers also ran
~15% slow, cold/contaminated), so base3 was rerun after ALL_DONE for a
second complete base. Trajectory nondeterminism is large (base2 vs base3
lit acceptance 0.347 vs 0.463), so read decode deltas against the base
spread: FT eng +7% vs base2/base3 mean (261.8 vs ~244.5) is outside the
base-base spread; scratch eng +1% is inside it. Lit FT/scratch ~181
matches base3 and beats base2 — no lit regression vs the better base,
but not a proven win either. FT is the preferred r2 head.

## D2H v3 catch-up abort fix (2026-12-18, committed before verifying)

Stage C (v3) aborted on the first 32k prompt in head mode:
`llama-graph.cpp:373 GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer))`
in `llm_graph_input_out_ids::set_input`, via speculative `process()`
catch-up; short128 was fine. Root cause: for large batches v3 still
registers `inp_out_ids`, but the fake-logits fill no longer depends on
`flat_out`/`head_mix`, and `t_embd` is not expanded when `t_logits`
exists — so `flat_out` is unreachable, `inp_out_ids` is never allocated,
and `set_inputs` unconditionally calls `set_input` on it. (Small batches
were already fixed in v3 by skipping `build_inp_out_ids`.) Fix: fake
logits only in the `head_small` case where out_ids is skipped; large
batches keep the real lm_head over `flat_out` — catch-up rows are
`output=false`, so that is a 0-row matmul and still copies no logits.
This also covers variant B large catch-up, which had the same orphaning.
Known remaining cost: head mode sets ctx_dft embeddings_nextn unmasked,
so catch-up copies all h_nextn rows D2H (~32KB/row) even though
`process()` never reads ctx_dft rows; prompt_ms in the ABAB below
quantifies it. ABAB verification (base / r2 FT v3fix / base, eng_code
32k + 128k x 2048, tiered+split pool 262144 parallel 4, greedy seed 42)
follows in a follow-up commit.

ABAB result (2026-12-18, fix commit above; same patched binary, base =
no head env, FT = `headA_r2_ft.bin`; eng_code held-out offset 500k,
greedy seed 42, tiered+split pool 262144 parallel 4; RoboRun eval_q99
running throughout, light contention):

| variant | prompt | acceptance | mean_len | ms/round | decode tok/s | prompt_ms |
|---|---|---|---|---|---|---|
| base1 | 32k | 0.842 | 2.686 | 11.42 | 235.2 | 6338 |
| FT v3fix | 32k | 0.907 | 2.817 | 11.33 | 248.6 | 6372 |
| base2 | 32k | 0.884 | 2.769 | 11.35 | 243.9 | 6298 |
| base1 | 128k | 0.840 | 2.682 | 12.54 | 213.8 | 31695 |
| FT v3fix | 128k | 0.918 | 2.837 | 12.24 | 231.8 | 31734 |
| base2 | 128k | 0.834 | 2.670 | 12.46 | 214.2 | 31681 |

Aggregate 32k+128k: base1 acc 0.841 / 11.98 ms/round / 224.0 tok/s;
FT v3fix 0.912 / 11.78 / 239.9; base2 0.858 / 11.92 / 228.1. FT decode
+3.8% at 32k and +8.3% at 128k vs the base mean, outside the base-base
spread at 128k and above the better base at 32k; ms/round is only
~0.16ms below base aggregate (acceptance/mean_len carries most of the
win — a longer mean_len also makes each target verify wider). No abort
at 32k or 128k catch-up. short128 hash identical across variants
(`94c3845dadd4a038`); long-prompt hashes differ base-vs-base too
(trajectory nondeterminism). Unmasked h_nextn catch-up D2H shows up as
only ~+0.9% prompt_ms at 32k and ~+0.15% at 128k (async, overlapped).
Production restored health ok, WSL repo clean @630d9923e.

## D2H closed, default back to v1 (2026-12-18)

Re-profile of the v3fix build (same-session A/B/A vs v1, r2 FT head,
tiered+split pool 262144) showed the logits D2H really is gone
(draft memcpy 3.34MB -> 0.32MB/round) but draft only saves
0.07-0.09 ms/round, not the expected 0.3-0.5: sync wait is graph
pipeline drain, not memcpy. Worse, the unmasked ctx_dft side effect
adds ~+0.37 ms/round to process fetch (0.05 -> 0.43 ms/round at 32k),
so draft+process is net +0.28/+0.29 ms/round vs v1 at 32k/128k.
Even fully fixing process fetch caps the win at ~0.09 ms/round
(<1% decode). Decision: default head mode returns to v1; the v3 code
stays in tree archived behind `LLAMA_MTP_HEAD_D2H=1` (unset/`0` = v1),
prior commits are not rolled back.

## Stage A queue-ahead (2026-12-18, opt-in)

`LLAMA_MTP_QUEUE_AHEAD=1` (with head file, D2H off) merges draft
step0+step1 into one graph: blk40 -> cur0 -> [lm_head(cur0),
lm_head(f(cur0))] in a single enqueue, ids packed into h_nextn[0..1],
one host sync per draft round instead of two (no cur0 host readout,
no second llama_process/graph build). Verify batch assembly and
acceptance stay on the host; this is not the full device loop
(stage B). Default off = v1 two-step draft unchanged.

ABAB (r2 FT, tiered+split, eng_code 32k/128k x 2048, td100
contention): ms/round v1 17.55/17.55 vs queue 16.97/17.06 at 32k,
v1 18.90/19.23 vs queue 18.20/18.30 at 128k (decode +~5% at 128k).
short128 hash and draft counts identical; acceptance unchanged
except one trajectory outlier at 32k. Clean-condition remeasure
pending before considering default-on or stage B.

### Stage A clean retest (2026-12-18 evening)

td100 learner finished; only eval_q100 light contention remained
(GPU 0-6% before load, ~1 CPU core). ABAB v1 vs queue, r2 FT,
tiered+split, eng_code 32k/128k x2048 greedy seed42:

| variant | prompt | acc | mean_len | ms/round | decode |
|---|---|---:|---:|---:|---:|
| v1 / v1b | 32k | 0.914 / 0.899 | 2.829 / 2.800 | 11.56 / 11.60 | 244.7 / 241.3 |
| queue / queueb | 32k | 0.779 / 0.796 | 2.560 / 2.594 | 11.16 / 11.83 | 229.4 / 219.4 |
| v1 / v1b | 128k | 0.907 / 0.919 | 2.815 / 2.840 | 12.75 / 12.64 | 220.9 / 224.7 |
| queue / queueb | 128k | 0.917 / 0.907 | 2.837 / 2.815 | 12.32 / 12.15 | 230.3 / 231.7 |

short128 hash identical all four (94c3845dadd4a038, draft 108/73),
queue ms/round 8.94/8.84 vs v1 10.54/9.58.

Verdict: NOT default-on. 128k queue wins (+3.7% decode, -0.46
ms/round) and short wins, but 32k queue acceptance drops both
rounds (0.78-0.80 vs 0.90-0.91) and decode falls ~7.6% despite
similar ms/round. Contended ABAB had hidden this (one queue round
0.743 was dismissed as trajectory outlier; clean retest shows it
systematic at 32k). Queue stays opt-in
(LLAMA_MTP_QUEUE_AHEAD=1). Next: find why merged graph changes
d2 proposals at 32k (numeric path difference) before any default.

### Stage A multi-prompt GPU-exclusive retest (2026-12-18 night)

RoboRun stopped; GPU util 0% before load, no eval/roborun process.
ABAB v1 vs queue, r2 FT, tiered+split, greedy seed42, 2048 tok,
three distinct 32k held-out prompts (eng_code off500k,
eng_rfc9000 off50k, eng_math_gsmtest off300k) + eng_code 128k.
Per-prompt acceptance (v1 two rounds vs queue two rounds):
eng_code32 0.749/0.904 vs 0.901/0.914; eng_rfc32 0.534/0.656 vs
0.661/0.573; eng_math32 0.960/0.924 vs 0.932/0.906; eng_code128
0.912/0.916 vs 0.918/0.909. No prompt shows queue systematically
below v1: every queue pair lies inside or above the v1 same-prompt
run-to-run spread (math mean -0.023 with overlapping ranges).
The earlier 32k acceptance drop was trajectory nondeterminism,
not a merged-graph proposal bug; short128 hash/draft identical
all four (94c3845dadd4a038, 108/73).
ms/round queue mean lower on all four prompts (eng_code32
10.27->9.98, rfc 10.39->10.27, math 10.38->10.29, 128k
11.27->10.91). Aggregate decode 246.7 -> 256.0 tok/s (+3.8%),
aggregate acceptance 0.801 -> 0.825.
Verdict: queue-ahead default ON in head mode
(LLAMA_MTP_QUEUE_AHEAD=0 disables; head file still required,
D2H off still required).
