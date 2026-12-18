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
