# Results: original-quality recipe

All numbers come from `scripts/bench.sh` and `scripts/soak.sh`, run with this repository's scripts and profiles
on Sparks 3-6 on 2026-12-19. The raw output of every run is in [`bench/results/`](../bench/results/).

## Setup

- **Stock baseline:** `profiles/stock.env`, the image as built (no overlay, the fork's default of 3 draft tokens):
  `stock` and, after the other runs, a restart (`stock-repeat`) to measure the stock build's own variation.
- **This recipe:** two drafting settings, two cold starts each, alternating: up to 4 draft tokens with an
  early-exit threshold of 0.55 (`exact-k4-a`, `exact-k4-b`) and up to 5 with 0.45 (`exact-k5-a`, `exact-k5-b`).
  The 4-token setting is `profiles/recommended.env` (see [Choosing the drafting setting](#choosing-the-drafting-setting)).
  Then the soak.
- Benchmark clients run on rank 1, next to rank 0 on the fabric. Single user unless stated. Temperature 0,
  `reasoning_effort: low`.
- **Decode tok/s** = (completion tokens - 1) / time after the first token, over 500 generated tokens (reasoning
  tokens count). Each workload runs 3 times after a warm-up; the median is reported, with the range.
- **Prefill tok/s** = prompt tokens / time to first token, for a fresh random prompt (no cache hits), after a
  2K-token warm-up. Each size runs twice.

## Decode

| workload | stock | **recommended, run a** | **recommended, run b** | change (median of runs) |
|---|---|---|---|---|
| prose (English, 600-word explanation) | 30.2 (26.1-30.5) | **43.8** (42.3-46.8) | **44.2** (40.2-47.1) | +46% |
| Arabic (500-word explanation) | 27.9 (27.5-28.1) | **40.4** (40.3-40.6) | **40.1** (36.9-41.1) | +44% |
| document extraction (4K-token prompt) | 33.5 (33.0-33.8) | **48.6** (46.5-48.9) | **48.0** (48.0-48.7) | +44% |
| document to JSON (4K-token prompt) | 34.3 (34.3-35.7) | **54.6** (53.4-54.7) | **51.9** (49.3-54.7) | +55% |
| with ~30K tokens in context (3 readings) | 34.7, 34.7, 28.4 | **44.4, 47.7, 47.9** | **40.4, 50.5, 45.5** | +34% |
| with ~94K tokens in context | 27.7 | **42.3** | **42.4** | +53% |
| Arabic finance answer, high reasoning effort (`smoke.py`) | 27.1 | 37.6 | 37.6 | |
| 4 users at once, total (`smoke.py`) | 95.5 | 119.5 | 128.4 | +30% |

Decode with ~30K tokens in context varies the most between readings, on stock too (28.4-34.7).

## Prefill

| prompt | stock (two runs) | recommended run a | recommended run b |
|---|---|---|---|
| ~10K tokens | 2,010, 2,025 | 2,204, 2,181 | 2,213, 2,221 |
| ~37K tokens | 2,070, 2,130 | 2,195, 2,263 | 2,204, 2,290 |
| ~73K tokens | 1,822, 2,056 | 2,003, 2,181 | 1,998, 2,206 |

About 6-10% faster than stock, and steadier. Stock prefill varies from day to day: on another day the same stock
build measured 1,203 / 1,556-2,154 / 1,615.

## Choosing the drafting setting

| setting | prose | Arabic | doc-extract | doc-JSON | ~94K context | 4 users |
|---|---|---|---|---|---|---|
| **up to 4 drafts, threshold 0.55 (recommended)** | **43.8, 44.2** | **40.4, 40.1** | 48.6, 48.0 | 54.6, 51.9 | 42.3, 42.4 | 119.5, 128.4 |
| up to 5 drafts, threshold 0.45 | 40.7, 44.0 | 39.7, 40.6 | 52.9, 50.8 | 49.6, 54.1 | 41.9, 43.4 | 124.2, 122.8 |

Close to a tie. The 4-draft setting was a little faster on prose, held Arabic at 40 tok/s or more on both starts,
and is the same setting the 8-bit recipe uses. The 5-draft setting was a little faster on document extraction.
Neither changes the answers: drafts are only guesses, which the full model checks.

## Quality gate and greedy outputs

- **17 / 17** checks with one right answer (English, Arabic, finance arithmetic, legal facts, extraction, JSON, a
  tool call, and recall of three facts from a long document) on all four runs, as on stock.
- **Greedy outputs vs stock** (96 tokens per prompt): the JSON extraction is identical token for token (58/58) on
  every run. The other five prompts follow stock for 11-75 tokens and then take a different word at a near-tie, where
  stock's word is this build's second or third choice. A restart of the stock build does the same: it
  matched its own first run on two prompts and split from it on the other four after 29-42 tokens, at the same
  near-ties (for example ` liabilities` / ` deferred` at token 29 of the Arabic prompt). Long greedy outputs are
  not repeatable across restarts even on stock, because tensor-parallel sums and batch shapes change the rounding.

## Accuracy

`bench/kl.py` feeds four texts to each build and reads the model's prediction for every next token (top 20
log-probabilities). It compares each build's predictions with the stock build's, so it measures the model itself,
not the drafting:

- **top-1 agreement:** how often both builds rank the same next token first;
- **KL:** how far the whole predicted distribution moved (0 = identical; approximate, over both top-20 lists);
- **perplexity:** how well the build predicts the actual text (lower is better).

Rounding differences alone move these numbers a little, so the stock build was also compared with itself after a
restart. That is the line to judge against.

| text (tokens) | **stock, restarted (noise)** | recommended a | recommended b | 5-draft a | 5-draft b | 8-bit recipe, for comparison |
|---|---|---|---|---|---|---|
| Arabic finance and legal memo (953) | **98.43% / 0.00079** | 98.64% / 0.00092 | 98.64% / 0.00103 | 98.64% / 0.00112 | 98.85% / 0.00116 | 97.38-97.48% / 0.0056 |
| English lease memo (907) | **99.01% / 0.00131** | 98.57% / 0.00165 | 98.57% / 0.00123 | 99.12% / 0.00157 | 98.90% / 0.00164 | 97.79-98.02% / 0.0057 |
| Technical README (3,567) | **97.48% / 0.00320** | 97.17% / 0.00348 | 97.00% / 0.00320 | 97.11% / 0.00286 | 97.48% / 0.00328 | 94.11-94.39% / 0.0096-0.0100 |
| Apache License 2.0 (2,192, near-memorised) | **100% / 0.00001** | 100% / 0.00001 | 100% / 0.00001 | 100% / 0.00001 | 100% / 0.00001 | 100% / 0.00004 |
| **all (7,619)** | **98.50% / 0.00176** | **98.33% / 0.00194** | **98.25% / 0.00177** | **98.37% / 0.00167** | **98.54% / 0.00188** | 96.67-96.81% / 0.0059-0.0061 |
| perplexity, all texts (stock 2.879) | 2.879 | 2.879 | 2.880 | 2.878 | 2.880 | 2.878-2.885 |

Each cell is top-1 agreement / KL against the first stock run.

**What this means:** every run of this recipe sits where a plain restart of the stock build sits. Its top-1
agreement (98.25-98.54% overall) brackets the restart's 98.50%, and its KL (0.00167-0.00194) brackets the restart's
0.00176. In other words, this recipe differs from the stock build about as much as the stock build differs from
itself after a restart. An earlier measurement with a different technical text showed the same: stock restarted
99.32% / 0.00061, stock with NCCL's tree summation 99.31% / 0.00094, and the build before its last four switches
(sync-free early exit, BF16 kernel, glue kernels, shared-expert overlap) 99.29% / 0.00079. The switches of that
build were each measured alone too, and each stayed inside the same band (0.00066-0.00081).

The 8-bit recipe, for contrast, moves about 3x as far overall and about 7x on the Arabic memo, and is 1-3 points
lower on top-1.

## Long context (512K)

`MAXLEN=524288` (the default), same profile, same memory setting (`GMU=0.85`). The KV pool holds 4,268,344 tokens
(8.1x a full 512K request). Host memory free while serving stayed at 1-2 GiB.

`scripts/longctx.sh`: a fresh contract-like document with three facts planted at 10%, 50% and 90% of its length;
the model is asked for all three and a 200-word summary (`bench/results/longctx-exact-512k.txt`).

| prompt tokens | prefill | time to first token | decode afterwards | recall |
|---|---|---|---|---|
| 258K | 1,616 tok/s | 160 s | 39.6 tok/s | 3/3 |
| 507K | 1,350 tok/s | 376 s | 34.5 tok/s | 3/3 |

The standard bench at 512K (`bench/results/exact-512k.txt`) matches the 128K runs: prose 44.2, Arabic 39.1, document
extraction 50.4, document JSON 53.2 tok/s, decode at ~30K context 52.2, 4 users 121.3, quality gate 17/17, accuracy vs
stock 98.31% / 0.00145.

Soak at 512K (`SOAK_LONG_TOKENS=400000 scripts/soak.sh exact-512k 30`): **118 of 118 requests correct**, 48 waves, 61,245 tokens
generated, 0 errors in any rank's log. Waves that included the ~400K request took about 5 minutes.

**Why 512K and not 1M:** prefill slows as the prompt grows (~2,200 tok/s at 73K, 1,616 at 258K, 1,350 at 507K). A
1M-token prompt would take at least 13 minutes to read, likely more. The model accepts 1M and the KV pool would
hold it, so raising `MAXLEN` is possible, but it was not tested here.

## Soak

`scripts/soak.sh exact 30` on the recommended profile: **188 of 188 requests correct over 30 minutes** (71 waves of
1-6 users at once: short chat, English and Arabic prose, 4K-document summaries, JSON mode, tool calls,
temperature-1.0 sampling, and a ~120K-token request every 12th wave), 96,089 tokens generated, **0 errors** in any
rank's server log. Each response is checked for an HTTP error, an abnormal stop, an empty answer, invalid JSON or a
missing or malformed tool call.

## Progression

How the build got here, on the 4-node cluster. Prose / Arabic decode tok/s, 3-run medians. "Gemini" rows are the
kernel author's own runs; the rest are Claude's independent runs.

| build | prose | Arabic | doc-extract / doc-JSON | prefill ~10K / 37K / 73K |
|---|---|---|---|---|
| stock (two days) | 29.1-30.2 | 26.8-27.9 | 33.0-33.5 / 34.3-34.8 | 1,203-2,025 / 1,556-2,154 / 1,615-2,056 |
| + one-shot RoCE sums, fused residual (Gemini) | 35.2-36.9 | 30.9-32.9 | 38.8 / 41.1 | 2,085 / 2,055 / 1,842 |
| + BF16 router, MoE input fix, smarter drafting (draft head, reduced vocabulary, early exit, clean-ups) | 43.3 | 37.0 | 44.8 / 53.7 | 2,177-2,181 / 1,967-2,265 / 2,029-2,188 |
| + sync-free early exit, exact BF16 kernel, glue kernels, shared-expert overlap | 44.9 | 40.1 | 44.8 / 52.5 | |
| **this recipe, run end to end with its own scripts (two runs)** | **43.8-44.2** | **40.1-40.4** | **48.0-48.6 / 51.9-54.6** | **2,181-2,221 / 2,195-2,290 / 1,998-2,206** |

Single-user decode moves by a few tok/s from one cold start to the next (the cause was not pinned down). Compare
builds by their ranges, not by one reading.

For the same work with 8-bit non-expert weights (about 30% faster again, with a small measured accuracy cost), see
the companion [8-bit recipe](https://github.com/BKF-Gitty/mistral5-flash-mxfp8-4x-dgx-spark-vllm).
