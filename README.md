# Mistral 5 Flash (422B MoE) at TP4 on 4x NVIDIA DGX Spark, original quality

This recipe serves [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)
(Mistral 5 Flash Preview: 422B parameters, ~24B active, 512 experts, built-in MTP drafter) **tensor-parallel across
4 NVIDIA DGX Spark (GB10) nodes** on Mistral's own vLLM fork, and makes it **about 40-45% faster at decode**,
**10-30% faster at prefill**, and able to **read a ~507K-token prompt in under 4 minutes**, **while its outputs stay
within the stock build's own run-to-run variation**:

- the model's own BF16 weights for everything the target model computes (the MoE experts stay in the checkpoint's
  MXFP4, as in the stock build);
- eight changes, each behind its own switch, that either leave the arithmetic exactly as it was or only change the
  order in which FP32 sums are added (as any change of kernel or tensor-parallel layout does);
- a measured accuracy check: next-token agreement with the stock build sits inside the stock build's own
  restart-to-restart variation (see [Accuracy](docs/RESULTS.md#accuracy)).

The changes ship as an **overlay**: modified and new Python, CUDA and Triton files that are copied over the stock
image's packages when each container starts. The image itself is never modified, and with no switches set the
overlay behaves like the stock image.

A companion recipe, [mistral5-flash-mxfp8-4x-dgx-spark-vllm](https://github.com/BKF-Gitty/mistral5-flash-mxfp8-4x-dgx-spark-vllm),
adds 8-bit (MXFP8) non-expert weights, converted while loading, for about 30% more decode speed at a small,
measured accuracy cost. Use this one when the answers must match the original model's.

**Built with:** Google Gemini and Anthropic Claude, two AI models working together under the repository owner's
direction. See [How it was built](#how-it-was-built).

> Model weights are **not** included or redistributed. They come from Mistral AI under the Mistral 5 Ecosystem
> Open-Weight License; see [License](#license).

## Results (4x GB10, TP4, single user)

`profiles/recommended.env`, run end to end with this repository's scripts on 2026-12-19 and 20, at the 512K default.
Temperature 0, the prompts in `bench/`. Decode tok/s is tokens after the first over time after the first token,
500 tokens per reply. Single-user decode rows: the range of per-start medians over 6 cold starts (5 runs per start);
the 4-user and prefill rows: two cold starts of the full bench. Full tables, ranges and method:
[docs/RESULTS.md](docs/RESULTS.md).

| workload | stock | **this recipe** |
|---|---|---|
| prose (English) | 28.9-30.2 | **41.5-44.2** |
| Arabic | 27.5-27.9 | **37.4-39.7** |
| document extraction (4K-token prompt) | 33.5-34.1 | **46.6-49.9** |
| document to JSON (4K-token prompt) | 34.3-36.1 | **48.6-53.1** |
| with ~30K tokens in context | 28.4-34.7 | **35.7-51.8** |
| 4 users at once (total) | 95.5-97.6 | **120.4-126.4** |
| prefill, ~10K / 37K / 73K-token prompt | 2,010-2,037 / 2,056-2,134 / 1,822-2,064 | **2,213-2,490 / 2,627-2,641 / 2,336-2,660** |
| prefill, ~258K / ~507K-token prompt | not measured | **2,448 (106 s) / 2,211 (230 s)** |

(The stock ranges cover two cold starts of the stock build. Decode with ~30K tokens in context swings between about 37
and 50 tok/s from one request to the next, even for the same document; see [RESULTS.md](docs/RESULTS.md#decode).)

- **Accuracy: inside the stock build's own variation.** Fed the same texts, this build's predicted distributions
  move by KL 0.00169-0.00176 from the stock build's; the stock build restarted moves by 0.00176. It ranks the same
  next token first 98.21-98.24% of the time (the restart: 98.50%; other runs of this recipe and its earlier
  profile: 98.15-98.54%), and perplexity is unchanged (2.878-2.881 against 2.879). On a ~153K-token document, the
  long-context change below leaves the predictions exactly as close to the build without it as that build is to
  itself on a second run. See [Accuracy](docs/RESULTS.md#accuracy).
- **Quality gate:** 17/17 one-right-answer checks (English, Arabic, finance arithmetic, legal facts, extraction,
  JSON, tool call, long-document recall) on every run, as on stock.
- **30-minute mixed soak (earlier profile, 128K limit):** 188 of 188 requests correct (1-6 users at once; chat, prose, Arabic, documents, JSON,
  tool calls, sampled replies, and a ~120K-token prompt every 12th wave), 0 errors in any rank's log.
- **Long context (512K, the default):** three facts planted at 10%, 50% and 90% of a ~258K and a ~507K-token
  document all came back (3/3 each). Prefill 2,448 tok/s at 258K (106 s) and 2,211 tok/s at 507K (230 s); decode
  afterwards 45.9 and 46.7 tok/s. The first release of this recipe took 160 s and 376 s (1,616 and 1,350 tok/s) and
  decoded at 39.6 and 34.5 tok/s; the difference is the indexer split and the larger prefill chunk (change 8 in
  [CHANGES.md](docs/CHANGES.md)). A 30-minute soak with a ~400K-token request every 12th wave: 124 of 124 requests
  correct, 0 log errors. Why not 1M: see [Known limitations](#known-limitations).
- **Startup:** about 6 minutes (5.5-5.8 measured), the same as the stock image.

## Hardware and software

- **4x NVIDIA DGX Spark (GB10, sm_121, 128 GB LPDDR5x shared by CPU and GPU)**, one tensor-parallel rank per node.
  ConnectX-7 with **both 200G RoCE ports cabled to one switch**, so every node is one hop from every other; the
  one-shot RoCE sums need that. Each node needs a fabric IPv4 on one interface (`FABRIC_IF`) and both RDMA devices
  (`RAIL1`, `RAIL2`; check with `ibv_devices`).
- **A hub**: the machine you run the scripts from (one of the Sparks or another computer). It needs bash, rsync and
  key-based ssh to all four nodes. The benchmark clients run on rank 1, so the hub's own network does not matter.
- **Disk per node:** the full checkpoint (241 GB; every rank reads its own copy) plus the serving image (~43 GB).
- **Serving image** `nemochonk-vllm:ead53fb`, built by `scripts/build-image.sh` on each node from
  [benjaminpetit/nemochonk-gb10](https://github.com/benjaminpetit/nemochonk-gb10) at commit
  `ead53fb38c0da0d883950fd27db8a23ac46ab802`:
  - base `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`;
  - Mistral's vLLM fork [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview)
    at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`;
  - a three-line patch that routes GB10 (SM121) to the fork's Hopper/Triton kernels.
  No CUDA compiling at build time. The overlay's CUDA files are compiled by the container on first start and cached
  in `CACHE_DIR`.
- Docker with the NVIDIA container runtime and Python 3 on every node.

## Step by step

All commands run on the hub from the repo root.

### 0. Configure

```bash
cp cluster.env.example cluster.env
$EDITOR cluster.env     # the four nodes (rank 0 first), fabric interface and RDMA devices, rank 0's fabric IP,
                        # where the checkpoint lives on each node
```

Every script reads `cluster.env`; nothing about your site is hard-coded anywhere else. `cluster.env` is ignored by
git.

### 1. Get the weights (each node)

Each node needs the whole checkpoint at the same path (`MODEL_DIR`). On every node:

```bash
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
```

If the Hugging Face page asks you to accept the model's licence, accept it and log in (`hf auth login`) first.
Downloading once and copying to the other three over the fabric is much faster than four downloads over one
internet link (`tar -c | nc` per node, or `rsync`).

### 2. Build the serving image (each node, from the hub)

```bash
scripts/build-image.sh      # prints the same image ID for all four nodes
```

### 3. Install the overlay

```bash
scripts/install.sh          # copies the launcher and overlay/ to ~/$REMOTE_DIR on every node
```

### 4. Start, use, stop

```bash
scripts/start.sh            # profiles/recommended.env; about 6 minutes (weights, then CUDA graph capture)
scripts/status.sh           # container state, free host memory and the installed overlay, one line per node
curl http://$MASTER_IP:8895/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "mistral-5-flash", "messages": [{"role": "user", "content": "Hello"}]}'
scripts/stop.sh
```

`scripts/start.sh profiles/stock.env` starts the image exactly as built (no overlay, no switches, the fork's
default of 3 draft tokens), which is the baseline every result here is compared with.

### 5. Measure

```bash
scripts/start.sh profiles/stock.env && scripts/bench.sh stock     # once: the stock references for accuracy
scripts/start.sh && scripts/bench.sh mine                         # the recommended profile
scripts/soak.sh mine 30                                           # 30-minute mixed load
scripts/longctx.sh mine                                           # facts planted in ~250K and ~490K-token documents
SOAK_LONG_TOKENS=400000 scripts/soak.sh mine-long 30              # soak with a ~400K-token request every 12th wave
```

`bench.sh` writes `bench/results/<label>.txt`: decode speed (prose, Arabic, document extraction, document JSON),
prefill at ~10K/37K/73K tokens, decode with 30K tokens in context, the 17-check quality gate, next-token accuracy and
96-token greedy outputs against the stock build, a tool call and 4 users at once. The results in this README are
in [`bench/results/`](bench/results/).

### 6. Kernel tests (one GB10, no weights)

[`tests/`](tests/README.md) has one self-contained test per change, run inside the serving image on a single
Spark. They check each kernel against its reference (bit-exact where the change is exact) and that every switch
is off by default.

## Environment switches

`profiles/recommended.env` sets all of these. Each is off by default; the overlay without them behaves like the
stock image. What each one does, and how it was checked, is in [docs/CHANGES.md](docs/CHANGES.md).

| switch | what it does |
|---|---|
| `VLLM_ROCENANTE_ALLREDUCE=1` | one-shot RDMA sums across the 4 nodes for messages up to 2 MiB, recorded in CUDA graphs (NCCL keeps larger ones) |
| `VLLM_ROCENANTE_FUSED_WIDE_RESIDUAL=1` | fuses that sum with the model's 3-stream residual update and RMSNorm at every layer boundary |
| `VLLM_ML5_MOE_FAST_PROCESS_INPUT=1` | MoE input preparation: fused activation epilogue, no programmatic dependent launch, one-CTA align (bit-exact) |
| `VLLM_MISTRAL5_SM121_ROUTER_BF16=1` | the 512-expert router and GDP decay projection as BF16 x BF16 with FP32 accumulation and output |
| `VLLM_MISTRAL5_SM121_BF16_DECODE=1` | an exact BF16 matrix-vector kernel for every non-expert linear, the target head and the router at 8 rows or fewer |
| `VLLM_MISTRAL5_GLUE_FUSION=1` | one FP32 kernel per GDP layer for decode, a 5632-wide LayerNorm kernel, fused draft top-1 and log-sum-exp |
| `VLLM_MISTRAL5_MOE_SHARED_OVERLAP=1` | the shared expert runs on a side stream while the routed experts' sum is in flight (decode) |
| `VLLM_MISTRAL5_INDEXER_ROW_SPLIT=1` | prefill from 16K tokens of context: each rank runs the sparse-attention indexer for a quarter of the prompt's rows |
| `VLLM_MISTRAL5_INDEXER_KEY_SPLIT=1` | decode from 128K tokens of context: each rank scores a quarter of the indexer keys, then an exact merge picks the same top 2,048 |
| `VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT=nvfp4` | the **drafter's** head in NVFP4 (the target's head stays BF16) |
| `VLLM_MISTRAL5_DRAFT_VOCAB_SIZE=98304` | the drafter scores the 98,304 tokens that matter for English and Arabic (all Arabic tokens kept) |
| `VLLM_MISTRAL5_DRAFT_INPLACE_META=1` | draft-step attention metadata updated in place inside the CUDA graph |
| `VLLM_MISTRAL5_DRAFT_LOCAL_ARGMAX=1` | each rank sends its local best draft token instead of its logits |
| `VLLM_MISTRAL5_DYNAMIC_DRAFT_THRESHOLD`, `_MIN_K=2`, `_MODE=survival` | stop drafting once the drafter's running confidence falls below the threshold (1-2 requests at once) |
| `VLLM_MISTRAL5_SYNCFREE_EARLY_EXIT=1` | make that stop decision on the GPU (CUDA graph conditional nodes), with no GPU-to-CPU sync |
| `MTP_K` (profile) | the most draft tokens per round |
| `BATCHED=8192` (profile) | prefill reads up to 8,192 prompt tokens per step instead of 2,048 (`--max-num-batched-tokens`) |

The launcher also sets `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` for every profile: the fork's own fused version uses
torch symmetric memory, which works only within one node.

## Known limitations

- **"Original quality" means "inside the stock build's own variation", not bit-identical.** Several changes add
  the same FP32 numbers in a different order (a different all-reduce, a different matrix-vector kernel), as any
  change of kernel or tensor-parallel layout does. Restarting the stock build already moves its outputs by this
  much (above).
- **Greedy outputs are not byte-identical to stock, and neither are stock's own across restarts.** Both follow the
  first stock run for a few dozen tokens and then take a different word at a near-tie.
- **The accuracy check reads the prompt path.** `bench/kl.py` scores text as a prompt, which goes through the
  prefill kernels. The decode-only kernels (the BF16 matrix-vector kernel, the glue kernels, the sync-free early
  exit) are checked against references in `tests/` (exact, or at most 1 BF16 rounding step), and the greedy
  comparison and the quality gate exercise decode end to end.
- **Single-user speed varies from start to start** by a few tok/s (prose 40-47 tok/s across single readings of
  the same build; the cause was not pinned down). Compare builds by their ranges, not by one reading.
- **Drafting early exit only works for 1-2 requests at once**; with more, every round drafts `MTP_K` tokens. Speed
  with several users is still higher than stock (above).
- **Host memory is tight**: about 1-2 GiB free on each Spark while serving at `GMU=0.85`. Do not run other jobs on
  the Sparks, and do not raise `GMU`.
- **Both RoCE ports of every node must be cabled to one switch** for the one-shot sums. The scripts assume
  exactly four nodes.
- **Preview software**: the model is a preview, and the image is a nightly vLLM with Mistral's preview fork. The
  overlay is tied to that exact image (`nemochonk-vllm:ead53fb`).
- **512K context, not 1M.** The model accepts 1,048,576 tokens and the memory would hold it (the KV pool is
  4,268,344 tokens at 512K), but long prompts take minutes to read: prefill falls from ~2,600 tok/s at 73K to ~2,200
  at 507K, which took 230 s. A 1M-token prompt would take at least 8 minutes, likely more, so the default stops at
  512K (`MAXLEN=524288`). Raise `MAXLEN` if you accept that wait; 1M was not tested here.
- **A long prompt holds up the cluster while it is read.** Other users wait while a ~400K-token prompt is read
  (about 3 minutes).
- Tested only on the hardware above.

## How it was built

The engineering was done by **AI models working together, under the repository owner's direction**:

- **Google Gemini** (`gemini-4-neon` at its highest thinking level, through T3 Code) wrote the kernels and engine
  changes in six parallel work streams, each with its own GB10 test harness and A/B runs on the cluster.
  Gemini's research model (`gemini-4-hydrogen`) wrote the two research reports the plan was built on: where a
  decode round's time goes and what the community has done for this model and GB10, then how to raise draft
  acceptance and cut drafting cost.
- **Anthropic Claude** (Claude Code, Opus 5.5) profiled the stock build with nsys, planned and briefed the streams,
  reviewed every change against the source, re-measured every claimed result on its own runs, and wrote the accuracy
  check (`bench/kl.py`), the soak, the ops scripts and this recipe.

The workflow for each change: **Gemini writes the change and its harness -> Claude reviews it -> the harness runs on
a GB10 -> A/B on the 4-node cluster (speed, the quality gate, greedy outputs) -> Claude repeats the A/B on its own
-> accuracy against stock and a 30-minute soak before promotion.** A few things this caught:
- a 6.3 ms-per-round "slow" MoE kernel that was a profiling artifact (it waits on the GPU for the previous GEMM, and
  the profiler charged the wait to it);
- two benchmark runs that shared a lock owner and restarted the cluster under each other, which invalidated two
  early results; they were re-run alone;
- several claimed speed-ups that did not repeat in Claude's runs. This README reports Claude's numbers, and
  run-to-run spreads where they matter.

A seventh stream came after the first release: profiling at 150-500K tokens showed the sparse-attention indexer,
run in full on every rank, taking a third of prefill and most of the slowdown in long-context decode. Gemini split it
across the ranks (change 8). Claude checked it with a separate code review, a teacher-forced comparison on a
~153K-token document (switches on against off, and off against itself), on/off decode comparisons over 6 cold starts
per arm on both clusters, and both recipes' full runs and long soaks, before adding it.

The owner set one rule midway: **no speed at the expense of quality.** A 4-bit build of the non-expert weights was
stopped, a quantized target head was dropped, and the remaining work was limited to exact changes. The 8-bit build,
which was already measured, became the separate companion recipe.

Each recipe was then run end to end on its own cluster with only its published scripts: the first cluster for this one,
the second for the 8-bit one (with the same image and weights, checked by checksum).

## Credits

- **[mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)**,
  Mistral AI: the model and its MTP drafter. Weights are under the Mistral 5 Ecosystem Open-Weight License and are
  not redistributed here.
- **[mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview)**, Mistral's vLLM
  fork (Apache-2.0): the serving engine. **Code from:** the overlay modifies files of the fork and of vLLM; see
  [NOTICE](NOTICE). From the fork's community pull requests:
  - [PR #23](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/23) (lhl): BF16 router with FP32 output, the
    basis of `VLLM_MISTRAL5_SM121_ROUTER_BF16`;
  - [PR #18](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/18) (moritzscheele): quantized draft head, the
    basis of `VLLM_MISTRAL5_DRAFT_LM_HEAD_QUANT`.
  - **Ideas from**, no code: [PR #15](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/15) (Sifr-Dev, fused
    Householder decode) and [PR #26](https://github.com/mistral/Mistral5-NemoChonk-Preview/pull/26) (lhl, narrow BV
    tiles on SM12x), both behind the GDP decode kernel.
- **[benjaminpetit/nemochonk-gb10](https://github.com/benjaminpetit/nemochonk-gb10)** (Apache-2.0): the GB10 image
  recipe and patch this builds on, used unchanged.
- **[vllm-project/vllm](https://github.com/vllm-project/vllm)** (Apache-2.0), **humming-kernels** 0.1.20
  ([vllm-project/humming](https://github.com/vllm-project/humming), Apache-2.0, the MoE expert kernels) and
  **FlashInfer**'s RoCEnante one-shot RDMA collectives (`b12x.comm.roce`, shipped in the image), which the RoCE sums
  are built on.
- **FR-Spec** (frequency-ranked draft vocabulary) for the idea behind the reduced draft vocabulary.
- NVIDIA CUDA, NCCL and cuBLAS.

## License

- This repository (scripts, docs, tests, benchmarks and the overlay) is licensed under the **Apache License 2.0**;
  see [LICENSE](LICENSE). The overlay holds modified copies of Apache-2.0 files from vLLM, Mistral's fork and
  humming-kernels, plus new files; [NOTICE](NOTICE) lists each one.
- **Model weights are under the Mistral 5 Ecosystem Open-Weight License** and are not included. It is a permissive,
  MIT-style licence with two conditions to read before you use the model: keep Mistral's copyright and permission
  notice with the weights, and companies offering the model as a hosted service, or with revenue over $1B, need a
  separate commercial licence from Mistral AI. Read the licence on the model page; this summary is not legal advice.
- The benchmark texts in `bench/kl-corpus/` and `bench/data/` are the Apache License 2.0 text, and a README from the
  owner's own public repository. Two memos written for this benchmark were left out.
