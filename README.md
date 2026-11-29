# specdec-bench: lossless speculative decoding on Apple Silicon (MLX)

A small, reproducible, honestly-reported comparison of speculative-decoding
methods for a 7B chat model running locally on a laptop GPU (Apple M3 Pro,
18 GB unified memory), on the six task categories of
[Spec-Bench](https://github.com/hemingkx/Spec-Bench).

Every method is designed to be **lossless under greedy decoding** (output token ids
equal to plain autoregressive decoding). This is checked per prompt, not assumed,
and the residual mismatches are diagnosed in [Losslessness](#losslessness).

## Results

Apple M3 Pro (18 GB), mlx 0.32.4, mlx-lm 0.32.2; target Qwen2.5-7B-Instruct-4bit;
48 Spec-Bench prompts (8 per category), greedy, 256 new tokens. Speedup is relative
to mlx-lm's own pipelined autoregressive loop (25.3 tok/s), with a 95% paired-bootstrap CI.
All numbers below are copied from [`results/summary.md`](results/summary.md),
which `specdec-bench report` regenerates from the raw per-prompt files in `results/raw/`.

| method | tok/s | speedup [95% CI] | τ | acceptance | peak mem (GB) | wall (s) | lossless |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 25.3 | 1.00 [1.00, 1.00] | 1.00 | – | 4.70 | 288 | 48/48 |
| baseline-repeat | 25.3 | 1.00 [1.00, 1.00] | 1.00 | – | 4.70 | 288 | 48/48 |
| ar-engine | 24.6 | 0.97 [0.97, 0.98] | 0.99 | – | 4.70 | 296 | 48/48 |
| mlxlm-draft-k4 | 31.2 | 1.23 [1.15, 1.33] | 2.87 | – | 4.85 | 235 | 42/48 |
| draft-k2 | 36.4 | 1.44 [1.37, 1.53] | 2.20 | 0.61 | 5.28 | 201 | 46/48 |
| draft-k4 | 30.4 | 1.20 [1.12, 1.30] | 2.82 | 0.46 | 5.28 | 241 | 41/48 |
| draft-k6 | 24.1 | 0.95 [0.88, 1.04] | 3.16 | 0.37 | 5.28 | 302 | 44/48 |
| draft1.5b-k4 | 27.1 | 1.07 [1.01, 1.15] | 3.20 | 0.56 | 5.74 | 269 | 43/48 |
| pld | 15.6 | 0.62 [0.59, 0.64] | 1.37 | 0.07 | 4.70 | 470 | 45/48 |
| pld-k2 | 29.3 | 1.16 [1.13, 1.19] | 1.28 | 0.24 | 4.70 | 249 | 45/48 |
| hybrid-k4 | 26.4 | 1.04 [0.99, 1.11] | 2.67 | 0.33 | 5.28 | 279 | 43/48 |
| adaptive | 36.5 | 1.44 [1.37, 1.53] | 2.23 | 0.62 | 5.28 | 200 | 46/48 |
| hybrid-adaptive | 35.9 | 1.42 [1.35, 1.50] | 2.15 | 0.61 | 5.28 | 203 | 46/48 |

τ = tokens generated per target forward pass. `baseline-repeat` is the baseline re-run
at the end of the session (drift control: 1.00 [1.00, 1.00]).

![speedup by category](results/speedup_by_category.png)

Per-category tables, the draft-length distribution of the adaptive methods and the
verify-latency microbenchmark are in [`results/summary.md`](results/summary.md).

## Results page

An interactive page with the same numbers: overall speedup with 95% CIs, a per-category
heatmap, τ and acceptance, the verify-latency curve and why k = 2 wins, the draft lengths the
adaptive methods pick, every losslessness mismatch with its top-2 logit gap, the discarded run 1,
a per-prompt explorer, and the tool-call study below (the screenshot predates that section).
It is generated from the committed files in `results/` (and the prompt
text in `data/question.jsonl`); nothing on it is typed in by hand, and no benchmark is re-run.

```bash
git clone https://github.com/VamsidharKolukuluri/specdec-bench.git
cd specdec-bench
uv sync
uv run specdec-bench serve       # writes build/site/index.html and prints http://127.0.0.1:8000/
```

Open the printed URL; stop the server with Ctrl+C. Options: `--port 0` picks a free port if
8000 is taken, `--open` opens the default browser, and `--build-only` just writes
`build/site/index.html` (a single self-contained file that also works when opened directly).
The page needs no network access: charts are inline SVG and there is no external CSS,
JavaScript or font. It follows the system light/dark setting, with a toggle in the corner.

![results page](docs/results-page.png)

## Tool calls vs. prose

A follow-up question: agents spend much of their output on tool calls, which are JSON and
should be easier to draft than prose. Does speculative decoding pay off more there?

48 function-calling prompts (a seeded sample of
[hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1),
Apache-2.0, rendered with Qwen2.5's own tool template) were run against a same-session prose
control of 24 Spec-Bench prompts. The decision rule was committed before the runs
([docs/toolcall-study.md](docs/toolcall-study.md)); the numbers are copied from
[`results/toolcall/summary.md`](results/toolcall/summary.md), which
`specdec-bench report-toolcall` regenerates from the raw files.

| method | prompts | acceptance | τ | speedup, decode phase [95% CI] | speedup, end to end [95% CI] | lossless |
|---|---|---:|---:|---:|---:|---:|
| draft-k2 | tool calls | 0.95 | 2.86 | 2.00 [1.95, 2.05] | 1.41 [1.37, 1.44] | 48/48 |
| draft-k2 | prose | 0.62 | 2.22 | 1.70 [1.56, 1.83] | 1.53 [1.40, 1.68] | 22/24 |
| draft-k4 | tool calls | 0.92 | 4.60 | 1.99 [1.94, 2.05] | 1.43 [1.37, 1.49] | 47/48 |
| draft-k4 | prose | 0.48 | 2.86 | 1.38 [1.23, 1.55] | 1.32 [1.19, 1.47] | 19/24 |
| adaptive | tool calls | 0.94 | 3.67 | 2.15 [2.11, 2.19] | 1.46 [1.41, 1.51] | 48/48 |
| adaptive | prose | 0.62 | 2.39 | 1.72 [1.59, 1.85] | 1.55 [1.43, 1.69] | 22/24 |

**Verdict under the committed rule: supported**, with one large qualification.

- **Tool calls are much easier to draft.** The 0.5B drafter's tokens are accepted 92 to 95%
  of the time on tool calls against 48 to 62% on prose. The pre-set test (`draft-k4`
  acceptance, tool calls minus prose) is +0.44 [0.37, 0.52].
- **Decoding is faster by a wider margin.** Once the prompt is processed, `adaptive` runs
  2.15x faster than plain decoding on tool calls and 1.72x on prose. The pre-set test (the
  ratio of the two) is 1.25 [1.16, 1.35]. For `draft-k4` it is 1.44 [1.28, 1.63].
- **End to end, there is no extra gain.** The tool-call prompts average 704 tokens (the tool
  schemas) and their outputs 124, so prompt processing, which speculative decoding does not
  speed up and which here runs for two models, takes a large share of the wall time. The
  end-to-end speedup on tool calls is 1.41 to 1.46x, the same as or below prose (ratio for
  `adaptive` 0.94 [0.86, 1.03]). Caching the tool-schema prefix across calls would remove
  most of that cost; it was not tested here.
- **Longer drafts stop losing.** On prose `draft-k4` is slower than `draft-k2`; on tool calls
  they tie (1.99x and 2.00x), because 4-token drafts are now usually accepted in full.
- **Almost everything the model wrote was a call.** All 48 outputs contain a tool call and
  99% of the generated tokens sit inside `<tool_call>` spans, so there is too little free
  text (about 80 tokens) to compare the two inside one output. 126 of the 130 calls parse as
  JSON with a name and arguments; 4 outputs hit the 256-token limit.

Limits: one 7B target and one 0.5B drafter on one laptop; single first-turn calls with long,
argument-rich requests, not multi-step agent loops; greedy decoding with no grammar
constraint. `draft-k6` and `pld-k2` were planned but not run, because the GPU session had to
be cut short; neither is part of the decision rule. The machine was not idle during the
session, and the drift control on the tool-call set is 0.96 [0.94, 0.98] (1.02 [0.99, 1.05]
on prose), so the tool-call speedups carry a few percent of timing noise beyond their
intervals. Acceptance and τ do not depend on timing.

Prior work: workload-dependent acceptance is well known. Spec-Bench reports per-task
speedups, and "Acceptance Dynamics Across Cognitive Domains in Speculative Decoding"
([arXiv:2604.14682](https://arxiv.org/abs/2604.14682)) reports task type as a stronger
predictor of acceptance than draft-tree depth. Combining speculative with
grammar-guided decoding for function calls is implemented in serving stacks (see NVIDIA's
[TensorRT-LLM write-up](https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog12_Combining_Guided_Decoding_and_Speculative_Decoding.html)).
A short search did not find a published tool-call against prose measurement of acceptance
and speedup, but it was not an exhaustive review, so this is a small measurement on one
setup and not a claim of novelty.

```bash
./scripts/run_toolcall.sh                         # timed runs -> results/toolcall/{raw,prose-raw}/
uv run specdec-bench report-toolcall --annotate   # tables + verdict (tokenizer only, no GPU)
```

## Problem

Single-stream decoding of a 7B model on a laptop is memory-bandwidth bound:
every token needs one pass over ~4 GB of 4-bit weights. Speculative decoding
amortises that pass by letting a cheap *drafter* propose several tokens that the
*target* verifies in one forward pass. Whether it pays off depends on two
things this repo measures directly instead of assuming:

1. **How often the drafts are right** (acceptance), which depends on the task;
2. **How much a multi-token verify pass actually costs** on this hardware, which
   is *not* free on Apple GPUs (see the microbenchmark below).

## Methods

All methods use the same target, `mlx-community/Qwen2.5-7B-Instruct-4bit`, the
chat template, greedy decoding and `max_new_tokens=256`.

| name | what it does |
|---|---|
| `baseline` | plain autoregressive decoding with mlx-lm's `generate_step` (pipelined with `async_eval`; the strong reference) |
| `ar-engine` | this repo's engine with no drafter: measures the engine's own overhead vs. `baseline` |
| `mlxlm-draft-k4` | mlx-lm's built-in `speculative_generate_step`, 0.5B draft, k=4 (an external reference implementation) |
| `draft-k{2,4,6}` | this repo's draft-model speculative decoding: `Qwen2.5-0.5B-Instruct-4bit` proposes k greedy tokens, the target verifies them in one pass |
| `draft1.5b-k4` | same with `Qwen2.5-1.5B-Instruct-4bit` as the draft |
| `pld` | prompt-lookup decoding (Saxena, 2023): match the last 3/2/1-gram against the context, propose the next 10 tokens that followed it; no draft model |
| `hybrid-k4` | **(this repo)** PLD when a ≥2-gram match exists, otherwise the 0.5B draft with k=4 |
| `adaptive` | **(this repo)** 0.5B draft whose k (1..8) is re-chosen every step by a cost model |
| `hybrid-adaptive` | **(this repo)** cost-aware hybrid: both PLD and the draft model are scored by the same cost model, and the one with the higher predicted tokens/second is used at each step |

### Verification and KV-cache rollback (`engine.py`)

Each step the target runs **one** forward pass over `[pending] + draft`
(`pending` = last committed token, not yet in the cache). With greedy decoding,
the longest draft prefix that equals the target's argmax is accepted and the
target's own token at the first mismatch (or a bonus token after a full accept)
is appended, so every emitted token is exactly the target's greedy choice.

Rollback is done by bookkeeping rather than by special cases: `CachedLM` keeps,
next to each model's KV cache, the exact list of token ids stored in it. Before
any forward pass, `sync(context)` trims the cache back to the longest common
prefix with the committed context and returns only the tokens still to feed.
The same mechanism serves the target (rejected draft positions) and the draft
model (its own rejected drafts, and the tokens it never saw while PLD was
drafting in the hybrid). The k draft-model steps are built as one lazy MLX
graph and evaluated together with the verify pass, so each step costs a single
host-GPU sync.

### The cost model behind `adaptive` / `hybrid-adaptive` (`drafters.py`)

* **Acceptance estimate.** Each verify step yields `n` accepted tokens and one
  rejection if `n < k`; with a geometric acceptance model the MLE of the
  per-token acceptance rate is `successes / (successes + failures)`. Counts are
  exponentially decayed (0.9 per step) with a Beta(1,1) prior. PLD and the draft
  model keep separate estimates.
* **Latency model.** At start-up the runner measures, on the device, the target's
  forward latency for 1..9 tokens and the draft model's single-step latency
  (`measure_costs`, stored in `results/raw/<method>.env.json`).
* **Choice.** With `E(α,k) = (1-α^{k+1})/(1-α)` expected tokens per step
  (Leviathan et al., 2023), pick `k` maximising `E(α,k) / (T_verify(k+1) + k·T_draft)`.
  The hybrid scores PLD with `T_draft = 0` (its draft length capped by the
  match) and switches to whichever source predicts more tokens per second.

The idea is deliberately simple; the point is that the k that maximises speed
depends on the measured verify-cost curve of the hardware, not just on acceptance.

## Key findings

1. **On this GPU, short drafts win.** A target forward pass costs about the same for
   1–3 tokens (34–35 ms at a 512-token context) but 43 ms for 4, 56 ms for 5 and
   108 ms for 9 tokens (`results/microbench.json`). So draft-k2 (1.44x) beats draft-k4
   (1.20x) and draft-k6 (0.95x, slower than baseline), even though τ rises from 2.20 to
   3.16. The usual GPU intuition that verifying more tokens is nearly free does not
   hold here.

   ![verify latency](results/verify_latency.png)

2. **The cost-model adaptive drafter finds the best k without a sweep.** `adaptive`
   (1.44x [1.37, 1.53], 36.5 tok/s) ties the best fixed draft length (draft-k2, 1.44x
   [1.37, 1.53]) because it picks k = 2 on 91.8% of verify steps on its own. It beats
   mlx-lm's built-in speculative decoding at k = 4 (`mlxlm-draft-k4`, 1.23x [1.15, 1.33],
   31.2 tok/s) and this repo's draft-k4 (1.20x). It does **not** beat a well-tuned fixed k.
   Its value is that it doesn't need a per-device sweep.

3. **Negative result: prompt lookup does not help on this setup.** With 10-token
   drafts, PLD is 0.62x (slower than baseline in every category): only 7% of its
   draft tokens are accepted, and long verify passes are expensive (finding 1).
   With 2-token drafts (`pld-k2`) it reaches 1.16x [1.13, 1.19] and needs no extra
   memory (4.70 GB, same as baseline), but it is still below the 0.5B draft model.
   The PLD/draft hybrids inherit this: `hybrid-k4` 1.04x, and the cost-aware
   `hybrid-adaptive` 1.42x [1.35, 1.50], no better than `adaptive` alone. Its PLD drafts
   (13.0% of proposed tokens) are accepted at 0.41 vs 0.64 for the draft model.
4. **A bigger draft is not better.** The 1.5B draft raises acceptance (0.56 vs 0.46)
   and τ (3.20 vs 2.82) over the 0.5B draft at k = 4, but its slower steps cut the
   speedup to 1.07x [1.01, 1.15], and it uses 0.46 GB more memory (5.74 vs 5.28 GB peak).
5. **Speedup depends heavily on the task.** For the best method, math reasoning gets
   1.89x and multi-turn 1.65x, but summarization only 1.24x and RAG 1.30x
   (`adaptive`, per-category table).
6. **Engine overhead is small.** This repo's engine without a drafter (`ar-engine`)
   runs at 0.97x of mlx-lm's pipelined loop, so the speedups are not an artefact of
   a weak baseline.

### Losslessness

Under greedy decoding every method should reproduce the baseline token for token.
Most do: 41–46 of 48 prompts match exactly for each speculative method, including
mlx-lm's own implementation (42/48). `specdec-bench investigate` examined all 39
mismatching (method, prompt) pairs (`results/mismatches.json`) and found:

* All 39 divergences fall on just 11 prompts, and the same divergence point often
  recurs across methods (e.g. one prompt diverges at the same token in 8 methods).
* At every divergence the baseline's and the method's tokens are the target's **top two**
  candidates in a teacher-forced pass (the method's token is ranked second in 32 of 39
  cases and first in the other 7, where that pass itself breaks the tie the other way),
  with a top-2 logit gap of at most 0.078. In 37 of 39 cases the gap is ≤ 0.016,
  about one float16 rounding step at these logit magnitudes (13–31), and in 5 it is exactly 0.
* Re-running the baseline path (one token per forward pass) always reproduces the
  baseline token (39/39). Feeding the last 5 tokens in one multi-token pass instead
  flips the argmax in 5 of 39 cases.

This is consistent with floating-point non-associativity: multi-token (verify)
forward passes use different kernels and reduction orders than 1-token passes, so
near-tied logits can flip. It is not consistent with an acceptance or rollback bug,
which would not be confined to near-ties. After a flip, outputs diverge but stay
fluent. The model-free unit tests check exact equivalence with a deterministic fake
model, including KV-cache rollback.

## Reproduce

```bash
uv sync                                   # Python 3.12, mlx, mlx-lm (versions pinned in uv.lock)
uv run pytest -q                          # model-free unit tests (fake model with a real KV-rollback contract)
uv run specdec-bench microbench           # target/draft forward latency vs. tokens -> results/microbench.json
N=8 ./scripts/run_all.sh                  # every method -> results/raw/<method>.jsonl (~1 h on an M3 Pro)
uv run specdec-bench run --method draft-k4 --n-per-category 8   # or a single method
uv run specdec-bench investigate          # diagnose any output mismatch vs. baseline
uv run specdec-bench report               # tables + plots from results/ only (no model, no GPU)
uv run specdec-bench serve                # interactive results page on http://127.0.0.1:8000/
```

Models download from the Hugging Face Hub on first use (~5.5 GB). `run` is
resumable: it appends to `results/raw/<method>.jsonl` and skips finished prompts.

Each per-prompt record stores the prompt length, generated token ids, wall time,
time to first token, verify steps, proposed/accepted draft tokens (split by
draft source), the histogram of draft lengths and peak MLX memory.

## Benchmark hygiene

* Same 48 prompts, same order, for every method; a 2-prompt warmup per process.
* Each method runs in its own process; `mx.clear_cache()` and
  `mx.reset_peak_memory()` before every prompt.
* Timed runs held an exclusive lock so that other GPU jobs on this (shared)
  machine did not run concurrently; see Limitations.
* Drift control: the baseline is measured first and again last (`baseline-repeat`).
  In the reported run they agree to 1.00 [1.00, 1.00].
* Speedup is a throughput ratio (Σ tokens / Σ end-to-end seconds, including
  prefill of target and draft) with a **paired** percentile bootstrap over prompts.
* Versions and hardware are recorded in `results/raw/*.env.json`.

## Deviations from Spec-Bench

* **Subset:** 8 prompts per category (48 total), sampled with a fixed seed
  (`data.select_subset`, seed 0), to fit a ~2 h compute budget. Spec-Bench uses all 480.
* **Multi-turn:** only the *first* turn of the 80 MT-bench questions is used, so
  "multi_turn" here means MT-bench-style open-ended single-turn prompts.
* **Model family:** Qwen2.5 4-bit MLX checkpoints instead of Vicuna; MLX on
  Apple Silicon instead of PyTorch on an A100.

## Limitations

* One machine, one target model, greedy decoding only, batch size 1.
* n = 8 per category gives wide per-category CIs; treat category-level differences
  smaller than the CI width as noise.
* The machine was shared with other jobs. A first full run was discarded: its
  end-of-run baseline repeat was 1.43x faster than its initial baseline, because CPU-heavy
  jobs from other projects were running during the first measurements. Its raw data and summary are
  kept in `results/run1-contended/` for transparency, and no number in this README
  comes from it. The reported run (`results/raw/`) was taken on an otherwise idle
  machine, and its drift control is clean, but small perturbations cannot be ruled out.
* The adaptive policy's latency model is measured once per run at a 512-token
  context; verify cost grows with context length (see microbenchmark), which the
  policy ignores.
* `mlxlm-draft-k4` does not expose the number of proposed tokens, so its
  acceptance rate is not reported.

## References

* Xia et al., *Unlocking Efficiency in Large Language Model Inference: A Comprehensive
  Survey of Speculative Decoding* (Spec-Bench), Findings of ACL 2024. Data: Apache-2.0.
* Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
* Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*, 2023.
* Saxena, *Prompt Lookup Decoding*, 2023, github.com/apoorvumang/prompt-lookup-decoding.
* MLX and mlx-lm, Apple, github.com/ml-explore.

## License

Apache-2.0 (see `LICENSE`). `data/question.jsonl` is from Spec-Bench (Apache-2.0).
