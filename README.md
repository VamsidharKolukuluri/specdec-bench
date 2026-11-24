# specdec-bench: lossless speculative decoding on Apple Silicon (MLX)

A small, reproducible, honestly-reported comparison of speculative-decoding
methods for a 7B chat model running locally on a laptop GPU (Apple M3 Pro,
18 GB unified memory), on the six task categories of
[Spec-Bench](https://github.com/hemingkx/Spec-Bench).

Every method is **lossless under greedy decoding** (the output token ids must
equal plain autoregressive decoding), and this is checked per prompt, not assumed.

__RESULTS__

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

__FINDINGS__

## Reproduce

```bash
uv sync                                   # Python 3.12, mlx, mlx-lm (versions pinned in uv.lock)
uv run pytest -q                          # model-free unit tests (fake model with a real KV-rollback contract)
uv run specdec-bench microbench           # target/draft forward latency vs. tokens -> results/microbench.json
N=8 ./scripts/run_all.sh                  # every method -> results/raw/<method>.jsonl (~1.5 h on an M3 Pro)
uv run specdec-bench run --method draft-k4 --n-per-category 8   # or a single method
uv run specdec-bench investigate          # diagnose any output mismatch vs. baseline
uv run specdec-bench report               # tables + plots from results/ only (no model, no GPU)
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
* The machine was shared with other jobs. Timed runs were serialised with a lock,
  but background processes could still perturb timings by a few percent.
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
