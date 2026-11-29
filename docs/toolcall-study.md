# Tool-call study: plan and decision rule

Written and committed before any timed run of this study. A 3-prompt smoke test of
the new code path (`--suite toolcall --limit 3`, method `draft-k4`, not kept) was run
first to check that the prompts render and the model emits tool calls; on those three
prompts the draft acceptance was high, so the direction of the hypothesis was already
suspected when this was written. No full run, timing comparison or prose control had
been run.

## Question

Does speculative decoding pay off more when the target is emitting tool calls
(JSON inside `<tool_call>` tags) than when it writes prose?

## Setup

- Same target, drafter, engine, methods and greedy decoding as the main benchmark;
  256 new tokens at most.
- **Tool-call set:** 48 prompts in `data/toolcall.jsonl`, a seeded sample of
  NousResearch/hermes-function-calling-v1 (single-turn split, Apache-2.0). Each has 2 to 8
  tool schemas and one user request, rendered with Qwen2.5's own tool chat template.
- **Prose control, same session:** the first 4 prompts per Spec-Bench category (24
  prompts, a prefix of the main run's 48), run right after the tool-call prompts for
  each method.
- Methods: `baseline`, `draft-k2`, `draft-k4`, `draft-k6`, `pld-k2`, `adaptive`,
  `baseline-repeat` (drift control), in that order (`scripts/run_toolcall.sh`).

## Metrics

- **Acceptance** = accepted / proposed draft tokens, and **τ** = generated tokens per
  target forward pass. Neither depends on timing.
- **Speedup, end to end** = throughput ratio to the baseline including prompt
  processing, as in the main benchmark.
- **Speedup, decode phase** = the same ratio over the time after the first verify
  step (tokens after the first step / (total − time to first token)). The tool-call
  prompts are several hundred tokens long and their outputs can be short, so prompt
  processing is a much larger share of their wall time than for the prose prompts;
  the decode-phase number removes that difference.
- Paired bootstrap over prompts for each speedup (as in the main report). The
  tool-call and prose sets have different prompts, so contrasts between them resample
  each set independently (10,000 draws, percentile 95% interval).

## Decision rule

Two primary comparisons, fixed here:

1. **P1, predictability.** `draft-k4` acceptance on the tool-call set minus the prose
   control is at least +0.10, with a 95% interval that excludes 0.
2. **P2, speed.** The decode-phase speedup of `adaptive` (the main benchmark's best
   method) on the tool-call set divided by its decode-phase speedup on the prose
   control is above 1, with a 95% interval that excludes 1.

Verdict: **supported** if both hold; **more predictable but not faster** if only P1
holds; **not supported** otherwise. All 48 tool-call prompts count, including any where
the model answers in prose instead of calling a tool; a sensitivity line restricted to
outputs that contain a tool call is reported next to it.

Everything else is descriptive and is labelled exploratory: the other methods, the
end-to-end numbers, the split of each output into tool-call spans and free text, and
whether the calls parse as JSON.

## Known limits, stated up front

- One target (7B, 4-bit), one drafter family, one laptop, 48 + 24 prompts.
- The prose control is half the size of the main run's prose set and comes from
  another session than the main benchmark's numbers; only the same-session control is
  used for the contrasts.
- Greedy decoding with no grammar constraint. Constrained decoding changes what both
  models may emit and is not tested.
- These are single first-turn tool calls with long, argument-rich requests; they are
  not multi-step agent loops with tool results in the context.

## Deviation from this plan (added after the runs)

`draft-k6` and `pld-k2` were not run. The GPU was needed for other work, so the session
was cut to the five methods the decision rule depends on (`baseline`, `draft-k2`,
`draft-k4`, `adaptive`, `baseline-repeat`). The cut was made while `draft-k4` was still
running, before any contrast between the two prompt sets had been computed for
`draft-k4` or `adaptive`. Neither dropped method enters the decision rule.

The machine was not idle: another process was compiling during parts of the session
(the load average and the top CPU users at the start of every run are in
`results/toolcall/summary.json` under `machine_state`). The drift control on the
tool-call set came out at 0.96, not 1.00, so read the tool-call speedups as
accurate to a few percent, not to the width of their bootstrap intervals.
