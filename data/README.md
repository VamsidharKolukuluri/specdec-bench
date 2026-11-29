`question.jsonl` is copied verbatim from Spec-Bench
(https://github.com/hemingkx/Spec-Bench, `data/spec_bench/question.jsonl`),
Xia et al., "Unlocking Efficiency in Large Language Model Inference: A
Comprehensive Survey of Speculative Decoding", Findings of ACL 2024.
Spec-Bench is licensed under Apache-2.0.

`toolcall.jsonl` holds the 48 prompts of the tool-call study (`docs/toolcall-study.md`).
It is a seeded sample (`scripts/build_toolcall_set.py`, seed 0) of the single-turn split of
[NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1)
(`func-calling-singleturn.json`, revision `dae3e1d2`; Apache-2.0 per the dataset card).
Each row keeps that dataset's tool schemas and user request unchanged, plus its id and the
number of calls in its reference answer. The dataset's own system prompt and reference
answers are not included: prompts are rendered with Qwen2.5's native tool template at run time.
The sample is drawn from the 634 rows (of 1,893) that have 2 to 8 tools, one user turn of 40
to 1,500 characters and at least one reference call.
