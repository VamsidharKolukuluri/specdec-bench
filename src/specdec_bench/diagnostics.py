"""Latency micro-benchmark and losslessness-mismatch investigation."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from .data import load_questions, select_subset
from .engine import CachedLM
from .runner import DRAFTS, TARGET, chat_prompt, env_info, measure_costs


def microbench(out: Path, max_len: int = 16, ctx_lens: tuple[int, ...] = (512, 2048)) -> None:
    """Forward latency of the target for L = 1..max_len new tokens (the cost
    of one verify step with L-1 draft tokens) and of one step of each draft."""
    model, _ = load(TARGET)
    target = CachedLM(model, make_prompt_cache)
    res: dict = {"env": env_info(), "max_len": max_len, "by_ctx": {}}
    for ctx in ctx_lens:
        row = {}
        for name, repo in DRAFTS.items():
            dmodel, _ = load(repo)
            verify, dcost = measure_costs(
                target, CachedLM(dmodel, make_prompt_cache), max_len, ctx_len=ctx
            )
            row["target_verify_s"] = verify
            row[f"draft_{name}_step_s"] = dcost
            del dmodel
        res["by_ctx"][str(ctx)] = row
        print(
            f"ctx={ctx}: "
            + " ".join(f"L{L}={v * 1e3:.1f}ms" for L, v in enumerate(row["target_verify_s"]) if L)
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))


def _load_raw(raw: Path) -> dict[str, dict[int, dict]]:
    out = {}
    for f in sorted(raw.glob("*.jsonl")):
        recs = [json.loads(line) for line in f.open()]
        out[f.stem] = {r["question_id"]: r for r in recs}
    return out


def investigate(raw: Path, out: Path) -> None:
    """For each (method, prompt) whose tokens differ from the baseline, find
    the first divergent position and measure, with one teacher-forced target
    forward pass over the shared prefix, the logit gap between the baseline's
    token and the method's token there. A gap near zero means the two tokens
    are numerically tied and the divergence comes from fp reduction order
    (different kernels for 1-token vs. multi-token forward passes), not a
    verification bug."""
    data = _load_raw(raw)
    base = data.pop("baseline")
    cases = []
    for meth, recs in data.items():
        for qid, r in recs.items():
            b = base.get(qid)
            if b is None or r["output_ids"] == b["output_ids"]:
                continue
            bo, mo = b["output_ids"], r["output_ids"]
            j = next(
                (i for i, (x, y) in enumerate(zip(bo, mo, strict=False)) if x != y),
                min(len(bo), len(mo)),
            )
            cases.append(
                {
                    "method": meth,
                    "question_id": qid,
                    "category": r["category"],
                    "diverge_at": j,
                    "baseline_len": len(bo),
                    "method_len": len(mo),
                    "baseline_tok": bo[j] if j < len(bo) else None,
                    "method_tok": mo[j] if j < len(mo) else None,
                }
            )
    print(f"{len(cases)} mismatching (method, prompt) pairs")
    if cases:
        model, tok = load(TARGET)
        qs = {q["question_id"]: q for q in select_subset(load_questions(), 80)}
        for c in cases:
            prompt = chat_prompt(tok, qs[c["question_id"]]["prompt"])
            prefix = prompt + base[c["question_id"]]["output_ids"][: c["diverge_at"]]
            # (a) one teacher-forced forward pass over the whole prefix
            logits = model(mx.array(prefix)[None])[0, -1].astype(mx.float32)
            top = mx.argsort(-logits)[:2].tolist()
            c["teacher_forced_top2"] = top
            c["top2_logit_gap"] = float(logits[top[0]] - logits[top[1]])
            for key in ("baseline_tok", "method_tok"):
                t = c[key]
                c[key.replace("tok", "logit")] = float(logits[t]) if t is not None else None
            # (b) the baseline's numerics: prefill the prompt, then 1 token per pass
            # (c) a verify-like pass: same cache, but the last W tokens in ONE pass
            c["argmax_1tok_path"] = _argmax_after(model, prompt, prefix, window=1)
            c["argmax_5tok_path"] = _argmax_after(model, prompt, prefix, window=5)
            print(json.dumps(c))
    out.write_text(json.dumps(cases, indent=2))


def _argmax_after(model, prompt: list[int], prefix: list[int], window: int) -> int:
    """Argmax at the end of ``prefix``: prompt[:-1] is prefilled, the generated
    part is fed one token per forward pass except the last ``window`` tokens,
    which go in a single multi-token pass (as in speculative verification)."""
    lm = CachedLM(model, make_prompt_cache)
    lm.prefill(prompt[:-1])
    rest = prefix[len(prompt) - 1 :]
    head, tail = rest[: max(len(rest) - window, 0)], rest[max(len(rest) - window, 0) :]
    for t in head:
        mx.eval(lm.forward([t]))
    return int(mx.argmax(lm.forward(tail)[-1]).item())
