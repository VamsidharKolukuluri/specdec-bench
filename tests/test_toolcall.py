"""Tool-call study: the prompt set, the span accounting and the decision rule."""

import json

import pytest
from fakes import FakeLM, make_cache

from specdec_bench.data import load_toolcall
from specdec_bench.drafters import ModelDrafter
from specdec_bench.engine import CachedLM, SpecEngine
from specdec_bench.toolcall import (
    TOOL_CLOSE,
    TOOL_OPEN,
    analyse,
    call_mask,
    decode_phase,
    span_counts,
)

OPEN, CLOSE = TOOL_OPEN, TOOL_CLOSE


def test_prompt_set_is_48_well_formed_tool_prompts():
    qs = load_toolcall()
    assert len(qs) == 48
    assert len({q["question_id"] for q in qs}) == 48
    assert len({q["source_id"] for q in qs}) == 48
    for q in qs:
        assert q["category"] == "tool_call"
        assert 2 <= len(q["tools"]) <= 8
        assert all(t["type"] == "function" and t["function"]["name"] for t in q["tools"])
        assert q["prompt"].strip() and q["ref_calls"] >= 1
        json.dumps(q["tools"])  # schemas are plain JSON


def test_call_mask_includes_tags_and_an_unclosed_call():
    assert call_mask([5, OPEN, 6, 7, CLOSE, 8]) == [False, True, True, True, True, False]
    assert call_mask([OPEN, 6, CLOSE, 9, OPEN, 7]) == [True, True, True, False, True, True]
    assert call_mask([]) == []


def test_span_counts_places_accepted_and_rejected_drafts():
    # 8 output tokens: text, text, then a 5-token call, then text.
    ids = [1, 2, OPEN, 3, 4, 5, CLOSE, 9]
    # step 1: 2 proposed, 1 accepted -> tokens 0 (draft) and 1 (target); breaks at 1 (text)
    # step 2: 4 proposed, 4 accepted -> tokens 2..5 (draft) and 6 (target); all in the call
    # step 3: 2 proposed, 0 accepted -> token 7 (target); breaks at 7 (text)
    rec = {"output_ids": ids, "step_log": [[2, 1], [4, 4], [2, 0]]}
    s = span_counts(rec)
    assert s["call"] == [5, 4, 4, 4]
    assert s["text"] == [3, 1, 4, 1]
    total = [a + b for a, b in zip(s["call"], s["text"], strict=True)]
    assert total == [8, 5, 8, 5]  # tokens, draft-supplied, proposed, accepted


def test_span_counts_without_a_step_log_only_counts_tokens():
    s = span_counts({"output_ids": [OPEN, 1, CLOSE]})
    assert s == {"call": [3, 0, 0, 0], "text": [0, 0, 0, 0]}


def test_decode_phase_drops_the_first_step():
    rec = {"new_tokens": 10, "total_s": 5.0, "ttft_s": 2.0, "step_log": [[4, 3], [4, 4]]}
    assert decode_phase(rec) == (6, 3.0)
    assert decode_phase({"new_tokens": 10, "total_s": 5.0, "ttft_s": 2.0}) == (9, 3.0)


def test_engine_step_log_accounts_for_every_token():
    target = FakeLM()
    eng = SpecEngine(
        CachedLM(target, make_cache),
        ModelDrafter(CachedLM(FakeLM(mult=11, salt=1), make_cache), k=3),
        set(),
    )
    st = eng.generate([1, 2, 3], 40)
    assert len(st.step_log) == st.steps
    assert sum(p for p, _ in st.step_log) == st.proposed
    assert sum(n for _, n in st.step_log) == st.accepted
    assert sum(n + 1 for _, n in st.step_log) == len(st.tokens)


def _rec(qid, tokens, total_s, steps, proposed, accepted, call):
    ids = ([OPEN] + [7] * (tokens - 2) + [CLOSE]) if call else [7] * tokens
    log = [[4, 4]] * steps if proposed else []
    return {
        "question_id": qid, "new_tokens": tokens, "total_s": total_s, "ttft_s": 1.0,
        "prompt_tokens": 100, "steps": steps, "proposed": proposed, "accepted": accepted,
        "output_ids": ids, "step_log": log,
    }  # fmt: skip


def _raw(n, call, spec_s, acc):
    """n prompts of 100 tokens: baseline takes 11 s, the two draft methods spec_s."""
    base = [_rec(i, 100, 11.0 + 0.01 * i, 100, 0, 0, call) for i in range(n)]
    spec = [_rec(i, 100, spec_s + 0.01 * i, 20, 80, int(80 * acc), call) for i in range(n)]
    return {"baseline": base, "draft-k4": spec, "adaptive": spec}


@pytest.mark.parametrize(
    ("tool_s", "tool_acc", "verdict"),
    [
        (3.0, 0.9, "supported"),  # more accepted and faster than prose
        (6.0, 0.9, "more predictable but not faster"),  # accepted more, same speed
        (6.0, 0.5, "not supported"),  # no difference at all
    ],
)
def test_verdict_follows_the_committed_rule(tool_s, tool_acc, verdict):
    s = analyse(_raw(12, True, tool_s, tool_acc), _raw(8, False, 6.0, 0.5), n_boot=500)
    assert s["verdict"]["verdict"] == verdict
    assert s["sensitivity_calls_only"]["n"] == 12
    assert s["output_mix"]["call_token_share"] == 1.0
    json.dumps(s)  # serialisable: no numpy types or bootstrap draws leak out
