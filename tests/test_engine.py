import pytest
from fakes import FakeLM, make_cache, reference_greedy

from specdec_bench.drafters import HybridDrafter, ModelDrafter, PromptLookupDrafter
from specdec_bench.engine import CachedLM, SpecEngine, common_prefix_len, greedy_accept

PROMPTS = [[1, 2, 3], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11], [5] * 20]


def test_greedy_accept():
    assert greedy_accept([], [4]) == 0
    assert greedy_accept([1, 2, 3], [1, 2, 3, 9]) == 3
    assert greedy_accept([1, 2, 3], [1, 5, 3, 9]) == 1
    assert greedy_accept([1, 2, 3], [0, 2, 3, 9]) == 0
    with pytest.raises(ValueError):
        greedy_accept([1, 2], [1, 2])


def test_common_prefix_len():
    assert common_prefix_len([1, 2, 3], [1, 2, 3, 4]) == 3
    assert common_prefix_len([1, 2, 3], [1, 9, 3]) == 1
    assert common_prefix_len([], [1]) == 0


def test_cachedlm_sync_rolls_back_rejected_tokens():
    lm = CachedLM(FakeLM(), make_cache)
    lm.prefill([1, 2, 3])
    lm.forward([4, 5, 6])  # pretend 4 accepted, 5 and 6 rejected
    feed = lm.sync([1, 2, 3, 4, 7])
    assert feed == [7]
    assert lm.tokens == [1, 2, 3, 4]
    assert lm.cache[0].toks == [1, 2, 3, 4]  # the real cache was trimmed too


def _engine(drafter, target=None, eos=()):
    target = target or FakeLM()
    return SpecEngine(CachedLM(target, make_cache), drafter, set(eos)), target


def _drafters(period=None):
    return {
        "ar": None,
        "oracle": ModelDrafter(CachedLM(FakeLM(period=period), make_cache), k=4),
        "bad": ModelDrafter(CachedLM(FakeLM(mult=11, salt=1), make_cache), k=3),
        "pld": PromptLookupDrafter(k=5),
        "hybrid": HybridDrafter(ModelDrafter(CachedLM(FakeLM(mult=11), make_cache), k=2)),
    }


@pytest.mark.parametrize("name", ["ar", "oracle", "bad", "pld", "hybrid"])
@pytest.mark.parametrize("prompt", PROMPTS)
@pytest.mark.parametrize("max_new", [1, 2, 17])
def test_engine_is_lossless(name, prompt, max_new):
    eng, target = _engine(_drafters()[name])
    st = eng.generate(prompt, max_new)
    assert st.tokens == reference_greedy(FakeLM(), prompt, max_new)
    assert len(st.tokens) == max_new
    assert 0 <= st.accepted <= st.proposed


@pytest.mark.parametrize("name", ["ar", "oracle", "pld", "hybrid"])
def test_engine_lossless_on_repetitive_target(name):
    eng, _ = _engine(_drafters(period=3)[name], target=FakeLM(period=3))
    st = eng.generate([1, 2, 3, 4, 5], 30)
    assert st.tokens == reference_greedy(FakeLM(period=3), [1, 2, 3, 4, 5], 30)
    if name in ("pld", "hybrid", "oracle"):
        assert st.accepted > 0
        assert st.steps < 30  # fewer target passes than tokens


def test_perfect_drafter_accepts_everything():
    eng, target = _engine(_drafters()["oracle"])
    st = eng.generate([1, 2, 3], 21)  # 4 steps x (4 drafts + 1 bonus) + 1
    assert st.accepted == st.proposed
    assert st.steps == 5
    assert target.calls == 1 + 5  # one prefill + one verify per step


def test_drafter_cache_stays_consistent_after_rejections():
    d = _drafters()["bad"]
    eng, _ = _engine(d)
    st = eng.generate([1, 2, 3], 25)
    ctx = [1, 2, 3] + st.tokens
    # every token recorded in the draft cache is a real committed token or a
    # tail of (rejected) drafts that the next sync() will roll back
    p = common_prefix_len(d.lm.tokens, ctx)
    assert d.lm.cache[0].toks == d.lm.tokens
    assert p >= len(ctx) - 4


def test_eos_stops_generation_and_is_excluded():
    ref = reference_greedy(FakeLM(), [1, 2, 3], 40)
    eos = ref[10]
    for name in ["ar", "oracle", "pld"]:
        eng, _ = _engine(_drafters()[name], eos={eos})
        st = eng.generate([1, 2, 3], 40)
        assert st.tokens == reference_greedy(FakeLM(), [1, 2, 3], 40, eos={eos})
        assert eos not in st.tokens
