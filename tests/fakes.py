"""A tiny deterministic 'language model' with a trimmable KV cache.

The next token is a hash of the *entire* cached history, so any off-by-one in
cache rollback changes every later prediction and the tests catch it.
"""

import mlx.core as mx

V = 50


class FakeCache:
    def __init__(self):
        self.toks: list[int] = []

    def trim(self, n: int) -> int:
        n = min(n, len(self.toks))
        if n:
            del self.toks[-n:]
        return n

    @property
    def state(self):
        return mx.array(self.toks or [0])


class FakeLM:
    """``model(x[None], cache=[c])`` -> one-hot logits (1, L, V)."""

    def __init__(self, mult: int = 7, salt: int = 3, period: int | None = None):
        self.mult, self.salt, self.period = mult, salt, period
        self.calls = 0

    def next_token(self, history: list[int]) -> int:
        if self.period:  # repetitive text -> prompt lookup can hit
            return history[-self.period] if len(history) >= self.period else 1
        return (sum(h * (i + 1) for i, h in enumerate(history)) * self.mult + self.salt) % V

    def __call__(self, x, cache):
        self.calls += 1
        c = cache[0]
        rows = []
        for t in x[0].tolist():
            c.toks.append(int(t))
            rows.append(self.next_token(c.toks))
        return mx.eye(V)[mx.array(rows)][None] * 10.0


def make_cache(model):
    return [FakeCache()]


def reference_greedy(model: FakeLM, prompt: list[int], max_new: int, eos=()) -> list[int]:
    hist, out = list(prompt), []
    for _ in range(max_new):
        t = model.next_token(hist)
        if t in eos:
            break
        out.append(t)
        hist.append(t)
    return out
