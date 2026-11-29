"""Greedy draft-then-verify speculative decoding engine.

The engine is model-agnostic: anything callable as ``model(x[None], cache=c)``
returning logits of shape ``(1, L, V)`` with a list of trimmable KV caches
(mlx-lm models, or the tiny fake model used in the tests) works.

One decoding step:

1. The drafter proposes ``d >= 0`` tokens continuing the committed context.
2. The target runs ONE forward pass over ``[pending] + draft`` (``d + 1``
   tokens), where ``pending`` is the last committed token not yet in its KV cache.
3. Greedy verification: accept the longest prefix of the draft that equals the
   target's argmax at each position, then append the target's own token at the
   first mismatch (or the bonus token after a fully accepted draft).
4. Roll back the target KV cache by the ``d - n_accepted`` rejected positions.

Under greedy decoding this is lossless by construction: every emitted token is
the target's argmax given the exact committed prefix.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import mlx.core as mx


def common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    """Length of the longest common prefix of two token sequences."""
    m = min(len(a), len(b))
    if list(a[:m]) == list(b[:m]):  # fast path: C-level comparison
        return m
    i = 0
    while i < m and a[i] == b[i]:
        i += 1
    return i


def greedy_accept(draft: Sequence[int], target: Sequence[int]) -> int:
    """Number of draft tokens accepted under greedy verification.

    ``target[i]`` is the target's argmax prediction for the position that
    ``draft[i]`` occupies, so ``len(target) == len(draft) + 1``.
    """
    if len(target) != len(draft) + 1:
        raise ValueError("target must have exactly one more token than draft")
    n = 0
    for d, t in zip(draft, target, strict=False):
        if d != t:
            break
        n += 1
    return n


class CachedLM:
    """A model plus its KV cache plus the exact token ids stored in that cache.

    Keeping the token list next to the cache makes rollback trivial and
    checkable: :meth:`sync` trims the cache back to the longest prefix shared
    with the desired context and returns the tokens that still need a forward
    pass. This is used for both the target and the draft model.
    """

    def __init__(self, model: Any, make_cache, prefill_chunk: int = 2048):
        self.model = model
        self._make_cache = make_cache
        self.prefill_chunk = prefill_chunk
        self.reset()

    def reset(self) -> None:
        self.cache = self._make_cache(self.model)
        self.tokens: list[int] = []

    def trim_to(self, n: int) -> None:
        excess = len(self.tokens) - n
        if excess > 0:
            for c in self.cache:
                c.trim(excess)
            del self.tokens[n:]

    def sync(self, context: Sequence[int]) -> list[int]:
        """Roll the cache back to the common prefix with ``context``.

        Returns ``context[p:]``, the suffix the cache has not seen yet.
        """
        p = common_prefix_len(self.tokens, context)
        self.trim_to(p)
        return list(context[p:])

    def forward(self, tokens: list[int] | mx.array) -> mx.array:
        """Lazy forward pass; returns logits ``(L, V)``. Records ``tokens``
        as cached only if given as a Python list (else call :meth:`record`)."""
        x = tokens if isinstance(tokens, mx.array) else mx.array(tokens, dtype=mx.uint32)
        logits = self.model(x[None], cache=self.cache)[0]
        if not isinstance(tokens, mx.array):
            self.tokens.extend(tokens)
        return logits

    def record(self, tokens: Sequence[int]) -> None:
        self.tokens.extend(int(t) for t in tokens)

    def prefill(self, tokens: Sequence[int]) -> None:
        """Process ``tokens`` in chunks and materialise the cache."""
        tokens = list(tokens)
        for s in range(0, len(tokens), self.prefill_chunk):
            self.forward(tokens[s : s + self.prefill_chunk])
            mx.eval([c.state for c in self.cache])


class Drafter(Protocol):
    name: str

    def start(self, prompt: Sequence[int]) -> None: ...

    def propose(self, context: Sequence[int]) -> tuple[list[int] | mx.array, str]:
        """Return (draft tokens, source tag). May return a lazy mx.array."""
        ...

    def observe(self, source: str, n_proposed: int, n_accepted: int) -> None: ...


@dataclass
class GenStats:
    tokens: list[int] = field(default_factory=list)
    steps: int = 0  # target verify forward passes (after prefill)
    proposed: int = 0
    accepted: int = 0
    by_source: dict[str, list[int]] = field(default_factory=dict)  # src -> [steps, prop, acc]
    k_hist: dict[int, int] = field(default_factory=dict)
    # one [proposed, accepted] pair per verify step, in order; a step emits accepted + 1
    # tokens (fewer only when it is cut by EOS), so this maps drafts to output positions
    step_log: list[list[int]] = field(default_factory=list)
    prefill_s: float = 0.0
    ttft_s: float = 0.0
    total_s: float = 0.0


class SpecEngine:
    def __init__(self, target: CachedLM, drafter: Drafter | None, eos_ids: set[int]):
        self.target = target
        self.drafter = drafter
        self.eos_ids = set(eos_ids)

    def generate(self, prompt: Sequence[int], max_new_tokens: int) -> GenStats:
        st = GenStats()
        t0 = time.perf_counter()
        self.target.reset()
        self.target.prefill(prompt[:-1])
        if self.drafter is not None:
            self.drafter.start(prompt)
        st.prefill_s = time.perf_counter() - t0

        context = list(prompt)
        out = st.tokens
        while len(out) < max_new_tokens:
            remaining = max_new_tokens - len(out)
            draft: list[int] | mx.array = []
            src = "none"
            if self.drafter is not None and remaining > 1:
                draft, src = self.drafter.propose(context)
                if isinstance(draft, list):
                    draft = draft[: remaining - 1]
                elif draft.size > remaining - 1:
                    draft = draft[: remaining - 1]
            feed = self.target.sync(context)  # == [pending]; cache rolled back
            if isinstance(draft, mx.array) and draft.size > 0:
                x = mx.concatenate([mx.array(feed, dtype=mx.uint32), draft.astype(mx.uint32)])
                logits = self.target.forward(x)
                pred = mx.argmax(logits, axis=-1)
                mx.eval(pred, draft)
                draft_l = draft.tolist()
                self.target.record(feed + draft_l)
            else:
                draft_l = list(draft)
                logits = self.target.forward(feed + draft_l)
                pred = mx.argmax(logits, axis=-1)
                mx.eval(pred)
            pred_l = pred.tolist()[-(len(draft_l) + 1) :]
            n = greedy_accept(draft_l, pred_l)
            new = draft_l[:n] + [pred_l[n]]

            st.steps += 1
            st.proposed += len(draft_l)
            st.accepted += n
            s = st.by_source.setdefault(src, [0, 0, 0])
            s[0] += 1
            s[1] += len(draft_l)
            s[2] += n
            st.k_hist[len(draft_l)] = st.k_hist.get(len(draft_l), 0) + 1
            st.step_log.append([len(draft_l), n])
            if self.drafter is not None and draft_l:
                self.drafter.observe(src, len(draft_l), n)

            done = False
            for j, tok in enumerate(new):
                if tok in self.eos_ids:
                    new = new[:j]
                    done = True
                    break
            if st.steps == 1:
                st.ttft_s = time.perf_counter() - t0
            out.extend(new)
            context.extend(new)
            if done:
                break
            # The rejected positions are trimmed lazily by the next sync().
        st.total_s = time.perf_counter() - t0
        return st
