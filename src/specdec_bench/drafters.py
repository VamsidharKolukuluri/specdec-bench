"""Draft proposers: draft model, prompt lookup, and the hybrid/adaptive variants."""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx

from .engine import CachedLM
from .ngram import find_ngram_draft


class ModelDrafter:
    """Small autoregressive draft model proposing ``k`` greedy tokens.

    The k draft steps are built as one lazy MLX graph (no host sync); the
    engine evaluates it together with the target's verify pass.
    """

    def __init__(self, lm: CachedLM, k: int = 4, name: str = "draft"):
        self.lm = lm
        self.k = k
        self.name = name

    def start(self, prompt: Sequence[int]) -> None:
        self.lm.reset()
        self.lm.prefill(prompt[:-1])

    def draft(self, context: Sequence[int], k: int) -> mx.array:
        feed = self.lm.sync(context)  # rollback of rejected draft tokens happens here
        y = mx.array(feed, dtype=mx.uint32)
        self.lm.record(feed)
        toks = []
        for _ in range(k):
            logits = self.lm.model(y[None], cache=self.lm.cache)[0, -1]
            y = mx.argmax(logits, axis=-1, keepdims=True).astype(mx.uint32)
            toks.append(y)
        out = mx.concatenate(toks)
        # The first k-1 draft tokens were fed back into the draft cache; the
        # last one was not. Record them once their values are known.
        self._pending_record = out[: k - 1]
        return out

    def propose(self, context):
        return self.draft(context, self.k), "draft"

    def finalize(self) -> None:
        """Record the draft tokens that entered the draft KV cache."""
        if getattr(self, "_pending_record", None) is not None:
            self.lm.record(self._pending_record.tolist())
            self._pending_record = None

    def observe(self, source, n_proposed, n_accepted) -> None:
        self.finalize()


class PromptLookupDrafter:
    """Prompt-lookup decoding: copy the continuation of a matching n-gram."""

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1, k: int = 10, name: str = "pld"):
        self.max_ngram, self.min_ngram, self.k, self.name = max_ngram, min_ngram, k, name

    def start(self, prompt) -> None:
        pass

    def propose(self, context):
        d, _ = find_ngram_draft(context, self.max_ngram, self.min_ngram, self.k)
        return d, "pld"

    def observe(self, source, n_proposed, n_accepted) -> None:
        pass


class AcceptanceEstimator:
    """Decayed estimate of the per-token acceptance probability ``alpha``.

    Each verify step contributes ``n`` successes and one failure if the draft
    was cut short (n < k): the MLE for a geometric acceptance model. A
    Beta(1,1) prior keeps the estimate away from 0/1 early on.
    """

    def __init__(self, decay: float = 0.9, prior: float = 1.0):
        self.decay, self.prior = decay, prior
        self.s = 0.0
        self.f = 0.0

    def update(self, k: int, n: int) -> None:
        self.s = self.decay * self.s + n
        self.f = self.decay * self.f + (1.0 if n < k else 0.0)

    @property
    def alpha(self) -> float:
        return (self.s + self.prior) / (self.s + self.f + 2 * self.prior)


def expected_tokens(alpha: float, k: int) -> float:
    """Expected tokens emitted per verify step with k drafts (Leviathan et al., 2023)."""
    if alpha >= 1.0:
        return k + 1.0
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def choose_k(
    alpha: float, verify_cost: Sequence[float], draft_cost: float, k_min: int = 1, k_max: int = 8
) -> int:
    """Pick k maximising expected tokens per unit time.

    ``verify_cost[L]`` is the measured target latency for an L-token forward
    pass (index 0 unused); ``draft_cost`` is one draft-model step.
    """
    best_k, best = k_min, -math.inf
    for k in range(k_min, k_max + 1):
        cost = verify_cost[min(k + 1, len(verify_cost) - 1)] + k * draft_cost
        rate = expected_tokens(alpha, k) / cost
        if rate > best:
            best_k, best = k, rate
    return best_k


class AdaptiveModelDrafter(ModelDrafter):
    """Draft model whose k is re-chosen every step from the online acceptance
    estimate and an on-device latency model of the target and draft."""

    def __init__(self, lm, verify_cost, draft_cost, k_min=1, k_max=8, decay=0.9, name="adaptive"):
        super().__init__(lm, k=k_min, name=name)
        self.verify_cost, self.draft_cost = list(verify_cost), draft_cost
        self.k_min, self.k_max, self.decay = k_min, k_max, decay

    def start(self, prompt) -> None:
        super().start(prompt)
        self.est = AcceptanceEstimator(self.decay)

    def propose(self, context):
        k = choose_k(self.est.alpha, self.verify_cost, self.draft_cost, self.k_min, self.k_max)
        return self.draft(context, k), "draft"

    def observe(self, source, n_proposed, n_accepted) -> None:
        self.finalize()
        self.est.update(n_proposed, n_accepted)


class HybridDrafter:
    """Prompt lookup when an n-gram (n >= ``pld_min_ngram``) match exists,
    otherwise fall back to the draft model.

    Rationale: PLD drafts are free (no model call) and long when they hit
    (copying from the prompt in summarisation/RAG), while the draft model
    covers open-ended text where nothing can be copied.

    With ``cost_aware=True`` (requires an :class:`AdaptiveModelDrafter`), both
    sources share one latency model: the PLD draft length is chosen like the
    draft model's k (with zero drafting cost) from a separate PLD acceptance
    estimate, and PLD is used only when its predicted tokens/second beats the
    draft model's.
    """

    def __init__(
        self,
        model_drafter: ModelDrafter,
        pld_k: int = 10,
        pld_max_ngram: int = 3,
        pld_min_ngram: int = 2,
        cost_aware: bool = False,
        name: str = "hybrid",
    ):
        self.md = model_drafter
        self.pld_k, self.pld_max_ngram, self.pld_min_ngram = pld_k, pld_max_ngram, pld_min_ngram
        self.cost_aware = cost_aware
        if cost_aware and not isinstance(model_drafter, AdaptiveModelDrafter):
            raise ValueError("cost_aware hybrid needs an AdaptiveModelDrafter")
        self.name = name

    def start(self, prompt) -> None:
        self.md.start(prompt)
        self.pld_est = AcceptanceEstimator(getattr(self.md, "decay", 0.9))

    def _rate(self, alpha: float, k: int, draft_cost: float) -> float:
        vc = self.md.verify_cost
        return expected_tokens(alpha, k) / (vc[min(k + 1, len(vc) - 1)] + k * draft_cost)

    def propose(self, context):
        d, _ = find_ngram_draft(context, self.pld_max_ngram, self.pld_min_ngram, self.pld_k)
        if d and not self.cost_aware:
            return d, "pld"
        if d:
            md = self.md
            a_p = self.pld_est.alpha
            k_p = min(len(d), choose_k(a_p, md.verify_cost, 0.0, 1, self.pld_k))
            a_d = md.est.alpha
            k_d = choose_k(a_d, md.verify_cost, md.draft_cost, md.k_min, md.k_max)
            if self._rate(a_p, k_p, 0.0) >= self._rate(a_d, k_d, md.draft_cost):
                return d[:k_p], "pld"
        return self.md.propose(context)

    def observe(self, source, n_proposed, n_accepted) -> None:
        if source == "draft":
            self.md.observe(source, n_proposed, n_accepted)
        else:
            self.pld_est.update(n_proposed, n_accepted)
