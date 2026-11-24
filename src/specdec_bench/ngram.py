"""Prompt-lookup (n-gram) drafting.

Pure-Python, model-free. Given the committed token context, find the most
recent earlier occurrence of the trailing n-gram and propose the tokens that
followed it (Saxena, 2023, "Prompt Lookup Decoding").
"""

from __future__ import annotations

from collections.abc import Sequence


def find_ngram_draft(
    context: Sequence[int],
    max_ngram: int = 3,
    min_ngram: int = 1,
    num_draft: int = 10,
) -> tuple[list[int], int]:
    """Return ``(draft_tokens, matched_ngram_size)``.

    Tries n-gram sizes from ``max_ngram`` down to ``min_ngram``. For each size
    ``n`` the suffix ``context[-n:]`` is searched for in ``context[:-1]``,
    scanning right-to-left so the most recent match wins. The proposal is the
    (up to ``num_draft``) tokens that followed the match. Returns ``([], 0)``
    when nothing matches or a match has no continuation.
    """
    L = len(context)
    if num_draft <= 0 or L < 2:
        return [], 0
    ctx = list(context)
    for n in range(min(max_ngram, L - 1), min_ngram - 1, -1):
        suffix = ctx[L - n :]
        first = suffix[0]
        # A match starting at i covers ctx[i:i+n]; it must end before the
        # suffix itself starts overlapping fully, i.e. i + n <= L - 1.
        for i in range(L - n - 1, -1, -1):
            if ctx[i] == first and ctx[i : i + n] == suffix:
                cont = ctx[i + n : i + n + num_draft]
                if cont:
                    return cont, n
    return [], 0
