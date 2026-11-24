from specdec_bench.ngram import find_ngram_draft


def test_no_match_returns_empty():
    assert find_ngram_draft([1, 2, 3, 4], max_ngram=3) == ([], 0)


def test_trigram_match_proposes_continuation():
    ctx = [5, 1, 2, 3, 9, 8, 7, 6, 1, 2, 3]
    assert find_ngram_draft(ctx, max_ngram=3, num_draft=3) == ([9, 8, 7], 3)


def test_most_recent_match_wins():
    ctx = [1, 2, 10, 1, 2, 20, 1, 2]
    d, n = find_ngram_draft(ctx, max_ngram=2, num_draft=1)
    assert (d, n) == ([20], 2)


def test_prefers_longer_ngram_over_more_recent_shorter_one():
    # trigram (1,2,3) occurs early; only the bigram (2,3) occurs later.
    ctx = [1, 2, 3, 40, 0, 2, 3, 50, 1, 2, 3]
    assert find_ngram_draft(ctx, max_ngram=3, num_draft=1) == ([40], 3)
    assert find_ngram_draft(ctx, max_ngram=2, num_draft=1) == ([50], 2)


def test_min_ngram_respected():
    ctx = [7, 9, 1, 2, 7]
    assert find_ngram_draft(ctx, max_ngram=3, min_ngram=2) == ([], 0)
    assert find_ngram_draft(ctx, max_ngram=3, min_ngram=1, num_draft=2) == ([9, 1], 1)


def test_num_draft_truncates_and_overlap_allowed():
    ctx = [4, 4, 4, 4]
    # suffix (4,4,4) matches at 0; continuation is ctx[3:] = [4]
    assert find_ngram_draft(ctx, max_ngram=3, num_draft=5) == ([4], 3)
    assert find_ngram_draft(list(range(10)) + list(range(3)), max_ngram=3, num_draft=4) == (
        [3, 4, 5, 6],
        3,
    )


def test_degenerate_inputs():
    assert find_ngram_draft([], 3) == ([], 0)
    assert find_ngram_draft([1], 3) == ([], 0)
    assert find_ngram_draft([1, 1], 3, num_draft=0) == ([], 0)
