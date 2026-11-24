from collections import Counter

from specdec_bench.data import CATEGORIES, load_questions, select_subset


def test_spec_bench_has_six_categories_of_80():
    qs = load_questions()
    assert len(qs) == 480
    sub = select_subset(qs, 80)
    assert Counter(q["category"] for q in sub) == {c: 80 for c in CATEGORIES}


def test_subset_is_deterministic_and_prefix_stable():
    qs = load_questions()
    a, b = select_subset(qs, 8), select_subset(qs, 8)
    assert a == b
    small = {q["question_id"] for q in select_subset(qs, 4)}
    assert small <= {q["question_id"] for q in a}
    assert Counter(q["category"] for q in a) == {c: 8 for c in CATEGORIES}
