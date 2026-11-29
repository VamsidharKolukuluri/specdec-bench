"""Spec-Bench prompt loading and seeded per-category subsampling.

Spec-Bench (Xia et al., 2024, Apache-2.0) has 480 questions: 80 MT-bench
questions (8 sub-categories, two turns each) form the "multi-turn
conversation" category, plus 80 each of translation, summarization, qa,
math_reasoning and rag.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

MT_BENCH_SUBCATS = {
    "writing",
    "roleplay",
    "reasoning",
    "math",
    "coding",
    "extraction",
    "stem",
    "humanities",
}
CATEGORIES = ["multi_turn", "translation", "summarization", "qa", "math_reasoning", "rag"]
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "question.jsonl"
TOOLCALL_PATH = DEFAULT_PATH.with_name("toolcall.jsonl")
SUITES = ("specbench", "toolcall")


def spec_bench_category(raw: str) -> str:
    return "multi_turn" if raw in MT_BENCH_SUBCATS else raw


def load_questions(path: Path | str = DEFAULT_PATH) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select_subset(questions: list[dict], n_per_category: int, seed: int = 0) -> list[dict]:
    """Deterministic subset: ``n_per_category`` questions per category.

    Each category is sampled with its own ``random.Random(f"{seed}-{cat}")`` so
    that increasing n only appends (the n=8 subset is a prefix of n=12's).
    Only the first turn is used (see README, "Deviations from Spec-Bench").
    """
    out = []
    for cat in CATEGORIES:
        pool = sorted(
            (q for q in questions if spec_bench_category(q["category"]) == cat),
            key=lambda q: q["question_id"],
        )
        rng = random.Random(f"{seed}-{cat}")
        order = rng.sample(range(len(pool)), len(pool))
        for i in order[:n_per_category]:
            q = pool[i]
            out.append(
                {
                    "question_id": q["question_id"],
                    "category": cat,
                    "subcategory": q["category"],
                    "prompt": q["turns"][0],
                }
            )
    return out


def load_toolcall(path: Path | str = TOOLCALL_PATH) -> list[dict]:
    """The tool-call prompt set: tool schemas plus one user request per prompt
    (built by ``scripts/build_toolcall_set.py``; provenance in data/README.md)."""
    return load_questions(path)
