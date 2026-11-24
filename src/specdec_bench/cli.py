"""Command-line entry point: ``specdec-bench {run,microbench,investigate,report}``."""

from __future__ import annotations

import argparse
from pathlib import Path

RESULTS = Path("results")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="specdec-bench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="timed generation for one or more methods")
    r.add_argument("--method", nargs="+", required=True)
    r.add_argument("--n-per-category", type=int, default=10)
    r.add_argument("--max-new-tokens", type=int, default=256)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--limit", type=int, default=None, help="debug: only first N prompts")
    r.add_argument("--out", type=Path, default=RESULTS / "raw")

    m = sub.add_parser("microbench", help="target/draft forward latency vs. #tokens")
    m.add_argument("--out", type=Path, default=RESULTS / "microbench.json")

    i = sub.add_parser("investigate", help="diagnose output mismatches vs. baseline")
    i.add_argument("--raw", type=Path, default=RESULTS / "raw")
    i.add_argument("--out", type=Path, default=RESULTS / "mismatches.json")

    rep = sub.add_parser("report", help="tables + plots from results/ (no model needed)")
    rep.add_argument("--raw", type=Path, default=RESULTS / "raw")
    rep.add_argument("--out", type=Path, default=RESULTS)
    rep.add_argument("--bootstrap", type=int, default=10000)

    p.add_argument("--list-methods", action="store_true")
    a = p.parse_args(argv)

    if a.cmd == "run":
        from .runner import run

        for meth in a.method:
            run(meth, a.n_per_category, a.max_new_tokens, a.out, a.seed, a.limit)
    elif a.cmd == "microbench":
        from .diagnostics import microbench

        microbench(a.out)
    elif a.cmd == "investigate":
        from .diagnostics import investigate

        investigate(a.raw, a.out)
    elif a.cmd == "report":
        from .report import report

        report(a.raw, a.out, a.bootstrap)


if __name__ == "__main__":
    main()
