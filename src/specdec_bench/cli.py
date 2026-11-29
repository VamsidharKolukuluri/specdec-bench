"""Command-line entry point: ``specdec-bench <command>``; ``--help`` lists the commands."""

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
    r.add_argument(
        "--suite",
        choices=["specbench", "toolcall"],
        default="specbench",
        help="toolcall = the 48 tool-call prompts in data/toolcall.jsonl",
    )

    m = sub.add_parser("microbench", help="target/draft forward latency vs. #tokens")
    m.add_argument("--out", type=Path, default=RESULTS / "microbench.json")

    i = sub.add_parser("investigate", help="diagnose output mismatches vs. baseline")
    i.add_argument("--raw", type=Path, default=RESULTS / "raw")
    i.add_argument("--out", type=Path, default=RESULTS / "mismatches.json")

    rep = sub.add_parser("report", help="tables + plots from results/ (no model needed)")
    rep.add_argument("--raw", type=Path, default=RESULTS / "raw")
    rep.add_argument("--out", type=Path, default=RESULTS)
    rep.add_argument("--bootstrap", type=int, default=10000)

    tc = sub.add_parser("report-toolcall", help="tool-call vs. prose study tables (no model)")
    tc.add_argument("--dir", type=Path, default=RESULTS / "toolcall")
    tc.add_argument("--bootstrap", type=int, default=10000)
    tc.add_argument(
        "--annotate",
        action="store_true",
        help="first decode the baseline outputs (loads the tokenizer, no GPU work)",
    )

    s = sub.add_parser("serve", help="build the static results page and serve it on localhost")
    s.add_argument("--results", type=Path, default=RESULTS)
    s.add_argument("--out", type=Path, default=Path("build/site"))
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000, help="0 = any free port")
    s.add_argument("--open", action="store_true", help="open the page in the default browser")
    s.add_argument("--build-only", action="store_true", help="write index.html and exit")

    p.add_argument("--list-methods", action="store_true")
    a = p.parse_args(argv)

    if a.cmd == "run":
        from .runner import run

        for meth in a.method:
            run(meth, a.n_per_category, a.max_new_tokens, a.out, a.seed, a.limit, a.suite)
    elif a.cmd == "microbench":
        from .diagnostics import microbench

        microbench(a.out)
    elif a.cmd == "investigate":
        from .diagnostics import investigate

        investigate(a.raw, a.out)
    elif a.cmd == "report":
        from .report import report

        report(a.raw, a.out, a.bootstrap)
    elif a.cmd == "report-toolcall":
        from .toolcall import annotate, report_toolcall

        if a.annotate:
            from mlx_lm.utils import hf_repo_to_path, load_tokenizer

            from .runner import TARGET

            annotate(a.dir, load_tokenizer(hf_repo_to_path(TARGET)))
        report_toolcall(a.dir, a.bootstrap)
    elif a.cmd == "serve":
        from .site import build_site, serve

        if a.build_only:
            print(f"wrote {build_site(a.results, a.out)}")
        else:
            serve(a.results, a.out, a.host, a.port, a.open)


if __name__ == "__main__":
    main()
