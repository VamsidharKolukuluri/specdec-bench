"""The results page is built from the committed results files only, deterministically,
and the numbers it shows match results/summary.json."""

import json
import re
import shutil
import threading
import urllib.request
from pathlib import Path

import pytest

from specdec_bench.site import build_site, ci, f2, make_server

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SUMMARY = json.loads((RESULTS / "summary.json").read_text())


def row(method, cat="overall", rows=SUMMARY):
    return next(r for r in rows if r["method"] == method and r["category"] == cat)


@pytest.fixture(scope="module")
def page(tmp_path_factory) -> str:
    # Copy only the committed data files the page is documented to read; no PNGs, no md.
    res = tmp_path_factory.mktemp("results")
    for name in ("summary.json", "microbench.json", "mismatches.json"):
        shutil.copy(RESULTS / name, res / name)
    shutil.copytree(RESULTS / "raw", res / "raw")
    (res / "run1-contended").mkdir()
    shutil.copy(RESULTS / "run1-contended" / "summary.json", res / "run1-contended")
    out = tmp_path_factory.mktemp("site")
    return build_site(res, out).read_text(encoding="utf-8")


def block(page: str, table_id: str) -> str:
    m = re.search(rf'<table[^>]*id="{table_id}".*?</table>', page, re.S)
    assert m, table_id
    return m.group(0)


def tr(table: str, method: str) -> str:
    m = re.search(rf'<tr data-method="{re.escape(method)}"[^>]*>(.*?)</tr>', table, re.S)
    assert m, method
    return m.group(1)


def test_build_is_deterministic(tmp_path):
    a = build_site(RESULTS, tmp_path / "a").read_bytes()
    b = build_site(RESULTS, tmp_path / "b").read_bytes()
    assert a == b


def test_page_is_self_contained(page):
    assert page.startswith("<!doctype html>")
    assert "<link" not in page
    assert not re.search(r'(src|href)="(https?:)?//', page)
    assert "@import" not in page


def test_overall_table_matches_summary(page):
    table = block(page, "overall-table")
    overall = [r for r in SUMMARY if r["category"] == "overall"]
    assert len(re.findall(r"<tr data-method=", table)) == len(overall)
    for r in overall:
        cells = tr(table, r["method"])
        assert f'data-k="tok_per_s">{f2(r["tok_per_s"], 1)}<' in cells
        assert f'{f2(r["speedup"])} <span class="muted">{ci(r)}</span>' in cells
        assert f'data-k="tokens_per_step">{f2(r["tokens_per_step"])}<' in cells
        assert f'data-k="acceptance_rate">{f2(r["acceptance_rate"])}<' in cells
        assert f'data-k="peak_mem_gb">{f2(r["peak_mem_gb"])}<' in cells
        assert f'data-k="lossless">{r["lossless"]}/{r["n"]}<' in cells


def test_speedup_chart_matches_summary(page):
    marks = re.findall(r'<g class="row \w+" data-method="([^"]+)" data-speedup="([^"]+)" '
                       r'data-ci="([^"]+)"', page)  # fmt: skip
    assert len(marks) == sum(r["category"] == "overall" for r in SUMMARY)
    for method, sp, c in marks:
        r = row(method)
        assert (sp, c) == (f2(r["speedup"]), ci(r))


def test_heatmap_matches_summary(page):
    table = block(page, "heatmap")
    cells = re.findall(r'<tr data-method="([^"]+)".*?</tr>', table, re.S)
    n = 0
    for method in cells:
        for cat, sp in re.findall(r'data-cat="([^"]+)" data-speedup="([^"]+)"', tr(table, method)):
            assert sp == f2(row(method, cat)["speedup"])
            n += 1
    assert n == sum(r["category"] != "overall" for r in SUMMARY)


def test_spot_checks(page):
    # README headline numbers, as they appear on the page.
    a, k2, rep = row("adaptive"), row("draft-k2"), row("baseline-repeat")
    assert f"{f2(a['speedup'])}×" in page and ci(a) in page
    assert "tied with draft-k2" in page  # adaptive and draft-k2 round to the same speedup
    assert f"draft-k2: {f2(k2['speedup'])}× {ci(k2)}" in page  # chart tooltip
    assert f"{f2(rep['speedup'])}× {ci(rep)}, is the drift control" in page
    # setup section from the env file
    env = json.loads((RESULTS / "raw" / "baseline.env.json").read_text())
    assert env["target"] in page and env["chip"] in page
    assert f"max_new_tokens = {env['max_new_tokens']}" in page
    # discarded run 1: its drift ratio is reported, from its own summary
    run1 = json.loads((RESULTS / "run1-contended" / "summary.json").read_text())
    r1 = row("baseline-repeat", rows=run1)
    assert f"{f2(r1['speedup'])}× {ci(r1)}" in page
    # adaptive draft-length share
    h = a["k_hist"]
    assert f'chose k = 2 on <span class="num">{100 * h["2"] / sum(h.values()):.1f}%' in page


def test_mismatches_listed(page):
    mism = json.loads((RESULTS / "mismatches.json").read_text())
    table = block(page, "mismatch-table")
    assert len(re.findall(r"<tr data-method=", table)) == len(mism)
    for m in mism[:5]:
        assert f'data-qid="{m["question_id"]}"' in table
        assert f"{m['top2_logit_gap']:.4f}" in table


def test_explorer_data(page):
    raw = re.search(r'id="explorer-data">(.*?)</script>', page, re.S).group(1)
    data = json.loads(raw.replace("<\\/", "</"))
    methods = len(list((RESULTS / "raw").glob("*.jsonl")))
    assert len(data["prompts"]) == row("baseline")["n"]
    for p in data["prompts"]:
        assert p["text"] and len(p["rows"]) == methods
        by = {r[0]: r for r in p["rows"]}
        assert by["baseline"][7] is None  # identical to itself
        assert by["mlxlm-draft-k4"][6] is None  # proposals not exposed -> no acceptance
    diverged = sum(r[7] is not None for p in data["prompts"] for r in p["rows"])
    assert diverged == sum(r["n"] - r["lossless"] for r in SUMMARY if r["category"] == "overall")


def test_server_serves_page(tmp_path):
    build_site(RESULTS, tmp_path)
    httpd = make_server(tmp_path, "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{httpd.server_address[1]}/"
        body = urllib.request.urlopen(url, timeout=5).read().decode()
        assert "specdec-bench results" in body
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---- tool-call study section (results/toolcall/summary.json)

TOOLCALL = json.loads((RESULTS / "toolcall" / "summary.json").read_text())


@pytest.fixture(scope="module")
def tc_page(tmp_path_factory) -> str:
    return build_site(RESULTS, tmp_path_factory.mktemp("site-tc")).read_text(encoding="utf-8")


def test_page_without_toolcall_results_has_no_toolcall_section(page):
    assert 'id="toolcall"' not in page


def test_toolcall_tables_match_summary(tc_page):
    assert f"<b>Verdict: {TOOLCALL['verdict']['verdict']}.</b>" in tc_page
    table = block(tc_page, "toolcall-table")
    prose = {r["method"]: r for r in TOOLCALL["prose"]}
    assert len(re.findall(r"<tr data-method=", table)) == len(TOOLCALL["tool_call"])
    for r in TOOLCALL["tool_call"]:
        cells = tr(table, r["method"])
        for suite, x in (("tool", r), ("prose", prose[r["method"]])):
            assert f'data-k="{suite}-decode">{f2(x["decode_speedup"])} ' in cells
            assert f'data-k="{suite}-e2e">{f2(x["speedup"])} ' in cells
            assert f'data-k="{suite}-tau">{f2(x["tokens_per_step"])}<' in cells
            assert f'data-k="{suite}-acc">{f2(x["acceptance"])}<' in cells
            assert f'data-k="{suite}-lossless">{x["lossless"]}/{x["n"]}<' in cells
    contrast = block(tc_page, "toolcall-contrast")
    for c in TOOLCALL["contrast"]:
        if c["method"].startswith("baseline"):
            continue
        cells = tr(contrast, c["method"])
        assert f'data-k="decode-ratio">{f2(c["decode_speedup_ratio"])} ' in cells
        assert f'data-k="acc-diff">{f2(c["acceptance_diff"])} ' in cells


def test_toolcall_summary_is_what_the_report_computes():
    """summary.json is regenerated from the committed raw files, not edited by hand."""
    from specdec_bench.report import load_raw
    from specdec_bench.toolcall import analyse

    d = RESULTS / "toolcall"
    fresh = analyse(load_raw(d / "raw"), load_raw(d / "prose-raw"), TOOLCALL["bootstrap"])

    def norm(x):  # NaN (no drafts for the baselines) never equals itself
        return json.dumps(x, sort_keys=True)

    for key in ("tool_call", "prose", "contrast", "verdict", "spans", "output_mix"):
        assert norm(fresh[key]) == norm(TOOLCALL[key]), key
