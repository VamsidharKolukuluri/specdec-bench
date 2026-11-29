"""Static, self-contained results page built from the committed files in results/.

``build_site`` reads only ``results/summary.json``, ``results/microbench.json``,
``results/mismatches.json``, ``results/raw/*`` (per-prompt records and env),
``results/run1-contended/summary.json`` and the prompt text in
``data/question.jsonl``. Every number on the page is computed from those files;
nothing is hard-coded. The output is one ``index.html`` with inline CSS, inline
SVG charts and a little inline JavaScript (theme toggle, tooltips, prompt
explorer): no network access, no build step, and byte-identical across runs.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

from .data import CATEGORIES, DEFAULT_PATH
from .report import NOVEL, ORDER

CONTROLS = {"baseline", "baseline-repeat"}
K_BUCKETS = ["0", "1", "2", "3", "4", "≥5"]


# --------------------------------------------------------------------------- formatting


def f2(x: float, nd: int = 2) -> str:
    """Fixed-point number; NaN -> en dash (same convention as summary.md)."""
    return "–" if x is None or x != x else f"{x:.{nd}f}"


def ci(r: dict) -> str:
    return f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def cat_label(c: str) -> str:
    return c.replace("_", " ")


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}%"


# --------------------------------------------------------------------------- loading


def _jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _order_key(m: str) -> int:
    return ORDER.index(m) if m in ORDER else len(ORDER)


def load_inputs(results: Path, questions_path: Path = DEFAULT_PATH) -> dict:
    summary = json.loads((results / "summary.json").read_text())
    raw_dir = results / "raw"
    raw = {f.stem: _jsonl(f) for f in sorted(raw_dir.glob("*.jsonl"))}
    env_path = raw_dir / "baseline.env.json"
    micro_path = results / "microbench.json"
    mism_path = results / "mismatches.json"
    run1_path = results / "run1-contended" / "summary.json"
    tc_path = results / "toolcall" / "summary.json"
    qs = {q["question_id"]: q for q in _jsonl(questions_path)}
    return {
        "summary": summary,
        "raw": dict(sorted(raw.items(), key=lambda kv: _order_key(kv[0]))),
        "env": json.loads(env_path.read_text()) if env_path.exists() else {},
        "micro": json.loads(micro_path.read_text()) if micro_path.exists() else None,
        "mismatches": json.loads(mism_path.read_text()) if mism_path.exists() else [],
        "run1": json.loads(run1_path.read_text()) if run1_path.exists() else None,
        "toolcall": json.loads(tc_path.read_text()) if tc_path.exists() else None,
        "questions": qs,
    }


def _rows(summary: list[dict], cat: str = "overall") -> list[dict]:
    rows = [r for r in summary if r["category"] == cat]
    return sorted(rows, key=lambda r: _order_key(r["method"]))


def _row(summary: list[dict], method: str, cat: str = "overall") -> dict | None:
    return next((r for r in summary if r["method"] == method and r["category"] == cat), None)


def _methods(summary: list[dict]) -> list[str]:
    return sorted(dict.fromkeys(r["method"] for r in summary), key=_order_key)


# --------------------------------------------------------------------------- small svg helpers


def _nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    span = hi - lo
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    out, t = [], start
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def _tick_label(t: float) -> str:
    return f"{t:g}"


def _svg_open(w: int, h: int, label: str, cls: str = "chart") -> str:
    return (
        f'<svg class="{cls}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(label)}" '
        f'preserveAspectRatio="xMinYMin meet">'
    )


# --------------------------------------------------------------------------- sections


def section_setup(d: dict) -> str:
    env, summary = d["env"], d["summary"]
    ov = _rows(summary)
    base = _row(summary, "baseline")
    n = ov[0]["n"] if ov else 0
    cats = sorted({r["category"] for r in summary} - {"overall"}, key=CATEGORIES.index)
    per_cat = env.get("n_per_category")
    drafts = env.get("drafts", {})
    items = [
        ("Hardware", f"{env.get('chip')}, {env.get('memory_gb'):g} GB unified memory"),
        (
            "Software",
            f"macOS {env.get('macos')}, mlx {env.get('mlx')}, mlx-lm {env.get('mlx_lm')}, "
            f"Python {env.get('python')}",
        ),
        ("Target model", f"<code>{esc(env.get('target'))}</code>"),
        (
            "Draft models",
            ", ".join(f"{esc(k)}: <code>{esc(v)}</code>" for k, v in drafts.items()),
        ),
        (
            "Prompts",
            f"n = {n} Spec-Bench prompts, {per_cat} per category "
            f"({', '.join(cat_label(c) for c in cats)}); subset seed {env.get('seed')}",
        ),
        ("Decoding", f"greedy, batch 1, max_new_tokens = {env.get('max_new_tokens')}"),
        (
            "Baseline",
            f"mlx-lm pipelined autoregressive loop, {f2(base['tok_per_s'], 1)} tok/s"
            if base
            else "–",
        ),
        (
            "Speedup & CI",
            "Σ tokens / Σ end-to-end seconds (incl. prefill) relative to the baseline; "
            "95% CI from a paired percentile bootstrap over prompts",
        ),
    ]
    dl = "".join(f"<div><dt>{esc(k)}</dt><dd>{v}</dd></div>" for k, v in items)
    return f'<section id="setup"><h2>Setup</h2><dl class="setup">{dl}</dl></section>'


def section_headline(d: dict) -> str:
    summary = d["summary"]
    ov = [r for r in _rows(summary) if r["method"] not in CONTROLS]
    best = max(ov, key=lambda r: r["speedup"])
    ties = [r["method"] for r in ov if r is not best and f2(r["speedup"]) == f2(best["speedup"])]
    tie = f" (tied with {esc(', '.join(ties))})" if ties else ""
    rep = _row(summary, "baseline-repeat")
    spec = [r for r in ov if r["method"] != "ar-engine"]  # speculative methods only
    lo = min(r["lossless"] for r in spec)
    hi = max(r["lossless"] for r in spec)
    n = best["n"]
    tiles = [
        (
            f"{f2(best['speedup'])}×",
            f"fastest: <b>{esc(best['method'])}</b>{tie} {ci(best)}, "
            f"{f2(best['tok_per_s'], 1)} tok/s",
            "best",
        ),
        (
            f"{f2(rep['speedup'])}×" if rep else "–",
            f"drift control (baseline re-run at the end) {ci(rep)}" if rep else "",
            "drift",
        ),
        (
            f"{lo}–{hi} / {n}",
            "prompts token-identical to the baseline, per speculative method",
            "lossless",
        ),
        (
            f"{len(d['mismatches'])}",
            "mismatching (method, prompt) pairs, all at near-tied top-2 logits",
            "mismatch",
        ),
    ]
    out = "".join(
        f'<div class="tile" data-tile="{k}"><div class="big">{esc(v)}</div>'
        f'<div class="sub">{s}</div></div>'
        for v, s, k in tiles
    )
    return f'<section class="tiles" aria-label="Headline numbers">{out}</section>'


def chart_overall(summary: list[dict]) -> str:
    rows = _rows(summary)
    W, label_w, value_w, row_h, top, bottom = 820, 150, 150, 28, 14, 40
    pw = W - label_w - value_w - 20
    H = top + row_h * len(rows) + bottom
    lo = min(min(r["ci_lo"] for r in rows), 1.0)
    hi = max(r["ci_hi"] for r in rows)
    pad = (hi - lo) * 0.06
    x0, x1 = lo - pad, hi + pad

    def X(v: float) -> float:
        return label_w + (v - x0) / (x1 - x0) * pw

    parts = [_svg_open(W, H, "Overall speedup with 95% confidence intervals")]
    for t in _nice_ticks(x0, x1):
        parts.append(
            f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" '
            f'y2="{H - bottom + 4}"/>'
            f'<text class="tick" x="{X(t):.1f}" y="{H - bottom + 18}" '
            f'text-anchor="middle">{_tick_label(t)}×</text>'
        )
    parts.append(
        f'<line class="ref" x1="{X(1):.1f}" x2="{X(1):.1f}" y1="{top - 6}" y2="{H - bottom + 4}"/>'
    )
    parts.append(
        f'<text class="axis-label" x="{label_w + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">'
        "speedup vs. autoregressive baseline (dot = point estimate, bar = 95% CI)</text>"
    )
    for i, r in enumerate(rows):
        m = r["method"]
        y = top + row_h * i + row_h / 2
        kind = "control" if m in CONTROLS else ("novel" if m in NOVEL else "other")
        tip = (
            f"{m}: {f2(r['speedup'])}× {ci(r)} · {f2(r['tok_per_s'], 1)} tok/s · "
            f"τ {f2(r['tokens_per_step'])}"
        )
        if kind == "control":
            parts.append(
                f'<rect class="band" x="0" y="{y - row_h / 2:.1f}" width="{W}" height="{row_h}"/>'
            )
        parts.append(
            f'<g class="row {kind}" data-method="{esc(m)}" data-speedup="{f2(r["speedup"])}" '
            f'data-ci="{ci(r)}" data-tip="{esc(tip)}" tabindex="0">'
            f'<rect class="hit" x="0" y="{y - row_h / 2:.1f}" width="{W}" height="{row_h}"/>'
            f'<text class="mlabel" x="{label_w - 12}" y="{y + 4:.1f}" text-anchor="end">'
            f"{esc(m)}</text>"
            f'<line class="ci" x1="{X(r["ci_lo"]):.1f}" x2="{X(r["ci_hi"]):.1f}" '
            f'y1="{y:.1f}" y2="{y:.1f}"/>'
            f'<circle class="pt" cx="{X(r["speedup"]):.1f}" cy="{y:.1f}" r="5.5"/>'
            f'<text class="val" x="{W - value_w + 6}" y="{y + 4:.1f}">'
            f'<tspan class="num">{f2(r["speedup"])}×</tspan> '
            f'<tspan class="muted">{ci(r)}</tspan></text></g>'
        )
    parts.append("</svg>")
    return "".join(parts)


def section_overall(d: dict) -> str:
    summary = d["summary"]
    rows = _rows(summary)
    rep = _row(summary, "baseline-repeat")
    trs = []
    for r in rows:
        m = r["method"]
        kind = "control" if m in CONTROLS else ("novel" if m in NOVEL else "")
        trs.append(
            f'<tr data-method="{esc(m)}" class="{kind}"><th scope="row">{esc(m)}</th>'
            f'<td data-k="tok_per_s">{f2(r["tok_per_s"], 1)}</td>'
            f'<td data-k="speedup">{f2(r["speedup"])} <span class="muted">{ci(r)}</span></td>'
            f'<td data-k="tokens_per_step">{f2(r["tokens_per_step"])}</td>'
            f'<td data-k="acceptance_rate">{f2(r["acceptance_rate"])}</td>'
            f'<td data-k="peak_mem_gb">{f2(r["peak_mem_gb"])}</td>'
            f'<td data-k="wall_s">{r["wall_s"]:.0f}</td>'
            f'<td data-k="lossless">{r["lossless"]}/{r["n"]}</td></tr>'
        )
    drift = (
        f'<p class="note"><span class="swatch control"></span><b>baseline</b> is run first '
        f"and <b>baseline-repeat</b> last in the same session. Their ratio, "
        f"{f2(rep['speedup'])}× {ci(rep)}, is the drift control: if the machine had been "
        f"slower or faster during part of the run, it would not be 1.</p>"
        if rep
        else ""
    )
    return f"""<section id="overall"><h2>Overall speedup</h2>
<p class="lede">Throughput relative to plain autoregressive decoding over all {rows[0]["n"]}
prompts. <span class="key novel">blue</span> = methods proposed in this repo,
<span class="key other">dark</span> = reference methods, shaded rows = baseline controls.</p>
<figure class="scroll">{chart_overall(summary)}</figure>
{drift}
<details><summary>Table view</summary>
<div class="scroll"><table class="data" id="overall-table"><thead><tr><th>method</th><th>tok/s</th>
<th>speedup [95% CI]</th><th>τ</th><th>acceptance</th><th>peak mem (GB)</th><th>wall (s)</th>
<th>lossless</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div></details>
</section>"""


def _heat_style(s: float) -> str:
    w = min(1.0, abs(math.log(s)) / math.log(2.0)) * 60 if s > 0 else 0
    sign = "pos" if s >= 1 else "neg"
    return f'class="heat {sign}" style="--w:{w:.0f}%"'


def section_categories(d: dict) -> str:
    summary = d["summary"]
    methods = _methods(summary)
    cats = [c for c in CATEGORIES if any(r["category"] == c for r in summary)]
    head = "".join(f"<th>{esc(cat_label(c))}</th>" for c in cats)
    body = []
    for m in methods:
        cells = []
        for c in cats:
            r = _row(summary, m, c)
            if not r:
                cells.append("<td></td>")
                continue
            tip = (
                f"{m} · {cat_label(c)}: {f2(r['speedup'])}× {ci(r)}, τ "
                f"{f2(r['tokens_per_step'])}, n={r['n']}"
            )
            cells.append(
                f'<td {_heat_style(r["speedup"])} data-cat="{esc(c)}" '
                f'data-speedup="{f2(r["speedup"])}" data-tip="{esc(tip)}" tabindex="0">'
                f"{f2(r['speedup'])}</td>"
            )
        kind = "control" if m in CONTROLS else ("novel" if m in NOVEL else "")
        body.append(
            f'<tr data-method="{esc(m)}" class="{kind}"><th scope="row">{esc(m)}</th>'
            f"{''.join(cells)}</tr>"
        )
    # Best method's spread across categories, as a sentence computed from the data.
    ov = [r for r in _rows(summary) if r["method"] not in CONTROLS]
    best = max(ov, key=lambda r: r["speedup"])["method"]
    br = sorted((_row(summary, best, c) for c in cats), key=lambda r: -r["speedup"])
    spread = (
        f"For <b>{esc(best)}</b>, speedup ranges from {f2(br[0]['speedup'])}× on "
        f"{esc(cat_label(br[0]['category']))} to {f2(br[-1]['speedup'])}× on "
        f"{esc(cat_label(br[-1]['category']))}."
    )
    n_cat = _row(summary, "baseline", cats[0])["n"]
    return f"""<section id="categories"><h2>Speedup by task category</h2>
<p class="lede">{spread} With n = {n_cat} prompts per category the CIs are wide
(hover a cell); treat small differences as noise.</p>
<div class="scroll"><table class="data heatmap" id="heatmap"><thead><tr><th>method</th>{head}
</tr></thead><tbody>{"".join(body)}</tbody></table></div>
<p class="legend"><span class="heat neg" style="--w:60%">slower</span>
<span class="heat pos" style="--w:0%">1.00×</span>
<span class="heat pos" style="--w:60%">2× faster</span></p>
</section>"""


def section_tau(d: dict) -> str:
    summary = d["summary"]
    rows = [r for r in _rows(summary) if r["method"] not in CONTROLS]
    tmax = max(r["tokens_per_step"] for r in rows if r["tokens_per_step"] == r["tokens_per_step"])
    trs = []
    for r in rows:
        t, a = r["tokens_per_step"], r["acceptance_rate"]
        tbar = f'<span class="bar" style="--v:{100 * t / tmax:.1f}%"></span>' if t == t else ""
        abar = f'<span class="bar acc" style="--v:{100 * a:.1f}%"></span>' if a == a else ""
        kind = "novel" if r["method"] in NOVEL else ""
        trs.append(
            f'<tr data-method="{esc(r["method"])}" class="{kind}"><th scope="row">'
            f"{esc(r['method'])}</th>"
            f'<td class="barcell">{tbar}<span class="num">{f2(t)}</span></td>'
            f'<td class="barcell">{abar}<span class="num">{f2(a)}</span></td>'
            f'<td><span class="num">{f2(r["speedup"])}×</span></td></tr>'
        )
    ks = [_row(summary, f"draft-k{k}") for k in (2, 4, 6)]
    note = ""
    if all(ks):
        note = (
            f'<p class="note">More tokens per pass is not more speed: draft-k6 reaches τ = '
            f"{f2(ks[2]['tokens_per_step'])} (vs. {f2(ks[0]['tokens_per_step'])} for draft-k2) "
            f"but runs at {f2(ks[2]['speedup'])}× vs. {f2(ks[0]['speedup'])}×. "
            'The <a href="#latency">verify-latency curve</a> explains why.</p>'
        )
    return f"""<section id="tau"><h2>τ and acceptance</h2>
<p class="lede">τ = generated tokens per target forward pass (higher = fewer expensive passes).
Acceptance = accepted / proposed draft tokens. mlx-lm's built-in method does not report proposals.
</p>
<div class="scroll"><table class="data bars" id="tau-table"><thead><tr><th>method</th><th>τ</th>
<th>acceptance</th><th>speedup</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>
{note}</section>"""


def chart_latency(micro: dict, summary: list[dict]) -> str:
    W, H, ml, mr, mt, mb = 820, 360, 56, 110, 20, 46
    pw, ph = W - ml - mr, H - mt - mb
    L = micro["max_len"]
    series = [(ctx, [v * 1e3 for v in row["target_verify_s"][1:]]) for ctx, row in
              micro["by_ctx"].items()]  # fmt: skip
    ymax = max(max(v) for _, v in series) * 1.08

    def X(i: float) -> float:
        return ml + (i - 0.5) / L * pw

    def Y(v: float) -> float:
        return mt + ph - v / ymax * ph

    p = [_svg_open(W, H, "Target forward-pass latency vs. tokens per pass")]
    for t in _nice_ticks(0, ymax, 5):
        p.append(
            f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>'
            f'<text class="tick" x="{ml - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">'
            f"{_tick_label(t)}</text>"
        )
    for i in range(1, L + 1):
        p.append(
            f'<text class="tick" x="{X(i):.1f}" y="{mt + ph + 18}" text-anchor="middle">{i}</text>'
        )
    # draft-k markers: k draft tokens -> k+1 tokens per verify pass
    for k in (2, 4, 6):
        r = _row(summary, f"draft-k{k}")
        if not r or k + 1 > L:
            continue
        x = X(k + 1)
        cls = "kmark best" if k == 2 else "kmark"
        p.append(
            f'<g class="{cls}" data-k="{k}"><line x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" '
            f'y2="{mt + ph}"/><text x="{x + 5:.1f}" y="{mt + 12}">draft-k{k}</text>'
            f'<text class="muted" x="{x + 5:.1f}" y="{mt + 26}">{f2(r["speedup"])}×</text></g>'
        )
    for si, (ctx, vals) in enumerate(series):
        pts = " ".join(f"{X(i + 1):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        p.append(f'<polyline class="line s{si + 1}" points="{pts}"/>')
        for i, v in enumerate(vals):
            tip = f"context {ctx}: {i + 1} token{'s' if i else ''} per pass = {v:.1f} ms"
            p.append(
                f'<g class="pt-hit" data-tip="{esc(tip)}"><circle class="hitc" cx="{X(i + 1):.1f}"'
                f' cy="{Y(v):.1f}" r="10"/><circle class="dot s{si + 1}" cx="{X(i + 1):.1f}" '
                f'cy="{Y(v):.1f}" r="4"/></g>'
            )
        p.append(
            f'<text class="series-label s{si + 1}" x="{X(L) + 10:.1f}" y="{Y(vals[-1]) + 4:.1f}">'
            f"context {esc(ctx)}</text>"
        )
    p.append(
        f'<text class="axis-label" x="{ml + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">'
        "tokens in one target forward pass (= draft length k + 1)</text>"
        f'<text class="axis-label" transform="translate(14 {mt + ph / 2:.1f}) rotate(-90)" '
        'text-anchor="middle">latency (ms)</text></svg>'
    )
    return "".join(p)


def section_latency(d: dict) -> str:
    micro, summary = d["micro"], d["summary"]
    if not micro:
        return ""
    ctxs = list(micro["by_ctx"])
    c0 = ctxs[0]
    row = micro["by_ctx"][c0]
    v = [x * 1e3 for x in row["target_verify_s"]]
    d05 = row.get("draft_0.5b_step_s")
    lead = (
        f"At a {esc(c0)}-token context a forward pass over 1, 2 or 3 tokens costs "
        f"{v[1]:.0f}, {v[2]:.0f} and {v[3]:.0f} ms, but 4 tokens cost {v[4]:.0f} ms, "
        f"5 cost {v[5]:.0f} ms and 9 cost {v[9]:.0f} ms. Verifying a longer draft is "
        "<b>not</b> nearly free on this GPU."
    )
    # Per-token cost model from measured numbers only:
    # one verify pass of k+1 tokens + k draft steps, divided by measured τ.
    trs = []
    base_ms = v[1]
    for k in (2, 4, 6):
        r = _row(summary, f"draft-k{k}")
        if not r or d05 is None or k + 1 >= len(v):
            continue
        step = v[k + 1] + k * d05 * 1e3
        per_tok = step / r["tokens_per_step"]
        trs.append(
            f'<tr data-method="draft-k{k}"{" class=best" if k == 2 else ""}>'
            f"<th scope=row>draft-k{k}</th><td>{v[k + 1]:.1f}</td><td>{k * d05 * 1e3:.1f}</td>"
            f"<td>{f2(r['tokens_per_step'])}</td><td>{per_tok:.1f}</td>"
            f"<td>{base_ms / per_tok:.2f}×</td><td>{f2(r['speedup'])}×</td></tr>"
        )
    table = ""
    if trs:
        table = f"""<p>Why k = 2 wins, from measured numbers only: one speculative step costs a
verify pass over k + 1 tokens plus k draft-model steps ({d05 * 1e3:.1f} ms each for the 0.5B
draft), and yields τ tokens on average. Dividing gives the cost per generated token, which
predicts the ranking of the measured end-to-end speedups (the estimate ignores prefill and
context growth, so it is optimistic in absolute terms).</p>
<div class="scroll"><table class="data" id="kmodel"><thead><tr><th>method</th>
<th>verify k+1 (ms)</th><th>k draft steps (ms)</th><th>τ</th><th>ms / token</th>
<th>estimate vs. {base_ms:.1f} ms AR pass</th><th>measured speedup</th></tr></thead>
<tbody>{"".join(trs)}</tbody></table></div>"""
    return f"""<section id="latency"><h2>Verify latency vs. draft length</h2>
<p class="lede">{lead}</p>
<figure class="scroll">{chart_latency(micro, summary)}</figure>
{table}</section>"""


def _k_shares(hist: dict[str, int]) -> list[float]:
    tot = sum(hist.values()) or 1
    out = [hist.get(str(k), 0) / tot for k in range(5)]
    out.append(sum(v for k, v in hist.items() if int(k) >= 5) / tot)
    return out


def section_draft_lengths(d: dict) -> str:
    summary = d["summary"]
    rows = [r for r in _rows(summary) if any(v[1] for v in r["by_source"].values())]
    if not rows:
        return ""
    W, label_w, row_h, top = 820, 150, 30, 8
    pw = W - label_w - 20
    H = top + row_h * len(rows) + 6
    p = [_svg_open(W, H, "Share of verify steps by proposed draft length")]
    for i, r in enumerate(rows):
        y = top + i * row_h
        sh = _k_shares(r["k_hist"])
        kind = "novel" if r["method"] in NOVEL else "other"
        p.append(
            f'<g class="krow {kind}" data-method="{esc(r["method"])}">'
            f'<text class="mlabel" x="{label_w - 12}" y="{y + row_h / 2 + 4:.1f}" '
            f'text-anchor="end">{esc(r["method"])}</text>'
        )
        x = label_w
        for b, s in zip(K_BUCKETS, sh, strict=True):
            w = s * pw
            if w <= 0:
                continue
            tip = f"{r['method']}: k = {b} on {pct(s)} of verify steps"
            gap = 2 if w > 3 else 0
            p.append(
                f'<rect class="seg k{K_BUCKETS.index(b)}" x="{x:.1f}" y="{y + 4}" '
                f'width="{max(w - gap, 0.8):.1f}" height="{row_h - 8}" rx="3" '
                f'data-tip="{esc(tip)}"/>'
            )
            if w > 46:
                p.append(
                    f'<text class="seglabel k{K_BUCKETS.index(b)}" x="{x + w / 2:.1f}" '
                    f'y="{y + row_h / 2 + 4:.1f}" text-anchor="middle">{pct(s)}</text>'
                )
            x += w
        p.append("</g>")
    p.append("</svg>")
    legend = "".join(
        f'<span><i class="sw k{i}"></i>k = {b}{" (no draft)" if b == "0" else ""}</span>'
        for i, b in enumerate(K_BUCKETS)
    )
    # adaptive methods in words
    notes = []
    for m in ("adaptive", "hybrid-adaptive"):
        r = _row(summary, m)
        if not r:
            continue
        sh = _k_shares(r["k_hist"])
        top_k = max(range(len(sh)), key=lambda i: sh[i])
        srcs = {k: v for k, v in r["by_source"].items() if v[1] > 0}
        prop = sum(v[1] for v in srcs.values())
        src = "; ".join(
            f"{esc(k)} drafts {pct(v[1] / prop)} of proposed tokens, accepted at {v[2] / v[1]:.2f}"
            for k, v in srcs.items()
        )
        notes.append(
            f'<li data-method="{esc(m)}"><b>{esc(m)}</b> chose k = {K_BUCKETS[top_k]} on '
            f'<span class="num">{pct(sh[top_k])}</span> of verify steps ({src}).</li>'
        )
    return f"""<section id="draft-lengths"><h2>Draft length chosen per step</h2>
<p class="lede">Share of verify steps by proposed draft length. Fixed-k methods sit at their k
(shorter only near the token limit); PLD proposes nothing (k = 0) when no n-gram matches. The cost
model in <code>adaptive</code> re-picks k every step from measured latencies and its running
acceptance estimate.</p>
<figure class="scroll">{"".join(p)}</figure>
<p class="legend klegend">{legend}</p>
<ul class="notes">{"".join(notes)}</ul></section>"""


def chart_gaps(mism: list[dict]) -> str:
    methods = sorted({m["method"] for m in mism}, key=_order_key)
    W, label_w, row_h, top, bottom = 820, 150, 22, 10, 40
    pw = W - label_w - 30
    H = top + row_h * len(methods) + bottom
    gmax = max(m["top2_logit_gap"] for m in mism)
    x1 = max(_nice_ticks(0, gmax * 1.05, 5)[-1], gmax * 1.05)

    def X(v: float) -> float:
        return label_w + v / x1 * pw

    p = [_svg_open(W, H, "Top-2 logit gap at each divergence")]
    for t in _nice_ticks(0, x1, 5):
        p.append(
            f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 4}" '
            f'y2="{H - bottom + 2}"/><text class="tick" x="{X(t):.1f}" y="{H - bottom + 16}" '
            f'text-anchor="middle">{_tick_label(t)}</text>'
        )
    for i, meth in enumerate(methods):
        y = top + i * row_h + row_h / 2
        p.append(
            f'<text class="mlabel" x="{label_w - 12}" y="{y + 4:.1f}" text-anchor="end">'
            f"{esc(meth)}</text>"
        )
        pts = sorted((m for m in mism if m["method"] == meth), key=lambda m: m["question_id"])
        seen: dict[float, int] = {}
        for m in pts:
            g = m["top2_logit_gap"]
            j = seen.get(g, 0)
            seen[g] = j + 1
            dy = (j % 3 - 1) * 5  # small deterministic jitter for identical gaps
            tip = (
                f"{meth} · prompt {m['question_id']} ({cat_label(m['category'])}): "
                f"diverges at token {m['diverge_at']}, top-2 gap {m['top2_logit_gap']:.4f}"
            )
            p.append(
                f'<circle class="gapdot" cx="{X(g):.1f}" cy="{y + dy:.1f}" r="4.5" '
                f'data-tip="{esc(tip)}"/>'
            )
    p.append(
        f'<text class="axis-label" x="{label_w + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">'
        "top-2 logit gap of the target at the divergence point (0 = exact tie)</text></svg>"
    )
    return "".join(p)


def section_lossless(d: dict) -> str:
    mism, summary = d["mismatches"], d["summary"]
    ov = {r["method"]: r for r in _rows(summary)}
    if not mism:
        return (
            '<section id="lossless"><h2>Losslessness</h2><p>No mismatches recorded.</p></section>'
        )
    gaps = [m["top2_logit_gap"] for m in mism]
    prompts = {m["question_id"] for m in mism}
    second = sum(
        1
        for m in mism
        if len(m["teacher_forced_top2"]) > 1 and m["method_tok"] in m["teacher_forced_top2"][:2]
    )
    tie = sum(1 for g in gaps if g == 0)
    rep1 = sum(1 for m in mism if m["argmax_1tok_path"] == m["baseline_tok"])
    flip5 = sum(1 for m in mism if m["argmax_5tok_path"] != m["baseline_tok"])
    small = sum(1 for g in gaps if g <= 0.016)
    lead = (
        f"{len(mism)} (method, prompt) pairs differ from the baseline, on only {len(prompts)} "
        f"distinct prompts. At every divergence the method's token is among the target's top-2 "
        f"({second}/{len(mism)}), the top-2 logit gap is at most {max(gaps):.3f} "
        f"(≤ 0.016 in {small}, exactly 0 in {tie}). Re-running the 1-token baseline path "
        f"reproduces the baseline token in {rep1}/{len(mism)} cases; a 5-token pass flips it in "
        f"{flip5}/{len(mism)}. This points to floating-point reduction order in multi-token "
        "passes, not an acceptance or rollback bug."
    )
    counts = "".join(
        f'<tr data-method="{esc(m)}"><th scope="row">{esc(m)}</th>'
        f'<td class="barcell"><span class="bar acc" '
        f'style="--v:{100 * r["lossless"] / r["n"]:.1f}%"></span>'
        f'<span class="num">{r["lossless"]}/{r["n"]}</span></td></tr>'
        for m, r in ov.items()
    )
    rows = sorted(mism, key=lambda m: (-m["top2_logit_gap"], _order_key(m["method"]),
                                       m["question_id"]))  # fmt: skip
    trs = "".join(
        f'<tr data-method="{esc(m["method"])}" data-qid="{m["question_id"]}">'
        f"<td>{esc(m['method'])}</td><td>{m['question_id']}</td>"
        f"<td>{esc(cat_label(m['category']))}</td><td>{m['diverge_at']}</td>"
        f"<td>{m['baseline_len']} / {m['method_len']}</td>"
        f"<td>{m['baseline_tok']} → {m['method_tok']}</td>"
        f'<td class="num">{m["top2_logit_gap"]:.4f}</td>'
        f"<td>{'yes' if m['argmax_1tok_path'] == m['baseline_tok'] else 'no'}</td>"
        f"<td>{'yes' if m['argmax_5tok_path'] != m['baseline_tok'] else 'no'}</td></tr>"
        for m in rows
    )
    return f"""<section id="lossless"><h2>Losslessness</h2>
<p class="lede">{lead}</p>
<h3>Top-2 logit gap at each divergence (hover a dot)</h3>
<figure class="scroll">{chart_gaps(mism)}</figure>
<details><summary>Prompts identical to the baseline, per method</summary>
<div class="scroll narrow"><table class="data bars" id="lossless-table"><tbody>{counts}</tbody>
</table></div></details>
<details><summary>All {len(mism)} mismatches (from <code>results/mismatches.json</code>)
</summary><div class="scroll"><table class="data" id="mismatch-table"><thead><tr><th>method</th>
<th>prompt</th><th>category</th><th>diverges at token</th><th>length base / method</th>
<th>token id base → method</th><th>top-2 logit gap</th><th>1-tok path = base</th>
<th>5-tok pass flips</th></tr></thead><tbody>{trs}</tbody></table></div></details>
</section>"""


def section_run1(d: dict) -> str:
    run1, summary = d["run1"], d["summary"]
    if not run1:
        return ""
    r1b, r1r = _row(run1, "baseline"), _row(run1, "baseline-repeat")
    r2b, r2r = _row(summary, "baseline"), _row(summary, "baseline-repeat")
    if not (r1b and r1r and r2b and r2r):
        return ""
    return f"""<section id="run1"><h2>A discarded run</h2>
<p>The first full run (<code>results/run1-contended/</code>) is not used anywhere on this page. Its
end-of-session baseline repeat ran at {f2(r1r["tok_per_s"], 1)} tok/s against
{f2(r1b["tok_per_s"], 1)} tok/s for the initial baseline, a drift-control ratio of
<b>{f2(r1r["speedup"])}× {ci(r1r)}</b>: CPU-heavy jobs from other projects were running during
the first measurements, inflating every speedup relative to the slow baseline. The reported run
was taken on an otherwise idle machine; its baseline and repeat agree at
{f2(r2b["tok_per_s"], 1)} and {f2(r2r["tok_per_s"], 1)} tok/s, ratio {f2(r2r["speedup"])}×
{ci(r2r)}. The raw data of run 1 stays committed for transparency.</p></section>"""


def _ci2(c: list[float], nd: int = 2) -> str:
    return f"[{f2(c[0], nd)}, {f2(c[1], nd)}]"


def section_toolcall(d: dict) -> str:
    """Tool-call vs. prose study, read from results/toolcall/summary.json."""
    tc = d.get("toolcall")
    if not tc:
        return ""
    v = tc["verdict"]
    prose = {r["method"]: r for r in tc["prose"]}
    contrast = {r["method"]: r for r in tc["contrast"]}
    trs, crs, srs = [], [], []
    for r in tc["tool_call"]:
        m = r["method"]
        p = prose.get(m)
        kind = "control" if m in CONTROLS else ""
        cells = "".join(
            f'<td data-k="{suite}-decode">{f2(x["decode_speedup"])} '
            f'<span class="muted">{_ci2(x["decode_ci"])}</span></td>'
            f'<td data-k="{suite}-e2e">{f2(x["speedup"])} '
            f'<span class="muted">{_ci2(x["ci"])}</span></td>'
            f'<td data-k="{suite}-tau">{f2(x["tokens_per_step"])}</td>'
            f'<td data-k="{suite}-acc">{f2(x["acceptance"])}</td>'
            f'<td data-k="{suite}-lossless">{x["lossless"]}/{x["n"]}</td>'
            if x
            else "<td>–</td>" * 5
            for suite, x in (("tool", r), ("prose", p))
        )
        trs.append(
            f'<tr data-method="{esc(m)}" class="{kind}"><th scope="row">{esc(m)}</th>{cells}</tr>'
        )
        c = contrast.get(m)
        if c and m not in CONTROLS:
            crs.append(
                f'<tr data-method="{esc(m)}"><th scope="row">{esc(m)}</th>'
                f'<td data-k="decode-ratio">{f2(c["decode_speedup_ratio"])} '
                f'<span class="muted">{_ci2(c["decode_speedup_ratio_ci"])}</span></td>'
                f'<td data-k="e2e-ratio">{f2(c["speedup_ratio"])} '
                f'<span class="muted">{_ci2(c["speedup_ratio_ci"])}</span></td>'
                f'<td data-k="acc-diff">{f2(c["acceptance_diff"])} '
                f'<span class="muted">{_ci2(c["acceptance_diff_ci"])}</span></td>'
                f'<td data-k="tau-ratio">{f2(c["tau_ratio"])}</td></tr>'
            )
        sp = tc["spans"].get(m)
        if sp and sp["call"]["proposed"] + sp["text"]["proposed"] > 0:
            srs.append(
                f'<tr data-method="{esc(m)}"><th scope="row">{esc(m)}</th>'
                f"<td>{sp['call']['tokens']}</td>"
                f'<td data-k="call-share">{f2(sp["call"]["draft_supplied_share"])}</td>'
                f'<td data-k="call-acc">{f2(sp["call"]["acceptance"])}</td>'
                f"<td>{sp['text']['tokens']}</td>"
                f'<td data-k="text-share">{f2(sp["text"]["draft_supplied_share"])}</td>'
                f'<td data-k="text-acc">{f2(sp["text"]["acceptance"])}</td></tr>'
            )
    rule = ""
    if "p1" in v:
        p1, p2 = v["p1"], v["p2"]
        rule = (
            f"<ul><li><b>P1, predictability</b> (<code>{esc(p1['method'])}</code> acceptance, "
            f"tool-call minus prose, needs ≥ +0.10): {f2(p1['acceptance_diff'])} "
            f"{_ci2(p1['ci'])}, {'holds' if p1['holds'] else 'does not hold'}.</li>"
            f"<li><b>P2, speed</b> (<code>{esc(p2['method'])}</code> decode-phase speedup, "
            f"tool-call divided by prose, needs &gt; 1): {f2(p2['decode_speedup_ratio'])} "
            f"{_ci2(p2['ci'])}, {'holds' if p2['holds'] else 'does not hold'}.</li></ul>"
        )
    t0, p0 = tc["tool_call"][0], tc["prose"][0]
    mix = tc["output_mix"]
    val = tc.get("validity")
    valid = (
        f'<p class="note">The baseline wrote {val["calls"]} calls in '
        f"{val['prompts_with_call']} of {val['prompts']} outputs; {val['valid_json_calls']} "
        f"parse as JSON with a name and arguments and {val['known_tool_calls']} of those name "
        f"a tool that was offered. {val['hit_token_limit']} outputs hit the 256-token limit. "
        f"No grammar constraint was used.</p>"
        if val
        else ""
    )
    return f"""<section id="toolcall"><h2>Tool calls vs. prose</h2>
<p class="lede">Does speculative decoding pay off more when the model emits tool calls than
when it writes prose? {t0["n"]} function-calling prompts (mean prompt
{t0["mean_prompt_tokens"]:.0f} tokens, mean output {t0["mean_new_tokens"]:.0f}) against a
prose control of {p0["n"]} Spec-Bench prompts run in the same session. The decision rule was
committed before the runs (<code>docs/toolcall-study.md</code>).</p>
<p class="verdict" id="toolcall-verdict"><b>Verdict: {esc(v["verdict"])}.</b></p>
{rule}
<div class="scroll"><table class="data" id="toolcall-table"><thead>
<tr><th rowspan="2">method</th><th colspan="5">tool-call prompts</th>
<th colspan="5">prose control</th></tr>
<tr><th>decode speedup [95% CI]</th><th>end-to-end [95% CI]</th><th>τ</th><th>acceptance</th>
<th>lossless</th><th>decode speedup [95% CI]</th><th>end-to-end [95% CI]</th><th>τ</th>
<th>acceptance</th><th>lossless</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div>
<p class="note">Decode speedup leaves out the time to the first verify step, because the
tool-call prompts are long and prompt processing would otherwise dominate their short outputs.
End-to-end includes it, as in the main benchmark.</p>
<h3>Tool-call relative to prose</h3>
<div class="scroll"><table class="data" id="toolcall-contrast"><thead><tr><th>method</th>
<th>decode speedup ratio [95% CI]</th><th>end-to-end speedup ratio [95% CI]</th>
<th>acceptance difference [95% CI]</th><th>τ ratio</th></tr></thead>
<tbody>{"".join(crs)}</tbody></table></div>
<p class="note">Ratios above 1 and differences above 0 favour tool calls. The two prompt sets
are resampled independently ({tc.get("bootstrap", 0):,} draws).</p>
<h3>Inside the calls vs. free text (exploratory)</h3>
<p>{mix["prompts_with_call"]} of {mix["prompts"]} baseline outputs contain a tool call, and
{pct(mix["call_token_share"], 0)} of the generated tokens sit inside
<code>&lt;tool_call&gt;</code> spans. Draft-supplied share is the fraction of output tokens that
came from an accepted draft; for a fixed draft length k its ceiling is k/(k+1).</p>
<div class="scroll"><table class="data" id="toolcall-spans"><thead><tr><th>method</th>
<th>call tokens</th><th>draft-supplied share (call)</th><th>acceptance (call)</th>
<th>text tokens</th><th>draft-supplied share (text)</th><th>acceptance (text)</th></tr></thead>
<tbody>{"".join(srs)}</tbody></table></div>
{valid}
</section>"""


def _first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def explorer_data(d: dict) -> dict:
    raw, qs = d["raw"], d["questions"]
    base = {r["question_id"]: r for r in raw.get("baseline", [])}
    gap = {(m["method"], m["question_id"]): m["top2_logit_gap"] for m in d["mismatches"]}
    prompts = []
    for qid, b in base.items():
        q = qs.get(qid, {})
        text = q.get("turns", [""])[0]
        btps = b["new_tokens"] / b["total_s"]
        rows = []
        for meth, recs in raw.items():
            r = next((x for x in recs if x["question_id"] == qid), None)
            if r is None:
                continue
            div = _first_diff(r["output_ids"], b["output_ids"])
            tps = r["new_tokens"] / r["total_s"]
            rows.append(
                [
                    meth,
                    r["new_tokens"],
                    round(r["total_s"], 2),
                    round(tps, 1),
                    round(tps / btps, 2),
                    round(r["new_tokens"] / r["steps"], 2) if r["steps"] else None,
                    round(r["accepted"] / r["proposed"], 2) if r["proposed"] > 0 else None,
                    div,
                    gap.get((meth, qid)),
                ]
            )
        prompts.append(
            {
                "id": qid,
                "cat": b["category"],
                "sub": b.get("subcategory", ""),
                "ptok": b["prompt_tokens"],
                "text": text,
                "rows": rows,
            }
        )
    return {"prompts": prompts}


def section_explorer(d: dict) -> str:
    data = explorer_data(d)
    opts = []
    for c in CATEGORIES:
        ps = [p for p in data["prompts"] if p["cat"] == c]
        if not ps:
            continue
        o = "".join(
            f'<option value="{p["id"]}">#{p["id"]} · {esc(p["text"][:70])}'
            f"{'…' if len(p['text']) > 70 else ''}</option>"
            for p in ps
        )
        opts.append(f'<optgroup label="{esc(cat_label(c))}">{o}</optgroup>')
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return f"""<section id="explorer"><h2>Per-prompt explorer</h2>
<p class="lede">Pick a prompt to see how each method did on it. Outputs are stored as token ids
(decoding them needs the model's tokenizer), so the comparison with the baseline is shown as
token-level identity and the index of the first differing token.</p>
<label class="pick">Prompt <select id="prompt-pick">{"".join(opts)}</select></label>
<div id="prompt-view"></div>
<script type="application/json" id="explorer-data">{payload}</script>
</section>"""


# --------------------------------------------------------------------------- page

CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--surface:#ffffff;--ink:#1f1f1e;--ink2:#52514e;
--muted:#6b6a63;--grid:#e4e3de;--line:#d6d5cf;--accent:#2a78d6;--accent2:#eb6834;
--ctrl:#f3f2ee;--pos:#2a78d6;--neg:#e34948;--neutral:#f0efec;--good:#0ca30c;
--k0:#d6d5cf;--k1:#b7d3f6;--k2:#6da7ec;--k3:#2a78d6;--k4:#1c5cab;--k5:#0d366b;--tip:#1f1f1e;
--tipink:#f0efec}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;
--bg:#141413;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#9a998f;--grid:#2c2c2a;
--line:#3a3a37;--accent:#3987e5;--accent2:#d95926;--ctrl:#22221f;--pos:#3987e5;--neg:#e66767;
--neutral:#383835;--k0:#4a4a46;--k1:#184f95;--k2:#256abf;--k3:#3987e5;--k4:#6da7ec;--k5:#b7d3f6;
--tip:#f0efec;--tipink:#1a1a19}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#141413;--surface:#1a1a19;--ink:#f0efec;
--ink2:#c3c2b7;--muted:#9a998f;--grid:#2c2c2a;--line:#3a3a37;--accent:#3987e5;--accent2:#d95926;
--ctrl:#22221f;--pos:#3987e5;--neg:#e66767;--neutral:#383835;--k0:#4a4a46;--k1:#184f95;
--k2:#256abf;--k3:#3987e5;--k4:#6da7ec;--k5:#b7d3f6;--tip:#f0efec;--tipink:#1a1a19}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,
BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;font-feature-settings:"tnum" 1}
main{max-width:1080px;margin:0 auto;padding:0 16px 64px}
header{max-width:1080px;margin:0 auto;padding:40px 16px 8px;display:flex;gap:16px;
align-items:flex-start;justify-content:space-between}
h1{font-size:26px;font-weight:600;margin:0 0 6px;letter-spacing:-.01em}
h2{font-size:19px;font-weight:600;margin:0 0 8px}
h3{font-size:14px;font-weight:600;margin:0 0 8px;color:var(--ink2)}
.subtitle{color:var(--ink2);margin:0;max-width:70ch}
section{background:var(--surface);border:1px solid var(--grid);border-radius:12px;
padding:22px 24px;margin:18px 0}
.lede{color:var(--ink2);margin:0 0 14px;max-width:80ch}
.note{color:var(--ink2);font-size:14px;max-width:80ch}
.muted{color:var(--muted);fill:var(--muted)}
code{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--ctrl);
padding:1px 5px;border-radius:4px}
a{color:var(--accent)}
nav.toc{max-width:1080px;margin:0 auto;padding:4px 16px;display:flex;flex-wrap:wrap;gap:4px 14px;
font-size:13px}
nav.toc a{color:var(--ink2);text-decoration:none}
nav.toc a:hover{color:var(--accent)}
button.theme{background:var(--surface);color:var(--ink2);border:1px solid var(--line);
border-radius:8px;padding:6px 10px;font:inherit;font-size:13px;cursor:pointer;white-space:nowrap}
dl.setup{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px 28px;
margin:0}
dl.setup dt{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
dl.setup dd{margin:2px 0 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;
background:none;border:0;padding:0}
.tile{background:var(--surface);border:1px solid var(--grid);border-radius:12px;padding:16px 18px}
.tile .big{font-size:28px;font-weight:600;letter-spacing:-.01em}
.tile .sub{color:var(--ink2);font-size:13px}
.tile[data-tile=best] .big{color:var(--accent)}
.scroll{overflow-x:auto;margin:0}
figure{margin:0}
svg.chart{width:100%;min-width:640px;height:auto;display:block;font-size:12px}
svg .grid{stroke:var(--grid);stroke-width:1}
svg .ref{stroke:var(--muted);stroke-width:1.2;stroke-dasharray:3 3}
svg .tick,svg .axis-label{fill:var(--muted);font-size:11px}
svg .mlabel{fill:var(--ink);font-size:12.5px}
svg .val{fill:var(--ink);font-size:12.5px}
svg .val .muted{fill:var(--muted)}
svg .band{fill:var(--ctrl)}
svg .hit{fill:transparent}
svg .row .ci{stroke:var(--ink);stroke-width:2.5;stroke-linecap:round;opacity:.4}
svg .row .pt{fill:var(--ink);stroke:var(--surface);stroke-width:2}
svg .row.novel .ci{stroke:var(--accent);opacity:.5}
svg .row.novel .pt{fill:var(--accent)}
svg .row.control .pt{fill:var(--muted)}
svg .row.control .ci{stroke:var(--muted)}
svg .row.control .mlabel{font-style:italic}
svg .row.novel .mlabel{fill:var(--accent);font-weight:600}
svg .row:hover .hit,svg .row:focus .hit{fill:var(--ctrl)}
svg .row:focus{outline:none}
svg .line{fill:none;stroke-width:2}
svg .s1{stroke:var(--accent)}
svg .dot.s1{fill:var(--accent);stroke:var(--surface);stroke-width:1.5}
svg .s2{stroke:var(--accent2)}
svg .dot.s2{fill:var(--accent2);stroke:var(--surface);stroke-width:1.5}
svg .series-label{font-size:12px;stroke:none;fill:var(--ink)}
svg .hitc{fill:transparent}
svg .pt-hit:hover .dot{r:6}
svg .kmark line{stroke:var(--line);stroke-width:1;stroke-dasharray:2 3}
svg .kmark text{fill:var(--ink2);font-size:11.5px}
svg .kmark text.muted{fill:var(--muted)}
svg .kmark.best line{stroke:var(--accent);stroke-dasharray:none;opacity:.6}
svg .kmark.best text{fill:var(--accent);font-weight:600}
svg .seg{stroke:none}
svg .seg.k0{fill:var(--k0)} svg .seg.k1{fill:var(--k1)} svg .seg.k2{fill:var(--k2)}
svg .seg.k3{fill:var(--k3)} svg .seg.k4{fill:var(--k4)} svg .seg.k5{fill:var(--k5)}
svg .seg:hover{opacity:.8}
svg .seglabel{font-size:11px;fill:#fff;pointer-events:none}
svg .seglabel.k0,svg .seglabel.k1,svg .seglabel.k2{fill:#1f1f1e}
:root[data-theme="dark"] svg .seglabel{fill:#fff}
:root[data-theme="dark"] svg .seglabel.k3,:root[data-theme="dark"] svg .seglabel.k4,
:root[data-theme="dark"] svg .seglabel.k5{fill:#1a1a19}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) svg .seglabel{fill:#fff}
:root:not([data-theme="light"]) svg .seglabel.k3,:root:not([data-theme="light"]) svg .seglabel.k4,
:root:not([data-theme="light"]) svg .seglabel.k5{fill:#1a1a19}}
svg .krow.novel .mlabel{fill:var(--accent);font-weight:600}
svg .gapdot{fill:var(--accent);fill-opacity:.75;stroke:var(--surface);stroke-width:1.5}
svg .gapdot:hover{fill-opacity:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:12.5px;color:var(--ink2);margin:10px 0 0}
.legend .heat{padding:2px 8px;border-radius:4px}
.klegend i.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;
vertical-align:-1px}
i.k0{background:var(--k0)} i.k1{background:var(--k1)} i.k2{background:var(--k2)}
i.k3{background:var(--k3)} i.k4{background:var(--k4)} i.k5{background:var(--k5)}
.key{font-weight:600} .key.novel{color:var(--accent)} .key.other{color:var(--ink)}
.swatch.control{display:inline-block;width:12px;height:12px;background:var(--ctrl);
border:1px solid var(--line);border-radius:3px;margin-right:6px;vertical-align:-1px}
table.data{border-collapse:collapse;font-size:13.5px;width:100%}
table.data th,table.data td{padding:6px 10px;text-align:right;border-bottom:1px solid var(--grid);
white-space:nowrap}
table.data th:first-child,table.data td:first-child{text-align:left}
table.data thead th{font-weight:600;color:var(--ink2);font-size:12.5px}
table.data tbody th{font-weight:500}
table.data tr.novel th{color:var(--accent)}
table.data tr.control{background:var(--ctrl)}
table.data tr.best{background:var(--ctrl)}
table.heatmap{table-layout:fixed;min-width:720px}
table.heatmap th:first-child{width:150px}
table.heatmap td,table.heatmap thead th{text-align:center;font-variant-numeric:tabular-nums}
table.heatmap thead th:first-child{text-align:left}
.narrow{max-width:420px}
table.bars thead th{text-align:left}
.heat.pos{background:color-mix(in oklab,var(--pos) var(--w),var(--neutral))}
.heat.neg{background:color-mix(in oklab,var(--neg) var(--w),var(--neutral))}
table.bars td.barcell{position:relative;min-width:180px;text-align:left}
table.bars .bar{display:inline-block;height:10px;width:calc(var(--v) * .7);background:var(--accent);
opacity:.55;border-radius:0 3px 3px 0;margin-right:8px;vertical-align:middle}
table.bars .bar.acc{background:var(--ink2)}
.num{font-variant-numeric:tabular-nums}
details{margin-top:12px}
summary{cursor:pointer;color:var(--ink2);font-size:14px}
ul.notes{margin:12px 0 0;padding-left:18px;color:var(--ink2)}
label.pick{display:flex;gap:10px;align-items:center;font-size:14px;color:var(--ink2);
flex-wrap:wrap}
label.pick select{flex:1;min-width:0;max-width:100%;font:inherit;padding:6px 8px;border-radius:8px;
border:1px solid var(--line);background:var(--surface);color:var(--ink)}
.prompt-text{white-space:pre-wrap;background:var(--ctrl);border-radius:8px;padding:12px 14px;
margin:14px 0;max-height:220px;overflow:auto;font-size:14px}
.meta{color:var(--muted);font-size:13px}
.same{color:var(--good)} .diff{color:var(--neg)}
#tip{position:fixed;pointer-events:none;background:var(--tip);color:var(--tipink);font-size:12.5px;
padding:6px 9px;border-radius:6px;max-width:340px;opacity:0;transition:opacity .08s;z-index:10}
footer{max-width:1080px;margin:0 auto;padding:0 16px 40px;color:var(--muted);font-size:13px}
"""

JS = r"""
(function(){
  var root=document.documentElement, btn=document.getElementById('theme');
  function stored(){try{return localStorage.getItem('specdec-theme')}catch(e){return null}}
  function apply(t){if(t){root.setAttribute('data-theme',t)}else{root.removeAttribute('data-theme')}
    var dark=t?t==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
    btn.textContent=dark?'Light mode':'Dark mode';}
  apply(stored());
  btn.addEventListener('click',function(){
    var dark=root.getAttribute('data-theme')?root.getAttribute('data-theme')==='dark'
      :matchMedia('(prefers-color-scheme: dark)').matches;
    var t=dark?'light':'dark'; try{localStorage.setItem('specdec-theme',t)}catch(e){} apply(t);});

  var tip=document.getElementById('tip');
  function show(el,x,y){tip.textContent=el.getAttribute('data-tip');tip.style.opacity=1;
    var w=tip.offsetWidth,h=tip.offsetHeight;
    tip.style.left=Math.min(x+14,innerWidth-w-8)+'px';tip.style.top=Math.max(y-h-10,8)+'px';}
  document.addEventListener('mousemove',function(e){
    var el=e.target.closest&&e.target.closest('[data-tip]');
    if(el){show(el,e.clientX,e.clientY)}else{tip.style.opacity=0}});
  document.addEventListener('focusin',function(e){
    var el=e.target.closest&&e.target.closest('[data-tip]');
    if(el){var r=el.getBoundingClientRect();show(el,r.left+r.width/2,r.top)}});
  document.addEventListener('focusout',function(){tip.style.opacity=0});

  var data=JSON.parse(document.getElementById('explorer-data').textContent);
  var pick=document.getElementById('prompt-pick'), view=document.getElementById('prompt-view');
  function esc(s){return String(s).replace(/[&<>"]/g,function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
  function f(v,d){return v===null||v===undefined?'–':v.toFixed(d)}
  function render(){
    var p=data.prompts.filter(function(q){return String(q.id)===pick.value})[0]; if(!p)return;
    var h='<p class="meta">Spec-Bench #'+p.id+' · '+esc(p.cat.replace('_',' '))+
      (p.sub&&p.sub!==p.cat?' / '+esc(p.sub):'')+' · '+p.ptok+
      ' prompt tokens (with chat template)</p>'+
      '<div class="prompt-text">'+esc(p.text)+'</div><div class="scroll"><table class="data">'+
      '<thead><tr><th>method</th><th>tokens</th><th>time (s)</th><th>tok/s</th>'+
      '<th>vs. baseline</th><th>τ</th><th>acceptance</th><th>output vs. baseline</th>'+
      '</tr></thead><tbody>';
    p.rows.forEach(function(r){
      var out=r[7]===null?'<span class="same">identical</span>':
        '<span class="diff">differs from token '+r[7]+'</span>'+
        (r[8]!==null&&r[8]!==undefined?
          ' <span class="muted">(top-2 gap '+r[8].toFixed(4)+')</span>':'');
      h+='<tr><th scope="row">'+esc(r[0])+'</th><td>'+r[1]+'</td><td>'+f(r[2],2)+'</td><td>'+
        f(r[3],1)+'</td><td>'+f(r[4],2)+'×</td><td>'+f(r[5],2)+'</td><td>'+f(r[6],2)+'</td><td>'+
        out+'</td></tr>';});
    view.innerHTML=h+'</tbody></table></div>';
    try{history.replaceState(null,'','#prompt-'+p.id)}catch(e){}
  }
  var m=location.hash.match(/^#prompt-(\d+)$/);
  if(m&&pick.querySelector('option[value="'+m[1]+'"]')){pick.value=m[1];}
  pick.addEventListener('change',render); render();
  if(m){document.getElementById('explorer').scrollIntoView();}
})();
"""


def render_page(d: dict) -> str:
    env = d["env"]
    sections = [
        section_overall(d),
        section_setup(d),
        section_categories(d),
        section_tau(d),
        section_latency(d),
        section_draft_lengths(d),
        section_lossless(d),
        section_run1(d),
        section_toolcall(d),
        section_explorer(d),
    ]
    toc = [
        ("overall", "Overall"),
        ("setup", "Setup"),
        ("categories", "Categories"),
        ("tau", "τ & acceptance"),
        ("latency", "Verify latency"),
        ("draft-lengths", "Draft lengths"),
        ("lossless", "Losslessness"),
        ("run1", "Run 1"),
        *([("toolcall", "Tool calls")] if d.get("toolcall") else []),
        ("explorer", "Explorer"),
    ]
    nav = "".join(f'<a href="#{a}">{esc(t)}</a>' for a, t in toc)
    target = str(env.get("target", "")).split("/")[-1]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>specdec-bench results</title>
<meta name="description" content="Speculative decoding benchmark results for {esc(target)} on
{esc(env.get("chip"))}, generated from the committed results/ files.">
<style>{CSS}</style></head>
<body>
<header><div><h1>specdec-bench results</h1>
<p class="subtitle">Lossless speculative decoding for {esc(target)} with MLX on
{esc(env.get("chip"))}. Every number below is read from the committed files in
<code>results/</code>.</p></div>
<button class="theme" id="theme" type="button">Dark mode</button></header>
<nav class="toc" aria-label="Sections">{nav}</nav>
<main>
{section_headline(d)}
{"".join(sections)}
</main>
<footer>Generated by <code>specdec-bench serve</code> from <code>results/summary.json</code>,
<code>results/microbench.json</code>, <code>results/mismatches.json</code>,
<code>results/raw/</code>, <code>results/run1-contended/summary.json</code> and
<code>data/question.jsonl</code>. No network access, no external assets.</footer>
<div id="tip" role="tooltip"></div>
<script>{JS}</script>
</body></html>
"""


def build_site(
    results: Path = Path("results"),
    out: Path = Path("build/site"),
    questions_path: Path = DEFAULT_PATH,
) -> Path:
    """Write ``out/index.html`` from the committed result files and return its path."""
    page = render_page(load_inputs(results, questions_path))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def make_server(out: Path, host: str = "127.0.0.1", port: int = 8000):
    """A threaded static file server for ``out`` bound to ``host:port`` (0 = any free port)."""
    import functools
    import http.server

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal clean
            pass

    handler = functools.partial(Quiet, directory=str(out))
    return http.server.ThreadingHTTPServer((host, port), handler)


def serve(
    results: Path = Path("results"),
    out: Path = Path("build/site"),
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = False,
) -> None:
    """Build the page, then serve ``out`` on ``host:port`` until interrupted."""
    path = build_site(results, out)
    try:
        httpd = make_server(out, host, port)
    except OSError as e:
        raise SystemExit(f"cannot bind {host}:{port} ({e}); try --port 0 for a free port") from e
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"wrote {path}")
    print(f"serving results page at {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
