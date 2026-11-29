"""Tool-call vs. prose study: tables and verdict from results/toolcall/ (no model or GPU).

The plan and the decision rule are in docs/toolcall-study.md, committed before the runs.
Layout read here:

    results/toolcall/raw/<method>.jsonl         48 tool-call prompts
    results/toolcall/prose-raw/<method>.jsonl   same-session prose control (24 prompts)
    results/toolcall/baseline_outputs.jsonl     decoded baseline outputs (``annotate``)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .report import _fmt, load_raw

# Qwen2.5's tool-call delimiters are single special tokens.
TOOL_OPEN, TOOL_CLOSE = 151657, 151658
PRIMARY_ACCEPT, PRIMARY_SPEED = "draft-k4", "adaptive"
MIN_ACCEPT_GAIN = 0.10
SUITES = {"tool_call": "raw", "prose": "prose-raw"}


def call_mask(ids: list[int]) -> list[bool]:
    """True for tokens inside a tool call, tags included. A call left open at the
    token limit counts as inside to the end."""
    out, inside = [], False
    for t in ids:
        if t == TOOL_OPEN:
            inside = True
        out.append(inside)
        if t == TOOL_CLOSE:
            inside = False
    return out


def span_counts(rec: dict) -> dict[str, list[int]]:
    """Per span ("call" / "text"): [output tokens, tokens supplied by an accepted
    draft, draft tokens proposed, draft tokens accepted].

    Each verify step [proposed p, accepted n] emits n accepted draft tokens and then
    one target token. Accepted tokens are counted at their own position; the p - n
    rejected ones are counted in the span of the position where the draft broke.
    """
    ids = rec["output_ids"]
    mask = call_mask(ids)
    out = {"call": [0, 0, 0, 0], "text": [0, 0, 0, 0]}
    for m in mask:
        out["call" if m else "text"][0] += 1
    pos = 0
    for p, n in rec.get("step_log", []):
        if not ids:
            break
        for j in range(n):
            if pos + j < len(ids):
                s = out["call" if mask[pos + j] else "text"]
                s[1] += 1
                s[2] += 1
                s[3] += 1
        if p > n:
            brk = min(pos + n, len(ids) - 1)
            out["call" if mask[brk] else "text"][2] += p - n
        pos += n + 1
    return out


def decode_phase(rec: dict) -> tuple[int, float]:
    """(tokens, seconds) after the first verify step, which removes prompt processing."""
    log = rec.get("step_log") or []
    first = (log[0][1] + 1) if log else 1
    return max(rec["new_tokens"] - first, 0), max(rec["total_s"] - rec["ttft_s"], 0.0)


def _boot_idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _speedup_boots(b_tok, b_t, m_tok, m_t, idx) -> tuple[float, np.ndarray]:
    b_tok, b_t, m_tok, m_t = (np.asarray(x, dtype=float) for x in (b_tok, b_t, m_tok, m_t))
    point = (m_tok.sum() / m_t.sum()) / (b_tok.sum() / b_t.sum())
    boots = (m_tok[idx].sum(1) / m_t[idx].sum(1)) / (b_tok[idx].sum(1) / b_t[idx].sum(1))
    return float(point), boots


def _rate_boots(num, den, idx) -> tuple[float, np.ndarray]:
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if den.sum() <= 0:
        return float("nan"), np.full(len(idx), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = num[idx].sum(1) / den[idx].sum(1)
    return float(num.sum() / den.sum()), boots


def _ci(boots: np.ndarray) -> list[float]:
    if np.isnan(boots).all():
        return [float("nan"), float("nan")]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return [float(lo), float(hi)]


def _suite_stats(data: dict[str, list[dict]], n_boot: int, seed: int, keep=None) -> dict:
    """Per-method numbers for one prompt set, plus the bootstrap draws for contrasts."""
    base = {r["question_id"]: r for r in data["baseline"]}
    ids = sorted(q for q in base if keep is None or q in keep)
    idx = _boot_idx(len(ids), n_boot, seed)
    out = {}
    for meth, recs in data.items():
        by = {r["question_id"]: r for r in recs}
        if any(q not in by for q in ids):
            continue
        rs, bs = [by[q] for q in ids], [base[q] for q in ids]
        e2e, e2e_b = _speedup_boots(
            [b["new_tokens"] for b in bs], [b["total_s"] for b in bs],
            [r["new_tokens"] for r in rs], [r["total_s"] for r in rs], idx,
        )  # fmt: skip
        bd, rd = [decode_phase(b) for b in bs], [decode_phase(r) for r in rs]
        dec, dec_b = _speedup_boots(
            [x[0] for x in bd], [x[1] for x in bd], [x[0] for x in rd], [x[1] for x in rd], idx
        )
        prop, acc = [max(r["proposed"], 0) for r in rs], [r["accepted"] for r in rs]
        a, a_b = _rate_boots(acc, prop, idx)
        tok, steps = sum(r["new_tokens"] for r in rs), sum(r["steps"] for r in rs)
        out[meth] = {
            "method": meth,
            "n": len(ids),
            "new_tokens": tok,
            "mean_new_tokens": tok / len(ids),
            "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rs) / len(ids),
            "tok_per_s": tok / sum(r["total_s"] for r in rs),
            "decode_tok_per_s": sum(x[0] for x in rd) / sum(x[1] for x in rd),
            "speedup": e2e, "ci": _ci(e2e_b),
            "decode_speedup": dec, "decode_ci": _ci(dec_b),
            "tokens_per_step": tok / steps if steps else float("nan"),
            "acceptance": a, "acceptance_ci": _ci(a_b),
            "lossless": sum(r["output_ids"] == base[r["question_id"]]["output_ids"] for r in rs),
            "_boots": {"e2e": e2e_b, "decode": dec_b, "acceptance": a_b},
        }  # fmt: skip
    return out


def _contrast(tool: dict, prose: dict) -> dict:
    """Tool-call vs. prose, per method. The two sets are resampled independently, so
    the draws can be combined position by position."""
    out = {}
    for meth in tool:
        if meth not in prose:
            continue
        t, p = tool[meth], prose[meth]
        row = {"method": meth}
        with np.errstate(invalid="ignore", divide="ignore"):
            for key, name in (("decode", "decode_speedup"), ("e2e", "speedup")):
                row[f"{name}_ratio"] = t[name] / p[name]
                row[f"{name}_ratio_ci"] = _ci(t["_boots"][key] / p["_boots"][key])
            row["acceptance_diff"] = t["acceptance"] - p["acceptance"]
            row["acceptance_diff_ci"] = _ci(t["_boots"]["acceptance"] - p["_boots"]["acceptance"])
        row["tau_ratio"] = t["tokens_per_step"] / p["tokens_per_step"]
        out[meth] = row
    return out


def _spans(recs: list[dict]) -> dict:
    tot = {"call": [0, 0, 0, 0], "text": [0, 0, 0, 0]}
    for r in recs:
        for k, v in span_counts(r).items():
            for i in range(4):
                tot[k][i] += v[i]
    return {
        k: {
            "tokens": v[0],
            "draft_supplied_share": v[1] / v[0] if v[0] else float("nan"),
            "proposed": v[2],
            "accepted": v[3],
            "acceptance": v[3] / v[2] if v[2] else float("nan"),
        }
        for k, v in tot.items()
    }


def _verdict(contrast: dict) -> dict:
    p1, p2 = contrast.get(PRIMARY_ACCEPT), contrast.get(PRIMARY_SPEED)
    if not p1 or not p2:
        return {"verdict": "incomplete"}
    p1_ok = p1["acceptance_diff"] >= MIN_ACCEPT_GAIN and p1["acceptance_diff_ci"][0] > 0
    p2_ok = p2["decode_speedup_ratio"] > 1 and p2["decode_speedup_ratio_ci"][0] > 1
    verdict = (
        "supported" if p1_ok and p2_ok
        else "more predictable but not faster" if p1_ok
        else "not supported"
    )  # fmt: skip
    return {
        "verdict": verdict,
        "p1": {
            "method": PRIMARY_ACCEPT, "holds": bool(p1_ok),
            "acceptance_diff": p1["acceptance_diff"], "ci": p1["acceptance_diff_ci"],
        },
        "p2": {
            "method": PRIMARY_SPEED, "holds": bool(p2_ok),
            "decode_speedup_ratio": p2["decode_speedup_ratio"],
            "ci": p2["decode_speedup_ratio_ci"],
        },
    }  # fmt: skip


def _strip(stats: dict) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "_boots"} for r in stats.values()]


def analyse(tool_raw: dict, prose_raw: dict, n_boot: int = 10000) -> dict:
    """Everything the tables show, as plain JSON-serialisable data."""
    tool = _suite_stats(tool_raw, n_boot, seed=0)
    prose = _suite_stats(prose_raw, n_boot, seed=1)
    contrast = _contrast(tool, prose)
    with_call = {r["question_id"] for r in tool_raw["baseline"] if TOOL_OPEN in r["output_ids"]}
    tool_c = _suite_stats(tool_raw, n_boot, seed=0, keep=with_call)
    base_spans = _spans(tool_raw["baseline"])
    return {
        "tool_call": _strip(tool),
        "prose": _strip(prose),
        "contrast": list(contrast.values()),
        "verdict": _verdict(contrast),
        "sensitivity_calls_only": {
            "n": len(with_call),
            "verdict": _verdict(_contrast(tool_c, prose)),
        },
        "spans": {m: _spans(recs) for m, recs in tool_raw.items()},
        "output_mix": {
            "prompts": len(tool_raw["baseline"]),
            "prompts_with_call": len(with_call),
            "call_token_share": base_spans["call"]["tokens"]
            / max(base_spans["call"]["tokens"] + base_spans["text"]["tokens"], 1),
        },
    }


def annotate(d: Path, tokenizer) -> Path:
    """Decode the baseline tool-call outputs once (tokenizer only, no GPU) and record
    how many calls each holds and how many parse as JSON with a name and arguments."""
    tool_names = {
        json.loads(line)["question_id"]: {t["function"]["name"] for t in json.loads(line)["tools"]}
        for line in (Path(__file__).resolve().parents[2] / "data" / "toolcall.jsonl").open()
    }
    out = d / "baseline_outputs.jsonl"
    with out.open("w") as f:
        for line in (d / "raw" / "baseline.jsonl").open():
            r = json.loads(line)
            text = tokenizer.decode(r["output_ids"])
            calls = [c.split("</tool_call>")[0] for c in text.split("<tool_call>")[1:]]
            valid = known = 0
            for c in calls:
                try:
                    obj = json.loads(c)
                except ValueError:
                    continue
                if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                    valid += 1
                    known += obj["name"] in tool_names.get(r["question_id"], set())
            rec = {
                "question_id": r["question_id"],
                "new_tokens": r["new_tokens"],
                "calls": len(calls),
                "valid_json_calls": valid,
                "known_tool_calls": known,
                "hit_token_limit": r["new_tokens"] >= 256,
                "text": text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def _validity(d: Path) -> dict | None:
    p = d / "baseline_outputs.jsonl"
    if not p.exists():
        return None
    rs = [json.loads(line) for line in p.open()]
    return {
        "prompts": len(rs),
        "prompts_with_call": sum(r["calls"] > 0 for r in rs),
        "calls": sum(r["calls"] for r in rs),
        "valid_json_calls": sum(r["valid_json_calls"] for r in rs),
        "known_tool_calls": sum(r["known_tool_calls"] for r in rs),
        "hit_token_limit": sum(r["hit_token_limit"] for r in rs),
    }


def _ci_s(ci: list[float], nd: int = 2) -> str:
    return f"[{_fmt(ci[0], nd)}, {_fmt(ci[1], nd)}]"


def markdown(s: dict) -> str:
    env = s.get("env", {})
    v = s["verdict"]
    out = [
        "# Tool-call vs. prose (auto-generated by `specdec-bench report-toolcall`)\n",
        f"Target `{env.get('target')}`, greedy, max_new_tokens={env.get('max_new_tokens')}, "
        f"{env.get('chip')}, mlx {env.get('mlx')}, mlx-lm {env.get('mlx_lm')}. "
        "Plan and decision rule: `docs/toolcall-study.md`.\n",
        f"**Verdict: {v['verdict']}.**",
    ]
    if "p1" in v:
        p1, p2 = v["p1"], v["p2"]
        out += [
            f"- P1 (`{p1['method']}` acceptance, tool-call − prose ≥ +0.10): "
            f"{p1['acceptance_diff']:+.2f} {_ci_s(p1['ci'])}: "
            f"{'holds' if p1['holds'] else 'does not hold'}.",
            f"- P2 (`{p2['method']}` decode-phase speedup, tool-call / prose > 1): "
            f"{p2['decode_speedup_ratio']:.2f} {_ci_s(p2['ci'])}: "
            f"{'holds' if p2['holds'] else 'does not hold'}.",
        ]
    sv = s["sensitivity_calls_only"]
    if "p1" in sv["verdict"]:
        out.append(
            f"- Restricted to the {sv['n']} prompts whose baseline output contains a tool "
            f"call: {sv['verdict']['verdict']} (P1 {sv['verdict']['p1']['acceptance_diff']:+.2f} "
            f"{_ci_s(sv['verdict']['p1']['ci'])}, P2 "
            f"{sv['verdict']['p2']['decode_speedup_ratio']:.2f} "
            f"{_ci_s(sv['verdict']['p2']['ci'])})."
        )
    out.append("")
    head = (
        "| method | tok/s | speedup, end to end [95% CI] | speedup, decode phase [95% CI] "
        "| τ | acceptance [95% CI] | lossless |\n|---|---:|---:|---:|---:|---:|---:|"
    )
    for key, title in (("tool_call", "Tool-call prompts"), ("prose", "Prose control")):
        rows = s[key]
        if not rows:
            continue
        out += [
            f"## {title} (n={rows[0]['n']}, mean prompt {rows[0]['mean_prompt_tokens']:.0f} "
            f"tokens, mean output {rows[0]['mean_new_tokens']:.0f} tokens)\n",
            head,
        ]
        for r in rows:
            acc = (
                "–" if r["acceptance"] != r["acceptance"]
                else f"{r['acceptance']:.2f} {_ci_s(r['acceptance_ci'])}"
            )  # fmt: skip
            out.append(
                f"| {r['method']} | {r['tok_per_s']:.1f} | {r['speedup']:.2f} {_ci_s(r['ci'])} "
                f"| {r['decode_speedup']:.2f} {_ci_s(r['decode_ci'])} "
                f"| {r['tokens_per_step']:.2f} | {acc} | {r['lossless']}/{r['n']} |"
            )
        out.append("")
    out += [
        "## Tool-call relative to prose\n",
        "Ratios above 1 and differences above 0 favour tool calls. The two prompt sets are "
        "resampled independently.\n",
        "| method | decode-phase speedup ratio [95% CI] | end-to-end speedup ratio [95% CI] "
        "| acceptance difference [95% CI] | τ ratio |\n|---|---:|---:|---:|---:|",
    ]
    for r in s["contrast"]:
        if r["method"].startswith("baseline"):
            continue
        acc = (
            "–" if r["acceptance_diff"] != r["acceptance_diff"]
            else f"{r['acceptance_diff']:+.2f} {_ci_s(r['acceptance_diff_ci'])}"
        )  # fmt: skip
        out.append(
            f"| {r['method']} | {r['decode_speedup_ratio']:.2f} "
            f"{_ci_s(r['decode_speedup_ratio_ci'])} | {r['speedup_ratio']:.2f} "
            f"{_ci_s(r['speedup_ratio_ci'])} | {acc} | {r['tau_ratio']:.2f} |"
        )
    mix = s["output_mix"]
    out += [
        "",
        "## Inside tool calls vs. free text (exploratory)\n",
        f"{mix['prompts_with_call']} of {mix['prompts']} baseline outputs contain a tool call; "
        f"{100 * mix['call_token_share']:.0f}% of the generated tokens are inside "
        "`<tool_call>` spans. Draft-supplied share = output tokens that came from an accepted "
        "draft (the ceiling for a fixed draft length k is k/(k+1)).\n",
        "| method | call tokens | draft-supplied share (call) | acceptance (call) "
        "| text tokens | draft-supplied share (text) | acceptance (text) |\n"
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for meth, sp in s["spans"].items():
        if sp["call"]["proposed"] + sp["text"]["proposed"] == 0:
            continue
        c, t = sp["call"], sp["text"]
        out.append(
            f"| {meth} | {c['tokens']} | {_fmt(c['draft_supplied_share'])} "
            f"| {_fmt(c['acceptance'])} | {t['tokens']} | {_fmt(t['draft_supplied_share'])} "
            f"| {_fmt(t['acceptance'])} |"
        )
    val = s.get("validity")
    if val:
        out += [
            "",
            "## Are the baseline's calls well formed? (exploratory)\n",
            f"{val['calls']} calls in {val['prompts_with_call']} of {val['prompts']} outputs; "
            f"{val['valid_json_calls']} parse as JSON with a name and arguments, and "
            f"{val['known_tool_calls']} of those name a tool that was offered. "
            f"{val['hit_token_limit']} outputs hit the 256-token limit, which can cut a call "
            "short. No grammar constraint was used.",
        ]
    return "\n".join(out) + "\n"


def report_toolcall(d: Path, n_boot: int = 10000) -> dict:
    tool_raw, prose_raw = load_raw(d / "raw"), load_raw(d / "prose-raw")
    s = analyse(tool_raw, prose_raw, n_boot)
    env_p = d / "raw" / "baseline.env.json"
    s["env"] = json.loads(env_p.read_text()) if env_p.exists() else {}
    s["machine_state"] = {
        f"{suite}/{f.name.removesuffix('.env.json')}": json.loads(f.read_text()).get(
            "machine_state"
        )
        for suite in ("raw", "prose-raw")
        for f in sorted((d / suite).glob("*.env.json"))
    }
    s["validity"] = _validity(d)
    s["bootstrap"] = n_boot
    (d / "summary.json").write_text(json.dumps(s, indent=2) + "\n")
    md = markdown(s)
    (d / "summary.md").write_text(md)
    print(md)
    return s
