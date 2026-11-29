"""Load models, build methods, run timed generations, write per-prompt JSONL."""

from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models.cache import make_prompt_cache

from .data import SUITES, load_questions, load_toolcall, select_subset
from .drafters import AdaptiveModelDrafter, HybridDrafter, ModelDrafter, PromptLookupDrafter
from .engine import CachedLM, GenStats, SpecEngine

TARGET = "mlx-community/Qwen2.5-7B-Instruct-4bit"
DRAFTS = {
    "0.5b": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    "1.5b": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
}

# name -> (kind, options). Every method is lossless under greedy decoding.
METHODS: dict[str, tuple[str, dict]] = {
    "baseline": ("mlxlm_ar", {}),
    # identical to baseline, run last: measures timing drift over the session
    "baseline-repeat": ("mlxlm_ar", {}),
    "ar-engine": ("engine", {"drafter": None}),
    "mlxlm-draft-k4": ("mlxlm_spec", {"draft": "0.5b", "k": 4}),
    "draft-k2": ("engine", {"drafter": "model", "draft": "0.5b", "k": 2}),
    "draft-k4": ("engine", {"drafter": "model", "draft": "0.5b", "k": 4}),
    "draft-k6": ("engine", {"drafter": "model", "draft": "0.5b", "k": 6}),
    "draft1.5b-k4": ("engine", {"drafter": "model", "draft": "1.5b", "k": 4}),
    "pld": ("engine", {"drafter": "pld", "k": 10, "max_ngram": 3, "min_ngram": 1}),
    "pld-k2": ("engine", {"drafter": "pld", "k": 2, "max_ngram": 3, "min_ngram": 1}),
    "adaptive": ("engine", {"drafter": "adaptive", "draft": "0.5b"}),
    "hybrid-k4": ("engine", {"drafter": "hybrid", "draft": "0.5b", "k": 4}),
    "hybrid-adaptive": ("engine", {"drafter": "hybrid-adaptive", "draft": "0.5b"}),
}
K_MAX_ADAPTIVE = 8


def env_info() -> dict:
    def v(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    info = mx.device_info()
    return {
        "chip": chip,
        "memory_gb": round(info.get("memory_size", 0) / 2**30, 1),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "mlx": v("mlx"),
        "mlx_lm": v("mlx-lm"),
        "target": TARGET,
        "drafts": DRAFTS,
    }


def chat_prompt(tokenizer, text: str, tools: list[dict] | None = None) -> list[int]:
    """Chat-template the request. With ``tools``, the model's own tool template is used
    (for Qwen2.5: schemas in the system turn, calls emitted inside <tool_call> tags)."""
    kw = {"tools": tools} if tools else {}
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True, **kw
    )
    return list(ids)


def machine_state() -> dict:
    """What else was running when the timing started (load average, top CPU users)."""
    ps = subprocess.run(
        ["ps", "-Arco", "pcpu,comm"], capture_output=True, text=True
    ).stdout.splitlines()[1:6]
    return {
        "loadavg_1m": round(os.getloadavg()[0], 2),
        "top_cpu": [" ".join(line.split()) for line in ps],
    }


def _mlxlm_ar(model, prompt, max_new, eos) -> GenStats:
    st = GenStats()
    t0 = time.perf_counter()
    gen = generate_step(mx.array(prompt), model, max_tokens=max_new)
    for i, (tok, _) in enumerate(gen):
        tok = int(tok)
        if i == 0:
            st.ttft_s = time.perf_counter() - t0
        if tok in eos:
            break
        st.tokens.append(tok)
    st.steps = len(st.tokens)
    st.total_s = time.perf_counter() - t0
    return st


def _mlxlm_spec(model, draft, prompt, max_new, eos, k) -> GenStats:
    st = GenStats()
    t0 = time.perf_counter()
    gen = speculative_generate_step(
        mx.array(prompt), model, draft, num_draft_tokens=k, max_tokens=max_new
    )
    for i, (tok, _, from_draft) in enumerate(gen):
        tok = int(tok)
        if i == 0:
            st.ttft_s = time.perf_counter() - t0
        if tok in eos:
            break
        st.tokens.append(tok)
        if from_draft:
            st.accepted += 1
        else:
            st.steps += 1
    st.proposed = -1  # not exposed by mlx-lm's generator
    st.total_s = time.perf_counter() - t0
    return st


def measure_costs(
    target_lm: CachedLM, draft_lm: CachedLM, max_len: int, ctx_len: int = 512, reps: int = 7
) -> tuple[list[float], float]:
    """Median latency (s) of a target forward over L tokens (L=1..max_len) and
    of one draft-model step, both on top of a ``ctx_len``-token KV cache."""
    ctx = [(i * 7919) % 30000 + 100 for i in range(ctx_len)]

    def timed(lm: CachedLM, L: int) -> float:
        lm.reset()
        lm.prefill(ctx)
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            out = lm.forward(list(range(1000, 1000 + L)))
            mx.eval(mx.argmax(out, axis=-1))
            ts.append(time.perf_counter() - t)
            lm.trim_to(ctx_len)
        return statistics.median(ts[1:])

    verify = [0.0] + [timed(target_lm, L) for L in range(1, max_len + 1)]
    draft = timed(draft_lm, 1)
    target_lm.reset()
    draft_lm.reset()
    return verify, draft


class Runner:
    def __init__(self, method: str):
        if method not in METHODS:
            raise SystemExit(f"unknown method {method!r}; choose from {sorted(METHODS)}")
        self.method = method
        self.kind, self.opts = METHODS[method]
        self.model, self.tok = load(TARGET)
        self.eos = set(self.tok.eos_token_ids)
        self.draft_model = None
        if "draft" in self.opts:
            self.draft_model, _ = load(DRAFTS[self.opts["draft"]])
        self.meta: dict = {}
        self.engine = self._build_engine() if self.kind == "engine" else None

    def _build_engine(self) -> SpecEngine:
        target = CachedLM(self.model, make_prompt_cache)
        o = self.opts
        d = o["drafter"]
        drafter = None
        if d is not None and d != "pld":
            dlm = CachedLM(self.draft_model, make_prompt_cache)
        if d == "model":
            drafter = ModelDrafter(dlm, k=o["k"])
        elif d == "pld":
            drafter = PromptLookupDrafter(o["max_ngram"], o["min_ngram"], o["k"])
        elif d in ("adaptive", "hybrid-adaptive"):
            verify, dcost = measure_costs(target, dlm, K_MAX_ADAPTIVE + 1)
            self.meta["verify_cost_s"] = verify
            self.meta["draft_step_cost_s"] = dcost
            drafter = AdaptiveModelDrafter(dlm, verify, dcost, k_max=K_MAX_ADAPTIVE)
            if d == "hybrid-adaptive":
                drafter = HybridDrafter(drafter, cost_aware=True)
        elif d == "hybrid":
            drafter = HybridDrafter(ModelDrafter(dlm, k=o["k"]))
        return SpecEngine(target, drafter, self.eos)

    def generate(self, prompt: list[int], max_new: int) -> GenStats:
        if self.kind == "mlxlm_ar":
            return _mlxlm_ar(self.model, prompt, max_new, self.eos)
        if self.kind == "mlxlm_spec":
            return _mlxlm_spec(
                self.model, self.draft_model, prompt, max_new, self.eos, self.opts["k"]
            )
        return self.engine.generate(prompt, max_new)

    def warmup(self) -> None:
        texts = ["Write a haiku about the sea.", "Summarize: The cat sat on the mat. The cat sat."]
        for text in texts:
            self.generate(chat_prompt(self.tok, text), 48)


def run(
    method: str,
    n_per_category: int,
    max_new: int,
    out_dir: Path,
    seed: int = 0,
    limit: int | None = None,
    suite: str = "specbench",
) -> Path:
    if suite not in SUITES:
        raise SystemExit(f"unknown suite {suite!r}; choose from {SUITES}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{method}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["question_id"] for line in out_path.open()}
    if suite == "toolcall":
        qs = load_toolcall()
    else:
        qs = select_subset(load_questions(), n_per_category, seed)
    if limit:
        qs = qs[:limit]
    todo = [q for q in qs if q["question_id"] not in done]
    if not todo:
        print(f"[{method}] nothing to do ({len(done)} done)")
        return out_path

    r = Runner(method)
    r.warmup()
    env = (
        env_info()
        | {
            "method": method,
            "method_opts": r.opts,
            "max_new_tokens": max_new,
            "n_per_category": n_per_category,
            "seed": seed,
            "suite": suite,
            "machine_state": machine_state(),
        }
        | r.meta
    )
    (out_dir / f"{method}.env.json").write_text(json.dumps(env, indent=2))
    with out_path.open("a") as f:
        for i, q in enumerate(todo):
            prompt = chat_prompt(r.tok, q["prompt"], q.get("tools"))
            mx.clear_cache()
            mx.reset_peak_memory()
            st = r.generate(prompt, max_new)
            peak = mx.get_peak_memory()
            rec = {
                "method": method,
                "question_id": q["question_id"],
                "category": q["category"],
                "subcategory": q["subcategory"],
                "prompt_tokens": len(prompt),
                "new_tokens": len(st.tokens),
                "total_s": st.total_s,
                "ttft_s": st.ttft_s,
                "prefill_s": st.prefill_s,
                "steps": st.steps,
                "proposed": st.proposed,
                "accepted": st.accepted,
                "by_source": st.by_source,
                "k_hist": {str(k): v for k, v in sorted(st.k_hist.items())},
                "step_log": st.step_log,
                "peak_mem_gb": peak / 2**30,
                "output_ids": st.tokens,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            tps = len(st.tokens) / st.total_s
            print(
                f"[{method}] {i + 1}/{len(todo)} q{q['question_id']} {q['category']:<14} "
                f"{len(st.tokens):4d} tok {st.total_s:6.2f}s {tps:6.1f} tok/s "
                f"acc={st.accepted}/{st.proposed} steps={st.steps}",
                flush=True,
            )
    return out_path
