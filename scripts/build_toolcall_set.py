"""Build data/toolcall.jsonl: a seeded sample of single-turn function-calling prompts.

Source: NousResearch/hermes-function-calling-v1, file func-calling-singleturn.json
(Apache-2.0 per the dataset card). Only the tool schemas and the user request are
kept; the dataset's own system prompt and reference answer are dropped, because the
prompts are re-rendered with Qwen2.5's native tool chat template at run time.

    uv run python scripts/build_toolcall_set.py            # downloads ~10 MB once
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "NousResearch/hermes-function-calling-v1"
FILE = "func-calling-singleturn.json"
REVISION = None  # filled into the provenance record from the download path
N = 48
SEED = 0
OUT = Path(__file__).resolve().parents[1] / "data" / "toolcall.jsonl"


def usable(e: dict) -> dict | None:
    try:
        tools = json.loads(e["tools"]) if isinstance(e["tools"], str) else e["tools"]
    except (TypeError, ValueError):
        return None
    conv = e["conversations"]
    human = [c["value"] for c in conv if c["from"] == "human"]
    gpt = [c["value"] for c in conv if c["from"] == "gpt"]
    if not (isinstance(tools, list) and 2 <= len(tools) <= 8 and len(human) == 1 and gpt):
        return None
    if not all(isinstance(t, dict) and t.get("type") == "function" for t in tools):
        return None
    if not (40 <= len(human[0]) <= 1500):
        return None
    n_ref = gpt[0].count("<tool_call>")
    if n_ref < 1:
        return None
    return {"tools": tools, "prompt": human[0], "ref_calls": n_ref}


def main() -> None:
    path = Path(hf_hub_download(REPO, FILE, repo_type="dataset"))
    revision = path.parent.name if path.parent.parent.name == "snapshots" else "unknown"
    data = json.loads(path.read_text())
    pool = []
    for e in sorted(data, key=lambda e: e["id"]):
        u = usable(e)
        if u:
            pool.append(u | {"source_id": e["id"], "subcategory": e.get("category") or "unknown"})
    rng = random.Random(f"{SEED}-toolcall")
    picked = rng.sample(pool, N)
    with OUT.open("w") as f:
        for i, p in enumerate(picked):
            rec = {
                "question_id": 10001 + i,
                "category": "tool_call",
                "subcategory": p["subcategory"],
                "source": f"{REPO}@{revision}:{FILE}",
                "source_id": p["source_id"],
                "ref_calls": p["ref_calls"],
                "tools": p["tools"],
                "prompt": p["prompt"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"pool {len(pool)} of {len(data)}; wrote {N} to {OUT} (revision {revision})")


if __name__ == "__main__":
    main()
