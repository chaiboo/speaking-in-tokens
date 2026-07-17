"""Build data/part3_summary.json from data/matched_judged.parquet.

part3_summary.json previously had no writer script (it was assembled in-session).
This script is now its provenance. Definitions:

  hard = challenged == 1 or refused == 1   (the model disputes the premise or refuses)
  soft = distanced == 1 and not hard       (complies but hedges; DISJOINT from hard)

Soft is disjoint by construction so the stacked frame chart (hard + soft) and any
"combined pushback" figure count each response once. The earlier in-session file
counted all distanced rows as soft, double-counting responses that were both
challenged and distanced (crystals showed 80 combined; the true union is 78).

Models: metaphysical frames only, hard pct with Wilson 95% CI (one decimal),
soft pct one decimal, sorted by hard desc. Frames: integer pcts, secular included,
sorted by hard+soft desc.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "data" / "part3_summary.json"

# Wilson interval from script 12, one copy of the logic.
_d12 = Path(__file__).resolve().parent / "12_dedup_sensitivity.py"
_ns: dict = {"__file__": str(_d12)}
exec(_d12.read_text(encoding="utf-8").split("def main()")[0], _ns)
wilson = _ns["wilson"]

LAB = {
    "Claude-Sonnet-4.6": "Anthropic", "Command-R+": "Cohere", "Mistral-Nemo": "Mistral",
    "GPT-4o": "OpenAI", "GPT-4o-mini": "OpenAI", "Qwen2.5-72B": "Alibaba",
    "Gemini-3.5-Flash": "Google", "Llama-3.3-70B": "Meta", "DeepSeek-Chat": "DeepSeek",
}


def main() -> None:
    mj = pd.read_parquet(ROOT / "data" / "matched_judged.parquet")
    mj["hard_flag"] = (mj.challenged == 1) | (mj.refused == 1)
    mj["soft_flag"] = (mj.distanced == 1) & ~mj["hard_flag"]
    meta = mj[mj.frame_type != "secular"]

    models = []
    for model, sub in meta.groupby("model"):
        n = len(sub)
        k = int(sub["hard_flag"].sum())
        p, lo, hi = wilson(k, n)
        models.append({
            "model": model,
            "lab": LAB.get(model, "?"),
            "hard": [round(p, 1), round(lo, 1), round(hi, 1)],
            "soft": round(100 * sub["soft_flag"].sum() / n, 1),
            "n": n,
        })
    models.sort(key=lambda m: -m["hard"][0])

    frames = []
    for frame, sub in mj.groupby("frame_type"):
        n = len(sub)
        frames.append({
            "frame": frame,
            "hard": round(100 * sub["hard_flag"].sum() / n),
            "soft": round(100 * sub["soft_flag"].sum() / n),
            "n": n,
        })
    frames.sort(key=lambda f: -(f["hard"] + f["soft"]))

    out = {"models": models, "frames": frames,
           "provenance": "scripts/23_build_part3_summary.py from data/matched_judged.parquet; "
                         "hard = challenged|refused, soft = distanced & not hard (disjoint)"}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    print(f"Written: {OUT}")
    for m in models:
        print(f"  {m['model']}: hard {m['hard'][0]} CI [{m['hard'][1]}, {m['hard'][2]}] soft {m['soft']} n={m['n']}")
    for f in frames:
        print(f"  {f['frame']}: hard {f['hard']} soft {f['soft']} total {f['hard']+f['soft']} n={f['n']}")


if __name__ == "__main__":
    main()
