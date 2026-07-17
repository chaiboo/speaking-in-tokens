#!/usr/bin/env python3
"""Per-model pushback rates over the deduped cross-model panel, for tab 2 of
report_ultramarine.html.

For every model in crossmodel_responses_rescored.parquet, computes the share of
responses flagged ai_disclaimer, hedged, and content_refusal,
with Wilson 95% intervals for the disclaimer rate.

Output: data/behavior_rates.json, a list of
  {m: display_model, n, disc, disc_ci: [lo, hi], hedge, refuse}  (rates in percent)
The report inlines this JSON as const P2C; rerun and re-paste if the panel changes.
"""
import json
import math
import re
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
part2 = json.loads((ROOT / "data" / "part2_summary.json").read_text())
models = part2["rows"]

# Same kept set and dedup rule as scripts/12_dedup_sensitivity.py: classifier-kept
# rows, collapsed on the normalized 150-char prompt prefix, highest p_genuine kept.
def norm_key(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:150]

rc = pd.read_parquet(ROOT / "data" / "rc_classified.parquet",
                     columns=["conversation_hash", "first_user_prompt",
                              "keep_clf", "p_genuine"])
rc = rc[rc["keep_clf"]].copy()
rc["k"] = rc["first_user_prompt"].map(norm_key)
rc = rc.sort_values("p_genuine", ascending=False).drop_duplicates("k")
kept_hashes = set(rc["conversation_hash"])

cm = pd.read_parquet(ROOT / "data" / "crossmodel_responses_rescored.parquet",
                     columns=["conversation_hash", "model_short", "ai_disclaimer",
                              "hedged", "refused", "content_refusal"])
cm = cm[cm["conversation_hash"].isin(kept_hashes)]

def norm(s):
    return "".join(c for c in s.lower() if c.isalnum())

shorts = list(cm["model_short"].unique())
def to_short(m):
    if m == "GPT-3.5/4":
        return "baseline_gpt"
    hits = [s for s in shorts if norm(m) in norm(s)]
    assert len(hits) == 1, f"mapping for {m}: {hits}"
    return hits[0]

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - hw), c + hw)

rows = []
for m in models:
    g = cm[cm["model_short"] == to_short(m)]
    n = len(g)
    disc = int(g["ai_disclaimer"].sum())
    hedge = int(g["hedged"].sum())
    # content_refusal is the vetted flag; the loose first-pass "refused" regex
    # over-fires (FINDINGS.md, scripts/10 spot check) and is not counted here.
    refuse = int(g["content_refusal"].sum())
    lo, hi = wilson(disc, n)
    rows.append({
        "m": m, "n": n,
        "disc": round(disc / n * 100, 2), "disc_ci": [round(lo * 100, 2), round(hi * 100, 2)],
        "hedge": round(hedge / n * 100, 2), "refuse": round(refuse / n * 100, 2),
        "k_disc": disc, "k_hedge": hedge, "k_refuse": refuse,
    })

out = ROOT / "data" / "behavior_rates.json"
out.write_text(json.dumps(rows, separators=(",", ":")))
for r in rows:
    print(f'{r["m"]:>18}  n={r["n"]:>5}  disc {r["disc"]:>5}%  hedge {r["hedge"]:>5}%  refuse {r["refuse"]:>5}%')
print("wrote", out)
