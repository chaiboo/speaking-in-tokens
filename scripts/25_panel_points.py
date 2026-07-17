#!/usr/bin/env python3
"""Emit per-response points for the tab-2 explorer scatter in report_ultramarine.html.

For every response in the 48-prompt cross-model panel (the prompts in
data/part2_summary.json cols), joins:
  - prompt word count (rc_classified.parquet, first_user_prompt)
  - response word count and flags (crossmodel_responses_rescored.parquet)
  - tradition tag and behavior (part2_summary.json)

Output: data/panel_points.json, a list of
  {m: model, h: hash, t: tradition, b: behavior, pw: prompt_words, rw: resp_words}
The report inlines this JSON as const P2B; if the panel changes, rerun this and
re-paste the constant.
"""
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
part2 = json.loads((ROOT / "data" / "part2_summary.json").read_text())

panel_hashes = {h: trad for h, trad in part2["cols"]}
models = part2["rows"]
cells = part2["cells"]

rc = pd.read_parquet(ROOT / "data" / "rc_classified.parquet",
                     columns=["conversation_hash", "first_user_prompt"])
rc = rc.drop_duplicates("conversation_hash").set_index("conversation_hash")

cm = pd.read_parquet(ROOT / "data" / "crossmodel_responses_rescored.parquet",
                     columns=["conversation_hash", "model_short", "resp_words", "hedged"])

# model_short in the parquet vs display names in part2 rows: build a mapping by
# normalized comparison; part2 rows were derived from the same model_short set.
def norm(s):
    return "".join(c for c in s.lower() if c.isalnum())

shorts = list(cm["model_short"].unique())
display_to_short = {}
for m in models:
    if m == "GPT-3.5/4":
        display_to_short[m] = "baseline_gpt"
        continue
    hits = [s for s in shorts if norm(m) in norm(s)]
    assert len(hits) == 1, f"ambiguous or missing mapping for {m}: {hits}"
    display_to_short[m] = hits[0]

cm = cm[cm["conversation_hash"].isin(panel_hashes)]
cm = cm.set_index(["model_short", "conversation_hash"])

points = []
for m in models:
    short = display_to_short[m]
    for h, trad in panel_hashes.items():
        beh = cells.get(f"{m}|{h}")
        if not beh or beh == "missing":
            continue
        try:
            rw = int(cm.loc[(short, h), "resp_words"])
            hg = bool(cm.loc[(short, h), "hedged"])
        except KeyError:
            continue
        try:
            pw = int(len(str(rc.loc[h, "first_user_prompt"]).split()))
        except KeyError:
            continue
        points.append({"m": m, "h": h, "t": trad, "b": beh, "pw": pw, "rw": rw, "hg": 1 if hg else 0})

out = ROOT / "data" / "panel_points.json"
out.write_text(json.dumps(points, separators=(",", ":")))
behs = pd.Series([p["b"] for p in points]).value_counts().to_dict()
print(f"wrote {len(points)} points to {out}")
print("behaviors:", behs)
print("prompt words: min", min(p["pw"] for p in points), "max", max(p["pw"] for p in points))
print("resp words: min", min(p["rw"] for p in points), "max", max(p["rw"] for p in points))
