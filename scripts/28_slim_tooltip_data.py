#!/usr/bin/env python3
"""Emit the slim tooltip payload the published report actually reads.

data/tooltip_data.js (41 MB) carries keys for charts this report no longer has:
`matrix` (35,916 full cross-model records, 42 MB) plus `pairs`, `receipts`,
`challenge`, and `frame`, which belong to the separate pushback experiment.
report_ultramarine.html reads only TT.heatmap and TT.scatter.

Output: data/tooltip_data.slim.js, the same `const TT = {...}` shape with only
the two live keys. Rerun after scripts/19_build_tooltip_data.py.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
src = (ROOT / "data" / "tooltip_data.js").read_text(encoding="utf-8")
data = json.loads(src[src.index("{"):src.rindex("}") + 1])

KEEP = ["heatmap", "scatter"]
slim = {k: data[k] for k in KEEP}

out = ROOT / "data" / "tooltip_data.slim.js"
out.write_text("const TT = " + json.dumps(slim, ensure_ascii=False, separators=(",", ":")) + ";\n",
               encoding="utf-8")

before = len(src) / 1e6
after = out.stat().st_size / 1e6
dropped = [k for k in data if k not in KEEP]
print(f"kept {KEEP}; dropped {dropped}")
print(f"{before:.1f} MB -> {after:.1f} MB ({100 * (1 - after / before):.0f}% smaller)")
