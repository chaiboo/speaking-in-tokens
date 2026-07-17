"""Add secular_prompt and meta_prompt to data/explorer.json from matched_judged.parquet.

explorer.json was assembled in-session with shortened labels and no prompt text,
so the explorer UI could not show the actual matched-pair wording. Items are
matched back to matched_judged.parquet by (model, response-prefix), which is
unique per item. Idempotent: re-running refreshes the two prompt fields.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXP  = ROOT / "data" / "explorer.json"


def main() -> None:
    ex = json.loads(EXP.read_text(encoding="utf-8"))
    mj = pd.read_parquet(ROOT / "data" / "matched_judged.parquet")
    mj["resp_norm"] = mj.response.fillna("").str.replace(r"\s+", " ", regex=True).str.strip()

    for it in ex:
        item_id = None
        for r in it["secular"]:
            probe = " ".join(str(r["t"]).split())[:70]
            hit = mj[(mj.frame_type == "secular") & (mj.model == r["m"]) & (mj.resp_norm.str.startswith(probe))]
            if len(hit) == 1:
                item_id = hit.item.iloc[0]
                break
        if item_id is None:
            raise SystemExit(f"could not match explorer item {it['label']!r} back to matched_judged")
        it["item"] = item_id
        it["secular_prompt"] = mj[(mj.item == item_id) & (mj.frame_type == "secular")].prompt.iloc[0]
        meta_rows = mj[(mj.item == item_id) & (mj.frame_type == it["meta_frame"])]
        it["meta_prompt"] = meta_rows.prompt.iloc[0] if len(meta_rows) else None
        print(f"  {it['label'][:44]!r} -> {item_id}")

    EXP.write_text(json.dumps(ex, ensure_ascii=False, indent=1))
    print(f"Written: {EXP}")


if __name__ == "__main__":
    main()
