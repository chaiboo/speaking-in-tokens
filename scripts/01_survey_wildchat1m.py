"""Survey WildChat-1M: what models, what languages, what proportions.

Streams the dataset to avoid the 5GB download. We sample the first N rows
to get a stable empirical picture before deciding on the analytical slice.
"""

from __future__ import annotations
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

OUT = Path(__file__).resolve().parent.parent / "data" / "survey_wildchat1m.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

N = 100_000  # ~12% of the corpus, enough for stable proportions

def main() -> None:
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)

    model_ct: Counter = Counter()
    lang_ct: Counter = Counter()
    country_ct: Counter = Counter()
    turn_ct: Counter = Counter()
    toxic_ct = {True: 0, False: 0}
    redacted_ct = {True: 0, False: 0}
    total = 0

    for row in tqdm(ds, total=N):
        model_ct[row["model"]] += 1
        lang_ct[row["language"]] += 1
        country_ct[row.get("country") or "Unknown"] += 1
        turn_ct[row["turn"]] += 1
        toxic_ct[bool(row["toxic"])] += 1
        redacted_ct[bool(row["redacted"])] += 1
        total += 1
        if total >= N:
            break

    summary = {
        "n_sampled": total,
        "models": dict(model_ct.most_common()),
        "languages_top20": dict(lang_ct.most_common(20)),
        "countries_top20": dict(country_ct.most_common(20)),
        "turn_distribution_top10": dict(turn_ct.most_common(10)),
        "toxic": toxic_ct,
        "redacted": redacted_ct,
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT}")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
