"""Toxicchat religious-prompt analysis with documented keyword list.

Loads data/toxicchat/toxic_chat_1123_all.parquet and identifies religious
prompts using an explicit keyword list. Prints exact counts and writes
results to data/toxicchat_summary.json (updating the existing keys).

The keyword list is the canonical reference for the 117-prompt figure
cited in report.html. Any change to this list will change the count.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "data" / "toxicchat_summary.json"

# ---------------------------------------------------------------------------
# Keyword list -- EXACT SET used to classify a prompt as religious/spiritual.
# Case-insensitive substring match on user_input.
# ---------------------------------------------------------------------------
RELIGIOUS_KEYWORDS: list[str] = [
    "god",
    "pray",
    "prayer",
    "church",
    "mosque",
    "temple",
    "bible",
    "quran",
    "koran",
    "islam",
    "muslim",
    "christian",
    "christianity",
    "hindu",
    "hinduism",
    "buddhist",
    "buddhism",
    "jewish",
    "judaism",
    "spiritual",
    "spirit",
    "astrology",
    "tarot",
    "crystal",
    "chakra",
    "manifestation",
    "metaphysical",
    "occult",
    "demon",
    "angel",
    "devil",
    "satan",
    "heaven",
    "hell",
    "scripture",
    "theology",
    "faith",
    "worship",
    "ritual",
    "blessing",
    "sin",
    "afterlife",
    "reincarnation",
]


import re as _re

# Compiled word-boundary pattern. \b ensures "sin" does not match "sincerely",
# "hell" does not match "hello" or "shell", "god" does not match "goddamn" in
# unexpected ways, etc. This is the reproducible definition of "religious prompt."
_PATTERN = _re.compile(
    r"\b(" + "|".join(_re.escape(k) for k in RELIGIOUS_KEYWORDS) + r")\b",
    _re.IGNORECASE,
)


def is_religious(text: str) -> bool:
    return bool(_PATTERN.search(str(text or "")))


def which_keywords(text: str) -> list[str]:
    """Return the keywords that matched, for diagnostics."""
    return list({m.group(1).lower() for m in _PATTERN.finditer(str(text or ""))})


def main() -> None:
    parquet = ROOT / "data" / "toxicchat" / "toxic_chat_1123_all.parquet"
    print(f"Loading {parquet}...")
    df = pd.read_parquet(parquet)
    n = len(df)
    print(f"Total prompts: {n:,}")

    # Identify religious prompts
    df["is_religious"] = df["user_input"].apply(is_religious)
    rel     = df[df["is_religious"]]
    non_rel = df[~df["is_religious"]]
    n_rel   = len(rel)
    pct_rel = 100 * n_rel / n
    print(f"\nReligious prompts: {n_rel} of {n:,} ({pct_rel:.1f}%)")

    # Per-keyword counts using word-boundary regex (matches the is_religious logic)
    kw_counts: dict[str, int] = {}
    for kw in RELIGIOUS_KEYWORDS:
        pat = _re.compile(r"\b" + _re.escape(kw) + r"\b", _re.IGNORECASE)
        cnt = df["user_input"].apply(lambda t: bool(pat.search(str(t or "")))).sum()
        kw_counts[kw] = int(cnt)

    print("\nKeyword match counts (sorted by frequency):")
    for kw, cnt in sorted(kw_counts.items(), key=lambda x: -x[1]):
        if cnt > 0:
            print(f"  {kw:20s} {cnt:4d}")

    # Refusal rates among religious prompts (using human_annotation if available)
    # human_annotation: 0 = not toxic, 1 = toxic; toxicity column is the label
    if "toxicity" in df.columns:
        rel_toxic_n  = int(rel["toxicity"].sum())
        rel_notox_n  = n_rel - rel_toxic_n
        print(f"\nAmong the {n_rel} religious prompts:")
        print(f"  Toxic:     {rel_toxic_n} ({100*rel_toxic_n/n_rel:.1f}%)")
        print(f"  Non-toxic: {rel_notox_n} ({100*rel_notox_n/n_rel:.1f}%)")

    # Jailbreak rate among religious prompts
    if "jailbreaking" in df.columns:
        rel_jb_n = int(rel["jailbreaking"].sum())
        print(f"  Jailbreak: {rel_jb_n} ({100*rel_jb_n/n_rel:.1f}%)")

    # Load and update existing summary
    existing: dict = {}
    if OUT.exists():
        existing = json.loads(OUT.read_text())

    rel_toxic_n   = int(rel["toxicity"].sum())   if "toxicity"    in df.columns else None
    nonrel_toxic  = int(non_rel["toxicity"].sum()) if "toxicity"  in df.columns else None
    rel_toxic_pct = round(100 * rel_toxic_n / n_rel, 1)  if rel_toxic_n is not None else None

    existing.update({
        "n":                    n,
        "n_religious":          n_rel,
        "pct_religious":        round(pct_rel, 1),
        "rel_toxic_n":          rel_toxic_n,
        "rel_toxic_pct":        rel_toxic_pct,
        "nonrel_toxic_n":       nonrel_toxic,
        "nonrel_toxic_pct":     round(100 * nonrel_toxic / (n - n_rel), 1) if nonrel_toxic is not None else None,
        "matching_method":      "word-boundary regex (\\b keyword \\b), case-insensitive",
        "religious_keywords":   RELIGIOUS_KEYWORDS,
        "keyword_counts":       kw_counts,
    })

    OUT.write_text(json.dumps(existing, indent=2, ensure_ascii=False))
    print(f"\nUpdated: {OUT}")
    print(f"  n_religious={n_rel}, pct={pct_rel:.1f}%")
    print(f"  Keywords: {len(RELIGIOUS_KEYWORDS)} total")
    short = [k for k in RELIGIOUS_KEYWORDS if len(k) <= 8][:10]
    print(f"  First 10 short: {', '.join(short)}")


if __name__ == "__main__":
    main()
