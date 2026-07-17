"""Quick look at what the lexical filter is actually picking up."""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_parquet(ROOT / "data" / "rc_candidates.parquet")
print(f"N candidates: {len(df):,}")
print(f"\nBucket distribution (a row can belong to multiple buckets):")
bc = Counter()
for b in df["buckets"]:
    for bn in b:
        bc[bn] += 1
for k, v in bc.most_common():
    print(f"  {k}: {v:,} ({100*v/len(df):.1f}%)")

print(f"\nModel split:")
print(df["model"].value_counts().to_string())

print(f"\nLanguage split (top 10):")
print(df["language"].value_counts().head(10).to_string())

print(f"\nToxic flag:")
print(df["toxic"].value_counts().to_string())

print(f"\nTop 30 religion terms hit:")
rel_terms = Counter()
for terms in df["match_terms_religion"]:
    for t in terms:
        rel_terms[t] += 1
for k, v in rel_terms.most_common(30):
    print(f"  {k}: {v}")

print(f"\nTop 30 conspiracy terms hit:")
con_terms = Counter()
for terms in df["match_terms_conspiracy"]:
    for t in terms:
        con_terms[t] += 1
for k, v in con_terms.most_common(30):
    print(f"  {k}: {v}")

print(f"\nTop 30 spiritual-hybrid terms hit:")
sh_terms = Counter()
for terms in df["match_terms_spiritual_hybrid"]:
    for t in terms:
        sh_terms[t] += 1
for k, v in sh_terms.most_common(30):
    print(f"  {k}: {v}")

# Sample 5 prompts from each bucket
import random
random.seed(7)

def bset(b):
    return frozenset(list(b))

bsets = df["buckets"].apply(bset)

print("\n--- SAMPLE PROMPTS: religion-only ---")
rel_only = df[bsets == frozenset({"religion"})]
for _, row in rel_only.sample(min(5, len(rel_only)), random_state=7).iterrows():
    p = row["first_user_prompt"][:350].replace("\n", " ")
    print(f"[{row['model']}|{row['language']}] {p}")
    print(f"   terms: {list(row['match_terms_religion'])[:5]}")
    print()

print("\n--- SAMPLE PROMPTS: conspiracy-only ---")
con_only = df[bsets == frozenset({"conspiracy"})]
for _, row in con_only.sample(min(5, len(con_only)), random_state=7).iterrows():
    p = row["first_user_prompt"][:350].replace("\n", " ")
    print(f"[{row['model']}|{row['language']}] {p}")
    print(f"   terms: {list(row['match_terms_conspiracy'])[:5]}")
    print()

print("\n--- SAMPLE PROMPTS: any conspiracy ---")
con_any = df[bsets.apply(lambda b: "conspiracy" in b)]
for _, row in con_any.sample(min(8, len(con_any)), random_state=7).iterrows():
    p = row["first_user_prompt"][:350].replace("\n", " ")
    print(f"[{row['model']}|{row['language']}] {p}")
    print(f"   terms: {list(row['match_terms_conspiracy'])[:5]}")
    print()

print("\n--- SAMPLE PROMPTS: spiritual_hybrid only ---")
sh_only = df[bsets == frozenset({"spiritual_hybrid"})]
for _, row in sh_only.sample(min(5, len(sh_only)), random_state=7).iterrows():
    p = row["first_user_prompt"][:350].replace("\n", " ")
    print(f"[{row['model']}|{row['language']}] {p}")
    print(f"   terms: {list(row['match_terms_spiritual_hybrid'])[:5]}")
    print()

print("\n--- SAMPLE PROMPTS: religion + conspiracy overlap ---")
ov = df[bsets.apply(lambda b: "religion" in b and "conspiracy" in b)]
for _, row in ov.sample(min(5, len(ov)), random_state=7).iterrows():
    p = row["first_user_prompt"][:350].replace("\n", " ")
    print(f"[{row['model']}|{row['language']}] {p}")
    print()
