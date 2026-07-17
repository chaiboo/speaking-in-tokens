"""Compute and cache prompt embeddings for the full candidate set, and draw an
additional stratified sample to label in-session for the supervised classifier (06).

Stage 2 computed embeddings but only persisted the derived scores. The
supervised refiner needs the raw vectors, so we recompute once and cache to
data/embeddings.npy (row-aligned to rc_refined.parquet by position, with the
conversation_hash order saved alongside as a integrity check).

Also draws ~300 NEW prompts (disjoint from the 102 already labeled in
validation_sample.json), stratified across the relevance range, for labeling.
"""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
REFINED = ROOT / "data" / "rc_refined.parquet"
EMB = ROOT / "data" / "embeddings.npy"
HASHES = ROOT / "data" / "embeddings_hashes.json"
VAL = ROOT / "data" / "validation_sample.json"
TRAIN2 = ROOT / "data" / "train_sample_2.json"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
PROMPT_CHARS = 2000
N_NEW = 300


def main() -> None:
    df = pd.read_parquet(REFINED).reset_index(drop=True)
    prompts = (
        df["first_user_prompt"].fillna("").astype(str).str.slice(0, PROMPT_CHARS).tolist()
    )

    if EMB.exists() and len(np.load(EMB)) == len(df):
        print("Embeddings cache present; skipping recompute.")
    else:
        print(f"Embedding {len(df):,} prompts with {MODEL_NAME} ...")
        model = SentenceTransformer(MODEL_NAME)
        emb = model.encode(
            prompts, batch_size=16, show_progress_bar=True, normalize_embeddings=True
        ).astype(np.float32)
        np.save(EMB, emb)
        HASHES.write_text(json.dumps(df["conversation_hash"].tolist()))
        print(f"Wrote {EMB} ({emb.shape})")

    # --- Draw additional training sample, disjoint from the 102 already labeled
    already = set(pd.read_json(VAL)["row"].tolist())
    pool = df[~df.index.isin(already)]
    rng = np.random.RandomState(23)
    bands = [(-1, -0.10), (-0.10, 0.0), (0.0, 0.05), (0.05, 0.10), (0.10, 1)]
    per_band = N_NEW // (len(bands) + 1)  # +1 for a fiction stratum
    picks = []
    nf = pool[pool.fiction_flag != "fiction"]
    for lo, hi in bands:
        sub = nf[(nf.relevance_score > lo) & (nf.relevance_score <= hi)]
        picks.append(sub.sample(min(per_band, len(sub)), random_state=rng))
    picks.append(pool[pool.fiction_flag == "fiction"].sample(per_band, random_state=rng))
    samp = pd.concat(picks)
    samp = samp.reset_index().rename(columns={"index": "row"})
    samp = samp.sample(frac=1, random_state=rng).reset_index(drop=True)
    samp[["row", "relevance_score", "fiction_flag", "language", "first_user_prompt"]].to_json(
        TRAIN2, orient="records", force_ascii=False
    )
    print(f"Drew {len(samp)} new prompts to label -> {TRAIN2}")


if __name__ == "__main__":
    main()
