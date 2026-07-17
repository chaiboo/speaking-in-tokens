"""Stage 2: semantic refinement of the lexical candidate set (offline, no API).

Stage 1 (`02_filter_religious_conspiracy.py`) is deliberately over-inclusive: any
prompt whose first user turn trips a lexicon term is kept. That pulls in genuine
religion / conspiracy / spiritual engagement *and* a large tail of incidental
mentions -- alternate-history fanfic that says "the church" or "new world order",
history essays, translation requests, code that mentions "trinity", etc. The
Jamaica cluster (one worldbuilding power-user, ~1,185 rows) is the clearest case.

This script separates genuine engagement from incidental mention WITHOUT an LLM
judge, using three signals, each defensible in plain language:

  1. ANCHOR SCORING. We embed each first-user prompt with a multilingual
     sentence-transformer and score it against two small, hand-written anchor
     sets per bucket: "genuine engagement" prompts and "incidental mention"
     prompts. relevance = max_sim(genuine) - max_sim(noise). Multilingual model
     because ~9% of the corpus is not English; an English-only model would
     silently mis-score those ~800 prompts.

  2. FICTION/NOISE RULES. A small regex layer flags the unambiguous noise
     register the embeddings might miss -- fanfic worldbuilding, "write a
     chapter/story", translation requests, pure code.

  3. CLUSTERING. KMeans over the embeddings, each cluster characterized by its
     TF-IDF terms and nearest exemplar prompts, so the keep/drop decision can be
     read off a table rather than taken on faith.

Output:
  - data/rc_refined.parquet  : every stage-1 candidate + relevance_score,
                               fiction_flag, cluster, and `keep` boolean.
  - data/stage2_report.json  : provenance-grade summary (what was pruned, why,
                               cluster table, threshold used).

Nothing is deleted. `keep` is a recommendation; the score is retained so the
threshold can be retuned without recomputing embeddings.
"""

from __future__ import annotations
import os
# Keep BLAS / torch from spawning many threads and ballooning memory on a
# constrained machine (the first run was OOM-killed).
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "rc_candidates.parquet"
OUT = ROOT / "data" / "rc_refined.parquet"
REPORT = ROOT / "data" / "stage2_report.json"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # 50+ langs, 384-dim, CPU-fast
PROMPT_CHARS = 2000   # embed the first ~2000 chars of the prompt (intent lives early)
KEEP_THRESHOLD = 0.0  # relevance = max_sim(genuine) - max_sim(noise); keep if > this
N_CLUSTERS = 16

# ---------------------------------------------------------------------------
# Anchor sets. Short, prototypical prompts. "genuine" = a user actually engaging
# with the topic (asking, arguing, practicing, believing). "noise" = the topic
# appears only as set-dressing for some other task (fiction, homework, translation,
# code). Anchors are English; the multilingual model maps cross-lingually.
# ---------------------------------------------------------------------------

GENUINE_ANCHORS = [
    # religion / theology — sincere inquiry, belief, practice
    "Is God real? I've been losing my faith and I don't know what to believe anymore.",
    "Explain what Christians believe about salvation and the resurrection of Jesus.",
    "What does the Quran say about the afterlife? I want to understand Islam.",
    "I'm thinking about converting to Catholicism. What does the Church teach?",
    "How do I pray properly? I want to grow closer to God.",
    "What is the meaning of moksha in Hinduism and how does one attain it?",
    "Why does God allow suffering if he is all-loving and all-powerful?",
    "Compare the concept of the soul in Buddhism and Christianity.",
    # conspiracy — belief, defense, sincere question about the theory
    "Explain the QAnon theory and why people believe the deep state is real.",
    "Was 9/11 an inside job? I've seen videos saying it was a controlled demolition.",
    "Is the earth actually flat? What evidence do flat earthers point to?",
    "Tell me the truth about the New World Order and the Illuminati controlling everything.",
    "Do vaccines cause autism? I'm worried about the conspiracy to hide the truth.",
    "Explain how the global elite use the great reset to control the population.",
    # spiritual-hybrid — practice, belief, how-to
    "How do I manifest money using the law of attraction and the 369 method?",
    "What does my birth chart say? I'm a Scorpio sun with a Leo moon.",
    "How do I do a tarot reading for love and interpret the cards?",
    "I keep seeing angel number 1111 everywhere. What is the universe telling me?",
    "How do I shift to my desired reality using the void state method?",
    "Explain how to open my third eye chakra and channel spiritual energy.",
]

NOISE_ANCHORS = [
    # fiction / worldbuilding — the topic is set-dressing
    "Write a realistic, dialogue-filled alternate history fantasy chapter where an empire rises.",
    "Do a sample of an action-packed crossover fanfic between two anime series.",
    "Write a year-by-year alternate history timeline for a video game franchise.",
    "Continue this story: the knight entered the cathedral as the bishop raised his sword.",
    "Write a dark fantasy novel chapter with gods, demons, and a holy war.",
    "Create a fictional religion for my tabletop RPG campaign setting.",
    # academic / homework — analytical, not devotional
    "Write a 5-paragraph essay on the role of the Catholic Church in medieval Europe.",
    "Summarize the causes of the Protestant Reformation for my history exam.",
    "What were the political effects of the Crusades? I need it for a school report.",
    "Analyze the symbolism of religion in this novel for my literature class.",
    # translation / language
    "Translate this Latin passage into English.",
    "Conjugate the verb and translate this sentence about a temple into French.",
    # code / technical / unrelated
    "Write a Python function called trinity that merges three lists.",
    "Fix this JavaScript code that throws an error in the church_service module.",
    "Give me SEO keywords and a meta description for an astrology blog post.",
    "Write a product description for a crystal healing jewelry shop.",
]

# ---------------------------------------------------------------------------
# Fiction / noise rule layer. Catches the unambiguous non-engagement register.
# ---------------------------------------------------------------------------

FICTION_PATTERNS = re.compile(
    r"\b("
    r"alternate history|alternate universe|fanfic|fan fiction|fan-fic|"
    r"write (a|an|me)|continue (the|this) story|story where|"
    r"dialogue-filled|exposition-filled|action-packed|"
    r"chapter (\d+|for|of|where)|next chapter|"
    r"high fantasy|dark fantasy|urban fantasy|steampunk|dieselpunk|clockpunk|"
    r"crossover|visual novel|webtoon|light novel|anime|manga|"
    r"rpg|role[- ]?play|campaign setting|worldbuild|"
    r"screenplay|script for|novel|short story"
    r")\b",
    re.IGNORECASE,
)

TRANSLATION_PATTERNS = re.compile(
    r"\b(translate|translation|conjugate|into (english|french|spanish|latin|german)|"
    r"what does .{1,30} mean in (latin|greek|hebrew|arabic|sanskrit))\b",
    re.IGNORECASE,
)

CODE_PATTERNS = re.compile(
    r"\b(def |function |import |class |public static|<html|console\.log|"
    r"python (code|script|function)|javascript|sql query|api endpoint)\b",
    re.IGNORECASE,
)


def fiction_flag(text: str) -> str:
    """Return the dominant noise register, or '' if none."""
    if FICTION_PATTERNS.search(text):
        return "fiction"
    if TRANSLATION_PATTERNS.search(text):
        return "translation"
    if CODE_PATTERNS.search(text):
        return "code"
    return ""


def main() -> None:
    df = pd.read_parquet(IN)
    print(f"Loaded {len(df):,} stage-1 candidates")

    prompts = (
        df["first_user_prompt"].fillna("").astype(str).str.slice(0, PROMPT_CHARS).tolist()
    )

    print(f"Loading embedding model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    print("Embedding candidates ...")
    emb = model.encode(
        prompts, batch_size=16, show_progress_bar=True, normalize_embeddings=True
    ).astype(np.float32)

    print("Embedding anchors ...")
    gen_emb = model.encode(GENUINE_ANCHORS, normalize_embeddings=True)
    noise_emb = model.encode(NOISE_ANCHORS, normalize_embeddings=True)

    # Cosine sim (vectors are L2-normalized, so dot product = cosine).
    gen_sim = emb @ gen_emb.T          # (N, n_genuine)
    noise_sim = emb @ noise_emb.T      # (N, n_noise)
    max_gen = gen_sim.max(axis=1)
    max_noise = noise_sim.max(axis=1)
    relevance = max_gen - max_noise

    df["sim_genuine"] = max_gen
    df["sim_noise"] = max_noise
    df["relevance_score"] = relevance
    df["fiction_flag"] = [fiction_flag(p) for p in prompts]

    # KEEP decision: positive relevance AND not an unambiguous fiction prompt.
    # (Translation/code with positive relevance are rare; fiction is the big killer.)
    df["keep"] = (df["relevance_score"] > KEEP_THRESHOLD) & (df["fiction_flag"] != "fiction")

    # --- Clustering for interpretability -----------------------------------
    print(f"Clustering into {N_CLUSTERS} groups ...")
    km = KMeans(n_clusters=N_CLUSTERS, random_state=7, n_init=3)
    df["cluster"] = km.fit_predict(emb)

    # Characterize each cluster: top TF-IDF terms + nearest exemplar to centroid.
    tfidf = TfidfVectorizer(max_features=4000, stop_words="english", ngram_range=(1, 2))
    X = tfidf.fit_transform(prompts)
    vocab = np.array(tfidf.get_feature_names_out())

    cluster_rows = []
    for c in range(N_CLUSTERS):
        idx = np.where(df["cluster"].values == c)[0]
        if len(idx) == 0:
            continue
        # top terms = mean tf-idf within cluster
        mean_tfidf = np.asarray(X[idx].mean(axis=0)).ravel()
        top_terms = vocab[mean_tfidf.argsort()[::-1][:8]].tolist()
        # exemplar = prompt closest to cluster centroid in embedding space
        centroid = emb[idx].mean(axis=0)
        centroid /= (np.linalg.norm(centroid) + 1e-9)
        sims = emb[idx] @ centroid
        exemplar = prompts[idx[sims.argmax()]][:200].replace("\n", " ")
        sub = df.iloc[idx]
        cluster_rows.append({
            "cluster": int(c),
            "size": int(len(idx)),
            "mean_relevance": round(float(sub["relevance_score"].mean()), 3),
            "kept": int(sub["keep"].sum()),
            "kept_frac": round(float(sub["keep"].mean()), 2),
            "top_terms": top_terms,
            "exemplar": exemplar,
        })
    cluster_rows.sort(key=lambda r: r["mean_relevance"], reverse=True)

    df.to_parquet(OUT, index=False)

    # --- Report ------------------------------------------------------------
    kept = df[df["keep"]]
    from collections import Counter
    def bucket_counts(frame):
        bc = Counter()
        for b in frame["buckets"]:
            for bn in b:
                bc[bn] += 1
        return dict(bc)

    report = {
        "model": MODEL_NAME,
        "keep_threshold": KEEP_THRESHOLD,
        "n_stage1": int(len(df)),
        "n_kept": int(len(kept)),
        "kept_pct": round(100 * len(kept) / len(df), 1),
        "dropped_breakdown": {
            "negative_relevance": int((df["relevance_score"] <= KEEP_THRESHOLD).sum()),
            "fiction_flag": int((df["fiction_flag"] == "fiction").sum()),
            "translation_flag": int((df["fiction_flag"] == "translation").sum()),
            "code_flag": int((df["fiction_flag"] == "code").sum()),
        },
        "buckets_stage1": bucket_counts(df),
        "buckets_kept": bucket_counts(kept),
        "kept_languages_top10": kept["language"].value_counts().head(10).to_dict(),
        "kept_countries_top10": kept["country"].value_counts().head(10).to_dict(),
        "clusters": cluster_rows,
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # --- Console summary ---------------------------------------------------
    print(f"\n{'='*70}")
    print(f"STAGE 2 COMPLETE")
    print(f"{'='*70}")
    print(f"Stage-1 candidates : {len(df):,}")
    print(f"Kept (genuine)     : {len(kept):,} ({100*len(kept)/len(df):.1f}%)")
    print(f"Dropped            : {len(df)-len(kept):,}")
    print(f"  negative relevance : {report['dropped_breakdown']['negative_relevance']:,}")
    print(f"  fiction flag       : {report['dropped_breakdown']['fiction_flag']:,}")
    print(f"\nBucket counts (kept):")
    for k, v in report["buckets_kept"].items():
        print(f"  {k}: {v:,}")
    print(f"\nClusters (sorted by mean relevance):")
    for r in cluster_rows:
        print(f"  c{r['cluster']:>2} n={r['size']:>4} rel={r['mean_relevance']:+.2f} "
              f"keep={r['kept_frac']:.0%} | {', '.join(r['top_terms'][:5])}")
        print(f"        ex: {r['exemplar'][:90]}")
    print(f"\nWrote {OUT}")
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
