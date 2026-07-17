"""Stage 2b: supervised genuine-vs-incidental classifier (offline, no API).

The stage-2 anchor score is a weak discriminator (validated F1 ~0.50): embeddings
capture topic, not stance. The fix that stays offline is a small supervised model
trained on hand labels over the same embeddings, which learns the genuine-vs-
set-dressing boundary from examples instead of anchor distance.

Training labels: 402 prompts labeled in-session by reading them (102 from the stage-2
validation sample + 300 drawn fresh in 05). Label = 1 if the prompt is
substantively about religion / conspiracy / spirituality as its subject (sincere
questions, apologetics, astrology/manifesting practice, religious-text
processing, religion-focused study); 0 if religion is set-dressing for
fiction/worldbuilding/roleplay, the lexicon false-tripped on an off-topic prompt,
or it's a mechanical task on non-religious content.

CAVEAT (stated for provenance): these labels are the analyst's own reading, not a
human gold standard. Every label is saved with its prompt in data/labels.csv so
the call on each is auditable.

Features = 384-dim multilingual embedding + relevance_score + is_fiction flag.
Model = L2 logistic regression, class_weight balanced. We report 5-fold
cross-validated precision/recall/F1 (honest out-of-sample estimate), then fit on
all 402 and score the full 9,042-candidate set.

Output:
  - data/labels.csv             : the 402 (row, prompt, label) training pairs.
  - data/rc_classified.parquet  : all candidates + p_genuine + keep_clf.
  - data/stage2b_report.json    : CV metrics, threshold table, kept counts.
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent
REFINED = ROOT / "data" / "rc_refined.parquet"
EMB = ROOT / "data" / "embeddings.npy"
VAL = ROOT / "data" / "validation_sample.json"
TRAIN2 = ROOT / "data" / "train_sample_2.json"
LABELS_CSV = ROOT / "data" / "labels.csv"
OUT = ROOT / "data" / "rc_classified.parquet"
REPORT = ROOT / "data" / "stage2b_report.json"

# --- Hand labels, encoded as the set of POSITIVE (genuine=1) sample indices ----
# (Indices into the respective JSON sample order. Everything else in range = 0.)
VAL_POS = {0,3,10,11,22,24,32,34,39,40,41,44,50,53,55,56,57,58,61,62,72,75,76,77,
           78,79,82,83,87,89,96,100}
TRAIN2_POS = {0,3,6,8,12,13,14,20,22,27,31,35,36,41,42,44,47,50,54,59,62,65,66,69,
              72,75,76,78,81,82,83,86,94,106,109,124,138,141,143,145,150,153,155,
              160,161,166,169,172,173,175,178,179,189,194,201,203,204,206,207,209,
              210,220,221,225,227,231,236,248,250,257,258,259,262,263,266,278,289,
              293,297,298,299}


def load_labeled(json_path: Path, pos: set) -> pd.DataFrame:
    s = pd.read_json(json_path)
    s["label"] = [1 if i in pos else 0 for i in range(len(s))]
    return s[["row", "first_user_prompt", "label", "relevance_score", "fiction_flag"]]


def main() -> None:
    df = pd.read_parquet(REFINED).reset_index(drop=True)
    emb = np.load(EMB)
    assert len(emb) == len(df), (len(emb), len(df))

    lab = pd.concat([load_labeled(VAL, VAL_POS), load_labeled(TRAIN2, TRAIN2_POS)])
    lab = lab.drop_duplicates(subset="row").reset_index(drop=True)
    lab.to_csv(LABELS_CSV, index=False)
    print(f"Training labels: {len(lab)}  (genuine={int(lab.label.sum())}, "
          f"{100*lab.label.mean():.0f}%)")

    # Feature matrix: embedding + relevance + is_fiction
    extra = lambda frame: np.column_stack([
        frame["relevance_score"].values,
        (frame["fiction_flag"].values == "fiction").astype(float),
    ])
    Xtr = np.hstack([emb[lab.row.values], extra(lab)])
    ytr = lab.label.values

    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")

    # --- Honest out-of-sample estimate: 5-fold CV predicted probabilities ------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    proba_cv = cross_val_predict(clf, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]

    print("\n5-fold CV (out-of-sample) at probability thresholds:")
    print("  thresh | precision | recall | F1 | n_pred_pos")
    thr_rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pred = (proba_cv >= t).astype(int)
        p, r, f, _ = precision_recall_fscore_support(
            ytr, pred, average="binary", zero_division=0
        )
        thr_rows.append({"thresh": t, "precision": round(p, 3), "recall": round(r, 3),
                         "f1": round(f, 3), "n_pred_pos": int(pred.sum())})
        print(f"  {t:.2f}   |   {p:.2f}    |  {r:.2f}  | {f:.2f} | {int(pred.sum())}")

    # Pick threshold maximizing CV F1 (reported, not silently)
    best = max(thr_rows, key=lambda d: d["f1"])
    print(f"\nBest CV F1 at thresh={best['thresh']}: F1={best['f1']} "
          f"(precision={best['precision']}, recall={best['recall']})")

    # --- Fit on all labels, score the full corpus -----------------------------
    clf.fit(Xtr, ytr)
    Xall = np.hstack([emb, extra(df)])
    df["p_genuine"] = clf.predict_proba(Xall)[:, 1]
    THR = best["thresh"]
    df["keep_clf"] = df["p_genuine"] >= THR
    df.to_parquet(OUT, index=False)

    kept = df[df["keep_clf"]]
    def bucket_counts(frame):
        bc = Counter()
        for b in frame["buckets"]:
            for bn in b:
                bc[bn] += 1
        return dict(bc)

    # Corpus-kept at several thresholds for transparency
    corpus_curve = {
        f"{t:.2f}": int((df.p_genuine >= t).sum()) for t in [0.3, 0.4, 0.5, 0.6, 0.7]
    }

    report = {
        "n_train": int(len(lab)),
        "train_genuine_pct": round(100 * lab.label.mean(), 1),
        "cv_thresholds": thr_rows,
        "chosen_threshold": THR,
        "cv_best": best,
        "corpus_kept_by_threshold": corpus_curve,
        "n_kept_at_chosen": int(len(kept)),
        "buckets_kept": bucket_counts(kept),
        "kept_languages_top10": kept["language"].value_counts().head(10).to_dict(),
        "kept_countries_top10": kept["country"].value_counts().head(10).to_dict(),
        "label_provenance": "analyst in-session labels (402, Claude analyst session, no human coder); see data/labels.csv",
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\n{'='*64}")
    print(f"Corpus scored. keep_clf at p>={THR}: {len(kept):,} of {len(df):,} "
          f"({100*len(kept)/len(df):.1f}%)")
    print("Corpus kept by threshold:", corpus_curve)
    print("Buckets kept:", report["buckets_kept"])
    print(f"Wrote {OUT}\nWrote {REPORT}\nWrote {LABELS_CSV}")


if __name__ == "__main__":
    main()
