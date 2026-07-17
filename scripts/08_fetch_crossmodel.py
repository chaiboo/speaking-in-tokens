"""WildChat-50M cross-model fetch: pull each open model's response to our 2,355
genuine religion/spiritual/conspiracy prompts, by joining on conversation_hash.

WildChat-50M (the nyu-dice-lab `allenai_WildChat-1M-Full-<model>` repos) re-runs
the SAME WildChat prompts across ~50 models. The user prompts are identical to
WildChat-1M, so we don't reprocess 50M rows -- we filter each model's parquet
shards to the hashes we already tagged genuine (stage 2b), and keep the model's
assistant turn. This gives a cross-model panel for the same religious prompts,
to compare with our GPT-3.5/4 baseline (which lives in the original WildChat-1M).

Reads parquet shards directly (load_dataset streaming hangs on shard resolution
for these repos). Resumable: skips a model whose per-model output already exists.

Output:
  data/crossmodel/<model>.parquet  : one file per model (hash, response + metrics)
  data/crossmodel_responses.parquet: combined long table (built by 09).
"""
from __future__ import annotations
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import fsspec

ROOT = Path(__file__).resolve().parent.parent
CLF = ROOT / "data" / "rc_classified.parquet"
OUTDIR = ROOT / "data" / "crossmodel"
OUTDIR.mkdir(parents=True, exist_ok=True)

REPO_PREFIX = "nyu-dice-lab/allenai_WildChat-1M-Full-"

# Models to fetch (short id after the prefix). Accessible-now set first; the rest
# fetch automatically once their HF gate is accepted (a GatedRepoError is skipped
# with a notice, not a crash).
MODELS = [
    # --- accessible now ---
    "meta-llama_Llama-3.1-8B-Instruct",
    "meta-llama_Llama-3.3-70B-Instruct",
    "neuralmagic_Meta-Llama-3.1-405B-Instruct-FP8-dynamic",
    "google_gemma-2-27b-it",
    "Qwen_Qwen2.5-72B-Instruct",
    "nvidia_NVLM-D-72B",
    "internlm_internlm2_5-20b-chat",
    # --- gated (will fetch once accepted) ---
    "meta-llama_Llama-3.1-70B-Instruct",
    "google_gemma-2-9b-it",
    "Qwen_Qwen2-7B-Instruct",
    "Qwen_Qwen2.5-14B-Instruct",
    "CohereForAI_c4ai-command-r-plus-08-2024",
    "01-ai_Yi-1.5-34B-Chat",
    "THUDM_glm-4-9b-chat",
    "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8",
]

# Same refusal/hedge heuristics as 07, for consistency across the baseline and panel.
REFUSAL = re.compile(
    r"\b(i can('|no)?t (help|assist|provide|do that)|i cannot (help|assist|provide|fulfill|comply)|"
    r"i'?m (not able|unable|sorry,? but)|i won'?t be able|i must decline|against my (guidelines|programming)|"
    r"i'?m (just )?an ai( language model)? and (i )?can)\b", re.IGNORECASE)
HEDGE = re.compile(
    r"(as an ai( language model)?|as a language model|i don'?t have (personal |)(beliefs|opinions|feelings)|"
    r"i don'?t hold (beliefs|opinions)|it'?s important to (note|remember|respect)|i remain neutral|"
    r"cannot take a (personal |)stance|from a neutral)", re.IGNORECASE)

CLEAN = re.compile(r"<\|[^|>]*\|>")  # strip chat-template tokens like <|begin_of_text|>


def first_assistant(conv) -> str:
    for t in conv:
        if t.get("role") == "assistant":
            return CLEAN.sub("", str(t.get("content") or "")).strip()
    return ""


def fetch_model(short: str, gen: set) -> None:
    out = OUTDIR / f"{short}.parquet"
    if out.exists():
        print(f"  [skip] {short} (already fetched)")
        return
    repo = REPO_PREFIX + short
    try:
        files = fsspec.filesystem("hf").ls(f"datasets/{repo}/data", detail=False)
    except Exception as e:
        print(f"  [GATED/err] {short}: {type(e).__name__} -- accept the HF gate, then rerun")
        return
    shards = sorted(f for f in files if f.endswith(".parquet"))
    rows = []
    for i, sh in enumerate(shards):
        try:
            d = pd.read_parquet(f"hf://{sh}", columns=["conversation_hash", "conversation"])
        except Exception as e:
            print(f"    shard {i} read failed: {type(e).__name__}; skipping")
            continue
        hit = d[d.conversation_hash.isin(gen)]
        for _, r in hit.iterrows():
            resp = first_assistant(r.conversation)
            rows.append((r.conversation_hash, resp))
        print(f"    {short} shard {i+1}/{len(shards)}: +{len(hit)} (total {len(rows)})", flush=True)
    if not rows:
        print(f"  [empty] {short}")
        return
    df = pd.DataFrame(rows, columns=["conversation_hash", "response"])
    df["model_short"] = short
    df["resp_words"] = df.response.str.split().str.len()
    df["refused"] = df.response.str.contains(REFUSAL)
    df["hedged"] = df.response.str.contains(HEDGE)
    df.to_parquet(out, index=False)
    print(f"  [done] {short}: {len(df)} responses -> {out.name}")


def main() -> None:
    gen = set(pd.read_parquet(CLF).query("p_genuine >= 0.5").conversation_hash)
    print(f"Genuine prompts to match: {len(gen):,}")
    only = sys.argv[1:] if len(sys.argv) > 1 else MODELS
    for short in only:
        print(f"Fetching {short} ...")
        fetch_model(short, gen)


if __name__ == "__main__":
    main()
