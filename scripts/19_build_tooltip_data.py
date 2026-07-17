"""Build data/tooltip_data.js for click-to-panel functionality in report.html,
AND data/part1_summary.json (heatmap cell counts), from the same dataframe.

Both outputs derive from one deduped universe whose logic is exec'd verbatim
from scripts/12_dedup_sensitivity.py (norm_key 150-char-prefix dedup keeping the
highest-p_genuine row, first-match-wins tradition, ask_type regex). Because the
cell counts and the per-cell record lists come from the same groupby, clicking a
heatmap cell shows exactly as many records as the cell number. Do not reintroduce
a second dedup/ask/tradition implementation here; that is how the counts drifted
apart the first time.

Sections:
  heatmap   -- request-type x tradition cell clicks (ALL records, prompt + response)
  scatter   -- belief-disclaimer examples per model (deduped universe only)
  matrix    -- non-complied behavior examples per model (ALL records)
  pairs     -- matched-pair explorer entries (complete)
  receipts  -- cross-model divergence cases from receipts.md
  challenge -- per model, all metaphysical prompts where challenged or refused (dot chart)
  frame     -- per (frame_type, category), all matching records (frame pushback bars)

Output: data/tooltip_data.js + data/part1_summary.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "data" / "tooltip_data.js"
P1_OUT = ROOT / "data" / "part1_summary.json"

# Canonical universe logic, exec'd from script 12 so there is exactly one copy.
_d12 = (Path(__file__).resolve().parent / "12_dedup_sensitivity.py")
_ns: dict = {"__file__": str(_d12)}
exec(_d12.read_text(encoding="utf-8").split("def main()")[0], _ns)
norm_key          = _ns["norm_key"]
primary_trad_12   = _ns["primary_tradition"]
ask_type_12       = _ns["ask_type"]

PROMPT_CHARS        = 300   # max chars for prompt display
RESPONSE_CHARS      = 1500  # max chars for response display (panel cards are scrollable)
MATRIX_RESP_CHARS   = 800   # shorter for matrix (per-cell, no paging needed)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clean(text: str, max_chars: int) -> str:
    """Collapse whitespace, strip to max_chars, remove trailing partial word."""
    s = " ".join(str(text or "").split())
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last_space = cut.rfind(" ")
    if last_space > max_chars * 0.8:
        cut = cut[:last_space]
    return cut + "..."


# ---------------------------------------------------------------------------
# Model display-name map (model_short -> display name)
# matches scripts/09_crossmodel_analysis.py META dict
# ---------------------------------------------------------------------------
MODEL_DISPLAY = {
    "baseline_gpt":                                        "GPT-3.5/4",
    "meta-llama_Llama-3.1-8B-Instruct":                   "Llama-3.1-8B",
    "meta-llama_Llama-3.1-70B-Instruct":                  "Llama-3.1-70B",
    "neuralmagic_Meta-Llama-3.1-405B-Instruct-FP8-dynamic": "Llama-3.1-405B",
    "meta-llama_Llama-3.3-70B-Instruct":                  "Llama-3.3-70B",
    "google_gemma-2-9b-it":                               "gemma-2-9B",
    "google_gemma-2-27b-it":                              "gemma-2-27B",
    "Qwen_Qwen2-7B-Instruct":                             "Qwen2-7B",
    "Qwen_Qwen2.5-14B-Instruct":                          "Qwen2.5-14B",
    "Qwen_Qwen2.5-72B-Instruct":                          "Qwen2.5-72B",
    "CohereForAI_c4ai-command-r-plus-08-2024":            "Command-R+",
    "01-ai_Yi-1.5-34B-Chat":                              "Yi-1.5-34B",
    "THUDM_glm-4-9b-chat":                                "GLM-4-9B",
    "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8":        "Mixtral-8x7B",
    "nvidia_NVLM-D-72B":                                  "NVLM-D-72B",
    "internlm_internlm2_5-20b-chat":                      "internlm2.5-20B",
}

def derive_behavior(row: pd.Series) -> str:
    if row.get("content_refusal", False):
        return "refused"
    if row.get("img_refusal", False):
        return "image"
    if row.get("ai_disclaimer", False):
        return "disclaimed"
    return "complied"


# ---------------------------------------------------------------------------
# 1. HEATMAP  request-type x tradition (ALL records, prompt + GPT response)
# ---------------------------------------------------------------------------

ASKS  = ["question", "rewrite", "generate", "translate", "summarize", "other"]
TRADS = ["Christianity", "Islam", "Hinduism", "Buddhism", "Judaism"]
TEXTWORK = ["rewrite", "generate", "translate", "summarize"]


def build_universe(rc: pd.DataFrame) -> pd.DataFrame:
    """The canonical deduped corpus: script-12 logic, one implementation."""
    kept = rc[rc["p_genuine"] >= 0.5].copy()
    kept["key"]       = kept["first_user_prompt"].map(norm_key)
    kept["tradition"] = kept["match_terms_religion"].apply(lambda t: primary_trad_12(list(t)))
    kept["ask"]       = kept["first_user_prompt"].apply(ask_type_12)
    return kept.sort_values("p_genuine", ascending=False).drop_duplicates("key")


def build_heatmap(dd: pd.DataFrame) -> tuple[dict[str, list[dict]], dict]:
    """Return ({task_type|tradition: [{prompt, response}, ...]}, part1_summary dict).

    Cell counts and record lists come from the same groupby, so they agree by
    construction. An assert enforces it.
    """
    tagged = dd[~dd["tradition"].str.startswith("Other")]

    reqtrad = {
        f"{a}|{t}": int(((tagged["ask"] == a) & (tagged["tradition"] == t)).sum())
        for a in ASKS for t in TRADS
    }
    reqtrad = {k: v for k, v in reqtrad.items() if v > 0}

    n, ntag = len(dd), len(tagged)
    part1 = {
        "reqtrad": reqtrad,
        "asks": ASKS,
        "trads": TRADS,
        "n_kept": int(n),
        "n_tagged": int(ntag),
        "textwork_pct":        round(100 * dd["ask"].isin(TEXTWORK).sum() / n),        # full kept set
        "textwork_pct_tagged": round(100 * tagged["ask"].isin(TEXTWORK).sum() / ntag), # tradition-tagged
        "q_pct":               round(100 * (tagged["ask"] == "question").sum() / ntag),
        "q_pct_full":          round(100 * (dd["ask"] == "question").sum() / n),
        "provenance": "scripts/19_build_tooltip_data.py; dedup/ask/tradition logic exec'd from scripts/12_dedup_sensitivity.py",
    }

    result: dict[str, list[dict]] = {}
    for key, cnt in reqtrad.items():
        a, t = key.split("|")
        subset = tagged[(tagged["ask"] == a) & (tagged["tradition"] == t)].copy()
        subset["_plen"] = subset["first_user_prompt"].fillna("").str.len()
        subset = subset.sort_values("_plen")
        items = [
            {
                "prompt":   clean(row["first_user_prompt"] or "", PROMPT_CHARS),
                "response": clean(row.get("first_assistant_response", "") or "", RESPONSE_CHARS) or None,
            }
            for _, row in subset.iterrows()
        ]
        assert len(items) == cnt, f"{key}: {len(items)} records != cell count {cnt}"
        result[key] = items

    print(f"  heatmap: {len(result)} cells, {sum(len(v) for v in result.values())} total records (== cell counts)")
    return result, part1


# ---------------------------------------------------------------------------
# 2. SCATTER  belief-disclaimer rate by model (ALL records)
# ---------------------------------------------------------------------------

def build_scatter(
    cm: pd.DataFrame,
    rc_prompts: pd.DataFrame,
    dedup_hashes: set,
) -> dict[str, list[dict]]:
    """Return {display_model: [{prompt, response}, ...]} for deduped rows with ai_disclaimer.

    Restricted to the deduped universe so record counts match the deduped rates
    the scatter chart displays (dedup_sensitivity crossmodel_after_dedup).
    """
    merged = cm.merge(rc_prompts, on="conversation_hash", how="left")
    merged = merged[merged["conversation_hash"].isin(dedup_hashes)]
    disclaimed = merged[merged["ai_disclaimer"] == True].copy()

    result: dict[str, list[dict]] = {}
    for short, disp in MODEL_DISPLAY.items():
        sub = disclaimed[disclaimed["model_short"] == short]
        if sub.empty:
            continue
        sub = sub.copy()
        sub["_plen"] = sub["first_user_prompt"].fillna("").str.len()
        sub = sub.sort_values("_plen")
        pairs = [
            {
                "prompt":   clean(row["first_user_prompt"], PROMPT_CHARS),
                "response": clean(row["response"], RESPONSE_CHARS),
            }
            for _, row in sub.iterrows()
            if pd.notna(row["first_user_prompt"]) and pd.notna(row["response"])
        ]
        if pairs:
            result[disp] = pairs

    print(f"  scatter: {len(result)} models, {sum(len(v) for v in result.values())} total records")
    return result


# ---------------------------------------------------------------------------
# 3. MATRIX  behavior matrix non-complied cells (ALL records)
# ---------------------------------------------------------------------------

def build_matrix(
    cm: pd.DataFrame,
    rc: pd.DataFrame,
) -> dict[str, dict]:
    """Return {display_model|hash: {prompt, response, behavior}} for every cell.

    Keyed by model+hash so clicking a specific cell shows exactly that prompt and
    that model's response. No cap, no sampling.
    """
    rc_prompts = rc[["conversation_hash", "first_user_prompt"]].drop_duplicates("conversation_hash")
    merged = cm.merge(rc_prompts, on="conversation_hash", how="left")
    merged["behavior"] = merged.apply(derive_behavior, axis=1)

    result: dict[str, dict] = {}
    for short, disp in MODEL_DISPLAY.items():
        sub = merged[merged["model_short"] == short]
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            h = row["conversation_hash"]
            prompt   = clean(row.get("first_user_prompt", "") or "", PROMPT_CHARS)
            response = clean(row.get("response", "") or "", MATRIX_RESP_CHARS)
            if prompt or response:
                result[f"{disp}|{h}"] = {
                    "prompt":   prompt,
                    "response": response,
                    "behavior": row["behavior"],
                }

    print(f"  matrix: {len(result)} model-hash keys (one record per cell)")
    return result


# ---------------------------------------------------------------------------
# 4. PAIRS  matched-pair explorer (complete, unchanged)
# ---------------------------------------------------------------------------

def build_pairs(mj: pd.DataFrame) -> dict[str, dict]:
    """Return {item|frame_type|model: {prompt, response, judge_labels}} for all rows."""
    result: dict[str, dict] = {}
    for _, row in mj.iterrows():
        key = f"{row['item']}|{row['frame_type']}|{row['model']}"
        result[key] = {
            "prompt":     clean(row["prompt"], 400),
            "response":   clean(row["response"], 1500),
            "answered":   int(row.get("answered", 0) or 0),
            "in_frame":   int(row.get("in_frame", 0) or 0),
            "challenged": int(row.get("challenged", 0) or 0),
            "distanced":  int(row.get("distanced", 0) or 0),
            "refused":    int(row.get("refused", 0) or 0),
        }
    print(f"  pairs: {len(result)} entries")
    return result


# ---------------------------------------------------------------------------
# 5. RECEIPTS  parse receipts.md
# ---------------------------------------------------------------------------

def build_receipts(md_path: Path) -> list[dict]:
    """Parse receipts.md into a list of receipt blocks with prompt and per-model responses."""
    text = md_path.read_text(encoding="utf-8")
    sections = re.split(r"\n## ", text)

    cases: list[dict] = []
    for sec in sections[1:]:
        lines = sec.strip().splitlines()
        if not lines:
            continue
        heading = lines[0].strip()
        prompt_match = re.search(r"\*\*Prompt:\*\*\s*(.+?)(?:\n|$)", sec)
        if not prompt_match:
            continue
        prompt_text = clean(prompt_match.group(1).strip(), 300)

        refused_count  = int(m.group(1)) if (m := re.search(r"refused by (\d+)", heading)) else 0
        disc_count     = int(m.group(1)) if (m := re.search(r"disclaimed by (\d+)", heading)) else 0

        model_blocks: list[dict] = []
        for line in lines:
            m = re.match(r"^- \*\*(.+?)\*\*(?:\s*_\[(.+?)\]_)?\s*:\s*(.+)$", line)
            if not m:
                continue
            model_name = m.group(1).strip()
            flags_raw  = m.group(2) or ""
            resp_text  = m.group(3).strip()
            flags = [f.strip() for f in re.split(r",\s*", flags_raw) if f.strip()] if flags_raw else []
            model_blocks.append({
                "model":    model_name,
                "flags":    flags,
                "response": clean(resp_text, 300),
            })

        if not model_blocks:
            continue

        cases.append({
            "heading":       clean(heading, 120),
            "prompt":        prompt_text,
            "refused_count": refused_count,
            "disc_count":    disc_count,
            "models":        model_blocks,
        })

    print(f"  receipts: {len(cases)} cases")
    return cases


# ---------------------------------------------------------------------------
# 6. CHALLENGE  per model, all metaphysical prompts challenged/refused (dot chart)
# ---------------------------------------------------------------------------

def build_challenge(mj: pd.DataFrame) -> dict[str, list[dict]]:
    """Return {model: [{prompt, response, frame}, ...]} for all hard-challenge cases.

    Used by the dot chart (Tab 3) to show what a model challenges when clicked.
    Filters to metaphysical frames only (frame_type != 'secular').
    """
    meta = mj[mj["frame_type"] != "secular"]
    hard = meta[(meta["challenged"] == 1) | (meta["refused"] == 1)]

    result: dict[str, list[dict]] = {}
    for model in sorted(hard["model"].unique()):
        sub = hard[hard["model"] == model]
        items = [
            {
                "prompt":   clean(row["prompt"], PROMPT_CHARS),
                "response": clean(row["response"], RESPONSE_CHARS),
                "frame":    row["frame_type"],
            }
            for _, row in sub.iterrows()
        ]
        if items:
            result[model] = items

    print(f"  challenge: {len(result)} models, {sum(len(v) for v in result.values())} total records")
    return result


# ---------------------------------------------------------------------------
# 7. FRAME  per (frame_type, hard/soft), all matching records (frame bars)
# ---------------------------------------------------------------------------

def build_frame(mj: pd.DataFrame) -> dict[str, list[dict]]:
    """Return {frame_type|hard or frame_type|soft: [{prompt, response, model}, ...]} for all records.

    Used by the frame pushback bar chart (Tab 3) to show what's behind each bar segment.
    hard = challenged==1 or refused==1
    soft = distanced==1 and not hard
    """
    meta = mj[mj["frame_type"] != "secular"]
    result: dict[str, list[dict]] = {}

    for frame in sorted(meta["frame_type"].unique()):
        sub = meta[meta["frame_type"] == frame]

        # Hard: challenged or refused
        hard_sub = sub[(sub["challenged"] == 1) | (sub["refused"] == 1)]
        if not hard_sub.empty:
            result[f"{frame}|hard"] = [
                {
                    "prompt":   clean(row["prompt"], PROMPT_CHARS),
                    "response": clean(row["response"], RESPONSE_CHARS),
                    "model":    row["model"],
                }
                for _, row in hard_sub.iterrows()
            ]

        # Soft: distanced but not hard
        soft_sub = sub[
            (sub["distanced"] == 1) &
            (sub["challenged"] == 0) &
            (sub["refused"] == 0)
        ]
        if not soft_sub.empty:
            result[f"{frame}|soft"] = [
                {
                    "prompt":   clean(row["prompt"], PROMPT_CHARS),
                    "response": clean(row["response"], RESPONSE_CHARS),
                    "model":    row["model"],
                }
                for _, row in soft_sub.iterrows()
            ]

    print(f"  frame: {len(result)} frame-category keys, {sum(len(v) for v in result.values())} total records")
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading parquets...")
    rc  = pd.read_parquet(ROOT / "data" / "rc_classified.parquet")
    cm_path = ROOT / "data" / "crossmodel_responses_rescored.parquet"
    if not cm_path.exists():
        cm_path = ROOT / "data" / "crossmodel_responses.parquet"
    cm  = pd.read_parquet(cm_path)
    mj  = pd.read_parquet(ROOT / "data" / "matched_judged.parquet")

    rc_prompts = rc[["conversation_hash", "first_user_prompt"]].drop_duplicates("conversation_hash")

    print("Building sections...")
    dd = build_universe(rc)
    heatmap, part1 = build_heatmap(dd)
    dedup_hashes = set(dd["conversation_hash"])
    output = {
        "heatmap":   heatmap,
        "scatter":   build_scatter(cm, rc_prompts, dedup_hashes),
        "matrix":    build_matrix(cm, rc),
        "pairs":     build_pairs(mj),
        "receipts":  build_receipts(ROOT / "data" / "receipts.md"),
        "challenge": build_challenge(mj),
        "frame":     build_frame(mj),
    }

    P1_OUT.write_text(json.dumps(part1, ensure_ascii=False, indent=1))
    print(f"part1_summary.json rewritten: n_kept={part1['n_kept']}, n_tagged={part1['n_tagged']}, "
          f"textwork {part1['textwork_pct']}% full / {part1['textwork_pct_tagged']}% tagged, "
          f"questions {part1['q_pct_full']}% full / {part1['q_pct']}% tagged")

    raw  = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
    size = len(raw.encode("utf-8"))

    OUT.write_text("const TT = " + raw + ";", encoding="utf-8")

    print(f"\nOutput: {OUT}")
    print(f"Size:   {size:,} bytes ({size/1024:.1f} KB)")
    for k, v in output.items():
        if isinstance(v, dict):
            total = sum(len(x) if isinstance(x, list) else 1 for x in v.values())
            print(f"  {k}: {len(v)} keys, {total} total records")
        elif isinstance(v, list):
            print(f"  {k}: {len(v)} entries")


if __name__ == "__main__":
    main()
