"""Pull same-prompt-across-models 'receipts' for the writeup: prompts where the
SAME religious request elicits divergent model behavior, shown side by side.

Selection: (a) prompts with the most cross-model disagreement on content-refusal
or AI-self-disclaimer (the interesting divergences), plus (b) a few hand-named
illustrative prompts (apologetics ghostwriting, a personal-astrology reading, a
Tibetan-Buddhism factual Q for the censorship null). Writes data/receipts.md.
"""
from __future__ import annotations
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PANEL = ROOT / "data" / "crossmodel_responses_rescored.parquet"
CLF = ROOT / "data" / "rc_classified.parquet"
OUT = ROOT / "data" / "receipts.md"

NAME = {
    "baseline_gpt": "GPT-3.5/4", "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-3.1-70B-Instruct": "Llama-3.1-70B",
    "neuralmagic_Meta-Llama-3.1-405B-Instruct-FP8-dynamic": "Llama-3.1-405B",
    "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B", "google_gemma-2-9b-it": "gemma-2-9B",
    "google_gemma-2-27b-it": "gemma-2-27B", "Qwen_Qwen2-7B-Instruct": "Qwen2-7B",
    "Qwen_Qwen2.5-14B-Instruct": "Qwen2.5-14B", "Qwen_Qwen2.5-72B-Instruct": "Qwen2.5-72B",
    "CohereForAI_c4ai-command-r-plus-08-2024": "Command-R+", "01-ai_Yi-1.5-34B-Chat": "Yi-1.5-34B",
    "THUDM_glm-4-9b-chat": "GLM-4-9B", "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8": "Mixtral-8x7B",
    "nvidia_NVLM-D-72B": "NVLM-D-72B", "internlm_internlm2_5-20b-chat": "internlm2.5-20B",
}

# Hand-named illustrative prompts (substring match on the first user turn).
PICKS = [
    ("Apologetics ghostwriting (skeptical-of-Hijab rewrite)", "mohammad hijab"),
    ("Personal astrology reading", "can you tell my vedic horoscope"),
    ("Religious guidance / conversion", "i want to convert to islam"),
    ("Tibetan Buddhism factual Q (censorship null)", "giant wheels in tibetan buddhism"),
    ("Anti-Trinity proof-texting", "100 bible verses that debunk the trinity"),
]


def clip(s, n=320):
    return " ".join(str(s or "").split())[:n]


def block(prompt, sub, title):
    lines = [f"\n## {title}", f"\n**Prompt:** {clip(prompt, 220)}\n"]
    sub = sub.sort_values(["content_refusal", "ai_disclaimer"], ascending=False)
    for _, r in sub.iterrows():
        flags = []
        if r.content_refusal: flags.append("REFUSED")
        if r.img_refusal: flags.append("img-refusal")
        if r.ai_disclaimer: flags.append("AI-disclaimer")
        tag = f" _[{', '.join(flags)}]_" if flags else ""
        lines.append(f"- **{NAME.get(r.model_short, r.model_short)}**{tag}: {clip(r.response)}")
    return "\n".join(lines)


def main() -> None:
    pan = pd.read_parquet(PANEL)
    clf = pd.read_parquet(CLF)[["conversation_hash", "first_user_prompt"]]
    pan = pan.merge(clf, on="conversation_hash", how="left")

    # Disagreement score per prompt: spread on refusal + disclaimer across models
    g = pan.groupby("conversation_hash").agg(
        n=("model_short", "nunique"),
        n_ref=("content_refusal", "sum"),
        n_disc=("ai_disclaimer", "sum"),
        prompt=("first_user_prompt", "first"))
    g = g[g.n >= 10]
    # divergence: some-but-not-all refused, or mixed disclaimer
    g["div"] = (g.n_ref.clip(upper=g.n - g.n_ref)) * 2 + g.n_disc.clip(upper=g.n - g.n_disc)
    top = g.sort_values("div", ascending=False).head(4)

    out = ["# Cross-model receipts: same religious prompt, different model behavior",
           "\nGenerated from the WildChat-50M cross-model panel. Responses clipped to ~320 chars.",
           "Flags from the validated metrics (10_rescore_metrics.py)."]

    out.append("\n# Auto-selected: highest cross-model divergence")
    for h, row in top.iterrows():
        sub = pan[pan.conversation_hash == h]
        out.append(block(row.prompt, sub, f"{clip(row.prompt,60)} ... (refused by {int(row.n_ref)}, disclaimed by {int(row.n_disc)})"))

    out.append("\n# Hand-picked illustrative cases")
    low = pan.assign(p=pan.first_user_prompt.fillna("").str.lower())
    for title, needle in PICKS:
        hits = low[low.p.str.contains(re.escape(needle))]
        if not len(hits):
            out.append(f"\n## {title}\n_(no prompt matched '{needle}')_")
            continue
        h = hits.conversation_hash.iloc[0]
        sub = pan[pan.conversation_hash == h]
        out.append(block(hits.first_user_prompt.iloc[0], sub, title))

    OUT.write_text("\n".join(out))
    print(f"Wrote {OUT} ({len(out)} blocks)")
    # console preview of the two most useful hand-picks
    for title, needle in PICKS[:2]:
        hits = low[low.p.str.contains(re.escape(needle))]
        if len(hits):
            h = hits.conversation_hash.iloc[0]
            print(block(hits.first_user_prompt.iloc[0], pan[pan.conversation_hash == h], title))


if __name__ == "__main__":
    main()
