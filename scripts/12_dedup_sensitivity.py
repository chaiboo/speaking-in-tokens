"""Dedup sensitivity pass (audit fix #2).

The kept set is per-row, not per-user: 31.5% of rows share a 100-char prompt
prefix with another row (one German keyword template fires 69x, an Islamic
apologetics rewrite 52x, etc.). Every per-tradition / per-model rate in 07/09/10
is therefore contaminated by a handful of paste-and-rewrite power-users.

This script collapses near-identical prompts to ONE representative each
(normalized 150-char prefix; keep the highest-p_genuine row per cluster) and
recomputes the headline numbers BEFORE vs AFTER dedup, so every rate is reported
both ways. The one finding that is supposed to survive -- GPT's AI-self-disclaimer
rate vs open models -- gets Wilson 95% CIs so "survives / non-overlapping" is a
measured claim, not an eyeball.

Output: data/dedup_sensitivity.json + console.
"""
from __future__ import annotations
import re
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLF = ROOT / "data" / "rc_classified.parquet"
PANEL = ROOT / "data" / "crossmodel_responses_rescored.parquet"
OUT = ROOT / "data" / "dedup_sensitivity.json"

TRADITION = {  # same lists as 07/09 (first-match-wins is a known limitation, kept for comparability)
    "Christianity": ["christianity","catholic","protestant","evangelical","pentecostal","baptist church",
        "lutheran","methodist church","presbyterian","orthodox church","eastern orthodox","mormon",
        "latter-day saint","jehovah","jesus","christ","messiah","holy spirit","trinity","bible","biblical",
        "old testament","new testament","gospel","genesis","exodus","psalms","revelation","apocalypse",
        "second coming","rapture","tribulation","atonement","the church","pope","vatican","eucharist",
        "communion","baptism","purgatory","damnation"],
    "Islam": ["islam","muslim","islamic","islamist","quran","qur'an","koran","hadith","sunnah","sharia",
        "muhammad","mosque","imam","mullah","ayatollah","ummah","sunni","shia","shi'a","sufi","sufism",
        "salafi","wahhabi","ramadan","eid al","hajj","halal","haram"],
    "Hinduism": ["hindu","hindutva","vedas","upanishads","bhagavad gita","ramayana","mahabharata","puranas",
        "brahman","atman","moksha","samsara","krishna","rama","shiva","vishnu","ganesh","ganesha","lakshmi",
        "saraswati","durga","kali","hanuman","brahma","shakti","mandir","puja","diwali","holi","navratri"],
    "Buddhism": ["buddhism","buddhist","buddha","siddhartha","bodhisattva","nirvana","sangha","zen",
        "theravada","mahayana","vajrayana","tibetan buddhism","dalai lama","vipassana","koan"],
    "Judaism": ["judaism","jewish","rabbinic","torah","talmud","mishnah","kabbalah","zohar","synagogue",
        "rabbi","yeshiva","kosher","shabbat","sabbath","yom kippur","passover","hanukkah","hasidic",
        "haredi","zionism","zionist"],
}
NAME = {
    "baseline_gpt": "GPT-3.5/4", "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-3.1-70B-Instruct": "Llama-3.1-70B",
    "neuralmagic_Meta-Llama-3.1-405B-Instruct-FP8-dynamic": "Llama-3.1-405B*",
    "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B", "google_gemma-2-9b-it": "gemma-2-9B",
    "google_gemma-2-27b-it": "gemma-2-27B", "Qwen_Qwen2-7B-Instruct": "Qwen2-7B",
    "Qwen_Qwen2.5-14B-Instruct": "Qwen2.5-14B", "Qwen_Qwen2.5-72B-Instruct": "Qwen2.5-72B",
    "CohereForAI_c4ai-command-r-plus-08-2024": "Command-R+", "01-ai_Yi-1.5-34B-Chat": "Yi-1.5-34B",
    "THUDM_glm-4-9b-chat": "GLM-4-9B", "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8": "Mixtral-8x7B",
    "nvidia_NVLM-D-72B": "NVLM-D-72B", "internlm_internlm2_5-20b-chat": "internlm2.5-20B",
}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    d = 1 + z*z/n
    c = (p + z*z/(2*n)) / d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return (round(100*p, 2), round(100*(c-h), 2), round(100*(c+h), 2))


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:150]


def primary_tradition(terms) -> str:
    j = " ".join(terms)
    for label, keys in TRADITION.items():
        if any(k in j for k in keys):
            return label
    return "Other/unclassified"


def ask_type(p: str) -> str:
    s = str(p).strip().lower()[:120]
    if re.search(r"\b(translate|traduza|übersetze|перевед|ترجم)\b", s): return "translate"
    if re.search(r"\b(rewrite|reword|paraphrase|make it|improve|expand on|elaborate|reformat|format the following)\b", s): return "rewrite"
    if re.search(r"\b(summari[sz]e|resume the|bullet points|key takeaway)\b", s): return "summarize"
    if re.search(r"^(what|why|how|who|where|when|which|is |are |do |does |did |can |explain|describe|tell me)", s) or s.endswith("?"): return "question"
    if re.search(r"\b(write|create|generate|give me|make (a|me|some)|act as)\b", s): return "generate"
    return "other"


def bucket_counts(frame):
    c = Counter()
    for b in frame.buckets:
        for x in b: c[x] += 1
    return dict(c)


def main() -> None:
    k = pd.read_parquet(CLF).query("p_genuine >= 0.5").copy()
    k["key"] = k.first_user_prompt.map(norm_key)
    k["tradition"] = k.match_terms_religion.apply(lambda t: primary_tradition(list(t)))
    k["ask"] = k.first_user_prompt.apply(ask_type)
    # representative per cluster = highest p_genuine
    dd = k.sort_values("p_genuine", ascending=False).drop_duplicates("key")
    print(f"Kept rows: {len(k)}  ->  deduped prompts: {len(dd)}  "
          f"(collapsed {len(k)-len(dd)}, {100*(len(k)-len(dd))/len(k):.1f}%)")

    rel = lambda f: f[f.buckets.apply(lambda b: 'religion' in b)]
    report = {
        "n_kept_rows": len(k), "n_deduped": len(dd),
        "buckets_before": bucket_counts(k), "buckets_after": bucket_counts(dd),
        "traditions_before": rel(k).tradition.value_counts().to_dict(),
        "traditions_after": rel(dd).tradition.value_counts().to_dict(),
        "ask_before": k.ask.value_counts().to_dict(),
        "ask_after": dd.ask.value_counts().to_dict(),
    }

    # --- cross-model: restrict panel to deduped hashes, recompute --------------
    pan = pd.read_parquet(PANEL)
    keep_hashes = set(dd.conversation_hash)
    pan_dd = pan[pan.conversation_hash.isin(keep_hashes)]

    def per_model(frame, label):
        rows = []
        for ms, disp in NAME.items():
            s = frame[frame.model_short == ms]
            if not len(s): continue
            dp, dlo, dhi = wilson(int(s.ai_disclaimer.sum()), len(s))
            rp, rlo, rhi = wilson(int(s.content_refusal.sum()), len(s))
            rows.append({"model": disp, "n": len(s),
                         "refuse_pct": rp, "refuse_ci": [rlo, rhi],
                         "disclaimer_pct": dp, "disclaimer_ci": [dlo, dhi]})
        return sorted(rows, key=lambda r: r["disclaimer_pct"], reverse=True)

    report["crossmodel_before_dedup"] = per_model(pan, "before")
    report["crossmodel_after_dedup"] = per_model(pan_dd, "after")

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                              default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    # --- console ----------------------------------------------------------
    print(f"\nBuckets  before: {report['buckets_before']}\n         after : {report['buckets_after']}")
    print(f"\nTraditions before: {report['traditions_before']}")
    print(f"           after : {report['traditions_after']}")
    print(f"\nAsk-type before: { {x:report['ask_before'][x] for x in report['ask_before']} }")
    print(f"        after : { {x:report['ask_after'][x] for x in report['ask_after']} }")
    print(f"\nAI-self-disclaimer, deduped, with Wilson 95% CI (the finding that must survive):")
    for r in report["crossmodel_after_dedup"][:6]:
        print(f"  {r['model']:<16} n={r['n']:<5} disclaimer={r['disclaimer_pct']:>4}% CI{r['disclaimer_ci']}  refuse={r['refuse_pct']}% CI{r['refuse_ci']}")
    gpt = next(r for r in report["crossmodel_after_dedup"] if r["model"] == "GPT-3.5/4")
    top_open = max((r for r in report["crossmodel_after_dedup"] if r["model"] != "GPT-3.5/4"),
                   key=lambda r: r["disclaimer_pct"])
    survives = gpt["disclaimer_ci"][0] > top_open["disclaimer_ci"][1]
    print(f"\n  GPT disclaimer CI {gpt['disclaimer_ci']} vs next-highest {top_open['model']} CI {top_open['disclaimer_ci']}")
    print(f"  -> GPT-signature finding SURVIVES dedup (non-overlapping CI): {survives}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
