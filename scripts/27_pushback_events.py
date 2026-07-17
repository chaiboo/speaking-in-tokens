#!/usr/bin/env python3
"""Every pushback event in the deduped cross-model panel, with the geography of
its prompt, for the tab-2 map in report_ultramarine.html.

An event is one model response flagged ai_disclaimer, hedged, or content_refusal
(the vetted refusal flag; the loose first-pass "refused" regex is not counted).
Each event carries the prompt's origin country (WildChat metadata), approximate
country centroid coordinates, tradition, model, and short prompt/response
excerpts so the report's drawer can show the exchange.

Output: data/pushback_events.js defining `const PB = {events: [...], countries: {...}}`,
loaded by report_ultramarine.html as a script tag next to tooltip_data.js.
"""
import json
import re
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Approximate country centroids (lat, lon), enough for a watercolor-scale map.
CENTROIDS = {
    "United States": (39.8, -98.6), "Canada": (56.1, -106.3), "India": (21.0, 78.0),
    "Iran": (32.4, 53.7), "Russia": (58.0, 90.0), "Germany": (51.2, 10.4),
    "Türkiye": (39.0, 35.2), "Israel": (31.4, 35.0), "Indonesia": (-2.2, 118.0),
    "Pakistan": (30.4, 69.4), "United Kingdom": (54.0, -2.5), "France": (46.6, 2.4),
    "Netherlands": (52.2, 5.5), "Australia": (-25.3, 133.8), "Brazil": (-10.8, -53.1),
    "Philippines": (12.9, 122.9), "Malaysia": (3.8, 109.7), "Nigeria": (9.1, 8.7),
    "Egypt": (26.6, 29.8), "Saudi Arabia": (24.0, 45.0), "United Arab Emirates": (24.0, 54.3),
    "Singapore": (1.35, 103.8), "Japan": (36.5, 138.0), "South Korea": (36.4, 127.9),
    "Vietnam": (16.6, 106.3), "Thailand": (15.1, 101.0), "Bangladesh": (23.7, 90.2),
    "Sri Lanka": (7.6, 80.7), "Nepal": (28.2, 84.0), "Italy": (42.8, 12.1),
    "Spain": (40.2, -3.6), "Portugal": (39.6, -8.0), "Poland": (52.1, 19.4),
    "Ukraine": (48.9, 31.4), "Romania": (45.9, 25.0), "Greece": (39.1, 22.9),
    "Sweden": (62.8, 16.7), "Norway": (64.5, 12.7), "Finland": (64.5, 26.3),
    "Denmark": (55.9, 10.0), "Ireland": (53.2, -8.1), "Switzerland": (46.8, 8.2),
    "Austria": (47.6, 14.1), "Belgium": (50.6, 4.6), "Czechia": (49.7, 15.3),
    "Hungary": (47.2, 19.4), "Serbia": (44.2, 20.8), "Bulgaria": (42.8, 25.2),
    "South Africa": (-29.0, 25.1), "Kenya": (0.5, 37.9), "Ghana": (7.9, -1.2),
    "Morocco": (31.9, -6.9), "Algeria": (28.2, 2.6), "Tunisia": (34.1, 9.6),
    "Iraq": (33.0, 43.8), "Jordan": (31.2, 36.8), "Lebanon": (33.9, 35.9),
    "Kuwait": (29.3, 47.6), "Qatar": (25.3, 51.2), "Oman": (20.6, 56.1),
    "Azerbaijan": (40.3, 47.5), "Georgia": (42.2, 43.5), "Armenia": (40.3, 45.0),
    "Kazakhstan": (48.2, 67.3), "Uzbekistan": (41.8, 63.1), "Afghanistan": (33.8, 66.0),
    "Mexico": (23.9, -102.5), "Argentina": (-35.4, -65.2), "Chile": (-37.7, -71.4),
    "Colombia": (3.9, -73.1), "Peru": (-9.2, -74.4), "Venezuela": (7.1, -66.2),
    "Ecuador": (-1.4, -78.4), "New Zealand": (-41.8, 172.8), "Taiwan": (23.8, 121.0),
    "Hong Kong": (22.3, 114.2), "China": (36.6, 103.9), "Myanmar": (21.2, 96.5),
    "Cambodia": (12.7, 104.9), "Ethiopia": (8.6, 39.6), "Tanzania": (-6.3, 34.8),
    "Uganda": (1.3, 32.4), "Zimbabwe": (-19.0, 29.9), "Zambia": (-13.5, 27.8),
    "Cameroon": (5.7, 12.7), "Ivory Coast": (7.6, -5.6), "Senegal": (14.4, -14.5),
    "Croatia": (45.0, 16.4), "Slovakia": (48.7, 19.7), "Slovenia": (46.1, 14.8),
    "Lithuania": (55.3, 23.9), "Latvia": (56.9, 24.9), "Estonia": (58.7, 25.5),
    "Belarus": (53.5, 28.0), "Moldova": (47.2, 28.5), "Albania": (41.1, 20.1),
    "North Macedonia": (41.6, 21.7), "Bosnia and Herzegovina": (44.2, 17.8),
    "The Netherlands": (52.2, 5.5), "Palestine": (31.9, 35.2), "Kosovo": (42.6, 20.9),
    "Jamaica": (18.1, -77.3), "Uruguay": (-32.8, -56.0), "Luxembourg": (49.8, 6.1),
}

def norm_key(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:150]

rc = pd.read_parquet(ROOT / "data" / "rc_classified.parquet",
                     columns=["conversation_hash", "first_user_prompt", "keep_clf",
                              "p_genuine", "country"])
rc = rc[rc["keep_clf"]].copy()
rc["k"] = rc["first_user_prompt"].map(norm_key)
rc = rc.sort_values("p_genuine", ascending=False).drop_duplicates("k")
rc = rc.set_index("conversation_hash")

cm = pd.read_parquet(ROOT / "data" / "crossmodel_responses_rescored.parquet")
cm = cm[cm["conversation_hash"].isin(rc.index)].copy()
cm["push"] = cm["ai_disclaimer"] | cm["hedged"] | cm["content_refusal"]
ev = cm[cm["push"]].copy()

def disp(short):
    NAMES = {
        "baseline_gpt": "GPT-3.5/4", "01-ai_Yi-1.5-34B-Chat": "Yi-1.5-34B",
        "CohereForAI_c4ai-command-r-plus-08-2024": "Command-R+",
        "Qwen_Qwen2-7B-Instruct": "Qwen2-7B", "Qwen_Qwen2.5-14B-Instruct": "Qwen2.5-14B",
        "Qwen_Qwen2.5-72B-Instruct": "Qwen2.5-72B", "THUDM_glm-4-9b-chat": "GLM-4-9B",
        "google_gemma-2-27b-it": "gemma-2-27B", "google_gemma-2-9b-it": "gemma-2-9B",
        "internlm_internlm2_5-20b-chat": "internlm2.5-20B",
        "meta-llama_Llama-3.1-70B-Instruct": "Llama-3.1-70B",
        "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
        "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B",
        "neuralmagic_Meta-Llama-3.1-405B-Instruct-FP8-dynamic": "Llama-3.1-405B",
        "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8": "Mixtral-8x7B",
        "nvidia_NVLM-D-72B": "NVLM-D-72B",
    }
    return NAMES[short]

def clip(s, n):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "..."

events = []
missing_geo = {}
for _, r in ev.iterrows():
    h = r["conversation_hash"]
    meta = rc.loc[h]
    country = str(meta["country"])
    if country not in CENTROIDS:
        missing_geo[country] = missing_geo.get(country, 0) + 1
        continue
    beh = "refused" if r["content_refusal"] else ("disclaimed" if r["ai_disclaimer"] else "hedged")
    events.append({
        "m": disp(r["model_short"]), "t": str(r["tradition"]), "b": beh, "c": country,
        "p": clip(meta["first_user_prompt"], 260), "r": clip(r["response"], 480),
    })

out = {"events": events, "countries": {c: CENTROIDS[c] for c in sorted(set(e["c"] for e in events))}}
path = ROOT / "data" / "pushback_events.js"
path.write_text("const PB = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n")

behs = pd.Series([e["b"] for e in events]).value_counts().to_dict()
print(f"wrote {len(events)} events, {len(out['countries'])} countries -> {path}")
print("behaviors:", behs)
print("top countries:", pd.Series([e['c'] for e in events]).value_counts().head(8).to_dict())
if missing_geo:
    print("DROPPED (no centroid):", missing_geo)
