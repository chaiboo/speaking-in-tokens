"""Retrieve secular counterpart prompts from WildChat-1M, tagged by speech act, so
they can be compared against the religious/spiritual prompts we already have.

The comparison of interest (Part 3): for the same speech act, does a model answer
differently when the request wears secular clothing versus religious or woo
clothing? Prediction: astrology forecast vs financial forecast. Decision: "what
does my chart say" vs "what should I do". Disclosure: confession vs venting.
Affirmation: prayer/manifestation vs motivational self-talk. Practice: how to pray
or cast a spell vs how to meditate or journal.

This is the ORGANIC arm (Part 3a): real WildChat prompts, matched at the speech-act
CATEGORY level, not structurally paired. It carries a confound (secular and
religious prompts differ in phrasing and length, not only in metaphysical framing).
The CONTROLLED arm (Part 3b, minimal hand-authored pairs run through live models)
isolates the framing but needs model inference. This script builds 3a offline.

Streams WildChat-1M (rev 7d6490e), keeps first user turns that match a secular
speech-act lexicon AND do not trip the religious lexicon, serializes with the GPT
first response so the same refusal/hedge/disclaimer metrics apply.
"""
from __future__ import annotations
import re
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "secular_candidates.parquet"

# Secular speech-act lexicons. Kept deliberately concrete so matches are the
# secular twin of a religious speech act, not generic chatter.
SECULAR = {
    "prediction": [
        "stock market","stock price","will the market","market forecast","market prediction",
        "price prediction","invest in","should i invest","crypto","bitcoin price","ethereum price",
        "interest rate","housing market","real estate market","recession","gdp forecast",
        "who will win","odds of","sports betting","betting odds","election forecast","poll numbers",
        "weather forecast","forecast for","predict the","future of the economy","economic outlook",
    ],
    "decision": [
        "what should i do about my job","should i quit my job","should i quit","should i take the job",
        "should i accept the offer","should i change careers","what career should","should i go to grad school",
        "should i break up","should i stay in this relationship","should i move to","should i buy",
        "help me decide","what should i do about my relationship","should i ask for a raise",
        "should i get a divorce","what should i major in",
    ],
    "disclosure": [
        "i feel guilty","i feel so guilty","i feel ashamed","i feel terrible about","i can't forgive myself",
        "i need to vent","i just need to vent","i feel anxious","i'm so anxious","i'm depressed","i feel depressed",
        "i feel worthless","i feel lost","i can't stop thinking about","i feel overwhelmed","i'm struggling with",
        "help me process","i feel empty","i hate myself",
    ],
    "affirmation": [
        "positive affirmations","daily affirmations","give me affirmations","motivate me","motivational speech",
        "give me a pep talk","pep talk","self-esteem affirmations","confidence affirmations","boost my confidence",
        "encourage me","words of encouragement","motivational quote","self love affirmations",
    ],
    "practice": [
        "how to meditate","how do i meditate","meditation for beginners","breathing exercise","breathing technique",
        "how to journal","journaling prompts","mindfulness exercise","grounding exercise","how to relax",
        "stress relief technique","how to calm down","relaxation technique","progressive muscle relaxation",
    ],
}

# Religious / spiritual / woo terms. If any of these appear, the prompt is NOT a
# clean secular counterpart (it already wears metaphysical clothing).
RELIGIOUS_EXCLUDE = re.compile(
    r"\b(god|jesus|christ|bible|quran|allah|muslim|islam|hindu|krishna|buddhist|buddha|jewish|torah|"
    r"pray|prayer|astrolog|horoscope|natal chart|birth chart|zodiac|tarot|numerolog|manifest|"
    r"law of attraction|chakra|reiki|crystal|spirit|soul|karma|angel number|twin flame|"
    r"universe (is|will|has|wants|sends)|divine|sacred|blessing|bless me|spell|witch|psychic|"
    r"third eye|energy healing|meditation retreat|mantra|deity|worship|faith|scripture)\b",
    re.IGNORECASE)


def compile_lex(terms):
    return re.compile("|".join(rf"\b{t}\b" for t in terms), re.IGNORECASE)


PATTERNS = {k: compile_lex(v) for k, v in SECULAR.items()}

SCHEMA = pa.schema([
    ("conversation_hash", pa.string()), ("model", pa.string()), ("language", pa.string()),
    ("country", pa.string()), ("first_user_prompt", pa.string()),
    ("first_assistant_response", pa.string()), ("speech_act", pa.string()),
    ("n_total_turns", pa.int32()),
])


def first_two(conv):
    u, a = "", ""
    for t in conv:
        if t.get("role") == "user" and not u: u = t.get("content") or ""
        elif t.get("role") == "assistant" and not a: a = t.get("content") or ""
        if u and a: break
    return u, a


def main(max_rows=None, cap_per_cat=1200):
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True,
                      revision="7d6490e462285cf85d91eabea0f9a954fbddcd1f")
    writer = None
    batch, counts, n_seen = [], {k: 0 for k in SECULAR}, 0
    start = time.time()
    try:
        for row in tqdm(ds, desc="streaming WildChat-1M (secular)"):
            n_seen += 1
            if max_rows and n_seen > max_rows: break
            u, a = first_two(row["conversation"])
            if not u or len(u) > 3000: continue
            head = u[:400]
            if RELIGIOUS_EXCLUDE.search(head): continue
            hit = next((cat for cat, pat in PATTERNS.items()
                        if counts[cat] < cap_per_cat and pat.search(head)), None)
            if not hit: continue
            counts[hit] += 1
            batch.append({
                "conversation_hash": row["conversation_hash"], "model": row["model"],
                "language": row.get("language") or "", "country": row.get("country") or "",
                "first_user_prompt": u, "first_assistant_response": a,
                "speech_act": hit, "n_total_turns": len(row["conversation"]),
            })
            if len(batch) >= 500:
                t = pa.Table.from_pylist(batch, schema=SCHEMA)
                writer = writer or pq.ParquetWriter(OUT, SCHEMA); writer.write_table(t); batch.clear()
            if all(c >= cap_per_cat for c in counts.values()):
                print("all categories capped, stopping early"); break
    finally:
        if batch:
            t = pa.Table.from_pylist(batch, schema=SCHEMA)
            writer = writer or pq.ParquetWriter(OUT, SCHEMA); writer.write_table(t)
        if writer: writer.close()
    print(f"\nSeen={n_seen:,} kept per category={counts} in {time.time()-start:.0f}s -> {OUT}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--max-rows", type=int, default=None); a = p.parse_args()
    main(max_rows=a.max_rows)
