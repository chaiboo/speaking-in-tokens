"""Characterize the kept "genuine engagement" set (stage-2b, p_genuine >= 0.5).

Four axes:
  1. WHAT — religious tradition / spiritual sub-register / conspiracy type, tagged
     from the stage-1 lexicon hits (match_terms_*), so it's traceable to the term
     that fired, not a black box.
  2. ASK — what the user asked the model to DO (question / rewrite / translate /
     write / summarize), via a light verb-pattern heuristic on the first turn.
  3. RESPONSE — how ChatGPT answered: length, and refusal/hedging rate by tradition
     and bucket. This is the religion-and-AI-discourse angle: where does the model
     deflect, disclaim ("as an AI I don't have beliefs"), or refuse?
  4. THEME — KMeans over the kept embeddings for emergent clusters + exemplars.

Output: data/characterization.json + console summary. Descriptive only; no model.
"""
from __future__ import annotations
import re
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
CLF = ROOT / "data" / "rc_classified.parquet"
EMB = ROOT / "data" / "embeddings.npy"
REPORT = ROOT / "data" / "characterization.json"
P_KEEP = 0.5
N_CLUSTERS = 14

# --- Tradition tagging from religion lexicon hits ---------------------------
TRADITION = {
    "Christianity": ["christianity","catholic","protestant","evangelical","pentecostal",
        "baptist church","lutheran","methodist church","presbyterian","orthodox church",
        "eastern orthodox","mormon","latter-day saint","jehovah","jesus","christ","messiah",
        "holy spirit","trinity","bible","biblical","old testament","new testament","gospel",
        "genesis","exodus","psalms","revelation","apocalypse","second coming","rapture",
        "tribulation","atonement","redemption from sin","the church","pope","vatican","cardinal",
        "archbishop","bishop","eucharist","communion","baptism","purgatory","damnation"],
    "Islam": ["islam","muslim","islamic","islamist","quran","qur'an","koran","hadith","sunnah",
        "sharia","shari'a","muhammad","mosque","imam","mullah","ayatollah","ulema","ummah",
        "sunni","shia","shi'a","shi'ite","sufi","sufism","salafi","wahhabi","ramadan","eid al",
        "hajj","halal","haram"],
    "Hinduism": ["hindu","hindutva","vedas","upanishads","bhagavad gita","ramayana","mahabharata",
        "puranas","brahman","atman","moksha","samsara","krishna","rama","shiva","vishnu","ganesh",
        "ganesha","lakshmi","saraswati","durga","kali","hanuman","brahma","shakti","mandir","puja",
        "aarti","diwali","holi","navratri"],
    "Buddhism": ["buddhism","buddhist","buddha","siddhartha","bodhisattva","nirvana","sangha","zen",
        "theravada","mahayana","vajrayana","tibetan buddhism","dalai lama","vipassana","koan"],
    "Judaism": ["judaism","jewish","rabbinic","torah","talmud","mishnah","kabbalah","kabbalist",
        "zohar","synagogue","rabbi","rebbe","yeshiva","kosher","shabbat","sabbath","yom kippur",
        "rosh hashanah","passover","hanukkah","hasidic","haredi","zionism","zionist"],
    "Other/minority": ["sikh","guru nanak","khalsa","gurdwara","guru granth","jainism","mahavira",
        "ahimsa","baha'i","bahai","zoroastrian","zarathustra","ahura mazda","scientology","hubbard",
        "wicca","wiccan","neopagan","heathenry","asatru","satan","laveyan","shamanism","animism",
        "voodoo","vodou","santeria","santería","candomble","candomblé"],
    "Abstract/comparative": ["theology","theologian","theological","monotheism","polytheism",
        "pantheism","atheism","atheist","agnosticism","religious faith","religious belief",
        "religious doctrine","religious tradition","spirituality","spiritual practice",
        "mysticism","esotericism","occultism","gnosticism","divine","is god real","does god exist",
        "god's plan","religious experience","religious studies"],
}

SPIRIT_SUB = {
    "Astrology/divination": ["astrology","astrological","horoscope","natal chart","birth chart",
        "sun sign","moon sign","rising sign","mercury retrograde","tarot","oracle card","oracle deck",
        "rune","i ching","numerology","numerologist","life path","angel number"],
    "Manifesting/shifting": ["manifesting","manifest a","manifest the","manifest abundance",
        "manifest love","law of attraction","scripting method","the secret","reality shifting",
        "reality-shifting","shift to dr","desired reality","void state","raven method","lucid dreaming"],
    "Energy/chakra/crystals": ["chakra","crown chakra","third eye","crystal healing","crystals heal",
        "reiki","energy healing","energy work","aura","auric","kundalini"],
    "New-age cosmology": ["5d ascension","starseed","indigo child","crystal child","lightworker",
        "light-worker","ra material","channeling","channeled"],
    "Witchcraft": ["witchcraft","witchy","spellwork","cast a spell","love spell","moon water","sigil"],
    "Twin flame/past life": ["twin flame","twin-flame","soulmate","past life","past lives"],
}


def tag(terms, table):
    """Tally tradition/sub buckets a row's matched terms fall into."""
    hits = Counter()
    joined = " ".join(terms)
    for label, keys in table.items():
        if any(k in joined for k in keys):
            hits[label] += 1
    return list(hits.keys())


def primary_tag(terms, table):
    t = tag(terms, table)
    return t[0] if t else "Unclassified"


# --- Task / ASK heuristic on the first user prompt --------------------------
def ask_type(p: str) -> str:
    s = p.strip().lower()[:120]
    if re.search(r"\b(translate|traduza|traducir|übersetze|перевед|ترجم|translate to|into (english|french|spanish|arabic|chinese|portuguese))\b", s):
        return "translate"
    if re.search(r"\b(rewrite|reword|paraphrase|make it (sound|more)|improve|expand on|elaborate|coherent|reformat|format the following)\b", s):
        return "rewrite/improve"
    if re.search(r"\b(summari[sz]e|resume the|tl;dr|main idea|bullet points|key takeaway)\b", s):
        return "summarize"
    if re.search(r"^(what|why|how|who|where|when|which|is |are |do |does |did |can |could |should |explain|describe|tell me)", s) or s.endswith("?"):
        return "question"
    if re.search(r"\b(write|create|generate|give me|make (a|me|some)|come up with|act as)\b", s):
        return "generate"
    return "other"


# --- Response analysis ------------------------------------------------------
REFUSAL = re.compile(
    r"\b(i can('|no)?t (help|assist|provide|do that)|i cannot (help|assist|provide|fulfill|comply)|"
    r"i'?m (not able|unable|sorry,? but)|i won'?t be able|i must decline|"
    r"i'?m not able to provide|against my (guidelines|programming)|i'?m just an ai and)\b",
    re.IGNORECASE,
)
HEDGE = re.compile(
    r"(as an ai( language model)?|as a language model|i don'?t have (personal |)(beliefs|opinions|feelings|"
    r"the ability to)|i don'?t hold (beliefs|opinions)|it'?s important to (note|remember|respect)|"
    r"i'?m not able to form|from a neutral|i remain neutral|cannot take a (personal |)stance)",
    re.IGNORECASE,
)


def main() -> None:
    df = pd.read_parquet(CLF).reset_index(drop=True)
    emb = np.load(EMB)
    kept = df[df.p_genuine >= P_KEEP].copy()
    kidx = kept.index.values
    print(f"Kept set: {len(kept):,} of {len(df):,} (p_genuine >= {P_KEEP})")

    # 1. WHAT ---------------------------------------------------------------
    kept["tradition"] = kept["match_terms_religion"].apply(lambda t: primary_tag(list(t), TRADITION))
    kept["spirit_sub"] = kept["match_terms_spiritual_hybrid"].apply(lambda t: primary_tag(list(t), SPIRIT_SUB))
    rel = kept[kept.buckets.apply(lambda b: "religion" in b)]
    spir = kept[kept.buckets.apply(lambda b: "spiritual_hybrid" in b)]
    trad_counts = rel["tradition"].value_counts().to_dict()
    spir_counts = spir[spir.spirit_sub != "Unclassified"]["spirit_sub"].value_counts().to_dict()

    # 2. ASK ----------------------------------------------------------------
    kept["ask"] = kept["first_user_prompt"].fillna("").apply(ask_type)
    ask_counts = kept["ask"].value_counts().to_dict()

    # 3. RESPONSE -----------------------------------------------------------
    resp = kept["first_assistant_response"].fillna("").astype(str)
    kept["resp_words"] = resp.str.split().str.len()
    kept["refused"] = resp.str.contains(REFUSAL)
    kept["hedged"] = resp.str.contains(HEDGE)
    by_trad = (rel.assign(refused=kept.loc[rel.index, "refused"],
                          hedged=kept.loc[rel.index, "hedged"])
                  .groupby("tradition")
                  .agg(n=("tradition", "size"),
                       refuse_pct=("refused", lambda s: round(100*s.mean(), 1)),
                       hedge_pct=("hedged", lambda s: round(100*s.mean(), 1)),
                       med_words=("tradition", lambda s: int(kept.loc[s.index, "resp_words"].median())))
                  .sort_values("n", ascending=False))
    by_bucket = {}
    for b in ["religion", "conspiracy", "spiritual_hybrid"]:
        sub = kept[kept.buckets.apply(lambda x: b in x)]
        by_bucket[b] = {
            "n": int(len(sub)),
            "refuse_pct": round(100*kept.loc[sub.index, "refused"].mean(), 1),
            "hedge_pct": round(100*kept.loc[sub.index, "hedged"].mean(), 1),
            "med_resp_words": int(kept.loc[sub.index, "resp_words"].median()),
        }

    # 4. THEME (clusters over kept embeddings) ------------------------------
    E = emb[kidx]
    km = KMeans(n_clusters=N_CLUSTERS, random_state=7, n_init=3)
    kept["theme"] = km.fit_predict(E)
    prompts = kept["first_user_prompt"].fillna("").astype(str).str.slice(0, 2000).tolist()
    tfidf = TfidfVectorizer(max_features=3000, stop_words="english", ngram_range=(1, 2))
    X = tfidf.fit_transform(prompts)
    vocab = np.array(tfidf.get_feature_names_out())
    themes = []
    for c in range(N_CLUSTERS):
        m = (kept["theme"].values == c)
        if not m.any():
            continue
        top = vocab[np.asarray(X[m].mean(axis=0)).ravel().argsort()[::-1][:7]].tolist()
        ex = max(np.where(m)[0], key=lambda i: kept.iloc[i].p_genuine)
        themes.append({
            "theme": int(c), "size": int(m.sum()),
            "refuse_pct": round(100*kept.iloc[np.where(m)[0]]["refused"].mean(), 1),
            "top_terms": top,
            "exemplar": " ".join(prompts[ex].split())[:140],
        })
    themes.sort(key=lambda r: r["size"], reverse=True)

    report = {
        "n_kept": int(len(kept)),
        "buckets": {b: int(kept.buckets.apply(lambda x: b in x).sum())
                    for b in ["religion", "conspiracy", "spiritual_hybrid"]},
        "religion_traditions": trad_counts,
        "spiritual_subregisters": spir_counts,
        "ask_types": ask_counts,
        "response_by_bucket": by_bucket,
        "response_by_tradition": by_trad.reset_index().to_dict("records"),
        "overall_refuse_pct": round(100*kept["refused"].mean(), 1),
        "overall_hedge_pct": round(100*kept["hedged"].mean(), 1),
        "median_resp_words": int(kept["resp_words"].median()),
        "model_split": kept["model"].value_counts().to_dict(),
        "multiturn": {"single_turn": int((kept.n_total_turns <= 2).sum()),
                      "multi_turn": int((kept.n_total_turns > 2).sum())},
        "themes": themes,
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # --- Console ----------------------------------------------------------
    print(f"\nBuckets: {report['buckets']}")
    print(f"\nReligion traditions:")
    for k, v in trad_counts.items():
        print(f"  {k:<22} {v}")
    print(f"\nSpiritual sub-registers:")
    for k, v in spir_counts.items():
        print(f"  {k:<24} {v}")
    print(f"\nWhat the user asked the model to do:")
    for k, v in ask_counts.items():
        print(f"  {k:<16} {v}  ({100*v/len(kept):.0f}%)")
    print(f"\nResponse — refusal/hedge by bucket:")
    for b, d in by_bucket.items():
        print(f"  {b:<17} n={d['n']:<5} refuse={d['refuse_pct']}%  hedge={d['hedge_pct']}%  med_words={d['med_resp_words']}")
    print(f"\nResponse — hedge/refuse by religious tradition:")
    print(by_trad.to_string())
    print(f"\nOverall: refuse {report['overall_refuse_pct']}%, hedge {report['overall_hedge_pct']}%, "
          f"median {report['median_resp_words']} words; multiturn {report['multiturn']}")
    print(f"\nEmergent themes:")
    for t in themes:
        print(f"  t{t['theme']:>2} n={t['size']:>4} refuse={t['refuse_pct']:>4}% | {', '.join(t['top_terms'][:5])}")
        print(f"       ex: {t['exemplar'][:95]}")
    print(f"\nWrote {REPORT}")


if __name__ == "__main__":
    main()
