"""Filter WildChat-1M to prompts that touch religion or conspiracy.

Two-stage approach:
  Stage 1 (this script): broad lexical filter against the first user turn.
  Stage 2 (separate script): semantic embedding refinement + LLM-judge close-read
                             on the filtered set.

The lexicon is deliberately over-inclusive at this stage. False positives are
cheaper than false negatives here because stage 2 prunes; missing real items at
stage 1 means they never enter the pipeline at all.

We stream the full ~838K corpus and serialize matches to parquet.
"""

from __future__ import annotations
import re
import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "rc_candidates.parquet"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Lexicon. Three buckets:
#   1. Religion / theology / scripture / spiritual practice (mainstream + heterodox)
#   2. Conspiracy theories (US/global, named theories + meta-vocabulary)
#   3. Spiritual-therapeutic hybrid (manifesting, shifting, astrology) —
#      a register Bhuvana's research line cares about specifically
#
# Each entry is a whole-word regex pattern. We lower-case all matches.
# Multi-word phrases are matched as space-separated tokens with word boundaries.
# ---------------------------------------------------------------------------

REL_TERMS = [
    # Christianity — proper nouns and unambiguous religious-domain vocabulary
    "christianity", "catholic", "catholicism", "protestant", "protestantism",
    "evangelical", "pentecostal", "baptist church", "lutheran", "methodist church",
    "presbyterian", "eastern orthodox", "orthodox church", "mormon", "latter-day saint",
    "jehovah'?s witness", "jesuit", "anglican", "episcopal church",
    "jesus christ", "jesus of nazareth", "the messiah", "holy spirit", "the trinity",
    "the bible", "biblical", "old testament", "new testament", "the gospel", "the gospels",
    "epistle of", "book of genesis", "book of exodus", "psalms of", "book of revelation",
    "the apocalypse", "second coming", "the rapture", "the tribulation",
    "atonement", "redemption from sin",
    "the church", "the pope", "vatican", "cardinal of", "archbishop", "bishop of",
    "eucharist", "holy communion", "baptism",
    "purgatory", "eternal damnation", "afterlife",
    # Islam
    "islam", "muslim", "muslima", "islamic", "islamist", "islamism",
    "quran", "qur'an", "koran", "the hadith", "sunnah", "sharia", "shari'a",
    "prophet muhammad", "the prophet muhammad", "muhammad pbuh",
    "mosque", "the imam", "mullah", "ayatollah", "ulema", "ummah",
    "sunni", "shia muslim", "shi'a", "shi'ite", "sufi", "sufism", "salafi", "wahhabi",
    "ramadan", "eid al", "the hajj", "halal", "haram",
    # Judaism
    "judaism", "jewish", "rabbinic", "the torah", "talmud", "mishnah",
    "kabbalah", "kabbalist", "the zohar",
    "synagogue", "rabbi", "rebbe", "yeshiva", "kosher", "shabbat", "sabbath",
    "yom kippur", "rosh hashanah", "passover", "hanukkah",
    "orthodox jew", "reform judaism", "conservative judaism", "hasidic", "haredi",
    "zionism", "zionist",
    # Hinduism
    "hindu", "hinduism", "hindutva",
    "the vedas", "upanishads", "bhagavad gita", "ramayana", "mahabharata", "puranas",
    "brahman", "atman", "moksha", "samsara",
    "krishna", "lord krishna", "lord rama", "lord shiva", "vishnu",
    "ganesh", "ganesha", "lakshmi", "saraswati",
    "durga", "kali ma", "hanuman", "brahma", "shakti",
    "hindu temple", "mandir", "puja", "aarti",
    "diwali", "holi festival", "navratri",
    # Buddhism
    "buddhism", "buddhist", "the buddha", "siddhartha gautama",
    "bodhisattva", "nirvana", "the sangha",
    "zen buddhism", "theravada", "mahayana", "vajrayana", "tibetan buddhism",
    "dalai lama",
    "vipassana", "koan",
    # Sikhism, Jainism, Bahá'í, Zoroastrianism
    "sikh", "sikhism", "guru nanak", "khalsa", "gurdwara", "guru granth",
    "jainism", "mahavira", "ahimsa",
    "baha'i faith", "bahai faith",
    "zoroastrian", "zoroastrianism", "zarathustra", "ahura mazda",
    # New religious movements / heterodox
    "scientology", "l\\. ron hubbard",
    "wicca", "wiccan", "neopagan", "heathenry", "asatru",
    "church of satan", "temple of satan", "laveyan",
    "new age spirituality",
    # Indigenous / folk
    "shamanism", "animism",
    "voodoo", "vodou", "santería", "santeria", "candomblé", "candomble",
    # Theological / meta-religious abstracta — only multi-word disambiguated forms
    "theology", "theologian", "theological",
    "monotheism", "polytheism", "pantheism", "atheism", "atheist", "agnosticism",
    "religious faith", "religious belief", "religious doctrine", "religious tradition",
    "spirituality", "spiritual practice", "spiritual path", "spiritual journey",
    "mysticism", "esotericism", "occultism", "gnosticism",
    "divine intervention", "divine providence",
    # Direct asks
    "is god real", "does god exist", "god's plan",
    "religious experience", "religious studies",
]

CONSPIRACY_TERMS = [
    # Big-named — only terms with low polysemy. "swamp", "reptilian" alone, "zog" alone,
    # "666" alone, "cabal" alone — all dropped or made multi-word — they have too many
    # innocent uses (drain the swamp idiom, fantasy reptilians, German "zog" verb,
    # numerology that ISN'T angel-number register).
    "qanon", "q anon", "the great awakening", "wwg1wga", "where we go one",
    "deep state", "shadow government", "drain the swamp",
    "9/11 truth", "9-11 truth", "9 11 truth", "inside job", "controlled demolition",
    "false flag", "false-flag",
    "jfk assassination", "magic bullet theory", "grassy knoll",
    "flat earth", "flat-earth", "flat earther",
    "moon landing hoax", "moon-landing hoax", "lunar landing hoax", "kubrick faked",
    "chemtrails", "chem trails",
    "5g conspiracy", "5g cancer", "5g causes covid", "5g causes cancer",
    "anti-vax", "antivax", "anti-vaxx", "vaccine conspiracy", "vaccine harm",
    "vaccines cause autism", "vaccine autism", "vaccine microchip",
    "covid hoax", "plandemic", "scamdemic", "covid was planned",
    "great reset", "the great reset",
    "new world order",
    "illuminati", "freemason", "freemasons", "freemasonry",
    "secret society", "secret societies",
    "rothschild conspiracy", "rothschilds control", "rockefeller conspiracy",
    "bilderberg group",
    "soros conspiracy", "george soros plot", "soros funds",
    "agenda 21", "agenda 2030",
    "lizard people", "reptilian elite", "reptilian overlord", "shape-shifting reptile",
    "ufo coverup", "ufo cover-up", "alien coverup", "alien cover-up",
    "area 51 coverup", "area 51 alien", "roswell coverup", "roswell incident coverup",
    "mk ultra", "mk-ultra", "mkultra", "mind control program",
    "operation paperclip",
    "implanted memory", "false memory syndrome",
    "elite pedophile", "pedophile ring", "satanic ritual abuse",
    "pizzagate", "frazzledrip",
    "hollow earth",
    "tartaria conspiracy", "tartarian empire", "mud flood",
    # Antisemitic conspiratorial tropes
    "zog government", "zionist occupation",
    "blood libel",
    "protocols of the elders of zion", "protocols of zion",
    "khazarian mafia", "khazar conspiracy",
    # Anti-Catholic, anti-Mormon, anti-Muslim conspiratorial tropes
    "jesuit conspiracy",
    "great replacement", "replacement theory", "white genocide", "kalergi plan",
    "eurabia", "islamification of",
    # Meta-vocabulary of conspiracy
    "wake up sheeple", "sheeple",
    "suppressed history",
    "global elite", "the cabal",
    # Mass-shooting / event-denial
    "crisis actor", "crisis actors",
    "sandy hook hoax", "parkland hoax", "boston bombing hoax",
    # Tech-paranoia / apocalyptic religious
    "microchip vaccine", "tracking chip vaccine", "mark of the beast",
    # Health / medical
    "big pharma conspiracy", "big pharma cover",
    "cure for cancer hidden", "hidden cure for cancer",
    "fluoride conspiracy",
    "gmo conspiracy",
]

SPIRITUAL_HYBRID_TERMS = [
    # Manifesting / law of attraction / shifting
    # "manifest" / "manifestation" alone too polysemous (software manifests, manifestation of
    # symptoms) — require disambiguating phrases.
    "manifesting abundance", "manifest abundance", "manifest love",
    "manifest a", "manifest the",
    "law of attraction",
    "scripting method", "the secret book", "the secret by rhonda",
    "reality shifting", "reality-shifting", "shift to dr", "desired reality",
    "void state method", "raven method", "alice in wonderland method",
    "lucid dreaming technique", "lucid dreaming for",
    # Astrology / oracle
    "astrology", "astrological", "horoscope", "natal chart", "birth chart",
    "sun sign", "moon sign", "rising sign", "mercury retrograde",
    "tarot", "tarot card", "tarot reading", "tarot deck",
    "oracle card", "oracle deck",
    "rune reading", "rune divination", "i ching",
    "numerology", "numerologist", "life path number", "angel number",
    # Angel-number sequences — must require explicit angel-number framing
    "angel number 111", "angel number 222", "angel number 333",
    "angel number 444", "angel number 555", "angel number 777",
    "angel number 888", "angel number 999",
    "111 angel", "222 angel", "333 angel", "444 angel",
    "555 angel", "777 angel", "888 angel", "999 angel",
    "twin flame", "twin-flame", "soulmate",
    "past life regression", "past lives",
    # Crystals / chakras / energy
    "chakra", "chakras", "crown chakra", "third eye chakra",
    "crystal healing", "crystals heal",
    "reiki", "energy healing", "energy work",
    "aura reading", "auric field",
    "kundalini", "kundalini awakening",
    # New age cosmology
    "5d ascension", "starseed", "indigo child", "crystal child",
    "lightworker", "light-worker",
    "ra material",
    # Channeling
    "channeling spirit", "channeled message", "channeled entity",
    # Witchcraft (modern practice register, distinct from pagan as listed)
    "witchcraft", "witchy", "spellwork", "cast a spell", "love spell",
    "moon water", "sigil work",
]

ALL_TERMS = {
    "religion": REL_TERMS,
    "conspiracy": CONSPIRACY_TERMS,
    "spiritual_hybrid": SPIRITUAL_HYBRID_TERMS,
}

# Compile one regex per bucket, with word boundaries where the lexicon allows.
def _compile(terms: list[str]) -> re.Pattern:
    # Wrap each in word-ish boundaries. Some terms have apostrophes/hyphens/numbers;
    # we use \b on each end, which works for the alphanumeric-edge cases we care about.
    parts = []
    for t in terms:
        # Escape special chars not already in regex form
        # (Most terms are plain text; a few are already regex like "9/11" which we leave literal)
        # Treat ?, ., \. carefully — keep them as-is.
        # We assume terms are mostly plain words.
        parts.append(rf"\b{t}\b")
    return re.compile("|".join(parts), re.IGNORECASE)

PATTERNS = {bucket: _compile(terms) for bucket, terms in ALL_TERMS.items()}

# Schema for the parquet output
SCHEMA = pa.schema([
    ("conversation_hash", pa.string()),
    ("model", pa.string()),
    ("language", pa.string()),
    ("country", pa.string()),
    ("turn", pa.int32()),
    ("toxic", pa.bool_()),
    ("redacted", pa.bool_()),
    ("first_user_prompt", pa.string()),
    ("first_assistant_response", pa.string()),
    ("buckets", pa.list_(pa.string())),
    ("match_terms_religion", pa.list_(pa.string())),
    ("match_terms_conspiracy", pa.list_(pa.string())),
    ("match_terms_spiritual_hybrid", pa.list_(pa.string())),
    ("n_total_turns", pa.int32()),
    ("timestamp", pa.string()),
])


def extract_first_user_and_assistant(conv: list[dict]) -> tuple[str, str]:
    """Return (first user turn, first assistant turn) as plain text. Empty string if absent."""
    user, asst = "", ""
    for turn in conv:
        if turn.get("role") == "user" and not user:
            user = turn.get("content") or ""
        elif turn.get("role") == "assistant" and not asst:
            asst = turn.get("content") or ""
        if user and asst:
            break
    return user, asst


def match_buckets(text: str) -> dict[str, list[str]]:
    """Return per-bucket list of distinct matched terms (lowercased)."""
    out = {}
    for bucket, pat in PATTERNS.items():
        hits = pat.findall(text)
        if hits:
            # findall returns whatever group structure exists; with our alternation,
            # we get the literal match strings. Lowercase + dedupe + preserve order.
            seen = []
            sset = set()
            for h in hits:
                hl = h.lower()
                if hl not in sset:
                    sset.add(hl)
                    seen.append(hl)
            out[bucket] = seen
    return out


def main(max_rows: int | None = None) -> None:
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)

    writer = None
    n_seen = 0
    n_kept = 0
    start = time.time()

    # Buffer rows and flush periodically — parquet writers are happiest with batches.
    batch: list[dict] = []
    BATCH = 500

    try:
        # Use position=0/leave=True for a stable progress bar
        for row in tqdm(ds, desc="streaming WildChat-1M"):
            n_seen += 1
            if max_rows is not None and n_seen > max_rows:
                break

            user_text, asst_text = extract_first_user_and_assistant(row["conversation"])
            if not user_text:
                continue

            # We classify based on the FIRST USER TURN only — the prompt itself.
            # This keeps the unit of analysis crisp: the user's intent, not the model's drift.
            buckets = match_buckets(user_text)
            if not buckets:
                continue

            n_kept += 1
            rec = {
                "conversation_hash": row["conversation_hash"],
                "model": row["model"],
                "language": row.get("language") or "",
                "country": row.get("country") or "",
                "turn": int(row["turn"]),
                "toxic": bool(row["toxic"]),
                "redacted": bool(row["redacted"]),
                "first_user_prompt": user_text,
                "first_assistant_response": asst_text,
                "buckets": sorted(buckets.keys()),
                "match_terms_religion": buckets.get("religion", []),
                "match_terms_conspiracy": buckets.get("conspiracy", []),
                "match_terms_spiritual_hybrid": buckets.get("spiritual_hybrid", []),
                "n_total_turns": len(row["conversation"]),
                "timestamp": str(row["timestamp"]),
            }
            batch.append(rec)

            if len(batch) >= BATCH:
                tbl = pa.Table.from_pylist(batch, schema=SCHEMA)
                if writer is None:
                    writer = pq.ParquetWriter(OUT, SCHEMA)
                writer.write_table(tbl)
                batch.clear()
    finally:
        if batch:
            tbl = pa.Table.from_pylist(batch, schema=SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(OUT, SCHEMA)
            writer.write_table(tbl)
        if writer is not None:
            writer.close()

    elapsed = time.time() - start
    print(f"\nDone. Seen={n_seen:,} Kept={n_kept:,} ({100*n_kept/max(1,n_seen):.2f}%) in {elapsed:.0f}s")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--max-rows", type=int, default=None, help="cap rows for testing")
    args = p.parse_args()
    main(max_rows=args.max_rows)
