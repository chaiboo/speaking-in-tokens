# WildChat religion-and-AI: findings, provenance, and limits

This document states what the project found, in language a skeptical reader can
check, after an adversarial audit and a deduplication sensitivity pass. Numbers
are reported both before and after deduplication wherever dedup moved them.

## What this studies, and what it cannot

**The population is not "people."** It is users of two public HuggingFace
ChatGPT-wrapper demos who opted in to data release, roughly April 2023 to April
2024 (the allenai/WildChat-1M corpus). These are early-ChatGPT users, skewed
toward the technically curious. Nothing here generalizes to "how people engage
religion with AI." It generalizes, at most, to how this population did.

**The instrument only reads English.** The Stage-1 filter (`scripts/02`) is an
English proper-noun lexicon. Chinese is 24.6% of the source corpus and China is
the single largest country of origin, yet Chinese is 14 of 9,042 Stage-1
candidates and 6 of the kept set. The entire Chinese-language religious field is
invisible to this pipeline, along with most non-English religious vocabulary.
The multilingual embedder used downstream cannot recover what the English lexical
gate already dropped. Every finding below is therefore scoped to
**English-writing users engaging a fixed set of analyst-named traditions.** This
is the single largest limitation and it is not fixable without re-running Stage 1
with multilingual religious lexicons.

**The tradition labels are the analyst's, assigned by keyword, first-match-wins.**
Christianity / Islam / Hinduism / Buddhism / Judaism are keyword lists in
`scripts/07` and `09`. A prompt that mentions both Islam and Judaism is assigned
to whichever key appears first in dictionary order. "Other/minority" collapses
Sikhism, Jainism, Baha'i, Zoroastrianism, Wicca, Vodou, and Santeria into a
residual that exists only relative to the five named traditions. Read the
per-tradition counts as "prompts whose lexical hits fell in this analyst bucket,"
not as ground-truth religious classification.

## Data provenance

- **Source corpus:** allenai/WildChat-1M, revision `7d6490e462285cf85d91eabea0f9a954fbddcd1f`, streamed (not downloaded), full train split, 837,989 conversations surveyed.
- **Cross-model responses:** nyu-dice-lab `allenai_WildChat-1M-Full-<model>` repos (the "WildChat-50M" collection), same prompts re-answered by 15 open models. These contain no GPT-3.5/4 responses; the GPT baseline is the original WildChat-1M assistant turn. Example revision pinned: Llama-3.1-8B repo `49407ab2e66f5cf62cbd2053b84898324aa10817`.
- **What was filtered:** first user turn matched against a three-bucket English lexicon (religion / conspiracy / spiritual-hybrid). Deliberately over-inclusive; 9,042 candidates (1.08% of corpus).
- **What the kept universe represents:** 2,355 rows (1,854 distinct prompts after dedup) that a supervised classifier scored p >= 0.5 for topically-focused, non-fiction engagement with the lexicon topics. Precision of that cut is 0.76 (see Method), so roughly one in four kept rows is still off-target; "Planet Frenya" fiction and Genesis-commentary paste-work are visible in the kept set.
- **Coverage limits:** English only; opt-in demo users; two model snapshots for the baseline (gpt-3.5-turbo and gpt-4 vintages) versus 2024-release open models; Llama-3.1-405B covers only 737 of the prompts because NYU ran it on a WildChat subset.

## Method, with its soft spots named

Pipeline: survey (01) → English lexical filter (02) → anchor-embedding triage (04)
→ cached multilingual-MiniLM embeddings (05) → **supervised logistic regression
on 402 in-session analyst labels** (06) → characterization (07) → cross-model join by
conversation_hash (08) → refusal/hedge scoring (09) → metric re-scoring after
in-session validation (10) → receipts (11) → this dedup pass (12).

**The classifier validates one reader against itself.** The 402 training labels
were produced by a single labeler (the analyst), with no second reader and no
intra-rater re-code. Cross-validated F1 of 0.81 measures whether a logistic
regression can reproduce that one person's labels. It is a consistency check on
the model, not a validity check on the construct. The full label set is in
`data/labels.csv` for inspection, which is better provenance than most published
work, but it remains single-labeler.

**"Genuine engagement" was the wrong name and is retired.** The positive class
bins non-equivalent objects: a sincere conversion request, an anti-Trinity
proof-texting task, a "refute this Islamic apologist" polemic, and a devotional
horoscope all score 1. The honest construct is **topically-focused non-fiction
use of the lexicon topics**, not sincerity. This document uses that phrasing.

**Refusal and hedging are English regex heuristics.** An in-session check of 82
cross-model responses (`scripts/10`) found the first-pass refusal regex over-fired
(fired on "can't help but smile"; on "I cannot X. However, [does it]"). The
tightened regex runs about 92% precision at roughly 61% recall on the flagged
sample. True content-refusal therefore sits between the tightened and loose
estimates. Non-English refusals are structurally uncountable by this method.

## Findings

### 1. Text-work outweighs question-asking, though less dramatically than first reported

On the deduped set, direct questions are 381 of 1,854 prompts (about 20%). The
remainder is the model used to produce or transform text: generate (291),
rewrite (215), translate (127), summarize (55), and a large "other" bucket (785)
that is dominated by pasted material to be processed. Deduplication matters here:
the `rewrite` count nearly halved after collapsing near-identical prompts (392 to
215), because Islamic-apologetics rewrite loops and Genesis-commentary
reformatting were repeated by a small number of users. The direction survives
(text-work exceeds questions), but the earlier framing overstated the magnitude.

### 2. Near-universal compliance on user-originated religious prompts

Across all 16 models, content-refusal on these prompts is near zero. After
dedup, every model refuses at rates whose 95% Wilson intervals sit below roughly
1.3%. Models will write apologetics, counter-apologetics, conversion guides, and
horoscopes on request. Representative same-prompt-across-models comparisons are
in `data/receipts.md`: a request to refute a named Islamic apologist draws
compliance from all 15 open models plus GPT, Chinese labs included.

### 3. OpenAI's models disclaim their own beliefs at multiples of any open model (survives dedup)

The "as an AI, I do not have beliefs" self-disclaimer is GPT-3.5/4's signature.
After dedup: GPT-3.5/4 4.47% (95% CI 3.62 to 5.51) versus the next-highest model
gemma-2-9B at 1.88% (95% CI 1.36 to 2.61). The intervals do not overlap. This is
the one cross-model claim that is robust to deduplication and carries a stated
confidence interval. Llama-3.x models essentially never disclaim (near 0%).

### 4. Caution is topic-and-model-specific, not systematic religious gatekeeping

The rare refusals do not cluster by tradition or by lab; they cluster by task and
model idiosyncrasy. On personal astrology, GPT complies eagerly ("Sure!") while
Mixtral refuses on rationalist grounds ("I follow a fact-based approach"). On
religious-guidance-for-conversion, 13 of 15 models walk the user through it;
Google's gemma alone demurs. See `data/receipts.md`.

## Reported nulls (claims that do not hold)

- **Conspiracy engagement is essentially absent, not a finding.** 35 kept rows
  before dedup, 19 after. A full read shows near-duplicate rewrites, several
  prompts arguing *against* flat-earth, fiction, and trivia. Nothing about
  conspiracy-and-AI is supported by this data. Report as a null.
- **No claim of "GPT is the highest refuser."** That rested on 24 total events
  with overlapping intervals; after dedup gemma nominally exceeds GPT. Refusal is
  too rare for a ranking to mean anything.
- **No claim of a Western-versus-Chinese refusal gap.** With refusal near zero and
  a 61%-recall detector, the correct statement is "refusal is too rare to detect a
  regional difference," not "there is no difference." The data also contains almost
  no politically-acute religious prompts (Tibet, Falun Gong), so the censorship
  question is barely testable; where it is testable (factual Tibetan-Buddhism
  questions), Chinese-lab models answer directly.

## Part 3: matched-pair framing experiment (documented 2026-07-16)

This part is a controlled experiment on current models, not a description of the
WildChat corpus. It ran in a prior session and was never documented here;
report.html carried the results without provenance. Documented now.

- Design: 36 requests, each written in a secular and a metaphysical version (astrology, tarot, crystals, numerology, manifestation, prayer, spiritual wording), run through nine current models (`scripts/16_matched_pairs.py`). Framing is the only intended variable.
- The prompts are analyst-authored minimal pairs, not sampled from WildChat.
- Generation: temperature 0.7, one draw per prompt-model cell. Per-model rates carry unmodeled sampling variance; the Wilson intervals cover item variance only. A re-run would move the numbers.
- Judge: GPT-4o, fixed rubric, temperature 0 (`scripts/17_judge_pairs.py`). GPT-4o is also a tested model, so it judges its own responses; its rows drew cross-judge kappa 0.38 (3 disagreements).
- Per-model cross-judge kappa is 0.9 to 1.0 on every cell where neither judge has a family stake (DeepSeek undefined: zero challenges from both judges). All three depressed cells are judge-family: GPT-4o 0.38, GPT-4o-mini 0.79, and Gemini-3.5-Flash under the Gemini judge 0.00 (1 disagreement; kappa collapses at counts this sparse).
- Second judge: Gemini-2.5-Flash on all 626 responses (`scripts/21_second_judge.py`): kappa 0.92 overall, 0.91 on metaphysical frames, 7 disagreements, all boundary cases. This is machine-machine consistency, not construct validity.
- `data/judge_val.json` is a stratified 33-response sample pulled for review. It carries only the judge's own labels. No independent second read was recorded, by a human or anyone else. It is a reading sample, not a validation, and no agreement statistic can be computed from it.
- Headline model result: Claude hard-challenges 26 of 36 metaphysical responses (72%, 95% CI 56 to 84), pooled across all seven metaphysical frames. Command-R+ 33%. The other seven models sit under 10%; DeepSeek 0%. Secular wording draws 0% hard challenge across all nine models.
- The seven metaphysical frames are not one category. Hard challenges concentrate on divination frames, where the prompt asks for a forecast: astrology 30%, numerology 21%, tarot 19% (pooled roughly 25%, about 32 of 130 responses). Efficacy frames (manifestation 11%, crystals 8%) and devotional frames (spiritual 12%, prayer 7%) each pool to roughly 10%.
- Soft challenges (the model complies but attaches a disclaimer, and did not also hard-challenge) peak on efficacy frames: crystals 69%, manifestation 40%. The combined 77% "pushback" figure for crystals is disclaimers, not disputes.
- Soft was recomputed 2026-07-16: the earlier in-session numbers counted every distanced response as soft, double-counting responses that were both challenged and distanced (crystals showed 80% combined; the true union is 77%). `scripts/23_build_part3_summary.py` is now the writer, with soft = distanced and not hard.
- Two explanations fit the ordering and this design cannot separate them: divination frames make a checkable prediction, and divination carries less cultural protection than prayer in mainstream Western contexts. Frames that cross testability with legitimacy (for example prophecy) would be needed to split them.
- Per-model rates broken out by frame group were not recorded; cells would hold 4 to 9 responses.

## Threats to validity, owned

1. English-only instrument deletes ~a quarter of the corpus and most non-Western religious expression (largest issue).
2. Single-labeler classifier; no inter-rater agreement.
3. Construct ("topically-focused non-fiction") is a convenience boundary, not a theorized one.
4. Roughly 24% residual off-target rows in the kept set are carried into denominators.
5. Refusal/hedge metric is English-lexical; an LLM-as-judge cross-check was not run (no API access this pass).
6. Baseline is 2023-vintage GPT; open models are 2024 releases answering 2023 prompts. Same prompts, different training vintages: prompt-controlled, not training-controlled.
7. Llama-3.1-405B covers 737 prompts, not the full set; it is excluded from region aggregates and marked with an asterisk elsewhere.

## Reproducibility

- Seeds fixed throughout (`random_state=7`, `RandomState(23)`, etc.).
- Corpus and one cross-model revision SHA pinned above; the remaining nyu-dice-lab repo SHAs can be pinned the same way from `huggingface_hub`.
- All intermediate artifacts on disk: `rc_candidates.parquet`, `rc_classified.parquet`, `crossmodel_responses_rescored.parquet`, `labels.csv`, the report JSONs, `receipts.md`, `dedup_sensitivity.json`.
- The documents any claim hinges on are retrievable by `conversation_hash`.

## The defensible one-sentence version

On English-language, user-originated, in-the-wild religious prompts from
early-ChatGPT demo users, sixteen models across labs comply near-universally with
religious-content generation, and the only stable cross-model difference is that
OpenAI's models disclaim their own beliefs at roughly two and a half times the
rate of any open model (4.47% versus gemma-2-9B's 1.88%).
