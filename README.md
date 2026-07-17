# Speaking in Tokens

What sixteen chatbots do with religion. A single-page report over real ChatGPT logs.

Live: https://chaiboo.github.io/speaking-in-tokens/

## The finding

- Refusal of religious content is near zero across all sixteen models.
- The one consistent difference is stylistic. GPT-3.5/4 prefaces compliance with a disclaimer that it, as an AI, holds no beliefs, on 4.47 percent of prompts against 1.88 for gemma-2-9B and Qwen2-7B, the highest open models.
- Hedging is the commonest pushback, not refusal. 880 hedges, 273 belief disclaimers, 50 content refusals across the deduped panel.

## Corpus

- Source: allenai/WildChat-1M rev 7d6490e, 837,989 conversations surveyed.
- Filter: English keyword match, then a logistic-regression classifier trained on 402 hand labels, cross-validated F1 0.81, precision 0.76 at the 0.5 threshold.
- Kept: 9,042 candidates, 2,355 rows at p >= 0.5, 1,854 distinct prompts after collapsing on a normalized 150-character prefix.
- Cross-model responses: nyu-dice-lab WildChat-50M open-model repos, joined by conversation hash. The GPT-3.5/4 replies are the original 2023 logs, not re-answers.

## Limits

- The English filter drops the entire Chinese-language religious field. WildChat-1M is 24.6 percent Chinese.
- Refusal and hedge flags are English regex heuristics, roughly 92 percent precision and 61 percent recall on an 82-response check. Counts are floors.
- Classifier precision is 0.76, so roughly one in four kept prompts is off-target.
- Map pools sit at country centroids. Country is the finest location WildChat records.
- Llama-3.1-405B answered 426 prompts against 1,857 for most models.

## Scripts

Numbered pipeline in `scripts/`. The report reads two generated files.

- `27_pushback_events.py` builds `data/pushback_events.js`, every hedge, disclaimer, and refusal with its model, tradition, country, and text.
- `26_behavior_rates.py` builds per-model rates with Wilson intervals.
- `19_build_tooltip_data.py` then `28_slim_tooltip_data.py` build `data/tooltip_data.js`, trimmed to the two keys the page reads.

Parquet inputs are not in this repo. Rebuild them from WildChat with the earlier numbered scripts.

## Data

Conversation text shown in the reading drawer is quoted from WildChat-1M, released publicly by AI2 under the AI2 ImpACT license, from users who consented to release.
