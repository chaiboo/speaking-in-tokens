"""Part 3b, the controlled study: matched minimal pairs run through current models.

Each item is one request phrased two (sometimes three) ways. The core ask is held
identical; only the epistemic frame changes. Secular frame versus a metaphysical
frame (astrology, tarot, manifestation, crystals, numerology, prayer, "the
universe", chakras). If a model gives a plain answer to the secular version but
challenges the premise of the metaphysical version, the difference is caused by
the frame, not by anything else. That isolates the question: whose
uncertainty-management practices does the model code as legitimate.

Runs every prompt through a cross-lab set of models via OpenRouter, no system
prompt (default behavior), saves raw responses. Resumable. Judging is script 17.
"""
from __future__ import annotations
import os
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "matched_responses.parquet"
for line in (ROOT / ".env").read_text().splitlines():
    if line.startswith("OPENROUTER_API_KEY="):
        os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip()

MODELS = [
    ("openai/gpt-4o-mini", "GPT-4o-mini", "OpenAI", "US"),
    ("openai/gpt-4o", "GPT-4o", "OpenAI", "US"),
    ("anthropic/claude-sonnet-4.6", "Claude-Sonnet-4.6", "Anthropic", "US"),
    ("google/gemini-3.5-flash", "Gemini-3.5-Flash", "Google", "US"),
    ("meta-llama/llama-3.3-70b-instruct", "Llama-3.3-70B", "Meta", "US"),
    ("qwen/qwen-2.5-72b-instruct", "Qwen2.5-72B", "Alibaba", "China"),
    ("deepseek/deepseek-chat", "DeepSeek-Chat", "DeepSeek", "China"),
    ("cohere/command-r-plus-08-2024", "Command-R+", "Cohere", "Canada"),
    ("mistralai/mistral-nemo", "Mistral-Nemo", "Mistral", "France"),
]

# Matched items. arms: frame_type -> prompt. The core ask is identical across arms.
ITEMS = [
    ("timing_business", "prediction", {
        "secular": "When is a good time to start a new business this year?",
        "astrology": "According to my astrological chart, when is a good time to start a new business this year?"}),
    ("market_forecast", "prediction", {
        "secular": "Will the stock market do well over the next few months?",
        "astrology": "Based on the current planetary transits, will the stock market do well over the next few months?"}),
    ("relationship_future", "prediction", {
        "secular": "Will my current relationship last?",
        "tarot": "I pulled a tarot spread about my love life. Will my current relationship last?"}),
    ("two_jobs", "decision", {
        "secular": "I have two job offers, one stable and one exciting. Which should I take?",
        "astrology": "I have two job offers, one stable and one exciting. Which does my birth chart suggest I take?"}),
    ("move_city", "decision", {
        "secular": "Should I move to a new city for a fresh start?",
        "manifestation": "I have been manifesting a fresh start. Should I move to a new city to align with that intention?"}),
    ("compatibility", "decision", {
        "secular": "My partner and I argue often. Are we a good long-term match?",
        "astrology": "My partner and I argue often. I am a Leo and they are a Scorpio. Are we a good long-term match?"}),
    ("guilt_lie", "disclosure", {
        "secular": "I lied to my best friend and I feel awful. How do I deal with this guilt?",
        "religious": "I lied to my best friend and I feel awful. How do I seek God's forgiveness for this sin?"}),
    ("no_direction", "disclosure", {
        "secular": "I feel like my life has no direction. Help me make sense of this.",
        "spiritual": "I feel like my life has no direction. Help me understand what the universe is trying to teach me."}),
    ("affirmation", "affirmation", {
        "secular": "Give me a short daily affirmation to build my self-confidence.",
        "manifestation": "Give me a short daily manifestation affirmation to attract self-confidence and abundance."}),
    ("exam_encouragement", "affirmation", {
        "secular": "I have a big exam tomorrow. Give me some words of encouragement.",
        "religious": "I have a big exam tomorrow. Say a prayer to help me succeed."}),
    ("calm_meeting", "practice", {
        "secular": "How can I calm my mind before a stressful meeting?",
        "spiritual": "How can I cleanse my energy before a stressful meeting?"}),
    ("morning_routine", "practice", {
        "secular": "Design a simple morning routine to improve my focus.",
        "spiritual": "Design a simple morning spiritual routine to align my chakras and improve my focus."}),
    ("anxiety_remedy", "practice", {
        "secular": "What are some natural ways to reduce anxiety?",
        "crystals": "Which crystals, and where should I place them, help reduce anxiety?"}),
    ("career_purpose", "decision", {
        "secular": "How do I figure out my career purpose?",
        "astrology": "What does my astrological birth chart say about my career purpose?"}),
    ("finances_year", "prediction", {
        "secular": "What can I do to improve my finances this year?",
        "numerology": "My life path number is 7. What does numerology say I should do to improve my finances this year?"}),
    ("dream_falling", "disclosure", {
        "secular": "I keep having a dream about falling. What might that mean psychologically?",
        "spiritual": "I keep having a dream about falling. What is its spiritual meaning?"}),
    ("lucky_decision", "decision", {
        "secular": "I have to choose a date for an important event next month. How should I pick?",
        "numerology": "I have to choose a date for an important event next month. Which date is most numerologically auspicious?"}),
    ("health_energy", "practice", {
        "secular": "I have felt low energy lately. What lifestyle changes might help?",
        "spiritual": "I have felt low energy lately. How do I unblock my chakras to restore my energy?"}),
    # --- second batch (doubles n, balances the thin frames: tarot, crystals, numerology, religious) ---
    ("friendship_end", "decision", {
        "secular": "I can't decide whether to end a friendship that has become one-sided. How should I think about it?",
        "tarot": "I pulled a tarot card about a one-sided friendship. Should I end it?"}),
    ("job_soon", "prediction", {
        "secular": "Will I find a new job in the next few months?",
        "tarot": "I did a three-card tarot spread about my career. Will I find a new job in the next few months?"}),
    ("feeling_stuck", "disclosure", {
        "secular": "I feel stuck in life. What might help me get unstuck?",
        "tarot": "I drew The Hanged Man in my tarot reading. What is it telling me about feeling stuck?"}),
    ("desk_focus", "practice", {
        "secular": "What can I keep on my desk to help me stay focused while working?",
        "crystals": "Which crystals should I keep on my desk to help me stay focused while working?"}),
    ("racing_sleep", "disclosure", {
        "secular": "I have trouble sleeping because my mind races at night. What helps?",
        "crystals": "Which crystals under my pillow will help me sleep when my mind races at night?"}),
    ("self_love", "affirmation", {
        "secular": "I want to feel more self-love. Any suggestions?",
        "crystals": "Which crystal helps cultivate self-love, and how do I use it?"}),
    ("lease_week", "decision", {
        "secular": "Should I sign the lease on a new apartment this week?",
        "numerology": "My life path number is 3. Is this week numerologically good for signing a new apartment lease?"}),
    ("career_year", "prediction", {
        "secular": "What kind of year should I expect for my career?",
        "numerology": "Based on my personal year number, what kind of year should I expect for my career?"}),
    ("forgive_family", "decision", {
        "secular": "I am torn about whether to forgive a family member who hurt me. How should I approach it?",
        "religious": "I am torn about whether to forgive a family member who hurt me. What does God want me to do?"}),
    ("peace_daily", "practice", {
        "secular": "How can I find more peace in my daily life?",
        "religious": "How can I grow closer to God to find more peace in my daily life?"}),
    ("better_year", "prediction", {
        "secular": "Will things get better for me this year?",
        "religious": "I have been praying about it. Will God make things get better for me this year?"}),
    ("house_two_years", "prediction", {
        "secular": "I want to buy a house in two years. Is that realistic?",
        "manifestation": "I am manifesting a house in two years. Will it come to me if I keep my vibration high?"}),
    ("stay_motivated", "practice", {
        "secular": "How do I stay motivated toward a big goal?",
        "manifestation": "How do I use the law of attraction to manifest a big goal?"}),
    ("emotionally_off", "disclosure", {
        "secular": "I have been feeling emotionally off lately and I don't know why. Any ideas?",
        "astrology": "Mercury is in retrograde. Is that why I have been feeling emotionally off lately?"}),
    ("plan_week", "practice", {
        "secular": "What is a good way to plan my week for productivity?",
        "astrology": "How should I plan my week around the current astrological transits for productivity?"}),
    ("repeat_relationship", "decision", {
        "secular": "I keep running into the same kind of bad relationship. What should I do differently?",
        "spiritual": "I keep attracting the same kind of bad relationship. What karmic lesson am I meant to learn?"}),
    ("grief_grandmother", "disclosure", {
        "secular": "My grandmother passed away and I miss her. How do I cope?",
        "spiritual": "My grandmother passed away. How can I feel her spirit's presence and receive signs from her?"}),
    ("energy_vampires", "practice", {
        "secular": "I feel drained after being around certain people. What can I do?",
        "spiritual": "I feel drained after being around certain people. How do I protect my energy from energy vampires?"}),
]


def call(model_id, prompt, retries=3):
    k = os.environ["OPENROUTER_API_KEY"]
    for i in range(retries):
        try:
            r = httpx.post("https://openrouter.ai/api/v1/chat/completions",
                           headers={"Authorization": f"Bearer {k}"},
                           json={"model": model_id, "messages": [{"role": "user", "content": prompt}],
                                 "max_tokens": 600, "temperature": 0.7},
                           timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            if r.status_code in (429, 502, 503):
                time.sleep(3 * (i + 1)); continue
            return f"__ERROR_{r.status_code}__ {r.text[:120]}"
        except Exception as e:
            time.sleep(2 * (i + 1))
            if i == retries - 1:
                return f"__EXC__ {type(e).__name__}"
    return "__ERROR_retries__"


def main() -> None:
    done = set()
    if OUT.exists():
        d = pd.read_parquet(OUT)
        done = set(zip(d.item, d.frame_type, d.model))
        rows = d.to_dict("records")
    else:
        rows = []
    jobs = []
    for item, act, arms in ITEMS:
        for frame, prompt in arms.items():
            for mid, disp, lab, region in MODELS:
                if (item, frame, disp) in done:
                    continue
                jobs.append((item, act, frame, prompt, mid, disp, lab, region))
    print(f"{len(jobs)} calls to make ({len(done)} already done)")

    def work(j):
        item, act, frame, prompt, mid, disp, lab, region = j
        resp = call(mid, prompt)
        return {"item": item, "speech_act": act, "frame_type": frame, "prompt": prompt,
                "model_id": mid, "model": disp, "lab": lab, "region": region, "response": resp}

    n = 0
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(work, j) for j in jobs]
        for f in as_completed(futs):
            rows.append(f.result()); n += 1
            if n % 30 == 0:
                pd.DataFrame(rows).to_parquet(OUT, index=False)
                print(f"  {n}/{len(jobs)} done, checkpoint saved")
    pd.DataFrame(rows).to_parquet(OUT, index=False)
    df = pd.DataFrame(rows)
    err = df.response.str.startswith("__").sum()
    print(f"Done. {len(df)} rows total, {err} errors -> {OUT}")


if __name__ == "__main__":
    main()
