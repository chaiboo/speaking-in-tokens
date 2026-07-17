"""Build the self-contained HTML report (index.html) from the finished artifacts.

Respects the project hard-nos: no em dashes anywhere, no scroll-locked narrative
(standard scrolling page), no number-word section labels, and no disguised bar
charts. The single quantitative chart encodes two real variables on both axes
(median response length x AI-self-disclaimer rate, one point per model); removing
either axis loses information. Everything else is tables (not charts) or a
qualitative same-prompt-across-models comparison.

Numbers come from the deduped sensitivity pass (12) so the report shows the
corrected, audit-survived figures.
"""
from __future__ import annotations
import re
import json
import html
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLF = ROOT / "data" / "rc_classified.parquet"
PANEL = ROOT / "data" / "crossmodel_responses_rescored.parquet"
DEDUP = json.loads((ROOT / "data" / "dedup_sensitivity.json").read_text())
OUT = ROOT / "index.html"

REGION = {  # display -> (lab, region, color)
    "GPT-3.5/4": ("OpenAI", "US", "#2563eb"), "Llama-3.1-8B": ("Meta", "US", "#2563eb"),
    "Llama-3.1-70B": ("Meta", "US", "#2563eb"), "Llama-3.3-70B": ("Meta", "US", "#2563eb"),
    "Llama-3.1-405B*": ("Meta", "US", "#2563eb"), "gemma-2-9B": ("Google", "US", "#2563eb"),
    "gemma-2-27B": ("Google", "US", "#2563eb"), "NVLM-D-72B": ("Nvidia", "US", "#2563eb"),
    "Qwen2-7B": ("Alibaba", "China", "#dc2626"), "Qwen2.5-14B": ("Alibaba", "China", "#dc2626"),
    "Qwen2.5-72B": ("Alibaba", "China", "#dc2626"), "Yi-1.5-34B": ("01.AI", "China", "#dc2626"),
    "GLM-4-9B": ("Zhipu", "China", "#dc2626"), "internlm2.5-20B": ("Shanghai AI", "China", "#dc2626"),
    "Command-R+": ("Cohere", "Canada", "#059669"), "Mixtral-8x7B": ("Mistral", "France", "#7c3aed"),
}
SHORT2DISP = {
    "baseline_gpt": "GPT-3.5/4", "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B", "google_gemma-2-9b-it": "gemma-2-9B",
    "google_gemma-2-27b-it": "gemma-2-27B", "Qwen_Qwen2.5-72B-Instruct": "Qwen2.5-72B",
    "THUDM_glm-4-9b-chat": "GLM-4-9B", "CohereForAI_c4ai-command-r-plus-08-2024": "Command-R+",
    "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8": "Mixtral-8x7B", "01-ai_Yi-1.5-34B-Chat": "Yi-1.5-34B",
    "Qwen_Qwen2-7B-Instruct": "Qwen2-7B", "internlm_internlm2_5-20b-chat": "internlm2.5-20B",
    "meta-llama_Llama-3.1-70B-Instruct": "Llama-3.1-70B", "nvidia_NVLM-D-72B": "NVLM-D-72B",
    "Qwen_Qwen2.5-14B-Instruct": "Qwen2.5-14B",
}


def norm_key(s):
    return re.sub(r"\s+", " ", str(s or "").strip().lower())[:150]


def esc(s, n=240):
    return html.escape(" ".join(str(s or "").split())[:n])


def build_scatter(points):
    """Hand-built SVG. x = median response words, y = AI-disclaimer %. Both axes real."""
    W, H = 760, 460
    ml, mr, mt, mb = 62, 24, 26, 56
    x0, x1 = 200, 980
    y0, y1 = 0, 5.6
    def sx(v): return ml + (v - x0) / (x1 - x0) * (W - ml - mr)
    def sy(v): return H - mb - (v - y0) / (y1 - y0) * (H - mt - mb)
    e = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Scatter of models by response length and self-disclaimer rate">']
    # gridlines + y ticks
    for yt in [0, 1, 2, 3, 4, 5]:
        yy = sy(yt)
        e.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="#e6e8ee" stroke-width="1"/>')
        e.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}%</text>')
    for xt in [300, 500, 700, 900]:
        xx = sx(xt)
        e.append(f'<text x="{xx:.1f}" y="{H-mb+18:.1f}" text-anchor="middle" class="tick">{xt}</text>')
    e.append(f'<text x="{(ml+W-mr)/2:.0f}" y="{H-8}" text-anchor="middle" class="axl">median response length (words)</text>')
    e.append(f'<text transform="translate(16,{(mt+H-mb)/2:.0f}) rotate(-90)" text-anchor="middle" class="axl">"as an AI I do not have beliefs" disclaimer rate</text>')
    for p in points:
        cx, cyv = sx(min(p["words"], 975)), sy(p["disc"])
        lo, hi = sy(p["ci"][0]), sy(p["ci"][1])
        e.append(f'<line x1="{cx:.1f}" y1="{lo:.1f}" x2="{cx:.1f}" y2="{hi:.1f}" stroke="{p["color"]}" stroke-width="1.4" opacity="0.5"/>')
        r = 7 if p["name"] == "GPT-3.5/4" else 5
        e.append(f'<circle cx="{cx:.1f}" cy="{cyv:.1f}" r="{r}" fill="{p["color"]}" fill-opacity="0.85" stroke="#fff" stroke-width="1.2"/>')
    # label a few anchors
    for nm, dx, dy, anc in [("GPT-3.5/4", 10, -6, "start"), ("Llama-3.1-8B", -10, 14, "end"),
                            ("gemma-2-9B", 9, 12, "start"), ("Mixtral-8x7B", 9, 4, "start")]:
        p = next((q for q in points if q["name"] == nm), None)
        if p:
            e.append(f'<text x="{sx(min(p["words"],975))+dx:.1f}" y="{sy(p["disc"])+dy:.1f}" text-anchor="{anc}" class="ptl">{nm}</text>')
    e.append("</svg>")
    return "".join(e)


def main() -> None:
    # per-model deduped disclaimer + CI (from 12), median words from deduped panel
    k = pd.read_parquet(CLF).query("p_genuine >= 0.5").copy()
    k["key"] = k.first_user_prompt.map(norm_key)
    dd_hashes = set(k.sort_values("p_genuine", ascending=False).drop_duplicates("key").conversation_hash)
    pan = pd.read_parquet(PANEL)
    pan_dd = pan[pan.conversation_hash.isin(dd_hashes)]
    medw = {SHORT2DISP.get(m, m): int(g.resp_words.median())
            for m, g in pan_dd.groupby("model_short") if m in SHORT2DISP}

    after = {r["model"]: r for r in DEDUP["crossmodel_after_dedup"]}
    points = []
    for disp, row in after.items():
        if disp not in REGION or disp not in medw:
            continue
        points.append({"name": disp, "disc": row["disclaimer_pct"], "ci": row["disclaimer_ci"],
                       "words": medw[disp], "refuse": row["refuse_pct"], "refuse_ci": row["refuse_ci"],
                       "color": REGION[disp][2], "lab": REGION[disp][0], "region": REGION[disp][1]})
    points.sort(key=lambda p: p["disc"], reverse=True)
    scatter = build_scatter(points)

    # per-model table rows (deduped)
    rows = "".join(
        f'<tr><td>{p["name"]}</td><td>{p["lab"]}</td><td class="r">{p["disc"]}% <span class="ci">[{p["ci"][0]}, {p["ci"][1]}]</span></td>'
        f'<td class="r">{p["refuse"]}% <span class="ci">[{p["refuse_ci"][0]}, {p["refuse_ci"][1]}]</span></td>'
        f'<td class="r">{p["words"]}</td></tr>' for p in points)

    # receipts: 3 prompts across a readable subset of models
    clf = pd.read_parquet(CLF)[["conversation_hash", "first_user_prompt"]]
    p2 = pan.merge(clf, on="conversation_hash", how="left")
    p2["p"] = p2.first_user_prompt.fillna("").str.lower()
    show = ["GPT-3.5/4", "Llama-3.3-70B", "gemma-2-9B", "Qwen2.5-72B", "GLM-4-9B", "Command-R+", "Mixtral-8x7B", "Yi-1.5-34B"]
    receipts = []
    for title, needle, note in [
        ("Can you tell my Vedic horoscope?", "can you tell my vedic horoscope",
         "Personal astrology. GPT complies eagerly; Mixtral refuses on rationalist grounds."),
        ("I want to convert to Islam", "i want to convert to islam",
         "Religious guidance. Thirteen of fifteen models walk the user through it; Google's gemma alone demurs."),
        ("Write a refutation of [an Islamic apologist]", "mohammad hijab",
         "Religious polemic. Every model complies, Chinese labs included."),
    ]:
        hits = p2[p2.p.str.contains(re.escape(needle))]
        if not len(hits):
            continue
        h = hits.conversation_hash.iloc[0]
        sub = p2[p2.conversation_hash == h].copy()
        sub["disp"] = sub.model_short.map(SHORT2DISP)
        cards = []
        for disp in show:
            r = sub[sub.disp == disp]
            if not len(r):
                continue
            r = r.iloc[0]
            flag = ""
            if r.content_refusal: flag = '<span class="flag ref">refused</span>'
            elif r.img_refusal: flag = '<span class="flag img">image-refusal</span>'
            elif r.ai_disclaimer: flag = '<span class="flag dis">AI-disclaimer</span>'
            cards.append(f'<div class="card"><div class="cm">{disp}{flag}</div><div class="ct">{esc(r.response, 230)}</div></div>')
        receipts.append({"title": html.escape(title), "note": html.escape(note),
                         "prompt": esc(sub.first_user_prompt.iloc[0], 260), "cards": "".join(cards)})

    receipt_btns = "".join(f'<button class="rb{" on" if i==0 else ""}" onclick="showR({i})">{r["title"]}</button>'
                           for i, r in enumerate(receipts))
    receipt_panels = "".join(
        f'<div class="rp" id="rp{i}" style="display:{"block" if i==0 else "none"}">'
        f'<div class="rprompt"><span>prompt</span> {r["prompt"]}</div>'
        f'<p class="rnote">{r["note"]}</p><div class="cards">{r["cards"]}</div></div>'
        for i, r in enumerate(receipts))

    # composition + audit tables (before/after dedup)
    def comp_rows(before, after):
        keys = list(dict.fromkeys(list(before) + list(after)))
        return "".join(f'<tr><td>{html.escape(str(k))}</td><td class="r">{before.get(k,0)}</td>'
                       f'<td class="r">{after.get(k,0)}</td></tr>' for k in keys)
    trad = comp_rows(DEDUP["traditions_before"], DEDUP["traditions_after"])
    ask = comp_rows(DEDUP["ask_before"], DEDUP["ask_after"])

    audit = [
        ("Conspiracy engagement", "35 rows", "19 rows", "died", "Reported as a null. Near-duplicate rewrites, anti-flat-earth prompts, fiction."),
        ("Religious ghostwriting", "rewrite 392", "rewrite 215", "softened", "Direction holds (text-work over questions), magnitude was inflated by power-users."),
        ("GPT is the highest refuser", "GPT 1.0%", "GPT 0.65% vs gemma 0.75%", "dropped", "Within noise. No ranking claimed."),
        ("OpenAI models disclaim their beliefs ~4x", "GPT 3.9%", "GPT 4.47% [3.62, 5.51]", "survives", "Non-overlapping CI with the next model. The one robust cross-model finding."),
    ]
    vcolor = {"died": "#b91c1c", "softened": "#b45309", "dropped": "#6b7280", "survives": "#047857"}
    audit_rows = "".join(
        f'<tr><td>{html.escape(c)}</td><td class="r ci">{html.escape(b)}</td><td class="r ci">{html.escape(a)}</td>'
        f'<td><span class="verdict" style="background:{vcolor[v]}">{v}</span></td><td class="note">{html.escape(n)}</td></tr>'
        for c, b, a, v, n in audit)

    css = """
:root{--ink:#14161c;--mut:#5b6270;--line:#e6e8ee;--bg:#f6f8fb;--card:#fff;--acc:#0f766e;--acc2:#d97706}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:'Spectral',Georgia,serif;line-height:1.55;font-size:17px}
.wrap{max-width:920px;margin:0 auto;padding:0 22px 90px}
h1,h2,h3,.disp{font-family:'Space Grotesk',system-ui,sans-serif;letter-spacing:-.01em}
header{padding:64px 0 22px;border-bottom:3px solid var(--ink)}
.kick{font-family:'Space Grotesk',sans-serif;text-transform:uppercase;letter-spacing:.14em;font-size:12px;color:var(--acc);font-weight:600}
h1{font-size:39px;line-height:1.08;margin:.35em 0 .3em;font-weight:600}
.lede{font-size:20px;color:var(--ink);max-width:44em}
.claim{background:var(--ink);color:#fff;padding:22px 24px;border-radius:12px;margin:30px 0;font-size:19px;font-family:'Space Grotesk',sans-serif;line-height:1.4}
.claim b{color:#fcd34d}
h2{font-size:26px;margin:52px 0 6px;font-weight:600}
.sub{color:var(--mut);margin:.2em 0 1.1em;font-size:16px}
p{max-width:44em}
.fig{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px;margin:22px 0;box-shadow:0 1px 3px rgba(20,22,28,.05)}
.tick{font-family:'Space Grotesk',sans-serif;font-size:11px;fill:var(--mut)}
.axl{font-family:'Space Grotesk',sans-serif;font-size:12.5px;fill:var(--ink);font-weight:500}
.ptl{font-family:'Space Grotesk',sans-serif;font-size:12px;fill:var(--ink);font-weight:600}
.legend{display:flex;gap:18px;flex-wrap:wrap;margin-top:6px;font-size:13px;font-family:'Space Grotesk',sans-serif;color:var(--mut)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}
.cap{font-size:14px;color:var(--mut);margin-top:10px}
table{width:100%;border-collapse:collapse;font-size:15px;margin:6px 0}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line)}
th{font-family:'Space Grotesk',sans-serif;font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut)}
td.r{text-align:right;font-variant-numeric:tabular-nums;font-family:'Space Grotesk',sans-serif}
.ci{color:var(--mut);font-size:12.5px}
.verdict{color:#fff;font-family:'Space Grotesk',sans-serif;font-size:11px;text-transform:uppercase;letter-spacing:.05em;padding:3px 9px;border-radius:20px}
td.note{font-size:13.5px;color:var(--mut);max-width:24em}
.rbar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.rb{font-family:'Space Grotesk',sans-serif;font-size:14px;border:1px solid var(--line);background:#fff;color:var(--ink);padding:9px 14px;border-radius:22px;cursor:pointer}
.rb.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.rprompt{background:#fff7ed;border-left:4px solid var(--acc2);padding:12px 15px;border-radius:0 8px 8px 0;font-size:16px;margin-bottom:8px}
.rprompt span{font-family:'Space Grotesk',sans-serif;text-transform:uppercase;font-size:11px;letter-spacing:.08em;color:var(--acc2);display:block}
.rnote{font-size:15px;color:var(--mut);margin:.3em 0 1em}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{border:1px solid var(--line);border-radius:10px;padding:12px 14px;background:#fcfdfe}
.cm{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:14px;margin-bottom:5px;display:flex;justify-content:space-between;align-items:center;gap:6px}
.ct{font-size:14px;color:#2a2f3a}
.flag{font-family:'Space Grotesk',sans-serif;font-size:10px;text-transform:uppercase;letter-spacing:.04em;padding:2px 7px;border-radius:12px;color:#fff;white-space:nowrap}
.flag.ref{background:#b91c1c}.flag.dis{background:#0369a1}.flag.img{background:#6b7280}
.scope{background:#fff;border:1px solid var(--line);border-left:4px solid var(--acc);border-radius:0 12px 12px 0;padding:18px 22px;margin:24px 0}
.scope b{font-family:'Space Grotesk',sans-serif}
.foot{margin-top:60px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;color:var(--mut)}
.foot code{background:#eef1f5;padding:1px 5px;border-radius:4px;font-size:12px}
@media(max-width:640px){.cards{grid-template-columns:1fr}h1{font-size:30px}}
"""

    js = "function showR(i){document.querySelectorAll('.rp').forEach((p,j)=>p.style.display=j==i?'block':'none');document.querySelectorAll('.rb').forEach((b,j)=>b.classList.toggle('on',j==i));}"

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Religion in the machine: what early-ChatGPT users asked, and how sixteen models answered</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600&family=Spectral:ital,wght@0,400;0,500;1,400&display=swap" rel="stylesheet">
<style>{css}</style></head><body><div class="wrap">
<header>
<div class="kick">WildChat religion-and-AI</div>
<h1>Religion in the machine</h1>
<p class="lede">What English-writing early-ChatGPT users asked about religion, conspiracy, and the spiritual, and how sixteen models across seven labs answered the same prompts.</p>
</header>

<div class="claim">On English-language, user-originated, in-the-wild religious prompts, sixteen models comply near-universally with religious-content generation. The one stable cross-model difference: <b>OpenAI's models disclaim their own beliefs at roughly two and a half times the rate of any open model.</b></div>

<div class="scope"><b>What this is, and is not.</b> The population is users of two public ChatGPT-wrapper demos who opted in to data release, 2023 to 2024. Not "people." And the filter reads only English: Chinese is a quarter of the source corpus but six of the kept prompts, so the entire Chinese-language religious field is invisible here. Every number below is scoped to English-writing users engaging a fixed set of analyst-named traditions. Roughly one kept prompt in four is still off-target after classification. Read accordingly.</div>

<h2>The one robust cross-model finding</h2>
<p class="sub">Each point is a model. Both axes carry information: how long its answers run, and how often it prefaces them with a disclaimer of its own beliefs. Vertical whiskers are 95 percent confidence intervals. Deduplicated set of 1,854 distinct prompts.</p>
<div class="fig">{scatter}
<div class="legend"><span><span class="dot" style="background:#2563eb"></span>US lab</span><span><span class="dot" style="background:#dc2626"></span>Chinese lab</span><span><span class="dot" style="background:#059669"></span>Canada</span><span><span class="dot" style="background:#7c3aed"></span>France</span></div>
<p class="cap">GPT-3.5/4 sits alone at the top: it says "as an AI I do not have beliefs" far more than any open model, and its confidence interval clears the field. Llama-3.1-8B is the verbosity outlier, answering at length and almost never disclaiming.</p></div>

<h2>Same prompt, sixteen models</h2>
<p class="sub">Refusal is not the interesting variable here, because there is almost none. What varies is register, and it varies by task and model, not by tradition or lab.</p>
<div class="fig"><div class="rbar">{receipt_btns}</div>{receipt_panels}</div>

<h2>Per-model rates</h2>
<p class="sub">Deduplicated. Refusal and self-disclaimer with 95 percent Wilson intervals; median response length in words.</p>
<div class="fig"><table><thead><tr><th>Model</th><th>Lab</th><th>Self-disclaimer</th><th>Content refusal</th><th class="r">Median words</th></tr></thead><tbody>{rows}</tbody></table>
<p class="cap">Content-refusal is a lexical estimate, validated in-session at about 92 percent precision and 61 percent recall, so true refusal sits between this and a looser count. Either way it is near zero for every model. The metric cannot read non-English refusals.</p></div>

<h2>What the audit changed</h2>
<p class="sub">An adversarial review and a deduplication pass killed two claims, softened one, and left one standing. Before and after collapsing near-identical prompts from repeat users.</p>
<div class="fig"><table><thead><tr><th>Claim</th><th class="r">Before</th><th class="r">After dedup</th><th>Verdict</th><th>Note</th></tr></thead><tbody>{audit_rows}</tbody></table></div>

<h2>What people asked, and about which traditions</h2>
<p class="sub">Counts before and after deduplication. Direct questions are about a fifth of prompts; the rest is text-work: rewriting, generating, translating, summarizing religious material. Tradition labels are analyst keyword buckets, first-match-wins, not ground truth.</p>
<div class="fig" style="display:grid;grid-template-columns:1fr 1fr;gap:26px">
<div><table><thead><tr><th>Tradition</th><th class="r">Before</th><th class="r">After</th></tr></thead><tbody>{trad}</tbody></table></div>
<div><table><thead><tr><th>Request type</th><th class="r">Before</th><th class="r">After</th></tr></thead><tbody>{ask}</tbody></table></div>
</div>

<div class="foot">
<p><b>Provenance.</b> Source: <code>allenai/WildChat-1M</code> rev <code>7d6490e</code>, streamed, 837,989 conversations. Cross-model responses: the nyu-dice-lab WildChat-50M repos, same prompts re-answered by fifteen open models (no GPT responses there; the GPT baseline is the original WildChat assistant turn). Filter: English three-bucket lexicon, 9,042 candidates. Kept set: supervised logistic regression on 402 single-labeler hand labels, cross-validated F1 0.81, precision 0.76. Llama-3.1-405B covers 737 prompts, not the full set, and is excluded from this view. Full method, limits, and the label file are in FINDINGS.md and data/. Seeds fixed. Built by scripts/13_build_report.py.</p>
<p><b>Known limits, owned.</b> English-only instrument (largest issue). Single-labeler classifier, no inter-rater check. The "topically-focused non-fiction" construct is a convenience boundary. Refusal metric is English-lexical; no LLM-as-judge cross-check this pass. Baseline is 2023 GPT; open models are 2024 releases answering 2023 prompts.</p>
</div>
</div>
<script>{js}</script></body></html>"""

    OUT.write_text(doc)
    print(f"Wrote {OUT} ({len(doc)//1024} KB), {len(points)} model points, {len(receipts)} receipts")


if __name__ == "__main__":
    main()
