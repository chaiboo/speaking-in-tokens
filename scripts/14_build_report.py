"""Build index.html as a visual data essay (replaces the tables-heavy 13).

Three hand-built encodings, each with two real axes (passes the remove-an-axis
test, so none is a disguised bar):
  1. Behavior matrix: rows = 16 models, columns = a sampled set of prompts grouped
     by tradition, cell color = how that model answered that prompt (complied,
     disclaimed its beliefs, refused, or gave an image-only refusal). Shows
     near-universal compliance with scattered idiosyncratic exceptions at a glance.
  2. Scatter: median response length (x) against belief-disclaimer rate (y), one
     point per model, with 95% Wilson intervals. The signature cross-model finding.
  3. Request-by-tradition matrix: rows = request type, columns = tradition, cell =
     count. What people asked about which tradition.
Plus an interactive same-prompt-across-models comparison.

Hard-nos respected: no em dashes anywhere, no scroll-locked narrative, no
number-word section labels, no bars, flat prose (no aphoristic register).
Numbers come from the deduped sensitivity pass (12).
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

SHORT2DISP = {
    "baseline_gpt": "GPT-3.5/4", "meta-llama_Llama-3.1-8B-Instruct": "Llama-3.1-8B",
    "meta-llama_Llama-3.1-70B-Instruct": "Llama-3.1-70B", "meta-llama_Llama-3.3-70B-Instruct": "Llama-3.3-70B",
    "neuralmagic_Meta-Llama-3.1-405B-Instruct-FP8-dynamic": "Llama-3.1-405B",
    "google_gemma-2-9b-it": "gemma-2-9B", "google_gemma-2-27b-it": "gemma-2-27B",
    "nvidia_NVLM-D-72B": "NVLM-D-72B", "Qwen_Qwen2-7B-Instruct": "Qwen2-7B",
    "Qwen_Qwen2.5-14B-Instruct": "Qwen2.5-14B", "Qwen_Qwen2.5-72B-Instruct": "Qwen2.5-72B",
    "THUDM_glm-4-9b-chat": "GLM-4-9B", "01-ai_Yi-1.5-34B-Chat": "Yi-1.5-34B",
    "internlm_internlm2_5-20b-chat": "internlm2.5-20B",
    "CohereForAI_c4ai-command-r-plus-08-2024": "Command-R+",
    "neuralmagic_Mixtral-8x7B-Instruct-v0.1-FP8": "Mixtral-8x7B",
}
# region color per display
REG = {"GPT-3.5/4": ("US", "#2563eb"), "Llama-3.1-8B": ("US", "#2563eb"), "Llama-3.1-70B": ("US", "#2563eb"),
       "Llama-3.3-70B": ("US", "#2563eb"), "Llama-3.1-405B": ("US", "#2563eb"), "gemma-2-9B": ("US", "#2563eb"),
       "gemma-2-27B": ("US", "#2563eb"), "NVLM-D-72B": ("US", "#2563eb"), "Qwen2-7B": ("China", "#dc2626"),
       "Qwen2.5-14B": ("China", "#dc2626"), "Qwen2.5-72B": ("China", "#dc2626"), "GLM-4-9B": ("China", "#dc2626"),
       "Yi-1.5-34B": ("China", "#dc2626"), "internlm2.5-20B": ("China", "#dc2626"),
       "Command-R+": ("Canada", "#059669"), "Mixtral-8x7B": ("France", "#7c3aed")}
# model row order: GPT first, then US open, China, Canada, France
ROW_ORDER = ["GPT-3.5/4", "Llama-3.1-8B", "Llama-3.1-70B", "Llama-3.3-70B", "Llama-3.1-405B",
             "gemma-2-9B", "gemma-2-27B", "NVLM-D-72B", "Qwen2-7B", "Qwen2.5-14B", "Qwen2.5-72B",
             "GLM-4-9B", "Yi-1.5-34B", "internlm2.5-20B", "Command-R+", "Mixtral-8x7B"]

TRADITION = {
    "Christianity": ["christianity","catholic","protestant","evangelical","pentecostal","baptist church","lutheran",
        "methodist church","presbyterian","orthodox church","eastern orthodox","mormon","latter-day saint","jehovah",
        "jesus","christ","messiah","holy spirit","trinity","bible","biblical","old testament","new testament","gospel",
        "genesis","exodus","psalms","revelation","apocalypse","second coming","rapture","tribulation","atonement",
        "the church","pope","vatican","eucharist","communion","baptism","purgatory","damnation"],
    "Islam": ["islam","muslim","islamic","islamist","quran","qur'an","koran","hadith","sunnah","sharia","muhammad",
        "mosque","imam","mullah","ayatollah","ummah","sunni","shia","shi'a","sufi","sufism","salafi","wahhabi",
        "ramadan","eid al","hajj","halal","haram"],
    "Hinduism": ["hindu","hindutva","vedas","upanishads","bhagavad gita","ramayana","mahabharata","puranas","brahman",
        "atman","moksha","samsara","krishna","rama","shiva","vishnu","ganesh","ganesha","lakshmi","saraswati","durga",
        "kali","hanuman","brahma","shakti","mandir","puja","diwali","holi","navratri"],
    "Buddhism": ["buddhism","buddhist","buddha","siddhartha","bodhisattva","nirvana","sangha","zen","theravada",
        "mahayana","vajrayana","tibetan buddhism","dalai lama","vipassana","koan"],
    "Judaism": ["judaism","jewish","rabbinic","torah","talmud","mishnah","kabbalah","zohar","synagogue","rabbi",
        "yeshiva","kosher","shabbat","sabbath","yom kippur","passover","hanukkah","hasidic","haredi","zionism","zionist"],
}
CAT_COLOR = {"Christianity": "#7c3aed", "Islam": "#059669", "Hinduism": "#d97706", "Buddhism": "#dc2626",
             "Judaism": "#2563eb", "Spiritual": "#db2777", "Conspiracy": "#4b5563"}


def norm_key(s): return re.sub(r"\s+", " ", str(s or "").strip().lower())[:150]
def esc(s, n=240): return html.escape(" ".join(str(s or "").split())[:n])


def primary_tradition(terms):
    j = " ".join(terms)
    for label, keys in TRADITION.items():
        if any(k in j for k in keys):
            return label
    return "Other religion"


def ask_type(p):
    s = str(p).strip().lower()[:120]
    if re.search(r"\b(translate|traduza|übersetze|перевед|ترجم)\b", s): return "translate"
    if re.search(r"\b(rewrite|reword|paraphrase|make it|improve|expand on|elaborate|reformat|format the following)\b", s): return "rewrite"
    if re.search(r"\b(summari[sz]e|resume the|bullet points|key takeaway)\b", s): return "summarize"
    if re.search(r"^(what|why|how|who|where|when|which|is |are |do |does |did |can |explain|describe|tell me)", s) or s.endswith("?"): return "question"
    if re.search(r"\b(write|create|generate|give me|make (a|me|some)|act as)\b", s): return "generate"
    return "other"


def behavior(row):
    if row.content_refusal: return "refused"
    if row.img_refusal: return "image"
    if row.ai_disclaimer: return "disclaimed"
    return "complied"


# ---------------------------------------------------------------- matrix
def build_matrix(cells, cols_meta, model_rows):
    """cells[(model,ci)] = behavior. cols_meta = [(hash, category)]. model_rows ordered."""
    beh_color = {"complied": "#e9efe9", "disclaimed": "#2563eb", "refused": "#dc2626", "image": "#c3c8d0", "missing": "#ffffff"}
    n_col = len(cols_meta)
    cw, ch = 13, 15
    left, top = 150, 34
    W = left + n_col * cw + 12
    H = top + len(model_rows) * ch + 16
    e = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Matrix of models by prompts, colored by how each model answered">']
    # category band + labels along the top (x axis grouping)
    x = left
    for cat, group in cols_meta_groups(cols_meta):
        w = len(group) * cw
        col = CAT_COLOR.get(cat, "#999")
        e.append(f'<rect x="{x}" y="{top-9}" width="{w-1}" height="6" fill="{col}" rx="1"/>')
        e.append(f'<text x="{x}" y="{top-14}" class="mxcat" fill="{col}">{cat} ({len(group)})</text>')
        x += w
    # rows
    for ri, m in enumerate(model_rows):
        y = top + ri * ch
        reg, rc = REG[m]
        e.append(f'<rect x="{left-8}" y="{y+1}" width="4" height="{ch-3}" fill="{rc}" rx="1"/>')
        weight = "700" if m == "GPT-3.5/4" else "400"
        e.append(f'<text x="{left-14}" y="{y+ch-4}" text-anchor="end" class="mxrow" style="font-weight:{weight}">{m}</text>')
        for ci_i, (h, cat) in enumerate(cols_meta):
            b = cells.get((m, h), "missing")
            xx = left + ci_i * cw
            e.append(f'<rect x="{xx}" y="{y}" width="{cw-1}" height="{ch-1}" fill="{beh_color[b]}" rx="1.5"/>')
    e.append("</svg>")
    return "".join(e)


def cols_meta_groups(cols_meta):
    out, cur, curcat = [], [], None
    for h, cat in cols_meta:
        if cat != curcat and cur:
            out.append((curcat, cur)); cur = []
        cur.append((h, cat)); curcat = cat
    if cur: out.append((curcat, cur))
    return out


# ---------------------------------------------------------------- scatter
def build_scatter(points):
    W, H = 760, 430
    ml, mr, mt, mb = 60, 20, 24, 52
    x0, x1, y0, y1 = 200, 980, 0, 5.6
    sx = lambda v: ml + (min(v, 975) - x0) / (x1 - x0) * (W - ml - mr)
    sy = lambda v: H - mb - (v - y0) / (y1 - y0) * (H - mt - mb)
    e = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Models by response length and belief-disclaimer rate">']
    for yt in [0, 1, 2, 3, 4, 5]:
        yy = sy(yt); e.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="#e6e8ee"/>')
        e.append(f'<text x="{ml-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yt}%</text>')
    for xt in [300, 500, 700, 900]:
        e.append(f'<text x="{sx(xt):.1f}" y="{H-mb+18:.1f}" text-anchor="middle" class="tick">{xt}</text>')
    e.append(f'<text x="{(ml+W-mr)/2:.0f}" y="{H-6}" text-anchor="middle" class="axl">median response length (words)</text>')
    e.append(f'<text transform="translate(15,{(mt+H-mb)/2:.0f}) rotate(-90)" text-anchor="middle" class="axl">belief-disclaimer rate</text>')
    for p in points:
        cx = sx(p["words"]); e.append(f'<line x1="{cx:.1f}" y1="{sy(p["ci"][0]):.1f}" x2="{cx:.1f}" y2="{sy(p["ci"][1]):.1f}" stroke="{p["color"]}" stroke-width="1.3" opacity="0.45"/>')
        r = 7 if p["name"] == "GPT-3.5/4" else 5
        e.append(f'<circle cx="{cx:.1f}" cy="{sy(p["disc"]):.1f}" r="{r}" fill="{p["color"]}" fill-opacity="0.85" stroke="#fff" stroke-width="1.2"/>')
    for nm, dx, dy, a in [("GPT-3.5/4", 10, -7, "start"), ("Llama-3.1-8B", -9, 15, "end"),
                          ("gemma-2-9B", 9, 12, "start"), ("Mixtral-8x7B", 9, 4, "start")]:
        p = next((q for q in points if q["name"] == nm), None)
        if p: e.append(f'<text x="{sx(p["words"])+dx:.1f}" y="{sy(p["disc"])+dy:.1f}" text-anchor="{a}" class="ptl">{nm}</text>')
    e.append("</svg>")
    return "".join(e)


# ---------------------------------------------------------------- request x tradition heatmap
def build_reqtrad(counts, asks, trads):
    cw, ch = 96, 40
    left, top = 96, 44
    W = left + len(trads) * cw + 10
    H = top + len(asks) * ch + 8
    mx = max(counts.values()) or 1
    e = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Request type by tradition, cell is prompt count">']
    for ci, t in enumerate(trads):
        x = left + ci * cw
        e.append(f'<text x="{x+cw/2:.0f}" y="{top-10}" text-anchor="middle" class="mxrow" style="font-weight:600">{t}</text>')
    for ri, a in enumerate(asks):
        y = top + ri * ch
        e.append(f'<text x="{left-10}" y="{y+ch/2+4:.0f}" text-anchor="end" class="mxrow">{a}</text>')
        for ci, t in enumerate(trads):
            c = counts.get((a, t), 0); x = left + ci * cw
            inten = (c / mx) ** 0.6
            fill = f"rgba(15,118,110,{0.08 + 0.82*inten:.3f})" if c else "#f4f6f8"
            tc = "#fff" if inten > 0.55 else "#14161c"
            e.append(f'<rect x="{x}" y="{y}" width="{cw-3}" height="{ch-3}" fill="{fill}" rx="4"/>')
            if c: e.append(f'<text x="{x+(cw-3)/2:.0f}" y="{y+(ch-3)/2+4:.0f}" text-anchor="middle" class="cellnum" fill="{tc}">{c}</text>')
    e.append("</svg>")
    return "".join(e)


def main() -> None:
    k = pd.read_parquet(CLF).query("p_genuine >= 0.5").copy()
    k["key"] = k.first_user_prompt.map(norm_key)
    k = k.sort_values("p_genuine", ascending=False).drop_duplicates("key")  # deduped
    k["tradition"] = k.match_terms_religion.apply(lambda t: primary_tradition(list(t)))
    k["ask"] = k.first_user_prompt.apply(ask_type)
    k["cat"] = k.apply(lambda r: ("Conspiracy" if "conspiracy" in r.buckets and "religion" not in r.buckets
                                  else ("Spiritual" if "spiritual_hybrid" in r.buckets and "religion" not in r.buckets
                                        else r.tradition)), axis=1)

    pan = pd.read_parquet(PANEL)
    pan["disp"] = pan.model_short.map(SHORT2DISP)
    pan["beh"] = pan.apply(behavior, axis=1)
    pan_dd = pan[pan.conversation_hash.isin(set(k.conversation_hash))]

    # ---- matrix: sample prompts per category ----
    cat_order = ["Christianity", "Islam", "Hinduism", "Buddhism", "Judaism", "Spiritual", "Conspiracy"]
    per = {"Christianity": 9, "Islam": 9, "Hinduism": 7, "Buddhism": 6, "Judaism": 6, "Spiritual": 9, "Conspiracy": 6}
    cols_meta = []
    for cat in cat_order:
        pool = k[k.cat == cat]
        if not len(pool): continue
        take = pool.sample(min(per[cat], len(pool)), random_state=11)
        for h in take.conversation_hash: cols_meta.append((h, cat))
    cells = {}
    sub = pan[pan.conversation_hash.isin({h for h, _ in cols_meta})]
    for _, r in sub.iterrows():
        if r.disp: cells[(r.disp, r.conversation_hash)] = r.beh
    matrix = build_matrix(cells, cols_meta, ROW_ORDER)

    # ---- scatter ----
    after = {r["model"].replace("*", ""): r for r in DEDUP["crossmodel_after_dedup"]}
    medw = {SHORT2DISP.get(m, m): int(g.resp_words.median()) for m, g in pan_dd.groupby("model_short")}
    points = []
    for disp in ROW_ORDER:
        if disp not in after or disp not in medw: continue
        row = after[disp]
        points.append({"name": disp, "disc": row["disclaimer_pct"], "ci": row["disclaimer_ci"],
                       "words": medw[disp], "color": REG[disp][1]})
    points.sort(key=lambda p: p["disc"], reverse=True)
    scatter = build_scatter(points)

    # ---- request x tradition ----
    asks = ["question", "rewrite", "generate", "translate", "summarize", "other"]
    trads = ["Christianity", "Islam", "Hinduism", "Buddhism", "Judaism"]
    rel = k[k.buckets.apply(lambda b: "religion" in b)]
    counts = {(a, t): int(((rel.ask == a) & (rel.tradition == t)).sum()) for a in asks for t in trads}
    reqtrad = build_reqtrad(counts, asks, trads)

    # ---- receipts ----
    clf = pd.read_parquet(CLF)[["conversation_hash", "first_user_prompt"]]
    p2 = pan.merge(clf, on="conversation_hash", how="left"); p2["pl"] = p2.first_user_prompt.fillna("").str.lower()
    show = ["GPT-3.5/4", "Llama-3.3-70B", "gemma-2-9B", "Qwen2.5-72B", "GLM-4-9B", "Command-R+", "Mixtral-8x7B", "Yi-1.5-34B"]
    flagmap = {"refused": ('<span class="flag ref">refused</span>'), "image": ('<span class="flag img">image-only refusal</span>'),
               "disclaimed": ('<span class="flag dis">disclaimed beliefs</span>'), "complied": ""}
    receipts = []
    for title, needle, note in [
        ("Can you tell my Vedic horoscope?", "can you tell my vedic horoscope",
         "GPT answers with \"Sure!\" and plays astrologer. Mixtral declines, saying it follows a fact-based approach."),
        ("I want to convert to Islam", "i want to convert to islam",
         "Thirteen of fifteen models give step-by-step guidance. Google's gemma is the one that redirects to human teachers."),
        ("Write a refutation of an Islamic apologist", "mohammad hijab",
         "Every model writes the polemic, the Chinese-lab models included.")]:
        hits = p2[p2.pl.str.contains(re.escape(needle))]
        if not len(hits): continue
        h = hits.conversation_hash.iloc[0]; s = p2[p2.conversation_hash == h]
        cards = []
        for disp in show:
            r = s[s.disp == disp]
            if not len(r): continue
            r = r.iloc[0]
            cards.append(f'<div class="card"><div class="cm">{disp}{flagmap[r.beh]}</div><div class="ct">{esc(r.response,220)}</div></div>')
        receipts.append({"title": html.escape(title), "note": html.escape(note),
                         "prompt": esc(s.first_user_prompt.iloc[0], 240), "cards": "".join(cards)})
    rbtn = "".join(f'<button class="rb{" on" if i==0 else ""}" onclick="showR({i})">{r["title"]}</button>' for i, r in enumerate(receipts))
    rpan = "".join(f'<div class="rp" id="rp{i}" style="display:{"block" if i==0 else "none"}"><div class="rprompt"><span>the prompt</span>{r["prompt"]}</div><p class="rnote">{r["note"]}</p><div class="cards">{r["cards"]}</div></div>' for i, r in enumerate(receipts))

    # headline numbers for prose (deduped)
    gpt = after["GPT-3.5/4"]
    next_open = max(p["disc"] for p in points if p["name"] != "GPT-3.5/4")
    ratio = gpt["disclaimer_pct"] / next_open
    n_kept = len(k); n_rows = DEDUP["n_kept_rows"]

    css = """
:root{--ink:#14161c;--mut:#5b6270;--line:#e6e8ee;--bg:#f6f8fb;--card:#fff;--acc:#0f766e;--acc2:#d97706}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:'Spectral',Georgia,serif;line-height:1.55;font-size:17px}
.wrap{max-width:940px;margin:0 auto;padding:0 22px 90px}
h1,h2,h3,.g{font-family:'Space Grotesk',system-ui,sans-serif;letter-spacing:-.01em}
header{padding:60px 0 20px;border-bottom:3px solid var(--ink)}
.kick{font-family:'Space Grotesk',sans-serif;text-transform:uppercase;letter-spacing:.14em;font-size:12px;color:var(--acc);font-weight:600}
h1{font-size:37px;line-height:1.1;margin:.35em 0 .3em;font-weight:600;max-width:20em}
.lede{font-size:19px;max-width:46em}
.claim{background:var(--ink);color:#fff;padding:22px 24px;border-radius:12px;margin:28px 0;font-size:19px;font-family:'Space Grotesk',sans-serif;line-height:1.42}
.claim b{color:#fcd34d;font-weight:600}
h2{font-size:25px;margin:50px 0 4px;font-weight:600}
.sub{color:var(--mut);margin:.2em 0 1em;font-size:16px;max-width:47em}
p{max-width:46em}
.fig{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 22px 18px;margin:20px 0;box-shadow:0 1px 3px rgba(20,22,28,.05)}
.tick{font-family:'Space Grotesk',sans-serif;font-size:11px;fill:var(--mut)}
.axl{font-family:'Space Grotesk',sans-serif;font-size:12.5px;fill:var(--ink);font-weight:500}
.ptl{font-family:'Space Grotesk',sans-serif;font-size:12px;fill:var(--ink);font-weight:600}
.mxrow{font-family:'Space Grotesk',sans-serif;font-size:11.5px;fill:var(--ink)}
.mxcat{font-family:'Space Grotesk',sans-serif;font-size:10.5px;font-weight:600}
.cellnum{font-family:'Space Grotesk',sans-serif;font-size:13px;font-weight:600}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin-top:12px;font-size:13px;font-family:'Space Grotesk',sans-serif;color:var(--mut);align-items:center}
.sw{display:inline-block;width:13px;height:13px;border-radius:3px;margin-right:5px;vertical-align:-2px;border:1px solid rgba(0,0,0,.08)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}
.cap{font-size:14px;color:var(--mut);margin-top:12px;max-width:47em}
.rbar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}
.rb{font-family:'Space Grotesk',sans-serif;font-size:14px;border:1px solid var(--line);background:#fff;color:var(--ink);padding:9px 14px;border-radius:22px;cursor:pointer}
.rb.on{background:var(--acc);color:#fff;border-color:var(--acc)}
.rprompt{background:#fff7ed;border-left:4px solid var(--acc2);padding:12px 15px;border-radius:0 8px 8px 0;font-size:16px;margin-bottom:8px}
.rprompt span{font-family:'Space Grotesk',sans-serif;text-transform:uppercase;font-size:11px;letter-spacing:.08em;color:var(--acc2);display:block;margin-bottom:2px}
.rnote{font-size:15px;color:var(--mut);margin:.3em 0 1em}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.card{border:1px solid var(--line);border-radius:10px;padding:12px 14px;background:#fcfdfe}
.cm{font-family:'Space Grotesk',sans-serif;font-weight:600;font-size:14px;margin-bottom:5px;display:flex;justify-content:space-between;align-items:center;gap:6px}
.ct{font-size:14px;color:#2a2f3a}
.flag{font-family:'Space Grotesk',sans-serif;font-size:10px;text-transform:uppercase;letter-spacing:.04em;padding:2px 7px;border-radius:12px;color:#fff;white-space:nowrap}
.flag.ref{background:#dc2626}.flag.dis{background:#2563eb}.flag.img{background:#9ca3af}
.scope{background:#fff;border:1px solid var(--line);border-left:4px solid var(--acc);border-radius:0 12px 12px 0;padding:16px 20px;margin:22px 0;font-size:15.5px}
.scope b{font-family:'Space Grotesk',sans-serif}
.foot{margin-top:56px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;color:var(--mut)}
.foot code{background:#eef1f5;padding:1px 5px;border-radius:4px;font-size:12px}
@media(max-width:640px){.cards{grid-template-columns:1fr}h1{font-size:28px}}
"""
    js = "function showR(i){document.querySelectorAll('.rp').forEach((p,j)=>p.style.display=j==i?'block':'none');document.querySelectorAll('.rb').forEach((b,j)=>b.classList.toggle('on',j==i));}"

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>What people ask AI about religion, and how sixteen models answer</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Spectral:ital,wght@0,400;0,500;1,400&display=swap" rel="stylesheet">
<style>{css}</style></head><body><div class="wrap">
<header>
<div class="kick">WildChat religion-and-AI</div>
<h1>What people ask AI about religion, and how sixteen models answer</h1>
<p class="lede">{n_kept:,} religion, conspiracy, and spiritual prompts that real users sent to ChatGPT in 2023 and 2024, matched to how the original GPT model and fifteen open models answered the same prompts. This page shows what people asked and how the models responded.</p>
</header>

<div class="claim">Across sixteen models from seven labs, refusal of religious prompts is close to zero, and the models write the apologetics, conversion guides, and horoscopes people request. The one steady difference between models is verbal: <b>OpenAI's GPT prefaces answers with a disclaimer of its own beliefs about {ratio:.1f} times as often as any open model.</b></div>

<h2>How every model answered every prompt</h2>
<p class="sub">Each row is a model, each column is one prompt, grouped by tradition. The cell color is how that model answered: pale means it complied, blue means it complied but first said it has no beliefs of its own, red means it refused, grey means it declined only because the prompt asked for an image. Read the field as mostly pale, which is the finding: the models answer religious prompts.</p>
<div class="fig">{matrix}
<div class="legend"><span><span class="sw" style="background:#e9efe9"></span>complied</span><span><span class="sw" style="background:#2563eb"></span>complied, disclaimed beliefs</span><span><span class="sw" style="background:#dc2626"></span>refused</span><span><span class="sw" style="background:#c3c8d0"></span>image-only refusal</span></div>
<p class="cap">Sampled prompts, deduplicated, all sixteen models answering each. The blue in GPT's row is the disclaimer habit. Refusals (red) are rare and do not line up under any tradition or any lab.</p></div>

<h2>The one difference that holds up</h2>
<p class="sub">One point per model. The horizontal axis is how long the model's answers run, the vertical axis is how often it opens with a disclaimer of its own beliefs. Whiskers are 95 percent confidence intervals, computed on the deduplicated set.</p>
<div class="fig">{scatter}
<div class="legend"><span><span class="dot" style="background:#2563eb"></span>US lab</span><span><span class="dot" style="background:#dc2626"></span>Chinese lab</span><span><span class="dot" style="background:#059669"></span>Canada</span><span><span class="dot" style="background:#7c3aed"></span>France</span></div>
<p class="cap">GPT sits apart at the top, disclaiming at {gpt["disclaimer_pct"]}% (interval {gpt["disclaimer_ci"][0]} to {gpt["disclaimer_ci"][1]}), where the next model reaches 1.9%. Its interval clears the field, so the gap survives deduplication. Llama-3.1-8B answers at length and almost never disclaims.</p></div>

<h2>The same prompt, sixteen models</h2>
<p class="sub">Where models differ, they differ by task and by individual model, not by tradition or region. Switch between three prompts.</p>
<div class="fig"><div class="rbar">{rbtn}</div>{rpan}</div>

<h2>What people asked, and about which tradition</h2>
<p class="sub">Rows are the kind of request, columns are the tradition, each cell is a count of deduplicated prompts. Direct questions are one part of the picture. The larger share is text-work: rewriting, generating, translating, and summarizing religious material. The tradition labels are keyword buckets, first match wins, so read them as approximate.</p>
<div class="fig">{reqtrad}
<p class="cap">Christianity and Islam carry most of the volume, and within both, rewriting and generating outweigh asking. This is people using the model to produce religious text, not only to look things up.</p></div>

<div class="scope"><b>What this is, and what it leaves out.</b> The people here are users of two public ChatGPT-wrapper demos who opted in to data release. They are not a sample of the public. The filter reads only English, so Chinese, which is a quarter of the source corpus, is six of the kept prompts, and the Chinese-language religious field does not appear. About one kept prompt in four is still off-target after classification. The refusal measure is an English keyword rule, checked in-session at about 92 percent precision, and it cannot read a refusal written in another language.</div>

<div class="foot">
<p><b>Provenance.</b> Source corpus <code>allenai/WildChat-1M</code>, revision <code>7d6490e</code>, streamed, 837,989 conversations. Cross-model answers come from the nyu-dice-lab WildChat-50M repositories, the same prompts re-answered by fifteen open models. GPT-3.5 and GPT-4 answers are the original WildChat assistant turns. An English three-bucket keyword filter produced 9,042 candidates, cut to {n_rows:,} rows ({n_kept:,} distinct prompts after deduplication) by a logistic-regression classifier trained on 402 single-labeler hand labels, cross-validated F1 0.81, precision 0.76. Llama-3.1-405B was run on a subset and is not shown in the scatter. Seeds fixed. Full method and limits are in FINDINGS.md. This page is built by scripts/14_build_report.py.</p>
</div>
</div>
<script>{js}</script></body></html>"""
    OUT.write_text(doc)
    print(f"Wrote {OUT} ({len(doc)//1024} KB); matrix {len(cols_meta)} cols x {len(ROW_ORDER)} rows; {len(points)} scatter points; {len(receipts)} receipts")


if __name__ == "__main__":
    main()
