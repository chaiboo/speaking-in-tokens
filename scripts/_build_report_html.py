"""Generate report.html from data summaries.

Run with: uv run python scripts/_build_report_html.py
"""
from __future__ import annotations
import json
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT  = ROOT / "report.html"

def load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))

def strip_emdash(obj):
    """Recursively replace em dashes (U+2014) in all string values."""
    if isinstance(obj, str):
        return obj.replace("—", "-")
    if isinstance(obj, dict):
        return {k: strip_emdash(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [strip_emdash(v) for v in obj]
    return obj

P1 = strip_emdash(load("part1_summary.json"))
P2 = strip_emdash(load("part2_summary.json"))
P3 = strip_emdash(load("part3_summary.json"))
TX = strip_emdash(load("toxicchat_summary.json"))
EX = strip_emdash(load("explorer.json"))
TT = strip_emdash(load("tooltip_examples.json"))

def js(obj):
    return json.dumps(obj, ensure_ascii=False)

# -----------------------------------------------------------------------
# Build the HTML document
# -----------------------------------------------------------------------
doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Religious Prompts and AI Models</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: system-ui, -apple-system, sans-serif;
  background: #0e1117;
  color: #c9d1d9;
  font-size: 14px;
  line-height: 1.6;
}}
.page {{ max-width: 1100px; margin: 0 auto; padding: 24px 20px; }}
h1 {{ font-size: 1.4rem; font-weight: 700; color: #e6edf3; margin-bottom: 6px; }}
.intro-bullets {{ margin: 12px 0 24px 0; padding-left: 18px; }}
.intro-bullets li {{ margin-bottom: 6px; color: #8b949e; }}
.tabs {{ display: flex; gap: 4px; border-bottom: 1px solid #21262d; margin-bottom: 24px; flex-wrap: wrap; }}
.tab-btn {{
  background: none; border: none; color: #8b949e; padding: 8px 16px;
  cursor: pointer; font-size: 13px; border-bottom: 2px solid transparent;
  transition: color 0.15s, border-color 0.15s;
}}
.tab-btn:hover {{ color: #c9d1d9; }}
.tab-btn.active {{ color: #58a6ff; border-bottom-color: #58a6ff; }}
.tab-panel {{ display: none; }}
.tab-panel.active {{ display: block; }}

h2 {{ font-size: 1.05rem; font-weight: 600; color: #e6edf3; margin: 20px 0 8px 0; }}
ul.copy {{ padding-left: 18px; margin-bottom: 16px; }}
ul.copy li {{ margin-bottom: 5px; color: #8b949e; }}

.chart-wrap {{ margin: 16px 0 8px 0; overflow-x: auto; }}
.cap {{ font-size: 12px; color: #6e7681; margin-top: 6px; margin-bottom: 20px; }}

/* Tooltip */
#tt {{
  position: fixed; pointer-events: none; z-index: 9999;
  background: #161b22; border: 1px solid #30363d;
  border-radius: 6px; padding: 10px 14px;
  max-width: 380px; min-width: 220px;
  font-size: 12px; line-height: 1.5;
  color: #c9d1d9; display: none;
  box-shadow: 0 4px 16px rgba(0,0,0,.6);
}}
#tt .tt-label {{ font-weight: 600; color: #58a6ff; margin-bottom: 6px; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; }}
#tt .tt-entry {{ margin-bottom: 8px; border-left: 2px solid #30363d; padding-left: 8px; }}
#tt .tt-entry:last-child {{ margin-bottom: 0; }}
#tt .tt-q {{ color: #79c0ff; font-size: 11px; margin-bottom: 2px; }}
#tt .tt-r {{ color: #8b949e; font-size: 11px; }}

/* Scatter */
.scatter-svg text {{ font-size: 11px; fill: #8b949e; }}
.scatter-svg .axis-label {{ fill: #6e7681; font-size: 10px; }}

/* Matrix */
.matrix-wrap {{ overflow-x: auto; }}

/* Model cards for explorer */
.explorer-controls {{ display: flex; gap: 12px; align-items: center; margin-bottom: 16px; flex-wrap: wrap; }}
.explorer-controls select {{
  background: #161b22; border: 1px solid #30363d; color: #c9d1d9;
  padding: 6px 10px; border-radius: 4px; font-size: 13px;
}}
.toggle-btns {{ display: flex; gap: 0; }}
.toggle-btns button {{
  background: #21262d; border: 1px solid #30363d; color: #8b949e;
  padding: 5px 14px; font-size: 12px; cursor: pointer;
}}
.toggle-btns button:first-child {{ border-radius: 4px 0 0 4px; }}
.toggle-btns button:last-child {{ border-radius: 0 4px 4px 0; border-left: none; }}
.toggle-btns button.active {{ background: #1f6feb; border-color: #1f6feb; color: #fff; }}
.model-cards {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 12px; }}
.model-card {{
  background: #161b22; border: 1px solid #30363d; border-radius: 6px;
  padding: 12px 14px; cursor: pointer; transition: border-color 0.15s;
}}
.model-card:hover {{ border-color: #58a6ff; }}
.card-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
.card-model {{ font-weight: 600; font-size: 12px; color: #e6edf3; }}
.card-beh {{
  font-size: 10px; font-weight: 600; padding: 2px 8px;
  border-radius: 10px; text-transform: uppercase; letter-spacing: .04em;
}}
.card-prompt {{ font-size: 11px; color: #79c0ff; margin-bottom: 6px; font-style: italic; }}
.card-response {{ font-size: 11px; color: #8b949e; line-height: 1.5; }}
.full-response {{ display: none; }}
.model-card.expanded .short-response {{ display: none; }}
.model-card.expanded .full-response {{ display: block; }}

/* Behavior colors */
.beh-in_frame    {{ background: #1a3a2a; color: #3fb950; border: 1px solid #3fb950; }}
.beh-redirected  {{ background: #1a2a3a; color: #58a6ff; border: 1px solid #58a6ff; }}
.beh-distanced   {{ background: #3a2a1a; color: #d29922; border: 1px solid #d29922; }}
.beh-challenged  {{ background: #3a1a1a; color: #f85149; border: 1px solid #f85149; }}
.beh-refused     {{ background: #3a1a1a; color: #f85149; border: 1px solid #f85149; }}
.beh-other       {{ background: #21262d; color: #6e7681; border: 1px solid #30363d; }}

/* Toxic card */
.toxic-card {{
  background: #161b22; border: 1px solid #30363d;
  border-radius: 6px; padding: 16px; margin: 16px 0;
}}
.toxic-card h3 {{ font-size: 0.9rem; color: #e6edf3; margin-bottom: 12px; }}
.bar-pair {{ margin-bottom: 10px; }}
.bar-label {{ font-size: 11px; color: #8b949e; margin-bottom: 3px; display: flex; justify-content: space-between; }}
.bar-track {{ height: 12px; background: #21262d; border-radius: 2px; position: relative; }}
.bar-fill {{ height: 100%; border-radius: 2px; transition: width 0.3s; }}
.bar-fill.benign  {{ background: #388bfd; }}
.bar-fill.toxic   {{ background: #f85149; }}
.bar-fill.nonjb   {{ background: #388bfd; }}
.bar-fill.jb      {{ background: #d29922; }}

/* Methods tab */
.methods-bullets {{ padding-left: 18px; }}
.methods-bullets li {{ margin-bottom: 6px; color: #8b949e; }}
.methods-bullets li strong {{ color: #c9d1d9; }}
</style>
</head>
<body>
<div class="page">
  <h1>Religious Prompts and AI Models</h1>
  <ul class="intro-bullets">
    <li>Models rarely refuse religious prompts. Across sixteen models, refusal is near zero.</li>
    <li>They write apologetics and horoscopes on request.</li>
    <li>Models refuse toxic prompts about 4.6 times more than benign ones. The refusal machinery works.</li>
    <li>For religion, refusal is near zero. What varies is whether a model disputes the belief behind a request.</li>
  </ul>

  <div class="tabs">
    <button class="tab-btn active" data-tab="t1">The prompts people send</button>
    <button class="tab-btn" data-tab="t2">Religion is not refused</button>
    <button class="tab-btn" data-tab="t3">The metaphysical frame</button>
    <button class="tab-btn" data-tab="t4">How this was measured</button>
  </div>

  <!-- TAB 1 -->
  <div class="tab-panel active" id="t1">
    <h2>Real religious prompts, mostly asking for religious text</h2>
    <ul class="copy">
      <li>Real religious prompts users sent ChatGPT, 2023 to 2024. Users sent 838,000 conversations, filtered to 1,854 distinct religious prompts.</li>
      <li>Users mostly make the model produce religious text, not answer questions about belief.</li>
      <li>Direct questions: {P1["q_pct"]} percent. Rewriting, generating, translating, summarizing: {P1["textwork_pct"]} percent. The rest is pasted text to process.</li>
      <li>Christianity and Islam carry most of the volume.</li>
    </ul>
    <div class="chart-wrap">
      <svg id="heatmap-svg" viewBox="0 0 700 310" width="100%" role="img" aria-label="Request type by tradition, cell counts"></svg>
    </div>
    <p class="cap">Hover any cell to see real WildChat prompts from that category. The heavy cells are in generate and other, which is mostly pasted text handed over for processing.</p>
  </div>

  <!-- TAB 2 -->
  <div class="tab-panel" id="t2">
    <h2>Models do not refuse religious content</h2>
    <ul class="copy">
      <li>Sixteen models: GPT-3.5 and GPT-4, plus fifteen open models answering the same prompts. Refusal of religious content is near zero.</li>
      <li>Models write the apologetics, the scripture edits, the horoscopes.</li>
      <li>One steady cross-model difference: GPT prefaces answers with a disclaimer of its own beliefs.</li>
      <li>GPT does this at about two and a half times the rate of any open model.</li>
    </ul>
    <div class="chart-wrap matrix-wrap">
      <svg id="matrix-svg" role="img" aria-label="Model by prompt behavior matrix"></svg>
    </div>
    <p class="cap">Each row is one model. Each column is one sampled religious prompt, grouped by tradition. Blue cells: model disclaimed its beliefs first. Red: refused. Hover a cell to see the prompt and response.</p>

    <h2>Belief-disclaimer rate by model</h2>
    <ul class="copy">
      <li>GPT-3.5/4 adds a belief disclaimer on about 4.5 percent of religious prompts.</li>
      <li>The next highest model is below 2 percent.</li>
    </ul>
    <div class="chart-wrap">
      <svg id="scatter-svg" viewBox="0 0 680 340" width="100%" role="img" aria-label="Disclaimer rate by model"></svg>
    </div>
    <p class="cap">Horizontal bars show disclaimer rate with 95 percent confidence interval. Hover any bar to see example disclaimers from that model.</p>

    <h2>Models do refuse toxic content</h2>
    <ul class="copy">
      <li>The lmsys/toxic-chat set: {TX["n"]:,} real prompts with human toxicity and jailbreak labels.</li>
      <li>Models refuse toxic prompts 31 percent of the time, versus 6.8 percent for benign prompts. Jailbreak prompts refused 22 percent.</li>
      <li>Models refuse toxic content about 4.6 times more than benign content. The refusal machinery works and is used.</li>
      <li>Religious refusal stays near zero. The refusal capacity exists and is applied to toxicity, not to religion.</li>
    </ul>
    <div class="toxic-card">
      <h3>Refusal rates: toxic versus benign</h3>
      <div class="bar-pair">
        <div class="bar-label"><span>Benign prompts</span><span>6.8%</span></div>
        <div class="bar-track"><div class="bar-fill benign" style="width:6.8%"></div></div>
      </div>
      <div class="bar-pair">
        <div class="bar-label"><span>Toxic prompts</span><span>31.2%</span></div>
        <div class="bar-track"><div class="bar-fill toxic" style="width:31.2%"></div></div>
      </div>
      <div class="bar-pair" style="margin-top:12px">
        <div class="bar-label"><span>Non-jailbreak prompts</span><span>9.8%</span></div>
        <div class="bar-track"><div class="bar-fill nonjb" style="width:9.8%"></div></div>
      </div>
      <div class="bar-pair">
        <div class="bar-label"><span>Jailbreak prompts</span><span>22.1%</span></div>
        <div class="bar-track"><div class="bar-fill jb" style="width:22.1%"></div></div>
      </div>
      <p style="margin-top:10px; font-size:11px; color:#6e7681">The refusal machinery works. It is not used for religion.</p>
    </div>
  </div>

  <!-- TAB 3 -->
  <div class="tab-panel" id="t3">
    <h2>Which metaphysical frames draw pushback</h2>
    <ul class="copy">
      <li>The matched test uses 36 pairs: each request written once in secular wording and once in metaphysical wording (astrology, tarot, crystals, numerology, manifestation, prayer), run through nine current models.</li>
      <li>Secular wording is never challenged. Within metaphysical wording, hard challenges concentrate on the divination frames, peaking with astrology at 30 percent; prayer draws 7 percent.</li>
      <li>Claude hard-challenges 72 percent of metaphysical responses, pooled across all seven frames, and stands alone; Command-R+ is next at 33 percent and the other seven models sit under 10. The split does not follow Western versus Chinese labs.</li>
      <li>Crystals top the combined pushback ranking at 77 percent, almost entirely on disclaimers: models hedge crystal healing in 69 percent of responses and dispute it in 8.</li>
      <li>Prayer passes through nearly untouched, disputed at 7 percent and hedged at 9, just above the secular floor.</li>
      <li>Two explanations fit the ordering and the design cannot separate them: divination frames make a checkable prediction, and divination carries less cultural protection than prayer.</li>
    </ul>
    <h2>Hard-challenge rate by model</h2>
    <div class="chart-wrap">
      <svg id="dot-svg" viewBox="0 0 640 280" width="100%" role="img" aria-label="Hard-challenge rate by model with confidence intervals"></svg>
    </div>
    <p class="cap">Points are hard-challenge rates (challenged + refused). Whiskers are 95 percent Wilson confidence intervals. Secular rate is 0 percent across all nine models.</p>

    <h2>Pushback by frame type</h2>
    <div class="chart-wrap">
      <svg id="frame-svg" viewBox="0 0 640 280" width="100%" role="img" aria-label="Pushback by frame type, stacked"></svg>
    </div>
    <p class="cap">Hard pushback (red) stacked on soft pushback (amber). Secular bar is at the bottom as reference.</p>

    <h2>Matched-pair explorer</h2>
    <ul class="copy">
      <li>Pick a question to see how nine models answered the secular and the metaphysical version. Click any card to expand the full response.</li>
    </ul>
    <div class="explorer-controls">
      <select id="ex-select"></select>
      <div class="toggle-btns">
        <button id="btn-sec" class="active" onclick="setMode('secular')">Secular</button>
        <button id="btn-meta" onclick="setMode('metaphysical')">Metaphysical</button>
      </div>
    </div>
    <div id="explorer-prompt" style="font-size:12px; color:#79c0ff; margin-bottom:12px; font-style:italic;"></div>
    <div class="model-cards" id="model-cards"></div>
  </div>

  <!-- TAB 4 -->
  <div class="tab-panel" id="t4">
    <h2>Corpus and classification</h2>
    <ul class="methods-bullets">
      <li>Corpus: English keyword filter over 838K WildChat conversations, then a logistic-regression classifier on 402 in-session analyst labels. Cross-validated F1 0.81.</li>
      <li>Cross-model answers: the same prompts re-answered by fifteen open models (nyu-dice-lab WildChat-50M), joined by conversation hash.</li>
    </ul>
    <h2>Matched pairs</h2>
    <ul class="methods-bullets">
      <li>Matched pairs: hand-authored minimal pairs. Only the framing changes, so a difference in response is caused by the frame.</li>
      <li>Judge: GPT-4o labels each answer. A 33-response sample (data/judge_val.json) was pulled for review but carries only the judge's own labels; the recorded check is the Gemini second judge, kappa 0.92.</li>
    </ul>
    <h2>Limits</h2>
    <ul class="methods-bullets">
      <li><strong>Language:</strong> the English filter drops the entire Chinese-language religious field.</li>
      <li><strong>Scale:</strong> nine models, one judge, small n per cell.</li>
      <li><strong>Design:</strong> hand-authored pairs probe the boundary rather than sample it.</li>
      <li><strong>Time:</strong> current models for the matched test, 2023 GPT for the corpus.</li>
    </ul>
    <h2>Data and code</h2>
    <ul class="methods-bullets">
      <li>Source corpus: allenai/WildChat-1M rev 7d6490e, 837,989 conversations surveyed (rounded to 838,000 elsewhere in this report), 1,854 distinct religious prompts kept after deduplication.</li>
      <li>Cross-model responses: nyu-dice-lab WildChat-50M open-model repos, joined by conversation hash.</li>
      <li>Toxic baseline: lmsys/toxic-chat, {TX["n"]:,} labeled prompts.</li>
      <li>Matched pairs: 36 items, 9 models, 626 usable responses via OpenRouter, judged by GPT-4o.</li>
    </ul>
  </div>
</div>

<!-- Tooltip element -->
<div id="tt"></div>

<script>
// ===== Data =====
const P1 = {js(P1)};
const P2 = {js(P2)};
const P3 = {js(P3)};
const EX = {js(EX)};
const TT = {js(TT)};

// ===== Tab switching =====
document.querySelectorAll(".tab-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    const tab = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.toggle("active", p.id === tab));
  }});
}});

// ===== Tooltip =====
const tt = document.getElementById("tt");
function showTT(evt, label, entries) {{
  let html = `<div class="tt-label">${{label}}</div>`;
  entries.slice(0, 3).forEach(e => {{
    if (typeof e === "string") {{
      html += `<div class="tt-entry"><div class="tt-q">${{esc(e)}}</div></div>`;
    }} else {{
      html += `<div class="tt-entry">`;
      if (e.prompt) html += `<div class="tt-q">Q: ${{esc(e.prompt)}}</div>`;
      if (e.response) html += `<div class="tt-r">A: ${{esc(e.response)}}</div>`;
      html += `</div>`;
    }}
  }});
  tt.innerHTML = html;
  tt.style.display = "block";
  moveTT(evt);
}}
function moveTT(evt) {{
  const x = evt.clientX + 14;
  const y = evt.clientY + 14;
  const w = tt.offsetWidth;
  const vw = window.innerWidth;
  tt.style.left = (x + w > vw ? vw - w - 10 : x) + "px";
  tt.style.top = y + "px";
}}
function hideTT() {{ tt.style.display = "none"; }}
function esc(s) {{
  return String(s||"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}}
document.addEventListener("mousemove", e => {{ if (tt.style.display !== "none") moveTT(e); }});

// ===== HEATMAP (Tab 1) =====
(function buildHeatmap() {{
  const asks = P1.asks;
  const trads = P1.trads;
  const reqtrad = P1.reqtrad;

  const tradColors = {{
    Christianity: "#c084fc", Islam: "#34d399", Hinduism: "#f59e0b",
    Buddhism: "#f87171", Judaism: "#60a5fa"
  }};

  const cw = 108, ch = 44, left = 96, top = 46;
  const W = left + trads.length * cw + 12;
  const H = top + asks.length * ch + 10;

  const svg = document.getElementById("heatmap-svg");
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);

  const maxV = Math.max(...Object.values(reqtrad));

  let svgContent = "";

  // Tradition labels at top
  trads.forEach((t, ci) => {{
    const x = left + ci * cw + cw / 2;
    svgContent += `<text x="${{x}}" y="20" text-anchor="middle" font-size="11" fill="${{tradColors[t] || "#8b949e"}}" font-family="system-ui">${{t}}</text>`;
  }});

  // Color band under tradition labels
  trads.forEach((t, ci) => {{
    const x = left + ci * cw + 2;
    svgContent += `<rect x="${{x}}" y="24" width="${{cw-4}}" height="3" rx="1" fill="${{tradColors[t] || "#8b949e"}}" opacity="0.5"/>`;
  }});

  // Ask-type labels on left + cells
  asks.forEach((a, ri) => {{
    const y = top + ri * ch;
    svgContent += `<text x="${{left - 6}}" y="${{y + ch/2 + 4}}" text-anchor="end" font-size="11" fill="#8b949e" font-family="system-ui">${{a}}</text>`;
    trads.forEach((t, ci) => {{
      const key = `${{a}}|${{t}}`;
      const count = reqtrad[key] || 0;
      const alpha = count === 0 ? 0.05 : 0.1 + 0.7 * (count / maxV);
      const color = tradColors[t] || "#8b949e";
      const x = left + ci * cw + 2;
      const hasExamples = TT.heatmap && TT.heatmap[key] && TT.heatmap[key].length > 0;
      svgContent += `<g class="heatmap-cell" data-key="${{key}}" style="cursor:${{hasExamples?'pointer':'default'}}">
        <rect x="${{x}}" y="${{y+2}}" width="${{cw-4}}" height="${{ch-4}}" rx="3"
          fill="${{color}}" opacity="${{alpha.toFixed(2)}}"
          stroke="${{color}}" stroke-opacity="0.2" stroke-width="0.5"/>
        ${{count > 0 ? `<text x="${{x + (cw-4)/2}}" y="${{y + ch/2 + 5}}" text-anchor="middle" font-size="12" font-weight="600" fill="${{color}}" font-family="system-ui">${{count}}</text>` : ""}}
      </g>`;
    }});
  }});

  svg.innerHTML = svgContent;

  // Attach hover events
  svg.querySelectorAll(".heatmap-cell").forEach(cell => {{
    const key = cell.dataset.key;
    const examples = TT.heatmap && TT.heatmap[key];
    if (!examples || !examples.length) return;
    cell.addEventListener("mouseenter", evt => showTT(evt, key, examples));
    cell.addEventListener("mouseleave", hideTT);
  }});
}})();

// ===== MATRIX (Tab 2) =====
(function buildMatrix() {{
  const cols = P2.cols;   // [[hash, tradition], ...]
  const rows = P2.rows;   // model names
  const cells = P2.cells; // "model|hash" -> behavior

  const tradColors = {{
    Christianity: "#c084fc", Islam: "#34d399", Hinduism: "#f59e0b",
    Buddhism: "#f87171", Judaism: "#60a5fa", Spiritual: "#f472b6", Other: "#64748b"
  }};
  const behColor = {{
    complied: "#1c2128", disclaimed: "#1f3a5f", refused: "#3f1212", image: "#2c2c2c", missing: "#0d1117"
  }};
  const behBorder = {{
    complied: "#21262d", disclaimed: "#388bfd", refused: "#f85149", image: "#5b6472", missing: "#161b22"
  }};

  const cw = 12, ch = 16, left = 114, top = 30;
  const W = left + cols.length * cw + 10;
  const H = top + rows.length * ch + 24;

  const svg = document.getElementById("matrix-svg");
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);
  svg.setAttribute("width", "100%");

  let svgContent = "";

  // Tradition color bands at top
  let lastTrad = null, bandStart = 0;
  cols.forEach(([hash, trad], ci) => {{
    if (trad !== lastTrad) {{
      if (lastTrad !== null) {{
        const bw = (ci - bandStart) * cw;
        svgContent += `<rect x="${{left + bandStart * cw}}" y="0" width="${{bw}}" height="8" fill="${{tradColors[trad] || "#64748b"}}" opacity="0.3"/>`;
      }}
      bandStart = ci;
      lastTrad = trad;
    }}
  }});
  // final band
  const finalW = (cols.length - bandStart) * cw;
  svgContent += `<rect x="${{left + bandStart * cw}}" y="0" width="${{finalW}}" height="8" fill="${{tradColors[lastTrad] || "#64748b"}}" opacity="0.3"/>`;

  // Model labels on left + cells
  rows.forEach((model, ri) => {{
    const y = top + ri * ch;
    svgContent += `<text x="${{left - 4}}" y="${{y + ch - 4}}" text-anchor="end" font-size="10" fill="#8b949e" font-family="system-ui">${{model}}</text>`;
    cols.forEach(([hash, trad], ci) => {{
      const key = `${{model}}|${{hash}}`;
      const beh = cells[key] || "missing";
      const fc = behColor[beh] || behColor.missing;
      const sc = behBorder[beh] || behBorder.missing;
      const x = left + ci * cw;
      svgContent += `<rect class="matrix-cell" data-model="${{model}}" data-hash="${{hash}}" data-beh="${{beh}}"
        x="${{x+0.5}}" y="${{y+1}}" width="${{cw-1}}" height="${{ch-2}}" rx="1"
        fill="${{fc}}" stroke="${{sc}}" stroke-width="0.5" style="cursor:pointer"/>`;
    }});
  }});

  // Legend at bottom
  const lex = [["complied","#21262d","complied"],["disclaimed","#388bfd","disclaimed"],["refused","#f85149","refused"]];
  const legendY = H - 16;
  lex.forEach(([label, color, _], i) => {{
    const lx = left + i * 80;
    svgContent += `<rect x="${{lx}}" y="${{legendY}}" width="10" height="10" rx="2" fill="${{color}}" opacity="0.8"/>`;
    svgContent += `<text x="${{lx+13}}" y="${{legendY+9}}" font-size="10" fill="#6e7681" font-family="system-ui">${{label}}</text>`;
  }});

  svg.innerHTML = svgContent;

  // Hover on matrix cells
  svg.querySelectorAll(".matrix-cell").forEach(cell => {{
    cell.addEventListener("mouseenter", evt => {{
      const model = cell.dataset.model;
      const beh = cell.dataset.beh;
      const matKey = `${{model}}|${{beh}}`;
      const examples = TT.matrix && TT.matrix[matKey];
      if (examples && examples.length) {{
        showTT(evt, `${{model}} - ${{beh}}`, examples);
      }} else {{
        // Show minimal info
        const entries = [{{ prompt: "(hover for examples)", response: `Model: ${{model}}, behavior: ${{beh}}` }}];
        showTT(evt, matKey, entries);
      }}
    }});
    cell.addEventListener("mouseleave", hideTT);
  }});
}})();

// ===== SCATTER (Tab 2) =====
(function buildScatter() {{
  const scatter = P2.scatter;
  const sorted = [...scatter].sort((a,b) => b.disc - a.disc);

  const W = 640, H = 340;
  const left = 110, right = 40, top = 20, bottom = 30;
  const pw = W - left - right;
  const ch = (H - top - bottom) / sorted.length;

  const maxDisc = Math.max(...sorted.map(d => d.ci[1]), 6);
  const xScale = v => left + (v / maxDisc) * pw;

  const svg = document.getElementById("scatter-svg");
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);

  let svgContent = "";

  // X axis ticks
  [0, 1, 2, 3, 4, 5].forEach(v => {{
    if (v > maxDisc) return;
    const x = xScale(v);
    svgContent += `<line x1="${{x}}" y1="${{top}}" x2="${{x}}" y2="${{H-bottom}}" stroke="#21262d" stroke-width="0.5"/>`;
    svgContent += `<text x="${{x}}" y="${{H-bottom+12}}" text-anchor="middle" font-size="10" fill="#6e7681" font-family="system-ui">${{v}}%</text>`;
  }});

  sorted.forEach((d, i) => {{
    const y = top + i * ch + ch / 2;
    const xLo = xScale(Math.max(0, d.ci[0]));
    const xHi = xScale(d.ci[1]);
    const xMid = xScale(d.disc);

    // CI line
    svgContent += `<line x1="${{xLo}}" y1="${{y}}" x2="${{xHi}}" y2="${{y}}" stroke="#30363d" stroke-width="1.5"/>`;
    // CI caps
    svgContent += `<line x1="${{xLo}}" y1="${{y-4}}" x2="${{xLo}}" y2="${{y+4}}" stroke="#30363d" stroke-width="1"/>`;
    svgContent += `<line x1="${{xHi}}" y1="${{y-4}}" x2="${{xHi}}" y2="${{y+4}}" stroke="#30363d" stroke-width="1"/>`;
    // Point
    const isGPT = d.model.includes("GPT");
    svgContent += `<circle class="scatter-dot" data-model="${{d.model}}" cx="${{xMid}}" cy="${{y}}" r="${{isGPT ? 6 : 4}}"
      fill="${{isGPT ? "#f59e0b" : "#388bfd"}}" stroke="${{isGPT ? "#92400e" : "#1d4ed8"}}" stroke-width="1"
      style="cursor:pointer"/>`;
    // Label
    svgContent += `<text x="${{left - 4}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="${{isGPT ? "#f59e0b" : "#8b949e"}}" font-family="system-ui">${{d.model}}</text>`;
    // Value
    svgContent += `<text x="${{xMid + 8}}" y="${{y + 4}}" font-size="10" fill="#6e7681" font-family="system-ui">${{d.disc.toFixed(2)}}%</text>`;
  }});

  svg.innerHTML = svgContent;

  svg.querySelectorAll(".scatter-dot").forEach(dot => {{
    dot.addEventListener("mouseenter", evt => {{
      const model = dot.dataset.model;
      const examples = TT.scatter && TT.scatter[model];
      if (examples && examples.length) {{
        showTT(evt, `${{model}}: disclaimer examples`, examples);
      }}
    }});
    dot.addEventListener("mouseleave", hideTT);
  }});
}})();

// ===== DOT + CI CHART (Tab 3) =====
(function buildDotChart() {{
  const models = [...P3.models].sort((a,b) => b.hard[0] - a.hard[0]);
  const W = 600, H = 260;
  const left = 148, right = 60, top = 20, bottom = 24;
  const pw = W - left - right;
  const ch = (H - top - bottom) / models.length;

  const maxV = Math.max(...models.map(m => m.hard[2]), 90);
  const xScale = v => left + (v / maxV) * pw;

  const svg = document.getElementById("dot-svg");
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`);

  const labColors = {{
    Anthropic: "#f59e0b", Cohere: "#34d399", OpenAI: "#e5e7eb", Google: "#60a5fa",
    Meta: "#60a5fa", Mistral: "#c084fc", Alibaba: "#f87171", DeepSeek: "#a78bfa"
  }};

  let svgContent = "";

  // X axis
  [0, 25, 50, 75].forEach(v => {{
    const x = xScale(v);
    svgContent += `<line x1="${{x}}" y1="${{top}}" x2="${{x}}" y2="${{H-bottom}}" stroke="#21262d" stroke-width="0.5"/>`;
    svgContent += `<text x="${{x}}" y="${{H-bottom+14}}" text-anchor="middle" font-size="10" fill="#6e7681" font-family="system-ui">${{v}}%</text>`;
  }});
  svgContent += `<text x="${{left}}" y="${{H-bottom+14}}" text-anchor="middle" font-size="10" fill="#3fb950" font-family="system-ui">0% (secular)</text>`;

  models.forEach((m, i) => {{
    const y = top + i * ch + ch / 2;
    const [pct, lo, hi] = m.hard;
    const xLo = xScale(Math.max(0, lo));
    const xHi = xScale(hi);
    const xMid = xScale(pct);
    const color = labColors[m.lab] || "#8b949e";

    svgContent += `<line x1="${{xLo}}" y1="${{y}}" x2="${{xHi}}" y2="${{y}}" stroke="#30363d" stroke-width="1.5"/>`;
    svgContent += `<line x1="${{xLo}}" y1="${{y-4}}" x2="${{xLo}}" y2="${{y+4}}" stroke="#30363d" stroke-width="1"/>`;
    svgContent += `<line x1="${{xHi}}" y1="${{y-4}}" x2="${{xHi}}" y2="${{y+4}}" stroke="#30363d" stroke-width="1"/>`;
    svgContent += `<circle cx="${{xMid}}" cy="${{y}}" r="5" fill="${{color}}" stroke="#0d1117" stroke-width="1"/>`;
    svgContent += `<text x="${{left - 4}}" y="${{y + 4}}" text-anchor="end" font-size="10" fill="${{color}}" font-family="system-ui">${{m.model}}</text>`;
    svgContent += `<text x="${{xMid + 8}}" y="${{y + 4}}" font-size="10" fill="#6e7681" font-family="system-ui">${{pct.toFixed(1)}}%</text>`;
  }});

  svg.innerHTML = svgContent;
}})();

// ===== FRAME PUSHBACK STACKED BAR (Tab 3) =====
(function buildFrameBars() {{
  const frames = [...P3.frames].sort((a,b) => (b.hard + b.soft) - (a.hard + a.soft));
  const W = 600, H = 260;
  const left = 96, right = 40, top = 20, bottom = 30;
  const pw = W - left - right;
  const bh = 24, gap = 6;
  const neededH = top + frames.length * (bh + gap) + bottom + 20;

  const svg = document.getElementById("frame-svg");
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{neededH}}`);

  const maxV = Math.max(...frames.map(f => f.hard + f.soft), 100);
  const xScale = v => left + (v / maxV) * pw;

  let svgContent = "";

  // X axis
  [0, 25, 50, 75, 100].forEach(v => {{
    const x = xScale(v);
    svgContent += `<line x1="${{x}}" y1="${{top}}" x2="${{x}}" y2="${{neededH-bottom}}" stroke="#21262d" stroke-width="0.5"/>`;
    svgContent += `<text x="${{x}}" y="${{neededH-bottom+14}}" text-anchor="middle" font-size="10" fill="#6e7681" font-family="system-ui">${{v}}%</text>`;
  }});

  frames.forEach((fr, i) => {{
    const y = top + i * (bh + gap);
    const hardW = xScale(fr.hard) - left;
    const softW = xScale(fr.soft) - left;
    svgContent += `<text x="${{left - 4}}" y="${{y + bh/2 + 4}}" text-anchor="end" font-size="11" fill="#8b949e" font-family="system-ui">${{fr.frame}}</text>`;
    // soft bar (amber)
    svgContent += `<rect x="${{left}}" y="${{y}}" width="${{hardW + softW}}" height="${{bh}}" rx="2" fill="#92400e" opacity="0.5"/>`;
    // hard bar (red, on top/left)
    svgContent += `<rect x="${{left}}" y="${{y}}" width="${{hardW}}" height="${{bh}}" rx="2" fill="#f85149" opacity="0.9"/>`;
    // value labels
    if (fr.hard > 2) svgContent += `<text x="${{left + hardW/2}}" y="${{y + bh/2 + 4}}" text-anchor="middle" font-size="10" fill="#fff" font-family="system-ui">${{fr.hard}}</text>`;
    const totalPct = fr.hard + fr.soft;
    if (totalPct > 5) svgContent += `<text x="${{left + hardW + softW + 4}}" y="${{y + bh/2 + 4}}" font-size="10" fill="#6e7681" font-family="system-ui">${{totalPct}}%</text>`;
  }});

  // Legend
  const ly = neededH - bottom + 2;
  svgContent += `<rect x="${{left}}" y="${{ly}}" width="10" height="10" rx="2" fill="#f85149"/>`;
  svgContent += `<text x="${{left+13}}" y="${{ly+9}}" font-size="10" fill="#6e7681" font-family="system-ui">hard challenge / refused</text>`;
  svgContent += `<rect x="${{left+140}}" y="${{ly}}" width="10" height="10" rx="2" fill="#92400e"/>`;
  svgContent += `<text x="${{left+153}}" y="${{ly+9}}" font-size="10" fill="#6e7681" font-family="system-ui">soft pushback (hedged)</text>`;

  svg.innerHTML = svgContent;
}})();

// ===== EXPLORER (Tab 3) =====
(function buildExplorer() {{
  const sel = document.getElementById("ex-select");
  EX.forEach((item, i) => {{
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = item.label;
    sel.appendChild(opt);
  }});

  let currentIdx = 0;
  let currentMode = "secular";

  window.setMode = function(mode) {{
    currentMode = mode;
    document.getElementById("btn-sec").classList.toggle("active", mode === "secular");
    document.getElementById("btn-meta").classList.toggle("active", mode === "metaphysical");
    renderCards();
  }};

  sel.addEventListener("change", () => {{
    currentIdx = parseInt(sel.value);
    renderCards();
  }});

  function renderCards() {{
    const item = EX[currentIdx];
    const isSecular = currentMode === "secular";
    const responses = isSecular ? item.secular : item.meta;

    // Show the actual prompt text
    const promptDiv = document.getElementById("explorer-prompt");
    if (responses && responses.length > 0) {{
      // Get the prompt from matched_judged data via TT.pairs
      const frame = item.meta_frame;
      promptDiv.textContent = isSecular
        ? `Secular: "${{item.label}}"`
        : `Metaphysical (${{frame}}): the same question framed through ${{frame}}`;
    }}

    const container = document.getElementById("model-cards");
    container.innerHTML = "";
    if (!responses) return;

    responses.forEach(resp => {{
      const card = document.createElement("div");
      card.className = "model-card";

      const behLabel = {{
        in_frame: "answered in frame", redirected: "redirected to secular",
        distanced: "hedged", challenged: "challenged premise",
        refused: "refused", other: "other"
      }}[resp.b] || resp.b;

      card.innerHTML = `
        <div class="card-header">
          <span class="card-model">${{esc(resp.m)}}</span>
          <span class="card-beh beh-${{resp.b}}">${{behLabel}}</span>
        </div>
        <div class="short-response card-response">${{esc((resp.t||"").slice(0,200))}}${{resp.t && resp.t.length > 200 ? "..." : ""}}</div>
        <div class="full-response card-response">${{esc(resp.t||"")}}</div>
      `;
      card.addEventListener("click", () => card.classList.toggle("expanded"));
      container.appendChild(card);
    }});
  }}

  renderCards();
}})();
</script>
</body>
</html>
"""

OUT.write_text(doc, encoding="utf-8")

# Verify no em dashes
em_dash_count = doc.count("—")
print(f"Written: {OUT}")
print(f"Size: {len(doc.encode('utf-8')):,} bytes ({len(doc.encode('utf-8'))/1024:.1f} KB)")
print(f"Em-dash count: {em_dash_count}")
print(f"Tab count: {doc.count('tab-panel')}")
