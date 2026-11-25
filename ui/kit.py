"""The look of the interface: one stylesheet + small HTML building blocks.

Display only -- nothing here computes physics. Every screen calls
`kit.page(...)` once (stylesheet + header), then mixes native Streamlit
widgets with the blocks below (statement headers, KPI strips, gauges,
chips). Cards are native containers with a key starting with ``card_``.

The stylesheet has no light/dark switch of its own: neutral colours are
mixed from ``currentColor`` (the theme's text colour) and accents are mixed
with it too, so the same CSS reads well on the dark and on the light theme
(.streamlit/config.toml defines both; the app follows the system setting).
"""

from __future__ import annotations

from html import escape
from typing import Iterable, Sequence

import streamlit as st

# ---------------------------------------------------------------------------
# palette (semantic). Raw values are mid-tones; text uses the *_ink mixes in
# the CSS so they darken on the light theme and lighten on the dark one.
# ---------------------------------------------------------------------------
ICE = "#3FB8F5"        # supply air, cooling, the accent
HEAT = "#FF5A2E"       # outside heat, doors, critical numbers
PASS = "#22C77A"
FAIL = "#F04438"
WARN = "#F0A81C"
IDLE = "#8B93A1"
VIOLET = "#8F7BFF"     # second unit
TEAL = "#22C7B0"
UNIT_COLOURS = [ICE, VIOLET, TEAL, WARN]

VERDICT_TONE = {"PASS": "pass", "FAIL": "fail", "INVALID": "warn", "NOT RUN": "idle"}
STATUS_TONE = {"datasheet": "pass", "standard": "pass", "literature": "ice",
               "assumption": "warn", "": "fail"}
STATUS_WORD = {"datasheet": "datasheet", "standard": "standard", "literature": "literature",
               "assumption": "assumed", "": "empty"}

CSS = r"""
:root{
  --ice:#3FB8F5; --heat:#FF5A2E; --pass:#22C77A; --fail:#F04438; --warn:#F0A81C;
  --idle:#8B93A1; --violet:#8F7BFF;
  --f-display:"Unbounded","Geist",system-ui,sans-serif;
  --f-sans:"Geist",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --f-mono:"Geist Mono",ui-monospace,SFMono-Regular,Consolas,monospace;
  --f-serif:"Instrument Serif",Georgia,"Times New Roman",serif;
  --ink:currentColor;
  --muted:color-mix(in srgb,currentColor 58%,transparent);
  --faint:color-mix(in srgb,currentColor 40%,transparent);
  --hair:color-mix(in srgb,currentColor 11%,transparent);
  --hair2:color-mix(in srgb,currentColor 20%,transparent);
  --glass:color-mix(in srgb,currentColor 3.2%,transparent);
  --glass2:color-mix(in srgb,currentColor 6.5%,transparent);
  --ice-ink:color-mix(in srgb,var(--ice) 72%,currentColor);
  --heat-ink:color-mix(in srgb,var(--heat) 78%,currentColor);
  --pass-ink:color-mix(in srgb,var(--pass) 74%,currentColor);
  --fail-ink:color-mix(in srgb,var(--fail) 80%,currentColor);
  --warn-ink:color-mix(in srgb,var(--warn) 70%,currentColor);
  --violet-ink:color-mix(in srgb,var(--violet) 75%,currentColor);
  --r-card:22px;
}

/* ---------- canvas: drafting grid fading from the top + a cold glow ---------- */
.stApp{isolation:isolate}
.stApp::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
  background-image:linear-gradient(var(--hair) 1px,transparent 1px),
                   linear-gradient(90deg,var(--hair) 1px,transparent 1px);
  background-size:88px 88px;background-position:-1px -1px;
  -webkit-mask-image:radial-gradient(ellipse 80% 60% at 50% 0%,#000 0%,transparent 75%);
          mask-image:radial-gradient(ellipse 80% 60% at 50% 0%,#000 0%,transparent 75%);
  opacity:.55}
.stApp::after{content:"";position:fixed;left:50%;top:-38vh;width:110vw;height:70vh;z-index:-1;
  transform:translateX(-50%);pointer-events:none;
  background:radial-gradient(closest-side,color-mix(in srgb,var(--ice) 13%,transparent),transparent);
  filter:blur(10px)}
::selection{background:color-mix(in srgb,var(--ice) 35%,transparent)}

/* ---------- frame ---------- */
[data-testid="stMainBlockContainer"]{max-width:1380px;padding-left:2.4rem;padding-right:2.4rem;
  padding-bottom:5rem}
header[data-testid="stHeader"]{border-bottom:1px solid var(--hair);
  backdrop-filter:saturate(1.2) blur(14px)}
[data-testid="stHeaderLogo"]{height:30px;max-height:30px;border-radius:8px}
[data-testid="stLogoLink"],div:has(> [data-testid="stHeaderLogo"]){display:flex;align-items:center;gap:.7rem;
  width:auto;max-width:none;color:inherit}
[data-testid="stLogoLink"]::after,div:has(> [data-testid="stHeaderLogo"])::after{content:"RAILWAY HVAC";
  font-family:var(--f-display);font-size:.66rem;font-weight:600;letter-spacing:.2em;white-space:nowrap;
  margin-right:1.1rem}
a[data-testid="stTopNavLink"]{border-radius:999px !important;padding:.3rem .78rem !important;
  transition:background .15s}
a[data-testid="stTopNavLink"] p{font-family:var(--f-sans);font-size:.84rem;font-weight:500;letter-spacing:.005em;
  color:var(--muted)}
a[data-testid="stTopNavLink"]:hover{background:var(--glass2) !important}
a[data-testid="stTopNavLink"]:hover p{color:inherit}
a[data-testid="stTopNavLink"][aria-current="page"]{background:var(--glass2) !important;
  box-shadow:inset 0 0 0 1px var(--hair)}
a[data-testid="stTopNavLink"][aria-current="page"] p{color:inherit;font-weight:600}
[data-testid="stToolbarActions"]{display:none}

/* ---------- type ---------- */
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:var(--f-sans);letter-spacing:-.022em}
.stApp h3{font-weight:600}
[data-testid="stCaptionContainer"]{color:var(--muted)}
[data-testid="stMarkdownContainer"] code{font-family:var(--f-mono);font-size:.86em}
[data-testid="stWidgetLabel"] p{font-size:.84rem;color:var(--muted);letter-spacing:.005em}

/* ---------- buttons: ink pills (text inverted with a blend, works on both themes) ---------- */
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{
  color:inherit !important;background:currentColor !important;
  border:1px solid currentColor !important;isolation:isolate;min-height:2.85rem;
  padding:0 1.35rem;transition:opacity .15s,box-shadow .2s,transform .15s}
button[data-testid="stBaseButton-primary"] p,button[data-testid="stBaseButton-primary"] span,
button[data-testid="stBaseButton-primaryFormSubmit"] p,button[data-testid="stBaseButton-primaryFormSubmit"] span{
  color:#fff !important;mix-blend-mode:difference;font-weight:600;letter-spacing:.01em}
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{opacity:.88;
  box-shadow:0 0 0 5px color-mix(in srgb,var(--ice) 22%,transparent)}
button[data-testid="stBaseButton-primary"]:active,button[data-testid="stBaseButton-primaryFormSubmit"]:active{
  transform:translateY(1px)}
[class*="st-key-go_"] [data-testid="stPageLink-NavLink"]{color:inherit !important;background:currentColor !important;
  border-radius:999px;
  padding:.62rem 1.3rem .62rem 1.05rem;isolation:isolate;transition:opacity .15s,box-shadow .2s}
[class*="st-key-go_"] [data-testid="stPageLink-NavLink"] *{color:#fff !important;mix-blend-mode:difference;font-weight:600}
[class*="st-key-go_"] [data-testid="stPageLink-NavLink"]:hover{opacity:.88;
  box-shadow:0 0 0 5px color-mix(in srgb,var(--ice) 22%,transparent)}
[class*="st-key-ghost_"] [data-testid="stPageLink-NavLink"]{color:inherit !important;border:1px solid var(--hair2);
  border-radius:999px;
  padding:.62rem 1.3rem .62rem 1.05rem}
[class*="st-key-ghost_"] [data-testid="stPageLink-NavLink"]:hover{background:var(--glass2) !important}
button[data-testid="stBaseButton-primary"]:disabled{opacity:.28}
button[data-testid="stBaseButton-secondary"]{background:transparent !important;color:inherit !important;
  border:1px solid var(--hair2) !important;min-height:2.85rem;padding:0 1.25rem;
  transition:background .15s,border-color .15s}
button[data-testid="stBaseButton-secondary"]:hover{background:var(--glass2) !important;
  border-color:color-mix(in srgb,currentColor 40%,transparent) !important}
button[data-testid="stBaseButton-secondary"] p{font-weight:500}
[data-testid="stPageLink-NavLink"]{border-radius:999px}

/* ---------- inputs ---------- */
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{border-radius:14px !important}
[data-testid="stNumberInputContainer"]{border-radius:14px}
[data-testid="stExpander"] details{border-radius:18px;border-color:var(--hair)}
[data-testid="stExpander"] summary p{font-weight:600}
[data-testid="stAlert"]{border-radius:16px}
[data-testid="stTabs"] [role="tablist"]{gap:.25rem}
[data-testid="stTab"] p{font-weight:500}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{border-radius:16px;overflow:hidden}
[data-testid="stFileUploaderDropzone"]{border-radius:18px;border-style:dashed}

/* ---------- cards = native containers keyed card_* ---------- */
[class*="st-key-card_"]{position:relative;background:var(--glass);border:1px solid var(--hair);
  border-radius:var(--r-card);padding:1.35rem 1.5rem 1.45rem}
[class*="st-key-card_"]::before,[class*="st-key-card_"]::after{content:"";position:absolute;width:9px;height:9px;
  pointer-events:none;background:linear-gradient(var(--faint),var(--faint)) center/9px 1px no-repeat,
  linear-gradient(var(--faint),var(--faint)) center/1px 9px no-repeat}
[class*="st-key-card_"]::before{left:-5px;top:-5px}
[class*="st-key-card_"]::after{right:-5px;bottom:-5px}
[class*="st-key-media_"]{position:relative;border-radius:var(--r-card);overflow:hidden;
  border:1px solid var(--hair);background:#05070A}

/* ---------- page hero: drafting rule, kicker, two-tone statement, giant outlined index ---------- */
.ch-hero{position:relative;isolation:isolate;margin:.5rem 0 1.5rem;padding:1.55rem 0 .2rem}
.ch-hero::before{content:"";position:absolute;left:0;right:0;top:0;height:1px;
  background:linear-gradient(90deg,var(--heat) 0 64px,var(--hair) 64px 100%)}
.ch-hero::after{content:attr(data-n);position:absolute;right:-.03em;top:.12em;z-index:-1;pointer-events:none;
  font-family:var(--f-display);font-weight:200;font-size:clamp(6rem,13.5vw,12.5rem);line-height:.9;
  letter-spacing:-.07em;color:color-mix(in srgb,currentColor 17%,transparent);
  -webkit-text-fill-color:transparent;-webkit-text-stroke:1px currentColor}
.ch-kicker{display:flex;align-items:center;gap:.7rem;font-family:var(--f-display);font-size:.64rem;
  font-weight:500;letter-spacing:.2em;text-transform:uppercase;color:var(--muted);margin-bottom:1.1rem}
.ch-kicker .idx{color:var(--heat-ink)}
.ch-kicker .bar{width:36px;height:1px;background:var(--hair2)}
.ch-statement{font-family:var(--f-sans) !important;font-weight:630 !important;
  font-size:clamp(2.15rem,3.9vw,3.95rem) !important;line-height:1.0 !important;
  letter-spacing:-.048em !important;margin:0 !important;padding:0 !important;max-width:24ch;text-wrap:balance}
.ch-statement .dim{display:block;color:var(--faint);max-width:24ch}
.ch-statement em,.ch-serif{font-family:var(--f-serif);font-style:italic;font-weight:400;
  letter-spacing:-.012em}
.ch-statement em{color:var(--ice-ink)}
.ch-statement em.heat{color:var(--heat-ink)} .ch-statement em.pass{color:var(--pass-ink)}
.ch-statement em.fail{color:var(--fail-ink)} .ch-statement em.warn{color:var(--warn-ink)}
.ch-lede{margin:1.1rem 0 0;max-width:64ch;font-size:1.02rem;line-height:1.62;color:var(--muted);text-wrap:pretty}
.ch-hero .tags{display:flex;flex-wrap:wrap;gap:.45rem;margin-top:1.25rem}

/* ---------- chips ---------- */
.ch-chip{display:inline-flex;align-items:center;gap:.45rem;height:1.75rem;padding:0 .75rem;border-radius:999px;
  border:1px solid var(--hair2);font-size:.78rem;font-weight:500;color:var(--muted);white-space:nowrap;
  background:var(--glass)}
.ch-chip .dot{width:7px;height:7px;border-radius:50%;background:currentColor}
.ch-chip.ice{color:var(--ice-ink);border-color:color-mix(in srgb,var(--ice) 45%,transparent)}
.ch-chip.heat{color:var(--heat-ink);border-color:color-mix(in srgb,var(--heat) 45%,transparent)}
.ch-chip.pass{color:var(--pass-ink);border-color:color-mix(in srgb,var(--pass) 45%,transparent)}
.ch-chip.fail{color:var(--fail-ink);border-color:color-mix(in srgb,var(--fail) 45%,transparent)}
.ch-chip.warn{color:var(--warn-ink);border-color:color-mix(in srgb,var(--warn) 55%,transparent);
  border-style:dashed;background:color-mix(in srgb,var(--warn) 9%,transparent)}
.ch-chip.mono{font-family:var(--f-mono);font-size:.74rem}

/* ---------- KPI strip ---------- */
.ch-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(170px,100%),1fr));
  border-top:1px solid var(--hair);border-bottom:1px solid var(--hair);margin:.4rem 0 1.4rem}
.ch-kpi{padding:1.05rem 1.2rem 1.1rem;border-left:1px solid var(--hair);min-width:0}
.ch-kpi:first-child{border-left:0;padding-left:.2rem}
.ch-kpi .l{font-family:var(--f-display);font-size:.6rem;font-weight:500;letter-spacing:.17em;
  text-transform:uppercase;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ch-kpi .v{font-family:var(--f-display);font-weight:300;font-size:clamp(1.6rem,2.4vw,2.35rem);
  letter-spacing:-.035em;line-height:1.05;margin-top:.55rem;white-space:nowrap;font-variant-numeric:tabular-nums}
.ch-kpi .v .u{font-family:var(--f-sans);font-size:.42em;font-weight:500;letter-spacing:0;color:var(--muted);
  margin-left:.25em}
.ch-kpi .n{margin-top:.45rem;font-size:.8rem;color:var(--muted);line-height:1.35}
.ch-kpi .n.pass{color:var(--pass-ink)} .ch-kpi .n.fail{color:var(--fail-ink)}
.ch-kpi .n.warn{color:var(--warn-ink)} .ch-kpi .n.ice{color:var(--ice-ink)} .ch-kpi .n.heat{color:var(--heat-ink)}
.ch-kpi .v.heat{color:var(--heat-ink)} .ch-kpi .v.ice{color:var(--ice-ink)} .ch-kpi .v.pass{color:var(--pass-ink)}
.ch-kpi .v.fail{color:var(--fail-ink)} .ch-kpi .v.warn{color:var(--warn-ink)}
.ch-kpi .bar{height:3px;border-radius:3px;background:var(--hair);margin-top:.6rem;overflow:hidden}
.ch-kpi .bar>i{display:block;height:100%;border-radius:3px;background:var(--ice)}

/* ---------- section title ---------- */
.ch-sec{display:flex;align-items:baseline;gap:.9rem;margin:2.3rem 0 .9rem;flex-wrap:wrap}
.ch-sec .idx{font-family:var(--f-display);font-size:.62rem;letter-spacing:.2em;color:var(--ice-ink)}
.ch-sec h2{font-family:var(--f-sans) !important;font-size:1.42rem !important;font-weight:600 !important;
  letter-spacing:-.025em !important;margin:0 !important;padding:0 !important}
.ch-sec .note{color:var(--muted);font-size:.9rem;flex:1 1 280px}
.ch-h{font-family:var(--f-sans);font-size:1.02rem;font-weight:600;letter-spacing:-.01em;margin:0 0 .2rem}
.ch-sub{color:var(--muted);font-size:.86rem;line-height:1.5;margin:0 0 .6rem}
.ch-label{font-family:var(--f-display);font-size:.6rem;font-weight:500;letter-spacing:.18em;
  text-transform:uppercase;color:var(--muted)}

/* ---------- notes ---------- */
.ch-note{display:flex;gap:.8rem;padding:.9rem 1.1rem;border-radius:16px;border:1px solid var(--hair);
  background:var(--glass);font-size:.9rem;line-height:1.55}
.ch-note .ic{flex:none;width:1.25rem;height:1.25rem;margin-top:.05rem}
.ch-note.warn{border:1px dashed color-mix(in srgb,var(--warn) 60%,transparent);
  background:color-mix(in srgb,var(--warn) 8%,transparent)}
.ch-note.warn .ic{color:var(--warn-ink)}
.ch-note.fail{border-color:color-mix(in srgb,var(--fail) 50%,transparent);
  background:color-mix(in srgb,var(--fail) 7%,transparent)}
.ch-note.fail .ic{color:var(--fail-ink)}
.ch-note.ice .ic{color:var(--ice-ink)}
.ch-note b{font-weight:600}
.ch-list{margin:0;padding:0;list-style:none;display:flex;flex-direction:column;gap:.7rem}
.ch-list li{display:flex;gap:.75rem;font-size:.9rem;line-height:1.55;color:var(--muted)}
.ch-list li::before{content:"";flex:none;width:6px;height:6px;margin-top:.55rem;border-radius:50%;
  background:var(--ice)}
.ch-list li b{color:var(--ink);font-weight:600}

/* ---------- gauges, bars ---------- */
.ch-band{position:relative;height:46px;margin:.1rem .4rem 0}
.ch-band .track{position:absolute;left:0;right:0;top:21px;height:5px;border-radius:5px;background:var(--hair)}
.ch-band .ok{position:absolute;top:18px;height:11px;border-radius:4px;
  background:color-mix(in srgb,var(--pass) 18%,transparent);border:1px solid color-mix(in srgb,var(--pass) 70%,transparent)}
.ch-band .m{position:absolute;top:15px;width:17px;height:17px;margin-left:-8.5px;border-radius:50%;
  box-shadow:0 0 0 3px color-mix(in srgb,currentColor 0%,transparent)}
.ch-band .m.pass{background:var(--pass)} .ch-band .m.fail{background:var(--fail)}
.ch-band .mv{position:absolute;top:-3px;transform:translateX(-50%);font-family:var(--f-mono);font-size:.74rem;
  font-weight:600;white-space:nowrap}
.ch-band .mv.pass{color:var(--pass-ink)} .ch-band .mv.fail{color:var(--fail-ink)}
.ch-band .e{position:absolute;top:32px;transform:translateX(-50%);font-family:var(--f-mono);font-size:.7rem;
  color:var(--faint)}
.ch-prov{display:flex;height:8px;border-radius:999px;overflow:hidden;background:var(--hair);margin:.35rem 0}
.ch-prov i{display:block;height:100%}
.ch-prov .pass{background:var(--pass)} .ch-prov .ice{background:var(--ice)}
.ch-prov .fail{background:color-mix(in srgb,var(--fail) 70%,transparent)}
.ch-prov .warn{background:repeating-linear-gradient(135deg,var(--warn) 0 5px,
  color-mix(in srgb,var(--warn) 30%,transparent) 5px 9px)}
.ch-legend{display:flex;flex-wrap:wrap;gap:.5rem 1.2rem;font-size:.8rem;color:var(--muted)}
.ch-legend span{display:inline-flex;align-items:center;gap:.45rem}
.ch-legend i{display:inline-block;width:16px;height:7px;border-radius:3px}
.ch-scale{height:9px;border-radius:999px}
.ch-scale-t{display:flex;justify-content:space-between;font-family:var(--f-mono);font-size:.72rem;
  color:var(--muted);margin-top:.3rem}

/* ---------- verdict badge + test rows ---------- */
.ch-verdict{display:inline-flex;align-items:center;justify-content:center;gap:.4rem;min-width:5.6rem;
  height:1.7rem;padding:0 .7rem;border-radius:8px;font-family:var(--f-mono);font-size:.72rem;font-weight:600;
  letter-spacing:.06em}
.ch-verdict.pass{color:var(--pass-ink);background:color-mix(in srgb,var(--pass) 14%,transparent)}
.ch-verdict.fail{color:var(--fail-ink);background:color-mix(in srgb,var(--fail) 13%,transparent)}
.ch-verdict.warn{color:var(--warn-ink);background:color-mix(in srgb,var(--warn) 15%,transparent)}
.ch-verdict.idle{color:var(--muted);background:var(--glass2)}
.ch-big{font-family:var(--f-display);font-weight:300;font-size:2.1rem;letter-spacing:-.035em;line-height:1.05;
  font-variant-numeric:tabular-nums}
.ch-mono{font-family:var(--f-mono);font-variant-numeric:tabular-nums}
.ch-muted{color:var(--muted)}

/* ---------- tables (HTML) ---------- */
.ch-table{width:100%;border-collapse:collapse;font-size:.86rem}
.ch-table th{text-align:left;font-family:var(--f-display);font-size:.58rem;font-weight:500;letter-spacing:.16em;
  text-transform:uppercase;color:var(--muted);padding:.7rem .8rem;border-bottom:1px solid var(--hair2)}
.ch-table td{padding:.62rem .8rem;border-bottom:1px solid var(--hair);vertical-align:middle}
.ch-table td.r,.ch-table th.r{text-align:right}
.ch-table tr:last-child td{border-bottom:0}
.ch-table .mono{font-family:var(--f-mono);font-variant-numeric:tabular-nums}
.ch-table td.mono,.ch-table td.r,.ch-table th{white-space:nowrap}
[class*="st-key-card_"] .ch-scroll{border:0;border-radius:0}
[class*="st-key-card_"] .ch-table td:first-child,[class*="st-key-card_"] .ch-table th:first-child{padding-left:0}
[class*="st-key-card_"] .ch-table td:last-child,[class*="st-key-card_"] .ch-table th:last-child{padding-right:0}
.ch-scroll{overflow:auto;border:1px solid var(--hair);border-radius:16px}

/* ---------- drawings (inline SVG adapts to the theme) ---------- */
.ch-figure{border-radius:18px;border:1px solid var(--hair);padding:.9rem .7rem .5rem;
  background:linear-gradient(var(--glass),var(--glass)),
  linear-gradient(var(--hair) 1px,transparent 1px) 0 0/22px 22px,
  linear-gradient(90deg,var(--hair) 1px,transparent 1px) 0 0/22px 22px}
.ch-figure .cap{display:flex;justify-content:space-between;gap:1rem;padding:0 .5rem .4rem;
  font-family:var(--f-display);font-size:.58rem;letter-spacing:.17em;text-transform:uppercase;color:var(--muted)}
.ch-figure svg{display:block;width:100%;height:auto}
.ch-figscroll{overflow-x:auto}
.ch-figscroll>div{min-width:860px}

/* ---------- home hero: a keyed container painted with the 3D render ---------- */
.st-key-hero_home{position:relative;border-radius:30px;overflow:hidden;border:1px solid var(--hair);
  min-height:min(640px,78vh);padding:3.3rem 3.4rem 3.1rem !important;color:#F1F3F6;gap:0 !important;
  background:linear-gradient(90deg,#04060A 0%,rgba(4,6,10,.97) 30%,rgba(4,6,10,.62) 50%,rgba(4,6,10,0) 70%),
    linear-gradient(0deg,rgba(4,6,10,.9) 0%,rgba(4,6,10,0) 32%),
    url("app/static/img/hero_temperature.jpg") 72% 58%/cover no-repeat,#04060A}
.st-key-hero_home::before{content:"";position:absolute;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(255,90,46,.14) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(255,90,46,.14) 1px,transparent 1px);
  background-size:12.5% 25%;
  -webkit-mask-image:linear-gradient(90deg,#000 0%,rgba(0,0,0,.35) 45%,transparent 75%);
          mask-image:linear-gradient(90deg,#000 0%,rgba(0,0,0,.35) 45%,transparent 75%)}
.st-key-hero_home::after{content:"HVAC";position:absolute;left:-.035em;bottom:-.2em;z-index:0;pointer-events:none;
  font-family:var(--f-display);font-weight:200;font-size:clamp(7rem,19vw,19rem);letter-spacing:-.07em;
  line-height:.8;color:transparent;-webkit-text-stroke:1px rgba(241,243,246,.17)}
.st-key-hero_home>div{position:relative;z-index:1}
.st-key-hero_home [data-testid="stElementContainer"],.st-key-hero_home [data-testid="stLayoutWrapper"],
.st-key-hero_home .stHtml{position:static !important}
.ch-home-text{max-width:41rem}
.ch-home-text .k{font-family:var(--f-display);font-size:.62rem;font-weight:500;letter-spacing:.24em;
  text-transform:uppercase;color:rgba(241,243,246,.62);display:flex;align-items:center;gap:.8rem}
.ch-home-text .k i{width:34px;height:1px;background:rgba(241,243,246,.35)}
.ch-home-text h1{font-family:var(--f-sans) !important;font-weight:640 !important;color:#F4F6F8 !important;
  font-size:clamp(2.7rem,5.4vw,5.3rem) !important;line-height:.97 !important;letter-spacing:-.057em !important;
  margin:1.5rem 0 0 !important;padding:0 !important}
.ch-home-text h1 em{font-family:var(--f-serif);font-weight:400;font-style:italic;letter-spacing:-.02em;color:#9BDCFF}
.ch-home-text h1 .dim{color:rgba(241,243,246,.46)}
.ch-home-text p{max-width:33rem;font-size:1.03rem;line-height:1.62;color:rgba(241,243,246,.66);margin:1.4rem 0 1.6rem}
.ch-home-layer .spec{position:absolute;right:1.6rem;bottom:1.6rem;z-index:3;width:min(330px,36%);padding:1rem 1.15rem 1.1rem;
  border-radius:18px;background:rgba(6,9,13,.6);border:1px solid rgba(241,243,246,.14);backdrop-filter:blur(14px)}
.ch-home-layer .spec .t{display:flex;justify-content:space-between;font-family:var(--f-display);font-size:.56rem;
  letter-spacing:.2em;text-transform:uppercase;color:rgba(241,243,246,.6)}
.ch-home-layer .spec .row{display:flex;justify-content:space-between;align-items:baseline;gap:1rem;margin-top:.8rem;
  font-size:.84rem;color:rgba(241,243,246,.74)}
.ch-home-layer .spec .row b{font-family:var(--f-mono);font-weight:500;color:#F1F3F6}
.ch-home-layer .spec .meter{height:3px;border-radius:3px;background:rgba(241,243,246,.12);margin-top:.38rem;overflow:hidden}
.ch-home-layer .spec .meter i{display:block;height:100%;border-radius:3px}
.ch-home-layer .live{position:absolute;right:1.6rem;top:1.5rem;z-index:3;display:flex;flex-wrap:wrap;gap:.5rem;
  justify-content:flex-end}
.ch-home-layer .live span{display:inline-flex;align-items:center;gap:.5rem;height:1.95rem;padding:0 .85rem;
  border-radius:999px;background:rgba(6,9,13,.55);border:1px solid rgba(241,243,246,.16);
  backdrop-filter:blur(10px);font-size:.76rem;color:rgba(241,243,246,.84)}
.ch-home-layer .live .dot{width:7px;height:7px;border-radius:50%;background:#FF5A2E;animation:ch-pulse 2s infinite}
@keyframes ch-pulse{0%{box-shadow:0 0 0 0 rgba(255,90,46,.55)}70%{box-shadow:0 0 0 9px rgba(255,90,46,0)}
  100%{box-shadow:0 0 0 0 rgba(255,90,46,0)}}
.st-key-hero_cta{gap:.6rem !important;position:relative;z-index:2}
.st-key-cta_main [data-testid="stPageLink-NavLink"],.st-key-cta_ghost [data-testid="stPageLink-NavLink"]{
  border-radius:999px;padding:.7rem 1.3rem .7rem 1.05rem;margin:0;transition:transform .15s,box-shadow .2s,background .2s}
.st-key-cta_main [data-testid="stPageLink-NavLink"]{background:#F1F3F6 !important}
.st-key-cta_main [data-testid="stPageLink-NavLink"] *{color:#05070A !important;font-weight:600}
.st-key-cta_main [data-testid="stPageLink-NavLink"]:hover{box-shadow:0 0 0 6px rgba(124,213,255,.25);transform:translateY(-1px)}
.st-key-cta_ghost [data-testid="stPageLink-NavLink"]{border:1px solid rgba(241,243,246,.32);background:rgba(6,9,13,.35) !important;
  backdrop-filter:blur(8px)}
.st-key-cta_ghost [data-testid="stPageLink-NavLink"] *{color:#F1F3F6 !important;font-weight:500}
.st-key-cta_ghost [data-testid="stPageLink-NavLink"]:hover{background:rgba(241,243,246,.1) !important}


/* ---------- control deck (set-up panel) ---------- */
[class*="st-key-deck_"]{position:relative;background:var(--glass);border:1px solid var(--hair);
  border-radius:var(--r-card);padding:1.05rem 1.35rem 1.2rem}
[class*="st-key-deck_"] [data-testid="stForm"]{border:0;padding:0;background:none}
.ch-deckh{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap;
  padding-bottom:.75rem;margin-bottom:.15rem;border-bottom:1px solid var(--hair)}
.ch-deckh .t{display:flex;align-items:center;gap:.65rem;font-family:var(--f-display);font-size:.6rem;
  font-weight:500;letter-spacing:.2em;text-transform:uppercase;color:var(--muted)}
.ch-deckh .t i{width:7px;height:7px;border-radius:50%;background:var(--ice);
  box-shadow:0 0 0 4px color-mix(in srgb,var(--ice) 18%,transparent)}
.ch-deckh .r{font-size:.8rem;color:var(--faint)}
.ch-group{font-family:var(--f-display);font-size:.56rem;font-weight:500;letter-spacing:.2em;
  text-transform:uppercase;color:var(--faint);padding:.55rem 0 .3rem;margin:0}
[data-testid="stFormSubmitButton"] button{min-height:2.85rem}

/* ---------- segmented controls + pills: ink for the active choice ---------- */
button[data-variant="segmented_control"],button[data-variant="pills"]{transition:background .15s,border-color .15s;
  background:transparent !important;border-color:var(--hair2) !important}
button[data-variant="segmented_control"] p,button[data-variant="pills"] p{color:var(--muted);font-size:.86rem;
  font-weight:500}
button[data-variant="pills"]{background:var(--glass) !important}
button[data-variant="segmented_control"]:hover,button[data-variant="pills"]:hover{background:var(--glass2) !important}
button[data-variant="segmented_control"]:hover p,button[data-variant="pills"]:hover p{color:inherit}
button[data-variant="segmented_control"][aria-checked="true"],button[data-variant="pills"][aria-checked="true"],
button[data-variant="pills"][aria-pressed="true"]{
  background:var(--ice) !important;border-color:var(--ice) !important;z-index:1}
button[data-variant="segmented_control"][aria-checked="true"] p,button[data-variant="pills"][aria-checked="true"] p,
button[data-variant="pills"][aria-pressed="true"] p,
button[data-variant="segmented_control"][aria-checked="true"] [data-testid="stIconMaterial"]{
  color:#04121B !important;font-weight:600}

/* ---------- meta line under a hero ---------- */
.ch-meta{display:flex;flex-wrap:wrap;gap:.45rem;margin:-.4rem 0 1.4rem}

/* ---------- verdict tiles ---------- */
.ch-tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.75rem;margin:0 0 1.3rem}
.ch-tile{position:relative;overflow:hidden;border:1px solid var(--hair);border-radius:18px;
  padding:.95rem 1.1rem 1rem;background:var(--glass);--acc:var(--idle);--acc-ink:var(--muted)}
.ch-tile::before{content:"";position:absolute;left:0;top:0;right:0;height:2px;background:var(--acc)}
.ch-tile .l{display:flex;align-items:center;gap:.5rem;font-family:var(--f-display);font-size:.58rem;
  font-weight:500;letter-spacing:.2em;text-transform:uppercase;color:var(--muted)}
.ch-tile .l i{width:7px;height:7px;border-radius:50%;background:var(--acc)}
.ch-tile .v{font-family:var(--f-display);font-weight:300;font-size:clamp(2rem,3.2vw,2.8rem);
  letter-spacing:-.045em;line-height:1;margin-top:.75rem;color:var(--acc-ink);font-variant-numeric:tabular-nums}
.ch-tile .n{font-size:.78rem;color:var(--muted);margin-top:.45rem;line-height:1.4}
.ch-tile.pass{--acc:var(--pass);--acc-ink:var(--pass-ink)} .ch-tile.fail{--acc:var(--fail);--acc-ink:var(--fail-ink)}
.ch-tile.warn{--acc:var(--warn);--acc-ink:var(--warn-ink)} .ch-tile.ice{--acc:var(--ice);--acc-ink:var(--ice-ink)}
.ch-tile.zero .v{color:var(--faint)} .ch-tile.zero::before{opacity:.35}

/* ---------- one card per test (results) ---------- */
.ch-test{position:relative;overflow:hidden;border:1px solid var(--hair);border-radius:var(--r-card);
  background:var(--glass);padding:1.25rem 1.45rem 1.3rem 1.7rem;margin:0 0 .85rem;--acc:var(--idle)}
.ch-test::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--acc)}
.ch-test.pass{--acc:var(--pass)} .ch-test.fail{--acc:var(--fail)} .ch-test.warn{--acc:var(--warn)}
.ch-test .hd{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem}
.ch-test .no{font-family:var(--f-display);font-size:.58rem;letter-spacing:.2em;color:var(--faint)}
.ch-test .nm{font-size:1.16rem;font-weight:640;letter-spacing:-.02em;margin:.25rem 0 .2rem}
.ch-test .wh{font-size:.88rem;color:var(--muted);line-height:1.5;max-width:70ch}
.ch-test .bd{display:grid;grid-template-columns:minmax(200px,.8fr) minmax(0,2fr);gap:1.6rem;margin-top:1.1rem;
  padding-top:1rem;border-top:1px solid var(--hair)}
.ch-test .tv{font-family:var(--f-display);font-weight:300;font-size:clamp(1.7rem,2.6vw,2.35rem);
  letter-spacing:-.04em;line-height:1.05;font-variant-numeric:tabular-nums}
.ch-test .tv.pass{color:var(--pass-ink)} .ch-test .tv.fail{color:var(--fail-ink)} .ch-test .tv.warn{color:var(--warn-ink)}
.ch-test .ml{font-family:var(--f-display);font-size:.56rem;letter-spacing:.18em;text-transform:uppercase;
  color:var(--muted);margin-bottom:.5rem}
.ch-test .mu{font-family:var(--f-mono);font-size:.76rem;color:var(--faint);margin-top:.35rem}
.ch-crit{padding:.1rem 0 .7rem}
.ch-crit+.ch-crit{border-top:1px dashed var(--hair);padding-top:.7rem}
.ch-crit .ct{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;font-size:.88rem}
.ch-crit .ct b{font-weight:600}
.ch-crit .ct span{font-family:var(--f-mono);font-size:.76rem;color:var(--muted);white-space:nowrap}
.ch-crit .inc{font-size:.78rem;color:var(--warn-ink);margin-top:.15rem}
.ch-test .why{margin-top:.7rem}
.ch-test .oth{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.9rem}
.ch-test .stop{margin-top:1rem;padding:.8rem 1rem;border-radius:14px;background:var(--glass2);font-size:.88rem;
  color:var(--muted);line-height:1.55}
.ch-test .stop b{color:inherit}

/* ---------- stepper ---------- */
.ch-steps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin:0 0 1.5rem}
.ch-step{position:relative;padding:1rem 1.2rem 0 0}
.ch-step::before{content:"";position:absolute;left:0;right:.6rem;top:0;height:2px;border-radius:2px;background:var(--hair2)}
.ch-step.done::before{background:var(--ice)}
.ch-step.now::before{background:linear-gradient(90deg,var(--ice),var(--hair2))}
.ch-step .n{font-family:var(--f-display);font-size:.58rem;font-weight:500;letter-spacing:.2em;color:var(--faint)}
.ch-step.done .n,.ch-step.now .n{color:var(--ice-ink)}
.ch-step .t{font-weight:620;font-size:.96rem;letter-spacing:-.01em;margin-top:.4rem}
.ch-step .s{font-size:.8rem;color:var(--muted);margin-top:.15rem;line-height:1.4;overflow:hidden;
  text-overflow:ellipsis;white-space:nowrap}

/* ---------- test plan (standards and the tests each one runs) ---------- */
.ch-plan{display:flex;flex-direction:column;gap:.15rem;margin:.1rem 0 .2rem}
.ch-plan .row{display:flex;justify-content:space-between;gap:1rem;font-size:.86rem;padding:.42rem 0;
  border-bottom:1px solid var(--hair)}
.ch-plan .row:last-child{border-bottom:0}
.ch-plan .row span:last-child{font-family:var(--f-mono);font-size:.74rem;color:var(--muted);white-space:nowrap}
.ch-plan .row.off{opacity:.4;text-decoration:line-through}

/* ---------- drawings: inline SVG coloured from the theme text colour ---------- */
.ch-figure{position:relative}
.dw{color:inherit}
.dw text{font-family:var(--f-mono);font-size:11px;fill:color-mix(in srgb,currentColor 60%,transparent)}
.dw text.hd{font-family:var(--f-display);font-size:9.5px;letter-spacing:.18em;
  fill:color-mix(in srgb,currentColor 55%,transparent)}
.dw text.un{fill:color-mix(in srgb,currentColor 85%,transparent);font-size:10px}
.dw .b{fill:color-mix(in srgb,currentColor 4%,transparent);stroke:color-mix(in srgb,currentColor 62%,transparent);
  stroke-width:1.3}
.dw .cav{fill:color-mix(in srgb,currentColor 5%,transparent)}
.dw .lv{fill:none;stroke:color-mix(in srgb,currentColor 32%,transparent);stroke-dasharray:2 4}
.dw .duct{fill:none;stroke:var(--ice);stroke-width:5;stroke-linecap:round;opacity:.45}
.dw .out{fill:var(--ice);stroke:var(--ice);opacity:.9}
.dw .outl{fill:none;stroke:var(--ice);stroke-width:3;opacity:.85}
.dw .perf{fill:var(--ice);opacity:.13}
.dw .win{fill:color-mix(in srgb,var(--ice) 16%,transparent);stroke:color-mix(in srgb,var(--ice) 60%,transparent)}
.dw .wine{fill:none;stroke:var(--ice);stroke-width:3}
.dw .door{fill:color-mix(in srgb,var(--heat) 24%,transparent);stroke:var(--heat);stroke-width:1.2}
.dw .doorl{stroke:var(--heat);stroke-width:.8}
.dw .unit{fill:color-mix(in srgb,currentColor 16%,transparent);stroke:color-mix(in srgb,currentColor 42%,transparent)}
.dw .unitd{fill:none;stroke:color-mix(in srgb,currentColor 58%,transparent);stroke-width:1.4;stroke-dasharray:6 4}
.dw .ret{fill:var(--violet)}
.dw .seat{fill:color-mix(in srgb,currentColor 26%,transparent)}
.dw .floor{fill:color-mix(in srgb,currentColor 2%,transparent)}
.dw .hatch{stroke:color-mix(in srgb,var(--warn) 55%,transparent);stroke-width:1.1}
.dw .dim{fill:none;stroke:color-mix(in srgb,currentColor 45%,transparent);stroke-width:1}
.dw .mk{fill:color-mix(in srgb,currentColor 55%,transparent)}
.dw .sun{fill:var(--warn-ink)}
.dw .cell{stroke:none}
.dw .flow{stroke:var(--ice);stroke-width:1.6}
.dw .pm{stroke:#fff;stroke-width:1.5}
.dw text.pl{font-weight:700;font-size:11px;stroke:#fff;stroke-width:2.6px;paint-order:stroke}
.ch-figure .foot{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:.8rem 2rem;
  padding:.7rem .5rem .2rem}
.ch-figure .foot .ch-scale-w{width:min(360px,100%)}
.ch-scale-n{font-family:var(--f-display);font-size:.56rem;letter-spacing:.18em;text-transform:uppercase;
  color:var(--muted);margin-bottom:.35rem}

/* ---------- media panels (2D playback, 3D view): always dark, like a screen ---------- */
[class*="st-key-media_"]{position:relative;border-radius:var(--r-card);overflow:hidden;
  border:1px solid color-mix(in srgb,currentColor 14%,transparent);background:#05070A;padding:0 !important;gap:0 !important}
[class*="st-key-media_"] iframe{display:block;border-radius:0}
[class*="st-key-media_"] [data-testid="stElementContainer"]{margin:0}

/* ---------- two-column notes: what the model can / cannot tell ---------- */
.ch-cando{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:.8rem}
.ch-cando>div{border:1px solid var(--hair);border-radius:18px;padding:1rem 1.15rem;background:var(--glass)}
.ch-cando h4{font-family:var(--f-display) !important;font-size:.6rem !important;font-weight:500 !important;
  letter-spacing:.2em !important;text-transform:uppercase;margin:0 0 .7rem !important;padding:0 !important;color:var(--muted)}
.ch-cando .yes h4{color:var(--pass-ink)} .ch-cando .no h4{color:var(--warn-ink)}

/* ---------- sensor group cards ---------- */
.ch-why{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));gap:.75rem}
.ch-why>div{border:1px solid var(--hair);border-radius:18px;padding:.95rem 1.1rem;background:var(--glass)}
.ch-why .g{display:flex;align-items:center;gap:.6rem;font-weight:620;font-size:.92rem;margin-bottom:.4rem}
.ch-why .g i{width:10px;height:10px;border-radius:50%}
.ch-why .g span{font-family:var(--f-mono);font-size:.74rem;color:var(--muted);font-weight:500}
.ch-why p{margin:0;font-size:.84rem;line-height:1.55;color:var(--muted)}
.ch-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:.45rem;vertical-align:.02em}

/* ---------- empty state ---------- */
.ch-empty{border:1px dashed var(--hair2);border-radius:var(--r-card);padding:1.6rem 1.6rem 1.4rem;
  background:var(--glass)}
.ch-empty .big{font-family:var(--f-display);font-weight:200;font-size:2.4rem;letter-spacing:-.05em;
  color:var(--faint);-webkit-text-fill-color:transparent;-webkit-text-stroke:1px currentColor;line-height:1}

/* metro-line navigation built from st.page_link */
[class*="st-key-line_"]{position:relative}
[class*="st-key-line_"] [data-testid="stHorizontalBlock"]{position:relative;gap:.6rem}
[class*="st-key-line_"] [data-testid="stHorizontalBlock"]::before{content:"";position:absolute;left:2%;right:2%;
  top:27px;height:2px;background:repeating-linear-gradient(90deg,var(--hair2) 0 8px,transparent 8px 14px)}
.ch-stop{display:flex;flex-direction:column;align-items:flex-start;gap:.35rem;position:relative;z-index:1}
.ch-stop .pin{width:18px;height:18px;border-radius:50%;border:2px solid var(--hair2);margin-top:18px;
  background:var(--glass2);backdrop-filter:blur(4px)}
.ch-stop.done .pin{border-color:var(--ice);background:var(--ice);box-shadow:0 0 0 5px color-mix(in srgb,var(--ice) 18%,transparent)}
.ch-stop.alert .pin{border-color:var(--heat);background:color-mix(in srgb,var(--heat) 25%,transparent)}
.ch-stop.plan .pin{border-style:dashed}
.ch-stop .no{font-family:var(--f-display);font-size:.56rem;letter-spacing:.2em;color:var(--faint);margin-top:.35rem}
.ch-stop .s{font-size:.8rem;line-height:1.4;color:var(--muted);min-height:2.3em}
.ch-stop-plan{font-weight:600;font-size:.92rem;line-height:1.6;opacity:.5;margin:0;padding:.02rem 0 .3rem}
[class*="st-key-line_"] [data-testid="stPageLink-NavLink"]{padding:.1rem 0;margin:0;background:none !important}
[class*="st-key-line_"] [data-testid="stPageLink-NavLink"] p{font-weight:600;font-size:.92rem}
[class*="st-key-line_"] [data-testid="stPageLink-NavLink"]:hover p{color:var(--ice-ink)}

.ch-foot{margin-top:4rem;padding-top:1.2rem;border-top:1px solid var(--hair);display:flex;flex-wrap:wrap;
  justify-content:space-between;gap:.6rem 2rem;font-size:.78rem;color:var(--faint)}
.ch-foot b{font-family:var(--f-display);font-weight:500;letter-spacing:.18em;font-size:.6rem;color:var(--muted)}

@media (max-width: 900px){
  .ch-tiles{grid-template-columns:repeat(2,minmax(0,1fr))}
  .ch-steps{grid-template-columns:repeat(2,minmax(0,1fr));row-gap:1rem}
  .ch-test .bd{grid-template-columns:1fr;gap:1rem}
  .st-key-hero_home{padding:2.2rem 1.6rem 2rem !important;min-height:0}
  .ch-home-layer .spec{position:relative;right:auto;bottom:auto;width:auto;margin:1.4rem 0 0}
  .ch-home-layer .live{position:relative;right:auto;top:auto;justify-content:flex-start;margin-bottom:1.2rem}
  .ch-home-layer{display:flex;flex-direction:column}
  .ch-home-layer .live{order:1} .ch-home-layer .ch-home-text{order:2} .ch-home-layer .spec{order:3}
}
@media (max-width: 760px){
  [data-testid="stMainBlockContainer"]{padding-left:1rem;padding-right:1rem}
  .ch-kpi{border-left:0;padding-left:.2rem}
  .ch-hero::after{font-size:5.2rem;top:.35em}
}
/* ---------- entrance: a short rise when a screen opens (not on every rerun) ---------- */
@keyframes ch-rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.ch-hero,.st-key-hero_home{animation:ch-rise .55s cubic-bezier(.2,.7,.2,1) both}
.ch-kpis,.ch-tiles,.ch-steps{animation:ch-rise .55s .08s cubic-bezier(.2,.7,.2,1) both}
.ch-test,.ch-tile,.ch-why>div,.ch-cando>div{transition:border-color .2s,background .2s}
.ch-test:hover,.ch-tile:hover,.ch-why>div:hover,.ch-cando>div:hover{border-color:var(--hair2)}
@media (prefers-reduced-motion: reduce){
  .ch-home-layer .live .dot{animation:none}
  .ch-hero,.st-key-hero_home,.ch-kpis,.ch-tiles,.ch-steps{animation:none}
}
"""

_ICON_PATHS = {
    "alert": "<path d='M12 3.5 2.5 20h19z'/><path d='M12 10v4.5M12 17.5h.01'/>",
    "info": "<circle cx='12' cy='12' r='9'/><path d='M12 11v5M12 7.5h.01'/>",
    "check": "<path d='m5 12.5 4.5 4.5L19 7.5'/>",
    "x": "<path d='M6 6l12 12M18 6 6 18'/>",
}


def _icon_css() -> str:
    """One CSS mask per icon (inline SVG would be removed by the HTML sanitizer)."""
    from urllib.parse import quote
    out = []
    for name, paths in _ICON_PATHS.items():
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' "
               f"stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>{paths}</svg>")
        url = "url(\"data:image/svg+xml," + quote(svg) + "\")"
        out.append(f".ic-{name}{{-webkit-mask:{url} center/contain no-repeat;mask:{url} center/contain no-repeat}}")
    return ".ic{display:inline-block;flex:none;background:currentColor;vertical-align:-.15em}" + "".join(out)


def icon(name: str, size: int = 18) -> str:
    return f'<i class="ic ic-{name}" style="width:{size}px;height:{size}px" aria-hidden="true"></i>'


def html(markup: str) -> None:
    """Render a block of markup in the page (not iframed, theme-aware)."""
    st.html(markup)


def inject() -> None:
    st.html(f"<style>{CSS}{_icon_css()}</style>")


def raw(markup: str) -> None:
    """Render markup that holds inline SVG (st.html would strip it). Trusted,
    generated markup only: drawings from ui.drawing / ui.airviz."""
    st.markdown(markup, unsafe_allow_html=True, anchors=False)


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------
def hero(index: str, section: str, page: str, statement: str, dim: str = "",
         lede: str = "", tags: Iterable[str] = ()) -> None:
    """Two-tone statement header with the page number drawn large behind it.

    `statement` and `dim` may contain <em> (serif accent; class heat/pass/fail/warn
    changes its colour). They are written by the screens from model numbers."""
    tag_html = f'<div class="tags">{"".join(tags)}</div>' if tags else ""
    dim_html = f' <span class="dim">{dim}</span>' if dim else ""
    html(f'<section class="ch-hero" data-n="{escape(index)}"><div class="ch-kicker">'
         f'<span class="idx">{escape(index)}</span><span>{escape(section)}</span>'
         f'<span class="bar"></span><span>{escape(page)}</span></div>'
         f'<h1 class="ch-statement">{statement}{dim_html}</h1>'
         + (f'<p class="ch-lede">{lede}</p>' if lede else "") + tag_html + "</section>")


def meta(chips: Iterable[str]) -> None:
    """A row of chips under a hero (made with chip())."""
    html(f'<div class="ch-meta">{"".join(chips)}</div>')


def deck_head(title: str, right: str = "") -> None:
    """Title line of a set-up panel (a container keyed deck_*)."""
    html(f'<div class="ch-deckh"><span class="t"><i></i>{escape(title)}</span>'
         f'<span class="r">{right}</span></div>')


def group(title: str) -> None:
    html(f'<p class="ch-group">{escape(title)}</p>')


def tiles(items: Sequence[dict]) -> None:
    """Big-number tiles: dicts with l (label), v (value), n (note), tone."""
    out = []
    for it in items:
        tone = it.get("tone", "")
        zero = " zero" if str(it["v"]) in ("0", "-") else ""
        out.append(f'<div class="ch-tile {tone}{zero}"><div class="l"><i></i>{escape(it["l"])}</div>'
                   f'<div class="v">{escape(str(it["v"]))}</div>'
                   + (f'<div class="n">{it["n"]}</div>' if it.get("n") else "") + "</div>")
    html(f'<div class="ch-tiles">{"".join(out)}</div>')


def steps(items: Sequence[tuple[str, str, str]]) -> None:
    """Stepper: (title, status line, state) with state '', 'now' or 'done'."""
    out = [f'<div class="ch-step {state}"><div class="n">{n + 1:02d}</div>'
           f'<div class="t">{escape(title)}</div><div class="s">{escape(sub)}</div></div>'
           for n, (title, sub, state) in enumerate(items)]
    html(f'<div class="ch-steps">{"".join(out)}</div>')


def cando(can: Iterable[str], cannot: Iterable[str],
          titles: tuple[str, str] = ("What it can tell you", "What it cannot tell you (yet)")) -> None:
    def ul(xs):
        return '<ul class="ch-list">' + "".join(f"<li><span>{x}</span></li>" for x in xs) + "</ul>"
    html(f'<div class="ch-cando"><div class="yes"><h4>{escape(titles[0])}</h4>{ul(can)}</div>'
         f'<div class="no"><h4>{escape(titles[1])}</h4>{ul(cannot)}</div></div>')


def empty(big: str, title: str, text: str) -> None:
    html(f'<div class="ch-empty"><div class="big">{escape(big)}</div>'
         f'<p class="ch-h" style="margin-top:.9rem">{escape(title)}</p><p class="ch-sub">{text}</p></div>')


def chip(text: str, tone: str = "", dot: bool = False, mono: bool = False) -> str:
    cls = " ".join(x for x in ("ch-chip", tone, "mono" if mono else "") if x)
    return f'<span class="{cls}">{"<span class=dot></span>" if dot else ""}{escape(text)}</span>'


def kpis(items: Sequence[dict]) -> None:
    """items: dicts with l (label), v (value), u (unit), n (note), tone (note tone),
    vtone (value tone), bar (0..1 fill)."""
    cells = []
    for it in items:
        u = f'<span class="u">{escape(it["u"])}</span>' if it.get("u") else ""
        bar = (f'<div class="bar"><i style="width:{max(0.0, min(1.0, it["bar"])) * 100:.0f}%;'
               f'background:{it.get("barc", "var(--ice)")}"></i></div>' if it.get("bar") is not None else "")
        note = (f'<div class="n {it.get("tone", "")}">{it["n"]}</div>' if it.get("n") else "")
        cells.append(f'<div class="ch-kpi"><div class="l">{escape(it["l"])}</div>'
                     f'<div class="v {it.get("vtone", "")}">{escape(str(it["v"]))}{u}</div>{bar}{note}</div>')
    html(f'<div class="ch-kpis">{"".join(cells)}</div>')


def section(index: str, title: str, note: str = "") -> None:
    html(f'<div class="ch-sec"><span class="idx">{escape(index)}</span><h2>{escape(title)}</h2>'
         + (f'<span class="note">{note}</span>' if note else "") + "</div>")


def heading(title: str, sub: str = "") -> None:
    html(f'<div><p class="ch-h">{escape(title)}</p>'
         + (f'<p class="ch-sub">{sub}</p>' if sub else "") + "</div>")


def note(text: str, tone: str = "", icon_name: str | None = None) -> None:
    ic = icon(icon_name or {"warn": "alert", "fail": "alert"}.get(tone, "info"), 20)
    html(f'<div class="ch-note {tone}">{ic}<div>{text}</div></div>')


def bullets(items: Iterable[str]) -> None:
    html('<ul class="ch-list">' + "".join(f"<li><span>{x}</span></li>" for x in items) + "</ul>")


def verdict(v: str) -> str:
    tone = VERDICT_TONE.get(v, "idle")
    ic = {"pass": "check", "fail": "x", "warn": "alert"}.get(tone)
    return (f'<span class="ch-verdict {tone}">{icon(ic, 13) if ic else ""}{escape(v)}</span>')


def band(value: float, lo: float, hi: float, ok_lo: float, ok_hi: float, passed: bool,
         label: str, edges: tuple[str, str], aria: str) -> str:
    """Measured value on a track with the passing band highlighted."""
    def pct(x):
        return max(0.0, min(100.0, (x - lo) / (hi - lo) * 100)) if hi > lo else 50.0
    tone = "pass" if passed else "fail"
    a, b = pct(ok_lo), pct(ok_hi)
    m = pct(value)
    e1 = f'<span class="e" style="left:{a:.1f}%">{escape(edges[0])}</span>' if edges[0] else ""
    e2 = f'<span class="e" style="left:{b:.1f}%">{escape(edges[1])}</span>' if edges[1] else ""
    return (f'<div class="ch-band" role="img" aria-label="{escape(aria)}"><span class="track"></span>'
            f'<span class="ok" style="left:{a:.1f}%;width:{max(b - a, 0.8):.1f}%"></span>{e1}{e2}'
            f'<span class="m {tone}" style="left:{m:.1f}%"></span>'
            f'<span class="mv {tone}" style="left:{m:.1f}%">{escape(label)}</span></div>')


def provenance(counts: dict[str, int]) -> str:
    """Stacked bar of field statuses: keys pass / ice / warn / fail."""
    total = sum(counts.values()) or 1
    return '<div class="ch-prov">' + "".join(
        f'<i class="{k}" style="width:{v / total * 100:.2f}%"></i>' for k, v in counts.items() if v) + "</div>"


def legend(items: Iterable[tuple[str, str]], style: str = "bar") -> str:
    out = []
    for colour, text in items:
        if style == "line":
            sw = f'<i style="height:2px;background:{colour}"></i>'
        elif style == "dash":
            sw = f'<i style="height:0;border-top:2px dashed {colour};background:none"></i>'
        else:
            sw = f'<i style="background:{colour}"></i>'
        out.append(f"<span>{sw}{text}</span>")
    return '<div class="ch-legend">' + "".join(out) + "</div>"


def scale(stops: Sequence[str], ticks: Sequence[str], name: str = "") -> str:
    grad = ", ".join(stops)
    head = f'<div class="ch-scale-n">{escape(name)}</div>' if name else ""
    return (f'<div class="ch-scale-w">{head}<div class="ch-scale" style="background:linear-gradient(90deg,{grad})"></div>'
            f'<div class="ch-scale-t">{"".join(f"<span>{escape(t)}</span>" for t in ticks)}</div></div>')


def figure(svg: str, caption_left: str = "", caption_right: str = "", scroll: bool = True,
           foot: str = "") -> None:
    """A drawing on blueprint paper. `svg` uses the .dw classes (theme-aware)."""
    cap = (f'<div class="cap"><span>{escape(caption_left)}</span><span>{escape(caption_right)}</span></div>'
           if caption_left or caption_right else "")
    body = f'<div class="ch-figscroll"><div>{svg}</div></div>' if scroll else svg
    raw(f'<div class="ch-figure">{cap}{body}' + (f'<div class="foot">{foot}</div>' if foot else "")
        + "</div>")


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], right: Iterable[int] = (),
          mono: Iterable[int] = (), max_height: int | None = None) -> None:
    right, mono = set(right), set(mono)
    th = "".join(f'<th class="{"r" if i in right else ""}">{escape(h)}</th>' for i, h in enumerate(headers))
    trs = []
    for r in rows:
        tds = "".join(f'<td class="{" ".join(c for c in ("r" if i in right else "", "mono" if i in mono else "") if c)}">'
                      f"{cell}</td>" for i, cell in enumerate(r))
        trs.append(f"<tr>{tds}</tr>")
    style = f' style="max-height:{max_height}px"' if max_height else ""
    html(f'<div class="ch-scroll"{style}><table class="ch-table"><thead><tr>{th}</tr></thead>'
         f'<tbody>{"".join(trs)}</tbody></table></div>')


def footer() -> None:
    html('<div class="ch-foot"><span><b>RAILWAY HVAC</b>&nbsp;&nbsp;Virtual test facility · '
         'EOG International senior design project</span><span>Every number is traced to a standard, '
         'a datasheet or a labelled assumption.</span></div>')


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
def style_chart(ch, height: int = 260):
    """Shared look for Altair charts (colours follow the active theme)."""
    return (ch.properties(height=height)
            .configure(font="Geist", background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelFont="Geist Mono", labelFontSize=11, titleFont="Geist",
                            titleFontSize=11.5, titleFontWeight=500, domain=False, ticks=False,
                            labelPadding=6, gridDash=[2, 4], gridOpacity=0.5)
            .configure_legend(labelFont="Geist", labelFontSize=12, titleFontSize=11,
                              symbolStrokeWidth=3, orient="bottom", title=None))


def page(title: str) -> None:
    """Every screen starts here: the stylesheet (once per run)."""
    inject()
