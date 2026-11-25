"""2D playback of a time run (core.transient): plan + side section, play / scrub.

Display only. Python lays out the cell rectangles and packs the frames as
JSON; a small script in the page recolours the cells for each frame. Same
colour scales as ui.airviz and the 3D view. The player is always dark (like a
screen), in the look of the rest of the interface; shown with st.iframe.
"""

from __future__ import annotations

import json

import numpy as np

from core.transient import TransientResult
from ui.airviz import SCALES

W_PX = 1100


def _layout(r: TransientResult) -> dict:
    g = r.geometry
    m, top_plan = 58.0, 30.0
    s = (W_PX - 2 * m) / g.ext_length
    nx = r.frames[0].T.shape[0]
    x0 = (g.ext_length - g.int_length) / 2
    cw = g.int_width / 3
    W = g.ext_width

    def X(x):
        return m + x * s

    plan_y0 = top_plan
    plan = []
    for i in range(nx):
        for j in range(3):
            y_top = g.int_width / 2 - j * cw
            plan.append([X(x0 + i * r.dx), plan_y0 + (W / 2 - y_top) * s, r.dx * s + 0.6,
                         cw * s + 0.6])
    plan_h = W * s
    side_top = plan_y0 + plan_h + 84
    zs = (0.0, 0.5, 1.7, g.int_height)
    sz = 1.6 * s

    def Z(z):
        return side_top + (g.int_height - z) * sz

    side = []
    for i in range(nx):
        for k in range(3):
            side.append([X(x0 + i * r.dx), Z(zs[k + 1]), r.dx * s + 0.6,
                         (zs[k + 1] - zs[k]) * sz + 0.6])
    doors = []
    for d in g.doors:
        yy = plan_y0 if d.side == "left" else plan_y0 + plan_h
        doors.append({"side": d.side, "x": X(d.x0), "w": d.width * s, "y": yy,
                      "side_y": Z(0), "side_h": d.height * sz})
    units = [{"x": X(u.x - u.length / 2), "w": u.length * s, "name": u.name}
             for u in g.units]
    probes = {}
    for name, (i, j, k) in r.probe_cells.items():
        if k == 1:
            px, py, pw, ph = plan[i * 3 + j]
            probes[name.split(" [")[0]] = [px + pw / 2, py + ph / 2]
    layers = [[Z((zs[k] + zs[k + 1]) / 2), n] for k, n in enumerate(("FLOOR", "OCC.", "UPPER"))]
    return {"plan": plan, "side": side, "doors": doors, "units": units, "probes": probes,
            "body": [X(0), plan_y0, g.ext_length * s, plan_h],
            "side_body": [X(0), Z(g.int_height) - 24, g.ext_length * s, g.int_height * sz + 32],
            "layers": layers, "height": Z(0) + 22, "sunny": r.scenario.outside.sunny_side,
            "solar": r.scenario.outside.solar}


def layout_height(r: TransientResult) -> float:
    """Drawing height in px at the native width (W_PX)."""
    return _layout(r)["height"]


def _frames(r: TransientResult) -> dict:
    out = {"t": [], "doors": [], "occ": [], "T_plan": [], "T_side": [], "C_plan": [],
           "C_side": [], "mean": [], "load": []}
    load_keys = [k for k in r.series if k.startswith("part load")]
    for f in r.frames:
        i = int(round(f.t / r.scenario.dt_s))
        out["t"].append(f.t)
        out["doors"].append(f.doors or "")
        out["occ"].append(round(f.occupancy, 2))
        out["T_plan"].append(np.round(f.T[:, :, 1].reshape(-1), 2).tolist())
        out["T_side"].append(np.round(f.T.mean(axis=1).reshape(-1), 2).tolist())
        out["C_plan"].append(np.round(f.co2[:, :, 1].reshape(-1)).tolist())
        out["C_side"].append(np.round(f.co2.mean(axis=1).reshape(-1)).tolist())
        out["mean"].append(round(float(r.series["occupied mean [degC]"][i]), 2))
        out["load"].append(round(float(np.mean([r.series[k][i] for k in load_keys])), 2))
    return out


def html(r: TransientResult, fixed_scale: bool = False) -> str:
    lay = _layout(r)
    fr = _frames(r)
    scales = {}
    for q, key in (("T", "T"), ("CO2", "C")):
        label, unit, lo, hi, stops = SCALES[q]
        if not fixed_scale:
            allv = np.array(fr[f"{key}_plan"] + fr[f"{key}_side"])
            lo, hi = float(allv.min()), float(allv.max())
            pad = max(0.0, (2.0 if q == "T" else 100.0) - (hi - lo)) / 2
            lo, hi = lo - pad, hi + pad
        scales[key] = {"label": label, "unit": unit, "lo": lo, "hi": hi, "stops": stops}
    data = json.dumps({"lay": lay, "fr": fr, "scales": scales, "name": r.scenario.name,
                       "setpoint": r.scenario.setpoint, "T_out": r.scenario.outside.T_out,
                       "duration": r.scenario.duration_s})
    return TEMPLATE.replace("__DATA__", data).replace("__W__", str(W_PX)) \
        .replace("__H__", str(int(lay["height"]) + 4))


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8">
<style>
@font-face{font-family:"Geist";src:url("app/static/fonts/geist.woff2") format("woff2");font-weight:100 900}
@font-face{font-family:"Geist Mono";src:url("app/static/fonts/geist-mono.woff2") format("woff2");font-weight:100 900}
@font-face{font-family:"Unbounded";src:url("app/static/fonts/unbounded.woff2") format("woff2");font-weight:200 900}
:root{--ink:#E9ECF1;--muted:rgba(233,236,241,.58);--faint:rgba(233,236,241,.36);--hair:rgba(233,236,241,.12);
  --ice:#7CD5FF;--heat:#FF5A2E;--glass:rgba(255,255,255,.035)}
*{box-sizing:border-box}
html,body{margin:0;background:#05070A;color:var(--ink);font-family:"Geist",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
#wrap{padding:18px 22px 20px;background:radial-gradient(120% 90% at 50% 0%,#0E141B 0%,#05070A 62%)}
.top{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.k{font-family:"Unbounded",sans-serif;font-size:9.5px;letter-spacing:.22em;text-transform:uppercase;color:var(--muted)}
.clock{font-family:"Unbounded",sans-serif;font-weight:300;font-size:30px;letter-spacing:-.04em;margin-left:14px;font-variant-numeric:tabular-nums}
.dur{font-family:"Geist Mono",monospace;font-size:12px;color:var(--faint);margin-left:6px}
.state{display:inline-flex;align-items:center;gap:8px;height:30px;padding:0 14px;border-radius:999px;border:1px solid var(--hair);
  font-size:12.5px;color:var(--muted);background:var(--glass)}
.state i{width:7px;height:7px;border-radius:50%;background:var(--faint)}
.state.open{color:#FFD9CC;border-color:rgba(255,90,46,.55);background:rgba(255,90,46,.12)}
.state.open i{background:var(--heat);animation:pulse 1.6s infinite}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(255,90,46,.6)}70%{box-shadow:0 0 0 8px rgba(255,90,46,0)}100%{box-shadow:0 0 0 0 rgba(255,90,46,0)}}
.tl{position:relative;height:30px;margin:14px 0 6px}
.tl .track{position:absolute;left:0;right:0;top:13px;height:4px;border-radius:4px;background:var(--hair)}
.tl .seg{position:absolute;top:10px;height:10px;border-radius:3px;background:var(--heat);opacity:.85}
.tl .prog{position:absolute;left:0;top:13px;height:4px;border-radius:4px;background:var(--ice)}
.tl input{position:absolute;inset:0;width:100%;margin:0;background:none;-webkit-appearance:none;appearance:none;cursor:pointer}
.tl input::-webkit-slider-runnable-track{height:30px;background:transparent}
.tl input::-webkit-slider-thumb{-webkit-appearance:none;width:16px;height:16px;margin-top:7px;border-radius:50%;background:#fff;
  box-shadow:0 0 0 5px rgba(124,213,255,.22)}
.tl input::-moz-range-thumb{width:16px;height:16px;border:0;border-radius:50%;background:#fff}
.tl input::-moz-range-track{background:transparent}
.ticks{display:flex;justify-content:space-between;font-family:"Geist Mono",monospace;font-size:10.5px;color:var(--faint);margin-bottom:12px}
.ctrl{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px}
button{font:inherit;cursor:pointer}
#play{display:inline-flex;align-items:center;gap:8px;height:36px;padding:0 18px 0 14px;border-radius:999px;border:0;background:#F1F3F6;
  color:#05070A;font-weight:600;font-size:13px;transition:box-shadow .2s}
#play:hover{box-shadow:0 0 0 5px rgba(124,213,255,.25)}
.grp{display:inline-flex;border:1px solid var(--hair);border-radius:999px;padding:3px;gap:2px;background:var(--glass)}
.grp button{border:0;background:none;color:var(--muted);height:28px;padding:0 12px;border-radius:999px;font-size:12px}
.grp button.on{background:rgba(233,236,241,.92);color:#05070A;font-weight:600}
.sp{flex:1}
.leg{display:flex;gap:16px;font-size:11.5px;color:var(--muted)}
.leg span{display:inline-flex;align-items:center;gap:6px}
.leg i{width:14px;height:3px;border-radius:2px;display:inline-block}
svg{display:block;width:100%;height:auto}
svg text{font-family:"Geist Mono",monospace;font-size:11px;fill:var(--muted)}
svg text.hd{font-family:"Unbounded",sans-serif;font-size:9px;letter-spacing:.2em;fill:var(--faint)}
.hud{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));border-top:1px solid var(--hair);margin-top:6px}
.hud>div{padding:12px 14px 4px;border-left:1px solid var(--hair);min-width:0}
.hud>div:first-child{border-left:0;padding-left:2px}
.hud .l{font-family:"Unbounded",sans-serif;font-size:8.5px;letter-spacing:.2em;text-transform:uppercase;color:var(--muted);white-space:nowrap}
.hud .v{font-family:"Unbounded",sans-serif;font-weight:300;font-size:22px;letter-spacing:-.03em;margin-top:6px;white-space:nowrap;font-variant-numeric:tabular-nums}
.hud .v small{font-family:"Geist",sans-serif;font-size:11px;color:var(--muted);margin-left:3px;letter-spacing:0}
.hud .v.hot{color:#FF8A66}
.scale{display:flex;align-items:center;gap:14px;margin-top:14px;flex-wrap:wrap}
.scale .sc{width:min(340px,100%)}
.scale .bar{height:8px;border-radius:999px}
.scale .t{display:flex;justify-content:space-between;font-family:"Geist Mono",monospace;font-size:10.5px;color:var(--muted);margin-top:4px}
@media (max-width:700px){.hud{grid-template-columns:repeat(2,minmax(0,1fr))}.hud>div{border-left:0}.clock{font-size:24px}}
@media (prefers-reduced-motion:reduce){.state.open i{animation:none}}
</style></head><body>
<div id="wrap">
 <div class="top">
  <div><span class="k">Playback · 2D</span><span class="clock" id="clock">0:00</span><span class="dur" id="dur"></span></div>
  <span class="state" id="state"><i></i><b id="stateText" style="font-weight:500">Doors closed</b></span>
 </div>
 <div class="tl" id="tl"><div class="track"></div><div class="prog" id="prog"></div><input id="scrub" type="range" min="0" value="0" aria-label="Time in the run"></div>
 <div class="ticks" id="ticks"></div>
 <div class="ctrl">
  <button id="play" aria-label="Play">▶ Play</button>
  <div class="grp" id="speed" role="radiogroup" aria-label="Speed"></div>
  <div class="grp" id="qty" role="radiogroup" aria-label="Quantity"></div>
  <span class="sp"></span>
  <div class="leg"><span><i style="background:#FF5A2E"></i>hot air in (top of the door)</span><span><i style="background:#7CD5FF"></i>cool air out (bottom)</span></div>
 </div>
 <svg id="svg" viewBox="0 0 __W__ __H__" role="img" aria-label="Plan and side section of the coach, coloured by the model"></svg>
 <div class="hud">
  <div><div class="l">Occupied mean</div><div class="v" id="hMean"></div></div>
  <div><div class="l">Setpoint</div><div class="v" id="hSp"></div></div>
  <div><div class="l">Unit capacity</div><div class="v" id="hLoad"></div></div>
  <div><div class="l">Passengers</div><div class="v" id="hOcc"></div></div>
  <div><div class="l">Outside</div><div class="v" id="hOut"></div></div>
 </div>
 <div class="scale"><div class="sc"><div class="bar" id="bar"></div><div class="t" id="barT"></div></div><span class="k" id="barName"></span></div>
</div>
<script>
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const svg = document.getElementById("svg");
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  (parent || svg).appendChild(e); return e;
}
function hex(c){return [1,3,5].map(i=>parseInt(c.substr(i,2),16));}
function colour(sc, v){
  let t = Math.min(1, Math.max(0, (v - sc.lo) / (sc.hi - sc.lo))) * (sc.stops.length - 1);
  const i = Math.min(Math.floor(t), sc.stops.length - 2), f = t - i;
  const a = hex(sc.stops[i]), b = hex(sc.stops[i+1]);
  return "rgb(" + [0,1,2].map(n => Math.round(a[n] + f*(b[n]-a[n]))).join(",") + ")";
}
const L = D.lay, F = D.fr, N = F.t.length;
const txt = (x, y, s, attrs) => { const e = el("text", Object.assign({x:x, y:y}, attrs||{})); e.textContent = s; return e; };
const BODY = {fill:"rgba(255,255,255,.03)", stroke:"rgba(233,236,241,.45)", "stroke-width":1.3, rx:10};
const defs = el("defs", {});
for (const [id, c] of [["ah", "#FF5A2E"], ["ahb", "#7CD5FF"]]) {
  const mk = el("marker", {id:id, markerWidth:8, markerHeight:8, refX:4, refY:4, orient:"auto"}, defs);
  el("path", {d:"M0,0 L8,4 L0,8 z", fill:c}, mk);
}
// plan
el("rect", Object.assign({x:L.body[0], y:L.body[1], width:L.body[2], height:L.body[3]}, BODY));
const planCells = L.plan.map(p => el("rect", {x:p[0], y:p[1], width:p[2], height:p[3]}));
txt(L.body[0], L.body[1] - 12, "PLAN · OCCUPIED ZONE 0.5–1.7 M", {"class":"hd"});
if (L.solar > 0) txt(L.body[0] + L.body[2]/2, L.sunny === "left" ? L.body[1] - 12 : L.body[1] + L.body[3] + 20, "☀ SUN ON THIS SIDE", {"text-anchor":"middle", fill:"#F0A81C"});
txt(L.body[0] - 10, L.body[1] + L.body[3]/2 + 4, "A", {"class":"hd", "text-anchor":"end"});
txt(L.body[0] + L.body[2] + 10, L.body[1] + L.body[3]/2 + 4, "B", {"class":"hd"});
const doorRects = L.doors.map(d => el("rect", {x:d.x, y:d.y - 4, width:d.w, height:8, rx:1.5}));
const arrows = L.doors.map(d => {
  const dir = d.side === "left" ? 1 : -1, cx = d.x + d.w/2;
  const g = el("g", {visibility:"hidden"});
  el("path", {d:`M ${cx-6} ${d.y - dir*26} L ${cx-6} ${d.y + dir*14}`, stroke:"#FF5A2E", "stroke-width":3, "marker-end":"url(#ah)"}, g);
  el("path", {d:`M ${cx+6} ${d.y + dir*14} L ${cx+6} ${d.y - dir*26}`, stroke:"#7CD5FF", "stroke-width":3, "marker-end":"url(#ahb)"}, g);
  return g;
});
for (const u of L.units) el("rect", {x:u.x, y:L.body[1]+8, width:u.w, height:L.body[3]-16, fill:"none", stroke:"rgba(233,236,241,.7)", "stroke-width":1.3, "stroke-dasharray":"6 4"});
for (const name in L.probes) {
  const p = L.probes[name], label = name.replace(" (occupied)", "");
  el("circle", {cx:p[0], cy:p[1], r:3.6, fill:"#05070A", stroke:"#fff", "stroke-width":1.4});
  const w = label.length * 6.2 + 12;
  el("rect", {x:p[0] + 7, y:p[1] - 19, width:w, height:15, rx:4, fill:"rgba(5,7,10,.82)", stroke:"rgba(255,255,255,.25)"});
  txt(p[0] + 13, p[1] - 8, label, {"font-size":10, fill:"#E9ECF1"});
}
// side
const sb = L.side_body;
el("rect", Object.assign({x:sb[0], y:sb[1], width:sb[2], height:sb[3]}, BODY));
const sideCells = L.side.map(p => el("rect", {x:p[0], y:p[1], width:p[2], height:p[3]}));
txt(sb[0], sb[1] - 12, "SIDE SECTION · MEAN ACROSS THE WIDTH · HEIGHT ×1.6", {"class":"hd"});
for (const [y, n] of L.layers) txt(sb[0] - 8, y + 3, n, {"class":"hd", "text-anchor":"end"});
for (const u of L.units) { el("rect", {x:u.x, y:sb[1]+3, width:u.w, height:14, rx:3, fill:"rgba(233,236,241,.16)", stroke:"rgba(233,236,241,.4)"}); txt(u.x + u.w/2, sb[1] + 13.5, u.name, {"text-anchor":"middle", "font-size":9.5, fill:"rgba(233,236,241,.85)"}); }
const sideDoors = L.doors.map(d => el("rect", {x:d.x, y:d.side_y - d.side_h, width:d.w, height:d.side_h, fill:"none", "stroke-width":2, "stroke-dasharray":"4 3"}));

// controls
let q = "T", idx = 0, playing = false, last = null, clock = 0, speed = 30;
const scrub = document.getElementById("scrub"); scrub.max = N - 1;
function fmt(t){const m = Math.floor(t/60), s = Math.round(t%60); return m + ":" + String(s).padStart(2,"0");}
document.getElementById("dur").textContent = "/ " + fmt(D.duration);
function group(id, items, on, cb){
  const box = document.getElementById(id);
  items.forEach(([v, label]) => {
    const b = document.createElement("button"); b.textContent = label; b.setAttribute("role", "radio");
    const set = () => { [...box.children].forEach(c => {c.classList.remove("on"); c.setAttribute("aria-checked", "false");}); b.classList.add("on"); b.setAttribute("aria-checked", "true"); };
    if (v === on) set();
    b.onclick = () => { set(); cb(v); };
    box.appendChild(b);
  });
}
group("speed", [[10,"×10"],[30,"×30"],[60,"×60"],[120,"×120"]], 30, v => { speed = v; });
group("qty", [["T","Temperature"],["C","CO₂"]], "T", v => { q = v; draw(); });
// timeline: door openings as heat marks
(function(){
  const tl = document.getElementById("tl"), T0 = F.t[0], T1 = F.t[N-1] || 1;
  let start = null;
  for (let n = 0; n <= N; n++) {
    const open = n < N && F.doors[n];
    if (open && start === null) start = n;
    if (!open && start !== null) {
      const a = (F.t[start] - T0) / (T1 - T0) * 100, b = (F.t[Math.min(n, N-1)] - T0) / (T1 - T0) * 100;
      const s = document.createElement("div"); s.className = "seg"; s.style.left = a + "%"; s.style.width = Math.max(b - a, 0.6) + "%";
      tl.insertBefore(s, tl.querySelector("input")); start = null;
    }
  }
  const ticks = document.getElementById("ticks");
  for (let k = 0; k <= 5; k++) { const s = document.createElement("span"); s.textContent = fmt(T0 + (T1 - T0) * k / 5); ticks.appendChild(s); }
})();
const bar = document.getElementById("bar"), barT = document.getElementById("barT");
function draw(){
  const sc = D.scales[q], P = F[q + "_plan"][idx], S = F[q + "_side"][idx];
  planCells.forEach((c, n) => c.setAttribute("fill", colour(sc, P[n])));
  sideCells.forEach((c, n) => c.setAttribute("fill", colour(sc, S[n])));
  const open = F.doors[idx];
  L.doors.forEach((d, n) => {
    const on = open === "both" || open === d.side;
    doorRects[n].setAttribute("fill", on ? "#FF5A2E" : "rgba(255,90,46,.28)");
    doorRects[n].setAttribute("stroke", on ? "#FFB49C" : "#FF5A2E");
    arrows[n].setAttribute("visibility", on ? "visible" : "hidden");
    sideDoors[n].setAttribute("stroke", on && (d.side === "left" || open === "both") ? "#FF5A2E" : "rgba(255,90,46,.45)");
  });
  document.getElementById("clock").textContent = fmt(F.t[idx]);
  const st = document.getElementById("state");
  st.className = "state" + (open ? " open" : "");
  document.getElementById("stateText").textContent = open ? "Doors open · " + open + (open === "both" ? " sides" : " side") : "Doors closed";
  const mean = F.mean[idx], hm = document.getElementById("hMean");
  hm.innerHTML = mean.toFixed(1) + "<small>°C</small>"; hm.className = "v" + (mean > D.setpoint + 2 ? " hot" : "");
  document.getElementById("hSp").innerHTML = D.setpoint + "<small>°C</small>";
  document.getElementById("hLoad").innerHTML = Math.round(F.load[idx]*100) + "<small>%</small>";
  document.getElementById("hOcc").innerHTML = Math.round(F.occ[idx]*100) + "<small>% of design</small>";
  document.getElementById("hOut").innerHTML = D.T_out + "<small>°C</small>";
  bar.style.background = "linear-gradient(90deg," + sc.stops.join(",") + ")";
  const dec = (q === "T" && sc.hi - sc.lo < 8) ? 1 : 0;
  barT.innerHTML = [0,1,2,3,4].map(k => "<span>" + (sc.lo + (sc.hi - sc.lo)*k/4).toFixed(dec) + "</span>").join("");
  document.getElementById("barName").textContent = sc.label + " · " + sc.unit;
  scrub.value = idx;
  document.getElementById("prog").style.width = (idx / Math.max(N - 1, 1) * 100) + "%";
}
const playBtn = document.getElementById("play");
function setPlay(on){ playing = on; playBtn.textContent = on ? "❚❚ Pause" : "▶ Play"; playBtn.setAttribute("aria-label", on ? "Pause" : "Play"); }
function tick(ts){
  if (!playing) return;
  if (last !== null) {
    clock += (ts - last)/1000*speed;
    while (idx < N - 1 && F.t[idx+1] <= clock) idx++;
    if (idx >= N - 1) setPlay(false);
    draw();
  }
  last = ts; requestAnimationFrame(tick);
}
playBtn.onclick = () => {
  setPlay(!playing); last = null;
  if (playing && idx >= N - 1) idx = 0;
  clock = F.t[idx];
  if (playing) requestAnimationFrame(tick);
};
scrub.oninput = () => { idx = +scrub.value; clock = F.t[idx]; draw(); };
document.addEventListener("keydown", e => { if (e.code === "Space" && e.target.tagName !== "INPUT") { e.preventDefault(); playBtn.click(); } });
draw();
</script></body></html>
"""
