"""2D animation of a time run (core.transient): plan + side section, play / scrub.

Display only. Python lays out the cell rectangles and packs the frames as
JSON; a small script in the page recolours the cells for each frame. Same
colour scales as ui.airviz.
"""

from __future__ import annotations

import json

import numpy as np

from core.transient import TransientResult
from ui.airviz import SCALES

W_PX = 1100


def _layout(r: TransientResult) -> dict:
    g = r.geometry
    m, top_plan = 40.0, 40.0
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
    side_top = plan_y0 + plan_h + 70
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
    return {"plan": plan, "side": side, "doors": doors, "units": units, "probes": probes,
            "body": [X(0), plan_y0, g.ext_length * s, plan_h],
            "side_body": [X(0), Z(g.int_height) - 22, g.ext_length * s, g.int_height * sz + 30],
            "height": Z(0) + 118, "sunny": r.scenario.outside.sunny_side,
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
    data = json.dumps({"lay": lay, "fr": fr, "scales": scales,
                       "setpoint": r.scenario.setpoint, "T_out": r.scenario.outside.T_out})
    return TEMPLATE.replace("__DATA__", data).replace("__W__", str(W_PX)) \
        .replace("__H__", str(int(lay["height"]) + 10))


TEMPLATE = r"""
<div id="wrap" style="font-family:'Source Sans Pro',Arial,sans-serif;color:#1f2937">
 <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:4px 0 6px 0">
  <button id="play" style="padding:4px 14px;border-radius:6px;border:1px solid #9ca3af;background:#fff;cursor:pointer">▶ Play</button>
  <input id="scrub" type="range" min="0" value="0" style="flex:1;min-width:200px">
  <label>speed <select id="speed"><option value="10">x10</option><option value="30" selected>x30</option><option value="60">x60</option><option value="120">x120</option></select></label>
  <label>show <select id="qty"><option value="T">Temperature</option><option value="C">CO₂</option></select></label>
 </div>
 <svg id="svg" viewBox="0 0 __W__ __H__" width="100%"></svg>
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
const L = D.lay, F = D.fr;
const txt = (x, y, s, attrs) => { const e = el("text", Object.assign({x:x, y:y, "font-size":12, fill:"#374151"}, attrs||{})); e.textContent = s; return e; };
// plan
el("rect", {x:L.body[0], y:L.body[1], width:L.body[2], height:L.body[3], rx:10, fill:"#f6f7f9", stroke:"#3d4450", "stroke-width":1.5});
const planCells = L.plan.map(p => el("rect", {x:p[0], y:p[1], width:p[2], height:p[3]}));
txt(L.body[0], L.body[1] - 10, "Plan, occupied zone (0.5-1.7 m)", {"font-weight":600});
if (D.lay.solar > 0) txt(L.body[0] + L.body[2]/2, D.lay.sunny === "left" ? L.body[1]-10 : L.body[1]+L.body[3]+18, "☀ sun on this side", {fill:"#b45309", "text-anchor":"middle"});
const doorRects = L.doors.map(d => el("rect", {x:d.x, y:d.y - 5, width:d.w, height:10, fill:"#f2b36b", stroke:"#3d4450"}));
const arrows = L.doors.map(d => {
  const dir = d.side === "left" ? 1 : -1, cx = d.x + d.w/2;
  const g = el("g", {visibility:"hidden"});
  el("path", {d:`M ${cx-6} ${d.y - dir*26} L ${cx-6} ${d.y + dir*14}`, stroke:"#dc2626", "stroke-width":3, "marker-end":"url(#ah)"}, g);
  el("path", {d:`M ${cx+6} ${d.y + dir*14} L ${cx+6} ${d.y - dir*26}`, stroke:"#2563eb", "stroke-width":3, "marker-end":"url(#ahb)"}, g);
  return g;
});
const defs = el("defs", {});
for (const [id, c] of [["ah", "#dc2626"], ["ahb", "#2563eb"]]) {
  const mk = el("marker", {id:id, markerWidth:8, markerHeight:8, refX:4, refY:4, orient:"auto"}, defs);
  el("path", {d:"M0,0 L8,4 L0,8 z", fill:c}, mk);
}
for (const u of L.units) el("rect", {x:u.x, y:L.body[1]+8, width:u.w, height:L.body[3]-16, fill:"none", stroke:"#1f2937", "stroke-dasharray":"6 4"});
for (const name in L.probes) { const p = L.probes[name]; el("circle", {cx:p[0], cy:p[1], r:4, fill:"#111827"}); txt(p[0] + 6, p[1] - 6, name, {"font-size":10}); }
// side
const sb = L.side_body;
el("rect", {x:sb[0], y:sb[1], width:sb[2], height:sb[3], rx:10, fill:"#f6f7f9", stroke:"#3d4450"});
const sideCells = L.side.map(p => el("rect", {x:p[0], y:p[1], width:p[2], height:p[3]}));
txt(sb[0], sb[1] - 8, "Side section (mean across the width), height stretched x1.6", {"font-weight":600});
for (const u of L.units) { el("rect", {x:u.x, y:sb[1]+2, width:u.w, height:14, rx:3, fill:"#6b7a90"}); }
const sideDoors = L.doors.map(d => el("rect", {x:d.x, y:d.side_y - d.side_h, width:d.w, height:d.side_h, fill:"none", stroke:"#f2b36b", "stroke-width":2, "stroke-dasharray":"4 3"}));
// HUD + colour bar
const hudY = sb[1] + sb[3] + 26;
const hud = txt(sb[0], hudY, "", {"font-size":15, "font-weight":600});
const hud2 = txt(sb[0], hudY + 20, "", {"font-size":13});
const barX = sb[0] + 170, barW = 320, barY = hudY + 40, bar = [];
for (let k = 0; k < 40; k++) bar.push(el("rect", {x:barX + barW*k/40, y:barY, width:barW/40 + 0.5, height:10}));
const barLbl = [0,1,2,3,4].map(k => txt(barX + barW*k/4, barY + 24, "", {"text-anchor":"middle", "font-size":11}));
const barName = txt(barX - 8, barY + 9, "", {"text-anchor":"end"});

let q = "T", idx = 0, playing = false, last = null, clock = 0;
const scrub = document.getElementById("scrub"); scrub.max = F.t.length - 1;
function fmt(t){const m = Math.floor(t/60), s = Math.round(t%60); return m + ":" + String(s).padStart(2,"0");}
function draw(){
  const sc = D.scales[q], P = F[q + "_plan"][idx], S = F[q + "_side"][idx];
  planCells.forEach((c, n) => c.setAttribute("fill", colour(sc, P[n])));
  sideCells.forEach((c, n) => c.setAttribute("fill", colour(sc, S[n])));
  const open = F.doors[idx];
  L.doors.forEach((d, n) => {
    const on = open === "both" || open === d.side;
    doorRects[n].setAttribute("fill", on ? "#ffffff" : "#f2b36b");
    doorRects[n].setAttribute("stroke", on ? "#dc2626" : "#3d4450");
    arrows[n].setAttribute("visibility", on ? "visible" : "hidden");
    sideDoors[n].setAttribute("stroke", on && (d.side === "left" || open === "both") ? "#dc2626" : "#f2b36b");
  });
  hud.textContent = "t = " + fmt(F.t[idx]) + "   " + (open ? "DOORS OPEN (" + open + ")" : "doors closed")
    + "   occupied mean " + F.mean[idx].toFixed(1) + " °C (setpoint " + D.setpoint + ")";
  hud.setAttribute("fill", open ? "#b91c1c" : "#1f2937");
  hud2.textContent = "unit capacity " + Math.round(F.load[idx]*100) + " %   ·   passengers " + Math.round(F.occ[idx]*100) + " % of design   ·   outside " + D.T_out + " °C   ·   red arrow: hot air in (top), blue: cool air out (bottom)";
  bar.forEach((b, k) => b.setAttribute("fill", colour(sc, sc.lo + (sc.hi - sc.lo)*k/40)));
  barLbl.forEach((b, k) => b.textContent = (sc.lo + (sc.hi - sc.lo)*k/4).toFixed(q === "T" && sc.hi - sc.lo < 8 ? 1 : 0));
  barName.textContent = sc.label + " [" + sc.unit + "]";
  scrub.value = idx;
}
function tick(ts){
  if (!playing) return;
  if (last !== null) {
    const sp = +document.getElementById("speed").value;
    clock += (ts - last)/1000*sp;
    while (idx < F.t.length - 1 && F.t[idx+1] <= clock) idx++;
    if (idx >= F.t.length - 1) { playing = false; document.getElementById("play").textContent = "▶ Play"; }
    draw();
  }
  last = ts; requestAnimationFrame(tick);
}
document.getElementById("play").onclick = () => {
  playing = !playing; last = null;
  if (playing && idx >= F.t.length - 1) idx = 0;
  clock = F.t[idx];
  document.getElementById("play").textContent = playing ? "❚❚ Pause" : "▶ Play";
  if (playing) requestAnimationFrame(tick);
};
scrub.oninput = () => { idx = +scrub.value; draw(); };
document.getElementById("qty").onchange = e => { q = e.target.value; draw(); };
draw();
</script>
"""
