"""Colour maps of the zonal air model on the coach plan and side view (SVG).

Display only: cell values come from core.airflow; this file maps them to
colours. Fixed colour scales per quantity, so two runs can be compared.
"""

from __future__ import annotations

from html import escape

import numpy as np

from core.airflow import AirflowResult

FONT = "font-family='Source Sans Pro, Arial, sans-serif'"
SCALES = {   # quantity -> (label, unit, vmin, vmax, colour stops)
    "T": ("Temperature", "°C", 18.0, 32.0,
          ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]),
    "RH": ("Relative humidity", "%", 20.0, 80.0,
           ["#f6e8c3", "#dfc27d", "#c7eae5", "#80cdc1", "#35978f", "#01665e"]),
    "CO2": ("CO₂", "ppm", 400.0, 2500.0,
            ["#f7fcf5", "#c7e9c0", "#74c476", "#fdae6b", "#e6550d", "#a63603"]),
}


def _hex(c: str) -> tuple[int, int, int]:
    return int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)


def colour(q: str, v: float, rng: tuple[float, float] | None = None) -> str:
    _, _, lo, hi, stops = SCALES[q]
    lo, hi = rng or (lo, hi)
    t = min(1.0, max(0.0, (v - lo) / (hi - lo))) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    f = t - i
    a, b = _hex(stops[i]), _hex(stops[i + 1])
    return "#%02x%02x%02x" % tuple(round(a[n] + f * (b[n] - a[n])) for n in range(3))


def field(r: AirflowResult, q: str) -> np.ndarray:
    return {"T": r.T, "RH": r.RH * 100, "CO2": r.co2}[q]


def stretch(r: AirflowResult, q: str) -> tuple[float, float]:
    """Colour range fitted to this result (at least 2 units wide)."""
    v = field(r, q)
    lo, hi = float(v.min()), float(v.max())
    pad = max(0.0, (2.0 if q != "CO2" else 100.0) - (hi - lo)) / 2
    return lo - pad, hi + pad


def _colorbar(q: str, x: float, y: float, w: float, rng=None) -> str:
    label, unit, lo, hi, _ = SCALES[q]
    lo, hi = rng or (lo, hi)
    n = 40
    out = [f"<rect x='{x + w * k / n}' y='{y}' width='{w / n + 0.5}' height='10' "
           f"fill='{colour(q, lo + (hi - lo) * k / n, rng)}'/>" for k in range(n)]
    fmt = ".0f" if hi - lo >= 8 else ".1f"
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(f"<text x='{x + w * k / 4}' y='{y + 24}' text-anchor='middle' "
                   f"font-size='11' fill='#374151' {FONT}>{v:{fmt}}</text>")
    out.append(f"<text x='{x - 8}' y='{y + 9}' text-anchor='end' font-size='12' "
               f"fill='#374151' {FONT}>{escape(label)} [{unit}]</text>")
    return "".join(out)


GROUP_COLOUR = {"C": "#111827", "V": "#6d28d9", "D": "#be185d", "S": "#0f766e",
                "U": "#b45309", "SUP": "#1d4ed8", "OUT": "#6b7280"}


def probe_label(p) -> str:
    """Short map label: C1, D2, S, U1, V1L, OUT."""
    if p.group == "C":
        return p.name[:-1]
    if p.group == "U":
        return "U" + (p.name[-1] if p.name[-1].isdigit() else "")
    return p.name.split("-")[0]


def _markers(probes, X, Yf, plan: bool) -> list[str]:
    """Sensor markers: a dot per probe, one label per group member."""
    out, seen = [], set()
    for p in probes:
        if p.group == "SUP" or (p.group == "OUT" and not plan):
            continue
        cx, cy = X(p.x), Yf(p)
        col = GROUP_COLOUR.get(p.group, "#111827")
        out.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='4.5' fill='{col}' stroke='white' "
                   f"stroke-width='1.5'><title>{escape(p.name)}: {escape(p.purpose)} "
                   f"[{escape(', '.join(p.evidence))}]</title></circle>")
        label = probe_label(p)
        if label in seen:
            continue
        seen.add(label)
        out.append(f"<text x='{cx + 6:.1f}' y='{cy - 6:.1f}' font-size='11' font-weight='700' "
                   f"fill='{col}' stroke='white' stroke-width='2.5' paint-order='stroke' "
                   f"{FONT}>{escape(label)}</text>")
    return out


def plan_map(r: AirflowResult, q: str = "T", layer: int = 1, width_px: float = 1100,
             rng: tuple[float, float] | None = None, probes=None) -> str:
    """Plan view coloured by one layer of the cell grid (+ doors, windows, units)."""
    g = r.geometry
    m, top = 40.0, 34.0
    s = (width_px - 2 * m) / g.ext_length
    W = g.ext_width
    vals = field(r, q)[:, :, layer]
    nx = vals.shape[0]
    x0 = (g.ext_length - g.int_length) / 2

    def X(x):
        return m + x * s

    def Y(y):
        return top + (W / 2 - y) * s

    out = [f"<rect x='{X(0)}' y='{top}' width='{g.ext_length * s}' height='{W * s}' rx='10' "
           f"fill='#f6f7f9' stroke='#3d4450' stroke-width='1.5'/>"]
    cw = g.int_width / 3
    for i in range(nx):
        for j in range(3):
            y_top = g.int_width / 2 - j * cw
            v = vals[i, j]
            out.append(f"<rect x='{X(x0 + i * r.dx)}' y='{Y(y_top)}' width='{r.dx * s + 0.6}' "
                       f"height='{cw * s + 0.6}' fill='{colour(q, v, rng)}'><title>x {x0 + i * r.dx:.1f}"
                       f" m, {['left', 'aisle', 'right'][j]}: {v:.1f}</title></rect>")
    for d in g.doors:
        y = W / 2 if d.side == "left" else -W / 2
        out.append(f"<rect x='{X(d.x0)}' y='{Y(y) - 4}' width='{d.width * s}' height='8' "
                   f"fill='#f2b36b' stroke='#3d4450'/>")
    for w in g.windows:
        y = W / 2 if w.side == "left" else -W / 2
        out.append(f"<line x1='{X(w.x0)}' y1='{Y(y)}' x2='{X(w.x1)}' y2='{Y(y)}' "
                   f"stroke='#5aa9e6' stroke-width='3'/>")
    for u in g.units:
        out.append(f"<rect x='{X(u.x - u.length / 2)}' y='{Y(u.width / 2)}' "
                   f"width='{u.length * s}' height='{u.width * s}' fill='none' "
                   f"stroke='#1f2937' stroke-width='1.5' stroke-dasharray='6 4'/>")
    if r.conditions.solar > 0:
        sy = top - 12 if r.conditions.sunny_side == "left" else top + W * s + 18
        out.append(f"<text x='{X(g.ext_length / 2)}' y='{sy}' text-anchor='middle' "
                   f"font-size='12' fill='#b45309' {FONT}>☀ sun on this side</text>")
    out.extend(_markers(probes or [], X, lambda p: Y(p.y), plan=True))
    bottom = top + W * s
    out.append(_colorbar(q, X(g.ext_length) - 330, bottom + 30, 320, rng))
    out.append(f"<text x='{m}' y='{bottom + 40}' font-size='12' fill='#374151' {FONT}>"
               f"Plan, {['floor (0-0.5 m)', 'occupied zone (0.5-1.7 m)', 'upper zone'][layer]}"
               f"; units dashed, doors orange, windows blue</text>")
    return (f"<svg viewBox='0 0 {width_px} {bottom + 64}' width='100%' "
            f"xmlns='http://www.w3.org/2000/svg'>{''.join(out)}</svg>")


def side_map(r: AirflowResult, q: str = "T", width_px: float = 1100,
             rng: tuple[float, float] | None = None, probes=None) -> str:
    """Longitudinal section: the three layers along the coach (mean over the width)."""
    g = r.geometry
    m, top = 40.0, 30.0
    s = (width_px - 2 * m) / g.ext_length
    vals = field(r, q).mean(axis=1)            # [nx, 3]
    nx = vals.shape[0]
    x0 = (g.ext_length - g.int_length) / 2
    zs = (0.0, 0.5, 1.7, g.int_height)
    scale_z = 1.6 * s                         # stretch the height so the layers are readable

    def X(x):
        return m + x * s

    def Z(z):
        return top + (g.int_height - z) * scale_z

    out = [f"<rect x='{X(0)}' y='{top - 22}' width='{g.ext_length * s}' "
           f"height='{g.int_height * scale_z + 30}' rx='10' fill='#f6f7f9' stroke='#3d4450'/>"]
    for i in range(nx):
        for k in range(3):
            v = vals[i, k]
            out.append(f"<rect x='{X(x0 + i * r.dx)}' y='{Z(zs[k + 1])}' "
                       f"width='{r.dx * s + 0.6}' height='{(zs[k + 1] - zs[k]) * scale_z + 0.6}' "
                       f"fill='{colour(q, v, rng)}'><title>x {x0 + i * r.dx:.1f} m, "
                       f"{['floor', 'occupied', 'upper'][k]}: {v:.1f}</title></rect>")
    for u in g.units:
        out.append(f"<rect x='{X(u.x - u.length / 2)}' y='{top - 20}' width='{u.length * s}' "
                   f"height='14' rx='3' fill='#6b7a90'/><text x='{X(u.x)}' y='{top - 9}' "
                   f"text-anchor='middle' font-size='10' fill='white' {FONT}>{escape(u.name)}"
                   f"</text>")
    # outlet flow as small arrows scaled with the flow per metre
    per_x: dict[float, float] = {}
    for (a, b, _, mflow) in r.outlet_flow:
        per_x[round((a + b) / 2, 2)] = per_x.get(round((a + b) / 2, 2), 0.0) + mflow
    mx = max(per_x.values()) if per_x else 1.0
    for x, mflow in per_x.items():
        L = 6 + 14 * mflow / mx
        out.append(f"<line x1='{X(x)}' y1='{Z(g.int_height) + 1}' x2='{X(x)}' "
                   f"y2='{Z(g.int_height) + L}' stroke='#1f6feb' stroke-width='1.6'/>")
    for d in g.doors:
        if d.side == "left":
            out.append(f"<rect x='{X(d.x0)}' y='{Z(0) + 2}' width='{d.width * s}' height='5' "
                       f"fill='#f2b36b'/>")
    out.extend(_markers(probes or [], X, lambda p: Z(p.z), plan=False))
    bottom = Z(0) + 10
    out.append(_colorbar(q, X(g.ext_length) - 330, bottom + 22, 320, rng))
    out.append(f"<text x='{m}' y='{bottom + 32}' font-size='12' fill='#374151' {FONT}>"
               "Side section (mean across the width), height stretched x1.6; blue ticks = "
               "supply per metre</text>")
    return (f"<svg viewBox='0 0 {width_px} {bottom + 56}' width='100%' "
            f"xmlns='http://www.w3.org/2000/svg'>{''.join(out)}</svg>")
