"""Colour maps of the zonal air model on the coach plan and side section (inline SVG).

Display only: cell values come from core.airflow; this file maps them to
colours. Fixed colour scales per quantity, so two runs can be compared, or a
range stretched to one result (stretch). The coach outline, doors and units
use the theme-aware .dw classes of ui/kit.py; the cells use the data colours
(the same scales as the 3D view). Shown with kit.figure(); the colour bar is
HTML (colorbar()).
"""

from __future__ import annotations

from html import escape

import numpy as np

from core.airflow import AirflowResult

SCALES = {   # quantity -> (label, unit, vmin, vmax, colour stops)
    "T": ("Temperature", "°C", 18.0, 32.0,
          ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]),
    "RH": ("Relative humidity", "%", 20.0, 80.0,
           ["#f6e8c3", "#dfc27d", "#c7eae5", "#80cdc1", "#35978f", "#01665e"]),
    "CO2": ("CO₂", "ppm", 400.0, 2500.0,
            ["#f7fcf5", "#c7e9c0", "#74c476", "#fdae6b", "#e6550d", "#a63603"]),
}
LAYERS = ["Floor · 0–0.5 m", "Occupied zone · 0.5–1.7 m", "Upper zone"]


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


def colorbar(q: str, rng: tuple[float, float] | None = None) -> str:
    """HTML colour bar for kit.figure(foot=...)."""
    from ui import kit
    label, unit, lo, hi, stops = SCALES[q]
    lo, hi = rng or (lo, hi)
    fmt = ".0f" if hi - lo >= 8 else ".1f"
    ticks = [f"{lo + (hi - lo) * k / 4:{fmt}}" for k in range(5)]
    return kit.scale(stops, ticks, f"{label} · {unit}")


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
        out.append(f"<circle class='pm' cx='{cx:.1f}' cy='{cy:.1f}' r='4.5' style='fill:{col}'>"
                   f"<title>{escape(p.name)}: {escape(p.purpose)} "
                   f"[{escape(', '.join(p.evidence))}]</title></circle>")
        label = probe_label(p)
        if label in seen:
            continue
        seen.add(label)
        out.append(f"<text class='pl' x='{cx + 6:.1f}' y='{cy - 6:.1f}' style='fill:{col}'>"
                   f"{escape(label)}</text>")
    return out


def _svg(w: float, h: float, body: str, label: str) -> str:
    return (f"<svg class='dw' viewBox='0 0 {w:.0f} {h:.0f}' width='100%' role='img' "
            f"aria-label='{escape(label)}' xmlns='http://www.w3.org/2000/svg'>{body}</svg>")


def plan_map(r: AirflowResult, q: str = "T", layer: int = 1, width_px: float = 1100,
             rng: tuple[float, float] | None = None, probes=None) -> str:
    """Plan view coloured by one layer of the cell grid (+ doors, windows, units)."""
    g = r.geometry
    m, top = 58.0, 26.0
    s = (width_px - 2 * m) / g.ext_length
    W = g.ext_width
    vals = field(r, q)[:, :, layer]
    nx = vals.shape[0]
    x0 = (g.ext_length - g.int_length) / 2
    label, unit = SCALES[q][0], SCALES[q][1]

    def X(x):
        return m + x * s

    def Y(y):
        return top + (W / 2 - y) * s

    out = [f"<rect class='b' x='{X(0):.1f}' y='{top:.1f}' width='{g.ext_length * s:.1f}' "
           f"height='{W * s:.1f}' rx='10'/>"]
    cw = g.int_width / 3
    for i in range(nx):
        for j in range(3):
            y_top = g.int_width / 2 - j * cw
            v = vals[i, j]
            out.append(f"<rect class='cell' x='{X(x0 + i * r.dx):.1f}' y='{Y(y_top):.1f}' "
                       f"width='{r.dx * s + 0.6:.1f}' height='{cw * s + 0.6:.1f}' "
                       f"fill='{colour(q, v, rng)}'><title>x {x0 + i * r.dx:.1f} m, "
                       f"{['left', 'aisle', 'right'][j]}: {v:.1f} {unit}</title></rect>")
    for d in g.doors:
        y = W / 2 if d.side == "left" else -W / 2
        out.append(f"<rect class='door' x='{X(d.x0):.1f}' y='{Y(y) - 4:.1f}' "
                   f"width='{d.width * s:.1f}' height='8'/>")
    for w in g.windows:
        y = W / 2 if w.side == "left" else -W / 2
        out.append(f"<line class='wine' x1='{X(w.x0):.1f}' y1='{Y(y):.1f}' x2='{X(w.x1):.1f}' "
                   f"y2='{Y(y):.1f}'/>")
    for u in g.units:
        out.append(f"<rect class='unitd' x='{X(u.x - u.length / 2):.1f}' y='{Y(u.width / 2):.1f}' "
                   f"width='{u.length * s:.1f}' height='{u.width * s:.1f}'/>")
    if r.conditions.solar > 0:
        sy = top - 9 if r.conditions.sunny_side == "left" else top + W * s + 17
        out.append(f"<text class='sun' x='{X(g.ext_length / 2):.1f}' y='{sy:.1f}' "
                   "text-anchor='middle'>☀ SUN ON THIS SIDE</text>")
    out.extend(_markers(probes or [], X, lambda p: Y(p.y), plan=True))
    bottom = top + W * s
    out.append(f"<text class='hd' x='{X(0) - 8:.1f}' y='{Y(0) + 3:.1f}' text-anchor='end'>A</text>"
               f"<text class='hd' x='{X(g.ext_length) + 8:.1f}' y='{Y(0) + 3:.1f}'>B</text>")
    return _svg(width_px, bottom + 26, "".join(out),
                f"Plan of the {g.name} coloured by {label}, {LAYERS[layer]}")


def side_map(r: AirflowResult, q: str = "T", width_px: float = 1100,
             rng: tuple[float, float] | None = None, probes=None) -> str:
    """Longitudinal section: the three layers along the coach (mean over the width)."""
    g = r.geometry
    m, top = 58.0, 34.0
    s = (width_px - 2 * m) / g.ext_length
    vals = field(r, q).mean(axis=1)            # [nx, 3]
    nx = vals.shape[0]
    x0 = (g.ext_length - g.int_length) / 2
    zs = (0.0, 0.5, 1.7, g.int_height)
    scale_z = 1.6 * s                         # stretch the height so the layers are readable
    label, unit = SCALES[q][0], SCALES[q][1]

    def X(x):
        return m + x * s

    def Z(z):
        return top + (g.int_height - z) * scale_z

    out = [f"<rect class='b' x='{X(0):.1f}' y='{top - 22:.1f}' width='{g.ext_length * s:.1f}' "
           f"height='{g.int_height * scale_z + 30:.1f}' rx='10'/>"]
    for i in range(nx):
        for k in range(3):
            v = vals[i, k]
            out.append(f"<rect class='cell' x='{X(x0 + i * r.dx):.1f}' y='{Z(zs[k + 1]):.1f}' "
                       f"width='{r.dx * s + 0.6:.1f}' height='{(zs[k + 1] - zs[k]) * scale_z + 0.6:.1f}' "
                       f"fill='{colour(q, v, rng)}'><title>x {x0 + i * r.dx:.1f} m, "
                       f"{['floor', 'occupied', 'upper'][k]}: {v:.1f} {unit}</title></rect>")
    for u in g.units:
        out.append(f"<rect class='unit' x='{X(u.x - u.length / 2):.1f}' y='{top - 20:.1f}' "
                   f"width='{u.length * s:.1f}' height='14' rx='3'/><text class='un' x='{X(u.x):.1f}' "
                   f"y='{top - 10:.1f}' text-anchor='middle'>{escape(u.name)}</text>")
    # outlet flow as small arrows scaled with the flow per metre
    per_x: dict[float, float] = {}
    for (a, b, _, mflow) in r.outlet_flow:
        per_x[round((a + b) / 2, 2)] = per_x.get(round((a + b) / 2, 2), 0.0) + mflow
    mx = max(per_x.values()) if per_x else 1.0
    for x, mflow in per_x.items():
        L = 6 + 14 * mflow / mx
        out.append(f"<line class='flow' x1='{X(x):.1f}' y1='{Z(g.int_height) + 1:.1f}' x2='{X(x):.1f}' "
                   f"y2='{Z(g.int_height) + L:.1f}'/>")
    for d in g.doors:
        if d.side == "left":
            out.append(f"<rect class='door' x='{X(d.x0):.1f}' y='{Z(0) + 2:.1f}' "
                       f"width='{d.width * s:.1f}' height='5'/>")
    out.extend(_markers(probes or [], X, lambda p: Z(p.z), plan=False))
    for z, name in ((0.25, "FLOOR"), (1.1, "OCC."), ((1.7 + g.int_height) / 2, "UPPER")):
        out.append(f"<text class='hd' x='{X(0) - 6:.1f}' y='{Z(z) + 3:.1f}' text-anchor='end'>"
                   f"{name}</text>")
    bottom = Z(0) + 10
    return _svg(width_px, bottom + 8, "".join(out),
                f"Side section of the {g.name} coloured by {label}, mean across the width")
