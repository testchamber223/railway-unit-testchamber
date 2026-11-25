"""Side and plan views of a CoachGeometry as inline SVG (drawn to scale).

Display only: positions come straight from core.coach_geometry; nothing is
re-computed here except the conversion metres -> pixels. The drawings carry
no colours of their own: they use the .dw classes of ui/kit.py, mixed from
the page's text colour, so the same drawing reads on the light and the dark
theme. Shown with kit.figure().
"""

from __future__ import annotations

import itertools
from html import escape

from core.coach_geometry import CoachGeometry

_ids = itertools.count(1)

# swatches for kit.legend(): (css colour, text), same look as the .dw classes
LEGEND = [
    ("color-mix(in srgb,currentColor 26%,transparent)", "seats"),
    ("repeating-linear-gradient(135deg,color-mix(in srgb,var(--warn) 60%,transparent) 0 2px,"
     "transparent 2px 5px)", "standing floor"),
    ("var(--heat)", "doors"),
    ("var(--ice)", "supply outlets and duct"),
    ("color-mix(in srgb,var(--ice) 35%,transparent)", "windows"),
    ("var(--violet)", "return grilles"),
]


def _svg(w: float, h: float, body: str, uid: str, label: str) -> str:
    return (f"<svg class='dw' viewBox='0 0 {w:.0f} {h:.0f}' width='100%' role='img' "
            f"aria-label='{escape(label)}' xmlns='http://www.w3.org/2000/svg'><defs>"
            f"<marker id='{uid}a' viewBox='0 0 10 10' refX='5' refY='5' markerWidth='6' "
            "markerHeight='6' orient='auto-start-reverse'><path class='mk' d='M0,0 L10,5 L0,10 z'/>"
            f"</marker><pattern id='{uid}h' width='6' height='6' patternUnits='userSpaceOnUse' "
            "patternTransform='rotate(45)'><line class='hatch' x1='0' y1='0' x2='0' y2='6'/>"
            f"</pattern></defs>{body}</svg>")


def _dim(x0: float, x1: float, y: float, label: str, uid: str) -> str:
    """Horizontal dimension line with a centred label."""
    return (f"<line class='dim' x1='{x0:.1f}' y1='{y:.1f}' x2='{x1:.1f}' y2='{y:.1f}' "
            f"marker-start='url(#{uid}a)' marker-end='url(#{uid}a)'/>"
            f"<text x='{(x0 + x1) / 2:.1f}' y='{y - 6:.1f}' text-anchor='middle'>{escape(label)}</text>")


def side_view(g: CoachGeometry, width_px: float = 1100.0) -> str:
    """Left side elevation: body, floor, ceiling, windows, doors, roof units, duct."""
    uid = f"dws{next(_ids)}"
    m = 44.0
    s = (width_px - 2 * m) / g.ext_length
    H = g.ext_height
    unit_h = 0.45
    top = 24 + unit_h * s
    under = (H - g.int_height) * 0.45            # floor structure below the cabin floor
    floor_y = top + (H - under) * s                # y of the cabin floor
    ceil_y = floor_y - g.int_height * s

    def X(x):
        return m + x * s

    def Z(z):                                       # height above the cabin floor
        return floor_y - z * s

    out = [f"<rect class='b' x='{X(0):.1f}' y='{top:.1f}' width='{g.ext_length * s:.1f}' "
           f"height='{H * s:.1f}' rx='10'/>",
           f"<rect class='cav' x='{X(0) + 1:.1f}' y='{top + 1:.1f}' width='{g.ext_length * s - 2:.1f}' "
           f"height='{ceil_y - top - 1:.1f}' rx='9'/>",
           f"<line class='lv' x1='{X(0):.1f}' y1='{floor_y:.1f}' x2='{X(g.ext_length):.1f}' "
           f"y2='{floor_y:.1f}'/>",
           f"<line class='lv' x1='{X(0):.1f}' y1='{ceil_y:.1f}' x2='{X(g.ext_length):.1f}' "
           f"y2='{ceil_y:.1f}'/>"]
    # duct in the ceiling cavity and outlets at the ceiling
    duct_y = (top + ceil_y) / 2
    x_in0, x_in1 = (g.ext_length - g.int_length) / 2, (g.ext_length + g.int_length) / 2
    out.append(f"<line class='duct' x1='{X(x_in0):.1f}' y1='{duct_y:.1f}' x2='{X(x_in1):.1f}' "
               f"y2='{duct_y:.1f}'/>")
    seen = set()
    for o in g.outlets:
        key = round(o.x0, 2)
        if key in seen:
            continue
        seen.add(key)
        xm = X((o.x0 + o.x1) / 2)
        out.append(f"<line class='outl' style='stroke-width:1.2' x1='{xm:.1f}' y1='{duct_y + 3:.1f}' "
                   f"x2='{xm:.1f}' y2='{Z(o.z) + 1:.1f}'/>"
                   f"<path class='out' d='M{xm - 3:.1f},{Z(o.z) + 1:.1f} L{xm + 3:.1f},"
                   f"{Z(o.z) + 1:.1f} L{xm:.1f},{Z(o.z) + 7:.1f} z'/>")
    for w in g.windows:
        if w.side != "left":
            continue
        out.append(f"<rect class='win' x='{X(w.x0):.1f}' y='{Z(w.z1):.1f}' width='{(w.x1 - w.x0) * s:.1f}' "
                   f"height='{(w.z1 - w.z0) * s:.1f}' rx='5'/>")
    for d in g.doors:
        if d.side != "left":
            continue
        out.append(f"<rect class='door' x='{X(d.x0):.1f}' y='{Z(d.height):.1f}' width='{d.width * s:.1f}' "
                   f"height='{d.height * s:.1f}'><title>door, {d.width:g} m wide</title></rect>"
                   f"<line class='doorl' x1='{X(d.x):.1f}' y1='{Z(d.height):.1f}' x2='{X(d.x):.1f}' "
                   f"y2='{floor_y:.1f}'/>")
    for u in g.units:
        out.append(f"<rect class='unit' x='{X(u.x - u.length / 2):.1f}' y='{top - unit_h * s:.1f}' "
                   f"width='{u.length * s:.1f}' height='{unit_h * s:.1f}' rx='4'/>"
                   f"<text class='un' x='{X(u.x):.1f}' y='{top - unit_h * s / 2 + 3.5:.1f}' "
                   f"text-anchor='middle'>{escape(u.name)}</text>")
        for r in g.returns:
            if r.unit == u.name:
                out.append(f"<rect class='ret' x='{X(r.x) - 7:.1f}' y='{ceil_y - 3:.1f}' width='14' "
                           "height='6'/>")
    bottom = top + H * s
    out.append(_dim(X(0), X(g.ext_length), bottom + 24, f"{g.ext_length:g} m body length", uid))
    out.append(f"<text x='{X(g.ext_length) + 7:.1f}' y='{(floor_y + ceil_y) / 2 + 4:.1f}'>"
               f"{g.int_height:g} m</text>")
    out.append(f"<text class='hd' x='{X(0):.1f}' y='14'>END A</text>"
               f"<text class='hd' x='{X(g.ext_length):.1f}' y='14' text-anchor='end'>END B</text>")
    return _svg(width_px, bottom + 40, "".join(out), uid,
                f"Side view of the {g.name}, left side, end A on the left")


def plan_view(g: CoachGeometry, width_px: float = 1100.0, sensors=None) -> str:
    """Plan: walls, doors, seats, standing floor, supply outlets, return grilles, units."""
    uid = f"dwp{next(_ids)}"
    m = 44.0
    s = (width_px - 2 * m) / g.ext_length
    top = 22.0
    W = g.ext_width

    def X(x):
        return m + x * s

    def Y(y):                                       # +y (left side) drawn at the top
        return top + (W / 2 - y) * s

    xi0 = (g.ext_length - g.int_length) / 2
    iw = g.int_width
    # seat blocks: the standing floor is hatched everywhere else (mask)
    depth_t = (iw - 0.6) / 2 if any(sg.kind == "transverse" for sg in g.seats) else 0.5
    blocks = []
    for sg in g.seats:
        y_wall = iw / 2 if sg.side == "left" else -iw / 2
        y_in = y_wall - depth_t if sg.side == "left" else y_wall + depth_t
        y0, y1 = sorted((y_wall, y_in))
        blocks.append((sg, X(sg.x0), Y(y1), (sg.x1 - sg.x0) * s, (y1 - y0) * s))
    mask = (f"<mask id='{uid}m'><rect x='{X(xi0):.1f}' y='{Y(iw / 2):.1f}' width='{g.int_length * s:.1f}' "
            f"height='{iw * s:.1f}' fill='white'/>"
            + "".join(f"<rect x='{bx:.1f}' y='{by:.1f}' width='{bw:.1f}' height='{bh:.1f}' fill='black'/>"
                      for _, bx, by, bw, bh in blocks) + "</mask>")
    out = [f"<rect class='b' x='{X(0):.1f}' y='{top:.1f}' width='{g.ext_length * s:.1f}' "
           f"height='{W * s:.1f}' rx='10'/>", mask,
           f"<rect x='{X(xi0):.1f}' y='{Y(iw / 2):.1f}' width='{g.int_length * s:.1f}' "
           f"height='{iw * s:.1f}' fill='url(#{uid}h)' mask='url(#{uid}m)'/>"]
    for sg, bx, by, bw, bh in blocks:
        if sg.kind == "transverse":
            n = sg.seats // 2
            pitch = (sg.x1 - sg.x0) / max(n, 1)
            for k in range(n):
                out.append(f"<rect class='seat' x='{X(sg.x0 + k * pitch + 0.08):.1f}' "
                           f"y='{by + 2:.1f}' width='{(pitch - 0.25) * s:.1f}' "
                           f"height='{bh - 4:.1f}' rx='3'/>")
        else:
            out.append(f"<rect class='seat' x='{bx:.1f}' y='{by + 2:.1f}' width='{bw:.1f}' "
                       f"height='{bh - 4:.1f}' rx='3'/>")
    for d in g.doors:
        y = W / 2 if d.side == "left" else -W / 2
        out.append(f"<rect class='door' x='{X(d.x0):.1f}' y='{Y(y) - 4:.1f}' width='{d.width * s:.1f}' "
                   f"height='8'><title>door ({d.side}), {d.width:g} m wide</title></rect>")
    for o in g.outlets:
        if o.kind == "slot":
            out.append(f"<line class='outl' x1='{X(o.x0) + 2:.1f}' y1='{Y(o.y):.1f}' x2='{X(o.x1) - 2:.1f}' "
                       f"y2='{Y(o.y):.1f}'/>")
        elif o.kind == "perforated":
            out.append(f"<rect class='perf' x='{X(o.x0) + 2:.1f}' y='{Y(iw * 0.35):.1f}' "
                       f"width='{(o.x1 - o.x0) * s - 4:.1f}' height='{iw * 0.7 * s:.1f}'/>")
        else:
            out.append(f"<circle class='out' cx='{X((o.x0 + o.x1) / 2):.1f}' cy='{Y(o.y):.1f}' r='3'/>")
    for u in g.units:
        out.append(f"<rect class='unitd' x='{X(u.x - u.length / 2):.1f}' y='{Y(u.width / 2):.1f}' "
                   f"width='{u.length * s:.1f}' height='{u.width * s:.1f}'/>"
                   f"<text class='un' x='{X(u.x):.1f}' y='{Y(u.width / 2) - 5:.1f}' "
                   f"text-anchor='middle'>{escape(u.name)}</text>")
    for r in g.returns:
        out.append(f"<rect class='ret' x='{X(r.x) - 7:.1f}' y='{Y(0) - 7:.1f}' width='14' height='14' "
                   "rx='2'/>")
    for sen in sensors or []:
        out.append(f"<circle class='pm' cx='{X(sen['x']):.1f}' cy='{Y(sen['y']):.1f}' r='5' "
                   f"style='fill:var(--heat)'><title>{escape(sen['name'])}</title></circle>")
    bottom = top + W * s
    out.append(_dim(X(0), X(g.ext_length), bottom + 26, f"{g.ext_length:g} m", uid))
    out.append(f"<text class='hd' x='{X(0) - 8:.1f}' y='{Y(0) + 3:.1f}' text-anchor='end'>A</text>"
               f"<text class='hd' x='{X(g.ext_length) + 8:.1f}' y='{Y(0) + 3:.1f}'>B</text>")
    return _svg(width_px, bottom + 38, "".join(out), uid,
                f"Plan view of the {g.name}, left side at the top")
