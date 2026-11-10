"""Side and plan views of a CoachGeometry as SVG (drawn to scale from the geometry).

Display only: positions come straight from core.coach_geometry; nothing is
re-computed here except the conversion metres -> pixels.
"""

from __future__ import annotations

from html import escape

from core.coach_geometry import CoachGeometry

C = dict(body="#f6f7f9", line="#3d4450", glass="#cfe6f7", door="#f2b36b", seat="#8a94a6",
         stand="#fff3c4", unit="#6b7a90", duct="#1f6feb", outlet="#1f6feb", ret="#0b3d91",
         dim="#6b7280", text="#1f2937", cavity="#eef1f5")
FONT = "font-family='Source Sans Pro, Arial, sans-serif'"


def _dim(x0, x1, y, label, s) -> str:
    """Horizontal dimension line with a centred label."""
    return (f"<line x1='{x0}' y1='{y}' x2='{x1}' y2='{y}' stroke='{C['dim']}' stroke-width='1' "
            f"marker-start='url(#a)' marker-end='url(#a)'/>"
            f"<text x='{(x0 + x1) / 2}' y='{y - 5}' text-anchor='middle' font-size='12' "
            f"fill='{C['dim']}' {FONT}>{escape(label)}</text>")


def _svg(w: float, h: float, body: str) -> str:
    return (f"<svg viewBox='0 0 {w:.0f} {h:.0f}' width='100%' xmlns='http://www.w3.org/2000/svg'>"
            "<defs><marker id='a' viewBox='0 0 10 10' refX='5' refY='5' markerWidth='6' "
            f"markerHeight='6' orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' "
            f"fill='{C['dim']}'/></marker>"
            "<pattern id='hatch' width='6' height='6' patternUnits='userSpaceOnUse' "
            "patternTransform='rotate(45)'><line x1='0' y1='0' x2='0' y2='6' "
            "stroke='#e0b84c' stroke-width='1.2'/></pattern></defs>"
            f"{body}</svg>")


def side_view(g: CoachGeometry, width_px: float = 1100.0) -> str:
    """Left side elevation: body, floor, ceiling, windows, doors, roof units, duct."""
    m = 40.0
    s = (width_px - 2 * m) / g.ext_length
    H = g.ext_height
    unit_h = 0.45
    top = m + unit_h * s + 10
    under = (H - g.int_height) * 0.45            # floor structure below the cabin floor
    floor_y = top + (H - under) * s                # y of the cabin floor
    ceil_y = floor_y - g.int_height * s

    def X(x):
        return m + x * s

    def Z(z):                                       # height above the cabin floor
        return floor_y - z * s

    out = [f"<rect x='{X(0)}' y='{top}' width='{g.ext_length * s}' height='{H * s}' rx='10' "
           f"fill='{C['body']}' stroke='{C['line']}' stroke-width='1.5'/>",
           f"<rect x='{X(0)}' y='{top}' width='{g.ext_length * s}' height='{ceil_y - top}' "
           f"rx='10' fill='{C['cavity']}' stroke='none'/>",
           f"<line x1='{X(0)}' y1='{floor_y}' x2='{X(g.ext_length)}' y2='{floor_y}' "
           f"stroke='{C['line']}' stroke-dasharray='2 3'/>",
           f"<line x1='{X(0)}' y1='{ceil_y}' x2='{X(g.ext_length)}' y2='{ceil_y}' "
           f"stroke='{C['line']}' stroke-dasharray='2 3'/>"]
    # duct in the ceiling cavity and outlets at the ceiling
    duct_y = (top + ceil_y) / 2
    x_in0, x_in1 = (g.ext_length - g.int_length) / 2, (g.ext_length + g.int_length) / 2
    out.append(f"<line x1='{X(x_in0)}' y1='{duct_y}' x2='{X(x_in1)}' y2='{duct_y}' "
               f"stroke='{C['duct']}' stroke-width='5' stroke-linecap='round' opacity='0.55'/>")
    seen = set()
    for o in g.outlets:
        key = round(o.x0, 2)
        if key in seen:
            continue
        seen.add(key)
        xm = X((o.x0 + o.x1) / 2)
        out.append(f"<line x1='{xm}' y1='{duct_y + 3}' x2='{xm}' y2='{Z(o.z) + 1}' "
                   f"stroke='{C['outlet']}' stroke-width='1.2' opacity='0.8'/>"
                   f"<path d='M{xm - 3},{Z(o.z) + 1} L{xm + 3},{Z(o.z) + 1} L{xm},{Z(o.z) + 7} z' "
                   f"fill='{C['outlet']}' opacity='0.8'/>")
    for w in g.windows:
        if w.side != "left":
            continue
        out.append(f"<rect x='{X(w.x0)}' y='{Z(w.z1)}' width='{(w.x1 - w.x0) * s}' "
                   f"height='{(w.z1 - w.z0) * s}' rx='5' fill='{C['glass']}' "
                   f"stroke='{C['line']}' stroke-width='1'/>")
    for d in g.doors:
        if d.side != "left":
            continue
        out.append(f"<rect x='{X(d.x0)}' y='{Z(d.height)}' width='{d.width * s}' "
                   f"height='{d.height * s}' fill='{C['door']}' stroke='{C['line']}'/>"
                   f"<line x1='{X(d.x)}' y1='{Z(d.height)}' x2='{X(d.x)}' y2='{floor_y}' "
                   f"stroke='{C['line']}' stroke-width='0.8'/>")
    for u in g.units:
        out.append(f"<rect x='{X(u.x - u.length / 2)}' y='{top - unit_h * s}' "
                   f"width='{u.length * s}' height='{unit_h * s}' rx='4' fill='{C['unit']}'/>"
                   f"<text x='{X(u.x)}' y='{top - unit_h * s / 2 + 4}' text-anchor='middle' "
                   f"font-size='11' fill='white' {FONT}>{escape(u.name)}</text>")
        for r in g.returns:
            if r.unit == u.name:
                out.append(f"<rect x='{X(r.x) - 7}' y='{ceil_y - 3}' width='14' height='6' "
                           f"fill='{C['ret']}'/>")
    bottom = top + H * s
    out.append(_dim(X(0), X(g.ext_length), bottom + 22, f"body length {g.ext_length:g} m", s))
    out.append(f"<text x='{X(g.ext_length) + 6}' y='{(floor_y + ceil_y) / 2}' font-size='11' "
               f"fill='{C['dim']}' {FONT}>{g.int_height:g} m</text>")
    out.append(f"<text x='{m}' y='16' font-size='13' font-weight='600' fill='{C['text']}' "
               f"{FONT}>Side view (left side, end A on the left)</text>")
    return _svg(width_px, bottom + 40, "".join(out))


def plan_view(g: CoachGeometry, width_px: float = 1100.0, sensors=None) -> str:
    """Plan: walls, doors, seats, standing floor, supply outlets, return grilles, units."""
    m = 40.0
    s = (width_px - 2 * m) / g.ext_length
    top = 34.0
    W = g.ext_width

    def X(x):
        return m + x * s

    def Y(y):                                       # +y (left side) drawn at the top
        return top + (W / 2 - y) * s

    xi0 = (g.ext_length - g.int_length) / 2
    iw = g.int_width
    out = [f"<rect x='{X(0)}' y='{top}' width='{g.ext_length * s}' height='{W * s}' rx='10' "
           f"fill='{C['body']}' stroke='{C['line']}' stroke-width='1.5'/>",
           f"<rect x='{X(xi0)}' y='{Y(iw / 2)}' width='{g.int_length * s}' height='{iw * s}' "
           f"fill='url(#hatch)' opacity='0.55'/>"]
    # seats cover the hatched floor where people sit
    depth_t = (iw - 0.6) / 2 if any(sg.kind == "transverse" for sg in g.seats) else 0.5
    for sg in g.seats:
        y_wall = iw / 2 if sg.side == "left" else -iw / 2
        y_in = y_wall - depth_t if sg.side == "left" else y_wall + depth_t
        y0, y1 = sorted((y_wall, y_in))
        out.append(f"<rect x='{X(sg.x0)}' y='{Y(y1)}' width='{(sg.x1 - sg.x0) * s}' "
                   f"height='{(y1 - y0) * s}' fill='{C['body']}'/>")
        if sg.kind == "transverse":
            n = sg.seats // 2
            pitch = (sg.x1 - sg.x0) / max(n, 1)
            for k in range(n):
                out.append(f"<rect x='{X(sg.x0 + k * pitch + 0.08)}' y='{Y(y1) + 2}' "
                           f"width='{(pitch - 0.25) * s}' height='{(y1 - y0) * s - 4}' rx='3' "
                           f"fill='{C['seat']}'/>")
        else:
            out.append(f"<rect x='{X(sg.x0)}' y='{Y(y1) + 2}' width='{(sg.x1 - sg.x0) * s}' "
                       f"height='{(y1 - y0) * s - 4}' rx='3' fill='{C['seat']}'/>")
    for d in g.doors:
        y = W / 2 if d.side == "left" else -W / 2
        out.append(f"<rect x='{X(d.x0)}' y='{Y(y) - 4 if d.side == 'right' else Y(y) - 4}' "
                   f"width='{d.width * s}' height='8' fill='{C['door']}' stroke='{C['line']}'/>")
    for o in g.outlets:
        if o.kind == "slot":
            out.append(f"<line x1='{X(o.x0) + 2}' y1='{Y(o.y)}' x2='{X(o.x1) - 2}' y2='{Y(o.y)}' "
                       f"stroke='{C['outlet']}' stroke-width='3' opacity='0.75'/>")
        elif o.kind == "perforated":
            out.append(f"<rect x='{X(o.x0) + 2}' y='{Y(iw * 0.35)}' width='{(o.x1 - o.x0) * s - 4}' "
                       f"height='{iw * 0.7 * s}' fill='{C['outlet']}' opacity='0.12'/>")
        else:
            out.append(f"<circle cx='{X((o.x0 + o.x1) / 2)}' cy='{Y(o.y)}' r='3' "
                       f"fill='{C['outlet']}' opacity='0.8'/>")
    for u in g.units:
        out.append(f"<rect x='{X(u.x - u.length / 2)}' y='{Y(u.width / 2)}' width='{u.length * s}' "
                   f"height='{u.width * s}' fill='none' stroke='{C['unit']}' stroke-width='1.5' "
                   f"stroke-dasharray='6 4'/>")
    for r in g.returns:
        out.append(f"<rect x='{X(r.x) - 7}' y='{Y(0) - 7}' width='14' height='14' fill='{C['ret']}'/>")
    for sen in sensors or []:
        out.append(f"<circle cx='{X(sen['x'])}' cy='{Y(sen['y'])}' r='5' fill='#d6336c' "
                   f"stroke='white' stroke-width='1.5'><title>{escape(sen['name'])}</title></circle>")
    bottom = top + W * s
    out.append(_dim(X(0), X(g.ext_length), bottom + 24, f"{g.ext_length:g} m", s))
    out.append(f"<text x='{m}' y='16' font-size='13' font-weight='600' fill='{C['text']}' "
               f"{FONT}>Plan view (left side at the top)</text>")
    # legend
    items = [("seat", "seats"), ("stand", "standing floor"), ("door", "doors"),
             ("outlet", "supply outlets"), ("ret", "return grille"), ("unit", "roof unit (dashed)")]
    lx = m
    leg = []
    for key, text in items:
        fill = "url(#hatch)" if key == "stand" else C[key]
        leg.append(f"<rect x='{lx}' y='{bottom + 40}' width='14' height='10' fill='{fill}' "
                   f"stroke='{C['line']}' stroke-width='0.5'/><text x='{lx + 19}' "
                   f"y='{bottom + 49}' font-size='12' fill='{C['text']}' {FONT}>{text}</text>")
        lx += 30 + 7 * len(text)
    return _svg(width_px, bottom + 60, "".join(out) + "".join(leg))
