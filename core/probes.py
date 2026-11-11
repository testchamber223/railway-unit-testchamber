"""Virtual sensors (step D): where they go, why, and what they read.

LAYOUT "uic553_1" -- UIC 553-1, 2nd ed. Oct 2005 (checked in a public copy;
figures not legible in that copy, so readings of them are flagged):

  C  Mean room temperature, App. C (p. 28): open saloon, "the passenger
     accommodation is divided into three equal parts", points "on the
     diagonal". One point at the centre of each third (E-124), diagonal =
     left -> aisle -> right, at 1.1 m (E-012) and 1.7 m (E-126).
     Tim = mean of the 1.1 m points ("Tim is to be measured at a height of
     1.1 m above the floor", 7.2.2).
  V  Vestibules, App. C: "along the central connecting axis between the
     entrance doors and 0.5 m away from them" (E-127), at 1.1 m.
  D  Comfort-zone seats, App. D (p. 29): the set of seats adjacent to the
     entrance and a set near the centre of the largest saloon, plus one point
     1.7 m above the floor. Body positions (App. E: head, shoulder, knee, foot)
     have no heights in UIC 553-1, so ISO 7726 seated heights are used:
     ankle 0.1 m (E-128), abdomen 0.6 m (E-129), head 1.1 m (E-130).
     Window seat and the side of each set are our choice (not stated).
  S  Standing passenger 1 m from mid-car (our addition for urban cars, not a UIC 553-1
     point): ISO 7726 standing heights 0.1 / 1.1 / 1.7 m (E-128, E-131).
  U  The unit's own control sensor: at the return grille of each unit
     (unit card control_sensor = return_air), or the cabin mean.
  SUP Supply air of each unit (unit outlet state).
  OUT Outside air, 0.1 m from the side wall (UIC 553-1 7.2.3, E-132).
  App. G (three most unfavourable seats by AIR VELOCITY, E-133) cannot be
  placed: the zonal model has no air speeds -> needs CFD (step F).

READING A VALUE
  The zonal model has one value per cell (about 1 m x 1/3 width x 3 layers).
  A probe reads: along the coach, linear between cell centres; across, the
  cell it is in; in height, linear between layer centres (0.25 m, 1.1 m,
  upper-layer centre), constant beyond the outer centres. 1.1 m is exactly
  the occupied-layer centre; 0.1 m reads the floor layer. Vertical detail
  finer than the three layers needs CFD.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.airflow import Z_EDGES, AirflowResult, make_grid
from core.coach_geometry import CoachGeometry
from evidence.registry import Registry

_reg = Registry()

LAYOUTS = {
    "uic553_1": "UIC 553-1 (2nd ed. 2005), App. C / D / E, with ISO 7726 body heights",
}
PENDING_LAYOUTS = {
    "en13129": "EN 13129:2016 measuring points and comfort limits -- standard text needed",
    "en14750": "EN 14750-1 measuring points and comfort limits -- standard text needed",
}


@dataclass(frozen=True)
class Probe:
    name: str
    group: str            # C, V, D, S, U, SUP, OUT
    x: float              # m from end A
    y: float              # m, + = left side
    z: float              # m above the floor
    purpose: str
    evidence: tuple[str, ...]
    note: str = ""


@dataclass
class Layout:
    name: str
    probes: list[Probe]
    not_placed: list[str] = field(default_factory=list)

    def group(self, g: str) -> list[Probe]:
        return [p for p in self.probes if p.group == g]


def _num(eid: str, reg: Registry) -> float:
    return float(reg.get(eid).value)


def passenger_area(g: CoachGeometry) -> tuple[float, float]:
    """x-range of the passenger accommodation (seats and standing floor between the
    vestibules)."""
    xi0 = (g.ext_length - g.int_length) / 2
    return xi0 + g.vestibule_length, xi0 + g.int_length - g.vestibule_length


def _seat_y(g: CoachGeometry, side: str) -> float:
    """Lateral position of a seated passenger in the window seat."""
    iw = g.int_width
    transverse = any(s.kind == "transverse" for s in g.seats)
    depth = (iw - 0.6) / 2 if transverse else 0.5
    off = depth / 4 if transverse else depth / 2
    return (iw / 2 - off) if side == "left" else -(iw / 2 - off)


def _seat_x(sg, target: float) -> float:
    """x of the seat (row) of a seat group closest to target."""
    if sg.kind == "transverse":
        n = max(sg.seats // 2, 1)                  # rows, as drawn by the designer
        pitch = (sg.x1 - sg.x0) / n
        centres = sg.x0 + (np.arange(n) + 0.5) * pitch
        return float(centres[np.argmin(np.abs(centres - target))])
    return float(min(max(target, sg.x0 + 0.3), sg.x1 - 0.3))


def uic553_1(g: CoachGeometry, control_sensor: str = "return_air",
             reg: Registry | None = None) -> Layout:
    reg = reg or _reg
    h11, h17 = _num("E-012", reg), _num("E-126", reg)
    ankle, abdomen, head = _num("E-128", reg), _num("E-129", reg), _num("E-130", reg)
    head_st = _num("E-131", reg)
    d_vest, d_out = _num("E-127", reg), _num("E-132", reg)
    fractions = [float(v) for v in str(reg.get("E-124").value).split(",")]
    iw = g.int_width
    a, b = passenger_area(g)
    probes: list[Probe] = []
    fig = "Fig. 3 reading (to confirm)"

    # C: mean room temperature on the diagonal
    ys = np.linspace(iw / 3, -iw / 3, len(fractions))
    for k, (f, y) in enumerate(zip(fractions, ys), 1):
        x = a + f * (b - a)
        for z, eid, tag in ((h11, "E-012", "a"), (h17, "E-126", "b")):
            probes.append(Probe(f"C{k}{tag}", "C", x, float(y), z,
                                f"mean room temperature, part {k} of 3, {z:g} m",
                                ("E-124", eid), fig))

    # V: vestibules (only where the coach has them)
    if g.vestibule_length > 0:
        xi0 = (g.ext_length - g.int_length) / 2
        for end, (v0, v1) in enumerate(((xi0, xi0 + g.vestibule_length),
                                        (xi0 + g.int_length - g.vestibule_length,
                                         xi0 + g.int_length)), 1):
            ds = [d for d in g.doors if v0 <= d.x <= v1]
            for d in ds:
                y = iw / 2 - d_vest if d.side == "left" else -(iw / 2 - d_vest)
                probes.append(Probe(f"V{end}{d.side[0].upper()}", "V", d.x, y, h11,
                                    f"vestibule {end}, {d_vest:g} m from the {d.side} door",
                                    ("E-127", "E-012")))

    # D: comfort-zone seats
    if g.seats and g.doors:
        door = min(g.doors, key=lambda d: d.x)

        def dist(sg, x):
            return 0.0 if sg.x0 <= x <= sg.x1 else min(abs(sg.x0 - x), abs(sg.x1 - x))

        entrance = min([s for s in g.seats if s.side == door.side] or g.seats,
                       key=lambda s: dist(s, door.x))
        other = "right" if entrance.side == "left" else "left"
        mid = (a + b) / 2
        centre = min([s for s in g.seats if s.side == other] or g.seats,
                     key=lambda s: dist(s, mid))
        for k, (sg, label, target) in enumerate(
                ((entrance, "next to the entrance", door.x),
                 (centre, "near the centre of the saloon", mid)), 1):
            x = _seat_x(sg, target)
            y = _seat_y(g, sg.side)
            for z, eid, part in ((ankle, "E-128", "ankle"), (abdomen, "E-129", "abdomen"),
                                 (head, "E-130", "head")):
                probes.append(Probe(f"D{k}-{part}", "D", x, y, z,
                                    f"seated passenger {label} ({sg.side} window seat), {part}",
                                    ("App. D", eid),
                                    "window seat and side are our choice (App. D does not say)"))
            probes.append(Probe(f"D{k}-1.7", "D", x, 0.0, h17,
                                f"1.7 m point of measuring zone {k}", ("App. D", "E-126")))

    # S: standing passenger mid-car (urban cars carry standees)
    if g.standing_passengers > 0:
        x = (a + b) / 2 + 1.0              # beside the C2 point, not on top of it
        for z, eid, part in ((ankle, "E-128", "ankle"), (h11, "E-012", "abdomen"),
                             (head_st, "E-131", "head")):
            probes.append(Probe(f"S-{part}", "S", x, 0.0, z,
                                f"standing passenger mid-car, {part}", (eid, "ISO 7726"),
                                "our addition (EN 14750-1 layout pending)"))

    # U / SUP: the units' own sensors and supply air
    for u in g.units:
        r = next(rg for rg in g.returns if rg.unit == u.name)
        if control_sensor == "return_air":
            probes.append(Probe(f"U-{u.name}", "U", r.x, r.y, r.z,
                                f"{u.name} control sensor at its return grille",
                                ("unit card: control_sensor",)))
        probes.append(Probe(f"SUP-{u.name}", "SUP", u.x, 0.0, g.int_height,
                            f"{u.name} supply air", ("unit model",)))
    if control_sensor != "return_air":
        probes.append(Probe("U-cabin", "U", (a + b) / 2, 0.0, h11,
                            "control sensor = mean of the occupied zone",
                            ("unit card: control_sensor",)))

    probes.append(Probe("OUT", "OUT", 0.3 * g.ext_length, g.ext_width / 2 + d_out, h11,
                        f"outside air, {d_out:g} m from the side wall", ("E-132",)))
    not_placed = [f"App. G: the {int(_num('E-133', reg))} most unfavourable seats are found by "
                  "the highest AIR VELOCITY at 1.1 m (E-133); the zonal model has no air "
                  "speeds, so these need CFD (step F)."]
    return Layout("uic553_1", probes, not_placed)


# ==========================================================================
# Reading values from the models
# ==========================================================================

def _weights(g: CoachGeometry, p: Probe, nx: int):
    """[(i, j, k, w)] cell weights for one probe (see module docstring)."""
    grid = make_grid(g)
    dx = g.int_length / nx
    xc = grid.x0 + (np.arange(nx) + 0.5) * dx
    x = min(max(p.x, xc[0]), xc[-1])
    i1 = int(np.searchsorted(xc, x))
    i1 = min(max(i1, 1), nx - 1)
    i0 = i1 - 1
    fx = (x - xc[i0]) / (xc[i1] - xc[i0])
    iw = g.int_width
    j = 0 if p.y > iw / 6 else (2 if p.y < -iw / 6 else 1)
    zc = [0.5 * (Z_EDGES[0] + Z_EDGES[1]), 0.5 * (Z_EDGES[1] + Z_EDGES[2]),
          0.5 * (Z_EDGES[2] + g.int_height)]
    z = min(max(p.z, zc[0]), zc[2])
    k1 = 1 if z <= zc[1] else 2
    k0 = k1 - 1
    fz = (z - zc[k0]) / (zc[k1] - zc[k0])
    out = []
    for i, wx in ((i0, 1 - fx), (i1, fx)):
        for k, wz in ((k0, 1 - fz), (k1, fz)):
            if wx * wz > 0:
                out.append((i, j, k, wx * wz))
    return out


def read_field(g: CoachGeometry, field3: np.ndarray, p: Probe) -> float:
    return float(sum(w * field3[i, j, k] for i, j, k, w in _weights(g, p, field3.shape[0])))


def read_steady(layout: Layout, r: AirflowResult) -> list[dict]:
    """One row per probe: position, purpose, evidence and T / RH / CO2."""
    g = r.geometry
    sup = {u.name: u for u in r.units}
    rows = []
    for p in layout.probes:
        if p.group == "OUT":
            T, RH, C = r.conditions.T_out, r.conditions.RH_out * 100, r.conditions.co2_out_ppm
        elif p.group == "SUP":
            u = sup[p.name[4:]]
            T, RH, C = u.supply_T, float("nan"), float("nan")
        else:
            T = read_field(g, r.T, p)
            RH = read_field(g, r.RH * 100, p)
            C = read_field(g, r.co2, p)
        rows.append({"probe": p.name, "group": p.group, "x [m]": round(p.x, 2),
                     "y [m]": round(p.y, 2), "height [m]": round(p.z, 2),
                     "purpose": p.purpose, "evidence": ", ".join(p.evidence),
                     "note": p.note, "T [degC]": T, "RH [%]": RH, "CO2 [ppm]": C})
    return rows


def metrics(layout: Layout, readings: dict[str, float]) -> dict[str, float | None]:
    """UIC-style quantities from probe temperatures {probe name: T}."""
    h11 = [p.name for p in layout.group("C") if p.name.endswith("a")]
    tim = float(np.mean([readings[n] for n in h11])) if h11 else None
    pts = [p.name for p in layout.probes if p.group in ("C", "V", "D")
           and abs(p.z - _num("E-012", _reg)) < 1e-9]
    vals = [readings[n] for n in pts]
    out: dict[str, float | None] = {
        "Tim, mean room temperature at 1.1 m [degC]": tim,
        "spread of the 1.1 m points [K]": (max(vals) - min(vals)) if vals else None,
    }
    for k in (1, 2):
        if f"D{k}-head" in readings:
            out[f"seat {k}: head - ankle [K]"] = readings[f"D{k}-head"] - readings[f"D{k}-ankle"]
    if "S-head" in readings:
        out["standing: head - ankle [K]"] = readings["S-head"] - readings["S-ankle"]
    for p in layout.group("U"):
        if tim is not None:
            out[f"{p.name} minus Tim [K]"] = readings[p.name] - tim
    return out


def read_transient(layout: Layout, r) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Probe temperature series from the frames of a time run (core.transient)."""
    g = r.geometry
    t = np.array([f.t for f in r.frames])
    out: dict[str, np.ndarray] = {}
    idx = (t / r.scenario.dt_s).round().astype(int)
    for p in layout.probes:
        if p.group == "OUT":
            out[p.name] = np.full(len(t), r.scenario.outside.T_out)
        elif p.group == "SUP":
            out[p.name] = r.series[f"supply {p.name[4:]} [degC]"][idx]
        else:
            w = _weights(g, p, r.frames[0].T.shape[0])
            out[p.name] = np.array([sum(wt * f.T[i, j, k] for i, j, k, wt in w)
                                    for f in r.frames])
    return t, out
