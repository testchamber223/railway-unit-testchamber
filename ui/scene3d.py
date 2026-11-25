"""3D view of a coach run: the data package for ui/assets/viewer3d.js and the page.

Everything the 3D view shows comes from the models -- nothing is drawn "by
eye":

  body, doors, windows, seats, units, outlets, returns   core.coach_geometry
  temperature / CO2 in the cabin                          core.airflow / core.transient
      (read between cell centres with core.cellfield, the same rule as the sensors)
  air movement (tracers)                                  core.flowfield + core.tracers
  door exchange through each door                         core.transient (Brown & Solvason)
  sensors and their readings                              core.probes (UIC 553-1 / ISO 7726)
  passengers on board                                     scenario occupancy x design load

Decorative only (labelled so in the view): the outside of the body shell, the
bogies, rails and platform, and the passengers' shapes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from core import flowfield, probes, tracers, ventilation
from core.airflow import AirflowResult, AirModelParams, build_model
from core.coach_geometry import CoachGeometry
from core import psychro

ASSETS = Path(__file__).resolve().parent / "assets"
T_STOPS = ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]
C_STOPS = ["#f7fcf5", "#c7e9c0", "#74c476", "#fdae6b", "#e6550d", "#a63603"]
AISLE = 0.6                       # m, as the coach designer drawing


# ==========================================================================
# where people sit and stand (geometry -> positions; tested)
# ==========================================================================

def seat_positions(g: CoachGeometry) -> list[list[float]]:
    """One entry per seat: [x, y, facing_x, facing_y] (same layout as the 2D drawing)."""
    out = []
    iw = g.int_width
    depth_t = (iw - AISLE) / 2
    for sg in g.seats:
        s = 1.0 if sg.side == "left" else -1.0
        if sg.kind == "transverse":
            rows = max(sg.seats // 2, 1)
            pitch = (sg.x1 - sg.x0) / rows
            for r in range(rows):
                x = sg.x0 + (r + 0.5) * pitch
                face = 1.0 if r % 2 == 0 else -1.0          # facing pairs (bays)
                for frac in (0.25, 0.75):                   # window seat, aisle seat
                    out.append([x, s * (iw / 2 - frac * depth_t), face, 0.0])
        else:
            sw = (sg.x1 - sg.x0) / sg.seats
            for k in range(sg.seats):
                out.append([sg.x0 + (k + 0.5) * sw, s * (iw / 2 - 0.25), 0.0, -s])
    return out


def standing_spots(g: CoachGeometry, seed: int = 7,
                   n_needed: int | None = None) -> list[list[float]]:
    """Places where standing passengers can be drawn, most likely first (near doors).

    Free floor = interior minus the seat footprints; a grid with a small jitter,
    0.42 m (about 5.7 people per m2) or tighter, down to 0.33 m (about 9 per m2,
    a crush load), when the run carries more standees than that fits. Ordered by
    distance to the nearest door (people crowd near doors) with randomness, so
    the first N spots are where N standees are drawn. Display only: the model
    spreads the passengers' heat over the occupied cells.
    """
    need = max(int(math.ceil(1.6 * g.standing_passengers)), 40, n_needed or 0)
    spacing = 0.42
    while True:
        spots = _free_floor(g, spacing, seed)
        if len(spots) >= need or spacing <= 0.33:
            break
        spacing = max(0.33, spacing - 0.03)
    if not spots:
        return []
    rng = np.random.default_rng(seed + 1)
    doors = [d.x for d in g.doors] or [g.ext_length / 2]
    key = [min(abs(p[0] - dx) for dx in doors) + rng.uniform(0, 2.5) for p in spots]
    order = np.argsort(key)
    return [spots[i] for i in order[:need]]


def _free_floor(g: CoachGeometry, spacing: float, seed: int) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    iw, x0 = g.int_width, (g.ext_length - g.int_length) / 2
    depth_t = (iw - AISLE) / 2
    trans = any(sg.kind == "transverse" for sg in g.seats)
    jit = 0.06 * spacing / 0.42
    spots = []
    for x in np.arange(x0 + 0.3, x0 + g.int_length - 0.25, spacing):
        for y in np.arange(-iw / 2 + 0.3, iw / 2 - 0.25, spacing):
            px, py = x + rng.uniform(-jit, jit), y + rng.uniform(-jit, jit)
            blocked = False
            for sg in g.seats:
                if sg.x0 - 0.08 <= px <= sg.x1 + 0.08:
                    depth = depth_t if trans else 0.5
                    if (sg.side == "left" and py > iw / 2 - depth - 0.08) or \
                            (sg.side == "right" and py < -iw / 2 + depth + 0.08):
                        blocked = True
                        break
            if not blocked:
                spots.append([float(px), float(py)])
    return spots


# ==========================================================================
# the data package
# ==========================================================================

def _r(a, nd=3):
    return [round(float(v), nd) for v in np.asarray(a).ravel()]


def _flow(ff: flowfield.FlowField, m, n_target: int) -> dict:
    shape = ff.mass.shape
    return {
        "rho": ff.rho, "Fx": _r(ff.Fx, 6), "Fy": _r(ff.Fy, 6), "Fz": _r(ff.Fz, 6),
        "D": _r(ff.D, 6), "mass": _r(ff.mass, 6), "sink": _r(ff.sink, 7),
        "source": _r(ff.source, 7), "ret": _r(m.ret.reshape(shape), 7),
        "jets": [{"kind": j.kind, "unit": j.unit, "x0": j.x0, "x1": j.x1, "y": j.y, "z": j.z,
                  "m": j.m, "cols": [list(c) for c in j.columns]} for j in ff.jets],
        "reach": list(ff.jet_reach),
        "returns": [{**r, "cell": [int(c) for c in r["cell"]]} for r in ff.returns],
        "doorCells": [[[int(c), float(w)] for c, w in cells] for cells in ff.door_cells],
        "nTarget": n_target, "TL": tracers.T_L, "jetSpeed": tracers.JET_SPEED,
        "sigma2Min": tracers.SIGMA2_MIN, "upMax": tracers.UP_MAX_SIGMA,
        "totalMass": ff.total_mass,
    }


def _age(m, G, rho) -> dict:
    a = ventilation.air_age(m, G - m.G, rho)
    return {"tau": _r(a.tau, 2), **{k: round(v, 4) for k, v in {
        "tauN": a.tau_n, "tauExhaust": a.tau_exhaust, "meanCabin": a.mean_cabin,
        "meanOccupied": a.mean_occupied, "ace": a.ace_occupied, "epsA": a.eps_a}.items()}}


def _geometry(g: CoachGeometry, max_passengers: float | None = None) -> dict:
    return {
        "type": g.type_id, "name": g.name, "L": g.ext_length, "Wext": g.ext_width,
        "Hext": g.ext_height, "iL": g.int_length, "iW": g.int_width, "iH": g.int_height,
        "x0": (g.ext_length - g.int_length) / 2, "vestibule": g.vestibule_length,
        "duct": g.duct_type, "category": g.category,
        "doors": [{"side": d.side, "x": d.x, "width": d.width, "height": d.height}
                  for d in g.doors],
        "windows": [{"side": w.side, "x0": w.x0, "x1": w.x1, "z0": w.z0, "z1": w.z1}
                    for w in g.windows],
        "units": [{"name": u.name, "x": u.x, "length": u.length, "width": u.width}
                  for u in g.units],
        "outlets": [{"kind": o.kind, "x0": o.x0, "x1": o.x1, "y": o.y, "z": o.z,
                     "unit": o.unit} for o in g.outlets],
        "returns": [{"x": r.x, "y": r.y, "z": r.z, "area": r.area, "unit": r.unit}
                    for r in g.returns],
        "seats": seat_positions(g),
        "standing": standing_spots(g, n_needed=None if max_passengers is None
                                   else math.ceil(max_passengers) - g.seat_count),
        "seatCount": g.seat_count, "designStanding": g.standing_passengers,
        "design": g.design_passengers,
    }


def _scale(arrs: list[np.ndarray], fixed: tuple[float, float], min_span: float):
    allv = np.concatenate([np.asarray(a).ravel() for a in arrs])
    lo, hi = float(np.nanmin(allv)), float(np.nanmax(allv))
    pad = max(0.0, min_span - (hi - lo)) / 2
    return {"run": [round(lo - pad, 2), round(hi + pad, 2)], "fixed": list(fixed)}


def _sensors(layout: probes.Layout, series: dict[str, np.ndarray]) -> list[dict]:
    return [{"name": p.name, "group": p.group, "x": p.x, "y": p.y, "z": p.z,
             "purpose": p.purpose, "evidence": ", ".join(p.evidence), "note": p.note,
             "series": _r(series[p.name], 2)} for p in layout.probes]


def from_transient(r, control_sensor: str = "return_air", n_target: int = 5000) -> dict:
    """Package a core.transient run (needs a result made by this version)."""
    if r.model is None:
        raise ValueError("this run has no cell model attached; run it again")
    g = r.geometry
    ff = flowfield.from_model(r.model, r.mixing_G, r.rho,
                              door_cells=[cells for _side, cells in r.door_cells])
    layout = probes.uic553_1(g, control_sensor=control_sensor)
    t, sens = probes.read_transient(layout, r)
    idx = (t / r.scenario.dt_s).round().astype(int)
    names = [u.name for u in g.units]
    T = [f.T for f in r.frames]
    C = [f.co2 for f in r.frames]
    tim = np.mean([sens[p.name] for p in layout.group("C") if p.name.endswith("a")], axis=0)
    frames = {
        "t": _r(t, 1),
        "T": [_r(a, 2) for a in T], "C": [_r(a, 0) for a in C],
        "doors": [f.doors or "" for f in r.frames], "occ": _r([f.occupancy for f in r.frames], 3),
        "doorQ": [_r(f.door_Q or [0.0] * len(g.doors), 4) for f in r.frames],
        "load": [[round(float(r.series[f"part load {n} [-]"][i]), 3) for n in names] for i in idx],
        "supplyT": [[round(float(r.series[f"supply {n} [degC]"][i]), 2) for n in names]
                    for i in idx],
        "occMean": _r(r.series["occupied mean [degC]"][idx], 2), "tim": _r(tim, 2),
        "coil": _r(r.series["coil total [kW]"][idx], 2),
        "doorHeat": _r(r.series["door heat gain [kW]"][idx], 2),
    }
    sc = r.scenario
    max_pax = max(f.occupancy for f in r.frames) * g.design_passengers
    return {
        "meta": {"mode": "transient", "title": g.name, "scenario": sc.name,
                 "setpoint": sc.setpoint, "T_out": sc.outside.T_out,
                 "RH_out": sc.outside.RH_out, "solar": sc.outside.solar,
                 "sunny": sc.outside.sunny_side, "units": names,
                 "controlSensor": control_sensor, "dtFrame": float(t[1] - t[0]) if len(t) > 1
                 else 0.0, "energyResidual": r.energy_residual,
                 "doorCd": (r.dyn.door_cd if r.dyn else 0.6),
                 "doorSpread": (r.dyn.door_spread_m if r.dyn else 2.0),
                 "warnings": list(r.warnings)},
        "geo": _geometry(g, max_pax), "grid": _grid(ff),
        "frames": frames,
        "stops": [{"t": s.t, "dwell": s.dwell, "side": s.side} for s in r.stops],
        "flow": _flow(ff, r.model, n_target), "age": _age(r.model, r.mixing_G, r.rho),
        "sensors": _sensors(layout, sens),
        "scale": {"T": _scale(T, (18.0, 32.0), 2.0), "C": _scale(C, (400.0, 2500.0), 100.0)},
        "colormaps": {"T": T_STOPS, "C": C_STOPS},
    }


def from_steady(r: AirflowResult, units: dict, control_sensor: str = "return_air",
                params: AirModelParams | None = None, n_target: int = 5000,
                setpoint: float | None = None) -> dict:
    """Package a steady core.airflow solution (doors closed, one frame).

    setpoint: the cabin setpoint the solution was made for (centres the colour scale).
    """
    g, c = r.geometry, r.conditions
    m = build_model(g, units, c, params)
    G = m.G + m.buoyancy(r.T.reshape(-1))
    rho = 1.0 / psychro.specific_volume(float(r.T.mean()), float(r.W.mean()), c.p)
    ff = flowfield.from_model(m, G, rho)
    layout = probes.uic553_1(g, control_sensor=control_sensor)
    rows = probes.read_steady(layout, r)
    sens = {row["probe"]: np.array([row["T [degC]"]]) for row in rows}
    names = [u.name for u in g.units]
    tim = np.mean([sens[p.name][0] for p in layout.group("C") if p.name.endswith("a")])
    frames = {
        "t": [0.0], "T": [_r(r.T, 2)], "C": [_r(r.co2, 0)], "doors": [""],
        "occ": [round(c.occupancy, 3)], "doorQ": [[0.0] * len(g.doors)],
        "load": [[round(u.part_load, 3) for u in r.units]],
        "supplyT": [[round(u.supply_T, 2) for u in r.units]],
        "occMean": [round(float(r.T[:, :, 1].mean()), 2)], "tim": [round(float(tim), 2)],
        "coil": [round(sum(u.coil_total_W for u in r.units) / 1e3, 2)], "doorHeat": [0.0],
    }
    return {
        "meta": {"mode": "steady", "title": g.name, "scenario": "Steady state, doors closed",
                 "setpoint": setpoint, "T_out": c.T_out, "RH_out": c.RH_out, "solar": c.solar,
                 "sunny": c.sunny_side, "units": names, "controlSensor": control_sensor,
                 "dtFrame": 0.0, "energyResidual": r.energy_residual,
                 "doorCd": 0.6, "doorSpread": 2.0, "warnings": []},
        "geo": _geometry(g, c.occupancy * g.design_passengers), "grid": _grid(ff),
        "frames": frames, "stops": [],
        "flow": _flow(ff, m, n_target), "age": _age(m, G, rho),
        "sensors": _sensors(layout, sens),
        "scale": {"T": _scale([r.T], (18.0, 32.0), 2.0), "C": _scale([r.co2], (400.0, 2500.0),
                                                                     100.0)},
        "colormaps": {"T": T_STOPS, "C": C_STOPS},
    }


def _grid(ff: flowfield.FlowField) -> dict:
    from core import cellfield
    xc, yc, zc = cellfield.centres(ff.g, ff.nx)
    return {"nx": ff.nx, "dx": ff.dx, "x0": ff.x0, "W": ff.W, "H": ff.H,
            "zEdges": [float(z) for z in ff.z_edges], "xc": _r(xc, 5), "yc": _r(yc, 5),
            "zc": _r(zc, 5)}


# ==========================================================================
# the page
# ==========================================================================

def html(payload: dict, height_px: int = 860) -> str:
    """A self-contained HTML page (three.js inlined): works offline and as a download."""
    three = (ASSETS / "three.min.js").read_text(encoding="utf-8")
    js = (ASSETS / "viewer3d.js").read_text(encoding="utf-8")
    css = (ASSETS / "viewer3d.css").read_text(encoding="utf-8")
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    title = f"{payload['meta']['title']} - 3D air view"
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{title}</title>"
        f"<style>{css}</style></head><body><div id='app' style='height:{height_px}px'></div>"
        f"<script>{three}</script>"
        f"<script id='payload' type='application/json'>{data}</script>"
        f"<script>{js}</script></body></html>")
