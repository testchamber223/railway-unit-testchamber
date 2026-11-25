"""Time-dependent cabin: door openings, station stops, thermostat (step C).

Builds on the steady zonal model (core.airflow): the same cells, air movement,
mixing and heat sources, now integrated in time.

HEAT STORAGE
    Air in every cell (rho * V * cp) plus one lumped INTERIOR MASS node per cell
    (seats, panels, floor, walls) coupled to the cell air by h * A:
        C_m dT_m/dt = hA (T_air - T_m)
    Total heat capacity air + interior = 0.2 MJ/K per metre of body by default
    (the coach designer's default; the demo coach card uses 5.0 MJ/K for a
    26.4 m coach), shared between cells by surface area and volume. h = 8
    W/(m2 K) combined convection + radiation on interior surfaces (typical,
    ASHRAE Fundamentals Ch. 4, approx.); interior surface = 1.5 x the envelope
    inside surface (seats and partitions, assumption). These set how fast the
    cabin recovers after a door opening; to calibrate with a pull-down test.

DOOR OPENING (two-way buoyancy exchange through a large vertical opening)
    Brown & Solvason (1962), Int. J. Heat Mass Transfer 5:859-868:
        Q = (Cd / 3) * W * sqrt(g * H^3 * |dT| / T_mean)     [m3/s, each way]
    W, H door width and height, dT outside - inside (air next to the door).
    Cd = 0.6 (measured 0.4-0.6, e.g. Kiel & Wilson 1989, ASHRAE Trans. 95(2)).
    Cold cabin air leaves through the lower part of the door while hot outside
    air enters through the upper part. The exchange is driven by the cabin air
    around the door and spread over the cells around it (gravity current,
    see _door_cells); each of those cells swaps its share with outside air. Platform wind, the train's own pressure and
    passengers walking through are NOT included (would add exchange).

THERMOSTAT
    core.control.Controller from the unit card (control_* fields: on/off,
    staged or inverter), reading the return-air cell of its unit (or the
    occupied mean for control_sensor = cabin_mean) every control_sample_period.
    "off" means fan only (ventilation). The coil's supply temperature follows
    a capacity change with a first-order lag (60 s, assumption).

TIME STEPPING
    Implicit (backward) Euler for air temperature + interior mass, moisture
    and CO2, dt = 2 s by default. The units, controller and door exchange are
    updated from the previous step (explicit coupling). The sensible energy
    balance of every step is exact by construction and checked over the run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core import psychro
from core.airflow import AirModelParams, CabinModel, Conditions, build_model, solve, \
    solve_setpoint
from core.coach_geometry import CoachGeometry
from core.control import ControlParams, Controller
from core.unit import DXUnit

SCENARIOS_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios"
G_ACC = 9.81


# ==========================================================================
# Parameters
# ==========================================================================

@dataclass(frozen=True)
class DynParams:
    """Dynamic-model parameters (typical values, labelled; to calibrate)."""

    capacity_per_m_J_K: float = 0.2e6   # air + interior mass per metre of body [J/K]
    h_interior: float = 8.0             # interior surfaces to air [W/(m2 K)]
    interior_area_factor: float = 1.5   # interior surface / envelope inside surface [-]
    door_cd: float = 0.6                # Brown & Solvason discharge coefficient [-]
    door_spread_m: float = 2.0          # how far into the cabin a door exchanges [m]
    supply_lag_s: float = 60.0          # coil response to a capacity change [s]


# ==========================================================================
# Scenarios (data/scenarios/*.yaml)
# ==========================================================================

Side = Literal["left", "right", "both"]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Stop(_M):
    t: float = Field(ge=0, description="doors open at [s]")
    dwell: float = Field(gt=0, le=1800, description="doors open for [s]")
    side: Side
    occupancy_after: float | None = Field(None, ge=0, le=2.0)


class StopPattern(_M):
    first: float = Field(ge=0)
    every: float = Field(gt=0)
    dwell: float = Field(gt=0, le=1800)
    side: Side
    count: int | None = Field(None, ge=1)
    occupancy_after: list[float] = Field(default_factory=list)   # cycled over the stops


class Outside(_M):
    T_out: float = Field(ge=-40, le=60)
    RH_out: float = Field(ge=0.01, le=1.0)
    solar: float = Field(0.0, ge=0, le=1200)
    sunny_side: Literal["left", "right"] = "left"


class InitialState(_M):
    """A uniform start (e.g. a coach soaked in the sun before a pull-down)."""

    T_C: float = Field(ge=-40, le=70)
    RH: float = Field(ge=0.0, le=1.0)


class Scenario(_M):
    name: str
    description: str = ""
    basis: str = ""                      # where the timings come from
    coach_type: str | None = None        # suggested coach type
    duration_s: float = Field(gt=0, le=4 * 3600)
    dt_s: float = Field(2.0, gt=0, le=30)
    outside: Outside
    setpoint: float = Field(ge=16, le=30)
    initial_occupancy: float = Field(1.0, ge=0, le=2.0)
    stops: list[Stop] = Field(default_factory=list)
    pattern: StopPattern | None = None
    # None (default): start from the steady state with the doors closed. Given:
    # air and interior mass start uniform at T_C, humidity from RH, CO2 at the
    # outside level (Conditions.co2_out_ppm) -- a pull-down from a soak.
    initial: InitialState | None = None

    @model_validator(mode="after")
    def _check(self):
        st = self.all_stops()
        for a, b in zip(st, st[1:]):
            if b.t < a.t + a.dwell:
                raise ValueError(f"stops overlap: doors at {b.t:g} s open before the stop at "
                                 f"{a.t:g} s has closed them")
        return self

    def all_stops(self) -> list[Stop]:
        out = list(self.stops)
        p = self.pattern
        if p is not None:
            k, t = 0, p.first
            while t < self.duration_s and (p.count is None or k < p.count):
                occ = p.occupancy_after[k % len(p.occupancy_after)] if p.occupancy_after \
                    else None
                out.append(Stop(t=t, dwell=p.dwell, side=p.side, occupancy_after=occ))
                k += 1
                t += p.every
        return sorted((s for s in out if s.t < self.duration_s), key=lambda s: s.t)


def available_scenarios() -> list[str]:
    return sorted(p.stem for p in SCENARIOS_DIR.glob("*.yaml") if not p.stem.startswith("_"))


def load_scenario(name_or_path: str | Path) -> Scenario:
    path = Path(name_or_path)
    if not path.suffix:
        path = SCENARIOS_DIR / f"{name_or_path}.yaml"
    return Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def occupancy_at(sc: Scenario, t: float) -> float:
    """Passengers on board (fraction of design) at time t; changes linearly while
    the doors are open."""
    occ = sc.initial_occupancy
    for s in sc.all_stops():
        after = occ if s.occupancy_after is None else s.occupancy_after
        if t < s.t:
            break
        if t < s.t + s.dwell:
            return occ + (after - occ) * (t - s.t) / s.dwell
        occ = after
    return occ


def doors_open_at(sc: Scenario, t: float) -> Side | None:
    for s in sc.all_stops():
        if s.t <= t < s.t + s.dwell:
            return s.side
    return None


def _w_sat(T: np.ndarray, p: float) -> np.ndarray:
    """Saturation humidity ratio [kg/kg], vectorised (Magnus over water, approx.;
    within 0.3 % of ASHRAE for 0-50 degC). Used only for the saturation cap and
    the RH display of the time model."""
    pws = 610.94 * np.exp(17.625 * T / (T + 243.04))
    return 0.621945 * pws / (p - pws)


# ==========================================================================
# Door exchange
# ==========================================================================

def door_exchange_m3_s(width: float, height: float, dT: float, T_mean_C: float,
                       cd: float = 0.6) -> float:
    """Brown & Solvason two-way exchange through a vertical opening [m3/s each way]."""
    return cd / 3.0 * width * math.sqrt(G_ACC * height ** 3 * abs(dT) / (T_mean_C + 273.15))


def _door_cells(m: CabinModel, spread_m: float) -> list[tuple[str, list[tuple[int, float]]]]:
    """For every door: (side, [(cell, weight)]), weights summing to 1.

    The exchanged air does not stay at the doorway: the warm inflow runs into the
    cabin as a gravity current under the ceiling and the cold outflow is fed by
    air drawn along the floor. So each door exchanges with the cells around it,
    weighted exp(-|x - x_door| / spread) along the coach, 0.6 / 0.25 / 0.15
    across (door side / aisle / far side) and by the share of the door height in
    each layer. spread = 2 m (assumption; the gravity-current front moves about
    0.5 m/s, so it reaches several metres in a 30 s dwell, but most of the
    exchange stays near the door) -- to calibrate with the Ansys door case.
    """
    grid, g = m.grid, m.g
    out = []
    z_edges = (0.0, grid.heights[0], grid.heights[0] + grid.heights[1], g.int_height)
    for d in g.doors:
        j_d = 0 if d.side == "left" else 2
        col_w = {j_d: 0.6, 1: 0.25, 2 - j_d: 0.15}
        lay_w = [max(0.0, min(d.height, z_edges[k + 1]) - z_edges[k]) / d.height
                 for k in range(3)]
        lay_w[2] = max(lay_w[2], 0.1)        # the warm current runs along the ceiling
        cells = []
        for i in range(grid.nx):
            xc = grid.x0 + (i + 0.5) * grid.dx
            fx = math.exp(-abs(xc - d.x) / spread_m)
            if fx < 1e-3:
                continue
            for j in range(3):
                for k in range(3):
                    cells.append((grid.idx(i, j, k), fx * col_w[j] * lay_w[k]))
        tot = sum(w for _, w in cells)
        out.append((d.side, [(a, w / tot) for a, w in cells]))
    return out


# ==========================================================================
# Result
# ==========================================================================

@dataclass
class Frame:
    t: float
    T: np.ndarray            # [nx, 3, 3] degC
    co2: np.ndarray          # [nx, 3, 3] ppm
    doors: Side | None
    occupancy: float
    door_Q: tuple[float, ...] = ()   # exchange through each door (g.doors order), m3/s each way


@dataclass
class TransientResult:
    geometry: CoachGeometry
    scenario: Scenario
    dx: float
    t: np.ndarray
    series: dict[str, np.ndarray]        # named time series (probes, unit, totals)
    frames: list[Frame]
    stops: list[Stop]
    energy_residual: float               # |sum of step balances| / sum |gains|
    probe_cells: dict[str, tuple[int, int, int]]
    warnings: list[str] = field(default_factory=list)
    model: CabinModel | None = None          # the cell network the run used
    mixing_G: np.ndarray | None = None       # mixing conductance used (model G + overturning)
    rho: float = 1.18                        # air density used [kg/m3]
    door_cells: list = field(default_factory=list)   # per door: [(cell, weight)]
    dyn: DynParams | None = None                 # dynamic parameters the run used

    def recovery_times(self, band_K: float = 0.5) -> list[float | None]:
        """Per stop: time after the doors close until the occupied mean is back
        within band_K of its value just before they opened (None: not before the
        next stop / end of run)."""
        occ = self.series["occupied mean [degC]"]
        out = []
        stops = self.stops
        for n, s in enumerate(stops):
            i0 = max(0, int(np.searchsorted(self.t, s.t)) - 1)
            ref = occ[i0]
            close = s.t + s.dwell
            end = stops[n + 1].t if n + 1 < len(stops) else self.t[-1] + 1
            idx = np.where((self.t >= close) & (self.t < end))[0]
            back = [i for i in idx if occ[i] <= ref + band_K]
            out.append(float(self.t[back[0]] - close) if back else None)
        return out

    def stop_windows(self, after_s: float = 120.0) -> list[tuple[int, int]]:
        """Per stop: sample indices (i0, i1), both inclusive, that belong to it.

        From the sample just before the doors open until `after_s` after they
        close -- but never into the next stop's door opening. (Without that
        cut, stops every 2 min with 30 s dwell took the NEXT stop's peak as
        their own: the metro peak hour showed +2.8 K for stop 1 whose own rise
        is +2.2 K.)"""
        t, out = self.t, []
        for n, s in enumerate(self.stops):
            i0 = max(0, int(np.searchsorted(t, s.t)) - 1)
            end = s.t + s.dwell + after_s
            if n + 1 < len(self.stops):
                end = min(end, self.stops[n + 1].t)
            i1 = int(np.searchsorted(t, end)) - 1      # last sample before `end`
            out.append((i0, int(min(max(i1, i0), len(t) - 1))))
        return out

    def stop_rises(self) -> list[dict[str, float]]:
        """Per stop: occupied mean just before the doors open, its peak within
        the stop's own window (stop_windows), the rise and when it peaked."""
        occ = self.series["occupied mean [degC]"]
        rows = []
        for i0, i1 in self.stop_windows():
            seg = occ[i0:i1 + 1]
            k = int(np.argmax(seg))
            rows.append({"before [degC]": float(occ[i0]), "peak [degC]": float(seg[k]),
                         "rise [K]": float(seg[k] - occ[i0]), "peak at [s]": float(self.t[i0 + k])})
        return rows

    def metrics(self) -> dict[str, float | None]:
        s, t = self.series, self.t
        occ = s["occupied mean [degC]"]
        sp = self.scenario.setpoint
        dt = np.diff(t, append=t[-1] + (t[1] - t[0] if len(t) > 1 else 0))
        rises = [r["rise [K]"] for r in self.stop_rises()]
        rec = [r for r in self.recovery_times() if r is not None]
        n_rec_missing = sum(r is None for r in self.recovery_times())
        load_cols = [k for k in s if k.startswith("part load")]
        return {
            "occupied mean, time average [degC]": float(np.sum(occ * dt) / np.sum(dt)),
            "occupied mean, peak [degC]": float(occ.max()),
            "door zone, peak [degC]": float(s["door zone (occupied) [degC]"].max()),
            "largest rise at a stop [K]": max(rises) if rises else 0.0,
            "mean recovery after a stop [s]": float(np.mean(rec)) if rec else None,
            "stops not recovered before the next": float(n_rec_missing),
            "time above setpoint + 2 K [%]": float(np.sum(dt[occ > sp + 2]) / np.sum(dt) * 100),
            "heat in through doors [kWh]": float(np.sum(s["door heat gain [kW]"] * dt) / 3600),
            "cooling delivered by coils [kWh]": float(np.sum(s["coil total [kW]"] * dt) / 3600),
            "mean part load [-]": float(np.mean([np.sum(s[k] * dt) / np.sum(dt)
                                                 for k in load_cols])),
            "compressor starts": float(s["compressor starts"][-1]),
            "max CO2 [ppm]": float(s["CO2 max [ppm]"].max()),
        }


# ==========================================================================
# Simulation
# ==========================================================================

def simulate(g: CoachGeometry, units: dict[str, DXUnit], sc: Scenario,
             controls: dict[str, ControlParams] | None = None,
             part_load: float | None = None,
             envelope: dict | None = None,
             params: AirModelParams | None = None, dyn: DynParams | None = None,
             frame_every_s: float = 5.0, refresh_buoyancy: bool = False) -> TransientResult:
    """Run a scenario. Give ``controls`` (one ControlParams per unit) for thermostat
    control, or ``part_load`` for a fixed capacity (verification).

    refresh_buoyancy (only with ``sc.initial``): recompute the buoyant overturning
    G_b from the current field every step instead of freezing it at the start --
    a pull-down from a uniform soak starts with no layering at all."""
    if (controls is None) == (part_load is None):
        raise ValueError("give either controls (thermostat) or a fixed part_load")
    if refresh_buoyancy and sc.initial is None:
        raise ValueError("refresh_buoyancy is only used with a scenario 'initial' state")
    dyn = dyn or DynParams()
    envelope = envelope or {}
    o = sc.outside
    c0 = Conditions(T_out=o.T_out, RH_out=o.RH_out, solar=o.solar, sunny_side=o.sunny_side,
                    occupancy=sc.initial_occupancy, **envelope)
    warnings: list[str] = []

    # ---- initial state: steady, doors closed (or a given uniform state) -----
    m = build_model(g, units, c0, params)
    grid, n = m.grid, m.grid.n
    W_out, p_atm = m.W_out, c0.p
    names = [u.name for u in g.units]
    if sc.initial is None:
        if part_load is not None:
            r0 = solve(g, units, c0, part_load, params)
        else:
            r0 = solve_setpoint(g, units, c0, sc.setpoint, params)
            if r0.capacity_limited:
                warnings.append(f"the units cannot hold {sc.setpoint:g} degC even before the "
                                f"first stop (steady full load: "
                                f"{r0.T[:, :, 1].mean():.1f} degC)")
        T = r0.T.reshape(-1).copy()
        W = r0.W.reshape(-1).copy()
        C = r0.co2.reshape(-1).copy()
        sup = {u.name: u for u in r0.units}
        Ts = {x: sup[x].supply_T for x in names}
        Ws = {x: sup[x].supply_W for x in names}
    else:
        T = np.full(n, float(sc.initial.T_C))
        W = np.full(n, psychro.humidity_ratio(sc.initial.T_C, sc.initial.RH, p_atm))
        C = np.full(n, float(c0.co2_out_ppm))
        # the unit has been off: it starts by blowing the mixed (unconditioned) air
        Ts, Ws = {}, {}
        for x in names:
            rc = m.ret_cell[x]
            r = units[x].operate(T[rc], W[rc], o.T_out, W_out, o.T_out, "ventilation", 0.0)
            Ts[x], Ws[x] = r.supply.T_C, r.supply.W
    Tm = T.copy()
    G_b = m.buoyancy(T)                       # overturning frozen at the initial field
    M = m.transport(G_b)

    # ---- storage ------------------------------------------------------------
    rho = 1.0 / psychro.specific_volume(float(T.mean()), float(W.mean()), p_atm)
    m_air = rho * m.vol
    C_total = dyn.capacity_per_m_J_K * g.ext_length
    C_int = max(C_total - float(m_air.sum()) * 1006.0, 0.0)
    w = 0.5 * m.area / m.area.sum() + 0.5 * m.vol / m.vol.sum()
    Cm = C_int * w
    hA = dyn.h_interior * dyn.interior_area_factor * float(m.area.sum()) * w

    # ---- doors, probes ------------------------------------------------------
    door_cells = _door_cells(m, dyn.door_spread_m)
    stops = sc.all_stops()
    door_ref = next((d for d in g.doors if stops and
                     (stops[0].side in (d.side, "both"))), g.doors[0] if g.doors else None)
    if door_ref is not None:
        i_d = min(grid.nx - 1, max(0, int((door_ref.x - grid.x0) // grid.dx)))
        j_d = 0 if door_ref.side == "left" else 2
    else:
        i_d, j_d = 0, 0
    probes = {"door zone (occupied) [degC]": (i_d, j_d, 1),
              "door zone (floor) [degC]": (i_d, j_d, 0),
              "mid-car aisle (occupied) [degC]": (grid.nx // 2, 1, 1)}

    # ---- units and controllers ---------------------------------------------
    ctrl: dict[str, Controller] = {}
    if controls is not None:
        for x in names:
            ctrl[x] = Controller(controls[x])
    mode = {x: "cooling" if part_load else "off" for x in names}
    frac = {x: part_load or 0.0 for x in names}
    next_sample = {x: 0.0 for x in names}
    starts = 0

    src_cache: dict[float, tuple] = {}

    def sources(occ: float):
        key = round(occ, 3)
        if key not in src_cache:
            c = Conditions(**{**c0.__dict__, "occupancy": key})
            src_cache[key] = m.sources(c)
        return src_cache[key]

    dt = sc.dt_s
    steps = int(math.ceil(sc.duration_s / dt))
    keys = (["occupied mean [degC]"] + list(probes)
            + [f"return air {x} [degC]" for x in names]
            + [f"supply {x} [degC]" for x in names]
            + [f"part load {x} [-]" for x in names]
            + ["coil total [kW]", "door heat gain [kW]", "occupied mean RH [%]",
               "CO2 occupied mean [ppm]", "CO2 max [ppm]", "occupancy [-]", "doors open [-]",
               "compressor starts"])
    rec = {k: np.zeros(steps + 1) for k in keys}
    t_arr = np.arange(steps + 1) * dt
    frames: list[Frame] = []
    lag = 1.0 - math.exp(-dt / dyn.supply_lag_s) if dyn.supply_lag_s > 0 else 1.0
    bal_sum, gain_abs = 0.0, 0.0
    coil_kW = 0.0
    door_kW = 0.0

    def record(step: int, t: float, occ: float, side):
        occ_cells = T.reshape(grid.nx, 3, 3)[:, :, 1]
        rec["occupied mean [degC]"][step] = occ_cells.mean()
        for name, (i, j, k) in probes.items():
            rec[name][step] = T[grid.idx(i, j, k)]
        for x in names:
            rec[f"return air {x} [degC]"][step] = T[m.ret_cell[x]]
            rec[f"supply {x} [degC]"][step] = Ts[x]
            rec[f"part load {x} [-]"][step] = frac[x] if mode[x] == "cooling" else 0.0
        rec["coil total [kW]"][step] = coil_kW
        rec["door heat gain [kW]"][step] = door_kW
        Wo = W.reshape(grid.nx, 3, 3)[:, :, 1].reshape(-1)
        rec["occupied mean RH [%]"][step] = 100 * float(np.mean(
            Wo / _w_sat(occ_cells.reshape(-1), p_atm) * (0.622 + _w_sat(
                occ_cells.reshape(-1), p_atm)) / (0.622 + Wo)))
        rec["CO2 occupied mean [ppm]"][step] = C.reshape(grid.nx, 3, 3)[:, :, 1].mean()
        rec["CO2 max [ppm]"][step] = C.max()
        rec["occupancy [-]"][step] = occ
        rec["doors open [-]"][step] = 0.0 if side is None else 1.0
        rec["compressor starts"][step] = starts

    record(0, 0.0, occupancy_at(sc, 0.0), doors_open_at(sc, 0.0))
    frames.append(Frame(0.0, T.reshape(grid.nx, 3, 3).copy(), C.reshape(grid.nx, 3, 3).copy(),
                        doors_open_at(sc, 0.0), occupancy_at(sc, 0.0),
                        tuple(0.0 for _ in g.doors)))
    next_frame = frame_every_s
    door_Q = [0.0] * len(g.doors)

    for step in range(steps):
        t = step * dt
        occ = occupancy_at(sc, t)
        side = doors_open_at(sc, t)

        # ---- controller and units (from the current state) ------------------
        coil_kW = 0.0
        for x in names:
            if ctrl and t >= next_sample[x] - 1e-9:
                P = ctrl[x].params
                T_meas = (T[m.ret_cell[x]] if P.sensor == "return_air"
                          else float(T.reshape(grid.nx, 3, 3)[:, :, 1].mean()))
                new_mode, new_frac = ctrl[x].step(t, T_meas, sc.setpoint)
                if new_mode == "cooling" and mode[x] != "cooling":
                    starts += 1
                mode[x], frac[x] = new_mode, new_frac
                next_sample[x] = t + P.sample_s
            md = {"cooling": "cooling", "heating": "heating"}.get(mode[x], "ventilation")
            rc = m.ret_cell[x]
            res = units[x].operate(T[rc], W[rc], o.T_out, W_out, o.T_out, md,
                                   frac[x] if md != "ventilation" else 0.0)
            Ts[x] += (res.supply.T_C - Ts[x]) * lag
            Ws[x] += (res.supply.W - Ws[x]) * lag
            coil_kW += (res.coil.Q_total_W / 1e3) if res.coil else 0.0

        # ---- door exchange (kg/s per cell, each way) ------------------------
        e = np.zeros(n)
        door_Q = [0.0] * len(g.doors)
        if side is not None:
            for d_idx, (d_side, cells) in enumerate(door_cells):
                if side != "both" and d_side != side:
                    continue
                d = g.doors[d_idx]
                T_in = sum(T[a] * wgt for a, wgt in cells)
                Q = door_exchange_m3_s(d.width, d.height, o.T_out - T_in,
                                       0.5 * (o.T_out + T_in), dyn.door_cd)
                door_Q[d_idx] = Q
                for a, wgt in cells:
                    e[a] += rho * Q * wgt

        # ---- one implicit step to t + dt ------------------------------------
        if refresh_buoyancy:
            G_b = m.buoyancy(T)
            M = m.transport(G_b)
        UA, Q0, lat, co2_src, _ = sources(occ)
        cp = 1006.0 + 1860.0 * float(W.mean())
        a = (Cm / dt) / (Cm / dt + hA) if C_int > 0 else np.zeros(n)
        sup_T = sum(m.unit_maps[x] * Ts[x] for x in names)
        sup_W = sum(m.unit_maps[x] * Ws[x] for x in names)
        frac_fr = {x: m.m_fr[x] / m.m_sup[x] for x in names}
        sup_C = sum(m.unit_maps[x] * (frac_fr[x] * c0.co2_out_ppm
                                      + (1 - frac_fr[x]) * C[m.ret_cell[x]]) for x in names)
        A_T = M + np.diag(m_air / dt + e + (UA + hA * a) / cp)
        rhs = m_air / dt * T + sup_T + e * o.T_out + (Q0 + UA * o.T_out + hA * a * Tm) / cp
        T_new = np.linalg.solve(A_T, rhs)
        Tm_new = a * Tm + (1 - a) * T_new
        # sensible energy balance of this step [W]
        stored = float(np.sum(m_air * cp * (T_new - T) + Cm * (Tm_new - Tm))) / dt
        flows = cp * float(np.sum(sup_T) - np.sum((m.ret + m.exfil) * T_new))
        gains = float(np.sum(Q0 + UA * (o.T_out - T_new) + cp * e * (o.T_out - T_new)))
        bal_sum += abs(stored - flows - gains) * dt
        gain_abs += abs(gains) * dt
        door_kW = float(np.sum(cp * e * (o.T_out - T_new))) / 1e3

        A_W = M + np.diag(m_air / dt + e)
        W_new = np.linalg.solve(A_W, m_air / dt * W + sup_W + e * W_out
                                + lat / (2501e3 + 1860.0 * T_new))
        W_sat = _w_sat(T_new, p_atm)
        if (W_new > W_sat).any() and not any("saturation" in x for x in warnings):
            warnings.append(f"cabin air reaches saturation at t = {t + dt:g} s "
                            "(condensation on cold surfaces)")
        W_new = np.minimum(W_new, W_sat)
        C_new = np.linalg.solve(A_W, m_air / dt * C + sup_C + e * c0.co2_out_ppm
                                + co2_src * 1e6 * rho)
        T, Tm, W, C = T_new, Tm_new, W_new, C_new

        t1 = (step + 1) * dt
        record(step + 1, t1, occupancy_at(sc, t1), doors_open_at(sc, t1))
        if t1 >= next_frame - 1e-9:
            open_now = doors_open_at(sc, t1)
            frames.append(Frame(t1, T.reshape(grid.nx, 3, 3).copy(),
                                C.reshape(grid.nx, 3, 3).copy(), open_now,
                                occupancy_at(sc, t1),
                                tuple(door_Q) if open_now else tuple(0.0 for _ in g.doors)))
            next_frame += frame_every_s

    return TransientResult(
        geometry=g, scenario=sc, dx=grid.dx, t=t_arr, series=rec, frames=frames,
        stops=stops, energy_residual=bal_sum / max(gain_abs, 1.0),
        probe_cells=probes, warnings=warnings, model=m, mixing_G=m.G + G_b, rho=rho,
        door_cells=door_cells, dyn=dyn)
