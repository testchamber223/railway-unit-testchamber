"""Runs of the models for the screens, kept so nothing is solved twice.

No physics here: every function calls core.* and keeps the answer. The
screens ask this module instead of calling core.* themselves, so

* the same set-up is never solved twice in a session or across sessions
  (Air distribution and Sensors share their steady states; Doors & stops and
  the 3D view share their time runs);
* the default set-up of each screen is solved in a background thread when the
  app starts (``warm_up``), so the first visit to a screen does not wait.

Results are shared objects: the screens only read them, never change them.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Callable

from core.airflow import AirflowResult, Conditions, solve, solve_setpoint
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import CoachGeometry, build_coach, load_type
from core.control import ControlParams
from core.transient import Scenario, TransientResult, load_scenario, simulate
from core.unit import DXUnit, load_unit_card

# the set-up each screen opens with (warm_up solves exactly these)
DEFAULT_COACH = "metro_car"
DEFAULT_UNIT = "demo_roof_unit"
DEFAULT_STEADY = {"T_out": 40.0, "RH": 0.40, "solar": 800, "side": "left", "occ": 1.0,
                  "hold": True, "sp": 26.0}
DEFAULT_SCENARIO = "metro_peak_hour"
PACK = "demo_pack"           # fills the unit card fields that are still empty


class _Memo:
    """Small thread-safe LRU store; one computation per key at a time."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()
        self._busy: dict[Any, threading.Lock] = {}

    def has(self, key) -> bool:
        with self._lock:
            return key in self._data

    def get(self, key, compute: Callable[[], Any]):
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            busy = self._busy.setdefault(key, threading.Lock())
        with busy:                                   # a second caller waits here
            with self._lock:
                if key in self._data:
                    self._data.move_to_end(key)
                    return self._data[key]
            value = compute()                        # an error propagates, nothing kept
            with self._lock:
                self._data[key] = value
                while len(self._data) > self.size:
                    self._data.popitem(last=False)
                self._busy.pop(key, None)
            return value


_units, _coaches = _Memo(16), _Memo(32)
_steady, _transient, _pages = _Memo(48), _Memo(8), _Memo(6)


# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------
def unit(card_id: str) -> tuple[DXUnit, Any]:
    """(DX unit model, unit card) for a unit card id; empty fields from the pack."""
    def make():
        card = load_unit_card(card_id)
        return DXUnit.from_card(card, apply_pack(load_pack(PACK))), card
    return _units.get(card_id, make)


def coach(type_id: str) -> CoachGeometry:
    return _coaches.get(type_id, lambda: build_coach(load_type(type_id)))


def coach_name(type_id: str) -> str:
    return coach(type_id).name


def _env_key(env: dict | None) -> tuple:
    return tuple(sorted((env or {}).items()))


# --------------------------------------------------------------------------
# steady state (core.airflow)
# --------------------------------------------------------------------------
def steady_key(coach_key: str, unit_id: str, T_out: float, RH: float, solar: float,
               side: str, occ: float, hold: bool, sp: float, env: dict | None = None) -> tuple:
    return ("steady", coach_key, unit_id, float(T_out), float(RH), float(solar), side,
            float(occ), bool(hold), float(sp) if hold else None, _env_key(env))


def steady(coach_key: str, g: CoachGeometry, unit_id: str, T_out: float, RH: float,
           solar: float, side: str, occ: float, hold: bool, sp: float,
           env: dict | None = None) -> AirflowResult:
    """Steady air distribution: hold the setpoint (hold=True) or run at full load."""
    def run():
        u, _ = unit(unit_id)
        units = {x.name: u for x in g.units}
        c = Conditions(T_out=float(T_out), RH_out=float(RH), solar=float(solar),
                       sunny_side=side, occupancy=float(occ), **(env or {}))
        return solve_setpoint(g, units, c, float(sp)) if hold else solve(g, units, c, 1.0)
    return _steady.get(steady_key(coach_key, unit_id, T_out, RH, solar, side, occ, hold, sp,
                                  env), run)


def has_steady(*args, **kw) -> bool:
    return _steady.has(steady_key(*args, **kw))


# --------------------------------------------------------------------------
# time runs (core.transient)
# --------------------------------------------------------------------------
def transient_key(coach_key: str, unit_id: str, sc: Scenario, thermostat: bool,
                  env: dict | None = None) -> tuple:
    return ("transient", coach_key, unit_id, repr(sc.model_dump()), bool(thermostat),
            _env_key(env))


def transient(coach_key: str, g: CoachGeometry, unit_id: str, sc: Scenario,
              thermostat: bool = True, env: dict | None = None) -> TransientResult:
    """A scenario run with the unit's thermostat (or at full load)."""
    def run():
        u, card = unit(unit_id)
        controls = ({x.name: ControlParams.from_card(card) for x in g.units}
                    if thermostat else None)
        return simulate(g, {x.name: u for x in g.units}, sc, controls=controls,
                        part_load=None if controls else 1.0, envelope=env or {})
    return _transient.get(transient_key(coach_key, unit_id, sc, thermostat, env), run)


def has_transient(*args, **kw) -> bool:
    return _transient.has(transient_key(*args, **kw))


# --------------------------------------------------------------------------
# scenario from the screen's inputs (the same arithmetic everywhere, so the
# same inputs always give the same scenario and hit the same stored run)
# --------------------------------------------------------------------------
STOP_COLS = ["doors open at [min]", "open for [s]", "side", "passengers after [%]"]


def default_stop_rows(base: Scenario) -> list[dict]:
    """The scenario's stops as editable table rows."""
    return [{"doors open at [min]": round(s.t / 60, 2), "open for [s]": s.dwell, "side": s.side,
             "passengers after [%]": None if s.occupancy_after is None
             else round(s.occupancy_after * 100)} for s in base.all_stops()]


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and v != v)


def stops_from_rows(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if any(_missing(r.get(c)) for c in STOP_COLS[:3]):
            continue
        occ = r.get("passengers after [%]")
        out.append({"t": float(r["doors open at [min]"]) * 60, "dwell": float(r["open for [s]"]),
                    "side": r["side"],
                    "occupancy_after": None if _missing(occ) else float(occ) / 100})
    return out


def scenario_from(base: Scenario, T_out: float, RH_pct: float, solar: float, sp: float,
                  dur_min: float, occ0_pct: float, rows: list[dict]) -> Scenario:
    return Scenario.model_validate({
        **base.model_dump(exclude={"stops", "pattern", "outside", "setpoint", "duration_s",
                                   "initial_occupancy"}),
        "outside": {**base.outside.model_dump(), "T_out": float(T_out), "RH_out": RH_pct / 100,
                    "solar": float(solar)},
        "setpoint": float(sp), "duration_s": dur_min * 60, "initial_occupancy": occ0_pct / 100,
        "stops": stops_from_rows(rows)})


def scenario_defaults(base: Scenario) -> dict:
    """The screen's default inputs for a scenario (what its widgets start at)."""
    return {"T_out": base.outside.T_out, "RH_pct": round(base.outside.RH_out * 100),
            "solar": int(base.outside.solar), "sp": base.setpoint,
            "dur_min": base.duration_s / 60, "occ0_pct": round(base.initial_occupancy * 100)}


def default_run(base: Scenario) -> Scenario:
    return scenario_from(base, rows=default_stop_rows(base), **scenario_defaults(base))


def page(key, build: Callable[[], str]) -> str:
    """A finished HTML page (3D view) kept by key, so it is built once."""
    return _pages.get(key, build)


# --------------------------------------------------------------------------
# background warm-up of the default set-ups
# --------------------------------------------------------------------------
_started = False
_start_lock = threading.Lock()


def default_scenario() -> Scenario:
    return load_scenario(DEFAULT_SCENARIO)


def warm_up() -> None:
    """Start solving the screens' default set-ups in the background (once)."""
    global _started
    with _start_lock:
        if _started:
            return
        _started = True
    threading.Thread(target=_warm, name="hvac-warm-up", daemon=True).start()


def _warm() -> None:
    time.sleep(3.0)            # let the first screen finish drawing
    try:
        g = coach(DEFAULT_COACH)
        d = DEFAULT_STEADY
        steady(f"type:{DEFAULT_COACH}", g, DEFAULT_UNIT, d["T_out"], d["RH"], d["solar"],
               d["side"], d["occ"], d["hold"], d["sp"])
        base = default_scenario()
        tg = coach(base.coach_type or DEFAULT_COACH)
        transient(f"type:{tg.type_id}", tg, DEFAULT_UNIT, default_run(base), True)
    except Exception:          # the screen computes it again and reports the problem
        pass
