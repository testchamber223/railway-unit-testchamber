"""Reference scenarios: what was run (scenario.yaml) and what was seen (observations.csv).

Each scenario lives in data/reference/<scenario_id>/ (manufactured twins in
data/reference/_manufactured/<scenario_id>/):

scenario.yaml (strict: unknown keys are refused)

    id, title
    kind        steady | door_event | pulldown
    status      manufactured | cfd | measured   (manufactured = synthetic, never real)
    source      {text, references}   -- required (non-empty) for cfd and measured
    coach       {type: <coach type>} | {design: <coach recipe .yaml>} |
                {bay: {type, x_centre, length}}
    unit        {card: <unit card id>, pack: <assumption pack>} |
                {prescribed: {supply_T, supply_RH | supply_W, airflow, fresh_airflow}}
    conditions  T_out, RH_out, solar, sunny_side, occupancy,
                setpoint (thermostat / held) and/or part_load (fixed capacity),
                optional k_value, equipment, q_sens_person, q_lat_person
    timetable   (door_event) {duration, dt, stops: [{t, dwell, side, occupancy_after}]}
    initial     (pulldown)   {T, RH, duration, dt}

Every number is a reference: "E-xxx" (evidence registry, its own unit) or
{user_defined: x, unit: u, note: basis}. Bare numbers, "param:" and "card:" are
refused. Units are converted explicitly (CONVERSIONS); a unit that does not
fit the quantity is refused. Occupancy may be a fraction of the design
passengers ("-", "%") or a passenger count ("passengers", divided by the
coach's design passengers).

observations.csv columns: quantity, where, t, value, unit, sigma (+ optional note)

    zone_mean  where = <layer> or <side>_<layer>   (floor | occupied | upper;
               left | aisle | right), unit degC: volume mean of those cells
    probe      where = "x,y,z" in metres (coach coordinates), unit degC
    metric     where = a METRICS name, in its unit
    series     where = a core.transient series key "<name> [<unit>]", t in s
               (door_event and pulldown only)

Every row needs sigma > 0 (one standard deviation of the observation).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from core import psychro
from core.airflow import Conditions
from core.coach_geometry import CoachGeometry, build_bay, build_coach, load_type
from core.procedures import Ref, UserValue
from core.transient import InitialState, Scenario, Stop
from evidence.registry import EvidenceError, Registry

ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = ROOT / "data" / "reference"
MANUFACTURED_DIR = REFERENCE_DIR / "_manufactured"
TRUTH_DIR = MANUFACTURED_DIR / "_truth"       # read only by tests

Kind = Literal["steady", "door_event", "pulldown"]
Status = Literal["manufactured", "cfd", "measured"]
SIDES = ("left", "aisle", "right")
LAYERS = ("floor", "occupied", "upper")
OBS_COLUMNS = ("quantity", "where", "t", "value", "unit", "sigma")
OPTIONAL_COLUMNS = ("note",)

# steady metrics (core.learn.predict computes them): name -> unit
METRICS = {
    "occupied_mean": "degC",        # mean of the occupied-layer cells
    "warmest_occupied": "degC",
    "coolest_occupied": "degC",
    "spread": "K",                  # occupied layer: warmest - coolest cell
    "head_ankle": "K",              # T(head, E-130) - T(ankle, E-128), mean over the cabin
    "supply_T": "degC",             # mean over the units
    "coil_kW": "kW",                # total over the units
    "part_load": "-",
}


class ScenarioError(ValueError):
    def __init__(self, where: str, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"reference scenario {where!r} is invalid:\n"
                         + "\n".join(f"  - {p}" for p in problems))


# --------------------------------------------------------------------------
# explicit unit conversions: quantity -> {unit: to SI / model unit}
# --------------------------------------------------------------------------

_id: Callable[[float], float] = lambda v: v          # noqa: E731
CONVERSIONS: dict[str, dict[str, Callable[[float], float]]] = {
    "temperature": {"degC": _id, "K": lambda v: v - 273.15},
    "fraction": {"-": _id, "%": lambda v: v / 100.0},
    "irradiance": {"W/m2": _id},
    "volume_flow": {"m3/s": _id, "m3/h": lambda v: v / 3600.0},
    "time": {"s": _id, "min": lambda v: v * 60.0, "h": lambda v: v * 3600.0},
    "power": {"W": _id, "kW": lambda v: v * 1000.0},
    "length": {"m": _id},
    "k_value": {"W/m2K": _id},
    "per_person": {"W/person": _id},
    "humidity_ratio": {"kg/kg": _id, "g/kg": lambda v: v / 1000.0},
}
# occupancy ("passengers") and supply airflow ("kg/s") need the coach / state:
OCCUPANCY_UNITS = ("-", "%", "passengers")
SUPPLY_FLOW_UNITS = ("m3/s", "m3/h", "kg/s")


# --------------------------------------------------------------------------
# schema
# --------------------------------------------------------------------------

class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    text: str = ""
    references: list[str] = []


class BaySpec(_Strict):
    type: str
    x_centre: Ref
    length: Ref


class CoachSpec(_Strict):
    type: str | None = None
    design: str | None = None          # coach recipe yaml, relative to the scenario folder
    bay: BaySpec | None = None

    @model_validator(mode="after")
    def _one(self):
        if sum(x is not None for x in (self.type, self.design, self.bay)) != 1:
            raise ValueError("coach: give exactly one of type, design, bay")
        return self


class PrescribedSpec(_Strict):
    supply_T: Ref
    supply_RH: Ref | None = None
    supply_W: Ref | None = None
    airflow: Ref                       # per unit: m3/s or m3/h at the supply state, or kg/s
    fresh_airflow: Ref                 # per unit, m3/s or m3/h at the outside state

    @model_validator(mode="after")
    def _one(self):
        if (self.supply_RH is None) == (self.supply_W is None):
            raise ValueError("prescribed: give exactly one of supply_RH, supply_W")
        return self


class UnitSpec(_Strict):
    card: str | None = None
    pack: str | None = None
    prescribed: PrescribedSpec | None = None

    @model_validator(mode="after")
    def _one(self):
        if (self.card is None) == (self.prescribed is None):
            raise ValueError("unit: give exactly one of card, prescribed")
        if self.pack is not None and self.card is None:
            raise ValueError("unit: pack only goes with a card")
        return self


class ConditionsSpec(_Strict):
    T_out: Ref
    RH_out: Ref
    solar: Ref
    sunny_side: Literal["left", "right"] = "left"
    occupancy: Ref
    setpoint: Ref | None = None
    part_load: Ref | None = None
    k_value: Ref | None = None
    equipment: Ref | None = None
    q_sens_person: Ref | None = None
    q_lat_person: Ref | None = None


class StopSpec(_Strict):
    t: Ref
    dwell: Ref
    side: Literal["left", "right", "both"]
    occupancy_after: Ref | None = None


class TimetableSpec(_Strict):
    duration: Ref
    dt: Ref | None = None
    stops: list[StopSpec]


class InitialSpec(_Strict):
    T: Ref
    RH: Ref
    duration: Ref
    dt: Ref | None = None


class ScenarioFile(_Strict):
    id: str
    title: str
    kind: Kind
    status: Status
    source: Source
    coach: CoachSpec
    unit: UnitSpec
    conditions: ConditionsSpec
    timetable: TimetableSpec | None = None
    initial: InitialSpec | None = None


# --------------------------------------------------------------------------
# the loaded scenario
# --------------------------------------------------------------------------

@dataclass
class LoadedScenario:
    """A checked reference scenario, ready for core.learn.predict."""

    spec: ScenarioFile
    folder: Path | None
    observations: pd.DataFrame
    geometry: CoachGeometry
    unit_kind: Literal["card", "prescribed"]
    unit_card: str | None
    unit_pack: str | None
    prescribed: dict[str, float] | None      # supply_T_C, supply_W, m_supply_kg_s, V_fresh
    conditions: Conditions
    setpoint: float | None
    part_load: float | None
    transient: Scenario | None
    inputs: dict[str, tuple[float, str]] = field(default_factory=dict)   # name -> (SI, source)
    evidence_used: list[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def kind(self) -> str:
        return self.spec.kind


class _Resolver:
    def __init__(self, reg: Registry, problems: list[str]) -> None:
        self.reg, self.problems = reg, problems
        self.used: set[str] = set()
        self.inputs: dict[str, tuple[float, str]] = {}

    def raw(self, ref, where: str) -> tuple[float, str, str] | None:
        """(value, unit, source text) of a reference, before conversion."""
        if isinstance(ref, UserValue):
            return ref.user_defined, ref.unit, f"user-defined ({ref.note})" if ref.note \
                else "user-defined"
        if ref.startswith(("param:", "card:")):
            self.problems.append(f"{where}: '{ref}' is not allowed in a scenario; write "
                                 "the value as {user_defined: x, unit: u, note: basis}")
            return None
        try:
            rec = self.reg.get(ref).record
        except KeyError:
            self.problems.append(f"{where}: unknown evidence ID {ref}")
            return None
        except EvidenceError as exc:
            self.problems.append(f"{where}: {exc}")
            return None
        if not isinstance(rec.value, float):
            self.problems.append(f"{where}: {ref} ({rec.name}) has no numeric value")
            return None
        self.used.add(ref)
        return rec.value, rec.unit, ref

    def get(self, ref, quantity: str, where: str) -> float | None:
        r = self.raw(ref, where)
        if r is None:
            return None
        v, unit, src = r
        conv = CONVERSIONS[quantity]
        if unit not in conv:
            self.problems.append(f"{where}: unit {unit!r} does not fit a {quantity} "
                                 f"(allowed: {', '.join(conv)})")
            return None
        si = conv[unit](v)
        self.inputs[where] = (si, src)
        return si


def _errors(exc: ValidationError) -> list[str]:
    out = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e["loc"])
        out.append(f"unknown key '{loc}'" if e["type"] == "extra_forbidden"
                   else f"{loc}: {e['msg']}")
    return out


def _geometry(spec: CoachSpec, folder: Path | None, res: _Resolver) -> CoachGeometry | None:
    try:
        if spec.type is not None:
            return build_coach(load_type(spec.type))
        if spec.design is not None:
            path = Path(spec.design)
            if not path.is_absolute() and folder is not None:
                path = folder / path
            return build_coach(load_type(path))
        b = spec.bay
        x = res.get(b.x_centre, "length", "coach.bay.x_centre")
        L = res.get(b.length, "length", "coach.bay.length")
        if x is None or L is None:
            return None
        return build_bay(load_type(b.type), x, L)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        res.problems.append(f"coach: {exc}")
        return None


def _occupancy(ref, g: CoachGeometry, res: _Resolver, where: str) -> float | None:
    r = res.raw(ref, where)
    if r is None:
        return None
    v, unit, src = r
    if unit not in OCCUPANCY_UNITS:
        res.problems.append(f"{where}: unit {unit!r} does not fit an occupancy "
                            f"(allowed: {', '.join(OCCUPANCY_UNITS)})")
        return None
    if unit == "passengers":
        if g.design_passengers <= 0:
            res.problems.append(f"{where}: the coach has no design passengers")
            return None
        frac = v / g.design_passengers          # passengers -> fraction of design passengers
    else:
        frac = CONVERSIONS["fraction"][unit](v)
    res.inputs[where] = (frac, src)
    return frac


def _supply_flow(ref, T: float, W: float, p: float, res: _Resolver, where: str) -> float | None:
    """Supply airflow -> dry-air mass flow [kg/s]; volume flows at the supply state."""
    r = res.raw(ref, where)
    if r is None:
        return None
    v, unit, src = r
    if unit not in SUPPLY_FLOW_UNITS:
        res.problems.append(f"{where}: unit {unit!r} does not fit a supply airflow "
                            f"(allowed: {', '.join(SUPPLY_FLOW_UNITS)})")
        return None
    m = v if unit == "kg/s" else CONVERSIONS["volume_flow"][unit](v) / psychro.specific_volume(
        T, W, p)
    res.inputs[where] = (m, src)
    return m


_PROBE = re.compile(r"^\s*(-?[\d.]+(?:e-?\d+)?)\s*,\s*(-?[\d.]+(?:e-?\d+)?)\s*,"
                    r"\s*(-?[\d.]+(?:e-?\d+)?)\s*$")
_SERIES = re.compile(r"^.+ \[(.+)\]$")


def zone_cells(where: str) -> tuple[tuple[int, ...], int] | None:
    """(columns, layer index) of a zone name, or None if it is not one."""
    parts = where.split("_")
    if len(parts) == 1 and parts[0] in LAYERS:
        return (0, 1, 2), LAYERS.index(parts[0])
    if len(parts) == 2 and parts[0] in SIDES and parts[1] in LAYERS:
        return (SIDES.index(parts[0]),), LAYERS.index(parts[1])
    return None


def probe_point(where: str) -> tuple[float, float, float] | None:
    m = _PROBE.match(where)
    return tuple(float(x) for x in m.groups()) if m else None


def check_observations(obs: pd.DataFrame, kind: str, duration_s: float | None,
                       g: CoachGeometry | None = None) -> list[str]:
    """Problems of an observations table (empty list = fine)."""
    problems = []
    cols = list(obs.columns)
    for c in OBS_COLUMNS:
        if c not in cols:
            problems.append(f"observations: missing column '{c}'")
    for c in cols:
        if c not in OBS_COLUMNS + OPTIONAL_COLUMNS:
            problems.append(f"observations: unknown column '{c}'")
    if problems:
        return problems
    if obs.empty:
        return ["observations: no rows"]
    for i, r in obs.iterrows():
        row = f"observations row {i + 2}"
        q, where, unit = str(r["quantity"]), str(r["where"]), str(r["unit"])
        t, v, s = r["t"], r["value"], r["sigma"]
        try:
            v, s = float(v), float(s)
        except (TypeError, ValueError):
            problems.append(f"{row}: value and sigma must be numbers")
            continue
        if not math.isfinite(v):
            problems.append(f"{row}: value is missing")
        if not (math.isfinite(s) and s > 0):
            problems.append(f"{row}: sigma is missing or not > 0 (every observation needs "
                            "its standard deviation)")
        t_given = t is not None and not (isinstance(t, float) and math.isnan(t)) \
            and str(t).strip() != ""
        if q == "series":
            if kind == "steady":
                problems.append(f"{row}: series observations need a door_event or pulldown")
            m = _SERIES.match(where)
            if not m:
                problems.append(f"{row}: series 'where' must be a key '<name> [<unit>]'")
            elif m.group(1) != unit:
                problems.append(f"{row}: unit {unit!r} does not match the series {where!r}")
            if not t_given:
                problems.append(f"{row}: series rows need t [s]")
            elif duration_s is not None and not 0 <= float(t) <= duration_s:
                problems.append(f"{row}: t = {t} s is outside 0 .. {duration_s:g} s")
            continue
        if t_given:
            problems.append(f"{row}: t is only for series rows")
        if kind != "steady":
            problems.append(f"{row}: {q} observations are for steady scenarios")
        if q == "zone_mean":
            if zone_cells(where) is None:
                problems.append(f"{row}: unknown zone {where!r} (<layer> or <side>_<layer>)")
            if unit != "degC":
                problems.append(f"{row}: zone_mean unit must be degC, got {unit!r}")
        elif q == "probe":
            pt = probe_point(where)
            if pt is None:
                problems.append(f"{row}: probe 'where' must be 'x,y,z' in metres")
            elif g is not None and not (0 <= pt[0] <= g.ext_length and 0 <= pt[2]
                                        <= g.int_height and abs(pt[1]) <= g.int_width / 2):
                problems.append(f"{row}: probe {where} is outside the cabin")
            if unit != "degC":
                problems.append(f"{row}: probe unit must be degC, got {unit!r}")
        elif q == "metric":
            if where not in METRICS:
                problems.append(f"{row}: unknown metric {where!r} (known: {', '.join(METRICS)})")
            elif unit != METRICS[where]:
                problems.append(f"{row}: metric {where} is in {METRICS[where]!r}, got {unit!r}")
        else:
            problems.append(f"{row}: unknown quantity {q!r} "
                            "(zone_mean, probe, metric, series)")
    return problems


def read_observations(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"quantity": str, "where": str, "unit": str},
                       keep_default_na=True)


def build(spec_data: dict, observations: pd.DataFrame, folder: Path | None = None,
          evidence: Registry | None = None) -> LoadedScenario:
    """Check a scenario (as a dict) and its observations; build the model inputs."""
    sid = str(spec_data.get("id", folder.name if folder else "<scenario>"))
    try:
        spec = ScenarioFile.model_validate(spec_data)
    except ValidationError as exc:
        raise ScenarioError(sid, _errors(exc)) from None
    problems: list[str] = []
    if spec.status in ("cfd", "measured") and not (spec.source.text.strip()
                                                    and spec.source.references):
        problems.append(f"status {spec.status!r} needs a source: text and at least one "
                        "reference")
    if spec.kind == "steady" and (spec.timetable or spec.initial):
        problems.append("a steady scenario has no timetable and no initial state")
    if spec.kind == "door_event" and (spec.timetable is None or spec.initial is not None):
        problems.append("a door_event needs a timetable (and no initial state)")
    if spec.kind == "pulldown" and (spec.initial is None or spec.timetable is not None):
        problems.append("a pulldown needs an initial state (and no timetable)")
    cs = spec.conditions
    if spec.kind == "steady" and (cs.setpoint is None) == (cs.part_load is None):
        problems.append("a steady scenario needs exactly one of setpoint, part_load")
    if spec.kind != "steady" and cs.setpoint is None:
        problems.append(f"a {spec.kind} needs a setpoint (thermostat)")
    if spec.unit.prescribed is not None and spec.kind == "steady" and cs.setpoint is not None:
        problems.append("a prescribed supply cannot hold a setpoint: give part_load")

    res = _Resolver(evidence if evidence is not None else Registry(), problems)
    g = _geometry(spec.coach, folder, res)
    T_out = res.get(cs.T_out, "temperature", "conditions.T_out")
    RH_out = res.get(cs.RH_out, "fraction", "conditions.RH_out")
    solar = res.get(cs.solar, "irradiance", "conditions.solar")
    occ = _occupancy(cs.occupancy, g, res, "conditions.occupancy") if g else None
    setpoint = (res.get(cs.setpoint, "temperature", "conditions.setpoint")
                if cs.setpoint is not None else None)
    part_load = (res.get(cs.part_load, "fraction", "conditions.part_load")
                 if cs.part_load is not None else None)
    extra = {}
    for key, attr, qty in (("k_value", "k_value", "k_value"),
                           ("equipment", "equipment_W", "power"),
                           ("q_sens_person", "q_sens_person", "per_person"),
                           ("q_lat_person", "q_lat_person", "per_person")):
        ref = getattr(cs, key)
        if ref is not None:
            extra[attr] = res.get(ref, qty, f"conditions.{key}")

    prescribed = None
    if spec.unit.prescribed is not None:
        ps = spec.unit.prescribed
        Ts = res.get(ps.supply_T, "temperature", "unit.prescribed.supply_T")
        p_atm = Conditions(T_out=0.0, RH_out=0.0, solar=0.0).p
        Ws = None
        if Ts is not None:
            if ps.supply_W is not None:
                Ws = res.get(ps.supply_W, "humidity_ratio", "unit.prescribed.supply_W")
            else:
                rh = res.get(ps.supply_RH, "fraction", "unit.prescribed.supply_RH")
                Ws = psychro.humidity_ratio(Ts, rh, p_atm) if rh is not None else None
        m = (_supply_flow(ps.airflow, Ts, Ws, p_atm, res, "unit.prescribed.airflow")
             if Ts is not None and Ws is not None else None)
        Vf = res.get(ps.fresh_airflow, "volume_flow", "unit.prescribed.fresh_airflow")
        prescribed = {"supply_T_C": Ts, "supply_W": Ws, "m_supply_kg_s": m, "V_fresh_m3_s": Vf}

    duration, dt, stops, initial = None, None, [], None
    if spec.timetable is not None:
        tt = spec.timetable
        duration = res.get(tt.duration, "time", "timetable.duration")
        dt = res.get(tt.dt, "time", "timetable.dt") if tt.dt is not None else None
        for k, s in enumerate(tt.stops):
            t0 = res.get(s.t, "time", f"timetable.stops[{k}].t")
            dw = res.get(s.dwell, "time", f"timetable.stops[{k}].dwell")
            oa = (_occupancy(s.occupancy_after, g, res, f"timetable.stops[{k}].occupancy_after")
                  if s.occupancy_after is not None and g else None)
            if t0 is not None and dw is not None:
                stops.append(Stop(t=t0, dwell=dw, side=s.side, occupancy_after=oa))
    if spec.initial is not None:
        ini = spec.initial
        duration = res.get(ini.duration, "time", "initial.duration")
        dt = res.get(ini.dt, "time", "initial.dt") if ini.dt is not None else None
        T0 = res.get(ini.T, "temperature", "initial.T")
        RH0 = res.get(ini.RH, "fraction", "initial.RH")
        if T0 is not None and RH0 is not None:
            initial = InitialState(T_C=T0, RH=RH0)

    obs_problems = check_observations(observations, spec.kind, duration, g)
    problems += obs_problems
    if problems or g is None:
        raise ScenarioError(sid, problems or ["coach could not be built"])

    cond = Conditions(T_out=T_out, RH_out=RH_out, solar=solar, sunny_side=cs.sunny_side,
                      occupancy=occ, **extra)
    transient = None
    if spec.kind != "steady":
        try:
            transient = Scenario(
                name=spec.id, description=spec.title, basis=spec.source.text,
                coach_type=spec.coach.type, duration_s=duration,
                **({"dt_s": dt} if dt is not None else {}),
                outside={"T_out": T_out, "RH_out": RH_out, "solar": solar,
                         "sunny_side": cs.sunny_side},
                setpoint=setpoint, initial_occupancy=occ, stops=stops, initial=initial)
        except ValidationError as exc:
            raise ScenarioError(sid, _errors(exc)) from None
    obs = observations.copy()
    obs["t"] = pd.to_numeric(obs["t"], errors="coerce")
    return LoadedScenario(
        spec=spec, folder=folder, observations=obs.reset_index(drop=True), geometry=g,
        unit_kind="card" if spec.unit.card else "prescribed", unit_card=spec.unit.card,
        unit_pack=spec.unit.pack, prescribed=prescribed, conditions=cond, setpoint=setpoint,
        part_load=part_load, transient=transient, inputs=dict(res.inputs),
        evidence_used=sorted(res.used))


def load(folder_or_id: Path | str, evidence: Registry | None = None) -> LoadedScenario:
    """Load data/reference/<id>/ (or _manufactured/<id>/, or a folder path)."""
    folder = Path(folder_or_id)
    if not (folder / "scenario.yaml").exists():
        for base in (REFERENCE_DIR, MANUFACTURED_DIR):
            if (base / str(folder_or_id) / "scenario.yaml").exists():
                folder = base / str(folder_or_id)
                break
        else:
            raise FileNotFoundError(f"no reference scenario {folder_or_id!r}")
    data = yaml.safe_load((folder / "scenario.yaml").read_text(encoding="utf-8")) or {}
    obs_path = folder / "observations.csv"
    if not obs_path.exists():
        raise ScenarioError(str(data.get("id", folder.name)), ["observations.csv is missing"])
    return build(data, read_observations(obs_path), folder, evidence)


def available(manufactured: bool = True, real: bool = True) -> list[Path]:
    """Scenario folders: real ones (data/reference/<id>) and/or the manufactured twins."""
    out = []
    if real:
        out += [p.parent for p in REFERENCE_DIR.glob("*/scenario.yaml")
                if not p.parent.name.startswith("_")]
    if manufactured:
        out += [p.parent for p in MANUFACTURED_DIR.glob("*/scenario.yaml")
                if not p.parent.name.startswith("_")]
    return sorted(out)


def save(spec_data: dict, observations: pd.DataFrame, folder: Path) -> Path:
    """Write scenario.yaml + observations.csv (after checking that they load)."""
    build(spec_data, observations, folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "scenario.yaml").write_text(
        yaml.safe_dump(spec_data, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8", newline="\n")
    observations.to_csv(folder / "observations.csv", index=False, lineterminator="\n")
    return folder


def uv(value: float, unit: str, note: str) -> dict[str, Any]:
    """A {user_defined, unit, note} reference (for scenario writers)."""
    return {"user_defined": float(value), "unit": unit, "note": note}


# --------------------------------------------------------------------------
# CFD case (ansys/cases/<case>) -> reference scenario
# --------------------------------------------------------------------------

@dataclass
class CfdScenario:
    spec: dict
    observations: pd.DataFrame
    flags: list[str]

    def load(self, evidence: Registry | None = None) -> LoadedScenario:
        return build(self.spec, self.observations, None, evidence)

    def save(self, folder: Path | None = None) -> Path:
        return save(self.spec, self.observations, folder or REFERENCE_DIR / self.spec["id"])


def _sigma(f: tuple[float, float, float], h: tuple[float, float, float],
           evidence: Registry | None) -> tuple[float, str]:
    """GCI band of the fine value; largest mesh difference (flagged) when it fails."""
    from validation.gci import gci
    largest = max(abs(f[0] - f[1]), abs(f[1] - f[2]), abs(f[0] - f[2]))
    try:
        r = gci(f[0], f[1], f[2], h[0], h[1], h[2], evidence=evidence)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        return largest, f"GCI failed ({exc}); sigma = largest mesh difference"
    if r.oscillatory or not math.isfinite(r.band):
        return largest, "oscillatory convergence; sigma = largest mesh difference"
    return r.band, ""


def from_cfd_case(case_id: str | Path, run: str, evidence: Registry | None = None,
                  width_tolerance_m: float = 0.05) -> CfdScenario:
    """A steady bay scenario from a DONE CFD case (Case 2 layout) and its results.

    * observations = the fine-mesh values; sigma = the GCI band from the three
      meshes (validation.gci); oscillatory convergence or a failing GCI uses the
      largest mesh difference instead and flags the row (note column);
    * the coach is the bay of model_cells.coach_type at model_cells.bay_centre;
      the supply is prescribed (supply_share x unit airflow at supply_T, dry air,
      no fresh air: everything leaves through the bay's return grille);
    * equipment and latent heat are zero (the CFD case has neither).
    """
    from core.cfd_import import load_case

    case = load_case(case_id, evidence)
    cf = case.file
    if cf.status != "done":
        raise ScenarioError(cf.case_id, [f"case status is {cf.status!r}: only 'done' cases "
                                         "(with results for every mesh) give observations"])
    if run not in case.resolved:
        raise ScenarioError(cf.case_id, [f"unknown run {run!r}"])
    mc = cf.model_cells
    problems = []
    if mc is None or mc.coach_type is None or mc.bay_centre is None:
        problems.append("the case needs model_cells with coach_type and bay_centre")
    if len(cf.meshes) != 3:
        problems.append("the GCI needs exactly three meshes")
    if problems:
        raise ScenarioError(cf.case_id, problems)
    v = case.resolved[run]
    need = ("geometry.bay_length", "bc.unit_supply_airflow", "bc.supply_share",
            "bc.supply_temperature", "bc.outside_temperature", "bc.envelope_k",
            "bc.solar_intensity", "bc.passenger_sensible", "bc.occupancy")
    missing = [k for k in need if v.get(k) is None]
    if missing:
        raise ScenarioError(cf.case_id, [f"case value {k} is missing" for k in missing])

    flags: list[str] = []
    bay = build_bay(load_type(mc.coach_type), v["model_cells.bay_centre"],
                    v["geometry.bay_length"])
    for dim, gv in (("width", bay.int_width), ("height", bay.int_height)):
        cv = v.get(f"geometry.{dim}")
        if cv is not None and abs(cv - gv) > width_tolerance_m:
            flags.append(f"case interior {dim} {cv:g} m differs from {mc.coach_type} "
                         f"{gv:g} m by more than {width_tolerance_m:g} m")

    meshes = sorted(cf.meshes, key=lambda m: m.h)              # fine, medium, coarse
    tables = [case.read_results(run, m.name) for m in meshes]
    h = tuple(m.h for m in meshes)

    def rows_of(df: pd.DataFrame) -> dict[tuple[str, str], tuple[float, str]]:
        out = {}
        for _, r in df.iterrows():
            zone = r.get("zone")
            if isinstance(zone, str) and zone.strip():
                out[("zone_mean", zone.strip())] = (float(r["T_C"]), "")
            else:
                where = f"{float(r['x_m']):g},{float(r['y_m']):g},{float(r['z_m']):g}"
                out[("probe", str(r["point"]).strip())] = (float(r["T_C"]), where)
        return out

    per_mesh = [rows_of(t) for t in tables]
    rows = []
    for key, (f1, where) in per_mesh[0].items():
        if not all(key in pm for pm in per_mesh[1:]):
            raise ScenarioError(cf.case_id, [f"{key[0]} {key[1]!r} is not in every mesh"])
        f = (f1, per_mesh[1][key][0], per_mesh[2][key][0])
        s, flag = _sigma(f, h, evidence)
        if not s > 0:
            raise ScenarioError(cf.case_id, [f"{key[1]}: the three meshes give identical "
                                             "values; no uncertainty can be estimated"])
        note = f"{key[1]}: {flag}" if flag else ""
        if flag:
            flags.append(note)
        rows.append({"quantity": key[0], "where": key[1] if key[0] == "zone_mean" else where,
                     "t": np.nan, "value": f1, "unit": "degC", "sigma": s, "note": note})
    obs = pd.DataFrame(rows, columns=list(OBS_COLUMNS) + ["note"])

    src = f"CFD case {cf.case_id} ({cf.fluent_version}), run {run}"
    spec = {
        "id": f"{cf.case_id}_{run}",
        "title": f"{cf.description} -- run {run}, mesh {meshes[0].name}",
        "kind": "steady",
        "status": "cfd",
        "source": {"text": f"{src}; fine-mesh values, sigma = GCI band (validation.gci). "
                           + " ".join(flags),
                   "references": [f"ansys/cases/{cf.case_id}/case.yaml",
                                  *case.evidence_used, "E-116"]},
        "coach": {"bay": {"type": mc.coach_type,
                          "x_centre": uv(v["model_cells.bay_centre"], "m",
                                         f"{src}: model_cells.bay_centre"),
                          "length": uv(v["geometry.bay_length"], "m",
                                       f"{src}: geometry.bay_length")}},
        "unit": {"prescribed": {
            "supply_T": uv(v["bc.supply_temperature"], "degC", f"{src}: supply_temperature"),
            "supply_W": uv(0.0, "kg/kg", "CFD air is dry (incompressible ideal gas, no "
                                         "humidity); humidity only enters through cp"),
            "airflow": uv(v["bc.unit_supply_airflow"] * v["bc.supply_share"], "m3/s",
                          f"{src}: unit_supply_airflow x supply_share"),
            "fresh_airflow": uv(0.0, "m3/s", f"{src}: all supply leaves through the "
                                             "return grille (pressure outlet), no fresh air")}},
        "conditions": {
            "T_out": uv(v["bc.outside_temperature"], "degC", f"{src}: outside_temperature"),
            "RH_out": uv(0.0, "-", "CFD air is dry"),
            "solar": uv(v["bc.solar_intensity"], "W/m2", f"{src}: solar_intensity"),
            "sunny_side": mc.sunny_side,
            "occupancy": uv(v["bc.occupancy"], "passengers", f"{src}: passengers in the bay"),
            "part_load": uv(1.0, "-", "prescribed supply: part load is not used"),
            "k_value": uv(v["bc.envelope_k"], "W/m2K", f"{src}: envelope_k"),
            "equipment": uv(0.0, "W", f"{src}: no equipment heat source in the case"),
            "q_sens_person": uv(v["bc.passenger_sensible"], "W/person",
                                f"{src}: passenger_sensible"),
            "q_lat_person": uv(0.0, "W/person", f"{src}: no latent source in the case"),
        },
    }
    out = CfdScenario(spec, obs, flags)
    out.load(evidence)                       # refuses anything inconsistent now
    return out
