"""Tunable values of the cell model, their priors and transforms.

The values are READ from the dataclasses (core.airflow.AirModelParams,
core.transient.DynParams) and never copied: the typical value of every
parameter is the dataclass default. Prior ranges come from
data/calibration/priors.yaml (user-defined, labelled assumptions).

Parameters (one coordinate each):

    air  c_vertical, c_floor, c_lateral, u_background, c_buoyancy        log
    air  jet_reach[<duct>].upper             s1 = upper share            logit
    air  jet_reach[<duct>].occupied_of_rest  s2 = occupied / (1 - upper) logit
         (stick-breaking: upper = s1, occupied = (1-s1) s2, floor = (1-s1)(1-s2))
    air  duct_nonuniformity[<duct>]                                      logit
    dyn  capacity_per_m_J_K                                              log
    dyn  h_interior_x_area_factor  ONE product h_interior * interior_area_factor;
         the split is kept: interior_area_factor stays at its base value  log
    dyn  door_cd                                                         logit
    dyn  door_spread_m, supply_lag_s                                     log

log for positive values, logit for fractions in (0, 1). A vector ``theta``
holds the transformed values of the ACTIVE parameters (a list of names; all by
default) in table order.

from_vector() changes only what the vector changes: a coordinate equal to the
transformed base value leaves the base value untouched (bit for bit), so the
typical vector reproduces today's defaults exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from core.airflow import AirModelParams
from core.coach_geometry import DuctType
from core.procedures import UserValue
from core.transient import DynParams

PRIORS_PATH = Path(__file__).resolve().parents[2] / "data" / "calibration" / "priors.yaml"
DUCTS: tuple[str, ...] = get_args(DuctType)
OBS_KINDS = ("zone_mean", "probe", "metric", "series")


@dataclass(frozen=True)
class Param:
    name: str
    model: Literal["air", "dyn"]
    field: str
    unit: str
    transform: Literal["log", "logit"]
    prior_key: str
    duct: str | None = None
    part: str | None = None          # jet_reach: "upper" | "occupied_of_rest"


def _table() -> tuple[Param, ...]:
    out = [Param(f, "air", f, u, "log", f)
           for f, u in (("c_vertical", "-"), ("c_floor", "-"), ("c_lateral", "-"),
                        ("u_background", "m/s"), ("c_buoyancy", "-"))]
    for d in DUCTS:
        out.append(Param(f"jet_reach[{d}].upper", "air", "jet_reach", "-", "logit",
                         "jet_reach.upper", d, "upper"))
        out.append(Param(f"jet_reach[{d}].occupied_of_rest", "air", "jet_reach", "-", "logit",
                         "jet_reach.occupied_of_rest", d, "occupied_of_rest"))
    for d in DUCTS:
        out.append(Param(f"duct_nonuniformity[{d}]", "air", "duct_nonuniformity", "-", "logit",
                         "duct_nonuniformity", d))
    out += [Param("capacity_per_m_J_K", "dyn", "capacity_per_m_J_K", "J/(K.m)", "log",
                  "capacity_per_m_J_K"),
            Param("h_interior_x_area_factor", "dyn", "h_interior", "W/(m2.K)", "log",
                  "h_interior_x_area_factor"),
            Param("door_cd", "dyn", "door_cd", "-", "logit", "door_cd"),
            Param("door_spread_m", "dyn", "door_spread_m", "m", "log", "door_spread_m"),
            Param("supply_lag_s", "dyn", "supply_lag_s", "s", "log", "supply_lag_s")]
    return tuple(out)


PARAMS: tuple[Param, ...] = _table()
BY_NAME = {p.name: p for p in PARAMS}
NAMES: tuple[str, ...] = tuple(p.name for p in PARAMS)


def _active(active) -> list[Param]:
    if active is None:
        return list(PARAMS)
    unknown = [a for a in active if a not in BY_NAME]
    if unknown:
        raise KeyError(f"unknown parameter(s) {unknown}; known: {list(NAMES)}")
    if len(set(active)) != len(active):
        raise ValueError("active parameters must be unique")
    return [BY_NAME[a] for a in active]


# --------------------------------------------------------------------------
# transforms
# --------------------------------------------------------------------------

def forward(p: Param, x: float) -> float:
    """Natural value -> unbounded coordinate."""
    if p.transform == "log":
        if not x > 0:
            raise ValueError(f"{p.name} = {x} must be > 0 (log transform)")
        return math.log(x)
    if not 0 < x < 1:
        raise ValueError(f"{p.name} = {x} must be in (0, 1) (logit transform)")
    return math.log(x / (1 - x))


def inverse(p: Param, t: float) -> float:
    """Unbounded coordinate -> natural value."""
    if p.transform == "log":
        return math.exp(t)
    return 1.0 / (1.0 + math.exp(-t))


def natural(p: Param, air: AirModelParams, dyn: DynParams) -> float:
    """The natural value of one parameter, read from the dataclasses."""
    if p.model == "dyn":
        if p.name == "h_interior_x_area_factor":
            return dyn.h_interior * dyn.interior_area_factor
        return float(getattr(dyn, p.field))
    if p.field == "jet_reach":
        up, occ, _floor = air.jet_reach[p.duct]
        return up if p.part == "upper" else occ / (1.0 - up)
    if p.field == "duct_nonuniformity":
        return float(air.duct_nonuniformity[p.duct])
    return float(getattr(air, p.field))


def to_vector(air: AirModelParams, dyn: DynParams, active=None) -> np.ndarray:
    return np.array([forward(p, natural(p, air, dyn)) for p in _active(active)])


def from_vector(theta, active=None, air: AirModelParams | None = None,
                dyn: DynParams | None = None) -> tuple[AirModelParams, DynParams]:
    """(AirModelParams, DynParams) with the active parameters set from theta.

    Built with dataclasses.replace and new dicts; ``air`` / ``dyn`` are the base
    (defaults when not given) for everything not active."""
    air = air if air is not None else AirModelParams()
    dyn = dyn if dyn is not None else DynParams()
    ps = _active(active)
    theta = np.asarray(theta, float).reshape(-1)
    if len(theta) != len(ps):
        raise ValueError(f"theta has {len(theta)} values for {len(ps)} active parameters")
    new: dict[str, float] = {}
    for p, t in zip(ps, theta):
        if not math.isfinite(t):
            raise ValueError(f"{p.name}: coordinate {t} is not finite")
        if float(t) != forward(p, natural(p, air, dyn)):     # unchanged -> keep base exactly
            new[p.name] = inverse(p, float(t))

    air_kw: dict = {}
    reach = dict(air.jet_reach)
    nonu = dict(air.duct_nonuniformity)
    for d in DUCTS:
        ku, ko = f"jet_reach[{d}].upper", f"jet_reach[{d}].occupied_of_rest"
        if ku in new or ko in new:
            s1 = new.get(ku, natural(BY_NAME[ku], air, dyn))
            s2 = new.get(ko, natural(BY_NAME[ko], air, dyn))
            reach[d] = (s1, (1.0 - s1) * s2, (1.0 - s1) * (1.0 - s2))
        kn = f"duct_nonuniformity[{d}]"
        if kn in new:
            nonu[d] = new[kn]
    for p in PARAMS:
        if p.model == "air" and p.field not in ("jet_reach", "duct_nonuniformity") \
                and p.name in new:
            air_kw[p.field] = new[p.name]
    air = replace(air, jet_reach=reach, duct_nonuniformity=nonu, **air_kw)

    dyn_kw: dict = {}
    for p in PARAMS:
        if p.model == "dyn" and p.name in new:
            if p.name == "h_interior_x_area_factor":
                dyn_kw["h_interior"] = new[p.name] / dyn.interior_area_factor
            else:
                dyn_kw[p.field] = new[p.name]
    dyn = replace(dyn, **dyn_kw)
    return air, dyn


# --------------------------------------------------------------------------
# priors (data/calibration/priors.yaml)
# --------------------------------------------------------------------------

class PriorError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Range(_Strict):
    low: UserValue
    high: UserValue


class _PriorsFile(_Strict):
    ranges: dict[str, _Range]
    model_error: dict[str, UserValue]


@dataclass(frozen=True)
class Priors:
    ranges: dict[str, tuple[float, float]]       # prior_key -> (low, high), natural units
    model_error: dict[str, float]                # observation kind -> sigma [K]
    notes: dict[str, str]

    def range_of(self, name: str) -> tuple[float, float]:
        return self.ranges[BY_NAME[name].prior_key]


def load_priors(path: Path | str | None = None) -> Priors:
    """Read and check the priors file (units, ranges, typical value inside)."""
    path = Path(path) if path is not None else PRIORS_PATH
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    try:
        pf = _PriorsFile.model_validate(data)
    except ValidationError as exc:
        raise PriorError(f"{path}: " + "; ".join(
            f"{'.'.join(str(x) for x in e['loc'])}: {e['msg']}" for e in exc.errors())) from None
    problems = []
    keys = {p.prior_key: p for p in PARAMS}
    for k in sorted(set(keys) - set(pf.ranges)):
        problems.append(f"ranges: missing '{k}'")
    for k in sorted(set(pf.ranges) - set(keys)):
        problems.append(f"ranges: unknown '{k}'")
    ranges, notes = {}, {}
    air, dyn = AirModelParams(), DynParams()
    for k, r in pf.ranges.items():
        if k not in keys:
            continue
        p = keys[k]
        for end in (r.low, r.high):
            if end.unit != p.unit:
                problems.append(f"ranges.{k}: unit {end.unit!r}, expected {p.unit!r}")
        lo, hi = r.low.user_defined, r.high.user_defined
        if not lo < hi:
            problems.append(f"ranges.{k}: low {lo} must be < high {hi}")
        if p.transform == "log" and not lo > 0:
            problems.append(f"ranges.{k}: low must be > 0 (log transform)")
        if p.transform == "logit" and not (0 < lo and hi < 1):
            problems.append(f"ranges.{k}: must lie inside (0, 1) (logit transform)")
        for q in PARAMS:
            if q.prior_key == k:
                x = natural(q, air, dyn)
                if not lo <= x <= hi:
                    problems.append(f"ranges.{k}: typical {q.name} = {x:g} is outside "
                                    f"{lo:g} .. {hi:g}")
        ranges[k] = (lo, hi)
        notes[k] = f"low: {r.low.note}; high: {r.high.note}"
    for k in sorted(set(OBS_KINDS) - set(pf.model_error)):
        problems.append(f"model_error: missing '{k}'")
    for k, v in pf.model_error.items():
        if k not in OBS_KINDS:
            problems.append(f"model_error: unknown observation kind '{k}'")
        elif v.unit != "K" or not v.user_defined > 0:
            problems.append(f"model_error.{k}: must be > 0 K")
    if problems:
        raise PriorError(f"{path}:\n" + "\n".join(f"  - {p}" for p in problems))
    return Priors(ranges, {k: v.user_defined for k, v in pf.model_error.items()}, notes)


def typical(active=None) -> np.ndarray:
    """Transformed typical values (the dataclass defaults)."""
    return to_vector(AirModelParams(), DynParams(), active)


def bounds(active=None, priors: Priors | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(low, high) of the transformed coordinates: the prior ranges, transformed."""
    priors = priors or load_priors()
    ps = _active(active)
    lo = np.array([forward(p, priors.ranges[p.prior_key][0]) for p in ps])
    hi = np.array([forward(p, priors.ranges[p.prior_key][1]) for p in ps])
    return lo, hi


def parameter_table(priors: Priors | None = None) -> pd.DataFrame:
    """name, model, typical value, prior range, unit and transform of every parameter."""
    priors = priors or load_priors()
    air, dyn = AirModelParams(), DynParams()
    rows = []
    for p in PARAMS:
        lo, hi = priors.ranges[p.prior_key]
        rows.append({"name": p.name, "model": p.model, "typical": natural(p, air, dyn),
                     "low": lo, "high": hi, "unit": p.unit, "transform": p.transform,
                     "prior basis": priors.notes[p.prior_key]})
    return pd.DataFrame(rows)
