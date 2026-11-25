"""Model predictions aligned row by row with a scenario's observations.

    steady      core.airflow.solve_setpoint (setpoint) or solve (part_load);
                zone means from the cell field (cells of equal volume within a
                layer, so the plain mean is the volume mean), probes by the cell
                field reading rule (core.cellfield.sample), metrics (METRICS)
    door_event  core.transient.simulate (thermostat from the unit card, or a fixed
    pulldown    part load), series interpolated linearly to the observation
                times; frame_every_s = duration (no animation frames are kept).
                A pulldown starts from the scenario's uniform initial state and
                refreshes the buoyant overturning every step.

predict_many() evaluates several scenarios in parallel worker processes
(ProcessPoolExecutor, module-level worker, Windows-safe). One BLAS thread per
worker: the variables are set before the workers start (see ui/app.py).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from core import cellfield
from core.airflow import AirflowResult, AirModelParams, solve, solve_setpoint
from core.assumptions import apply_pack, load_pack
from core.control import ControlParams
from core.learn.scenarios import METRICS, LoadedScenario, load, probe_point, zone_cells
from core.learn.supply import PrescribedSupplyUnit
from core.transient import DynParams, TransientResult, simulate
from core.unit import DXUnit, load_unit_card
from evidence import registry as _evidence

BLAS_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@lru_cache(maxsize=16)
def _card_unit(card_id: str, pack: str | None):
    card = load_unit_card(card_id)
    reg = apply_pack(load_pack(pack)) if pack else None
    return DXUnit.from_card(card, reg), card


def units_of(sc: LoadedScenario) -> dict:
    """One unit model per roof unit of the scenario's coach."""
    g = sc.geometry
    if sc.unit_kind == "card":
        u, _ = _card_unit(sc.unit_card, sc.unit_pack)
        return {x.name: u for x in g.units}
    p = sc.prescribed
    return {x.name: PrescribedSupplyUnit(x.name, p["supply_T_C"], p["supply_W"],
                                         p["m_supply_kg_s"], p["V_fresh_m3_s"],
                                         sc.conditions.p) for x in g.units}


def controls_of(sc: LoadedScenario) -> dict[str, ControlParams] | None:
    """Thermostat from the unit card unless the scenario fixes the part load."""
    if sc.part_load is not None:
        return None
    if sc.unit_kind != "card":
        raise ValueError(f"{sc.id}: a prescribed supply needs a fixed part_load")
    _, card = _card_unit(sc.unit_card, sc.unit_pack)
    return {x.name: ControlParams.from_card(card) for x in sc.geometry.units}


def run_steady(sc: LoadedScenario, air: AirModelParams | None = None) -> AirflowResult:
    g, units = sc.geometry, units_of(sc)
    if sc.setpoint is not None:
        return solve_setpoint(g, units, sc.conditions, sc.setpoint, air)
    return solve(g, units, sc.conditions, sc.part_load, air)


def run_transient(sc: LoadedScenario, air: AirModelParams | None = None,
                  dyn: DynParams | None = None) -> TransientResult:
    ctrl = controls_of(sc)
    return simulate(sc.geometry, units_of(sc), sc.transient, controls=ctrl,
                    part_load=None if ctrl else sc.part_load,
                    params=air, dyn=dyn, frame_every_s=sc.transient.duration_s,
                    refresh_buoyancy=sc.transient.initial is not None)


def steady_metrics(r: AirflowResult) -> dict[str, float]:
    """The METRICS of a steady result."""
    g = r.geometry
    occ = r.T[:, :, 1]
    nx = r.T.shape[0]
    xc, yc, _ = cellfield.centres(g, nx)
    head = _evidence.number("E-130", "m")        # seated head height (ISO 7726)
    ankle = _evidence.number("E-128", "m")       # ankle height (ISO 7726)
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    T_head = cellfield.sample(g, r.T, np.column_stack([pts, np.full(len(pts), head)]))
    T_ankle = cellfield.sample(g, r.T, np.column_stack([pts, np.full(len(pts), ankle)]))
    out = {
        "occupied_mean": float(occ.mean()),
        "warmest_occupied": float(occ.max()),
        "coolest_occupied": float(occ.min()),
        "spread": float(occ.max() - occ.min()),
        "head_ankle": float(np.mean(T_head - T_ankle)),
        "supply_T": float(np.mean([u.supply_T for u in r.units])),
        "coil_kW": sum(u.coil_total_W for u in r.units) / 1e3,
        "part_load": float(np.mean([u.part_load for u in r.units])),
    }
    assert set(out) == set(METRICS)
    return out


def predict(sc: LoadedScenario, air: AirModelParams | None = None,
            dyn: DynParams | None = None) -> np.ndarray:
    """One prediction per observation row, in the same order."""
    obs = sc.observations
    out = np.empty(len(obs))
    if sc.kind == "steady":
        r = run_steady(sc, air)
        metrics = None
        for n, row in enumerate(obs.itertuples(index=False)):
            if row.quantity == "zone_mean":
                cols, layer = zone_cells(row.where)
                out[n] = float(r.T[:, list(cols), layer].mean())
            elif row.quantity == "probe":
                out[n] = float(cellfield.sample(sc.geometry, r.T,
                                                np.array([probe_point(row.where)]))[0])
            else:
                metrics = metrics or steady_metrics(r)
                out[n] = metrics[row.where]
        return out
    res = run_transient(sc, air, dyn)
    for n, row in enumerate(obs.itertuples(index=False)):
        if row.where not in res.series:
            raise KeyError(f"{sc.id}: the model has no series {row.where!r} "
                           f"(it has {sorted(res.series)})")
        out[n] = float(np.interp(row.t, res.t, res.series[row.where]))
    return out


# --------------------------------------------------------------------------
# parallel evaluation
# --------------------------------------------------------------------------

def _predict_job(job: tuple) -> np.ndarray:
    """Worker: (scenario or folder, air, dyn) -> predictions (module level for spawn)."""
    sc, air, dyn = job
    if not isinstance(sc, LoadedScenario):
        sc = load(sc)
    return predict(sc, air, dyn)


def predict_many(scenarios: list, air: AirModelParams | None = None,
                 dyn: DynParams | None = None, workers: int | None = None
                 ) -> list[np.ndarray]:
    """predict() for each scenario (LoadedScenario or folder), in parallel.

    workers=1 runs in this process. Otherwise worker processes are started with
    one BLAS thread each (the variables are inherited by the workers; this
    process's own numpy is not affected)."""
    jobs = [(s, air, dyn) for s in scenarios]
    if workers == 1 or len(jobs) <= 1:
        return [_predict_job(j) for j in jobs]
    for var in BLAS_VARS:
        os.environ.setdefault(var, "1")
    n = workers or min(len(jobs), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=n) as pool:
        return list(pool.map(_predict_job, jobs))
