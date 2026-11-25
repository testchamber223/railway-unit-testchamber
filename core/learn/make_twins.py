"""Manufactured twins: synthetic reference data with a KNOWN answer.

    python -m core.learn.make_twins [--workers N] [--seed S]

Writes data/reference/_manufactured/<id>/ (scenario.yaml + observations.csv,
status "manufactured" -- synthetic, never real data) and the hidden truth in
data/reference/_manufactured/_truth/ (params.yaml and <id>.csv with the
noise-free values). Only tests read _truth; calibration must never.

How: a hidden parameter set is drawn inside the priors but AWAY from the
typical values (each transformed coordinate moved TRUTH_FRACTION of the way
from typical towards one of its prior bounds, the bound chosen at random);
the model at that set gives the noise-free values; Gaussian noise with the
stated sigma (NOISE_SIGMA, written in the sigma column) gives the
observations.

Twins: steady zone / probe temperatures, spread and head-ankle for the metro,
suburban and intercity types (several outside temperatures, sun, occupancy);
two door events (one door, a metro stop); a pull-down from a 45 degC soak.
The runtime of one evaluation of all twins is measured and printed.
"""

from __future__ import annotations

import os

# One BLAS thread per process: must be set before numpy is imported (ui/app.py).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from core.learn import params as P  # noqa: E402
from core.learn.predict import predict_many  # noqa: E402
from core.learn.scenarios import (MANUFACTURED_DIR, OBS_COLUMNS, build,  # noqa: E402
                                  save, uv)

# ---- labelled settings of the manufactured data (not physics) ----------------
SEED = 20261125                     # fixed: the twins are reproducible
TRUTH_FRACTION = 0.55               # how far from typical towards a prior bound
NOISE_SIGMA = {"zone_mean": 0.2, "probe": 0.3, "metric": 0.2, "series": 0.3}   # K
UNIT = {"card": "demo_roof_unit", "pack": "demo_pack"}    # the screens' default unit
NOTE = "manufactured twin input (user-defined, not real)"
SOURCE = ("MANUFACTURED twin: model output (core.learn.predict) at a hidden parameter set "
          "plus Gaussian noise with the stated sigma. Synthetic, NOT real data.")
ZONES = ("floor", "occupied", "upper", "left_occupied", "aisle_occupied", "right_occupied")
STEADY_METRICS = ("occupied_mean", "spread", "head_ankle", "warmest_occupied")
SERIES = ("occupied mean [degC]", "door zone (occupied) [degC]",
          "mid-car aisle (occupied) [degC]")


def _cond(T_out, RH_pct, solar, side, occ, setpoint=None, part_load=None) -> dict:
    c = {"T_out": uv(T_out, "degC", NOTE), "RH_out": uv(RH_pct, "%", NOTE),
         "solar": uv(solar, "W/m2", NOTE), "sunny_side": side,
         "occupancy": uv(occ, "-", NOTE)}
    if setpoint is not None:
        c["setpoint"] = uv(setpoint, "degC", NOTE)
    if part_load is not None:
        c["part_load"] = uv(part_load, "-", NOTE)
    return c


def _spec(sid, title, kind, coach, cond, **extra) -> dict:
    return {"id": sid, "title": f"{title} (MANUFACTURED)", "kind": kind,
            "status": "manufactured", "source": {"text": SOURCE, "references": []},
            "coach": {"type": coach}, "unit": dict(UNIT), "conditions": cond, **extra}


def _steady_rows(int_length: float, x0: float) -> list[dict]:
    rows = [{"quantity": "zone_mean", "where": z} for z in ZONES]
    for f in (1 / 6, 1 / 2, 5 / 6):
        rows.append({"quantity": "probe", "where": f"{x0 + f * int_length:.3f},0,1.1"})
    mid = x0 + int_length / 2
    rows += [{"quantity": "probe", "where": f"{mid:.3f},0,0.1"},
             {"quantity": "probe", "where": f"{mid:.3f},0,1.7"}]
    rows += [{"quantity": "metric", "where": m} for m in STEADY_METRICS]
    return rows


def twin_specs() -> list[tuple[dict, list[dict]]]:
    """(scenario.yaml dict, observation rows without values) of every twin."""
    from core.coach_geometry import build_coach, load_type
    out = []
    steady = [
        ("steady_metro_hot_sun", "Metro car, 40 degC, sun left, full, held at 26 degC",
         "metro_car", _cond(40, 40, 800, "left", 1.0, setpoint=26)),
        ("steady_metro_warm_half", "Metro car, 32 degC, no sun, half full, full load",
         "metro_car", _cond(32, 50, 0, "left", 0.5, part_load=1.0)),
        ("steady_suburban_sun_right", "Suburban car, 35 degC, sun right, 80 %, held at 24 degC",
         "suburban_emu_car", _cond(35, 45, 600, "right", 0.8, setpoint=24)),
        ("steady_suburban_mild_light", "Suburban car, 28 degC, low sun, 30 %, part load 0.6",
         "suburban_emu_car", _cond(28, 60, 200, "left", 0.3, part_load=0.6)),
        ("steady_intercity_hot_full", "Intercity coach, 38 degC, sun left, full, held at 23 degC",
         "intercity_coach", _cond(38, 30, 900, "left", 1.0, setpoint=23)),
        ("steady_intercity_warm_part", "Intercity coach, 30 degC, no sun, 60 %, full load",
         "intercity_coach", _cond(30, 50, 0, "left", 0.6, part_load=1.0)),
    ]
    for sid, title, coach, cond in steady:
        g = build_coach(load_type(coach))
        x0 = (g.ext_length - g.int_length) / 2
        out.append((_spec(sid, title, "steady", coach, cond), _steady_rows(g.int_length, x0)))

    def series_rows(keys, duration, every):
        return [{"quantity": "series", "where": k, "t": float(t)}
                for t in np.arange(0.0, duration + 1e-9, every) for k in keys]

    stop = lambda t, dwell, side: {"t": uv(t, "s", NOTE), "dwell": uv(dwell, "s", NOTE),  # noqa
                                   "side": side}
    out.append((_spec("door_suburban_single", "Suburban car, one door side open 60 s",
                      "door_event", "suburban_emu_car", _cond(40, 40, 800, "left", 1.0, 26),
                      timetable={"duration": uv(1200, "s", NOTE),
                                 "stops": [stop(300, 60, "right")]}),
                series_rows(SERIES, 1200, 30)))
    out.append((_spec("door_metro_stops", "Metro car, two 30 s station stops",
                      "door_event", "metro_car", _cond(40, 40, 800, "left", 1.0, 26),
                      timetable={"duration": uv(600, "s", NOTE),
                                 "stops": [stop(120, 30, "right"), stop(360, 30, "right")]}),
                series_rows(SERIES, 600, 20)))
    out.append((_spec("pulldown_intercity_soak45", "Intercity coach, pull-down from a 45 degC "
                      "soak, empty", "pulldown", "intercity_coach",
                      _cond(40, 30, 800, "left", 0.0, 24),
                      initial={"T": uv(45, "degC", NOTE), "RH": uv(20, "%", NOTE),
                               "duration": uv(1800, "s", NOTE)}),
                series_rows(("occupied mean [degC]", "mid-car aisle (occupied) [degC]",
                             "return air unit 1 [degC]"), 1800, 60)))
    return out


def hidden_truth(seed: int = SEED) -> np.ndarray:
    """Transformed truth: inside the priors, TRUTH_FRACTION towards a random bound."""
    rng = np.random.default_rng(seed)
    t0 = P.typical()
    lo, hi = P.bounds()
    toward = np.where(rng.random(len(t0)) < 0.5, lo, hi)
    return t0 + TRUTH_FRACTION * (toward - t0)


def _frame(rows: list[dict], values=None, sigma=None) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "t" not in df:
        df["t"] = np.nan
    df["value"] = 0.0 if values is None else values
    df["unit"] = [w[w.rfind("[") + 1:-1] if q == "series" else
                  ("K" if w in ("spread", "head_ankle") else "degC")
                  for q, w in zip(df["quantity"], df["where"])]
    df["sigma"] = [NOISE_SIGMA[q] for q in df["quantity"]] if sigma is None else sigma
    return df[list(OBS_COLUMNS)]


def evaluate_all(folders: list[Path], theta: np.ndarray, workers: int | None = None
                 ) -> tuple[list[np.ndarray], float]:
    """Predictions of all twins at theta and the wall-clock time [s]."""
    from core.learn.scenarios import load
    air, dyn = P.from_vector(theta)
    scs = [load(f) for f in folders]
    t0 = time.perf_counter()
    out = predict_many(scs, air, dyn, workers=workers)
    return out, time.perf_counter() - t0


def make(out_dir: Path = MANUFACTURED_DIR, seed: int = SEED, workers: int | None = None
         ) -> dict:
    rng = np.random.default_rng(seed + 1)
    theta = hidden_truth(seed)
    air, dyn = P.from_vector(theta)
    specs = twin_specs()
    loaded = [build(spec, _frame(rows)) for spec, rows in specs]
    t0 = time.perf_counter()
    clean = predict_many(loaded, air, dyn, workers=workers)
    t_gen = time.perf_counter() - t0
    truth_dir = out_dir / "_truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    folders = []
    for (spec, rows), y in zip(specs, clean):
        base = _frame(rows, y)
        noisy = base.copy()
        noisy["value"] = y + rng.normal(0.0, 1.0, len(y)) * base["sigma"].to_numpy()
        folders.append(save(spec, noisy, out_dir / spec["id"]))
        base.rename(columns={"value": "value_noise_free"}).to_csv(
            truth_dir / f"{spec['id']}.csv", index=False, lineterminator="\n",
            float_format="%.17g")
    names = list(P.NAMES)
    truth = {"note": "HIDDEN TRUTH of the manufactured twins. Read only by tests; "
                     "calibration must never read this folder.",
             "seed": seed, "truth_fraction": TRUTH_FRACTION,
             "theta": {n: float(t) for n, t in zip(names, theta)},
             "natural": {n: float(P.inverse(P.BY_NAME[n], t)) for n, t in zip(names, theta)}}
    (truth_dir / "params.yaml").write_text(yaml.safe_dump(truth, sort_keys=False),
                                           encoding="utf-8", newline="\n")
    _, t_par = evaluate_all(folders, theta, workers=workers)
    _, t_ser = evaluate_all(folders, theta, workers=1)
    n_obs = sum(len(y) for y in clean)
    return {"twins": len(folders), "observations": n_obs, "generate_s": t_gen,
            "evaluate_parallel_s": t_par, "evaluate_serial_s": t_ser,
            "workers": workers or min(len(folders), os.cpu_count() or 1)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    r = make(seed=a.seed, workers=a.workers)
    print(f"{r['twins']} manufactured twins, {r['observations']} observations "
          f"-> {MANUFACTURED_DIR}")
    print(f"one evaluation of all twins: {r['evaluate_parallel_s']:.1f} s with "
          f"{r['workers']} worker processes, {r['evaluate_serial_s']:.1f} s in one process")


if __name__ == "__main__":
    main()
