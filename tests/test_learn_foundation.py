"""Learning engine, phase 1 (foundation): parameters, scenarios, prediction, twins.

The twins in data/reference/_manufactured are MANUFACTURED (synthetic) data;
the hidden truth in _manufactured/_truth is read here and nowhere else.
"""

import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml

from core.airflow import AirModelParams, Conditions, _surface_area, make_grid, solve
from core.assumptions import apply_pack, load_pack
from core.cfd_import import CaseError, list_cases, load_case
from core.coach_geometry import build_bay, build_coach, load_type
from core.control import ControlParams
from core.learn import params as P
from core.learn.predict import predict, predict_many, run_steady
from core.learn.scenarios import (MANUFACTURED_DIR, TRUTH_DIR, ScenarioError, available,
                                  build, from_cfd_case, load, uv)
from core.learn.supply import PrescribedSupplyUnit
from core.transient import DynParams, load_scenario, simulate
from core.unit import DXUnit, load_unit_card
from evidence.registry import Registry

CARD = load_unit_card("demo_roof_unit")
UNIT = DXUnit.from_card(CARD, apply_pack(load_pack("demo_pack")))


# ==========================================================================
# parameters
# ==========================================================================

def test_typical_vector_reproduces_the_defaults_exactly():
    air, dyn = P.from_vector(P.typical())
    assert air == AirModelParams() and dyn == DynParams()
    assert air.jet_reach == AirModelParams().jet_reach            # same tuples, bit for bit
    g = build_coach(load_type("metro_car"))
    c = Conditions(T_out=35.0, RH_out=0.4, solar=500.0)
    units = {x.name: UNIT for x in g.units}
    assert np.array_equal(solve(g, units, c, 1.0, air).T, solve(g, units, c, 1.0).T)


def test_params_round_trip():
    rng = np.random.default_rng(1)
    lo, hi = P.bounds()
    for _ in range(20):
        theta = lo + rng.random(len(lo)) * (hi - lo)
        air, dyn = P.from_vector(theta)
        assert P.to_vector(air, dyn) == pytest.approx(theta, abs=1e-10)
        air2, dyn2 = P.from_vector(P.to_vector(air, dyn))
        assert dyn2.capacity_per_m_J_K == pytest.approx(dyn.capacity_per_m_J_K, rel=1e-12)
        for d in P.DUCTS:
            assert air2.jet_reach[d] == pytest.approx(air.jet_reach[d], abs=1e-12)


def test_active_subset_changes_only_what_it_names():
    active = ["c_vertical", "jet_reach[ceiling_slots].upper", "h_interior_x_area_factor"]
    theta = P.typical(active) + np.array([0.3, -0.4, 0.5])
    air, dyn = P.from_vector(theta, active)
    base_air, base_dyn = AirModelParams(), DynParams()
    assert air.c_vertical == pytest.approx(2.0 * np.exp(0.3))
    assert air.c_floor == base_air.c_floor and air.u_background == base_air.u_background
    assert air.jet_reach["perforated_ceiling"] == base_air.jet_reach["perforated_ceiling"]
    up, occ, floor = air.jet_reach["ceiling_slots"]
    assert up + occ + floor == pytest.approx(1.0)
    # occupied share of the rest is kept when only the upper share moves
    assert occ / (1 - up) == pytest.approx(0.35 / 0.45)
    # h x area factor tuned as one product, the split kept
    assert dyn.interior_area_factor == base_dyn.interior_area_factor
    assert dyn.h_interior * dyn.interior_area_factor == pytest.approx(12.0 * np.exp(0.5))
    assert dyn.door_cd == base_dyn.door_cd
    # the dicts are new objects, the defaults untouched
    assert AirModelParams().jet_reach["ceiling_slots"] == (0.55, 0.35, 0.10)


def test_transforms_stay_inside_the_bounds():
    pri = P.load_priors()
    lo, hi = P.bounds(priors=pri)
    assert np.all(lo < P.typical()) and np.all(P.typical() < hi)
    rng = np.random.default_rng(2)
    for _ in range(50):
        air, dyn = P.from_vector(lo + rng.random(len(lo)) * (hi - lo))
        for p in P.PARAMS:
            a, b = pri.range_of(p.name)
            assert a - 1e-12 <= P.natural(p, air, dyn) <= b + 1e-12, p.name
        for d in P.DUCTS:
            r = air.jet_reach[d]
            assert all(x > 0 for x in r) and sum(r) == pytest.approx(1.0)
    # far outside the bounds the transforms still give valid values
    air, dyn = P.from_vector(np.full(len(lo), 30.0))
    assert all(0 <= x <= 1 for d in P.DUCTS for x in air.jet_reach[d])
    assert 0 < dyn.door_cd <= 1 and 0 < air.duct_nonuniformity["ceiling_slots"] <= 1


def test_parameter_table_lists_every_parameter():
    t = P.parameter_table()
    assert list(t["name"]) == list(P.NAMES)
    assert set(t["transform"]) == {"log", "logit"}
    assert len(P.NAMES) == 5 + 2 * 3 + 3 + 5


def _write_priors(tmp_path, change):
    data = yaml.safe_load(P.PRIORS_PATH.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "priors.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("change, match", [
    (lambda d: d["ranges"]["c_floor"].update(low=0.2), "user_defined|UserValue|valid"),
    (lambda d: d["ranges"]["c_floor"]["low"].update(unit="m"), "unit"),
    (lambda d: d["ranges"]["c_vertical"]["high"].update(user_defined=1.5), "outside"),
    (lambda d: d["ranges"].pop("door_cd"), "missing 'door_cd'"),
    (lambda d: d["ranges"]["door_cd"]["high"].update(user_defined=1.2), r"\(0, 1\)"),
    (lambda d: d["model_error"].pop("series"), "missing 'series'"),
])
def test_priors_file_is_checked(tmp_path, change, match):
    with pytest.raises(P.PriorError, match=match):
        P.load_priors(_write_priors(tmp_path, change))


# ==========================================================================
# scenarios
# ==========================================================================

def _steady_spec(**over):
    spec = {"id": "t1", "title": "test (MANUFACTURED)", "kind": "steady",
            "status": "manufactured", "source": {"text": "test only"},
            "coach": {"type": "metro_car"},
            "unit": {"card": "demo_roof_unit", "pack": "demo_pack"},
            "conditions": {"T_out": uv(40, "degC", "test"), "RH_out": uv(40, "%", "test"),
                           "solar": uv(800, "W/m2", "test"), "occupancy": uv(1.0, "-", "test"),
                           "setpoint": uv(26, "degC", "test")}}
    for k, v in over.items():
        spec[k] = v
    return spec


def _obs(rows=None):
    rows = rows or [{"quantity": "zone_mean", "where": "occupied", "t": np.nan,
                     "value": 26.0, "unit": "degC", "sigma": 0.2}]
    return pd.DataFrame(rows)


def test_a_good_scenario_loads_and_converts_units():
    spec = _steady_spec()
    spec["conditions"]["T_out"] = uv(313.15, "K", "test")
    spec["conditions"]["occupancy"] = uv(100, "passengers", "test")
    sc = build(spec, _obs())
    assert sc.conditions.T_out == pytest.approx(40.0)
    assert sc.conditions.RH_out == pytest.approx(0.40)
    assert sc.conditions.occupancy == pytest.approx(100 / sc.geometry.design_passengers)
    spec = _steady_spec()
    spec["conditions"]["T_out"] = "E-022"                   # evidence, in its own unit
    assert build(spec, _obs()).evidence_used == ["E-022"]


def _bad(kind):
    spec, obs = _steady_spec(), _obs()
    if kind == "unknown key":
        spec["colour"] = "red"
    elif kind == "unknown nested key":
        spec["conditions"]["wind"] = uv(3, "m/s", "x")
    elif kind == "unit mismatch":
        spec["conditions"]["T_out"] = uv(40, "W", "x")
    elif kind == "occupancy unit":
        spec["conditions"]["occupancy"] = uv(1, "kg", "x")
    elif kind == "bare number":
        spec["conditions"]["solar"] = 800
    elif kind == "param ref":
        spec["conditions"]["solar"] = "param:sun"
    elif kind == "missing sigma":
        obs = _obs([{"quantity": "zone_mean", "where": "occupied", "t": np.nan,
                     "value": 26.0, "unit": "degC", "sigma": np.nan}])
    elif kind == "no sigma column":
        obs = _obs().drop(columns="sigma")
    elif kind == "cfd without source":
        spec["status"] = "cfd"
    elif kind == "measured without references":
        spec["status"], spec["source"] = "measured", {"text": "a test rig", "references": []}
    elif kind == "unknown zone":
        obs = _obs([{"quantity": "zone_mean", "where": "attic", "t": np.nan, "value": 1.0,
                     "unit": "degC", "sigma": 0.2}])
    elif kind == "obs unit":
        obs = _obs([{"quantity": "metric", "where": "spread", "t": np.nan, "value": 1.0,
                     "unit": "degC", "sigma": 0.2}])
    elif kind == "series in steady":
        obs = _obs([{"quantity": "series", "where": "occupied mean [degC]", "t": 10.0,
                     "value": 1.0, "unit": "degC", "sigma": 0.2}])
    elif kind == "steady with timetable":
        spec["timetable"] = {"duration": uv(60, "s", "x"), "stops": []}
    elif kind == "setpoint and part load":
        spec["conditions"]["part_load"] = uv(1, "-", "x")
    elif kind == "manufactured status missing":
        spec["status"] = "synthetic"
    elif kind == "empty evidence":
        spec["conditions"]["solar"] = "E-077"
    return spec, obs


@pytest.mark.parametrize("kind", [
    "unknown key", "unknown nested key", "unit mismatch", "occupancy unit", "bare number",
    "param ref", "missing sigma", "no sigma column", "cfd without source",
    "measured without references", "unknown zone", "obs unit", "series in steady",
    "steady with timetable", "setpoint and part load", "manufactured status missing",
    "empty evidence"])
def test_the_loader_refuses_bad_scenarios(kind):
    spec, obs = _bad(kind)
    with pytest.raises(ScenarioError):
        build(spec, obs)


# ==========================================================================
# prescribed supply, bay, transient options
# ==========================================================================

def test_prescribed_supply_reproduces_a_dx_unit_solve():
    g = build_coach(load_type("suburban_emu_car"))
    units = {x.name: UNIT for x in g.units}
    c = Conditions(T_out=35.0, RH_out=0.45, solar=600.0, sunny_side="right", occupancy=0.8)
    r = solve(g, units, c, 0.7)
    pres = {s.name: PrescribedSupplyUnit(s.name, s.supply_T, s.supply_W, UNIT.m_supply_kg_s,
                                         UNIT.V_fresh_m3_s, c.p) for s in r.units}
    r2 = solve(g, pres, c, 0.7)
    assert np.abs(r2.T - r.T).max() < 1e-5
    assert np.abs(r2.W - r.W).max() < 1e-8
    assert r2.energy_residual < 1e-6
    # its duty is the mixed-to-supply enthalpy drop (positive = cooling)
    for s in r2.units:
        assert s.coil_total_W > 0 and s.supply_T == pytest.approx(
            next(x.supply_T for x in r.units if x.name == s.name))


def test_bay_has_symmetry_ends_and_full_coaches_are_unchanged():
    p = load_type("intercity_coach")
    full = build_coach(p)
    assert full.ends == "walls"
    grid = make_grid(full)
    assert np.array_equal(_surface_area(grid), _surface_area(grid, True))
    bay = build_bay(p, 13.05, 2.0)
    assert bay.ends == "symmetry" and not bay.doors and len(bay.units) == 1
    assert bay.envelope_area_Ae == pytest.approx(2 * bay.roof_area + 2 * bay.side_area)
    assert bay.seat_count == 8 and bay.int_width == full.int_width
    bg = make_grid(bay)
    assert bg.x0 == 0.0 and bg.nx == 4
    assert _surface_area(bg, False).sum() == pytest.approx(
        2 * (2.0 * bay.int_width) + 2 * 2.0 * bay.int_height)      # roof, floor, 2 sides
    # every outlet spans the whole bay: the duct non-uniformity has no effect
    assert all(o.x0 == 0.0 and o.x1 == 2.0 for o in bay.outlets)
    with pytest.raises(ValueError, match="door"):
        build_bay(p, 1.5, 2.0)
    with pytest.raises(ValueError, match="inside"):
        build_bay(p, 25.5, 2.0)
    # a bay runs with a prescribed share of the supply and closes its energy balance
    # (0.16 m3/s ~ 2 m of a 7500 m3/h saloon unit over 25.7 m; test value only)
    u = PrescribedSupplyUnit.from_volume("bay supply", 14.0, 0.0, 0.16)
    r = solve(bay, {"bay supply": u}, Conditions(T_out=45.0, RH_out=0.0, solar=700.0,
                                                 occupancy=1.0, equipment_W=0.0,
                                                 q_lat_person=0.0), 1.0)
    assert r.energy_residual < 1e-6 and 14.0 < r.T.mean() < 45.0


# Today's results, computed with the code at commit cddaeb1 (before this phase).
# They agreed to the last digit; the tolerance only allows for BLAS round-off
# (a different number of BLAS threads changes the last bits, ~1e-14).
GOLDEN = {"full_T": (14.209024549094773, 14.032686512862108, 0.006837820796773086),
          "Ae": 297.90000000000003,
          "tr": (25.983604268051035, 27.87972111007128, 29.338366415144133,
                 1423.2218246376328)}


def test_existing_results_are_unchanged():
    g = build_coach(load_type("suburban_emu_car"))
    units = {x.name: UNIT for x in g.units}
    c = Conditions(T_out=35.0, RH_out=0.45, solar=600.0, sunny_side="right", occupancy=0.8)
    r1 = solve(g, units, c, 1.0)
    assert (float(r1.T[3, 0, 1]), float(r1.T.mean()), float(r1.W.mean())) == pytest.approx(
        GOLDEN["full_T"], abs=1e-9)
    assert g.envelope_area_Ae == GOLDEN["Ae"]
    # transient: steady start held at the setpoint (solve_setpoint), one door opening
    sc = load_scenario("single_door_opening").model_copy(update={"duration_s": 360.0})
    assert sc.initial is None
    res = simulate(g, units, sc, controls={x.name: ControlParams.from_card(CARD)
                                           for x in g.units})
    s = res.series
    assert (float(s["occupied mean [degC]"][0]), float(s["occupied mean [degC]"][-1]),
            float(s["door zone (occupied) [degC]"][175]),
            float(s["CO2 max [ppm]"][-1])) == pytest.approx(GOLDEN["tr"], abs=1e-9)


def test_initial_state_starts_uniform_and_buoyancy_refresh_needs_it():
    g = build_coach(load_type("intercity_coach"))
    units = {x.name: UNIT for x in g.units}
    base = load_scenario("single_door_opening").model_copy(
        update={"duration_s": 120.0, "stops": []})
    with pytest.raises(ValueError, match="initial"):
        simulate(g, units, base, part_load=1.0, refresh_buoyancy=True)
    sc = base.model_validate({**base.model_dump(), "initial": {"T_C": 45.0, "RH": 0.2}})
    for refresh in (False, True):
        res = simulate(g, units, sc, part_load=1.0, refresh_buoyancy=refresh)
        assert res.series["occupied mean [degC]"][0] == 45.0
        assert res.series["CO2 max [ppm]"][0] == pytest.approx(Conditions(0, 0, 0).co2_out_ppm)
        assert res.series["occupied mean RH [%]"][0] == pytest.approx(20.0, abs=0.01)
        assert res.series["occupied mean [degC]"][-1] < 45.0             # it pulls down
        assert res.energy_residual < 1e-6


# ==========================================================================
# manufactured twins
# ==========================================================================

def _truth_theta():
    t = yaml.safe_load((TRUTH_DIR / "params.yaml").read_text(encoding="utf-8"))
    return np.array([t["theta"][n] for n in P.NAMES])


def test_twins_are_labelled_manufactured_and_load():
    folders = available(real=False)
    assert len(folders) >= 9
    kinds = set()
    for f in folders:
        sc = load(f)
        kinds.add(sc.kind)
        assert sc.spec.status == "manufactured" and "MANUFACTURED" in sc.spec.title
        assert "NOT real" in sc.spec.source.text
    assert kinds == {"steady", "door_event", "pulldown"}
    # the hidden truth is inside the priors and away from typical
    theta = _truth_theta()
    lo, hi = P.bounds()
    assert np.all(lo < theta) and np.all(theta < hi)
    assert np.all(np.abs(theta - P.typical()) > 0.2 * (hi - lo) / 2)


def test_predict_with_the_hidden_truth_reproduces_the_noise_free_twins():
    air, dyn = P.from_vector(_truth_theta())
    scs = [load(f) for f in available(real=False)]
    preds = predict_many(scs, air, dyn)              # worker processes
    z = []
    for sc, y in zip(scs, preds):
        truth = pd.read_csv(TRUTH_DIR / f"{sc.id}.csv")
        assert list(truth["where"]) == list(sc.observations["where"])
        # same code, same inputs: equal up to BLAS round-off between processes
        assert np.abs(y - truth["value_noise_free"].to_numpy()).max() < 1e-9, sc.id
        z += list((sc.observations["value"] - y) / sc.observations["sigma"])
    assert abs(np.mean(z)) < 0.25 and 0.8 < np.std(z) < 1.2      # the stated noise


def test_serial_and_parallel_predictions_agree():
    small = [load(MANUFACTURED_DIR / "steady_metro_warm_half"),        # fixed part load:
             load(MANUFACTURED_DIR / "steady_suburban_mild_light")]    # one solve each
    a = predict_many(small, workers=1)
    b = predict_many(small, workers=2)
    for x, y in zip(a, b):
        assert np.abs(x - y).max() < 1e-9


# ==========================================================================
# CFD cases
# ==========================================================================

def test_existing_cfd_case_files_still_load():
    for case_id in list_cases():
        case = load_case(case_id)
        assert case.case_id == case_id
    mc = load_case("case2_coach_bay").file.model_cells
    assert mc is not None and [layer.name for layer in mc.layers] == ["floor", "occupied",
                                                                       "upper"]
    assert load_case("case0_devahldavis").file.model_cells is None


def test_zone_layers_must_match_the_model_cells(tmp_path):
    src = load_case("case2_coach_bay").folder / "case.yaml"
    text = src.read_text(encoding="utf-8").replace(
        "z1: {user_defined: 0.5, unit: m", "z1: {user_defined: 0.6, unit: m", 1)
    (tmp_path / "case.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(CaseError, match="Z_EDGES"):
        load_case(tmp_path / "case.yaml")


def test_from_cfd_case_refuses_a_case_that_is_not_done():
    with pytest.raises(ScenarioError, match="done"):
        from_cfd_case("case2_coach_bay", "base")


# VERIFICATION-ONLY stand-ins for the empty evidence rows of Case 2
CASE2_REG = {"E-035": 2.705, "E-036": 2.2, "E-077": 700.0, "E-026": 70.0}
FINE, MEDIUM, COARSE = 24.0, 24.1, 24.3          # monotone convergence
OSC = (25.0, 25.2, 24.9)                         # oscillatory


def _done_case2(tmp_path):
    folder = tmp_path / "case2_coach_bay"
    shutil.copytree(load_case("case2_coach_bay").folder, folder)
    path = folder / "case.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("status: planned", "status: done"),
                    encoding="utf-8")
    (folder / "results").mkdir(exist_ok=True)
    for k, mesh in enumerate(("fine", "medium", "coarse")):
        rows = [{"zone": "occupied", "point": "", "x_m": "", "y_m": "", "z_m": "",
                 "T_C": (FINE, MEDIUM, COARSE)[k]},
                {"zone": "aisle_upper", "point": "", "x_m": "", "y_m": "", "z_m": "",
                 "T_C": OSC[k]},
                {"zone": "", "point": "P1", "x_m": 1.0, "y_m": 0.0, "z_m": 1.1,
                 "T_C": (FINE, MEDIUM, COARSE)[k] + 0.5}]
        pd.DataFrame(rows).to_csv(folder / "results" / f"base_{mesh}.csv", index=False)
    return path, Registry().with_overrides(CASE2_REG, label="verification-only")


def test_from_cfd_case_builds_a_bay_scenario_with_gci_sigmas(tmp_path):
    from validation.gci import gci
    path, reg = _done_case2(tmp_path)
    out = from_cfd_case(path, "base", evidence=reg)
    obs = out.observations.set_index("where")
    hs = (0.0291, 0.0345, 0.0435)
    assert obs.loc["occupied", "value"] == FINE
    assert obs.loc["occupied", "sigma"] == pytest.approx(
        gci(FINE, MEDIUM, COARSE, *hs, evidence=reg).band)
    # oscillatory convergence: largest mesh difference, flagged
    assert obs.loc["aisle_upper", "sigma"] == pytest.approx(0.3)
    assert "oscillatory" in obs.loc["aisle_upper", "note"] and out.flags
    assert obs.loc["1,0,1.1", "quantity"] == "probe"
    sc = out.load(reg)
    assert sc.spec.status == "cfd" and sc.geometry.ends == "symmetry"
    assert sc.conditions.occupancy == pytest.approx(1.0)          # 8 passengers / 8 seats
    assert sc.prescribed["V_fresh_m3_s"] == 0.0
    y = predict(sc)
    assert len(y) == 3 and np.all(np.isfinite(y))
    assert run_steady(sc).energy_residual < 1e-6
    saved = out.save(tmp_path / "ref")
    assert load(saved, reg).observations.shape == out.observations.shape


def test_from_cfd_case_refuses_missing_meshes(tmp_path):
    path, reg = _done_case2(tmp_path)
    (path.parent / "results" / "base_medium.csv").unlink()
    with pytest.raises(CaseError, match="missing"):
        from_cfd_case(path, "base", evidence=reg)


def test_bay_dimensions_mismatch_is_flagged(tmp_path):
    path, _ = _done_case2(tmp_path)
    reg = Registry().with_overrides({**CASE2_REG, "E-035": 2.9}, label="verification-only")
    out = from_cfd_case(path, "base", evidence=reg)
    assert any("width" in f for f in out.flags)


def test_dataclass_replace_keeps_defaults_untouched():
    air = replace(AirModelParams(), jet_reach={**AirModelParams().jet_reach})
    assert air == AirModelParams()
