"""Time model (core.transient): steady consistency, energy balance, door physics,
scenarios and the thermostat."""

import math

import numpy as np
import pytest

from core.assumptions import apply_pack, load_pack
from core.coach_geometry import build_coach, load_type
from core.control import ControlParams
from core.transient import (Scenario, available_scenarios, door_exchange_m3_s, doors_open_at,
                            load_scenario, occupancy_at, simulate)
from core.unit import DXUnit, load_unit_card


@pytest.fixture(scope="module")
def card():
    return load_unit_card("demo_roof_unit")


@pytest.fixture(scope="module")
def unit(card):
    return DXUnit.from_card(card, apply_pack(load_pack("demo_pack")))


@pytest.fixture(scope="module")
def suburban():
    return build_coach(load_type("suburban_emu_car"))


def _sc(**kw) -> Scenario:
    base = {"name": "test", "duration_s": 600, "dt_s": 2,
            "outside": {"T_out": 40.0, "RH_out": 0.4, "solar": 800, "sunny_side": "left"},
            "setpoint": 26.0, "initial_occupancy": 1.0}
    base.update(kw)
    return Scenario.model_validate(base)


def _units(g, u):
    return {x.name: u for x in g.units}


def test_brown_solvason_door_exchange_by_hand():
    # Q = Cd/3 W sqrt(g H^3 dT / T): 0.2 * 1.3 * sqrt(9.81 * 8 * 14 / 306.15) = 0.4926 m3/s
    assert door_exchange_m3_s(1.3, 2.0, 14.0, 33.0, 0.6) == pytest.approx(0.49255, rel=1e-4)
    assert door_exchange_m3_s(1.3, 2.0, -14.0, 33.0) == door_exchange_m3_s(1.3, 2.0, 14.0, 33.0)
    assert door_exchange_m3_s(1.3, 2.0, 0.0, 33.0) == 0.0


def test_no_events_stays_at_the_steady_state(suburban, unit):
    r = simulate(suburban, _units(suburban, unit), _sc(duration_s=300), part_load=0.8)
    occ = r.series["occupied mean [degC]"]
    assert np.abs(occ - occ[0]).max() < 1e-4
    assert r.energy_residual < 1e-9
    assert r.metrics()["heat in through doors [kWh]"] == 0.0


def test_door_opening_warms_then_recovers(suburban, unit):
    sc = _sc(duration_s=1200, stops=[{"t": 120, "dwell": 60, "side": "right"}])
    r = simulate(suburban, _units(suburban, unit), sc, part_load=1.0)
    s, t = r.series, r.t
    occ = s["occupied mean [degC]"]
    i_open = int(np.searchsorted(t, 175))
    assert occ[i_open] - occ[0] > 0.5                                 # warmer while open
    assert s["door zone (occupied) [degC]"][i_open] > occ[i_open]     # most near the door
    assert s["door heat gain [kW]"][i_open] > 5.0
    assert abs(occ[-1] - occ[0]) < 0.3                                # back after closing
    assert r.energy_residual < 1e-9
    assert r.recovery_times()[0] is not None


def test_longer_dwell_lets_in_more_heat(suburban, unit):
    heat = []
    for dwell in (20, 60):
        sc = _sc(duration_s=400, stops=[{"t": 60, "dwell": dwell, "side": "left"}])
        r = simulate(suburban, _units(suburban, unit), sc, part_load=1.0)
        heat.append(r.metrics()["heat in through doors [kWh]"])
    assert heat[1] > 2 * heat[0]


def test_both_sides_let_in_more_than_one(suburban, unit):
    heat = {}
    for side in ("right", "both"):
        sc = _sc(duration_s=200, stops=[{"t": 20, "dwell": 40, "side": side}])
        heat[side] = simulate(suburban, _units(suburban, unit), sc, part_load=1.0) \
            .metrics()["heat in through doors [kWh]"]
    assert heat["both"] > 1.5 * heat["right"]


def test_stop_rise_is_measured_until_the_next_stop_only(suburban, unit):
    # stops 120 s apart, 30 s dwell: the old 'dwell + 120 s' window ran into the
    # next stop's opening and reported the next peak as this stop's rise
    sc = _sc(duration_s=600, stops=[{"t": 120, "dwell": 30, "side": "right"},
                                    {"t": 240, "dwell": 30, "side": "right"},
                                    {"t": 360, "dwell": 30, "side": "right"}])
    r = simulate(suburban, _units(suburban, unit), sc, part_load=0.8)
    occ = r.series["occupied mean [degC]"]
    rows = r.stop_rises()
    assert len(rows) == 3
    for n, (row, (i0, i1)) in enumerate(zip(rows, r.stop_windows())):
        stop = r.stops[n]
        assert r.t[i0] < stop.t <= r.t[i0 + 1]
        assert row["peak at [s]"] >= stop.t
        if n + 1 < len(r.stops):
            assert r.t[i1] < r.stops[n + 1].t          # never inside the next opening
        assert row["rise [K]"] == pytest.approx(occ[i0:i1 + 1].max() - occ[i0])
        assert row["rise [K]"] > 0
    assert r.metrics()["largest rise at a stop [K]"] == pytest.approx(
        max(x["rise [K]"] for x in rows))


def test_stop_pattern_occupancy_and_doors():
    sc = _sc(duration_s=600, initial_occupancy=1.0,
             pattern={"first": 100, "every": 200, "dwell": 40, "side": "right",
                      "occupancy_after": [0.5, 0.8]})
    stops = sc.all_stops()
    assert [s.t for s in stops] == [100, 300, 500]
    assert [s.occupancy_after for s in stops] == [0.5, 0.8, 0.5]
    assert occupancy_at(sc, 50) == 1.0
    assert occupancy_at(sc, 120) == pytest.approx(0.75)               # half-way through dwell
    assert occupancy_at(sc, 200) == pytest.approx(0.5)
    assert doors_open_at(sc, 110) == "right" and doors_open_at(sc, 150) is None


def test_overlapping_stops_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        _sc(stops=[{"t": 100, "dwell": 60, "side": "left"},
                   {"t": 130, "dwell": 30, "side": "left"}])


def test_needs_either_controls_or_part_load(suburban, unit):
    with pytest.raises(ValueError):
        simulate(suburban, _units(suburban, unit), _sc(duration_s=10))


def test_thermostat_run(card, unit):
    g = build_coach(load_type("metro_car"))
    cp = ControlParams.from_card(card)
    sc = _sc(duration_s=600, pattern={"first": 120, "every": 120, "dwell": 30,
                                      "side": "right"})
    r = simulate(g, _units(g, unit), sc, controls={x.name: cp for x in g.units})
    met = r.metrics()
    assert met["compressor starts"] >= 1
    assert 0.0 < met["mean part load [-]"] <= 1.0
    assert met["largest rise at a stop [K]"] > 0.5
    assert r.energy_residual < 1e-9
    # staged control: only the stage capacities (0, 0.5, 1.0) ever appear
    loads = set(np.round(r.series[f"part load {g.units[0].name} [-]"], 6))
    assert loads <= {0.0, 0.5, 1.0}
    assert len(r.frames) == math.floor(600 / 5) + 1


@pytest.mark.parametrize("name", available_scenarios())
def test_scenario_files_load(name):
    sc = load_scenario(name)
    assert sc.all_stops() or sc.stops == []
    assert sc.coach_type in (None, "intercity_coach", "suburban_emu_car", "metro_car")
