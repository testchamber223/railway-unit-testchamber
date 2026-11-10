"""Zonal air distribution model (core.airflow): conservation, symmetry, trends."""

from dataclasses import replace

import numpy as np
import pytest

from core.airflow import AirModelParams, Conditions, outlet_shares, solve, solve_setpoint
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import build_coach, load_type, with_changes
from core.unit import DXUnit, load_unit_card


@pytest.fixture(scope="module")
def unit():
    return DXUnit.from_card(load_unit_card("demo_roof_unit"), apply_pack(load_pack("demo_pack")))


def _units(g, u):
    return {x.name: u for x in g.units}


HOT = Conditions(T_out=40.0, RH_out=0.4, solar=800.0)


@pytest.mark.parametrize("t", ["intercity_coach", "suburban_emu_car", "metro_car"])
def test_energy_and_mass_are_conserved(t, unit):
    g = build_coach(load_type(t))
    r = solve(g, _units(g, unit), HOT)
    assert r.energy_residual < 1e-9
    assert r.mass_residual < 1e-9
    assert r.T.shape == (round(g.int_length / r.dx), 3, 3)
    # the cabin sits between the supply air and the outside air
    assert min(u.supply_T for u in r.units) < r.T.min() and r.T.max() < HOT.T_out
    assert (r.co2 >= HOT.co2_out_ppm - 1e-6).all()


def test_outlet_shares_sum_to_one_and_fall_with_distance():
    g = build_coach(load_type("intercity_coach"))
    for u in g.units:
        sh = outlet_shares(g, u.name, 0.3)
        assert sum(sh) == pytest.approx(1.0)
        outs = [o for o in g.outlets if o.unit == u.name]
        d = [abs((o.x0 + o.x1) / 2 - u.x) for o in outs]
        assert sh[int(np.argmin(d))] > sh[int(np.argmax(d))]


def test_left_right_symmetry_without_sun(unit):
    g = build_coach(load_type("intercity_coach"))
    r = solve(g, _units(g, unit), replace(HOT, solar=0.0))
    assert np.allclose(r.T[:, 0, :], r.T[:, 2, :], atol=1e-6)


def test_sunny_side_is_warmer(unit):
    g = build_coach(load_type("intercity_coach"))
    left = solve(g, _units(g, unit), replace(HOT, sunny_side="left"))
    occ = left.T[:, :, 1]
    assert occ[:, 0].mean() > occ[:, 2].mean()


def test_duct_nonuniformity_starves_the_far_outlets():
    g = build_coach(load_type("intercity_coach"))
    u = g.units[0]
    outs = [o for o in g.outlets if o.unit == u.name]
    d = [abs((o.x0 + o.x1) / 2 - u.x) for o in outs]
    near, far = int(np.argmin(d)), int(np.argmax(d))
    even = outlet_shares(g, u.name, 0.0)
    assert even[near] == pytest.approx(even[far])          # equal-length segments
    sh = outlet_shares(g, u.name, 0.3)
    ratio = sh[near] / sh[far]
    expect = (1 - 0.3 * d[near] / d[far]) ** 0.5 / (1 - 0.3) ** 0.5
    assert ratio == pytest.approx(expect)


def test_air_warms_on_its_way_to_the_return(unit):
    """Supply near the coach ends travels to the central return and picks up heat."""
    g = build_coach(load_type("intercity_coach"))
    r = solve(g, _units(g, unit), replace(HOT, solar=0.0))
    sec = r.T[:, :, 1].mean(axis=1)
    i_ret = int((g.units[0].x - (g.ext_length - g.int_length) / 2) // r.dx)
    assert sec[i_ret] > sec[1]


def test_strong_mixing_tends_to_a_uniform_cabin(unit):
    g = build_coach(load_type("intercity_coach"))
    strong = AirModelParams(c_vertical=200, c_floor=200, c_lateral=200, u_background=5.0)
    weak = solve(g, _units(g, unit), HOT).metrics()["occupied spread (max - min) [K]"]
    mixed = solve(g, _units(g, unit), HOT, params=strong).metrics()[
        "occupied spread (max - min) [K]"]
    assert mixed < 0.2 * weak


def test_more_passengers_more_co2_and_warmer(unit):
    g = build_coach(load_type("metro_car"))
    lo = solve(g, _units(g, unit), replace(HOT, occupancy=0.3)).metrics()
    hi = solve(g, _units(g, unit), replace(HOT, occupancy=1.0)).metrics()
    assert hi["max CO2 [ppm]"] > lo["max CO2 [ppm]"]
    assert hi["occupied mean temperature [degC]"] > lo["occupied mean temperature [degC]"]


def test_setpoint_is_held_by_part_load(unit):
    g = build_coach(load_type("metro_car"))           # two units: enough capacity
    r = solve_setpoint(g, _units(g, unit), HOT, 26.0)
    assert not r.capacity_limited
    assert r.metrics()["occupied mean temperature [degC]"] == pytest.approx(26.0, abs=0.05)
    assert 0.0 < r.metrics()["unit part load [-]"] < 1.0


def test_capacity_limit_is_reported(unit):
    g = build_coach(load_type("intercity_coach"))     # one 40 kW unit at 40 degC
    r = solve_setpoint(g, _units(g, unit), replace(HOT, T_out=45.0), 22.0)
    assert r.capacity_limited and r.warnings
    assert r.metrics()["unit part load [-]"] == pytest.approx(1.0)


def test_needs_one_unit_per_roof_unit(unit):
    g = build_coach(load_type("metro_car"))
    with pytest.raises(ValueError):
        solve(g, {g.units[0].name: unit}, HOT)
