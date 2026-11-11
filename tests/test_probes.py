"""Virtual sensors (core.probes): placement from evidence, reading the models."""

import numpy as np
import pytest

from core import probes as P
from core.airflow import Conditions, solve
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.unit import DXUnit, load_unit_card
from evidence.registry import Registry


@pytest.fixture(scope="module")
def unit():
    return DXUnit.from_card(load_unit_card("demo_roof_unit"), apply_pack(load_pack("demo_pack")))


@pytest.mark.parametrize("t", available_types())
def test_every_probe_is_inside_and_sourced(t):
    g = build_coach(load_type(t))
    lay = P.uic553_1(g)
    xi0 = (g.ext_length - g.int_length) / 2
    for p in lay.probes:
        assert p.evidence, p.name
        if p.group == "OUT":
            assert p.y == pytest.approx(g.ext_width / 2 + 0.1)        # E-132: 10 cm out
            continue
        assert xi0 <= p.x <= xi0 + g.int_length, p.name
        assert abs(p.y) <= g.int_width / 2 and 0 <= p.z <= g.int_height, p.name
    assert lay.not_placed and "E-133" in lay.not_placed[0]           # App. G needs CFD


def test_mean_room_points_follow_app_c():
    g = build_coach(load_type("intercity_coach"))
    lay = P.uic553_1(g)
    a, b = P.passenger_area(g)
    c = lay.group("C")
    assert {p.z for p in c} == {1.1, 1.7}                              # E-012, E-126
    xs = sorted({round(p.x, 6) for p in c})
    assert np.allclose(xs, [a + f * (b - a) for f in (0.1667, 0.5, 0.8333)])
    ys = [p.y for p in c if p.name.endswith("a")]
    assert ys[0] > 0 and ys[1] == 0 and ys[2] < 0                     # the diagonal
    # vestibule points 0.5 m from the doors (E-127), only where vestibules exist
    for p in lay.group("V"):
        assert g.int_width / 2 - abs(p.y) == pytest.approx(0.5)
    assert not P.uic553_1(build_coach(load_type("metro_car"))).group("V")


def test_seat_heights_come_from_iso_7726_rows():
    reg = Registry()
    lay = P.uic553_1(build_coach(load_type("suburban_emu_car")))
    heights = {p.name.split("-")[1]: p.z for p in lay.group("D") if p.name.startswith("D1")}
    assert heights == {"ankle": reg.get("E-128").value, "abdomen": reg.get("E-129").value,
                       "head": reg.get("E-130").value, "1.7": reg.get("E-126").value}
    s = {p.name: p.z for p in lay.group("S")}
    assert s["S-head"] == reg.get("E-131").value


def test_reading_is_exact_at_cell_centres_and_linear_between():
    g = build_coach(load_type("intercity_coach"))
    field = np.zeros((25, 3, 3))
    field[:, :, 0], field[:, :, 1], field[:, :, 2] = 10.0, 20.0, 30.0
    probe = P.Probe("t", "C", 13.0, 0.0, 1.1, "", ("x",))
    assert P.read_field(g, field, probe) == pytest.approx(20.0)        # occupied centre
    assert P.read_field(g, field, P.Probe("t", "C", 13.0, 0.0, 0.1, "", ("x",))) == 10.0
    z_up = 0.5 * (1.7 + g.int_height)
    mid = P.Probe("t", "C", 13.0, 0.0, 0.5 * (1.1 + z_up), "", ("x",))
    assert P.read_field(g, field, mid) == pytest.approx(25.0)
    ramp = np.broadcast_to(np.arange(25.0)[:, None, None], (25, 3, 3)).copy()
    xi0 = (g.ext_length - g.int_length) / 2
    dx = g.int_length / 25
    p = P.Probe("t", "C", xi0 + 3.0 * dx, 0.0, 1.1, "", ("x",))       # between cells 2 and 3
    assert P.read_field(g, ramp, p) == pytest.approx(2.5)


def test_steady_readings_and_metrics(unit):
    g = build_coach(load_type("suburban_emu_car"))
    r = solve(g, {u.name: unit for u in g.units}, Conditions(T_out=40, RH_out=0.4, solar=800))
    lay = P.uic553_1(g)
    rows = P.read_steady(lay, r)
    T = {row["probe"]: row["T [degC]"] for row in rows}
    assert T["OUT"] == 40.0
    assert T["SUP-unit 1"] == pytest.approx(r.units[0].supply_T)
    m = P.metrics(lay, T)
    tim = np.mean([T["C1a"], T["C2a"], T["C3a"]])
    assert m["Tim, mean room temperature at 1.1 m [degC]"] == pytest.approx(tim)
    assert m["U-unit 1 minus Tim [K]"] == pytest.approx(T["U-unit 1"] - tim)
    assert m["seat 1: head - ankle [K]"] == pytest.approx(T["D1-head"] - T["D1-ankle"])
    assert min(r.T.min(), 0) <= tim <= r.T.max()


def test_cabin_mean_control_sensor_replaces_return_air():
    g = build_coach(load_type("metro_car"))
    lay = P.uic553_1(g, control_sensor="cabin_mean")
    assert [p.name for p in lay.group("U")] == ["U-cabin"]
