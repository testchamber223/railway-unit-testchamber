"""The 3D view's data package (ui.scene3d): everything drawn comes from the models."""

import json
import re

import numpy as np
import pytest

from core import probes
from core.airflow import Conditions, solve
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.control import ControlParams
from core.transient import load_scenario, simulate
from core.unit import DXUnit, load_unit_card
from ui import scene3d


@pytest.fixture(scope="module")
def card_unit():
    card = load_unit_card("demo_roof_unit")
    return card, DXUnit.from_card(card, apply_pack(load_pack("demo_pack")))


@pytest.fixture(scope="module")
def metro_run(card_unit):
    card, u = card_unit
    sc = load_scenario("metro_peak_hour")
    sc = sc.model_copy(update={"duration_s": 420.0})
    g = build_coach(load_type(sc.coach_type))
    r = simulate(g, {x.name: u for x in g.units}, sc,
                 controls={x.name: ControlParams.from_card(card) for x in g.units})
    return r, scene3d.from_transient(r, n_target=3000)


@pytest.mark.parametrize("t", available_types())
def test_one_drawn_seat_per_seat(t):
    g = build_coach(load_type(t))
    seats = scene3d.seat_positions(g)
    assert len(seats) == g.seat_count
    for x, y, fx, fy in seats:
        assert (g.ext_length - g.int_length) / 2 <= x <= (g.ext_length + g.int_length) / 2
        assert abs(y) < g.int_width / 2 and abs(fx) + abs(fy) == pytest.approx(1.0)


@pytest.mark.parametrize("t", available_types())
def test_standing_spots_are_on_free_floor(t):
    g = build_coach(load_type(t))
    need = int(1.5 * g.design_passengers) - g.seat_count          # a crush load
    spots = scene3d.standing_spots(g, n_needed=need)
    assert len(spots) >= min(need, 40)
    x0, iw = (g.ext_length - g.int_length) / 2, g.int_width
    for x, y in spots:
        assert x0 < x < x0 + g.int_length and abs(y) < iw / 2
        for sg in g.seats:                                         # never on a seat
            depth = (iw - scene3d.AISLE) / 2 if sg.kind == "transverse" else 0.5
            if sg.x0 <= x <= sg.x1:
                if sg.side == "left":
                    assert y <= iw / 2 - depth, (x, y, sg)
                else:
                    assert y >= -iw / 2 + depth, (x, y, sg)
    # most likely spots first: the first ones are nearer the doors than the last ones
    if len(spots) > 20 and g.doors:
        dist = [min(abs(x - d.x) for d in g.doors) for x, _ in spots]
        assert np.mean(dist[:10]) < np.mean(dist[-10:])


def test_transient_package_matches_the_run(metro_run):
    r, p = metro_run
    g = r.geometry
    nf = len(r.frames)
    for k in ("t", "T", "C", "doors", "occ", "doorQ", "load", "supplyT", "occMean", "tim"):
        assert len(p["frames"][k]) == nf, k
    assert np.allclose(np.array(p["frames"]["T"][3]).reshape(-1, 3, 3), r.frames[3].T, atol=0.006)
    assert len(p["frames"]["doorQ"][0]) == len(g.doors)
    # door exchange is the run's own Brown & Solvason value, only while open
    for f, q in zip(r.frames, p["frames"]["doorQ"]):
        assert np.allclose(q, f.door_Q or [0.0] * len(g.doors), atol=1e-4)
    # sensors carry core.probes readings
    lay = probes.uic553_1(g)
    t, sens = probes.read_transient(lay, r)
    for s in p["sensors"]:
        assert np.allclose(s["series"], sens[s["name"]], atol=0.006)
    # flow field and age come with the run's own mixing
    assert p["flow"]["nTarget"] == 3000 and len(p["flow"]["mass"]) == r.model.grid.n
    assert p["age"]["tauExhaust"] == pytest.approx(p["age"]["tauN"], rel=1e-3)
    assert p["meta"]["doorCd"] == pytest.approx(0.6)


def test_page_is_self_contained(metro_run):
    _r, p = metro_run
    page = scene3d.html(p)
    assert page.startswith("<!DOCTYPE html>") and "THREE" in page and "__viewer" in page
    assert not re.search(r"<script[^>]+src=", page)                 # nothing fetched: offline
    m = re.search(r"<script id='payload' type='application/json'>(.*?)</script>", page, re.S)
    back = json.loads(m.group(1).replace("<\\/", "</"))
    assert back["meta"]["title"] == p["meta"]["title"]
    assert len(back["flow"]["Fx"]) == (p["grid"]["nx"] + 1) * 9


def test_steady_package(card_unit):
    _card, u = card_unit
    g = build_coach(load_type("intercity_coach"))
    units = {x.name: u for x in g.units}
    r = solve(g, units, Conditions(T_out=40, RH_out=0.4, solar=800))
    p = scene3d.from_steady(r, units, n_target=2000, setpoint=26.0)
    assert p["meta"]["mode"] == "steady" and p["meta"]["setpoint"] == 26.0
    assert len(p["frames"]["T"]) == 1 and p["stops"] == []
    assert np.allclose(np.array(p["frames"]["T"][0]).reshape(-1, 3, 3), r.T, atol=0.006)
    src, sink = np.array(p["flow"]["source"]), np.array(p["flow"]["sink"])
    assert src.sum() == pytest.approx(sink.sum(), rel=1e-5)
