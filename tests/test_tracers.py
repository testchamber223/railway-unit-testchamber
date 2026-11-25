"""Air tracers (core.tracers): the 3D view's particles conserve air like the model.

Small, fast versions of the long checks reported in docs/README.md (6000
tracers, 70 s of air motion: density within 2 %, ages within 5 % per layer).
"""

import numpy as np
import pytest

from core import flowfield as FF
from core import ventilation
from core.airflow import Conditions, build_model, solve
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import build_coach, load_type
from core.tracers import DOOR_ORIGIN0, Tracers
from core.transient import _door_cells
from core.unit import DXUnit, load_unit_card


@pytest.fixture(scope="module")
def metro():
    u = DXUnit.from_card(load_unit_card("demo_roof_unit"), apply_pack(load_pack("demo_pack")))
    g = build_coach(load_type("metro_car"))
    units = {x.name: u for x in g.units}
    c = Conditions(T_out=40, RH_out=0.4, solar=800)
    r = solve(g, units, c)
    m = build_model(g, units, c)
    Gb = m.buoyancy(r.T.reshape(-1))
    ff = FF.from_model(m, m.G + Gb, door_cells=[cells for _s, cells in _door_cells(m, 2.0)])
    return g, ff, ventilation.air_age(m, Gb)


def _layer_density(tr, ff):
    cnt = tr.counts()
    exp = ff.mass / ff.mass.sum() * cnt.sum()
    return np.array([cnt[:, :, k].sum() / exp[:, :, k].sum() for k in range(3)])


def test_spread_stays_even_doors_closed(metro):
    _g, ff, age = metro
    tr = Tracers(ff, n_target=2500, seed=11, age0=age.tau)
    for _ in range(300):                       # 15 s of air motion
        tr.step(0.05)
    d = _layer_density(tr, ff)
    assert np.all(np.abs(d - 1) < 0.12), d
    assert abs(tr.counts().sum() / 2500 - 1) < 0.08          # air in = air out


def test_ages_stay_on_the_model_age_field(metro):
    _g, ff, age = metro
    tr = Tracers(ff, n_target=2500, seed=12, age0=age.tau)
    for _ in range(300):
        tr.step(0.05)
    ma = tr.mean_age()
    cnt = tr.counts()
    for k in range(3):
        a_tr = np.nansum(ma[:, :, k] * cnt[:, :, k]) / cnt[:, :, k].sum()
        a_m = (age.tau[:, :, k] * ff.mass[:, :, k]).sum() / ff.mass[:, :, k].sum()
        assert a_tr == pytest.approx(a_m, rel=0.15), (k, a_tr, a_m)


def test_open_doors_swap_air_both_ways(metro):
    g, ff, _age = metro
    tr = Tracers(ff, n_target=2500, seed=13)
    Q = [0.5 if d.side == "right" else 0.0 for d in g.doors]
    tr.set_doors(Q, outside_warmer=True)
    for _ in range(300):
        tr.step(0.05)
    d = _layer_density(tr, ff)
    assert np.all(np.abs(d - 1) < 0.15), d
    door_air = tr.origin >= DOOR_ORIGIN0
    assert door_air.sum() > 50                                       # outside air came in
    doors_used = {int(o) - DOOR_ORIGIN0 for o in tr.origin[door_air]}
    assert all(g.doors[d].side == "right" for d in doors_used)      # only the open side
    # a warm inflow enters through the upper half: young door parcels start high
    young = door_air & tr.jet
    if young.any():
        assert np.median(tr.pos[young, 2]) > 0.6


def test_jets_deliver_each_unit_its_share(metro):
    _g, ff, _age = metro
    tr = Tracers(ff, n_target=3000, seed=14)
    for _ in range(100):
        tr.step(0.05)
    units = sorted({j.unit for j in ff.jets})
    born = np.array([(tr.origin == k).sum() for k in range(len(units))], float)
    share = np.array([sum(j.m for j in ff.jets if j.unit == u) for u in units])
    assert born / born.sum() == pytest.approx(share / share.sum(), abs=0.05)
