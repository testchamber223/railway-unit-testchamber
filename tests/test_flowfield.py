"""The model's air movement as a field (core.flowfield, core.cellfield) -- step E."""

import numpy as np
import pytest

from core import cellfield
from core import flowfield as FF
from core.airflow import Conditions, build_model, solve
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.unit import DXUnit, load_unit_card


@pytest.fixture(scope="module")
def unit():
    return DXUnit.from_card(load_unit_card("demo_roof_unit"), apply_pack(load_pack("demo_pack")))


def _field(t, unit):
    g = build_coach(load_type(t))
    units = {u.name: unit for u in g.units}
    c = Conditions(T_out=40, RH_out=0.4, solar=800)
    r = solve(g, units, c)
    m = build_model(g, units, c)
    G = m.G + m.buoyancy(r.T.reshape(-1))
    return g, m, G, FF.from_model(m, G)


@pytest.mark.parametrize("t", available_types())
def test_every_cell_balances_exactly(t, unit):
    """Net outflow through a cell's faces = what the jets put in - what leaves (exact)."""
    _g, _m, _G, ff = _field(t, unit)
    q = ff.source - ff.sink
    assert np.abs(ff.cell_net_outflow() - q).max() < 1e-12
    assert ff.source.sum() == pytest.approx(ff.sink.sum(), rel=1e-12)   # supply = return + leakage


def test_walls_carry_no_flow(unit):
    _g, _m, _G, ff = _field("metro_car", unit)
    assert np.all(ff.Fx[0] == 0) and np.all(ff.Fx[-1] == 0)            # end walls
    assert np.all(ff.Fy[:, 0] == 0) and np.all(ff.Fy[:, -1] == 0)      # side walls
    assert np.all(ff.Fz[:, :, 0] == 0) and np.all(ff.Fz[:, :, -1] == 0)  # floor, ceiling


def test_velocity_on_a_face_is_the_face_flow(unit):
    """MAC property: the normal velocity on a face is the model's flow / (rho A)."""
    g, _m, _G, ff = _field("intercity_coach", unit)
    i, j, k = 7, 0, 1
    w, h = ff.col_width, np.diff(ff.z_edges)[k]
    x_face = ff.x0 + (i + 1) * ff.dx                               # between sections i and i+1
    y = ff.W / 2 - (j + 0.5) * w
    z = ff.z_edges[k] + 0.5 * h
    for eps in (-1e-9, 1e-9):                                     # same from both sides
        u = ff.velocity(np.array([[x_face + eps, y, z]]))[0, 0]
        assert u == pytest.approx(ff.Fx[i + 1, j, k] / (ff.rho * w * h), rel=1e-6, abs=1e-12)
    zf = ff.z_edges[1]                                            # floor / occupied face
    wz = ff.velocity(np.array([[ff.x0 + (i + 0.5) * ff.dx, y, zf + 1e-9]]))[0, 2]
    assert wz == pytest.approx(ff.Fz[i, j, 1] / (ff.rho * ff.dx * w), rel=1e-6, abs=1e-12)


def test_eddy_diffusivity_is_the_mixing_conductance(unit):
    """D = G d / (rho A): a cell's x-diffusivity is the mean over its two x-faces."""
    _g, m, G, ff = _field("suburban_emu_car", unit)
    i, j, k = 5, 1, 1
    a = (i * 3 + j) * 3 + k
    vals = [ge * d / (ff.rho * A) for (p, q, A, d, kind), ge in zip(m.edges, G)
            if kind == "x" and a in (p, q)]
    assert len(vals) == 2
    assert ff.D[i, j, k, 0] == pytest.approx(np.mean(vals), rel=1e-12)
    assert np.all(ff.D >= 0) and ff.D.max() < 1.0                 # m2/s, room-air range


def test_reading_rule_is_trilinear_between_centres():
    """core.cellfield: a centre reads its cell; halfway reads the mean; no extrapolation."""
    g = build_coach(load_type("metro_car"))
    nx = 12
    rng = np.random.default_rng(3)
    f = rng.normal(25, 2, (nx, 3, 3))
    xc, yc, zc = cellfield.centres(g, nx)
    P = np.array([[xc[4], yc[0], zc[1]], [0.5 * (xc[4] + xc[5]), yc[1], zc[1]],
                  [xc[0] - 5, yc[2] - 9, -3]])
    v = cellfield.sample(g, f, P)
    assert v[0] == pytest.approx(f[4, 0, 1])
    assert v[1] == pytest.approx(0.5 * (f[4, 1, 1] + f[5, 1, 1]))
    assert v[2] == pytest.approx(f[0, 2, 0])                       # clamped, not extrapolated
    w = cellfield.weights(g, nx, *P[1])
    assert sum(x[3] for x in w) == pytest.approx(1.0)


def test_jets_carry_the_whole_supply(unit):
    _g, m, _G, ff = _field("metro_car", unit)
    assert sum(j.m for j in ff.jets) == pytest.approx(sum(m.m_sup.values()), rel=1e-9)
    assert ff.source.sum() == pytest.approx(sum(m.m_sup.values()), rel=1e-9)
