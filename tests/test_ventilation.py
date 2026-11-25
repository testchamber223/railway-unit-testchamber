"""Local mean age of air and air change effectiveness (core.ventilation) -- step E."""

import numpy as np
import pytest

from core import ventilation
from core.airflow import Conditions, build_model, solve
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.unit import DXUnit, load_unit_card


@pytest.fixture(scope="module")
def unit():
    return DXUnit.from_card(load_unit_card("demo_roof_unit"), apply_pack(load_pack("demo_pack")))


def _model(t, unit):
    g = build_coach(load_type(t))
    units = {u.name: unit for u in g.units}
    c = Conditions(T_out=40, RH_out=0.4, solar=800)
    r = solve(g, units, c)
    m = build_model(g, units, c)
    return m, m.buoyancy(r.T.reshape(-1))


@pytest.mark.parametrize("t", available_types())
def test_air_leaving_is_exactly_tau_n_old(t, unit):
    """Exact identity of the transport matrix: outflow-weighted age = cabin mass / supply."""
    m, Gb = _model(t, unit)
    a = ventilation.air_age(m, Gb)
    assert a.tau_exhaust == pytest.approx(a.tau_n, rel=1e-9)
    assert a.tau_n == pytest.approx(m.params.rho * m.vol.sum() / sum(m.m_sup.values()))
    assert np.all(a.tau > 0)


@pytest.mark.parametrize("t", available_types())
def test_mixing_ventilation_is_near_perfect_mixing(t, unit):
    """Ceiling supply with strong jet mixing: E close to 1 (ASHRAE 129), eps_a close to 50 %."""
    m, Gb = _model(t, unit)
    a = ventilation.air_age(m, Gb)
    assert 0.85 < a.ace_occupied < 1.15
    assert 0.42 < a.eps_a < 0.55
    # supply comes from the ceiling, so the upper layer gets it first, the floor last
    lay = a.tau.mean(axis=(0, 1))
    assert lay[2] < lay[1] < lay[0]


def test_perfect_mixing_limit(unit):
    """Huge mixing everywhere -> the same age everywhere = tau_n (Sandberg 1981)."""
    m, _ = _model("metro_car", unit)
    a = ventilation.air_age(m, np.full(len(m.G), 1e6))
    assert a.tau.max() - a.tau.min() < 1e-3 * a.tau_n
    assert a.mean_cabin == pytest.approx(a.tau_n, rel=1e-4)
    assert a.ace_occupied == pytest.approx(1.0, rel=1e-4)
    assert a.eps_a == pytest.approx(0.5, rel=1e-4)
