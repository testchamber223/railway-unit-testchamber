"""Parametric coach geometry (core/coach_geometry.py): derived numbers are consistent."""

import pytest

from core.coach_card import CoachCard, load_coach_from_card
from core.coach_geometry import (available_types, build_coach, load_type, with_changes)

TYPES = available_types()


def test_three_types_available():
    assert set(TYPES) >= {"intercity_coach", "suburban_emu_car", "metro_car"}


@pytest.mark.parametrize("t", TYPES)
def test_geometry_is_self_consistent(t):
    g = build_coach(load_type(t))
    assert g.int_length < g.ext_length and g.int_width < g.ext_width
    assert g.air_volume == pytest.approx(g.int_length * g.int_width * g.int_height)
    assert g.envelope_area_Ae == pytest.approx(
        2 * g.ext_length * g.ext_width + 2 * g.ext_length * g.ext_height
        + 2 * g.ext_width * g.ext_height)
    # windows never overlap doors, and stay on the body
    for w in g.windows:
        assert 0 <= w.x0 < w.x1 <= g.ext_length
        for d in g.doors:
            if d.side == w.side:
                assert w.x1 <= d.x0 or w.x0 >= d.x1
    # both sides are mirror images
    assert g.glazing_area("left") == pytest.approx(g.glazing_area("right"))
    assert g.door_area("left") == pytest.approx(g.door_area("right"))
    # seats inside the body and away from doors
    for s in g.seats:
        assert 0 <= s.x0 < s.x1 <= g.ext_length
        for d in g.doors:
            assert s.x1 <= d.x0 or s.x0 >= d.x1
    # supply outlets cover the conditioned length; each fed by an existing unit
    xs0, xs1 = min(o.x0 for o in g.outlets), max(o.x1 for o in g.outlets)
    xi0 = (g.ext_length - g.int_length) / 2
    assert xs0 == pytest.approx(xi0) and xs1 > xi0 + g.int_length - 1.0
    assert {o.unit for o in g.outlets} == {u.name for u in g.units}
    assert len(g.returns) == len(g.units)


def test_type_character():
    ic, metro = build_coach(load_type("intercity_coach")), build_coach(load_type("metro_car"))
    assert ic.standing_passengers == 0 and ic.seat_count > metro.seat_count
    assert metro.door_count == 8 and ic.door_count == 4
    assert metro.design_passengers > 2 * ic.design_passengers
    assert ic.envelope_area_Ae == pytest.approx(321.0, abs=0.1)


def test_changes_and_invalid_combinations():
    base = load_type("metro_car")
    g3 = build_coach(with_changes(base, doors={"per_side": 3}))
    assert g3.door_count == 6
    assert build_coach(with_changes(base, duct={"type": "perforated_ceiling"})).outlets[0].kind \
        == "perforated"
    with pytest.raises(ValueError):
        with_changes(base, doors={"layout": "ends", "per_side": 3})
    with pytest.raises(ValueError):
        with_changes(base, body={"int_height": 3.5})


def test_geometry_feeds_the_coach_card():
    g = build_coach(load_type("intercity_coach"))
    fields = {k: {"value": v, "unit": u, "source": "test", "status": "assumption"}
              for k, (v, u) in {
                  **{k: (v, "m") for k, v in g.card_values().items()
                     if k.startswith(("interior", "exterior"))},
                  "envelope_area_Ae": (g.envelope_area_Ae, "m2"),
                  "glazing_area_per_side": (g.glazing_area("left"), "m2"),
                  "seats": (g.design_passengers, "-"), "k_value": (1.2, "W/m2K"),
                  "heat_capacity": (5.0, "MJ/K"), "equipment_load": (2.0, "kW"),
                  "glazing_g_value": (0.5, "-"), "solar_absorptance": (0.6, "-")}.items()}
    card = CoachCard.model_validate({"coach_id": "g", "name": "g", **fields})
    coach = load_coach_from_card(card).coach
    assert coach.envelope_area_Ae_m2 == pytest.approx(g.envelope_area_Ae)
    assert coach.seats == g.design_passengers
