"""Coach card (core/coach_card.py): schema, units, plausibility, provenance."""

import pytest
import yaml

from core.assumptions import apply_pack, load_pack
from core.coach_card import (COACH_CARD_FIELDS, CoachCard, load_coach_card,
                             load_coach_from_card)
from evidence.registry import MissingEvidenceError, Registry


def _card(**fields):
    base = {"coach_id": "t", "name": "test coach"}
    base.update({k: {"value": v[0], "unit": v[1], "source": "test datasheet", "page": 1,
                     "status": "datasheet"} for k, v in fields.items()})
    return CoachCard.model_validate(base)


FULL = dict(k_value=(1.1, "W/m2K"), interior_length=(24000, "mm"), interior_width=(2.7, "m"),
            interior_height=(2.2, "m"), exterior_length=(26.4, "m"), exterior_width=(2.825, "m"),
            exterior_height=(2.9, "m"), envelope_area_Ae=(320, "m2"),
            glazing_area_per_side=(12, "m2"), seats=(80, "-"), heat_capacity=(5, "MJ/K"),
            equipment_load=(2, "kW"))


def test_units_are_converted_to_si():
    c = _card(**FULL)
    assert c.si("interior_length") == pytest.approx(24.0)
    assert c.si("heat_capacity") == pytest.approx(5e6)
    assert c.si("equipment_load") == pytest.approx(2000.0)


@pytest.mark.parametrize("field,value,unit,message", [
    ("interior_width", 2700, "m", "plausible range"),          # mm typed as m
    ("k_value", 1.2, "W/m2", "cannot be converted"),
    ("seats", "eighty", "-", "expected a number"),
])
def test_bad_values_are_refused(field, value, unit, message):
    with pytest.raises(ValueError, match=message):
        _card(**{field: (value, unit)})


def test_interior_larger_than_exterior_is_refused():
    with pytest.raises(ValueError, match="larger than exterior_width"):
        _card(interior_width=(3.0, "m"), exterior_width=(2.8, "m"))


def test_datasheet_value_needs_a_source():
    with pytest.raises(ValueError, match="source"):
        CoachCard.model_validate({"coach_id": "t", "name": "t",
                                  "seats": {"value": 80, "unit": "-", "status": "datasheet"}})


def test_card_values_reach_the_model_with_provenance():
    loaded = load_coach_from_card(_card(**FULL))
    assert loaded.coach.length_m == pytest.approx(24.0)
    assert loaded.coach.k_value_W_m2K == pytest.approx(1.1)
    rec = loaded.evidence.get("E-034").record
    assert "coach card 'test coach': datasheet -- test datasheet, p. 1" == rec.override


def test_missing_fields_are_named():
    partial = {k: v for k, v in FULL.items() if k not in ("seats", "envelope_area_Ae")}
    with pytest.raises(MissingEvidenceError, match="fill .*envelope_area_Ae.*seats"):
        load_coach_from_card(_card(**partial))


def test_card_beats_pack_and_open_items_listed():
    reg = apply_pack(load_pack("demo_pack"))
    loaded = load_coach_from_card(_card(**FULL), reg)
    assert loaded.evidence.get("E-039").record.override.startswith("coach card")
    open_names = [n for n, _ in _card(**FULL).open_items()]
    assert open_names == ["glazing_g_value", "solar_absorptance"]


def test_demo_and_template_cards_load():
    demo = load_coach_card("demo_intercity_coach")
    assert all(f.status == "assumption" for f in demo.filled().values())
    assert set(demo.filled()) == set(COACH_CARD_FIELDS)
    tmpl = load_coach_card("_template")
    assert tmpl.filled() == {} and len(tmpl.open_items()) == len(COACH_CARD_FIELDS)
