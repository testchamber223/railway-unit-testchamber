"""Assumption packs (core/assumptions.py): labelled, never over sourced data."""

import pytest

from core.assumptions import AssumptionPack, PackEntry, apply_pack, load_pack
from evidence.registry import Registry


def test_demo_pack_values_are_labelled_with_their_basis():
    pack = load_pack("demo_pack")
    reg = apply_pack(pack)
    rec = reg.get("E-070").record
    assert rec.value == 1.0 and rec.override.startswith("ASSUMED (demo pack): ")
    assert reg.get("E-092").record.tolerance == 2.5
    assert all(r.override for r in reg.overrides())
    assert Registry().get("E-070").record.value is None        # evidence.csv untouched


def test_demo_pack_fills_only_empty_or_assumed_rows():
    reg = Registry()
    for eid in load_pack("demo_pack").entries:
        rec = reg.get(eid).record
        assert rec.value is None or str(rec.status) == "assumption", eid


def test_pack_refuses_to_replace_sourced_values():
    pack = AssumptionPack("bad", "", {"E-122": PackEntry(value=9.8, basis="rounded gravity value")})
    with pytest.raises(ValueError, match="already has a sourced value"):
        apply_pack(pack)


def test_every_entry_needs_a_basis():
    with pytest.raises(ValueError, match="basis"):
        PackEntry(value=1.0, basis="x")
