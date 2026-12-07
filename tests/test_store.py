"""History database (store/): cards are versioned, runs are kept with what made them.

All tests use a throw-away SQLite file; no network, no Supabase.
"""

from __future__ import annotations

import sqlalchemy as sa
import pytest

from core.coach_card import load_coach_card
from core.suite import run_suite
from core.unit import load_unit_card
from store import db
from store import history as h


@pytest.fixture()
def eng(tmp_path):
    return db.engine_for(sa.URL.create("sqlite", database=str(tmp_path / "h.db")))


@pytest.fixture(scope="module")
def cards_and_result():
    coach = load_coach_card("demo_intercity_coach")
    unit = load_unit_card("demo_roof_unit")
    return coach, unit, run_suite(coach, unit, ["UIC", "EN"], pack="demo_pack")


def test_same_card_is_stored_once(eng, cards_and_result):
    coach, _, _ = cards_and_result
    a = h.save_card(eng, coach, "Mouayad")
    b = h.save_card(eng, coach, "Osama", yaml_text="# a comment only\n" + h.card_text(coach))
    assert a.id == b.id and a.version == 1 and b.uploaded_by == "Mouayad"


def test_changed_card_becomes_next_version(eng, cards_and_result):
    coach, _, _ = cards_and_result
    v1 = h.save_card(eng, coach, "Mouayad")
    changed = coach.model_copy(update={"notes": coach.notes + " (edited)"})
    v2 = h.save_card(eng, changed, "Osama")
    assert (v1.version, v2.version) == (1, 2)
    assert [r.version for r in h.card_versions(eng, "coach", coach.coach_id)] == [2, 1]
    assert h.latest_cards(eng, "coach")[0].id == v2.id
    assert ("notes", coach.notes, changed.notes) in h.card_diff(v1, v2)


def test_saved_card_cannot_be_edited(eng, cards_and_result):
    rec = h.save_card(eng, cards_and_result[0], "Mouayad")
    with pytest.raises(sa.exc.DatabaseError), eng.begin() as c:
        c.execute(db.cards.update().where(db.cards.c.id == rec.id).values(name="x"))


def test_saved_card_reloads_as_the_same_card(eng, cards_and_result):
    coach, unit, _ = cards_and_result
    for card in (coach, unit):
        assert h.load_card_model(h.save_card(eng, card, "Mouayad")) == card


def test_run_round_trip(eng, cards_and_result):
    coach, unit, res = cards_and_result
    rid = h.save_run(eng, res, coach, unit, "Mouayad", pack="demo_pack", title="baseline")
    run = h.get_run(eng, rid)
    assert run.run_by == "Mouayad" and run.title == "baseline"
    assert run.standards == res.standards and run.assumption_pack == "demo_pack"
    assert run.pack_yaml and not run.pack_changed and not run.evidence_changed
    assert [t.procedure for t in run.tests] == [r.procedure for r in res.rows]
    assert [t.verdict for t in run.tests] == [r.verdict for r in res.rows]
    assert sum(run.counts.values()) == len(res.rows)
    assert run.coach_card.card_id == coach.coach_id and run.unit_card.card_id == unit.unit_id
    assert run.software_commit


def test_list_filter_and_compare(eng, cards_and_result):
    coach, unit, res = cards_and_result
    a = h.save_run(eng, res, coach, unit, "Mouayad", pack="demo_pack")
    b = h.save_run(eng, res, coach, unit, "Osama", pack="demo_pack", title="check")
    assert [s.id for s in h.list_runs(eng)] == [b, a]                 # newest first
    assert [s.id for s in h.list_runs(eng, run_by="Mouayad")] == [a]
    assert [s.id for s in h.list_runs(eng, search="CHECK")] == [b]
    assert h.run_people(eng) == ["Mouayad", "Osama"]
    rows = h.compare_runs(h.get_run(eng, a), h.get_run(eng, b))
    assert rows and not any(r["changed"] for r in rows)
    assert h.get_run(eng, a).coach_card.id == h.get_run(eng, b).coach_card.id


def test_deleting_a_run_deletes_its_results(eng, cards_and_result):
    coach, unit, res = cards_and_result
    rid = h.save_run(eng, res, coach, unit, "Mouayad")
    with eng.begin() as c:
        c.execute(db.runs.delete().where(db.runs.c.id == rid))
        left = c.execute(sa.select(sa.func.count()).select_from(db.run_results)
                         .where(db.run_results.c.run_id == rid)).scalar()
    assert left == 0


def test_a_name_is_required(eng, cards_and_result):
    coach, unit, res = cards_and_result
    with pytest.raises(ValueError):
        h.save_run(eng, res, coach, unit, "  ")


def test_settings_build_a_postgres_url_without_escaping_by_hand():
    url = db.url_from_settings({"host": "aws-0-eu-west-1.pooler.supabase.com",
                                "user": "postgres.abc", "password": "p@ss/w:rd#1"})
    assert url.drivername == "postgresql+psycopg" and url.password == "p@ss/w:rd#1"
    assert url.query["sslmode"] == "require" and url.port == 5432
    assert db.describe(url) == "team database (Supabase)"
    assert db.url_from_settings({"url": "postgresql://u:p@h/d"}).drivername == "postgresql+psycopg"
    assert db.url_from_settings(None) is None and db.url_from_settings({"host": ""}) is None


def test_without_settings_history_stays_on_this_computer(monkeypatch):
    monkeypatch.delenv(db.ENV_URL, raising=False)
    url = db.resolve_url(None)
    assert url.get_backend_name() == "sqlite" and url.database == str(db.LOCAL_DB)
    assert db.describe(url) == "this computer only (local file)"


def test_migration_file_matches_the_tables():
    sql = db.MIGRATION.read_text(encoding="utf-8")
    for table in db.metadata.tables.values():
        assert f"create table public.{table.name}" in sql
        for col in table.columns:
            assert f"\n  {col.name} " in sql or f" {col.name} int" in sql, (table.name, col.name)
