"""Shared state for the UI: available cards, the current selection, the last run.

Streamlit re-runs the whole script on every click, so anything that must
survive (selected cards, the last SuiteResult) lives in st.session_state.
Nothing here does physics: it only calls core.* and keeps the answers.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import yaml
from pydantic import ValidationError

from core.assumptions import PACKS_DIR
from core.coach_card import COACHES_DIR, CoachCard, load_coach_card
from core.suite import SuiteResult, run_suite
from core.unit import UNITS_DIR, UnitCard, load_unit_card

ROOT = Path(__file__).parents[1]


def available(folder: Path) -> list[str]:
    """Card / pack ids in a data folder (templates starting with '_' left out)."""
    return sorted(p.stem for p in folder.glob("*.yaml") if not p.stem.startswith("_"))


def coach_ids() -> list[str]:
    return available(COACHES_DIR)


def unit_ids() -> list[str]:
    return available(UNITS_DIR)


def pack_ids() -> list[str]:
    return available(PACKS_DIR)


def parse_upload(data: bytes, kind: str) -> tuple[CoachCard | UnitCard | None, list[str]]:
    """Validate an uploaded YAML card; return (card, []) or (None, problems)."""
    try:
        raw = yaml.safe_load(data.decode("utf-8")) or {}
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        return None, [f"not a readable YAML file: {exc}"]
    model = CoachCard if kind == "coach" else UnitCard
    try:
        return model.model_validate(raw), []
    except ValidationError as exc:
        return None, [f"{'.'.join(map(str, e['loc'])) or 'card'}: {e['msg']}"
                      for e in exc.errors()]


def load_card(kind: str, card_id: str) -> CoachCard | UnitCard:
    return load_coach_card(card_id) if kind == "coach" else load_unit_card(card_id)


def card_file_text(kind: str, card_id: str) -> str | None:
    """The project card file as written (kept with a run, comments included)."""
    path = (COACHES_DIR if kind == "coach" else UNITS_DIR) / f"{card_id}.yaml"
    return path.read_text(encoding="utf-8") if path.exists() else None


def card_rows(card: CoachCard | UnitCard) -> list[dict]:
    """One row per datasheet field: field, value, unit, status, source."""
    rows = []
    for name, value in card.model_dump().items():
        if isinstance(value, dict) and "status" in value:
            rows.append({"field": name, "value": value.get("value"),
                         "unit": value.get("unit", ""), "status": value.get("status", ""),
                         "source": (value.get("source") or "")
                         + (f", p. {value['page']}" if value.get("page") else "")})
    return rows


def run(coach: CoachCard, unit: UnitCard, standards: list[str], pack: str | None,
        coach_text: str | None = None, unit_text: str | None = None) -> SuiteResult:
    """Run the suite; then keep it in History when a name is given (never blocks the run)."""
    result = run_suite(coach, unit, standards, pack=pack)
    st.session_state["result"] = result
    st.session_state["result_saved"] = _save_run(result, coach, unit, pack, coach_text, unit_text)
    return result


# ------------------------------------------------------------------ history (store/)

def user_name() -> str:
    return str(st.session_state.get("user_name") or "").strip()


def _db_settings() -> dict | None:
    """[database] from .streamlit/secrets.toml or the Community Cloud Secrets box."""
    try:
        sec = st.secrets.get("database")
    except Exception:              # no secrets file at all: use the local file
        return None
    return dict(sec) if sec else None


@st.cache_resource(show_spinner=False)
def _engine_cached(url_key: str):
    from store import db
    return db.engine_for(db.resolve_url(_db_settings()))


def history() -> tuple[object | None, str, str | None]:
    """(engine, where the history is kept, error). The error names no password."""
    import time

    from store import db
    url = db.resolve_url(_db_settings())
    where = db.describe(url)
    failed = st.session_state.get("_history_failed")
    if failed and time.monotonic() - failed[0] < 60:      # do not wait on a dead server every click
        return None, where, failed[1]
    try:
        eng = _engine_cached(url.render_as_string(hide_password=True))
    except Exception as exc:       # the database is down or not set up: say so, keep going
        msg = str(exc).splitlines()[0][:300]
        if url.password:
            msg = msg.replace(str(url.password), "***")
        err = f"{type(exc).__name__}: {msg}"
        st.session_state["_history_failed"] = (time.monotonic(), err)
        return None, where, err
    st.session_state.pop("_history_failed", None)
    return eng, where, None


def _save_run(result: SuiteResult, coach, unit, pack, coach_text, unit_text) -> dict:
    """Store the run; returns {'id': n} or {'skipped'/'error': why} for the screens."""
    if not user_name():
        return {"skipped": "no name was given, so this run is not kept in History"}
    eng, where, err = history()
    if eng is None:
        return {"error": f"History is unavailable ({where}): {err}"}
    from store import history as h
    try:
        rid = h.save_run(eng, result, coach, unit, user_name(), pack=pack,
                         coach_yaml=coach_text, unit_yaml=unit_text)
    except Exception as exc:
        return {"error": f"the run could not be saved: {type(exc).__name__}: {str(exc)[:300]}"}
    return {"id": rid, "where": where}


def last_saved() -> dict | None:
    return st.session_state.get("result_saved")


def last_result() -> SuiteResult | None:
    return st.session_state.get("result")
