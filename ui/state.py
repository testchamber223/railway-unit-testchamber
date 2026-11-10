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


def run(coach: CoachCard, unit: UnitCard, standards: list[str], pack: str | None) -> SuiteResult:
    result = run_suite(coach, unit, standards, pack=pack)
    st.session_state["result"] = result
    return result


def last_result() -> SuiteResult | None:
    return st.session_state.get("result")
