"""Screen 1 -- Inputs: choose or upload the two datasheet cards, pick standards, run.

What happens on this screen, in order:
  1. a coach card and a unit card are chosen (from data/) or uploaded (.yaml);
     uploads are validated immediately by the same pydantic models the
     software uses (core.coach_card.CoachCard, core.unit.UnitCard);
  2. each card is shown as a table, every value coloured by how sure it is;
  3. the user ticks UIC 553-1 / EN 13129 and, optionally, an assumption pack;
  4. "Run tests" calls core.suite.run_suite and opens the Results screen.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.suite import STANDARD_NAMES
from ui import state

STATUS_STYLE = {   # background colour per provenance status
    "datasheet": "#e5f4e4", "standard": "#e5f4e4", "literature": "#e7f1fb",
    "assumption": "#f9eeda", "": "#fbebeb",
}
STATUS_HELP = ("green = from a datasheet or standard · blue = from literature · "
               "amber = assumed · red = empty")


def _card_picker(kind: str, label: str, ids: list[str]):
    """Select box + uploader for one card; returns the card or None."""
    st.subheader(label)
    options = ["Choose from the project", "Upload a .yaml card"]
    if kind == "coach" and "designer_card" in st.session_state:
        options.insert(0, "From the coach designer")
    src = st.radio("Source", options, key=f"{kind}_src", horizontal=True,
                   label_visibility="collapsed")
    if src.startswith("From the coach designer"):
        return st.session_state["designer_card"]
    if src.startswith("Choose"):
        default = {"coach": "demo_intercity_coach", "unit": "demo_roof_unit"}[kind]
        card_id = st.selectbox("Card", ids, index=ids.index(default) if default in ids else 0,
                               key=f"{kind}_id")
        try:
            return state.load_card(kind, card_id)
        except Exception as exc:   # a broken card file: show why, keep the page alive
            st.error(f"This card does not load: {exc}")
            return None
    up = st.file_uploader("Card file", type=["yaml", "yml"], key=f"{kind}_upload")
    if up is None:
        template = "data/coaches/_template.yaml" if kind == "coach" else "data/units/*.yaml"
        st.caption(f"Fill a copy of `{template}` from the datasheet, then drop it here.")
        return None
    card, problems = state.parse_upload(up.getvalue(), kind)
    if problems:
        st.error("The card was refused:\n\n" + "\n".join(f"- {p}" for p in problems))
        return None
    st.success(f"Card accepted: {card.name}")
    return card


def _card_table(card) -> None:
    rows = state.card_rows(card)
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("This card has no datasheet fields.")
        return
    df["value"] = df["value"].map(lambda v: "" if v is None else str(v))

    def colour(row):
        key = "" if row["value"] == "" else row["status"]
        return [f"background-color: {STATUS_STYLE.get(key, '#ffffff')}"] * len(row)

    st.dataframe(df.style.apply(colour, axis=1), hide_index=True, width="stretch",
                 height=min(38 + 35 * len(df), 420))
    open_items = card.open_items()
    empty = [n for n, why in open_items if "assumption" not in why]
    assumed = [n for n, why in open_items if "assumption" in why]
    c1, c2, c3 = st.columns(3)
    c1.metric("Fields", len(rows))
    c2.metric("Assumed", len(assumed))
    c3.metric("Empty", len(empty))


def render() -> None:
    st.title("Run a virtual test")
    st.write("Pick the coach and the HVAC unit, choose the standards, and run every "
             "test in the virtual chamber. " + STATUS_HELP + ".")

    left, right = st.columns(2, gap="large")
    with left:
        coach = _card_picker("coach", "1 · Coach datasheet", state.coach_ids())
        if coach is not None:
            st.caption(coach.notes)
            _card_table(coach)
    with right:
        unit = _card_picker("unit", "2 · HVAC unit datasheet", state.unit_ids())
        if unit is not None:
            st.caption(unit.notes)
            _card_table(unit)

    st.divider()
    st.subheader("3 · Standards and assumptions")
    c1, c2 = st.columns([2, 3])
    with c1:
        chosen = [k for k, name in STANDARD_NAMES.items()
                  if st.checkbox(name, value=True, key=f"std_{k}")]
        st.caption("Each test follows one standard only; the unit capacity test "
                   "(EN 14511-3) always runs.")
    with c2:
        packs = ["none"] + state.pack_ids()
        pack = st.selectbox("Assumption pack (fills inputs that are still empty)", packs,
                            index=packs.index("demo_pack") if "demo_pack" in packs else 0)
        if pack != "none":
            st.warning("Every value from the pack is labelled ASSUMED in the results. "
                       "Results that use it show what would happen IF those assumptions "
                       "hold; they are not certified test results.")

    ready = coach is not None and unit is not None and chosen
    if st.button("Run tests", type="primary", disabled=not ready, width="stretch"):
        with st.spinner("Running the virtual chamber..."):
            state.run(coach, unit, chosen, None if pack == "none" else pack)
        st.switch_page(st.session_state["pages"]["results"])
    if not chosen:
        st.info("Tick at least one standard.")
