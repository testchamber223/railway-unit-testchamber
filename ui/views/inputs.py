"""Screen 02 -- Run a test: choose or upload the two datasheet cards, pick standards, run.

What happens on this screen, in order:
  1. a coach card and a unit card are chosen (from data/) or uploaded (.yaml);
     uploads are validated immediately by the same pydantic models the
     software uses (core.coach_card.CoachCard, core.unit.UnitCard);
  2. each card is shown field by field, every value marked by how sure it is;
  3. the user ticks UIC 553-1 / EN 13129 and, optionally, an assumption pack;
  4. "Run the tests" calls core.suite.run_suite and opens the Results screen.
"""

from __future__ import annotations

from collections import Counter
from html import escape

import streamlit as st

from core.suite import STANDARD_NAMES, SUITES, UNIT_TESTS
from ui import fmt, kit, state

KEEP = "session"
SOURCES = {"project": "Project card", "library": "Team library", "upload": "Upload a .yaml",
           "designer": "From the coach designer"}
TEMPLATES = {"coach": "data/coaches/_template.yaml", "unit": "a card in data/units/"}


@st.cache_data(show_spinner=False, ttl=60)
def _names(kind: str) -> dict[str, str]:
    ids = state.coach_ids() if kind == "coach" else state.unit_ids()
    out = {}
    for i in ids:
        try:
            out[i] = state.load_card(kind, i).name
        except Exception:                    # a broken card still appears, by its id
            out[i] = f"{i} (does not load)"
    return out


def _status_counts(card) -> dict[str, int]:
    n = Counter()
    for r in state.card_rows(card):
        key = "" if r["value"] in (None, "") else r["status"]
        n[kit.STATUS_TONE.get(key, "fail")] += 1
    return n


def _library_picker(kind: str, title: str):
    """A card saved in the team library (History database), any version."""
    eng, where, err = state.history()
    if eng is None:
        kit.note(f"<b>The team library is unavailable</b> ({escape(where)}): {escape(err or '')}",
                 "fail")
        return None
    from store import history as h
    recs = h.latest_cards(eng, kind)
    if not recs:
        kit.note("Nothing in the team library yet. Upload a card and press <b>Save to the team "
                 "library</b>, or run a test: every run keeps its cards here.", "ice")
        return None
    by_id = {r.card_id: r for r in recs}
    cid = st.selectbox(f"{title} card", list(by_id), format_func=lambda i: by_id[i].name,
                       key=f"run_{kind}_lib", persist_state=KEEP, label_visibility="collapsed")
    versions = h.card_versions(eng, kind, cid)
    rec = st.selectbox("Version", versions, format_func=lambda r: (
        f"v{r.version} · {r.uploaded_by} · {r.uploaded_at:%Y-%m-%d %H:%M}"
        + (" (newest)" if r is versions[0] else "")), key=f"run_{kind}_libv_{cid}")
    try:
        card = h.load_card_model(rec)
    except Exception as exc:
        kit.note(f"<b>This saved card no longer loads.</b> {escape(str(exc))}", "fail")
        return None
    st.session_state[f"run_{kind}_text"] = rec.yaml_text
    return card


def _save_upload(kind: str, card, text: str) -> None:
    """Button that keeps an uploaded card in the team library as its next version."""
    if not state.user_name():
        kit.note("Type your name (above the Run button) to save this card to the team library.",
                 "ice")
        return
    if st.button("Save to the team library", key=f"run_{kind}_save", icon=":material/save:"):
        eng, where, err = state.history()
        if eng is None:
            kit.note(f"<b>Not saved</b> ({escape(where)}): {escape(err or '')}", "fail")
            return
        from store import history as h
        rec = h.save_card(eng, card, state.user_name(), yaml_text=text)
        kit.note(f"Saved as <b>{escape(rec.label)}</b> ({escape(where)}). Identical content is "
                 "never stored twice.", "pass")


def _card_picker(kind: str, title: str):
    """Source switch + picker/uploader for one card; returns the card or None."""
    options = ["project", "library", "upload"]
    if kind == "coach" and "designer_card" in st.session_state:
        options.insert(0, "designer")
    src = st.segmented_control(f"{title} source", options, format_func=SOURCES.get, required=True,
                               default=options[0], key=f"run_{kind}_src", persist_state=KEEP,
                               label_visibility="collapsed")
    st.session_state[f"run_{kind}_text"] = None
    if src == "designer":
        return st.session_state["designer_card"]
    if src == "library":
        return _library_picker(kind, title)
    if src == "project":
        names = _names(kind)
        ids = list(names)
        default = {"coach": "demo_intercity_coach", "unit": "demo_roof_unit"}[kind]
        card_id = st.selectbox(f"{title} card", ids, index=ids.index(default) if default in ids else 0,
                               format_func=names.get, key=f"run_{kind}_id", persist_state=KEEP,
                               label_visibility="collapsed")
        try:
            card = state.load_card(kind, card_id)
            st.session_state[f"run_{kind}_text"] = state.card_file_text(kind, card_id)
            return card
        except Exception as exc:   # a broken card file: show why, keep the page alive
            kit.note(f"<b>This card does not load.</b> {escape(str(exc))}", "fail")
            return None
    up = st.file_uploader("Card file (.yaml)", type=["yaml", "yml"], key=f"run_{kind}_upload")
    if up is None:
        kit.note(f"Fill a copy of <code>{TEMPLATES[kind]}</code> from the datasheet, then drop "
                 "it here. It is checked field by field before it can be used.", "ice")
        return None
    card, problems = state.parse_upload(up.getvalue(), kind)
    if problems:
        kit.note("<b>The card was refused:</b>" + "".join(f"<br>· {escape(p)}" for p in problems),
                 "fail")
        return None
    text = up.getvalue().decode("utf-8")
    st.session_state[f"run_{kind}_text"] = text
    _save_upload(kind, card, text)
    return card


def _card_view(card) -> None:
    rows = state.card_rows(card)
    n = _status_counts(card)
    kit.html(f'<p class="ch-h" style="margin-top:.6rem">{escape(card.name)}</p>'
             f'<p class="ch-sub">{escape(card.notes or "")}</p>')
    if not rows:
        kit.note("This card has no datasheet fields.", "warn")
        return
    kit.html(kit.provenance({"pass": n["pass"], "ice": n["ice"], "warn": n["warn"], "fail": n["fail"]})
             + kit.legend([("var(--pass)", f"datasheet / standard · {n['pass']}"),
                           ("var(--ice)", f"literature · {n['ice']}"),
                           ("var(--warn)", f"assumed · {n['warn']}"),
                           ("var(--fail)", f"empty · {n['fail']}")]))
    out = []
    for r in rows:
        v = r["value"]
        key = "" if v in (None, "") else r["status"]
        val = "" if v in (None, "") else (f"{v:g}" if isinstance(v, float) else str(v))
        unit = fmt.UNIT_SYMBOL.get(r["unit"] or "", r["unit"] or "")
        out.append((f'<span class="ch-mono">{escape(r["field"])}</span>',
                    f'<span class="ch-mono">{escape(val) or "—"}</span> '
                    f'<span class="ch-muted">{escape(unit)}</span>',
                    kit.chip(kit.STATUS_WORD.get(key, "empty"), kit.STATUS_TONE.get(key, "fail")),
                    f'<span class="ch-muted" style="font-size:.8rem">{escape(r["source"])}</span>'))
    kit.table(["Field", "Value", "Status", "Source"], out, max_height=330)


def _plan(chosen: list[str]) -> str:
    rows = [f'<div class="row"><span>{escape(fmt.NICE_TEST.get(t, t))}</span><span>EN 14511-3</span></div>'
            for t in UNIT_TESTS]
    for k, tests in SUITES.items():
        off = "" if k in chosen else " off"
        rows += [f'<div class="row{off}"><span>{escape(fmt.NICE_TEST.get(t, t))}</span>'
                 f'<span>{escape(STANDARD_NAMES[k])}</span></div>' for t in tests]
    return f'<div class="ch-plan">{"".join(rows)}</div>'


def render() -> None:
    n_tests = len(set(UNIT_TESTS) | {t for s in SUITES.values() for t in s})
    hero_slot, step_slot = st.container(), st.container()

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(key="deck_coach"):
            kit.deck_head("01 · Coach datasheet", "dimensions, k-value, seats")
            coach = _card_picker("coach", "Coach")
            if coach is not None:
                _card_view(coach)
    with right:
        with st.container(key="deck_unit"):
            kit.deck_head("02 · HVAC unit datasheet", "capacity, airflow, controls")
            unit = _card_picker("unit", "Unit")
            if unit is not None:
                _card_view(unit)

    kit.section("03", "Standards and assumptions", "Each test follows one standard only; the "
                "unit capacity test (EN 14511-3) always runs.")
    with st.container(key="deck_std"):
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            kit.deck_head("Standards", "tests in this run")
            chosen = [k for k, name in STANDARD_NAMES.items()
                      if st.toggle(name, value=True, key=f"run_std_{k}", persist_state=KEEP)]
            kit.html(_plan(chosen))
        with c2:
            kit.deck_head("Assumption pack", "fills inputs that are still empty")
            packs = ["none"] + state.pack_ids()
            pack = st.selectbox("Assumption pack", packs, key="run_pack", persist_state=KEEP,
                                index=packs.index("demo_pack") if "demo_pack" in packs else 0,
                                format_func=lambda p: "No pack: empty inputs stop a test"
                                if p == "none" else p.replace("_", " "),
                                label_visibility="collapsed")
            if pack != "none":
                kit.note("Every value from the pack is labelled <b>ASSUMED</b> in the results. "
                         "Results that use it show what would happen <i>if</i> those assumptions "
                         "hold; they are not certified test results.", "warn")
            else:
                kit.note("Without a pack, a test whose inputs are still empty is reported as "
                         "<b>NOT RUN</b> with the missing field named.", "ice")

    ready = coach is not None and unit is not None and bool(chosen)
    n_run = len(UNIT_TESTS) + sum(len(SUITES[k]) for k in chosen)
    last = state.last_result()
    with hero_slot:
        kit.hero("02", "Verification", "Run a test",
                 f"{n_tests} standard tests. <em>One</em> virtual chamber.",
                 "Pick the coach, the unit and the standards.")
    with step_slot:
        kit.steps([
            ("Coach datasheet", coach.name if coach else "choose or upload a card",
             "done" if coach else "now"),
            ("HVAC unit datasheet", unit.name if unit else "choose or upload a card",
             "done" if unit else ("now" if coach else "")),
            ("Standards", " · ".join(STANDARD_NAMES[k] for k in chosen) or "tick at least one",
             "done" if chosen else ""),
            ("Run", f"{n_run} tests · a few seconds" if ready else "waiting for the inputs",
             "now" if ready else ""),
        ])

    st.write("")
    name_col, where_col = st.columns([1, 2], gap="large", vertical_alignment="bottom")
    with name_col:
        st.text_input("Your name", key="user_name", persist_state=KEEP, max_chars=60,
                      placeholder="e.g. Mouayad", help="Saved with the run, so the team can "
                      "find it again in History.")
    with where_col:
        _, where, err = state.history()
        if err:
            kit.note(f"<b>History is unavailable</b> ({escape(where)}): {escape(err)}. "
                     "The tests still run; the run is just not kept.", "warn")
        elif state.user_name():
            kit.note(f"This run will be kept in <b>History</b>: {escape(where)}.", "pass")
        else:
            kit.note("Type your name to keep this run in <b>History</b>.", "ice")
    go = st.button(f"Run the {n_run} tests" if ready else "Run the tests", type="primary",
                   disabled=not ready, width="stretch", icon=":material/play_arrow:")
    if go:
        with st.spinner("Running the virtual chamber…"):
            state.run(coach, unit, chosen, None if pack == "none" else pack,
                      coach_text=st.session_state.get("run_coach_text"),
                      unit_text=st.session_state.get("run_unit_text"))
        st.switch_page(st.session_state["pages"]["results"])
    if not chosen:
        kit.note("Tick at least one standard.", "warn")
    elif last is not None:
        with st.container(key="ghost_last", width="content"):
            st.page_link(st.session_state["pages"]["results"], icon=":material/history:",
                         label=f"Open the last results ({last.run_at.replace('T', ' ')[:16]})")
