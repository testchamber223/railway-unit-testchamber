"""Screen 08 -- History: every saved run, who made it, and what it used.

Lists the runs kept by store.history (team database or local file), newest
first. One run can be opened (its tests, the exact card versions, the software
version), run again from its saved cards, or compared with another run test by
test and field by field. Nothing is recalculated except on "Run again", which
calls core.suite.run_suite through ui.state.run like the Run screen does.
"""

from __future__ import annotations

import datetime as dt
from html import escape
from zoneinfo import ZoneInfo

import streamlit as st

from core.suite import STANDARD_NAMES
from ui import fmt, kit, state

KEEP = "session"
ORDER = ["PASS", "FAIL", "INVALID", "NOT RUN"]
TONE = {"PASS": "pass", "FAIL": "fail", "INVALID": "warn", "NOT RUN": ""}


def _tz():
    try:
        return ZoneInfo(st.context.timezone or "UTC")
    except Exception:
        return dt.UTC


def _when(t: dt.datetime) -> str:
    if t.tzinfo is None:                       # SQLite gives back naive UTC times
        t = t.replace(tzinfo=dt.UTC)
    return t.astimezone(_tz()).strftime("%Y-%m-%d %H:%M")


def _counts(c: dict[str, int]) -> str:
    return " ".join(kit.chip(f"{c[v]} {v.lower()}", TONE[v]) for v in ORDER if c.get(v))


def _label(s) -> str:
    title = f" · {s.title}" if s.title else ""
    return f"#{s.id} · {_when(s.created_at)} · {s.run_by}{title}"


def _run_detail(eng, run, h) -> None:
    kit.meta([kit.chip(f"run #{run.id}", mono=True), kit.chip(run.run_by, dot=True),
              kit.chip(_when(run.created_at), mono=True),
              kit.chip(" · ".join(STANDARD_NAMES.get(k, k) for k in run.standards), "ice"),
              kit.chip(f"pack: {run.assumption_pack or 'none'}",
                       "warn" if run.assumption_pack else "")])
    kit.tiles([{"l": v, "v": run.counts.get(v, 0), "tone": TONE[v]} for v in ORDER])
    kit.table(["What", "Used in this run"], [
        ("Coach card", f"{escape(run.coach_card.label)} <span class='ch-muted'>saved by "
                       f"{escape(run.coach_card.uploaded_by)}</span>"),
        ("Unit card", f"{escape(run.unit_card.label)} <span class='ch-muted'>saved by "
                      f"{escape(run.unit_card.uploaded_by)}</span>"),
        ("Software version", f"<span class='ch-mono'>{escape(run.software_commit)}</span>"),
        ("Evidence file", f"<span class='ch-mono'>{escape(run.evidence_sha256[:12])}</span>"
                          + (" <span class='ch-muted'>(changed since)</span>"
                             if run.evidence_changed else " <span class='ch-muted'>(same as now)</span>")),
    ])
    if run.evidence_changed or run.pack_changed:
        what = [w for w, f in (("evidence.csv", run.evidence_changed),
                               (f"the assumption pack '{run.assumption_pack}'", run.pack_changed)) if f]
        kit.note(f"<b>{' and '.join(what)} changed since this run.</b> Running it again uses "
                 "today's file, so the verdicts may differ.", "warn")

    kit.table(["Test", "Standard", "Verdict", "Key result"],
              [(escape(fmt.NICE_TEST.get(t.procedure, t.procedure)), escape(t.standard),
                kit.verdict(t.verdict), escape(t.headline or t.reason)) for t in run.tests])
    for t in run.tests:
        if t.detail:
            with st.expander(f"{fmt.NICE_TEST.get(t.procedure, t.procedure)} · full detail"):
                st.code(t.detail, language=None)

    a, b, c = st.columns(3, gap="small")
    with a:
        again = st.button("Run again with these cards", type="primary", width="stretch",
                          icon=":material/replay:", key=f"hist_again_{run.id}")
    with b:
        st.download_button("Coach card (.yaml)", run.coach_card.yaml_text, width="stretch",
                           file_name=f"{run.coach_card.card_id}_v{run.coach_card.version}.yaml",
                           icon=":material/download:", key=f"hist_dl_c_{run.id}")
    with c:
        st.download_button("Unit card (.yaml)", run.unit_card.yaml_text, width="stretch",
                           file_name=f"{run.unit_card.card_id}_v{run.unit_card.version}.yaml",
                           icon=":material/download:", key=f"hist_dl_u_{run.id}")
    if again:
        try:
            coach, unit = h.load_card_model(run.coach_card), h.load_card_model(run.unit_card)
        except Exception as exc:
            kit.note(f"<b>A saved card no longer loads:</b> {escape(str(exc))}", "fail")
            return
        if run.assumption_pack and run.assumption_pack not in state.pack_ids():
            kit.note(f"The assumption pack '{escape(run.assumption_pack)}' is no longer in "
                     "data/assumptions, so this run cannot be repeated as it was.", "fail")
            return
        with st.spinner("Running the virtual chamber again…"):
            state.run(coach, unit, list(run.standards), run.assumption_pack,
                      coach_text=run.coach_card.yaml_text, unit_text=run.unit_card.yaml_text)
        st.switch_page(st.session_state["pages"]["results"])


def _compare(eng, a, b, h) -> None:
    kit.section("—", f"Run #{a.id} compared with run #{b.id}",
                "only what differs is highlighted")
    rows = h.compare_runs(a, b)
    n_changed = sum(r["changed"] for r in rows)
    kit.table(["Test", f"#{a.id} verdict", f"#{b.id} verdict", f"#{a.id} key result",
               f"#{b.id} key result", ""],
              [(escape(fmt.NICE_TEST.get(r["procedure"], r["procedure"])),
                kit.verdict(r["verdict_a"]), kit.verdict(r["verdict_b"]),
                escape(r["headline_a"]), escape(r["headline_b"]),
                kit.chip("different", "warn") if r["changed"] else kit.chip("same"))
               for r in rows])
    if not n_changed:
        kit.note("Every test gave the same verdict and key result.", "pass", "check")
    for what, ca, cb in (("Coach card", a.coach_card, b.coach_card),
                         ("Unit card", a.unit_card, b.unit_card)):
        if ca.id == cb.id:
            kit.note(f"{what}: the same version in both runs ({escape(ca.label)}).", "ice")
            continue
        diff = h.card_diff(ca, cb)
        kit.heading(f"{what}: {ca.label} vs {cb.label}",
                    f"{len(diff)} field{'s' * (len(diff) != 1)} differ")
        if diff:
            kit.table(["Field", f"run #{a.id}", f"run #{b.id}"],
                      [(f"<span class='ch-mono'>{escape(f)}</span>", escape(x), escape(y))
                       for f, x, y in diff])
    other = [(k, x, y) for k, x, y in (
        ("Standards", ", ".join(a.standards), ", ".join(b.standards)),
        ("Assumption pack", a.assumption_pack or "none", b.assumption_pack or "none"),
        ("Software version", a.software_commit, b.software_commit),
        ("Evidence file", a.evidence_sha256[:12], b.evidence_sha256[:12])) if x != y]
    if other:
        kit.table(["Setting", f"run #{a.id}", f"run #{b.id}"],
                  [(escape(k), escape(x), escape(y)) for k, x, y in other])


def render() -> None:
    eng, where, err = state.history()
    kit.hero("08", "Records", "History", "Every run, <em>kept</em>.",
             "Who ran what, with which datasheets, and what came out.")
    if eng is None:
        kit.note(f"<b>History is unavailable</b> ({escape(where)}): {escape(err or '')}", "fail")
        kit.note("Check the <code>[database]</code> settings (password, host) in "
                 "<code>.streamlit/secrets.toml</code>, or the Secrets box of the website, and "
                 "that the Supabase project is not paused.", "ice")
        return
    from store import history as h

    kit.meta([kit.chip(f"kept in: {where}", "ice", dot=True)])
    f1, f2, f3 = st.columns([1, 1, 1], gap="medium", vertical_alignment="bottom")
    with f1:
        st.text_input("Your name", key="user_name", persist_state=KEEP, max_chars=60,
                      placeholder="e.g. Mouayad", help="Saved with every run you make.")
    with f2:
        people = ["everyone"] + h.run_people(eng)
        who = st.selectbox("Made by", people, key="hist_who", persist_state=KEEP)
    with f3:
        search = st.text_input("Search", key="hist_search", persist_state=KEEP,
                               placeholder="coach, unit or title")
    found = h.list_runs(eng, None if who == "everyone" else who, search)
    if not found:
        kit.empty("—", "No runs yet" if who == "everyone" and not search else "Nothing matches",
                  "Type your name on <b>Run a test</b> and run: the run lands here.")
        return

    kit.section("01", "Runs", f"{len(found)} shown · newest first")
    kit.table(["#", "When", "Made by", "Coach", "Unit", "Verdicts"],
              [(str(s.id), _when(s.created_at), escape(s.run_by), escape(s.coach),
                escape(s.unit), _counts(s.counts)) for s in found],
              right=[0], mono=[0, 1], max_height=360)

    by_id = {s.id: s for s in found}
    ids = list(by_id)
    o1, o2 = st.columns(2, gap="medium")
    with o1:
        pick = st.selectbox("Open run", ids, format_func=lambda i: _label(by_id[i]),
                            key="hist_open")
    with o2:
        cmp = st.selectbox("Compare with", [None] + [i for i in ids if i != pick],
                           format_func=lambda i: "— nothing —" if i is None else _label(by_id[i]),
                           key="hist_cmp")
    run = h.get_run(eng, pick)
    if cmp is not None:
        _compare(eng, run, h.get_run(eng, cmp), h)
    kit.section("02", f"Run #{run.id}" + (f" · {run.title}" if run.title else ""),
                f"made by {run.run_by}")
    _run_detail(eng, run, h)
