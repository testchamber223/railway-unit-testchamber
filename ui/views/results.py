"""Screen 2 -- Results overview: one card per test with verdict, key number and why.

Reads the last SuiteResult from the session (core.suite); nothing is
recalculated here. Verdicts:
    PASS     every rule met, test conditions held
    FAIL     at least one rule missed
    INVALID  rules met, but the virtual facility could not hold the conditions
    NOT RUN  an input is missing, or the model refused inconsistent data
"""

from __future__ import annotations

import streamlit as st

from ui import fmt, state

VERDICT = {"PASS": ("✅", "green"), "FAIL": ("❌", "red"),
           "INVALID": ("⚠️", "orange"), "NOT RUN": ("⏸", "gray")}


def _test_card(row) -> None:
    icon, colour = VERDICT[row.verdict]
    res = row.result
    with st.container(border=True):
        top_l, top_r = st.columns([4, 1])
        top_l.markdown(f"#### {icon} {fmt.NICE_TEST.get(row.procedure, row.procedure)}")
        top_l.caption(f"{row.standard} · {fmt.WHAT_IT_CHECKS.get(row.procedure, '')}")
        top_r.markdown(f"### :{colour}[{row.verdict}]")
        if res is None:                                   # NOT RUN
            st.markdown(f"**Why it did not run:** {row.reason}")
            return
        main = fmt.main_quantity(row.procedure, res.measurements)
        c1, c2 = st.columns([1, 2])
        if main in res.measurements:
            m = res.measurements[main]
            c1.metric(fmt.label(main), fmt.value(main, m.value))
        with c2:
            for c in res.criteria:
                mark = "✓" if c.passed else "✗"
                extra = "" if c.conclusive else (" — *inconclusive: the measurement "
                                                 "uncertainty overlaps the limit*")
                st.markdown(f"{mark} **{c.name[0].upper() + c.name[1:]}**: measured "
                            f"{fmt.value(c.quantity, c.measured)}, required "
                            f"{fmt.rule(c.rule, c.quantity)}{extra}")
            for v in res.validity:
                st.markdown(f"⚠️ {fmt.validity(v)}")
        others = [fmt.measurement(m) for k, m in res.measurements.items() if k != main]
        if others:
            st.caption(" · ".join(o.replace("**", "") for o in others))


def render() -> None:
    res = state.last_result()
    st.title("Test results")
    if res is None:
        st.info("No tests run yet. Go to **Run a virtual test** first.")
        return

    st.write(f"**Coach:** {res.coach}  \n**Unit:** {res.unit}  \n"
             f"**Standards:** {', '.join(res.standards)} · **Assumption pack:** "
             f"{res.pack or 'none'} · run {res.run_at.replace('T', ' ')}")
    counts = {v: sum(r.verdict == v for r in res.rows) for v in VERDICT}
    for col, (v, (icon, _)) in zip(st.columns(4), VERDICT.items()):
        col.metric(f"{icon} {v}", counts[v])

    if res.assumed:
        st.warning(f"**{len(res.assumed)} inputs are assumed** (or come from an uploaded "
                   "card). The verdicts show what would happen IF those values are right; "
                   "they are not certified test results.")

    for row in res.rows:
        _test_card(row)

    st.download_button("Download summary (.txt)", res.summary(), file_name="summary.txt")
