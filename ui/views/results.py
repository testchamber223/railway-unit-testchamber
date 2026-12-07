"""Screen 03 -- Results: one card per test with verdict, key number, rule and why.

Reads the last SuiteResult from the session (core.suite); nothing is
recalculated here. Verdicts:
    PASS     every rule met, test conditions held
    FAIL     at least one rule missed
    INVALID  rules met, but the virtual facility could not hold the conditions
    NOT RUN  an input is missing, or the model refused inconsistent data
Without a run in this session, the newest run saved under results/ is listed.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from html import escape

import streamlit as st

from core.suite import STANDARD_NAMES
from ui import fmt, kit, state
from ui.views.home import _saved_run

ORDER = ["PASS", "FAIL", "INVALID", "NOT RUN"]
TILE = {"PASS": ("pass", "every rule met, conditions held"),
        "FAIL": ("fail", "at least one rule missed"),
        "INVALID": ("warn", "the chamber could not hold the test"),
        "NOT RUN": ("", "an input is missing")}
STANDARD_ORDER = ["EN 14511-3", "UIC", "EN 13129"]


def _ok_range(rule: str, f: float) -> tuple[float | None, float | None]:
    """Passing band of a criterion rule, in display units (None = open side)."""
    r = rule.strip()
    m = re.fullmatch(r"in ([-\d.e+]+) \+/- ([-\d.e+]+) (\S+)", r)
    if m:
        c, t = float(m[1]), float(m[2])
        return (c - t) * f, (c + t) * f
    m = re.fullmatch(r"within ([\d.]+) % of ([-\d.e+]+) (\S+)", r)
    if m:
        p, v = float(m[1]) / 100, float(m[2])
        return v * (1 - p) * f, v * (1 + p) * f
    m = re.fullmatch(r"(<=|<) ([-\d.e+]+) (\S+)", r)
    if m:
        return None, float(m[2]) * f
    m = re.fullmatch(r"(>=|>) ([-\d.e+]+) (\S+)", r)
    if m:
        return float(m[2]) * f, None
    return None, None


def _gauge(c) -> str:
    """Band gauge for one criterion: the passing band and the measured value."""
    _, unit, f, d = fmt.QTY.get(c.quantity, (c.quantity, "", 1.0, 2))
    lo, hi = _ok_range(c.rule, f)
    v = c.measured * f if c.measured is not None and not (isinstance(c.measured, float)
                                                          and math.isnan(c.measured)) else None
    if v is None or (lo is None and hi is None):
        return ""
    a = lo if lo is not None else min(0.0, v)
    b = hi if hi is not None else max(v, a) * 1.3
    span = max(b - a, 1e-9)
    t0, t1 = min(a, v) - 0.45 * span, max(b, v) + 0.45 * span
    if lo is None:
        t0 = max(0.0, min(t0, a)) if a >= 0 else t0
    edges = (f"{lo:.{d}f}" if lo is not None else "", f"{hi:.{d}f}" if hi is not None else "")
    return kit.band(v, t0, t1, a, b, c.passed, fmt.value(c.quantity, c.measured), edges,
                    aria=f"{c.name}: measured {fmt.value(c.quantity, c.measured)}, "
                         f"required {fmt.rule(c.rule, c.quantity)}")


def _test_card(n: int, row) -> str:
    tone = kit.VERDICT_TONE.get(row.verdict, "idle")
    res = row.result
    head = (f'<div class="hd"><div><div class="no">TEST {n:02d} · {escape(row.standard)}</div>'
            f'<div class="nm">{escape(fmt.NICE_TEST.get(row.procedure, row.procedure))}</div>'
            f'<div class="wh">{escape(fmt.WHAT_IT_CHECKS.get(row.procedure, ""))}</div></div>'
            f'{kit.verdict(row.verdict)}</div>')
    if res is None:                                       # NOT RUN
        return (f'<article class="ch-test {tone}">{head}<div class="stop"><b>Why it did not run:</b> '
                f'{escape(row.reason or "")}</div></article>')
    main = fmt.main_quantity(row.procedure, res.measurements)
    left = ""
    if main in res.measurements:
        m = res.measurements[main]
        unc = ""
        if m.uncertainty and not math.isnan(m.uncertainty):
            _, unit, f, d = fmt.QTY.get(m.name, ("", m.unit, 1.0, 3))
            unc = f'<div class="mu">± {m.uncertainty * f:.{max(d, 1)}f} {escape(unit)} measurement uncertainty</div>'
        left = (f'<div><div class="ml">{escape(fmt.label(main))}</div>'
                f'<div class="tv {tone}">{escape(fmt.value(main, m.value))}</div>{unc}</div>')
    crit = []
    for c in res.criteria:
        inc = ("" if c.conclusive else '<div class="inc">Inconclusive: the measurement uncertainty '
               'overlaps the limit.</div>')
        crit.append(f'<div class="ch-crit"><div class="ct"><b>{escape(c.name[0].upper() + c.name[1:])}</b>'
                    f'<span>{"✓" if c.passed else "✗"} required {escape(fmt.rule(c.rule, c.quantity))}</span>'
                    f'</div>{_gauge(c)}{inc}</div>')
    why = "".join(f'<div class="why"><div class="ch-note warn">{kit.icon("alert", 20)}<div>'
                  f'{fmt.validity(v).replace("**", "")}</div></div></div>' for v in res.validity)
    others = [k for k in res.measurements if k != main]
    oth = ('<div class="oth">' + "".join(
        kit.chip(f"{fmt.label(k)}  {fmt.value(k, res.measurements[k].value)}", mono=True)
        for k in others) + "</div>") if others else ""
    return (f'<article class="ch-test {tone}">{head}<div class="bd">{left}<div>{"".join(crit)}{why}'
            f'</div></div>{oth}</article>')


def _group(std: str) -> int:
    for n, key in enumerate(STANDARD_ORDER):
        if std.startswith(key):
            return n
    return len(STANDARD_ORDER)


def _empty_state(pages) -> None:
    saved = _saved_run()
    kit.hero("03", "Verification", "Results", "No run yet <em>in this session</em>.",
             "Run the tests and every verdict lands here.")
    with st.container(key="go_run", width="content"):
        st.page_link(pages["inputs"], label="Run a virtual test", icon=":material/play_arrow:")
    if not saved:
        kit.empty("—", "Nothing saved either", "Runs made with <code>python -m core.suite</code> are "
                  "saved under <code>results/</code> and listed here.")
        return
    n = Counter(v for _, _, v in saved["rows"])
    kit.section("—", "The newest saved run", f"{saved['when']} · {saved['source']}")
    kit.tiles([{"l": v, "v": n.get(v, 0), "tone": TILE[v][0], "n": TILE[v][1]} for v in ORDER])
    kit.table(["Test", "Standard", "Verdict"],
              [(escape(fmt.NICE_TEST.get(p, p)), escape(s), kit.verdict(v)) for p, s, v in saved["rows"]])


def render() -> None:
    pages = st.session_state["pages"]
    res = state.last_result()
    if res is None:
        _empty_state(pages)
        return

    n = Counter(r.verdict for r in res.rows)
    total = len(res.rows)
    rest = [f"{n[v]} {v.lower()}" for v in ("FAIL", "INVALID", "NOT RUN") if n.get(v)]
    passed = n.get("PASS", 0)
    tone = "pass" if passed == total else ("fail" if passed == 0 else "")
    kit.hero("03", "Verification", "Results",
             f"{passed} of {total} tests <em class='{tone}'>passed</em>.",
             (" · ".join(rest) + ".") if rest else "Every rule met.")
    kit.meta([kit.chip(res.coach, dot=True), kit.chip(res.unit, dot=True),
              kit.chip(" · ".join(STANDARD_NAMES.get(k, k) for k in res.standards), "ice"),
              kit.chip(f"pack: {res.pack or 'none'}", "warn" if res.pack else ""),
              kit.chip(res.run_at.replace("T", " "), mono=True)])
    kit.tiles([{"l": v, "v": n.get(v, 0), "tone": TILE[v][0], "n": TILE[v][1]} for v in ORDER])

    saved = state.last_saved() or {}
    if saved.get("id"):
        kit.note(f"Kept in <b>History</b> as run <b>#{saved['id']}</b> "
                 f"({escape(saved.get('where', ''))}).", "pass", "check")
    elif saved.get("error"):
        kit.note(f"<b>Not kept in History:</b> {escape(saved['error'])}", "warn")
    elif saved.get("skipped"):
        kit.note(f"Not kept in History: {escape(saved['skipped'])}.", "ice")

    if res.assumed:
        kit.note(f"<b>{len(res.assumed)} inputs are assumed</b> (or come from an uploaded card). "
                 "The verdicts show what would happen <i>if</i> those values are right; they are not "
                 "certified test results.", "warn")

    rows = sorted(enumerate(res.rows, 1), key=lambda x: (_group(x[1].standard), x[0]))
    current = None
    for n_test, row in rows:
        g = _group(row.standard)
        if g != current:
            current = g
            std_rows = [r for r in res.rows if _group(r.standard) == g]
            k = Counter(r.verdict for r in std_rows)
            kit.section(f"{g + 1:02d}", row.standard.split(",")[0],
                        f"{len(std_rows)} test{'s' * (len(std_rows) != 1)} · "
                        + " · ".join(f"{k[v]} {v.lower()}" for v in ORDER if k.get(v)))
        kit.html(_test_card(n_test, row))

    st.write("")
    a, b = st.columns([1, 1], gap="small", width=520)
    with a:
        st.download_button("Download the summary (.txt)", res.summary(), file_name="summary.txt",
                           icon=":material/download:", width="stretch")
    with b:
        with st.container(key="ghost_rerun", width="content"):
            st.page_link(pages["inputs"], label="Change the inputs and run again", icon=":material/tune:")
