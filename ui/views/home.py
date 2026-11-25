"""Screen -- Overview: what the facility is, where the project stands, what to open next.

Everything shown is read from the project (coach types, test list, evidence
register, the last run); the hero image is a render of the software's own 3D
view, and ui/static/img/hero.json holds the numbers of that moment.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import streamlit as st

from core import probes
from core.coach_geometry import available_types, build_coach, load_type
from core.suite import RESULTS_DIR, SUITES, UNIT_TESTS
from evidence.registry import Registry
from ui import fmt, kit, state

STATIC = Path(__file__).parents[1] / "static"


@st.cache_data(show_spinner=False)
def _facts() -> dict:
    reg = Registry()
    recs = reg.records()
    status = Counter(str(r.status) for r in recs)
    g = build_coach(load_type("metro_car"))
    tests = set(UNIT_TESTS) | {t for s in SUITES.values() for t in s}
    return {"types": len(available_types()), "tests": len(tests), "values": len(recs),
            "status": dict(status), "assumed": len(reg.list_assumptions()),
            "open": len(reg.list_open_items()),
            "sensors": len(probes.uic553_1(g).probes)}


@st.cache_data(show_spinner=False)
def _hero() -> dict:
    try:
        return json.loads((STATIC / "img" / "hero.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_data(show_spinner=False, ttl=30)
def _saved_run() -> dict | None:
    """The newest run saved under results/ (python -m core.suite saves one)."""
    runs = sorted(p for p in RESULTS_DIR.glob("*") if (p / "results.csv").exists())
    if not runs:
        return None
    folder = runs[-1]
    with (folder / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    stamp = folder.name.split("_")[0]
    when = f"{stamp[6:8]}.{stamp[4:6]}.{stamp[:4]} {stamp[9:11]}:{stamp[11:13]}" if len(stamp) >= 13 else stamp
    return {"when": when, "source": f"saved run · results/{folder.name}",
            "rows": [(r["test"], r["standard"], r["verdict"]) for r in rows]}


def _last_run() -> dict | None:
    res = state.last_result()
    if res is not None:
        return {"when": res.run_at.replace("T", " ")[:16], "source": "this session",
                "rows": [(r.procedure, r.standard, r.verdict) for r in res.rows]}
    return _saved_run()


def _hero_block(h: dict, pages: dict) -> None:
    spec = ""
    if h:
        def meter(v, lo, hi, colour):
            w = max(0.0, min(1.0, (v - lo) / (hi - lo))) * 100
            return f'<div class="meter"><i style="width:{w:.0f}%;background:{colour}"></i></div>'
        spec = (
            '<div class="spec">'
            f'<div class="t"><span>Station stop {h["stop"]}</span><span>{h["time"]} / 25:00</span></div>'
            f'<div class="row"><span>Occupied mean</span><b>{h["occupied_mean_C"]:.1f} °C</b></div>'
            + meter(h["occupied_mean_C"], 20, 32, "#FF8A5C") +
            f'<div class="row"><span>Door zone</span><b>{h["door_zone_C"]:.1f} °C</b></div>'
            + meter(h["door_zone_C"], 20, 32, "#FF5A2E") +
            f'<div class="row"><span>Heat in through the doors</span><b>{h["door_heat_kW"]:.1f} kW</b></div>'
            + meter(h["door_heat_kW"], 0, 40, "#FF5A2E") +
            f'<div class="row"><span>Supply air</span><b>{h["supply_C"]:.1f} °C</b></div>'
            + meter(h["supply_C"], 12, 32, "#7CD5FF") +
            "</div>")
    live = (f'<div class="live"><span><i class="dot"></i>Doors {h.get("doors", "5-8").replace("-", "–")} open</span>'
            f'<span>{h.get("door_exchange_m3s", 0):.2f} m³/s each way, per door</span></div>') if h else ""
    kit.html(
        '<div class="ch-home-layer">'
        f'{live}'
        '<div class="ch-home-text">'
        '<div class="k"><i></i>EOG International · virtual test facility</div>'
        '<h1>Railway HVAC,<br>tested <em>before</em><br><span class="dim">the train exists.</span></h1>'
        '<p>Seven standard tests in a virtual climatic chamber, the air in every cell of the cabin, '
        'and a 3D view of the air itself. Every number is traced to a standard, a datasheet or '
        'a labelled assumption.</p></div></div>')
    with st.container(key="hero_cta", horizontal=True, gap="small"):
        with st.container(key="cta_main", width="content"):
            st.page_link(pages["inputs"], label="Run a virtual test", icon=":material/play_arrow:")
        with st.container(key="cta_ghost", width="content"):
            st.page_link(pages["view3d"], label="Open the 3D air view", icon=":material/view_in_ar:")
    if spec:                       # after the buttons, so a phone shows them first
        kit.html(f'<div class="ch-home-layer">{spec}</div>')


def _stations(facts: dict, last: dict | None, pages: dict) -> list[tuple]:
    """(page key or None, number, title, status line, tone) for the metro line."""
    g = st.session_state.get("designer_geometry")
    coach = (f"{g.name} · {g.ext_length:g} m" if g is not None
             else f"{facts['types']} coach types ready")
    if last:
        n = Counter(v for _, _, v in last["rows"])
        res_line = f"{n.get('PASS', 0)} pass · {n.get('FAIL', 0)} fail · {n.get('INVALID', 0)} invalid"
        res_tone = "alert" if n.get("FAIL") or n.get("INVALID") else "done"
    else:
        res_line, res_tone = "no run yet", ""
    stops = st.session_state.get("stops_result")
    stop_line = (f"worst rise +{stops.metrics()['largest rise at a stop [K]']:.1f} K"
                 if stops is not None else "metro peak hour, 12 stops")
    return [
        ("designer", "01", "Coach designer", coach, "done"),
        ("inputs", "02", "Run a test", f"{facts['tests']} standard tests", "done" if last else ""),
        ("results", "03", "Results", res_line, res_tone),
        ("airflow", "04", "Air distribution", "every air cell, steady", "done"),
        ("stops", "05", "Doors & stops", stop_line, "done" if stops is not None else ""),
        ("sensors", "06", "Sensors", f"{facts['sensors']} points · UIC 553-1", "done"),
        ("view3d", "07", "3D air", "particles, jets, doors", "done"),
        (None, "08", "Report", "planned · step G", "plan"),
    ]


def _line(stations: list[tuple], pages: dict) -> None:
    with st.container(key="line_home"):
        cols = st.columns(len(stations), gap="small")
        for col, (key, no, title, line, tone) in zip(cols, stations):
            with col:
                kit.html(f'<div class="ch-stop {tone}"><span class="pin"></span><span class="no">{no}</span></div>')
                if key:
                    st.page_link(pages[key], label=title)
                else:
                    kit.html(f'<p class="ch-stop-plan">{title}</p>')
                kit.html(f'<div class="ch-stop"><span class="s">{line}</span></div>')


def render() -> None:
    pages = st.session_state["pages"]
    facts, hero, last = _facts(), _hero(), _last_run()

    with st.container(key="hero_home"):
        _hero_block(hero, pages)

    kit.kpis([
        {"l": "Coach types", "v": facts["types"], "n": "metro · suburban · intercity"},
        {"l": "Standard tests", "v": facts["tests"], "n": "UIC 553-1 · EN 13129 · EN 14511-3"},
        {"l": "Traced values", "v": facts["values"], "n": "evidence register"},
        {"l": "Sensor points", "v": facts["sensors"], "n": "UIC 553-1 layout, metro car"},
        {"l": "Assumed values", "v": facts["assumed"], "vtone": "warn",
         "n": "to replace with EOG data", "tone": "warn"},
    ])

    kit.section("01", "The workflow", "From a coach drawing to a verdict, station by station. "
                "Open any station; nothing is lost when you move between them.")
    _line(_stations(facts, last, pages), pages)

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        with st.container(key="card_last"):
            if last:
                n = Counter(v for _, _, v in last["rows"])
                kit.html(f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:1rem">'
                         f'<p class="ch-h">The last virtual test</p><span class="ch-label">{last["source"]}</span></div>'
                         f'<p class="ch-sub">{last["when"]} · {n.get("PASS", 0)} pass, {n.get("FAIL", 0)} fail, '
                         f'{n.get("INVALID", 0)} invalid, {n.get("NOT RUN", 0)} not run</p>')
                kit.table(["Test", "Standard", "Verdict"],
                          [(fmt.NICE_TEST.get(p, p), s, kit.verdict(v)) for p, s, v in last["rows"]])
                with st.container(key="ghost_results", width="content"):
                    st.page_link(pages["results"], label="Open the results", icon=":material/arrow_forward:")
            else:
                kit.heading("The last virtual test", "No run yet: the seven tests take a few seconds.")
                with st.container(key="go_home_run", width="content"):
                    st.page_link(pages["inputs"], label="Run a virtual test", icon=":material/play_arrow:")
    with right:
        with st.container(key="card_evidence"):
            s = facts["status"]
            sourced = s.get("standard", 0) + s.get("literature", 0) + s.get("datasheet", 0)
            assumed = s.get("assumption", 0) + s.get("plot-only assumption", 0)
            kit.heading("Evidence behind the numbers",
                        f"{facts['values']} values, each with its source, clause or page.")
            kit.html(f'<div class="ch-big">{sourced}<span class="ch-muted" style="font-size:.45em;'
                     f'font-family:var(--f-sans);letter-spacing:0"> sourced &nbsp;/&nbsp; {assumed} assumed</span></div>')
            kit.html(kit.provenance({"pass": s.get("standard", 0) + s.get("datasheet", 0),
                                     "ice": s.get("literature", 0), "warn": assumed}))
            kit.html(kit.legend([("var(--pass)", f"standards and datasheets · {s.get('standard', 0) + s.get('datasheet', 0)}"),
                                 ("var(--ice)", f"literature · {s.get('literature', 0)}"),
                                 ("var(--warn)", f"assumed · {assumed}")]))
            kit.note(f"<b>{facts['open']} open items</b> in the register: assumptions to replace and "
                     "sourced values still to confirm on the printed page.", "warn")
