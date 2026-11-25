"""Screen 07 -- 3D air view (step E): the coach, its air and its sensors in 3D.

A run of the models (a station-stop scenario from core.transient, or a steady
state from core.airflow, both through ui.models) -> ui.scene3d packs the
model's own numbers -> the browser draws them (ui/assets/viewer3d.js,
three.js). No physics lives here.
"""

from __future__ import annotations

import streamlit as st

from core.transient import available_scenarios, load_scenario
from ui import kit, models, scene3d, setup

HEIGHT = 860
KEEP = "session"
SOURCES = {"last": "The run on Doors & stops", "scenario": "A scenario",
           "steady": "Steady state, doors closed"}
FONTS = ("<style>"
         "@font-face{font-family:'Geist';src:url('app/static/fonts/geist.woff2') format('woff2');font-weight:100 900}"
         "@font-face{font-family:'Geist Mono';src:url('app/static/fonts/geist-mono.woff2') format('woff2');font-weight:100 900}"
         "@font-face{font-family:'Unbounded';src:url('app/static/fonts/unbounded.woff2') format('woff2');font-weight:200 900}"
         "</style>")


@st.cache_data(show_spinner=False)
def _scenarios() -> dict[str, str]:
    return {s: load_scenario(s).name for s in available_scenarios()}


def _scenario_form():
    names = _scenarios()
    ids = list(names)
    with st.container(key="deck_3d"):
        with st.form("view3d_form", border=False, enter_to_submit=False):
            kit.deck_head("Scenario", "the same runs as Doors & stops")
            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                sc_id = st.selectbox("Scenario", ids, format_func=names.get, key="v3_sc",
                                     persist_state=KEEP,
                                     index=ids.index(models.DEFAULT_SCENARIO) if models.DEFAULT_SCENARIO in ids else 0)
                control = st.segmented_control("Unit control", ["thermostat", "full"], required=True,
                                               default="thermostat", key="v3_ctl", persist_state=KEEP,
                                               format_func={"thermostat": "Thermostat (unit card)",
                                                            "full": "Full load"}.get)
            base = load_scenario(sc_id)
            d = models.scenario_defaults(base)
            with c2:
                coach_opt = setup.coach_select("v3_coach", default=base.coach_type or models.DEFAULT_COACH)
                unit_id = setup.unit_select("v3_unit")
            with c3:
                T_out = st.slider("Outside temperature, °C", 20.0, 50.0, d["T_out"], 0.5,
                                  key=f"v3_T_{sc_id}", persist_state=KEEP)
                sp = st.number_input("Setpoint, °C", 20.0, 30.0, d["sp"], 0.5, key=f"v3_sp_{sc_id}",
                                     persist_state=KEEP)
            st.form_submit_button("Show in 3D", type="primary", icon=":material/view_in_ar:")
    sc = models.scenario_from(base, T_out, d["RH_pct"], d["solar"], sp, d["dur_min"], d["occ0_pct"],
                              models.default_stop_rows(base))
    return setup.resolve_coach(coach_opt), unit_id, sc, control == "thermostat"


def render() -> None:
    hero_slot = st.container()
    options = (["last"] if "stops_result" in st.session_state else []) + ["scenario", "steady"]
    if st.session_state.get("v3_src") not in options:
        st.session_state.pop("v3_src", None)
    a, b = st.columns([2.2, 1], vertical_alignment="bottom", gap="large")
    with a:
        src = st.segmented_control("What to show", options, format_func=SOURCES.get, required=True,
                                   default=options[0], key="v3_src", persist_state=KEEP)
    with b:
        n_part = st.segmented_control("Air parcels", [2000, 5000, 8000], required=True, default=5000,
                                      key="v3_n", persist_state=KEEP, format_func=lambda n: f"{n:,}",
                                      help="More parcels = finer picture, more work for the browser")

    try:
        if src == "last":
            r = st.session_state["stops_result"]
            if r.model is None:
                kit.note("That run was made by an older version: run it again on Doors &amp; stops.", "warn")
                return
            key = ("last", st.session_state.get("stops_key"), n_part)
            what = f"{r.scenario.name}: {len(r.stops)} stop{'s' * (len(r.stops) != 1)}"
            page = models.page(key, lambda: scene3d.html(scene3d.from_transient(r, n_target=n_part),
                                                         height_px=HEIGHT))
        elif src == "scenario":
            with st.expander("Change the scenario, coach or unit", expanded=False):
                coach, unit_id, sc, thermo = _scenario_form()
            tkey = models.transient_key(coach.key, unit_id, sc, thermo, coach.env)
            if models.has_transient(coach.key, unit_id, sc, thermo, coach.env):
                r = models.transient(coach.key, coach.g, unit_id, sc, thermo, env=coach.env)
            else:
                with st.spinner("Simulating the run, second by second…"):
                    r = models.transient(coach.key, coach.g, unit_id, sc, thermo, env=coach.env)
            what = f"{r.scenario.name}: {len(r.stops)} stop{'s' * (len(r.stops) != 1)}"
            page = models.page((tkey, n_part), lambda: scene3d.html(
                scene3d.from_transient(r, n_target=n_part), height_px=HEIGHT))
        else:
            with st.expander("Change the operating point", expanded=False):
                s = setup.steady_form("Operating point", "Show in 3D")
            if s.cached():
                r = s.solve()
            else:
                with st.spinner("Solving the air in every cell…"):
                    r = s.solve()
            if s.hold and r.capacity_limited:
                kit.note(f"The units cannot hold {s.sp:g} °C here; the view shows full load.", "warn")
            held = s.hold and not r.capacity_limited
            units = {u.name: models.unit(s.unit_id)[0] for u in s.coach.g.units}
            what = f"steady state, {s.T_out:g} °C outside, doors closed"
            page = models.page((models.steady_key(s.coach.key, s.unit_id, s.T_out, s.RH, s.solar, s.side,
                                                  s.occ, s.hold, s.sp, s.coach.env), n_part),
                               lambda: scene3d.html(scene3d.from_steady(
                                   r, units, n_target=n_part, setpoint=s.sp if held else None),
                                   height_px=HEIGHT))
    except Exception as exc:
        with hero_slot:
            kit.hero("07", "Air", "3D air", "This view <em class='fail'>cannot</em> be built.")
        kit.note(f"<b>The model refused it:</b> {exc}", "fail")
        return

    with hero_slot:
        kit.hero("07", "Air", "3D air", "See the <em>air</em> itself.",
                 f"{n_part:,} air parcels, moved by the model’s own flows.")
        kit.meta([kit.chip(what[0].upper() + what[1:], "ice", dot=True)])

    with st.container(key="media_3d"):
        st.iframe(page.replace("<style>", FONTS + "<style>", 1), height=HEIGHT + 4,
                  alt="3D view of the coach and its air")

    a, b = st.columns([1, 2], vertical_alignment="center")
    with a:
        st.download_button("Download this 3D view", page, file_name="coach_3d_air_view.html",
                           mime="text/html", icon=":material/download:", width="stretch",
                           help="One HTML file, works offline in any browser")
    with b:
        kit.html('<p class="ch-sub" style="margin:0">Every colour and every movement is a number from '
                 'the models; the panel <b>ⓘ What you see</b> in the view says where each one comes '
                 'from.</p>')

    kit.section("01", "How to use the view")
    tips = [
        ("Mouse", "Drag to turn, right-drag (or Shift + drag) to move, wheel to zoom, double-click "
                  "to zoom to that point. In the Inside view: drag to look around, wheel to walk."),
        ("Views", "3D, Top (roof hidden), Side, Section (the coach cut at the ‘Across the coach’ "
                  "slider), Door (the first open door), Inside (eye level)."),
        ("Slices", "The horizontal slice has buttons for the UIC 553-1 / ISO 7726 measuring heights "
                   "(0.1, 0.6, 1.1, 1.7 m). Model cells shows the raw cell values without "
                   "interpolation."),
        ("Particles", "Colour by the temperature each parcel carries, by where it came from (unit 1, "
                      "unit 2, a door) or by its age. They move at their true speed; the timeline "
                      "speed only fast-forwards the run."),
        ("Checks (live)", "The flow field's mass balance, the particle count and how evenly they "
                          "stay spread: the particles must stay spread like the air mass, which shows "
                          "the animation conserves air like the model."),
        ("Image", "Saves the 3D picture as a PNG."),
    ]
    kit.html('<div class="ch-why">' + "".join(
        f'<div><div class="g"><i style="background:var(--ice)"></i>{t}</div><p>{x}</p></div>'
        for t, x in tips) + "</div>")
