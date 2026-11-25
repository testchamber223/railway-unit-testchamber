"""Screen 05 -- Doors and station stops: the cabin over time.

Coach + unit card + scenario (data/scenarios, editable here) ->
core.transient.simulate (through ui.models, run once per set-up) -> playback,
probe charts, stop-by-stop table.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from core.transient import available_scenarios, load_scenario
from ui import anim, kit, models, setup

KEEP = "session"


@st.cache_data(show_spinner=False)
def _scenarios() -> dict[str, str]:
    return {s: load_scenario(s).name for s in available_scenarios()}


def _lines(df: pd.DataFrame, y_title: str, order: list[str], colors: list[str], height: int = 250,
           zero: bool = False, rule: float | None = None, rule_label: str = ""):
    """Lines of every column against t_min, one fixed colour per series (reads on both themes)."""
    long = df.melt("t_min", var_name="series", value_name="value")
    base = alt.Chart(long).mark_line(strokeWidth=1.8, interpolate="monotone").encode(
        x=alt.X("t_min:Q", title="time [min]", axis=alt.Axis(tickCount=8)),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=zero)),
        color=alt.Color("series:N", scale=alt.Scale(domain=order, range=colors), sort=order,
                        legend=alt.Legend(orient="bottom", title=None, columns=3)),
        tooltip=["series:N", alt.Tooltip("t_min:Q", title="time [min]", format=".1f"),
                 alt.Tooltip("value:Q", format=".2f")])
    ch = base
    if rule is not None:
        ch = base + alt.Chart(pd.DataFrame({"y": [rule], "label": [rule_label]})).mark_rule(
            strokeDash=[5, 4], color=kit.IDLE, strokeWidth=1.2).encode(y="y:Q", tooltip=["label:N"])
    st.altair_chart(kit.style_chart(ch, height), width="stretch")


def render() -> None:
    names = _scenarios()
    ids = list(names)
    hero_slot = st.container()
    sc_id = st.segmented_control("Scenario", ids, format_func=names.get, required=True,
                                 default=models.DEFAULT_SCENARIO if models.DEFAULT_SCENARIO in ids else ids[0],
                                 key="stp_sc", persist_state=KEEP, label_visibility="collapsed")
    base = load_scenario(sc_id)
    kit.meta([kit.chip(base.description)] + ([kit.chip(f"Basis: {base.basis}", "ice")] if base.basis else []))

    d = models.scenario_defaults(base)
    ver_key = f"stp_rows_ver_{sc_id}"
    rows_key = f"stp_rows_{sc_id}"
    rows0 = st.session_state.get(rows_key, models.default_stop_rows(base))
    with st.container(key="deck_stops"):
        with st.form(f"stops_form_{sc_id}", border=False, enter_to_submit=False):
            kit.deck_head("Run set-up", f"scenario · {base.name}")
            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                kit.group("Coach and unit")
                coach_opt = setup.coach_select(f"stp_coach_{sc_id}", default=base.coach_type or models.DEFAULT_COACH)
                unit_id = setup.unit_select("stp_unit")
                control = st.segmented_control("Unit control", ["thermostat", "full"], required=True,
                                               default="thermostat", key="stp_ctl", persist_state=KEEP,
                                               format_func={"thermostat": "Thermostat (unit card)",
                                                            "full": "Full load"}.get)
            with c2:
                kit.group("Outside")
                T_out = st.slider("Outside temperature, °C", 20.0, 50.0, d["T_out"], 0.5,
                                  key=f"stp_T_{sc_id}", persist_state=KEEP)
                RH = st.slider("Outside humidity, %", 10, 90, d["RH_pct"], key=f"stp_RH_{sc_id}",
                               persist_state=KEEP)
                solar = st.slider("Sun, W/m²", 0, 1000, d["solar"], 50, key=f"stp_sun_{sc_id}",
                                  persist_state=KEEP)
            with c3:
                kit.group("Inside and timing")
                sp = st.number_input("Setpoint, °C", 20.0, 30.0, d["sp"], 0.5, key=f"stp_sp_{sc_id}",
                                     persist_state=KEEP)
                dur = st.number_input("Run length, min", 1.0, 240.0, d["dur_min"], 1.0,
                                      key=f"stp_dur_{sc_id}", persist_state=KEEP)
                occ0 = st.number_input("Passengers at the start, % of design", 0, 200, d["occ0_pct"], 5,
                                       key=f"stp_occ0_{sc_id}", persist_state=KEEP)
            with st.expander(f"Timetable · {len(rows0)} stops (edit, add or delete rows)"):
                df = st.data_editor(
                    pd.DataFrame(rows0, columns=models.STOP_COLS), num_rows="dynamic", hide_index=True,
                    width="stretch", key=f"stops_{sc_id}_{st.session_state.get(ver_key, 0)}",
                    column_config={
                        "side": st.column_config.SelectboxColumn(options=["left", "right", "both"],
                                                                 required=True),
                        "open for [s]": st.column_config.NumberColumn(min_value=1, max_value=1800),
                        "passengers after [%]": st.column_config.NumberColumn(
                            min_value=0, max_value=200, help="Empty = no change at this stop")})
            sent = st.form_submit_button("Run the scenario", type="primary", icon=":material/play_arrow:")
    rows = df.to_dict("records")
    if sent:                                   # keep the edited timetable across screens
        st.session_state[rows_key] = rows
        st.session_state[ver_key] = st.session_state.get(ver_key, 0) + 1

    coach = setup.resolve_coach(coach_opt)
    try:
        sc = models.scenario_from(base, T_out, RH, solar, sp, dur, occ0, rows)
        args = (coach.key, coach.g, unit_id, sc, control == "thermostat")
        if models.has_transient(coach.key, unit_id, sc, control == "thermostat", coach.env):
            r = models.transient(*args, env=coach.env)
        else:
            with st.spinner("Simulating the run, second by second…"):
                r = models.transient(*args, env=coach.env)
    except Exception as exc:
        with hero_slot:
            kit.hero("05", "Air", "Doors & stops", "This run <em class='fail'>cannot</em> be made.")
        kit.note(f"<b>The model refused it:</b> {exc}", "fail")
        return
    st.session_state["stops_result"] = r
    st.session_state["stops_key"] = models.transient_key(coach.key, unit_id, sc,
                                                         control == "thermostat", coach.env)
    with hero_slot:
        _hero(r)
    _show(r)


def _hero(r) -> None:
    met = r.metrics()
    rise, rec = met["largest rise at a stop [K]"], met["mean recovery after a stop [s]"]
    if not r.stops:
        kit.hero("05", "Air", "Doors & stops", "Doors closed, <em>no stops</em>.",
                 f"The cabin averages {met['occupied mean, time average [degC]']:.1f} °C over the run.")
        return
    missed = int(met["stops not recovered before the next"])
    dim = (f"Back to within 0.5\u00a0K of before in {rec:.0f}\u00a0s, on average."
           if rec is not None else "The cabin never recovers before the next stop.")
    if missed and rec is not None:
        dim = dim[:-1] + f"; {missed} of {len(r.stops)} stops not recovered in time."
    kit.hero("05", "Air", "Doors & stops",
             f"Each stop costs up to <em class='heat'>+{rise:.1f} K</em>.", dim)


def _show(r) -> None:
    met = r.metrics()
    sp = r.scenario.setpoint
    for w in r.warnings:
        kit.note(w, "warn")
    rec = met["mean recovery after a stop [s]"]
    above = met["time above setpoint + 2 K [%]"]
    kit.kpis([
        {"l": "Occupied mean", "v": f"{met['occupied mean, time average [degC]']:.1f}", "u": "°C",
         "n": "time average over the run"},
        {"l": "Peak occupied mean", "v": f"{met['occupied mean, peak [degC]']:.1f}", "u": "°C",
         "n": f"door zone peak {met['door zone, peak [degC]']:.1f} °C"},
        {"l": "Largest rise at a stop", "v": f"+{met['largest rise at a stop [K]']:.1f}", "u": "K",
         "vtone": "heat", "n": "until the next stop opens"},
        {"l": "Recovery after a stop", "v": "—" if rec is None else f"{rec:.0f}", "u": "" if rec is None else "s",
         "n": "back within 0.5 K of before"},
        {"l": f"Time above {sp + 2:g} °C", "v": f"{above:.0f}", "u": "%", "bar": above / 100,
         "barc": "var(--heat)", "vtone": "warn" if above > 10 else ""},
    ])

    kit.section("01", "Playback", "The cells change colour as the model runs. Press play, drag "
                "the timeline, or switch to CO₂. Heat marks on the timeline are the door openings.")
    fixed = st.toggle("Fixed colour scale (to compare runs)", value=False, key="anim_fixed",
                      persist_state=KEEP)
    with st.container(key="media_anim"):
        st.iframe(anim.html(r, fixed_scale=fixed), height="content",
                  alt=f"Playback of the scenario {r.scenario.name}")

    kit.section("02", "Over time", "The model's own probes, the units and the heat through the doors.")
    s, t_min = r.series, r.t / 60
    names = [u.name for u in r.geometry.units]
    step = max(1, len(t_min) // 400)
    temps = pd.DataFrame({"t_min": t_min, "occupied mean": s["occupied mean [degC]"],
                          "mid-car": s["mid-car aisle (occupied) [degC]"],
                          "door zone": s["door zone (occupied) [degC]"],
                          **{f"return air {x}": s[f"return air {x} [degC]"] for x in names}}).iloc[::step]
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(key="card_temps"):
            kit.heading("Temperatures at the probes", f"dashed: setpoint {sp:g} °C")
            _lines(temps, "°C", ["occupied mean", "mid-car", "door zone"]
                   + [f"return air {x}" for x in names],
                   [kit.ICE, kit.TEAL, kit.HEAT, kit.VIOLET, kit.WARN][:3 + len(names)], 270,
                   rule=sp, rule_label=f"setpoint {sp:g} °C")
    with c2:
        with st.container(key="card_load"):
            kit.heading("Unit capacity and doors", "100 % = full capacity · doors open = 100")
            ld = pd.DataFrame({"t_min": t_min, **{f"capacity {x}": s[f"part load {x} [-]"] * 100
                                                  for x in names},
                               "doors open": s["doors open [-]"] * 100}).iloc[::step]
            _lines(ld, "%", [f"capacity {x}" for x in names] + ["doors open"],
                   [kit.ICE, kit.VIOLET][:len(names)] + [kit.HEAT], 270, zero=True)
    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(key="card_heat"):
            kit.heading("Heat flows", "kW")
            _lines(pd.DataFrame({"t_min": t_min, "coil cooling": s["coil total [kW]"],
                                 "heat in through doors": s["door heat gain [kW]"]}).iloc[::step],
                   "kW", ["coil cooling", "heat in through doors"], [kit.ICE, kit.HEAT], 230, zero=True)
    with c4:
        with st.container(key="card_co2"):
            kit.heading("CO₂", "ppm")
            _lines(pd.DataFrame({"t_min": t_min, "occupied mean": s["CO2 occupied mean [ppm]"],
                                 "highest cell": s["CO2 max [ppm]"]}).iloc[::step],
                   "ppm", ["occupied mean", "highest cell"], [kit.TEAL, kit.WARN], 230)

    if r.stops:
        kit.section("03", "Stop by stop", "Each rise is measured from just before the doors open "
                    "until the next stop opens (or two minutes after they close, if sooner).")
        recs = r.recovery_times()
        rises = r.stop_rises()
        worst = max(range(len(rises)), key=lambda n: rises[n]["rise [K]"]) if rises else -1
        rows = []
        for n, (stp, rs) in enumerate(zip(r.stops, rises)):
            mark = kit.chip("largest", "heat") if n == worst else ""
            rows.append((f"{n + 1:02d}", f"{int(stp.t // 60)}:{int(stp.t % 60):02d}", f"{stp.dwell:g} s",
                         stp.side, f"{rs['before [degC]']:.1f} °C", f"{rs['peak [degC]']:.1f} °C",
                         f"<b>+{rs['rise [K]']:.2f} K</b> {mark}",
                         "not before the next stop" if recs[n] is None else f"{recs[n]:.0f} s"))
        kit.table(["Stop", "Doors open", "Open for", "Side", "Before", "Peak", "Rise", "Recovery"],
                  rows, right=[2, 4, 5, 6, 7], mono=[0, 1, 2, 4, 5, 6, 7], max_height=420)

    kit.html('<div class="ch-meta" style="margin:1rem 0 0">'
             + kit.chip(f"coils delivered {met['cooling delivered by coils [kWh]']:.1f} kWh", mono=True)
             + kit.chip(f"{met['heat in through doors [kWh]']:.2f} kWh in through the doors", "heat", mono=True)
             + kit.chip(f"{met['compressor starts']:.0f} compressor starts", mono=True)
             + kit.chip(f"mean capacity {met['mean part load [-]'] * 100:.0f} %", mono=True)
             + kit.chip(f"energy balance {r.energy_residual:.0e}", "pass", mono=True) + "</div>")

    kit.section("04", "What this model can and cannot tell you")
    kit.cando(
        ["<b>Door exchange:</b> warm outside air in at the top of the door, cool cabin air out at "
         "the bottom (Brown &amp; Solvason, Cd = 0.6), spread about 2 m into the cabin.",
         "<b>Thermostat:</b> the controller type, dead band and minimum on/off times come from the "
         "unit card; it reads the return-air cell (or the cabin mean).",
         "<b>Heat storage:</b> seats, panels and the body store heat (0.2 MJ/K per metre of coach, "
         "typical); this sets how fast the cabin recovers."],
        ["Platform wind, the train's own pressure and passengers walking through the door: real "
         "exchange can be higher.",
         "The door spread, mixing and storage values are typical until the Ansys door-opening case "
         "and a pull-down test calibrate them."])
