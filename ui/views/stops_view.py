"""Screen -- Doors and station stops: the cabin over time.

Coach + unit card + scenario (data/scenarios, editable here) ->
core.transient.simulate -> animation, probe charts, per-stop table.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.control import ControlParams
from core.transient import Scenario, available_scenarios, load_scenario, simulate
from core.unit import DXUnit, load_unit_card
from ui import anim, state


@st.cache_resource(show_spinner=False)
def _unit(card_id: str):
    card = load_unit_card(card_id)
    return DXUnit.from_card(card, apply_pack(load_pack("demo_pack"))), card


def _stops_editor(sc: Scenario) -> pd.DataFrame:
    rows = [{"doors open at [min]": round(s.t / 60, 2), "open for [s]": s.dwell,
             "side": s.side,
             "passengers after [%]": None if s.occupancy_after is None
             else round(s.occupancy_after * 100)} for s in sc.all_stops()]
    df = pd.DataFrame(rows, columns=["doors open at [min]", "open for [s]", "side",
                                     "passengers after [%]"])
    return st.data_editor(
        df, num_rows="dynamic", hide_index=True, width="stretch", key=f"stops_{sc.name}",
        column_config={
            "side": st.column_config.SelectboxColumn(options=["left", "right", "both"],
                                                     required=True),
            "open for [s]": st.column_config.NumberColumn(min_value=1, max_value=1800),
            "passengers after [%]": st.column_config.NumberColumn(
                min_value=0, max_value=200, help="Empty = no change at this stop")})


def _lines(df: pd.DataFrame, y_title: str, height: int = 260, zero: bool = False):
    """Line chart of every column against 'time [min]' (y axis not forced to 0)."""
    # Vega-Lite reads "[...]" in a field name as an index, so use plain names
    long = df.rename(columns={"time [min]": "t_min"}).melt(
        "t_min", var_name="series", value_name="value")
    ch = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("t_min:Q", title="time [min]"),
        y=alt.Y("value:Q", title=y_title, scale=alt.Scale(zero=zero)),
        color=alt.Color("series:N", legend=alt.Legend(orient="bottom", title=None,
                                                      columns=3)),
        tooltip=["series:N", alt.Tooltip("t_min:Q", title="time [min]", format=".1f"),
                 alt.Tooltip("value:Q", format=".2f")])
    st.altair_chart(ch.properties(height=height), width="stretch")


def render() -> None:
    st.title("Doors and station stops")
    st.write("The cabin over time: the doors open at each station, hot outside air comes "
             "in, passengers get on and off, and the unit's thermostat reacts. Start from a "
             "scenario, change anything, and press **Run**.")

    c1, c2, c3 = st.columns(3)
    with c1:
        sc_id = st.selectbox("Scenario", available_scenarios(),
                             format_func=lambda x: load_scenario(x).name)
        base = load_scenario(sc_id)
        st.caption(base.description)
        if base.basis:
            st.caption(f"**Basis:** {base.basis}")
    with c2:
        sources = ["Coach type"] + (["From the coach designer"]
                                    if "designer_geometry" in st.session_state else [])
        src = st.radio("Coach", sources, horizontal=True)
        if src == "Coach type":
            types = available_types()
            t = st.selectbox("Type", types, format_func=lambda x: load_type(x).name,
                             index=types.index(base.coach_type) if base.coach_type in types
                             else 0)
            g = build_coach(load_type(t))
            env = {}
        else:
            g = st.session_state["designer_geometry"]
            env = st.session_state.get("designer_envelope", {})
            st.caption(g.name)
        ids = state.unit_ids()
        unit_id = st.selectbox("Unit card (one per roof unit)", ids,
                               index=ids.index("demo_roof_unit") if "demo_roof_unit" in ids
                               else 0)
        control = st.radio("Unit control", ["Thermostat from the unit card", "Full load"],
                           horizontal=True)
    with c3:
        T_out = st.slider("Outside temperature, °C", 20.0, 50.0, base.outside.T_out, 0.5)
        RH = st.slider("Outside humidity, %", 10, 90, round(base.outside.RH_out * 100)) / 100
        solar = st.slider("Sun, W/m²", 0, 1000, int(base.outside.solar), 50)
        sp = st.number_input("Setpoint, °C", 20.0, 30.0, base.setpoint, 0.5)

    with st.expander("Stops (edit the timetable)", expanded=False):
        a, b = st.columns([1, 3])
        dur = a.number_input("Run length, min", 1.0, 240.0, base.duration_s / 60, 1.0)
        occ0 = a.number_input("Passengers at the start, % of design", 0, 200,
                              round(base.initial_occupancy * 100), 5)
        with b:
            df = _stops_editor(base)

    try:
        stops = [{"t": float(r["doors open at [min]"]) * 60, "dwell": float(r["open for [s]"]),
                  "side": r["side"],
                  "occupancy_after": None if pd.isna(r["passengers after [%]"])
                  else float(r["passengers after [%]"]) / 100}
                 for _, r in df.dropna(subset=["doors open at [min]", "open for [s]",
                                               "side"]).iterrows()]
        sc = Scenario.model_validate({
            **base.model_dump(exclude={"stops", "pattern", "outside", "setpoint",
                                       "duration_s", "initial_occupancy"}),
            "outside": {**base.outside.model_dump(), "T_out": T_out, "RH_out": RH,
                        "solar": float(solar)},
            "setpoint": sp, "duration_s": dur * 60, "initial_occupancy": occ0 / 100,
            "stops": stops})
        unit, card = _unit(unit_id)
        controls = (None if control == "Full load"
                    else {u.name: ControlParams.from_card(card) for u in g.units})
    except Exception as exc:
        st.error(f"Cannot run this set-up: {exc}")
        return

    key = (repr(sc.model_dump()), g.name, g.type_id, len(g.doors), g.ext_length, unit_id,
           control, repr(env))
    if st.button("Run", type="primary", width="stretch") or \
            st.session_state.get("stops_key") == key:
        if st.session_state.get("stops_key") != key:
            with st.spinner("Simulating the run (a few seconds)..."):
                try:
                    r = simulate(g, {u.name: unit for u in g.units}, sc, controls=controls,
                                 part_load=None if controls else 1.0, envelope=env)
                except Exception as exc:
                    st.error(f"The run failed: {exc}")
                    return
            st.session_state["stops_result"], st.session_state["stops_key"] = r, key
        _show(st.session_state["stops_result"])
    elif "stops_result" in st.session_state:
        st.info("Inputs changed: press **Run** to update.")


def _show(r) -> None:
    met = r.metrics()
    sp = r.scenario.setpoint
    for w in r.warnings:
        st.warning(w)
    k = st.columns(5)
    k[0].metric("Occupied mean (average)", f"{met['occupied mean, time average [degC]']:.1f} °C")
    k[1].metric("Peak occupied mean", f"{met['occupied mean, peak [degC]']:.1f} °C")
    k[2].metric("Largest rise at a stop", f"{met['largest rise at a stop [K]']:.1f} K")
    rec = met["mean recovery after a stop [s]"]
    k[3].metric("Recovery after a stop", "-" if rec is None else f"{rec:.0f} s",
                help="Time after the doors close until the occupied mean is back within "
                     "0.5 K of its value before they opened")
    k[4].metric(f"Time above {sp + 2:g} °C", f"{met['time above setpoint + 2 K [%]']:.0f} %")

    st.subheader("Animation")
    fixed = st.toggle("Fixed colour scale (to compare runs)", value=False, key="anim_fixed")
    page, h = anim.html(r, fixed_scale=fixed), int(anim.layout_height(r)) + 60
    if hasattr(st, "iframe"):          # Streamlit >= 1.5x
        st.iframe(page, height=h)
    else:
        components.html(page, height=h, scrolling=False)

    s, t_min = r.series, r.t / 60
    names = [u.name for u in r.geometry.units]
    temps = pd.DataFrame({"time [min]": t_min,
                          "occupied mean": s["occupied mean [degC]"],
                          "door zone": s["door zone (occupied) [degC]"],
                          "mid-car": s["mid-car aisle (occupied) [degC]"],
                          **{f"return air {x}": s[f"return air {x} [degC]"] for x in names},
                          "setpoint": sp}).iloc[::5]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Temperatures at the probes**")
        _lines(temps, "°C", 280)
    with c2:
        st.markdown("**Unit capacity and doors**")
        ld = pd.DataFrame({"time [min]": t_min,
                           **{f"capacity {x} [%]": s[f"part load {x} [-]"] * 100
                              for x in names},
                           "doors open": s["doors open [-]"] * 100}).iloc[::5]
        _lines(ld, "%", 280, zero=True)
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Heat flows**")
        _lines(pd.DataFrame({"time [min]": t_min, "coil cooling": s["coil total [kW]"],
                             "heat in through doors": s["door heat gain [kW]"]}).iloc[::5],
               "kW", 240, zero=True)
    with c4:
        st.markdown("**CO₂**")
        _lines(pd.DataFrame({"time [min]": t_min, "occupied mean": s["CO2 occupied mean [ppm]"],
                             "highest cell": s["CO2 max [ppm]"]}).iloc[::5], "ppm", 240)

    if r.stops:
        st.subheader("Stop by stop")
        rec = r.recovery_times()
        occ = s["occupied mean [degC]"]
        rows = []
        for n, stp in enumerate(r.stops):
            i0 = max(0, int(stp.t / r.scenario.dt_s) - 1)
            i1 = min(len(occ) - 1, int((stp.t + stp.dwell + 120) / r.scenario.dt_s))
            rows.append({"stop": n + 1, "doors open at": f"{int(stp.t // 60)}:"
                         f"{int(stp.t % 60):02d}", "open [s]": stp.dwell, "side": stp.side,
                         "before [°C]": round(float(occ[i0]), 1),
                         "peak [°C]": round(float(occ[i0:i1 + 1].max()), 1),
                         "recovery [s]": "not before next stop" if rec[n] is None
                         else round(rec[n])})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(f"Run totals: coils delivered {met['cooling delivered by coils [kWh]']:.1f} kWh, "
               f"{met['heat in through doors [kWh]']:.2f} kWh came in through the doors, "
               f"{met['compressor starts']:.0f} compressor starts, mean capacity "
               f"{met['mean part load [-]'] * 100:.0f} %. Energy balance error "
               f"{r.energy_residual:.0e}.")

    with st.expander("What this model can and cannot tell you"):
        st.markdown(
            "- **Door exchange:** warm outside air in at the top of the door, cool cabin air "
            "out at the bottom (Brown & Solvason, Cd = 0.6), spread about 2 m into the cabin. "
            "Platform wind, the train's own pressure and passengers walking through the door "
            "are **not** included, so real exchange can be higher.\n"
            "- **Thermostat:** the controller type, dead band and minimum on/off times come "
            "from the unit card; it reads the return-air cell (or the cabin mean).\n"
            "- **Heat storage:** seats, panels and the body store heat (0.2 MJ/K per metre "
            "of coach, typical). This sets how fast the cabin recovers.\n"
            "- The door spread, mixing and storage values are typical until the Ansys "
            "door-opening case and a pull-down test calibrate them.")
