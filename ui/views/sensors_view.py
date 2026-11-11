"""Screen -- Sensors: where the measuring points go, why, and what they read.

Coach + unit card + operating point -> core.airflow (steady) -> core.probes
(UIC 553-1 layout) -> readings, UIC-style quantities, evidence per sensor.
If a time run from "Doors and station stops" is in the session for the same
coach, the sensors are also read over time (unit sensor vs passengers).
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import probes as P
from core.airflow import Conditions, solve, solve_setpoint
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.control import ControlParams
from core.unit import DXUnit, load_unit_card
from ui import airviz, state

GROUPS = {
    "C": ("Mean room temperature (Tim)",
          "UIC 553-1 App. C (p. 28): open saloon divided into three equal parts, points on "
          "the diagonal, at 1.1 m (E-012) and 1.7 m (E-126). Tim = mean of the 1.1 m points "
          "(clause 7.2.2). Centre of each third is our reading of Fig. 3 (E-124, to confirm)."),
    "V": ("Vestibules",
          "UIC 553-1 App. C: on the axis between the entrance doors, 0.5 m from them "
          "(E-127), at 1.1 m. Only coaches with vestibules (intercity)."),
    "D": ("Comfort-zone seats",
          "UIC 553-1 App. D (p. 29): the seats next to the entrance and a set near the centre "
          "of the largest saloon, plus a 1.7 m point. App. E names head / shoulder / knee / "
          "foot without heights, so ISO 7726 seated heights are used: ankle 0.1 m (E-128), "
          "abdomen 0.6 m (E-129), head 1.1 m (E-130). Window seat and side: our choice."),
    "S": ("Standing passenger",
          "Our addition for cars with standees (EN 14750-1 layout pending): ISO 7726 standing "
          "heights 0.1 / 1.1 / 1.7 m (E-128, E-131), in the aisle 1 m from mid-car."),
    "U": ("Unit control sensor",
          "Where the unit measures: its return grille (unit card control_sensor = "
          "return_air), or the occupied-zone mean (cabin_mean)."),
    "SUP": ("Supply air", "Unit outlet state from the unit model."),
    "OUT": ("Outside air", "UIC 553-1 7.2.3 (p. 12): 10 cm from the side wall (E-132)."),
}


@st.cache_resource(show_spinner=False)
def _unit(card_id: str):
    card = load_unit_card(card_id)
    return DXUnit.from_card(card, apply_pack(load_pack("demo_pack"))), card


def render() -> None:
    st.title("Sensors")
    st.write("Virtual sensors placed by the rules of the test standard, so every reading can "
             "be traced to a clause. Hover a dot on the maps to see the sensor and its source.")

    c1, c2, c3 = st.columns(3)
    with c1:
        sources = ["Coach type"] + (["From the coach designer"]
                                    if "designer_geometry" in st.session_state else [])
        src = st.radio("Coach", sources, horizontal=True, key="sen_src")
        if src == "Coach type":
            types = available_types()
            t = st.selectbox("Type", types, format_func=lambda x: load_type(x).name,
                             key="sen_type")
            g = build_coach(load_type(t))
            env = {}
        else:
            g = st.session_state["designer_geometry"]
            env = st.session_state.get("designer_envelope", {})
            st.caption(g.name)
        ids = state.unit_ids()
        unit_id = st.selectbox("Unit card (one per roof unit)", ids, key="sen_unit",
                               index=ids.index("demo_roof_unit") if "demo_roof_unit" in ids
                               else 0)
    with c2:
        T_out = st.slider("Outside temperature, °C", 20.0, 50.0, 40.0, 0.5, key="sen_T")
        RH = st.slider("Outside humidity, %", 10, 90, 40, key="sen_RH") / 100
        solar = st.slider("Sun, W/m²", 0, 1000, 800, 50, key="sen_sun")
        side = st.radio("Sun on the", ["left", "right"], horizontal=True, key="sen_side")
    with c3:
        occ = st.slider("Passengers, % of design", 0, 150, 100, 5, key="sen_occ") / 100
        mode = st.radio("Unit operation", ["Hold a cabin setpoint", "Full load"],
                        key="sen_mode")
        sp = st.number_input("Setpoint (occupied mean), °C", 20.0, 30.0, 26.0, 0.5,
                             key="sen_sp", disabled=mode == "Full load")

    unit, card = _unit(unit_id)
    sensor = ControlParams.from_card(card).sensor
    units = {u.name: unit for u in g.units}
    cond = Conditions(T_out=T_out, RH_out=RH, solar=float(solar), sunny_side=side,
                      occupancy=occ, **env)
    with st.spinner("Solving the air distribution..."):
        r = (solve(g, units, cond, 1.0) if mode == "Full load"
             else solve_setpoint(g, units, cond, sp))
    layout = P.uic553_1(g, control_sensor=sensor)
    rows = P.read_steady(layout, r)
    read = {row["probe"]: row["T [degC]"] for row in rows}
    met = P.metrics(layout, read)

    st.caption(f"Layout: {P.LAYOUTS['uic553_1']}. Pending: "
               + "; ".join(P.PENDING_LAYOUTS.values()) + ".")
    k = st.columns(4)
    k[0].metric("Tim (UIC 553-1, 1.1 m)",
                f"{met['Tim, mean room temperature at 1.1 m [degC]']:.1f} °C",
                help="Mean of the App. C points at 1.1 m above the floor (clause 7.2.2)")
    k[1].metric("Spread of the 1.1 m points", f"{met['spread of the 1.1 m points [K]']:.1f} K",
                help="Warmest minus coolest sensor at 1.1 m (C, V and seated-head points)")
    u_keys = [x for x in met if x.startswith("U-") and x.endswith("minus Tim [K]")]
    if u_keys:
        worst = max(u_keys, key=lambda x: abs(met[x]))
        k[2].metric("Unit sensor vs Tim", f"{met[worst]:+.1f} K",
                    help="What the unit's own sensor reads minus what the passengers' "
                         f"measuring points average ({worst.split(' minus')[0]})")
    hk = [x for x in met if "head - ankle" in x]
    if hk:
        worst = max(hk, key=lambda x: abs(met[x]))
        k[3].metric("Head minus ankle", f"{met[worst]:+.1f} K",
                    help=f"{worst}. Negative = feet warmer than head. With three layers this "
                         "depends on how far the cold jets fall (jet reach, to calibrate).")

    st.image(airviz.plan_map(r, "T", 1, rng=airviz.stretch(r, "T"), probes=layout.probes),
             width="stretch")
    st.image(airviz.side_map(r, "T", rng=airviz.stretch(r, "T"), probes=layout.probes),
             width="stretch")
    st.caption("Plan shows the occupied zone (0.5-1.7 m); each dot reads the model at its own "
               "height. Colours: C black, V purple, D pink, S green, U amber, OUT grey.")

    st.subheader("Every sensor, its reading and its source")
    df = pd.DataFrame(rows)
    df["T [degC]"] = df["T [degC]"].round(2)
    df["RH [%]"] = df["RH [%]"].round(0)
    df["CO2 [ppm]"] = df["CO2 [ppm]"].round(0)
    st.dataframe(df.drop(columns=["group"]), hide_index=True, width="stretch", height=420)

    with st.expander("Why each sensor is where it is", expanded=True):
        present = {p.group for p in layout.probes}
        for gkey, (title, why) in GROUPS.items():
            if gkey in present:
                st.markdown(f"**{gkey} · {title}.** {why}")
        for nt in layout.not_placed:
            st.markdown(f"**Not placed.** {nt}")
        st.markdown("**How a sensor reads the model.** Along the coach: linear between cell "
                    "centres. Across: the third (left / aisle / right) it is in. In height: "
                    "linear between layer centres (0.25 m, 1.1 m, upper-layer centre). So "
                    "differences between 0.1 m and 1.1 m are only as good as the three-layer "
                    "model; finer vertical detail needs CFD (step F).")

    _over_time(g, layout)


def _over_time(g, layout) -> None:
    res = st.session_state.get("stops_result")
    st.subheader("Over time: what the unit sees vs what passengers feel")
    if res is None or res.geometry.name != g.name or \
            abs(res.geometry.ext_length - g.ext_length) > 1e-9:
        st.info("Run a scenario for this coach on **Doors and station stops**, then come back "
                "here: the same sensors are read over the whole run.")
        return
    t, series = P.read_transient(layout, res)
    tim = np.mean([series[p.name] for p in layout.group("C") if p.name.endswith("a")], axis=0)
    data = {"t_min": t / 60, "Tim (passengers, 1.1 m)": tim}
    for p in layout.group("U"):
        data[f"{p.name} (unit sensor)"] = series[p.name]
    for name in ("D1-head", "S-head"):
        if name in series:
            data[name] = series[name]
    data["setpoint"] = res.scenario.setpoint
    long = pd.DataFrame(data).melt("t_min", var_name="sensor", value_name="T")
    ch = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X("t_min:Q", title="time [min]"),
        y=alt.Y("T:Q", title="°C", scale=alt.Scale(zero=False)),
        color=alt.Color("sensor:N", legend=alt.Legend(orient="bottom", title=None, columns=3)))
    st.altair_chart(ch.properties(height=300), width="stretch")
    gap = {p.name: float(np.mean(series[p.name] - tim)) for p in layout.group("U")}
    st.caption(f"Scenario: {res.scenario.name}. Mean unit-sensor minus Tim over the run: "
               + ", ".join(f"{k} {v:+.2f} K" for k, v in gap.items())
               + ". A positive value means the unit thinks the cabin is warmer than the "
               "passengers' points say, so it cools more than needed; negative, less.")
