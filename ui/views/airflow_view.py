"""Screen -- Air distribution: where the cool air goes and where it does not.

Coach (type or the designer's coach) + unit card + operating point ->
core.airflow.solve / solve_setpoint -> colour maps, outlet split, unit state.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.airflow import AirModelParams, Conditions, outlet_shares, solve, solve_setpoint
from core.assumptions import apply_pack, load_pack
from core.coach_geometry import available_types, build_coach, load_type
from core.unit import DXUnit, load_unit_card
from ui import airviz, state


@st.cache_data(show_spinner=False)
def _unit(card_id: str):
    reg = apply_pack(load_pack("demo_pack"))
    return DXUnit.from_card(load_unit_card(card_id), reg)


def render() -> None:
    st.title("Air distribution in the cabin")
    st.write("The cabin is split into a grid of air cells: about one per metre along the "
             "coach, left / aisle / right, and floor / occupied zone / upper zone. The model "
             "follows the supply air from every outlet to the return grilles and finds the "
             "temperature, humidity and CO₂ in every cell.")

    c1, c2, c3 = st.columns(3)
    with c1:
        sources = ["Coach type"] + (["From the coach designer"]
                                    if "designer_geometry" in st.session_state else [])
        src = st.radio("Coach", sources, horizontal=True)
        if src == "Coach type":
            types = available_types()
            t = st.selectbox("Type", types, format_func=lambda x: load_type(x).name)
            g = build_coach(load_type(t))
        else:
            g = st.session_state["designer_geometry"]
            st.caption(g.name)
        unit_id = st.selectbox("Unit card (one per roof unit)", state.unit_ids(),
                               index=state.unit_ids().index("demo_roof_unit"))
    with c2:
        T_out = st.slider("Outside temperature, °C", 20.0, 50.0, 40.0, 0.5)
        RH = st.slider("Outside humidity, %", 10, 90, 40) / 100
        solar = st.slider("Sun on the roof, W/m²", 0, 1000, 800, 50)
        side = st.radio("Sun on the", ["left", "right"], horizontal=True)
    with c3:
        occ = st.slider("Passengers on board, % of design", 0, 150, 100, 5) / 100
        mode = st.radio("Unit operation", ["Hold a cabin setpoint", "Full load"])
        sp = st.number_input("Setpoint (occupied mean), °C", 20.0, 30.0, 26.0, 0.5,
                             disabled=mode == "Full load")
        dd = (st.session_state.get("designer_envelope", {})
              if src == "From the coach designer" else {})

    try:
        units = {u.name: _unit(unit_id) for u in g.units}
    except Exception as exc:
        st.error(f"This unit card cannot be used yet: {exc}")
        return
    cond = Conditions(T_out=T_out, RH_out=RH, solar=float(solar), sunny_side=side,
                      occupancy=occ, **dd)
    with st.spinner("Solving the air distribution..."):
        r = (solve(g, units, cond, 1.0) if mode == "Full load"
             else solve_setpoint(g, units, cond, sp))

    met = r.metrics()
    k = st.columns(5)
    k[0].metric("Occupied mean", f"{met['occupied mean temperature [degC]']:.1f} °C")
    k[1].metric("Spread in the cabin", f"{met['occupied spread (max - min) [K]']:.1f} K",
                help="Warmest minus coolest occupied cell")
    k[2].metric("Humidity", f"{met['occupied mean RH [%]']:.0f} %")
    k[3].metric("Max CO₂", f"{met['max CO2 [ppm]']:.0f} ppm")
    k[4].metric("Unit load", f"{met['unit part load [-]'] * 100:.0f} %",
                help="Compressor part load needed (100 % = full capacity)")
    if r.capacity_limited:
        st.error(f"The units cannot hold {sp:g} °C here: at full load the occupied zone "
                 f"averages {met['occupied mean temperature [degC]']:.1f} °C.")

    else:
        for w in r.warnings:
            st.warning(w)

    qty = st.radio("Show", ["T", "RH", "CO2"], horizontal=True,
                   format_func=lambda q: airviz.SCALES[q][0])
    layer = st.radio("Plan layer", [1, 0, 2], horizontal=True,
                     format_func=lambda k: ["Floor", "Occupied zone", "Upper zone"][k])
    fixed = st.toggle("Fixed colour scale (to compare two runs)", value=False,
                      help="Off: colours stretched to this result, so small differences "
                           "show. On: the same scale for every run.")
    rng = None if fixed else airviz.stretch(r, qty)
    st.image(airviz.plan_map(r, qty, layer, rng=rng), width="stretch")
    st.image(airviz.side_map(r, qty, rng=rng), width="stretch")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("How the duct shares the air")
        nu = AirModelParams().duct_nonuniformity[g.duct_type]
        rows = []
        for u in g.units:
            outs = [o for o in g.outlets if o.unit == u.name]
            for o, sh in zip(outs, outlet_shares(g, u.name, nu)):
                rows.append({"x [m]": round((o.x0 + o.x1) / 2, 1), "unit": u.name,
                             "share [%]": sh * 100})
        df = (pd.DataFrame(rows).groupby(["x [m]"], as_index=False)["share [%]"].sum())
        st.bar_chart(df, x="x [m]", y="share [%]", height=220)
        st.caption(f"{g.duct_type.replace('_', ' ')}: duct non-uniformity {nu:g} (outlets far "
                   "from the unit get less air). Typical value, to be calibrated with Ansys.")
    with right:
        st.subheader("Units")
        st.dataframe(pd.DataFrame([{
            "unit": u.name, "supply °C": round(u.supply_T, 1), "return °C": round(u.return_T, 1),
            "load %": round(u.part_load * 100), "coil kW": round(u.coil_total_W / 1e3, 1),
            "fresh m³/h": round(u.m_fresh * 3600 / 1.15)} for u in r.units]),
            hide_index=True, width="stretch")
        st.caption(f"Model checks: energy balance error {r.energy_residual:.1e}, mass "
                   f"balance error {r.mass_residual:.1e} kg/s, {r.iterations} iterations.")

    with st.expander("What this model can and cannot tell you"):
        st.markdown(
            "- **Can:** where the cabin is warmer or cooler, how uneven the duct delivery "
            "is, the effect of one vs two units, sun side, passengers, fresh air and CO₂.\n"
            "- **Cannot (yet):** local air speeds and draughts at a seat, and buoyancy "
            "(cold supply air sinking); the mixing strengths are typical values until the "
            "Ansys coach-bay runs calibrate them. Treat differences between designs as "
            "reliable before absolute values.\n"
            "- Steady state: doors closed, conditions constant. Door openings and "
            "time-varying runs come in Step C.")
