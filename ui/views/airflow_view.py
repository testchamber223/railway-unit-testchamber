"""Screen 04 -- Air distribution: where the cool air goes and where it does not.

Coach (type or the designer's coach) + unit card + operating point ->
core.airflow.solve / solve_setpoint (through ui.models, solved once per set-up)
-> colour maps, outlet split, unit state.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from core.airflow import AirModelParams, outlet_shares
from ui import airviz, kit, setup

KEEP = "session"
Q_NAMES = {"T": "Temperature", "RH": "Humidity", "CO2": "CO₂"}


def _hero(s: setup.Steady, r) -> None:
    met = r.metrics()
    occ, spread = met["occupied mean temperature [degC]"], met["occupied spread (max - min) [K]"]
    load = met["unit part load [-]"] * 100
    if r.capacity_limited:
        st_, dim = (f"The units <em class='heat'>cannot</em> hold {s.sp:g}\u00a0°C.",
                    f"At full load the occupied zone averages {occ:.1f}\u00a0°C.")
    elif s.hold:
        st_, dim = (f"The cabin holds <em>{occ:.1f}\u00a0°C</em>.",
                    f"Units at {load:.0f}\u00a0%, {spread:.1f}\u00a0K across the occupied zone.")
    else:
        st_, dim = (f"Full load gives <em>{occ:.1f}\u00a0°C</em>.",
                    f"{spread:.1f}\u00a0K across the occupied zone.")
    kit.hero("04", "Air", "Air distribution", st_, dim)


@st.fragment
def _maps(r) -> None:
    """Colour maps; switching what they show re-draws only this part."""
    a, b, c = st.columns([1.1, 1.4, 1], vertical_alignment="bottom", gap="medium")
    with a:
        q = st.segmented_control("Show", list(Q_NAMES), format_func=Q_NAMES.get, required=True,
                                 default="T", key="air_q", persist_state=KEEP)
    with b:
        layer = st.segmented_control("Plan layer", [0, 1, 2], required=True, default=1,
                                     key="air_layer", persist_state=KEEP,
                                     format_func=["Floor", "Occupied zone", "Upper zone"].__getitem__)
    with c:
        fixed = st.toggle("Fixed colour scale", value=False, key="air_fixed", persist_state=KEEP,
                          help="Off: colours stretched to this result, so small differences show. "
                               "On: the same scale for every run, to compare two runs.")
    rng = None if fixed else airviz.stretch(r, q)
    kit.figure(airviz.plan_map(r, q, layer, rng=rng), f"Plan · {airviz.LAYERS[layer]}",
               "units dashed · doors orange · windows blue")
    kit.figure(airviz.side_map(r, q, rng=rng), "Side section · mean across the width",
               "height drawn ×1.6 · blue ticks = supply per metre",
               foot=airviz.colorbar(q, rng) + kit.legend(
                   [("var(--heat)", "doors"), ("var(--ice)", "windows · supply"),
                    ("color-mix(in srgb,currentColor 55%,transparent)", "roof units")]))


def _duct_chart(g) -> None:
    nu = AirModelParams().duct_nonuniformity[g.duct_type]
    rows = []
    for u in g.units:
        outs = [o for o in g.outlets if o.unit == u.name]
        for o, sh in zip(outs, outlet_shares(g, u.name, nu)):
            rows.append({"x": round((o.x0 + o.x1) / 2, 1), "unit": u.name, "share": sh * 100})
    df = pd.DataFrame(rows).groupby(["x", "unit"], as_index=False)["share"].sum()
    names = [u.name for u in g.units]
    ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, size=9).encode(
        x=alt.X("x:Q", title="position along the coach [m]", scale=alt.Scale(domain=[0, g.ext_length])),
        y=alt.Y("share:Q", title="share of the unit's air [%]"),
        color=alt.Color("unit:N", scale=alt.Scale(domain=names, range=[kit.ICE, kit.VIOLET][:len(names)]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("x:Q", title="x [m]"), "unit:N",
                 alt.Tooltip("share:Q", title="share [%]", format=".1f")])
    st.altair_chart(kit.style_chart(ch, 230), width="stretch")
    kit.html(f'<p class="ch-sub" style="margin-top:.3rem">{g.duct_type.replace("_", " ")}: duct '
             f'non-uniformity {nu:g} (outlets far from the unit get less air). Typical value, to be '
             'calibrated with Ansys.</p>')


def render() -> None:
    hero_slot = st.container()
    s = setup.steady_form("Operating point", "Solve the air distribution")
    try:
        if s.cached():
            r = s.solve()
        else:
            with st.spinner("Solving the air in every cell…"):
                r = s.solve()
    except Exception as exc:
        with hero_slot:
            kit.hero("04", "Air", "Air distribution", "This set-up <em class='fail'>cannot</em> be solved.")
        kit.note(f"<b>The model refused it:</b> {exc}", "fail")
        return
    with hero_slot:
        _hero(s, r)

    met = r.metrics()
    co2 = met["max CO2 [ppm]"]
    load = met["unit part load [-]"]
    kit.kpis([
        {"l": "Occupied mean", "v": f"{met['occupied mean temperature [degC]']:.1f}", "u": "°C",
         "n": f"setpoint {s.sp:g} °C" if s.hold else "full load", "vtone": "heat" if r.capacity_limited else ""},
        {"l": "Spread in the cabin", "v": f"{met['occupied spread (max - min) [K]']:.1f}", "u": "K",
         "n": f"{met['coolest occupied cell [degC]']:.1f} to {met['warmest occupied cell [degC]']:.1f} °C"},
        {"l": "Humidity", "v": f"{met['occupied mean RH [%]']:.0f}", "u": "% RH", "n": "occupied mean"},
        {"l": "Highest CO₂", "v": f"{co2:,.0f}", "u": "ppm", "n": "highest cell in the cabin",
         "vtone": "warn" if co2 > 1500 else ""},
        {"l": "Unit load", "v": f"{load * 100:.0f}", "u": "%", "bar": load,
         "barc": "var(--heat)" if load >= 0.999 else "var(--ice)", "n": "compressor part load"},
        {"l": "Supply air", "v": f"{met['supply temperature [degC]']:.1f}", "u": "°C",
         "n": f"{met['coil total capacity [kW]']:.1f} kW at the coils", "vtone": "ice"},
    ])
    if r.capacity_limited:
        kit.note(f"<b>The units cannot hold {s.sp:g} °C here.</b> At full load the occupied zone "
                 f"averages {met['occupied mean temperature [degC]']:.1f} °C.", "fail")
    else:
        for w in r.warnings:
            kit.note(w, "warn")

    kit.section("01", "Where the air is warm, humid or stale",
                f"{s.coach.label} · {s.T_out:g} °C outside · sun {s.solar:g} W/m² on the {s.side} · "
                f"{s.occ * 100:.0f} % passengers. Hover a cell for its value.")
    _maps(r)

    kit.section("02", "Duct and units", "How the duct shares each unit's air along the coach, and "
                "the state of each unit.")
    left, right = st.columns([3, 2], gap="large")
    g = r.geometry
    with left:
        with st.container(key="card_duct"):
            kit.heading("How the duct shares the air")
            _duct_chart(g)
    with right:
        with st.container(key="card_units"):
            kit.heading("Units", "supply and return air, compressor load, coil and fresh air")
            kit.table(["Unit", "Supply", "Return", "Load", "Coil", "Fresh air"],
                      [(u.name, f"{u.supply_T:.1f} °C", f"{u.return_T:.1f} °C",
                        f"{u.part_load * 100:.0f} %", f"{u.coil_total_W / 1e3:.1f} kW",
                        f"{u.m_fresh * 3600 / 1.15:,.0f} m³/h") for u in r.units],
                      right=[1, 2, 3, 4, 5], mono=[1, 2, 3, 4, 5])
            kit.html('<div class="ch-meta" style="margin:.9rem 0 0">'
                     + kit.chip(f"energy balance {r.energy_residual:.1e}", "pass", mono=True)
                     + kit.chip(f"mass balance {r.mass_residual:.1e} kg/s", "pass", mono=True)
                     + kit.chip(f"{r.iterations} iterations", mono=True) + "</div>")

    kit.section("03", "What this model can and cannot tell you")
    kit.cando(
        ["Where the cabin is warmer or cooler, and by how much.",
         "How uneven the duct delivery is, one unit against two, the sun side, passengers, "
         "fresh air and CO₂.",
         "Differences between two designs: treat them as reliable before the absolute values."],
        ["Local air speeds and draughts at a seat.",
         "Buoyancy in detail (cold supply air sinking): the mixing strengths are typical values "
         "until the Ansys coach-bay runs calibrate them.",
         "Doors and time: this is a steady state with the doors closed. Door openings are on "
         "<b>Doors &amp; stops</b>."])
