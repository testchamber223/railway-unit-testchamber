"""Screen 06 -- Sensors: where the measuring points go, why, and what they read.

Coach + unit card + operating point -> core.airflow (steady, the same solve as
Air distribution, through ui.models) -> core.probes (UIC 553-1 layout) ->
readings, UIC-style quantities, evidence per sensor. If a run from "Doors &
stops" is in the session for the same coach, the sensors are also read over
time (unit sensor vs passengers).
"""

from __future__ import annotations

from html import escape

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import probes as P
from core.control import ControlParams
from ui import airviz, kit, models, setup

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


def _n(v, spec: str) -> str:
    """A reading for the table; a value the model does not give (NaN) shows as a dash."""
    try:
        return "—" if v is None or np.isnan(v) else format(v, spec)
    except TypeError:
        return str(v)


def _dot(group: str) -> str:
    return (f'<span class="ch-dot" style="background:{airviz.GROUP_COLOUR.get(group, "#111827")};'
            'box-shadow:0 0 0 1.5px color-mix(in srgb,currentColor 35%,transparent)"></span>')


def render() -> None:
    hero_slot = st.container()
    s = setup.steady_form("Operating point", "Read the sensors")
    try:
        if s.cached():
            r = s.solve()
        else:
            with st.spinner("Solving the air in every cell…"):
                r = s.solve()
    except Exception as exc:
        with hero_slot:
            kit.hero("06", "Measure", "Sensors", "This set-up <em class='fail'>cannot</em> be solved.")
        kit.note(f"<b>The model refused it:</b> {exc}", "fail")
        return
    g = s.coach.g
    _, card = models.unit(s.unit_id)
    layout = P.uic553_1(g, control_sensor=ControlParams.from_card(card).sensor)
    rows = P.read_steady(layout, r)
    met = P.metrics(layout, {row["probe"]: row["T [degC]"] for row in rows})
    tim = met["Tim, mean room temperature at 1.1 m [degC]"]

    u_keys = [x for x in met if x.startswith("U-") and x.endswith("minus Tim [K]")]
    worst_u = max(u_keys, key=lambda x: abs(met[x])) if u_keys else None
    with hero_slot:
        if worst_u:
            gap = met[worst_u]
            who = worst_u.split(" minus")[0].removeprefix("U-")
            dim = (f"{who.capitalize()}’s own sensor reads {abs(gap):.1f} K "
                   f"{'warmer' if gap > 0 else 'cooler'}." if abs(gap) >= 0.05
                   else "The unit’s own sensor agrees with them.")
        else:
            dim = "Tim is the mean of the UIC 553-1 points at 1.1 m."
        kit.hero("06", "Measure", "Sensors",
                 f"The passengers’ points read <em>{tim:.1f} °C</em>.", dim)

    hk = [x for x in met if "head - ankle" in x]
    worst_h = max(hk, key=lambda x: abs(met[x])) if hk else None
    kit.kpis([
        {"l": "Tim · UIC 553-1", "v": f"{tim:.1f}", "u": "°C", "n": "mean of the 1.1 m points",
         "vtone": "ice"},
        {"l": "Spread at 1.1 m", "v": f"{met['spread of the 1.1 m points [K]']:.1f}", "u": "K",
         "n": "warmest minus coolest point"},
        {"l": "Unit sensor vs Tim", "v": f"{met[worst_u]:+.1f}" if worst_u else "—",
         "u": "K" if worst_u else "",
         "n": worst_u.split(" minus")[0].removeprefix("U-") + "’s sensor" if worst_u else "no unit sensor"},
        {"l": "Head minus ankle", "v": f"{met[worst_h]:+.1f}" if worst_h else "—",
         "u": "K" if worst_h else "", "n": worst_h.split(":")[0] if worst_h else "no seat points"},
        {"l": "Sensor points", "v": len(layout.probes), "n": "UIC 553-1 layout"},
    ])

    kit.section("01", "Where they are", f"{s.coach.label} · {P.LAYOUTS['uic553_1']}. Hover a dot "
                "for the sensor and its source; each dot reads the model at its own height.")
    rng = airviz.stretch(r, "T")
    present = [k for k in GROUPS if k != "SUP" and any(p.group == k for p in layout.probes)]
    legend = ('<div class="ch-legend">' + "".join(
        f'<span>{_dot(k)}{k} · {escape(GROUPS[k][0].split(" (")[0].lower())}</span>' for k in present)
        + "</div>")
    kit.figure(airviz.plan_map(r, "T", 1, rng=rng, probes=layout.probes),
               "Plan · occupied zone 0.5–1.7 m", "sensors at every height")
    kit.figure(airviz.side_map(r, "T", rng=rng, probes=layout.probes),
               "Side section · mean across the width", "height drawn ×1.6",
               foot=airviz.colorbar("T", rng) + legend)

    kit.section("02", "Every sensor, its reading and its source")
    table = []
    for row in rows:
        table.append((f'{_dot(row["group"])}<span class="ch-mono">{escape(row["probe"])}</span>',
                      _n(row["x [m]"], ".1f"), _n(row["y [m]"], "+.2f"), _n(row["height [m]"], ".2f"),
                      f'<b>{_n(row["T [degC]"], ".2f")}</b>', _n(row["RH [%]"], ".0f"),
                      _n(row["CO2 [ppm]"], ",.0f"),
                      f'<span class="ch-muted">{escape(row["purpose"])}</span>',
                      f'<span class="ch-mono" style="font-size:.76rem">{escape(row["evidence"])}</span>'
                      + (f'<br><span class="ch-muted" style="font-size:.76rem">{escape(row["note"])}</span>'
                         if row.get("note") else "")))
    kit.table(["Sensor", "x m", "y m", "z m", "T °C", "RH %", "CO₂ ppm", "Purpose", "Evidence"],
              table, right=[1, 2, 3, 4, 5, 6], mono=[1, 2, 3, 4, 5, 6], max_height=460)
    kit.html(f'<p class="ch-sub" style="margin-top:.6rem">Pending layouts: '
             f'{escape("; ".join(P.PENDING_LAYOUTS.values()))}.</p>')

    kit.section("03", "Why each sensor is where it is")
    groups = {p.group for p in layout.probes}
    cards = "".join(f'<div><div class="g"><i style="background:{airviz.GROUP_COLOUR.get(k, "#111827")}"></i>'
                    f'{escape(title)} <span>{k}</span></div><p>{escape(why)}</p></div>'
                    for k, (title, why) in GROUPS.items() if k in groups)
    cards += "".join(f'<div><div class="g"><i style="background:var(--warn)"></i>Not placed</div>'
                     f'<p>{escape(nt)}</p></div>' for nt in layout.not_placed)
    cards += ('<div><div class="g"><i style="background:var(--ice)"></i>How a sensor reads the model</div>'
              '<p>Linear between cell centres in every direction (core/cellfield.py): along the coach, '
              'across (between the left, aisle and right centres) and in height (between the layer '
              'centres 0.25 m, 1.1 m and the upper-layer centre); constant beyond the outermost '
              'centres. The 3D view colours its slices with the same rule, so a sensor and the colour '
              'under it agree. Differences between 0.1 m and 1.1 m are only as good as the three-layer '
              'model; finer vertical detail needs CFD (step F).</p></div>')
    kit.html(f'<div class="ch-why">{cards}</div>')

    _over_time(g, layout)


def _over_time(g, layout) -> None:
    res = st.session_state.get("stops_result")
    kit.section("04", "Over time: what the unit sees vs what passengers feel")
    if res is None or res.geometry.name != g.name or \
            abs(res.geometry.ext_length - g.ext_length) > 1e-9:
        kit.note("Open <b>Doors &amp; stops</b> with this coach: the same sensors are then read over "
                 "the whole run here.", "ice")
        with st.container(key="ghost_stops", width="content"):
            st.page_link(st.session_state["pages"]["stops"], label="Open Doors & stops",
                         icon=":material/arrow_forward:")
        return
    t, series = P.read_transient(layout, res)
    tim = np.mean([series[p.name] for p in layout.group("C") if p.name.endswith("a")], axis=0)
    data = {"t_min": t / 60, "Tim (passengers, 1.1 m)": tim}
    order = ["Tim (passengers, 1.1 m)"]
    for p in layout.group("U"):
        data[f"{p.name} (unit sensor)"] = series[p.name]
        order.append(f"{p.name} (unit sensor)")
    for name in ("D1-head", "S-head"):
        if name in series:
            data[name] = series[name]
            order.append(name)
    step = max(1, len(t) // 400)
    long = pd.DataFrame(data).iloc[::step].melt("t_min", var_name="sensor", value_name="T")
    sp = res.scenario.setpoint
    ch = alt.Chart(long).mark_line(strokeWidth=1.8, interpolate="monotone").encode(
        x=alt.X("t_min:Q", title="time [min]"),
        y=alt.Y("T:Q", title="°C", scale=alt.Scale(zero=False)),
        color=alt.Color("sensor:N", scale=alt.Scale(domain=order,
                        range=[kit.ICE, kit.VIOLET, kit.WARN, kit.TEAL, kit.HEAT, kit.PASS][:len(order)]),
                        sort=order,
                        legend=alt.Legend(orient="bottom", title=None, columns=3)),
        tooltip=["sensor:N", alt.Tooltip("t_min:Q", title="time [min]", format=".1f"),
                 alt.Tooltip("T:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"y": [sp]})).mark_rule(strokeDash=[5, 4], color=kit.IDLE).encode(y="y:Q")
    with st.container(key="card_time"):
        kit.heading(f"Scenario: {res.scenario.name}", f"dashed: setpoint {sp:g} °C")
        st.altair_chart(kit.style_chart(ch + rule, 300), width="stretch")
        gap = {p.name: float(np.mean(series[p.name] - tim)) for p in layout.group("U")}
        kit.html('<div class="ch-meta" style="margin:.6rem 0 0">' + "".join(
            kit.chip(f"{k} − Tim, run mean {v:+.2f} K", "heat" if v > 0 else "ice", mono=True)
            for k, v in gap.items()) + "</div>")
        kit.html('<p class="ch-sub" style="margin-top:.6rem">A positive value means the unit thinks the '
                 'cabin is warmer than the passengers’ points say, so it cools more than needed; '
                 'negative, less.</p>')
