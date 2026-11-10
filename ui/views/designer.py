"""Screen -- Coach designer: pick a coach type, adjust it, see it drawn, use it.

Flow: a coach type template (core.coach_geometry.load_type) -> the user's
changes (with_changes) -> build_coach() -> drawings + derived numbers ->
optionally a CoachCard for the test runs (values labelled 'coach designer').
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.coach_card import CoachCard
from core.coach_geometry import available_types, build_coach, load_type, with_changes
from ui import drawing

DUCTS = {"ceiling_slots": "Ceiling duct + linear slots",
         "perforated_ceiling": "Perforated ceiling plenum",
         "side_nozzles": "Side nozzles (above windows)"}


def _card_from(g, extra: dict) -> CoachCard:
    src = f"coach designer: {g.name}, typical values (approx.)"
    fields = {k: {"value": round(v, 4), "unit": u, "source": src, "status": "assumption"}
              for k, (v, u) in {
                  "interior_length": (g.int_length, "m"), "interior_width": (g.int_width, "m"),
                  "interior_height": (g.int_height, "m"), "exterior_length": (g.ext_length, "m"),
                  "exterior_width": (g.ext_width, "m"), "exterior_height": (g.ext_height, "m"),
                  "envelope_area_Ae": (g.envelope_area_Ae, "m2"),
                  "glazing_area_per_side": (g.glazing_area("left"), "m2"),
                  "seats": (g.design_passengers, "-")}.items()}
    for k, (v, u, why) in extra.items():
        fields[k] = {"value": v, "unit": u, "source": f"coach designer: {why}",
                     "status": "assumption"}
    return CoachCard.model_validate({"coach_id": f"designer_{g.type_id}",
                                     "name": f"{g.name} (designer)",
                                     "notes": "Built in the coach designer from typical values.",
                                     **fields})


def render() -> None:
    st.title("Coach designer")
    st.write("Choose a coach type, adjust it, and see how doors, seats and air outlets are "
             "laid out. Every number below is calculated from the drawing, so the areas, "
             "volume and passenger count always agree with each other.")

    types = available_types()
    names = {t: load_type(t).name for t in types}
    type_id = st.selectbox("Coach type", types, format_func=names.get,
                           index=types.index("intercity_coach") if "intercity_coach" in types
                           else 0)
    base = load_type(type_id)
    st.caption(f"{base.description}  \n**Standard:** {base.standard_hint}")

    with st.expander("Adjust the coach", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Body**")
            L = st.number_input("Body length, m", 10.0, 35.0, base.body.ext_length, 0.1)
            Wd = st.number_input("Body width, m", 2.2, 3.5, base.body.ext_width, 0.025)
            Hi = st.number_input("Ceiling height inside, m", 1.8, 2.8, base.body.int_height, 0.05)
        with c2:
            st.markdown("**Doors and passengers**")
            n_d = st.number_input("Doors per side", 0, 6, base.doors.per_side, 1)
            w_d = st.number_input("Door width, m", 0.6, 2.0, base.doors.width, 0.05)
            layout = st.selectbox("Door layout", ["ends", "even"],
                                  index=["ends", "even"].index(base.doors.layout))
            dens = st.number_input("Standing passengers per m²", 0.0, 8.0,
                                   base.passengers.standing_density, 0.5)
        with c3:
            st.markdown("**HVAC**")
            n_u = st.radio("Roof units", [1, 2], index=[1, 2].index(base.units.count),
                           horizontal=True)
            duct = st.selectbox("Air distribution", list(DUCTS), format_func=DUCTS.get,
                                index=list(DUCTS).index(base.duct.type))
    try:
        p = with_changes(base,
                         body={"ext_length": L, "ext_width": Wd, "int_height": Hi},
                         doors={"per_side": int(n_d), "width": w_d, "layout": layout},
                         passengers={"standing_density": dens},
                         units={"count": n_u}, duct={"type": duct})
        g = build_coach(p)
    except Exception as exc:     # invalid combination: say why, keep the page alive
        st.error(f"This combination is not possible: {exc}")
        return

    st.image(drawing.side_view(g), width="stretch")
    st.image(drawing.plan_view(g), width="stretch")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Calculated from the geometry")
        st.dataframe(pd.DataFrame(list(g.summary().items()), columns=["quantity", "value"])
                     .astype(str), hide_index=True, width="stretch")
    with right:
        st.subheader("Why these values")
        for k, v in g.basis.items():
            st.markdown(f"- **{k}:** {v}")
        st.caption("All type values are typical for this kind of coach, not a specific "
                   "vehicle. Replace them with the real drawing when available.")

    st.divider()
    st.subheader("Envelope and internal loads (not visible in the drawing)")
    e1, e2, e3, e4, e5 = st.columns(5)
    k = e1.number_input("k-value, W/m²K", 0.5, 3.0, 1.2, 0.05)
    gval = e2.number_input("Glass g-value", 0.1, 0.9, 0.5, 0.05)
    alpha = e3.number_input("Paint absorptance", 0.2, 0.95, 0.6, 0.05)
    equip = e4.number_input("Equipment heat, kW", 0.0, 10.0, 2.0, 0.5)
    cap = e5.number_input("Heat capacity, MJ/K", 0.5, 20.0, round(0.2 * g.ext_length, 1), 0.5)
    # the latest designed coach is always available to the Air distribution screen
    st.session_state["designer_geometry"] = g
    st.session_state["designer_envelope"] = {"k_value": k, "g_value": gval, "alpha": alpha,
                                             "equipment_W": equip * 1e3}
    if st.button("Use this coach in the tests", type="primary"):
        st.session_state["designer_card"] = _card_from(g, {
            "k_value": (k, "W/m2K", "k-value entered by the user"),
            "glazing_g_value": (gval, "-", "glass g-value entered by the user"),
            "solar_absorptance": (alpha, "-", "absorptance entered by the user"),
            "equipment_load": (equip, "kW", "equipment heat entered by the user"),
            "heat_capacity": (cap, "MJ/K", "heat capacity entered by the user"),
        })
        st.success("Saved. On **Run a virtual test**, choose *From the coach designer*.")
