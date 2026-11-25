"""Screen 01 -- Coach designer: pick a coach type, adjust it, see it drawn, use it.

Flow: a coach type template (core.coach_geometry.load_type) -> the user's
changes (with_changes) -> build_coach() -> drawings + derived numbers ->
optionally a CoachCard for the test runs (values labelled 'coach designer').
Every number on the screen is read from the built geometry.
"""

from __future__ import annotations

import streamlit as st

from core.coach_card import CoachCard
from core.coach_geometry import available_types, build_coach, load_type, with_changes
from ui import drawing, kit

DUCTS = {"ceiling_slots": "Ceiling duct + linear slots",
         "perforated_ceiling": "Perforated ceiling plenum",
         "side_nozzles": "Side nozzles (above windows)"}
KEEP = "session"            # widget values survive a switch to another screen


@st.cache_data(show_spinner=False)
def _types() -> dict[str, str]:
    return {t: load_type(t).name for t in available_types()}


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


def _num(label: str, lo: float, hi: float, value: float, step: float, key: str,
         fmt: str | None = None, help: str | None = None):
    return st.number_input(label, lo, hi, value, step, format=fmt, key=key, help=help,
                           persist_state=KEEP)


def render() -> None:
    names = _types()
    types = list(names)
    hero_slot = st.container()

    type_id = st.segmented_control(
        "Coach type", types, format_func=names.get, required=True, key="dz_type",
        default="intercity_coach" if "intercity_coach" in types else types[0],
        persist_state=KEEP, label_visibility="collapsed")
    base = load_type(type_id)
    kit.meta([kit.chip(base.standard_hint, "ice", dot=True), kit.chip(base.description)])
    draw_slot, kpi_slot = st.container(), st.container()

    kit.section("01", "Adjust the coach", "Start from the type's typical values; the drawing, "
                "the areas, the volume and the passenger count follow every change.")
    t = type_id
    with st.container(key="deck_adjust"):
        kit.deck_head("Geometry", f"template · {base.name}")
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            kit.group("Body")
            L = _num("Body length, m", 10.0, 35.0, base.body.ext_length, 0.1, f"dz_L_{t}")
            Wd = _num("Body width, m", 2.2, 3.5, base.body.ext_width, 0.025, f"dz_W_{t}", "%.3f")
            Hi = _num("Ceiling height inside, m", 1.8, 2.8, base.body.int_height, 0.05, f"dz_H_{t}")
        with c2:
            kit.group("Doors and passengers")
            n_d = st.number_input("Doors per side", 0, 6, base.doors.per_side, 1, key=f"dz_nd_{t}",
                                  persist_state=KEEP)
            w_d = _num("Door width, m", 0.6, 2.0, base.doors.width, 0.05, f"dz_wd_{t}")
            layout = st.segmented_control("Door layout", ["ends", "even"], required=True,
                                          default=base.doors.layout, key=f"dz_lay_{t}",
                                          format_func={"ends": "At the ends",
                                                       "even": "Spread evenly"}.get,
                                          persist_state=KEEP)
            dens = _num("Standing passengers per m²", 0.0, 8.0, base.passengers.standing_density,
                        0.5, f"dz_dens_{t}")
        with c3:
            kit.group("HVAC")
            n_u = st.segmented_control("Roof units", [1, 2], required=True, default=base.units.count,
                                       key=f"dz_nu_{t}", format_func=lambda n: f"{n} unit" + "s" * (n > 1),
                                       persist_state=KEEP)
            duct = st.selectbox("Air distribution", list(DUCTS), format_func=DUCTS.get,
                                index=list(DUCTS).index(base.duct.type), key=f"dz_duct_{t}",
                                persist_state=KEEP)

    try:
        p = with_changes(base,
                         body={"ext_length": L, "ext_width": Wd, "int_height": Hi},
                         doors={"per_side": int(n_d), "width": w_d, "layout": layout},
                         passengers={"standing_density": dens},
                         units={"count": n_u}, duct={"type": duct})
        g = build_coach(p)
    except Exception as exc:     # invalid combination: say why, keep the page alive
        with hero_slot:
            kit.hero("01", "Design", "Coach designer", "This coach <em class='fail'>cannot</em> be built.",
                     "Change the values below.")
        with draw_slot:
            kit.note(f"<b>Not possible:</b> {exc}", "fail")
        return
    key = repr((type_id, L, Wd, Hi, int(n_d), w_d, layout, dens, n_u, duct))

    with hero_slot:
        doors = len(g.doors)
        kit.hero("01", "Design", "Coach designer",
                 f"{g.ext_length:g} metres, <em>{g.design_passengers}</em> passengers.",
                 f"{doors} door{'s' * (doors != 1)}, {len(g.units)} roof unit"
                 f"{'s' * (len(g.units) != 1)} and {g.air_volume:.0f} m³ of air to cool.")
    with draw_slot:
        kit.figure(drawing.side_view(g), "Side view · left side", f"{g.name} · to scale")
        kit.figure(drawing.plan_view(g), "Plan · left side at the top",
                   f"{len(g.outlets)} supply outlets · {g.duct_type.replace('_', ' ')}",
                   foot=kit.legend(drawing.LEGEND))
    with kpi_slot:
        kit.kpis([
            {"l": "Air volume", "v": f"{g.air_volume:.1f}", "u": "m³"},
            {"l": "Envelope Ae", "v": f"{g.envelope_area_Ae:.0f}", "u": "m²", "n": "k-value area"},
            {"l": "Glazing per side", "v": f"{g.glazing_area('left'):.1f}", "u": "m²"},
            {"l": "Seats", "v": g.seat_count},
            {"l": "Standing", "v": g.standing_passengers, "n": f"at {dens:g} per m²"},
            {"l": "Design load", "v": g.design_passengers, "u": "pax", "vtone": "ice"},
        ])

    kit.section("02", "Envelope and internal loads",
                "Not visible in the drawing; they decide how much heat comes in.")
    with st.container(key="deck_env"):
        kit.deck_head("Heat in and out", "typical values · replace with the coach datasheet")
        e = st.columns(5, gap="medium")
        with e[0]:
            k = _num("k-value, W/m²K", 0.5, 3.0, 1.2, 0.05, "dz_k")
        with e[1]:
            gval = _num("Glass g-value", 0.1, 0.9, 0.5, 0.05, "dz_g")
        with e[2]:
            alpha = _num("Paint absorptance", 0.2, 0.95, 0.6, 0.05, "dz_alpha")
        with e[3]:
            equip = _num("Equipment heat, kW", 0.0, 10.0, 2.0, 0.5, "dz_equip")
        with e[4]:
            cap = _num("Heat capacity, MJ/K", 0.5, 20.0, round(0.2 * g.ext_length, 1), 0.5,
                       f"dz_cap_{t}", help="0.2 MJ/K per metre of coach is typical")

    # the latest designed coach is always available to the other screens
    env = {"k_value": k, "g_value": gval, "alpha": alpha, "equipment_W": equip * 1e3}
    st.session_state["designer_geometry"] = g
    st.session_state["designer_envelope"] = env
    st.session_state["designer_key"] = "designer:" + key + repr(sorted(env.items()))
    card_key = key + repr((k, gval, alpha, equip, cap))

    a, b = st.columns([1, 2], vertical_alignment="center")
    with a:
        used = st.button("Use this coach in the tests", type="primary", width="stretch",
                         icon=":material/check:")
    if used:
        st.session_state["designer_card"] = _card_from(g, {
            "k_value": (k, "W/m2K", "k-value entered by the user"),
            "glazing_g_value": (gval, "-", "glass g-value entered by the user"),
            "solar_absorptance": (alpha, "-", "absorptance entered by the user"),
            "equipment_load": (equip, "kW", "equipment heat entered by the user"),
            "heat_capacity": (cap, "MJ/K", "heat capacity entered by the user"),
        })
        st.session_state["designer_card_key"] = card_key
    with b:
        if st.session_state.get("designer_card_key") == card_key:
            kit.html(kit.chip("In use: on Run a test, choose “From the coach designer”", "pass", dot=True))
        elif "designer_card" in st.session_state:
            kit.html(kit.chip("Changed since you last used it: press the button again", "warn"))
        else:
            kit.html('<span class="ch-sub" style="margin:0">Saves this coach as a datasheet card '
                     '(every value labelled assumed) for the virtual tests.</span>')

    kit.section("03", "Why these values", "Typical values for this kind of coach, not a specific "
                "vehicle. Replace them with the real drawing when it is available.")
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(key="card_summary"):
            kit.heading("Calculated from the geometry")
            kit.table(["Quantity", "Value"], [(q.replace(", ", " · "), f"{v}") for q, v in
                                              g.summary().items()], right=[1], mono=[1])
    with right:
        with st.container(key="card_basis"):
            kit.heading("Where the type values come from")
            kit.bullets(f"<b>{k_}:</b> {v}" for k_, v in g.basis.items())
