"""Set-up panels shared by the screens (display and input only, no physics).

The coach can be one of the coach types or the coach from the designer; the
steady set-up (outside air, sun, passengers, unit operation) is one form
shared by Air distribution and Sensors, so both screens show the same case
and the solve is reused (ui.models). Values survive a switch of screen.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from core.coach_geometry import CoachGeometry, available_types
from ui import kit, models, state

KEEP = "session"
DESIGNER = "designer"


@dataclass
class CoachChoice:
    key: str                     # cache key ("type:metro_car" or "designer:...")
    g: CoachGeometry
    env: dict                    # envelope values from the designer ({} for a type)
    label: str


def coach_options() -> list[str]:
    opts = list(available_types())
    if "designer_geometry" in st.session_state:
        opts.append(DESIGNER)
    return opts


def coach_label(opt: str) -> str:
    if opt == DESIGNER:
        g = st.session_state.get("designer_geometry")
        return f"From the coach designer · {g.name}" if g is not None else "From the coach designer"
    return models.coach_name(opt)


def resolve_coach(opt: str) -> CoachChoice:
    if opt == DESIGNER and "designer_geometry" in st.session_state:
        g = st.session_state["designer_geometry"]
        return CoachChoice(st.session_state.get("designer_key", f"designer:{g.name}"), g,
                           dict(st.session_state.get("designer_envelope", {})),
                           f"{g.name} (designer)")
    if opt == DESIGNER:
        opt = models.DEFAULT_COACH
    g = models.coach(opt)
    return CoachChoice(f"type:{opt}", g, {}, g.name)


def coach_select(key: str, default: str = models.DEFAULT_COACH, label: str = "Coach") -> str:
    opts = coach_options()
    if st.session_state.get(key) not in opts:          # e.g. the designer coach went away
        st.session_state.pop(key, None)
    return st.selectbox(label, opts, index=opts.index(default) if default in opts else 0,
                        format_func=coach_label, key=key, persist_state=KEEP)


def unit_select(key: str, label: str = "Unit card (one per roof unit)") -> str:
    ids = state.unit_ids()
    return st.selectbox(label, ids, key=key, persist_state=KEEP,
                        index=ids.index(models.DEFAULT_UNIT) if models.DEFAULT_UNIT in ids else 0)


@dataclass
class Steady:
    coach: CoachChoice
    unit_id: str
    T_out: float
    RH: float
    solar: float
    side: str
    occ: float
    hold: bool
    sp: float

    def args(self) -> tuple:
        return (self.coach.key, self.coach.g, self.unit_id, self.T_out, self.RH, self.solar,
                self.side, self.occ, self.hold, self.sp)

    def kwargs(self) -> dict:
        return {"env": self.coach.env}

    def solve(self):
        return models.steady(*self.args(), **self.kwargs())

    def cached(self) -> bool:
        return models.has_steady(self.coach.key, self.unit_id, self.T_out, self.RH, self.solar,
                                 self.side, self.occ, self.hold, self.sp, env=self.coach.env)


def steady_form(title: str = "Operating point", submit: str = "Solve") -> Steady:
    """The shared steady set-up (a form: nothing is solved until it is sent)."""
    d = models.DEFAULT_STEADY
    with st.container(key="deck_steady"):
        with st.form("steady_form", border=False, enter_to_submit=False):
            kit.deck_head(title, "shared by Air distribution and Sensors")
            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                kit.group("Coach and unit")
                opt = coach_select("steady_coach")
                unit_id = unit_select("steady_unit")
            with c2:
                kit.group("Outside")
                T_out = st.slider("Outside temperature, °C", 20.0, 50.0, d["T_out"], 0.5,
                                  key="steady_T", persist_state=KEEP)
                RH = st.slider("Outside humidity, %", 10, 90, round(d["RH"] * 100),
                               key="steady_RH", persist_state=KEEP) / 100
                solar = st.slider("Sun on the roof, W/m²", 0, 1000, d["solar"], 50,
                                  key="steady_sun", persist_state=KEEP)
                side = st.segmented_control("Sun on the", ["left", "right"], default=d["side"],
                                            required=True, key="steady_side", persist_state=KEEP,
                                            format_func=lambda s: f"{s.title()} side")
            with c3:
                kit.group("Inside")
                occ = st.slider("Passengers on board, % of design", 0, 150, round(d["occ"] * 100), 5,
                                key="steady_occ", persist_state=KEEP) / 100
                mode = st.segmented_control("Unit operation", ["hold", "full"], required=True,
                                            default="hold" if d["hold"] else "full",
                                            key="steady_mode", persist_state=KEEP,
                                            format_func={"hold": "Hold a setpoint",
                                                         "full": "Full load"}.get)
                sp = st.number_input("Setpoint (occupied mean), °C", 20.0, 30.0, d["sp"], 0.5,
                                     key="steady_sp", persist_state=KEEP,
                                     help="Used when the units hold a setpoint")
                st.form_submit_button(submit, type="primary", icon=":material/air:", width="stretch")
    return Steady(resolve_coach(opt), unit_id, float(T_out), float(RH), float(solar), side,
                  float(occ), mode == "hold", float(sp))
