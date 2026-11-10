"""Turn the software's internal names and SI numbers into readable text.

Only presentation: nothing here changes a value, it converts units for
display (W -> kW, fraction -> %, h -> h + min) and rewrites rule strings
("in 24.5 +/- 2.5 degC" -> "22.0 to 27.0 °C").
"""

from __future__ import annotations

import math
import re

# quantity -> (label, display unit, factor from the SI value, decimals)
QTY: dict[str, tuple[str, str, float, int]] = {
    "capacity_gross_W": ("Cooling capacity (gross)", "kW", 1e-3, 1),
    "capacity_net_W": ("Cooling capacity (net of fan heat)", "kW", 1e-3, 1),
    "sensible_capacity_gross_W": ("Sensible cooling capacity", "kW", 1e-3, 1),
    "k_value": ("Coach k-value", "W/m²K", 1.0, 3),
    "dT_cabin_chamber_mean": ("Inside-outside temperature difference", "K", 1.0, 2),
    "chamber_T_mean": ("Chamber temperature", "°C", 1.0, 1),
    "cabin_T_mean": ("Cabin temperature", "°C", 1.0, 1),
    "cabin_RH_mean": ("Cabin humidity", "% RH", 100.0, 0),
    "time_to_setpoint_h": ("Cool-down time", "h", 1.0, 2),
}
# the one number that tells the story of each test
MAIN: dict[str, str] = {
    "unit_capacity_rating": "capacity_gross_W",
    "k_value_uic553_1": "k_value",
    "pulldown_cooling": "time_to_setpoint_h",
}
UNIT_SYMBOL = {"degC": "°C", "W/m2K": "W/m²K", "-": ""}

NICE_TEST = {
    "unit_capacity_rating": "Unit capacity (test room)",
    "k_value_uic553_1": "Coach k-value",
    "comfort_uic553_1_zone1": "Comfort, zone I (40 °C)",
    "comfort_uic553_1_zone2": "Comfort, zone II (35 °C)",
    "pulldown_cooling": "Pull-down (cool-down time)",
    "comfort_en13129_zone1": "Comfort, zone I (45 °C)",
    "comfort_en13129_zone2": "Comfort, zone II (35 °C)",
}
WHAT_IT_CHECKS = {
    "unit_capacity_rating": "Does the unit deliver the cooling its datasheet promises, "
                            "at the rating conditions, in the unit test room?",
    "k_value_uic553_1": "How well does the coach body keep heat in? Cold chamber, heaters "
                        "inside, measure the power needed (UIC 553-1).",
    "comfort_uic553_1_zone1": "Full coach in a 40 °C chamber with sun and passengers: does "
                              "the cabin stay in the comfort band?",
    "comfort_uic553_1_zone2": "Same at 35 °C (zone II): does the cabin stay in the band?",
    "pulldown_cooling": "Coach heated to 45 °C, then the unit switched on: how fast does the "
                        "cabin cool to the target?",
    "comfort_en13129_zone1": "Full coach at 45 °C (EN 13129 zone I) with sun and "
                             "passengers: does the cabin stay in the comfort band?",
    "comfort_en13129_zone2": "Same at 35 °C (EN 13129 zone II).",
}


def main_quantity(procedure: str, measurements: dict) -> str:
    return MAIN.get(procedure, "cabin_T_mean" if "cabin_T_mean" in measurements
                    else next(iter(measurements), ""))


def value(quantity: str, v: float) -> str:
    """'39.2 kW' etc.; NaN -> 'not reached'."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not reached"
    label, unit, f, d = QTY.get(quantity, (quantity, "", 1.0, 3))
    if unit == "h" and v * f < 10:
        h = int(v * f)
        m = round((v * f - h) * 60)
        return f"{h} h {m:02d} min" if h else f"{m} min"
    return f"{v * f:,.{d}f} {unit}".strip()


def label(quantity: str) -> str:
    return QTY.get(quantity, (quantity.replace("_", " "),))[0]


def measurement(m) -> str:
    unc = ""
    if m.uncertainty and not math.isnan(m.uncertainty):
        _, unit, f, d = QTY.get(m.name, ("", m.unit, 1.0, 3))
        unc = f" ± {m.uncertainty * f:.{max(d, 1)}f}"
    return f"{label(m.name)}: **{value(m.name, m.value)}**{unc}"


def rule(text: str, quantity: str) -> str:
    """Rewrite a criterion rule for people."""
    _, unit, f, d = QTY.get(quantity, ("", "", 1.0, 2))
    m = re.fullmatch(r"in ([-\d.e+]+) \+/- ([-\d.e+]+) (\S+)", text.strip())
    if m:
        c, t = float(m[1]), float(m[2])
        return f"between {(c - t) * f:.{d}f} and {(c + t) * f:.{d}f} {unit}"
    m = re.fullmatch(r"within ([\d.]+) % of ([-\d.e+]+) (\S+)", text.strip())
    if m:
        return f"within {float(m[1]):g} % of {float(m[2]) * f:,.{d}f} {unit}"
    m = re.fullmatch(r"(<=|>=|<|>) ([-\d.e+]+) (\S+)", text.strip())
    if m:
        sym = {"<=": "at most", ">=": "at least", "<": "below", ">": "above"}[m[1]]
        return f"{sym} {value(quantity, float(m[2]))}"
    return text.replace("degC", "°C").replace("+/-", "±")


def validity(text: str) -> str:
    """Explain a validity problem (facility could not hold the test) in words."""
    m = re.match(r"(E-06[45]): chamber (cooling|heating) demand (\d+) W exceeds capacity "
                 r"(\d+) W in step '(.+)'", text)
    if m:
        return (f"The virtual chamber would need **{int(m[3]) / 1e3:.0f} kW** of {m[2]}, "
                f"but it can only give **{int(m[4]) / 1e3:.0f} kW** ({m[1]}). A real lab "
                f"could not hold the test conditions.")
    m = re.match(r"(.+): cabin did not reach ([\d.]+) \+/- ([\d.]+) degC", text)
    if m:
        return f"The cabin never reached {m[2]} ± {m[3]} °C within the time allowed."
    return text.replace("degC", "°C").replace("+/-", "±")
