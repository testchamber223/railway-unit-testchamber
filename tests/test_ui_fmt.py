"""UI text formatting (ui/fmt.py): display-only conversions are exact."""

import math

from ui import fmt


def test_values_are_converted_for_display_only():
    assert fmt.value("capacity_gross_W", 39172.6) == "39.2 kW"
    assert fmt.value("cabin_RH_mean", 0.5405) == "54 % RH"
    assert fmt.value("time_to_setpoint_h", 2.0714) == "2 h 04 min"
    assert fmt.value("time_to_setpoint_h", 0.5) == "30 min"
    assert fmt.value("time_to_setpoint_h", math.nan) == "not reached"


def test_rules_are_rewritten():
    assert fmt.rule("in 24.5 +/- 2.5 degC", "cabin_T_mean") == "between 22.0 and 27.0 °C"
    assert fmt.rule("within 5 % of 40000 W", "capacity_gross_W") == "within 5 % of 40.0 kW"
    assert fmt.rule("<= 1 h", "time_to_setpoint_h") == "at most 1 h 00 min"


def test_chamber_capacity_message_is_explained():
    text = fmt.validity("E-065: chamber cooling demand 156704 W exceeds capacity 150000 W "
                        "in step 'steps[1].hold_until_stable'")
    assert "157 kW" in text and "150 kW" in text and "E-065" in text
