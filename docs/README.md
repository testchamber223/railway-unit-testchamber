# docs

Project documentation: model descriptions, assumptions and test-procedure notes.

## Psychrometrics: method, source, how it is verified

**Method.** `core/psychro.py` is a thin wrapper around
[psychrolib](https://github.com/psychrometrics/psychrolib) 2.5 in SI mode. It
adds one unit convention (degC, RH as a fraction 0–1, Pa, kg/kg dry air,
J/kg dry air), input checks (RH outside 0–1 → `ValueError` with a hint if it
looks like a percentage; T outside −40…80 degC → `ValueError`) and a default
pressure taken from the evidence registry (E-004, 101 325 Pa). No property
constant is written in `core/`.

**Source.** psychrolib implements ASHRAE Handbook – Fundamentals (2017),
Ch. 1: Hyland–Wexler saturation pressure (Eq. 5/6), humidity ratio (Eq. 20),
relative humidity (Eq. 12/22), enthalpy (Eq. 30 per psychrolib), wet bulb
(Eq. 33/35), specific volume (Eq. 26) and density (Eq. 11). Each function's
docstring names its equation.

**Verification** (`tests/test_psychro.py`):
1. *Reference cases* — every row of `validation/psychro_cases.csv` with an
   `expected` value is checked within its `tolerance_pct`; rows without one
   are skipped and the model's value is printed so a reviewer can compare.
   Currently: saturation pressure at 25/35/45 degC vs. Çengel & Boles
   Table A-4 (0.2 %); ASHRAE Ch. 1 Example 1 awaits values from the Handbook.
2. *Independent formula* — `enthalpy()` vs. the ASHRAE formula built only
   from registry constants E-005…E-007, within 0.1 %, at 5 temperatures × 3 RH.
3. *Consistency* — round trips RH→W→RH and T,RH→dew point→W_sat agree within
   1e-6; dew point at RH = 1 equals dry bulb within 0.01 K.
4. *Guards* — RH = 55 and out-of-range temperatures raise `ValueError`.

**Open items.** Fill Example 1 expected values; confirm Çengel page numbers;
confirm whether the enthalpy formula is Eq. 30 or Eq. 32 in the 2017 edition
(E-005…E-007 notes).

## Single-zone coach model: equation, assumptions, verification

**Equation** (`core/coach.py`):

    C · dT/dt = UA · (T_out − T) + Q_int − Q_hvac,    UA = k · A

T, T_out in degC; C effective heat capacity (air + interior mass) in J/K;
k in W/(m²·K); A in m²; Q_int, Q_hvac in W (Q_hvac = heat removed; negative =
heating); t in s. `T_out`, `Q_int` and `Q_hvac` may each be a constant or a
function of t. Integrated with `scipy.integrate.solve_ivp` (LSODA); output is a
DataFrame `t_s, T_C, Q_env_W, Q_int_W, Q_hvac_W`. Helpers: `time_constant_s`
(τ = C/UA) and `steady_state_T` (T_ss = T_out + (Q_int − Q_hvac)/UA).

**Assumptions.** One perfectly mixed air zone; one lumped heat capacity; steady
envelope conduction (no wall thermal lag); no solar, infiltration or fresh-air
terms yet. The reference area A behind the k-value (inner, outer or mean
surface) is an open question — evidence **E-008** — and changes UA directly.

**k-value test** (`core/procedures.py`, `k_value_test`). The UIC 553-1 heater
method (section to confirm): the closed coach starts at chamber temperature,
heaters deliver a constant Q, HVAC off. Steady state is |dT/dt| < 0.1 K/h
(dT/dt from the model equation); k = Q / (A · (T_in − T_out)) is evaluated
at the end of the run. Any remaining drift biases k by about C·(dT/dt)/Q, so
the run must last well beyond the reported time to steady state.

**Verification** (`tests/test_coach.py`, illustrated in
`docs/piece3_single_zone.ipynb`). All checks use verification-only parameters
(A = 300 m², k = 1.2 W/m²K, C = 5·10⁶ J/K) that are *not* data for any coach.

| Check | Criterion | Achieved |
|---|---|---|
| (a) vs. analytical exponential solution | max error < 0.001 K | 1·10⁻⁶ K |
| (b) ∫(Q_env + Q_int − Q_hvac) dt = C·(T_end − T0) | 0.1 % | 2·10⁻⁶ % |
| (c) rtol 1e-6 vs 1e-9 | < 0.001 K | pass |
| (d) T(10 τ) vs. T_ss (from T0 = 20 °C) | < 0.001 K | pass |
| (e) k-value test recovers input k | 0.5 % | 0.005 % |
| (f) sinusoidal T_out: runs, energy balance closes | 0.1 % | 2·10⁻⁶ % |
| (g) k ≤ 0, C ≤ 0, A ≤ 0 | `ValueError` | pass |

Check (d) starts from 20 °C rather than the 45 °C of (a): from 45 °C the
41.7 K initial offset decays to e⁻¹⁰ · 41.7 K = 1.9 mK after 10 τ, which is
above the 1 mK criterion by the mathematics, not by any model error.

## Loads and humidity: methods, sources, open evidence items

**Model** (`core/coach.py`). The single zone now carries two states,
temperature T and humidity ratio W:

    C    · dT/dt = UA·(T_out − T) + Q_int − Q_hvac + Σ Q_load,i
    M_da · dW/dt = Σ m_load,i − m_cond            (m_cond = 0 for now)

M_da = V / v(T0, W0, p) is the dry-air mass (V = interior length × width ×
height; v from ASHRAE Eq. 26), held constant. Each load is a `LoadTerm`
`fn(t, T, W) -> (Q_sensible [W], m_water [kg/s])`, so loads may depend on time
and on the interior state; `simulate()` reports `Q_load_<name>_W` and
`m_load_<name>_kg_s` columns plus `W_kg_kg` and `RH`. Without `W0` the model is
exactly the piece-3 model (W and RH are NaN).

**Loads** (`core/loads.py`; positive = into the coach):

| Function | Equation | Evidence |
|---|---|---|
| `envelope` | Q = k·Ae·(T_out − T_in) | k: E-002; Ae definition: E-008 |
| `solar_glazing` | Q = I·A_glass·g | I: E-013…E-020 (× E-021 on vertical glazing); g: E-031 |
| `solar_opaque_sol_air` | T_sa = T_out + α·I/h_o; Q = k·A·(T_sa − T_in) | α: E-030; h_o: E-029 |
| `passengers` | Q_s = n·q_s; m_w = n·q_l / h_g(T_in), h_g(T) = h_g0 + c_p,w·T | q_s, q_l: E-026/E-027 (split of E-025); h_g0, c_p,w: E-006, E-007 |
| `fresh_air` / `supply_air` | m_da = V̇/v_out; Q_s = m_da·(h(T_out,W_out) − h(T_in,W_out)); m_w = m_da·(W_out − W_in); Q_l = m_w·h_g(T_in) | V̇: E-028 per seat; psychrometrics: core.psychro |

Modelling choices to review: (1) `solar_opaque_sol_air` includes plain
conduction through A_opaque, so when A_opaque is already in Ae only the solar
increment (sol-air minus `envelope`) is added; (2) the opaque k is taken as the
coach-average k; (3) the fresh-air volume is taken at outside-air conditions;
(4) passenger latent heat is converted to water with the cabin vapour enthalpy
h_g(T_in) = h_g0 + c_p,w·T_in (E-006, E-007), so the latent gain is conserved
exactly in the total-enthalpy balance (piece 6 follow-up; earlier h_g0 alone);
(4b) an air stream's sensible heat is evaluated at the stream's own humidity and
its latent heat as water added at h_g(T_in), so Q_s + Q_l = ṁ·(h_stream − h_cabin)
exactly (piece 6 follow-up; earlier the cabin humidity was the reference);
(5) no condensation yet, so RH may
exceed 1 in scenarios without dehumidification.

**Reference coach** (`data/reference_coach.yaml`). Every numeric field is an
evidence ID. `load_coach_definition()` resolves them through the registry,
checks each unit, and refuses to build the coach while any value is empty — it
currently lists E-034…E-041. A number written in the YAML instead of an ID is
rejected.

**k-value test** (`core/procedures.py`, UIC 553-1 7.2.3 — confirm against the
PDF). Steady when a full E-011 window (3 h) has |dT/dt| < E-032 (0.1 K/h,
assumption); the run must end with such a window. k = mean(Q)/(A·mean(T_in −
T_out)) over the last E-033 hour (1 h). Test conditions are checked against
E-009 (ΔT = 25 ± 5 K) and E-010 (T_out = 5 ± 2 °C) and violations are reported
in `condition_violations`.

**Evidence schema change.** `evidence.csv` gained a `tolerance` column (± in the
row's unit, used by E-009, E-010, E-024), and `value` may be text for
definitions (E-008). `registry.number(id, unit)` returns a float and checks the
unit; it raises `MissingEvidenceError` for empty or text values.

**Verification** (`tests/test_loads.py`, `tests/test_coach_humidity.py`,
`tests/test_coach.py`; verification-only parameters):

| Check | Criterion | Achieved |
|---|---|---|
| Each load function vs. a hand calculation in the test | 1e-9 relative | pass |
| Fresh air at the interior state | zero sensible, latent and water | pass |
| Passenger water only: W(t) linear (analytical) | < 1e-9 kg/kg | pass |
| Fresh air only: W(t) exponential (analytical) | < 1e-7 kg/kg | 1.6e-8 kg/kg |
| Moisture balance with all loads | 0.1 % | 8e-4 % |
| Energy balance with all loads | 0.1 % | 2e-5 % |
| k-test (UIC 553-1 rule) recovers k | 0.5 % | 0.005 % |
| k-test steady time = analytical t(0.1 K/h) + 3 h | ± one output step | pass |
| Reference coach loader | lists missing IDs | E-034…E-041 |

Open evidence items are listed in the last section of this file.

## Unit model L1: method, sources, limits (generic curves until real unit data)

**Unit card** (`data/units/<unit_id>.yaml`, schema `core.unit.UnitCard`). Every
field is `{value, unit, source, page, status}` with status `datasheet`,
`standard`, `literature` or `assumption`; an empty value is allowed only for
`assumption`. Units are converted to SI on read (kW→W, m³/h→m³/s, %→fraction).
`UnitCard.open_items()` / `report()` list every field that is missing or an
assumption, and `DXUnit.from_card()` refuses to build the model while any
required value is empty, listing those fields.

*Kaeser-Noske DHF14-RVKE* (`data/units/kaeser_noske_dhf14.yaml`, datasheet via
railway-news.com, p. 1): cooling 4.0 kW at 35 °C outside, heating 4.5 kW at
−20 °C outside, supply air 700 m³/h. Not on the datasheet, so assumption with
an empty value: indoor rating condition (dry- and wet-bulb), fresh airflow,
compressor power, fan power, fan position, refrigerant; SHR / sensible
capacity is absent and falls back to E-050 (empty). **The DHF14 model
therefore does not run yet**; the loader reports 8 open items.

**Method** (`core/unit.py`; EnergyPlus Engineering Reference, *Single-Speed
Electric DX Air Cooling Coil*):

| Step | Equation / rule | Source |
|---|---|---|
| Capacity curve | f = a + b·x + c·x² + d·y + e·y² + f·x·y; x = coil-inlet wet-bulb, y = outdoor dry-bulb (°C) | E-042…E-047 (EnergyPlus EMS Application Guide, Ex. 11) |
| Normalisation | Q_tot = Q_rated · f(x, y) / f(x_rating, y_rating) — exact at the datasheet point | unit card |
| Rated bypass factor | rated outlet from Q_rated and SHR; line inlet→outlet in (h, W) extended to saturation = ADP; BF = (h_out − h_ADP)/(h_in − h_ADP) | unit card; SHR fallback E-050 |
| BF at other flows | A0 = −ln(BF_rated)·ṁ_rated, BF = exp(−A0/ṁ) | EnergyPlus |
| Operating point | h_ADP = h_in − (Q/ṁ)/(1 − BF); SHR = (h(T_in, W_ADP) − h_ADP)/(h_in − h_ADP) | EnergyPlus |
| Dry coil | if W_ADP ≥ W_in, iterate the curve wet-bulb to the dry boundary; SHR = 1, no condensate | EnergyPlus |
| Part load | continuous fan, cycling compressor: outlet h and W = PLR-weighted mix of full-load outlet and inlet | EnergyPlus (no PLF curve) |
| Mixing box | mass-weighted W and h of return and fresh dry-air flows | ASHRAE Ch. 1 |
| Fan | P_fan added as sensible heat before the coil (blow-through) or after it (draw-through) | card |
| Heater | Q = PLR · Q_heat_rated, sensible | card |

Mass flows: supply ṁ_s = V̇_supply / v(rating inlet) (constant); fresh
ṁ_f = V̇_fresh / v(outside air); return = ṁ_s − ṁ_f.

**Coupling** (`simulate(..., unit=UnitOperation(unit, mode, part_load, RH_out))`).
The zone receives ṁ_s at the supply state and loses the same mass at zone
conditions: Q_supply = ṁ_s (h(T_s, W) − h(T, W)), ṁ_w = ṁ_s (W_s − W)
(`core.loads.supply_air`). Fresh air enters only through the mixing box; a
separate fresh-air load term is refused in this mode. Part load is a constant
input until the controller (piece 7).

**Limits of L1 — read before using results.**
- The capacity curve is a *generic* EnergyPlus example, not the unit's own
  performance map; only the rating point is unit-specific.
- Curve validity limits (E-048) are unknown, so the extrapolation flag is
  `None` in all runs until E-048 is filled.
- No airflow-fraction capacity curve, no part-load degradation (PLF), no
  compressor power (E-049 empty), no condensate re-evaporation.
- The card's "indoor" rating condition is taken as the coil inlet state.
- Fan motor heat is assumed to be entirely in the air stream.
- Sensible checks are only meaningful on ONE humidity reference. Coil and
  cabin sensible heat are both evaluated at the supply humidity W_s; the fresh
  air's sensible share is then the mixing-box rise ṁ_s·(h(T_mix, W_s) − h(T_cabin, W_s)).
  The primary check is the TOTAL enthalpy balance, which needs no split.
- Rating reference (card field `rating_reference`): `coil_inlet` uses the
  card's indoor condition as coil inlet; `return_air_with_fresh_air` mixes it
  with outdoor air at `rating_fresh_air_fraction` (taken as a dry-air mass
  fraction; plus fan heat if blow-through) and normalises the curve there.
  The rated capacity is taken as the coil's gross capacity in both cases.
- Plot-only values: E-051 (DHF14 coil-inlet wet-bulb 19.4 °C) has status
  `plot-only assumption`; the registry refuses it unless
  `allow_plot_only=True`, so no procedure, model or report can use it.

**Verification** (`tests/test_unit.py`, `tests/test_coach_unit.py`;
verification-only unit `tests/data/verification_unit.yaml`; illustrated in
`docs/piece5_unit.ipynb`):

| Check | Criterion | Achieved |
|---|---|---|
| capacity_modifier(19.44, 35) | within 0.002 of 1 | 0.99984 |
| Q_tot at the datasheet rating condition | 1e-9 | exact (2e-16) |
| Coil at rating inlet reproduces rated SHR | 1e-9 | 2e-15 |
| Coil energy / moisture balance (8 inlet states, incl. part load and dry) | 0.1 % | pass |
| Outlet RH ≤ 100 %, 0 ≤ SHR ≤ 1, T_out ≤ T_in | — | pass |
| Dry coil when inlet dew point < ADP | no condensate, SHR = 1 | pass |
| Extrapolation flag with test limits | raised outside, not inside | pass |
| Mixing equal flows | mean W and h | 1e-12 |
| **Pull-down: whole-system TOTAL enthalpy** (inflow = C·dT + M_da·h_g(T)·dW) — primary | 0.1 % | 1e-4 % |
| Pull-down: zone energy balance (sensible store) | 0.1 % | pass |
| Pull-down: zone moisture balance | 0.1 % | pass |
| Steady state: coil total = envelope + passengers (s+l) + fresh-air Δh + fan | 0.1 % | 5e-4 % |
| Unit identity ṁ_s(h_s − h_z) = ṁ_f(h_o − h_z) − Q_coil + P_fan | every step | 1e-9 |
| Steady state: coil sensible = envelope + passenger sensible + mixing-box sensible + fan, all at W_s | 0.5 % | 6e-4 % |
| No double counting (no passengers/sun): coil total = envelope + fresh-air Δh + fan | 0.5 % | 1e-3 % |
| Heating mode: supply gain = fresh-air Δh + heater + fan; energy balance | 1e-9 / 0.1 % | pass |

## Virtual facilities and test procedures: how to write a procedure file

**Facilities** (`core/chamber.py`).

- *UnitTestRoom* — indoor and outdoor psychrometric rooms held at set dry-bulb
  and humidity (ideal control; tolerances E-052…E-055 checked on the
  *measured* room conditions; room capacities E-056/E-057). Capacity by the
  air-enthalpy method (ASHRAE 37 / EN 14511-3, clause to confirm): measurement
  planes at the unit air inlet (after the mixing box) and supply outlet,
  Q_net = ṁ·(h_in − h_out), Q_gross = Q_net + P_fan. Steady-state model.
- *VehicleChamber* — inside dimensions E-061 (CETEMET 28 × 5 × 5.5 m,
  literature, to confirm), air temperature ramped to the setpoint at most at
  E-066 and then held; measured chamber temperature = mean of E-067 = 8 probes
  (UIC 553-1 App. H); solar lamps on the roof and sides with the App. B
  vertical factor (E-021). The chamber air is **one well-mixed volume**
  (non-uniformity comes later from CFD). A quasi-steady plant check compares
  the required heating/cooling with E-064/E-065.
- *Virtual sensors* (`core/sensors.py`) — one fixed error per probe, drawn
  within ± accuracy (E-058 temperature, E-059 RH, E-060 airflow); the
  uncertainty of every derived quantity is the worst-case sum over channels,
  so the true value lies within measured ± U.

**Procedure file** (`procedures/<name>.yaml`, run by
`core.procedures.run_procedure`):

```yaml
name: Steady comfort, EN 13129 zone II
standard: EN 13129:2016           # ONE standard per procedure
clause: to confirm
facility: vehicle_chamber            # or unit_room
parameters:                          # user-defined values, declared once
  max_settle: {user_defined: 48, unit: h, note: practical limit}
initial_state: soaked                # cabin starts at the first chamber conditions
stability: {signal: cabin_T, window: E-072, max_drift: E-073}
steps:
  - set_conditions:                  # only the given fields change
      chamber_T: E-023
      chamber_RH: E-071
      solar: {intensity: E-078, vertical_factor: E-079, absorptance: E-030,
              g_value: E-031, h_o: E-029, surfaces: [roof, left_side]}
      passengers: {count: E-039, sensible_W: E-026, latent_W: E-027}
      unit: {mode: cooling, part_load: full}
  - hold_until_stable: {max_duration: param:max_settle}
  - measure: {duration: E-074}       # window: after (default) | trailing
measured_quantities: [cabin_T_mean, cabin_RH_mean, chamber_T_mean]
acceptance:
  - name: cabin mean temperature within the comfort band
    quantity: cabin_T_mean
    within_band: E-024               # value ± tolerance of the evidence row
```

*Values.* Every number is a reference: `E-xxx` (evidence; unit checked),
`card:<field>` (unit card, SI), `param:<name>` (declared user-defined
parameter) or an inline `{user_defined: x, unit: u, tolerance: t}`. A bare
number, an unknown key, an unknown or empty evidence ID, a plot-only value or a
unit mismatch is rejected before anything runs, with one message listing every
problem and where it occurs.

*Steps.* `set_conditions` (vehicle: chamber_T, chamber_RH, solar, passengers,
heater_W, unit; unit room: indoor/outdoor {T, RH or wet_bulb}, fresh_fraction
[`none` | `from_rating_reference` | ref], unit), `hold_until_stable`
(max_duration; uses `stability`), `hold` (duration, optional
`require_stable_end`), `ramp` (chamber_T, rate), `run_until` (target ±
tolerance, max_duration; gives `time_to_setpoint_h`), `measure`.

*Quantities.* vehicle: `cabin_T_mean`, `cabin_RH_mean`, `chamber_T_mean`,
`dT_cabin_chamber_mean`, `k_value`, `time_to_setpoint_h`; unit room:
`capacity_gross_W`, `capacity_net_W`, `sensible_capacity_gross_W`.

*Criteria.* `within_band` (evidence row with tolerance, or user value with
tolerance), `within` {target, tolerance}, `within_relative` {target,
tolerance}, `at_most`, `at_least`. Each result reports pass/fail and whether
the decision is *conclusive* given the measurement uncertainty.

*TestResult.* Measured values ± uncertainty (and the ideal-sensor model value),
criteria, validity issues (facility capacity, control tolerance, not stable,
setpoint not reached), every evidence ID and unit-card field used (with where it
was used), all assumptions and labelled overrides, all user-defined values,
and the simulated segments. `summary()` prints the report text.

*One standard per procedure.* `standard:` names ONE test standard, and every
evidence row the file references must come from it (a row's standard is read
from its `source`; handbooks and datasheets such as ASHRAE Fundamentals do
not count). The runner rejects mixing — e.g. a UIC 553-1 solar value in an
EN 13129 test — unless the file gives `mixed_standards_reason:`, which is then
printed first in the TestResult notes. Facility, sensor and coach rows used
implicitly are not part of this check.

*Running with incomplete evidence.* Facility, sensor and criteria rows are
empty assumptions until sourced, so the runner refuses to run. For
verification only, `Registry().with_overrides(values, label="verification-only")`
fills them with labelled stand-ins (`tests/data/verification_overrides.yaml`);
every TestResult lists them as overrides.

**Procedures provided**

| File | Facility | What | Pass if |
|---|---|---|---|
| `k_value_uic553_1.yaml` | vehicle chamber | port of `k_value_test`: heater method at E-010, steady window E-011/E-032, k over E-033 | ΔT in E-009, chamber T in E-010 |
| `unit_capacity_rating.yaml` (EN 14511-3) | unit room | capacity at the card's rating condition (rating_reference respected) | gross capacity within E-075 of rated |
| `pulldown_cooling.yaml` | vehicle chamber | EN 13129: soak at E-022 with sun E-077 / E-079, then full load until E-068 ± E-069 | time ≤ E-070 |
| `comfort_en13129_zone1.yaml` / `_zone2.yaml` | vehicle chamber | EN 13129 only: E-022 / E-023 with EN 13129 solar E-077 / E-078 (× E-079), full passengers, full load | cabin mean in E-024 |
| `comfort_uic553_1_zone1.yaml` / `_zone2.yaml` | vehicle chamber | UIC 553-1 only: Table 5.4.4 pairs 40 °C / 800 W/m² (E-080 / E-013) and 35 °C / 700 W/m² (E-083 / E-016), × E-021 | cabin mean in E-092 |
| `user_custom_example.yaml` | vehicle chamber | client-defined conditions, all user-defined | client band |

**Verification** (`tests/test_chamber.py`, `tests/test_procedures.py`;
illustrated in `docs/piece6_procedures.ipynb`):

| Check | Criterion | Result |
|---|---|---|
| Unit room, ideal sensors: measured gross capacity = model coil Q_total (3 inlet states) | 0.1 % | pass (1e-6 at rating) |
| Unit room with sensor accuracy: true value within measured ± U (10 seeds) | always | pass |
| Room / chamber capacity and tolerance limits flagged | — | pass |
| Chamber: 8-probe mean used; held within E-062 once stable | — | pass |
| Ported k-test vs. `k_value_test` | 1e-9 | identical |
| Runner rejects unknown key, unknown step, missing ID, empty assumption in a criterion, bare number, plot-only value, unit mismatch, undeclared parameter | clear message | pass |
| TestResult lists every evidence ID used; flags assumptions, overrides and user values | — | pass |
| Custom procedure runs with user values (and parameter overrides) | — | pass |
| Pull-down: whole-system total enthalpy over soak + pull-down | 0.1 % | pass |

With the verification stand-ins (piece 7 state): the zone II comfort tests
pass (cabin 24.4 °C, EN 13129 and UIC 553-1 alike, as their stand-in inputs
coincide); EN 13129 zone I fails (33.1 °C) and UIC 553-1 zone I fails
(29.1 °C); the pull-down levels off at 28.5 °C, above its 27 ± 1 °C band, and
also exceeds the stand-in chamber cooling capacity (162.6 kW vs 150 kW) because
the lamps now light the larger EXTERIOR roof and side areas. These are
consequences of the stand-in inputs and the verification unit, not statements
about any real coach.

Solar areas use the EXTERIOR dimensions (`exterior_length_m`,
`exterior_width_m`, `exterior_height_m`; evidence E-093…E-095), consistent
with Ae (UIC 553-1 7.2.2): roof = L_ext·W_ext, side = L_ext·H_ext (glazing
included). The chamber air volume subtracts the exterior coach volume.
Interior dimensions remain for the cabin air volume.

## Control and sensors: methods, sources, limitations

**Virtual sensors** (`core/sensors.py`). Each kind has accuracy, resolution,
first-order time constant and sampling period from evidence (assumption until
datasheets are found):

| Kind | Assumed instrument | Accuracy | Resolution | Time constant | Sampling |
|---|---|---|---|---|---|
| temperature | PT100 class A | E-058 | E-096 | E-097 | E-098 |
| humidity | capacitive RH | E-059 | E-099 | E-100 | E-101 |
| dew_point | chilled-mirror hygrometer | E-102 | E-103 | E-104 | E-105 |
| airflow | nozzle / flow meter (relative) | E-060 | E-106 | E-107 | E-108 |

A reading is: true value → first-order lag (exact for piecewise-linear input)
→ + fixed calibration error (one per probe, uniform within ± accuracy,
seeded) → rounded to the resolution → held between sampling instants.
Uncertainty of derived quantities: worst-case sum over channels of the
effect of ± (accuracy + resolution/2).

The **unit test room** now measures humidity with the dew-point hygrometer by
default. With the stand-in accuracies (RH ± 0.02, dew point ± 0.2 K, T ± 0.1 K,
airflow ± 2 %), the gross-capacity uncertainty at the 30 kW rating point drops
from ± 4.98 kW (RH sensors) to ± 2.35 kW (dew point); the true value lies
inside both (`docs/piece7_control.ipynb`, `tests/test_control.py`).

**Setpoint** (`core/control.py`). `SetpointCurve` is piecewise linear in the
outside temperature, flat outside its points, with points E-110…E-115
(assumption, *EN 13129 setpoint curve; believed of the form 22 + 0.25·(T_out −
19) °C above 19 °C; MUST be confirmed from the standard*). It refuses to run
while any point is empty. `FixedSetpoint` is a user-defined constant.

**Controller** (unit-card fields `control_*`, empty = refuse to run):

| Type | Cooling rule | Card fields |
|---|---|---|
| `on_off` | on at sp + db/2, off at sp − db/2 | dead band |
| `staged` | stage k on at sp + db/2 + (k−1)·db, off at sp − db/2 + (k−1)·db; capacity = stage fraction | + `control_stage_fractions` |
| `inverter` | start at sp + db/2; PI u = clamp(kp·e + I, u_min, u_max), anti-windup; stop at sp − db/2 with u = u_min | + kp, ki, min/max fraction |

Heating (all types): heater on at sp_h − db_h/2, off at sp_h + db_h/2 with
sp_h = sp − neutral zone. The neutral zone must exceed (db + db_h)/2, and every
change between heating and cooling passes through "off", so the two never
fight. Minimum on/off times apply to every start and stop. The controller acts
every `control_sample_period` on the reading of a VIRTUAL sensor
(`control_sensor`: `return_air`, one probe, or `cabin_mean`, E-109 probes) —
never on the true state.

**Simulation** (`simulate_controlled`). Between controller samples the coach
(and the sensor lag, as an extra ODE state) is integrated with solve_ivp and
dense output; at the first sample where the controller output changes, the
integration is cut and restarted from that instant, so switching
discontinuities are never smoothed. Each interval of constant output is a
segment; balances are integrated per segment. `ConstantCapacityPlant` is a
verification mode (constant sensible capacity, no coil curve); `UnitPlant`
drives the DX unit (fan continuous, "ventilation" when off). The zone
equations are shared with `simulate` through `ZoneSystem`.

**Verification** (`tests/test_control.py`, verification-only parameters;
illustrated in `docs/piece7_control.ipynb`):

| Check | Criterion | Result |
|---|---|---|
| On/off cycle times vs t = τ·ln((T_start − T_ss)/(T_end − T_ss)), each phase | 0.5 % | +0.025 % (on), +0.019 % (off) |
| Controller acts on the sensor: a +0.5 K calibration error shifts the cabin band by −0.5 K | 0.01 K | pass |
| Minimum on/off times never violated (on/off, staged, inverter; every event) | — | pass |
| Overshoot beyond the dead band grows with the sensor time constant (0 / 60 / 240 s) | strictly increasing | pass |
| Staged uses only the allowed fractions | {0, f₁, f₂} | pass |
| Inverter holds the setpoint at steady state, one start, no stop | 0.2 K | pass |
| Heating and cooling never on together; no direct cooling ↔ heating change | — | pass |
| Neutral zone too small | refused | pass |
| Setpoint curve: exact at its points, linear between, flat outside; refuses empty values | — | pass |
| Total enthalpy with switching (DX unit, passengers) | 0.1 % | pass |
| Verification-mode energy balance with switching; segments contiguous | 0.1 % | pass |
| Dew-point hygrometer: capacity uncertainty < ½ of the RH-based one, truth inside both | — | pass |

In the notebook pull-down (stand-in inputs, sp = 26 °C from the stand-in
curve): on/off makes 12 compressor starts in 4 h; staged makes one and
settles between 26.5 and 27.5 °C (stage 1 alone is too small, see Known
limitations 16); the inverter makes one and holds 25.98 °C. The small
capacity dither at the start of the inverter run is the 0.01 K sensor
resolution acting through the proportional gain.

## CFD and reduced-order model: cases, mesh convergence, calibration, validity range

> **Case 0 has real Fluent results (2 Nov 2026); cases 1 and 2 are still
> `planned`.** Every other number shown as "CFD" in tests and in
> `docs/piece8_cfd_rom.ipynb` is manufactured, verification-only data.

**Case 0 run in Fluent (2 Nov 2026).** Ansys Fluent 2026 R1 Student, 2D double
precision, pressure-based coupled solver, laminar, Boussinesq air (CoolProp
properties at 20 °C, Pr = 0.708), PRESTO! pressure, second-order momentum and
energy. Meshes are uniform 40², 80², 160² quads written by
`ansys/case0_mesh.py` (no GUI meshing; Fluent's mesh check passes). The runs
were driven by `ansys/_fluent_runs/case0/case0_all.py` inside the Fluent GUI
(same set-up as `ansys/run_case0.py`, which drives Fluent from VS Code through
PyFluent). A run only counts as converged when Nu changes by < 1e-7 per 100
iterations **and** the hot and cold wall heat rates balance within 1e-3.

| Ra | Nu 40² | Nu 80² | Nu 160² | apparent order p | Nu extrapolated | GCI fine | max imbalance |
|---|---|---|---|---|---|---|---|
| 10³ | 1.1197 | 1.1183 | 1.1179 | 1.96 | 1.1178 | 0.014 % | 3.2e-6 |
| 10⁴ | 2.2606 | 2.2488 | 2.2457 | 1.95 | 2.2447 | 0.059 % | 2.6e-6 |
| 10⁵ | 4.6190 | 4.5460 | 4.5272 | 1.96 | 4.5208 | 0.179 % | 9.4e-7 |
| 10⁶ | 9.4299 | 8.9809 | 8.8636 | 1.94 | 8.8221 | 0.585 % | 2.5e-7 |

Monotone convergence and p ≈ 2 (the formal order of the schemes) show the
mesh study behaves as theory predicts. **Benchmark comparison (4 Nov 2026):**
against de Vahl Davis (1983), Table V p. 256 (E-117…E-120: 1.118, 2.243,
4.519, 8.800) the extrapolated Nu differs by −0.02 %, +0.07 %, +0.04 % and
+0.25 %: **all four PASS** the 2 % tolerance (E-121, an assumption the team
still has to confirm). Run `python -m validation.case0_compare` to reproduce.
Lesson recorded: Fluent's face convention puts cell c0 on the LEFT of
n0 → n1; the opposite order gives left-handed faces and negative volumes (the
first pilot diverged that way; `tests/test_case0_mesh.py` now checks it).

**Case files** (`ansys/cases/<case_id>/case.yaml`, schema and loader in
`core/cfd_import.py`). A case records what Fluent runs: description, purpose,
Fluent version, status (`planned | running | done`), geometry, parameters,
runs, solver settings (models, schemes, convergence criteria), boundary
conditions and materials, meshes (name, cell count, representative size *h*)
and the results path pattern (`results/{run}_{mesh}.csv`). Every geometry,
boundary-condition and material value is a reference (`E-xxx`, `card:<field>`,
`param:<name>` or `{user_defined: …}`), resolved with unit checks. Unknown
keys, unknown or plot-only evidence, unit mismatches, undeclared parameters and
bare numbers are refused. Empty evidence is listed as an **open item** while a
case is planned and refused once it is running or done. A done case must list
meshes and have a results CSV for every run and mesh. Only `case.yaml`,
scripts and result CSVs go into git (`.gitignore` excludes `*.cas.h5`,
`*.dat.h5`, `*.msh*` — which covers `*.msh` and `*.msh.h5` — `*.wbpj` and
`*_files/`).

| Case | Purpose | Meshes (planned) | Open items now |
|---|---|---|---|
| `case0_devahldavis` | de Vahl Davis square cavity, Ra = 1e3…1e6 (4 runs): verify natural-convection set-up | 40², 80², 160² (h/L) | none (inputs complete) |
| `case1_chamber_section` | chamber section with a coach section: chamber air non-uniformity | 120k / 250k / 500k cells | E-094, E-095 |
| `case2_coach_bay` | one coach bay: zone temperatures for calibration | 150k / 300k / 500k cells | E-026, E-035, E-036, E-077 |

**Case 0 inputs** (`ansys/case0_inputs.py`). For each Ra the cavity side is
L = (Ra ν α / (g β ΔT))^(1/3), so Ra is matched exactly. Air properties come
from CoolProp's "Air" pseudo-pure fluid at the mean temperature (Lemmon et al.
2000 EOS; Lemmon & Jacobsen 2004 transport; Bell et al. 2014), g = E-122, and
β·ΔT must stay below E-123 (0.1). At 20 °C with ΔT = 10 K: L = 9.87 / 21.3 /
45.8 / 98.7 mm, β·ΔT = 0.034. Real-air Pr = 0.708 is 0.29 % below the
benchmark Pr = 0.71 (E-125), and this deviation is printed. The values are
copied into `case0_devahldavis/case.yaml`, and a test keeps the two equal.

**Mesh convergence** (`validation/gci.py`). This is the three-grid GCI of
Celik et al. 2008 (E-116; page to confirm). The apparent order *p* comes from
fixed-point iteration (it handles non-constant refinement ratios), followed by
the Richardson-extrapolated value, e_a, e_ext and GCI_fine = 1.25·e_a/(r^p − 1).
Oscillatory convergence (ε32/ε21 < 0) is flagged. Representative size:
h = (V/N)^(1/3) (3D) or (A/N)^(1/2) (2D).

**Case 0 comparison** (`validation/case0_compare.py`). For each run it reads
the Fluent hot-wall CSV and computes Nu = ∫q dy / (k ΔT) (or takes `Nu_avg`),
applies the GCI to the three finest meshes, and compares the extrapolated Nu
with E-117…E-120. It passes within E-121. E-117…E-120 are literature rows with
EMPTY values, to be transcribed from the paper. Until results, benchmarks or
the tolerance exist, each run is **skipped** with a message saying what is
missing.

**Multi-zone coach** (`core/coach.py`, `MultiZoneCoach`, `simulate_multizone`).
There are N zones along the coach (default front / middle / back). Each zone
has shares of heat capacity, envelope, passengers, solar gain and air volume,
and its own temperature and humidity.
- *Mixing:* neighbouring zones exchange G_mix as an equal mass flow
  m_x = G_mix/c_p in both directions.
- *Supply and return:* supply air reaches zone i with fraction f_i, and return
  air is drawn with weights r_i. Where f ≠ r, the net flow is carried along
  the coach (upwind state).
- *Conservation:* every incoming stream uses the `supply_air` convention, so
  sensible heat, moisture and total enthalpy are conserved exactly. A test
  closes the total-enthalpy balance within 0.1 % with mixing and advection.
- *Single-zone limit:* with G_mix = 10⁷ W/K the model reproduces the
  single-zone pull-down within 0.01 K (0.0002 K achieved). Pieces 3–7 remain
  the reference.
- *Outputs:* per-zone T / W / RH, capacity-weighted mean, the mean at the
  UIC 553-1 measuring points (E-124: centres of the three equal parts), spread
  (max − min) and front-to-back difference.
- *Steady state:* `steady_state` solves the same balances for the steady case,
  and a test checks it against a 40 h dynamic run.

**Reduced-order model calibration** (`core/rom.py`).
- *DOE:* `lhs_design` (scipy `qmc.LatinHypercube`) over named factors
  (supply airflow, outside temperature, solar, occupancy); `write_run_list`
  writes the CSV for the Fluent team.
- *Fit:* `calibrate` fits G_mix, the supply fractions (stick-breaking, so
  they stay in [0, 1] and sum to 1) and the effective solar aperture A_sol by
  least squares on steady zone temperatures. It reports RMS and max error per
  zone and for the spread.
- *Cross-validation:* `leave_one_out` refits without each run and predicts it.
- *Validity range:* the bounding box of the DOE. `run_procedure(...,
  rom_validity=...)` lists every condition outside it in `TestResult.warnings`.

**Verification** (`tests/test_gci.py`, `tests/test_cfd.py`,
`tests/test_multizone.py`, `tests/test_rom.py`; manufactured data only):

| Check | Criterion | Result |
|---|---|---|
| GCI, f0 + C h² with r = 2 (and non-constant r) | p = 2 ± 1e-6, f0 recovered | pass |
| GCI, f0 + C h¹ | p = 1 ± 1e-6 | pass |
| GCI, oscillating sequence | flagged | pass |
| Case files: planned load with open items; done without results / meshes, unknown key or ID, unit mismatch, bare number, plot-only, empty evidence once running | refused, clear message | pass |
| Case 0 inputs: Ra recomputed; β·ΔT < E-123; yaml = script | 1e-12 | pass |
| Case 0 comparison on manufactured results: GCI p = 2, extrapolated Nu exact; pass / fail against stand-in benchmark and tolerance; skips while missing | — | pass |
| Case 0 Fluent results: converged, hot/cold balance < 1e-4, monotone, 1.8 < p < 2.1, GCI < 1 % | — | p 1.94–1.96, GCI ≤ 0.59 % |
| Case 0 mesh files: right-handed faces, closed cells, positive signed areas | exact | pass |
| Multi-zone with large G_mix vs single zone (pull-down, DX unit, humidity; and dry) | 0.01 K | 0.0002 K |
| Multi-zone total enthalpy with mixing and advection | 0.1 % | pass |
| Multi-zone steady state vs long dynamic run | 1e-3 K | pass |
| Calibration, noise-free manufactured data: θ recovered | 1e-6 | pass |
| Calibration, 0.02 K noise: G_mix ±10 %, fractions ±0.01, A_sol ±2 %, RMS ≈ noise | — | G 311.7 (3.9 %), fractions ±0.002, A_sol 0.2 %, RMS ≤ 0.021 K |
| Leave-one-out | max error < 0.15 K | 0.064 K |
| Procedure outside the validity range gets a warning | — | pass |

## Upload cards, assumption packs and the test suite (piece 9)

**What the user gives:** a **coach card** (`data/coaches/<id>.yaml`, template
`data/coaches/_template.yaml`) and a **unit card** (`data/units/<id>.yaml`),
filled from the two datasheets. Every entry has value, unit, source, page and
status (datasheet | standard | literature | assumption). The coach card is
checked for convertible units (mm, kW, MJ/K accepted), plausible ranges (a
width of 2700 m is refused as a typing error) and inside < outside dimensions.
Each filled coach field is written over its evidence row (E-002, E-030, E-031,
E-034..E-041, E-093..E-095) with a provenance label, so the physics code is
unchanged and every result names the card and source it used.

**Assumption packs** (`data/assumptions/*.yaml`, `core/assumptions.py`) fill
evidence rows that are still empty, each with a written basis; they are applied
as overrides labelled `ASSUMED (<pack>): <basis>` and never replace a sourced
value. `evidence.csv` is never edited by a pack. Precedence:
evidence.csv < pack < coach card.

**Test suite** (`core/suite.py`):

    python -m core.suite --coach demo_intercity_coach --unit demo_roof_unit --standards UIC EN --pack demo_pack

runs the unit capacity test (EN 14511-3) plus every procedure of the chosen
standards (UIC: k-value, comfort zone I and II; EN: pull-down, comfort zone I
and II), each test following one standard only. Verdicts: PASS, FAIL,
INVALID (criteria met but the virtual facility could not hold the conditions,
e.g. chamber capacity E-065 exceeded) and NOT RUN (input missing or the model
refused inconsistent data, with the reason). Results are saved to
`results/<time>_<unit>/` (summary.txt, results.csv, one detail file per test)
and always list every assumed input; with assumptions the summary states that
the results are not certified.

**First demonstration results (4 Nov 2026, demo coach + demo 40 kW unit, demo
pack, ALL inputs assumed):** unit capacity PASS (39.2 kW at rating vs 40 kW
card), k-value PASS (1.199 vs 1.2 W/m2K on the card), UIC zone I INVALID
(cabin 24.7 degC in band, but the assumed 150 kW chamber is too small), pull-down
FAIL (2.07 h vs 1 h assumed limit), EN zone I FAIL (cabin 28.8 degC at 45 degC
outside), both zone II tests FAIL by over-cooling (19.9 degC) because the unit
runs at fixed full load (see limitation 22). The Kaeser-Noske DHF14 (4 kW)
passes its own capacity test but cannot cool an 80-seat coach (cabin
55-66 degC): it is a much smaller unit.

## Coach library and air distribution model (steps A and B)

**Coach types** (`data/coach_types/*.yaml`, built by `core/coach_geometry.py`):
intercity coach (EN 13129 / UIC 553), suburban EMU car and metro car
(EN 14750-1). Each type is a recipe of typical values (body, doors, windows,
seats, standing density, roof units, duct type); `build_coach()` places every
door, window, seat group, outlet (segments of about 1 m covering the whole
interior) and return grille and derives the air
volume, envelope area Ae, glazing area and design passengers from that one
drawing, so they always agree. EOG designs units per coach type, so the
types are generic, not specific vehicles; the coach designer screen lets
the user change them and pass the result to the tests.

**Air distribution** (`core/airflow.py`, screen *Air distribution*): a
steady zonal model. The cabin is cut into cells about 1 m long, three
across (left / aisle / right) and three high (floor 0-0.5 m, occupied
0.5-1.7 m, upper). In every cell it solves the balance of air mass,
sensible heat, moisture and CO2:

- supply: each roof unit's air is split over its outlets with
  `q_i ~ sqrt(1 - nu * d_i / d_max)` (outlets far from the unit get less;
  nu = 0.30 slots, 0.05 perforated ceiling, 0.40 side nozzles), and each
  jet delivers to the upper / occupied / floor layer in a fixed split
  (cold air falls; `jet_reach`);
- net air movement between cells: potential flow from the outlets to the
  return grilles and leakage (exactly mass-conserving);
- mixing between cells: proportional to the local supply (jet entrainment)
  plus a background exchange, plus overturning where a lower cell is warmer
  than the one above;
- sources: envelope conduction spread by inside surface, sun on the roof and
  sunny side (sol-air excess), sun through the glass, passengers in their
  seats or on the free floor (70 W sensible, 50 W latent, 5.2e-6 m3/s CO2
  each), equipment at the ceiling;
- the units: one `DXUnit` per roof unit, fed by the air at its return
  grille; supply state and cabin state are iterated to convergence. With a
  setpoint, a common part load is found by bisection; if full load is not
  enough the result is flagged *capacity limited*.

Checks (tests/test_airflow.py): energy and air-mass residuals below 1e-9,
left/right symmetry without sun, sunny side warmer, strong mixing tends to
a uniform cabin, more passengers give more CO2, setpoint held by part load,
capacity limit reported. The mixing and jet parameters are typical values
until the Ansys coach-bay cases calibrate them (step F).

## Doors, station stops and the thermostat over time (step C)

`core/transient.py`, screen *Doors and station stops*, scenarios in
`data/scenarios/*.yaml` (single door opening, metro peak hour, suburban
outbound, intercity station stop; every timing is labelled ASSUMED with its
basis until the operator's timetable is available).

- Same cells, air movement, mixing and sources as the steady model; the run
  starts from the steady solution at the setpoint with the doors closed.
- Heat storage: the air of each cell plus a lumped interior mass node per
  cell (seats, panels, body), coupled by h = 8 W/(m2 K) over 1.5 x the
  envelope inside surface; total 0.2 MJ/K per metre of body (assumptions).
- Door opening: two-way exchange through a large vertical opening,
  Q = (Cd/3) W sqrt(g H^3 |dT| / T) each way (Brown & Solvason 1962,
  Cd = 0.6), driven by the cabin air around the door and spread over the
  cells within about 2 m of it (gravity current; assumption to calibrate).
- Passengers change linearly while the doors are open (boarding and
  alighting); sources are recomputed.
- Thermostat: `core.control.Controller` from the unit card's control_*
  fields, reading the return-air cell of its unit (or the cabin mean);
  "off" = fan only. The supply temperature follows a capacity change with a
  60 s lag (assumption).
- Implicit Euler, dt = 2 s; the sensible energy balance of every step is
  exact and checked over the run (tests/test_transient.py: residual
  < 1e-9, no-event run stays at the steady state, hand-calculated door flow,
  longer dwell and both sides let in more heat, staged control only uses
  its stage capacities).
- Outputs: probes (door zone, mid-car, return air), unit capacity, coil and
  door heat, CO2, per-stop rise and recovery time, and frames every 5 s for
  the animation (step E uses the same frames in 3D).
- Rise at a stop (`TransientResult.stop_rises`, `stop_windows`): occupied
  mean from just before the doors open to its peak, looking until the next
  stop opens or two minutes after the doors close, whichever comes first.
  (Before 25.11.2026 the window ran two minutes past the doors closing even
  when the next stop had already opened, so with stops every two minutes a
  stop could be charged with the next one's peak; the screen table and the
  metric now use the same window: tests/test_transient.py.)

## Virtual sensors (step D)

`core/probes.py`, screen *Sensors*. Layout `uic553_1`, from UIC 553-1 2nd ed.
(Oct 2005), checked in a public copy whose figures are not legible:

| Group | Where | Evidence |
|---|---|---|
| C, mean room temperature | centre of each third of the passenger area, on the diagonal (left, aisle, right), at 1.1 m and 1.7 m; Tim = mean of the 1.1 m points | App. C p. 28, 7.2.2; E-124 (Fig. 3 reading, to confirm), E-012, E-126 |
| V, vestibules | on the door axis, 0.5 m from each door, 1.1 m | App. C; E-127 |
| D, comfort seats | window seat next to the entrance and near the saloon centre: ankle 0.1, abdomen 0.6, head 1.1 m, plus a 1.7 m point | App. D p. 29, App. E; ISO 7726 heights E-128..E-130 |
| S, standing passenger | aisle, 1 m from mid-car: 0.1, 1.1, 1.7 m (our addition for urban cars) | ISO 7726, E-128, E-131 |
| U, unit sensor | return grille of each unit (or cabin mean) | unit card control_sensor |
| OUT | 0.1 m outside the side wall | 7.2.3 p. 12, E-132 |

Not placed: App. G (three most unfavourable seats by air velocity, E-133)
needs air speeds (CFD). EN 13129 and EN 14750-1 layouts and comfort limits
wait for the standard text. A sensor reads the cell model with
`core/cellfield.py`: linear between cell centres along the coach, across the
width (left / aisle / right centres) and in height (0.25 m, 1.1 m, upper
centre), constant beyond the outermost centres -- the 3D view colours its
slices with the same rule; outputs: Tim, spread of the 1.1 m points, head
minus ankle, unit sensor minus Tim, and the same sensors over a time run
(tests/test_probes.py).

## 3D air view (step E)

Screen *3D air view*. `ui/scene3d.py` packs a run (a station-stop scenario
from `core/transient.py`, or a steady state from `core/airflow.py`) into one
self-contained HTML page; `ui/assets/viewer3d.js` draws it with three.js r149
(MIT, vendored in `ui/assets` with its licence; works offline, also as a
download). **Nothing in the view is drawn by eye -- every colour and movement is
one of the models' numbers:**

| What you see | Where it comes from |
|---|---|
| body, doors, windows, seats, roof units, outlets, return grilles | `core/coach_geometry.py` (type templates, to be replaced by EOG drawings) |
| colour of the slices (temperature, CO2, air age) | the cell values, trilinear between cell centres (`core/cellfield.py`, the same rule as the sensors); *Model cells* shows the raw cells |
| air particles | `core/tracers.py`, ported line by line to the browser (below) |
| door exchange (arrows, inflowing parcels, HUD) | Brown & Solvason as in `core/transient.py`; the run's own value per door and frame |
| air age | `core/ventilation.py` (below) |
| sensors | `core/probes.py` (UIC 553-1 / ISO 7726), hover shows reading and evidence |
| number of passengers | occupancy x design load of the scenario at each moment |

**Air movement as a field** (`core/flowfield.py`). The model's net face flows
become a velocity field by staggered (MAC) interpolation (Harlow & Welch 1965,
Phys. Fluids 8, 2182): inside a cell each component is linear between the two
faces in its direction, so the divergence of the field in a cell is exactly the
cell's source minus sink. Each mixing conductance G is the same exchange as
Fickian diffusion with D = G d / (rho A).

**Air particles** (`core/tracers.py`). Each stands for the same mass of air.
They leave each outlet in proportion to its supply share and fly to the cells
where the model deposits that air (layer from the jet reach, column from the
outlet); they move with the mean field plus a Langevin turbulent velocity
(Thomson 1987, J. Fluid Mech. 180, 529-556, well-mixed condition, with the
model's D and T_L = 1 s, E-134); they leave by the return grilles and leakage at
the cell's rate; an open door swaps rho Q each way with the cells around it,
using the same weights as `core/transient.py` (inflow through the upper half
when the outside is warmer). Each particle carries its age and origin (unit,
door, already inside).

**Age of air** (`core/ventilation.py`). Local mean age of supply air
(Sandberg 1981, Building and Environment 16(2), 123-135; ISO 16000-8): the
age obeys the model's own transport, M tau = m_air, with age 0 in the supply
(E-135). Air change effectiveness E = tau_n / <tau>_occupied layer (ANSI/ASHRAE
129, E-136) and air exchange efficiency eps_a = tau_n / (2 <tau>). Demo unit,
40 degC, 800 W/m2, doors closed:

| Coach type | tau_n (cabin air / supply) | mean age, occupied layer | E (1 = perfect mixing) | eps_a |
|---|---|---|---|---|
| intercity coach | 74.9 s | 78.3 s | 0.96 | 48 % |
| metro car | 28.7 s | 29.8 s | 0.97 | 48 % |
| suburban EMU car | 34.3 s | 35.7 s | 0.96 | 48 % |

Ceiling supply with strong jet mixing is close to perfect mixing, the floor
layer gets supply air last; Ansys can compute the same age field (Fluent
user-defined scalar) for the calibration in step F.

**Verification** (`tests/test_flowfield.py`, `test_ventilation.py`,
`test_tracers.py`, `test_scene3d.py`, `test_viewer3d_browser.py` -- the last one
runs the page in Chromium and is skipped where Playwright is not installed):

| Check | Criterion | Achieved |
|---|---|---|
| flow field: net outflow of every cell = source - sink (all types) | < 1e-12 kg/s | 3.5e-15 kg/s |
| velocity on a face = face flow / (rho A); D = G d / (rho A) | 1e-6 rel. | pass |
| outflow-weighted age of the air leaving = tau_n (exact identity) | 1e-9 rel. | pass |
| perfect-mixing limit: uniform age = tau_n, E = 1, eps_a = 50 % | 1e-4 rel. | pass |
| browser vs Python at 250-400 random points: velocity / diffusivity / temperature | 1e-9 m/s, 1e-6 m2/s, 1e-4 K | identical / 4e-8 / 1.5e-6 K |
| sensor reading (Python) vs the colour under it (browser) | 0.011 K (data rounded to 0.01 K) | 0.008 K |
| door exchange in the browser vs the run | 1e-6 m3/s | identical |
| particles stay spread like the air mass, doors closed (6000, 70 s) | - | within 2.2 % per layer and column |
| same with the doors of one side open (0.5 m3/s each) | - | within 4.2 % |
| particles' mean age vs the model's age, per layer | - | 0.997 to 1.054 |
| browser CPU work per frame, 5000 particles | < 16 ms (60 fps) | about 5 ms |

**Display-only values** (not model inputs; said so in the view's *What you
see* panel): jet flight speeds 1.2 / 0.5 / 1.5 m/s (slot / perforated / nozzle,
only how long a jet is visible), a parcel's temperature mixing to the local
value in 3 s, door leaves sliding in 2.5 s, the moving track (11 m/s between
stops), passengers walking at 1.1 m/s, seat order and standing places (near the
doors first, up to about 9 people/m2 for crush loads), passenger shapes.

## The interface (ui/)

`streamlit run ui/app.py` (or double-click `ui/run_ui.bat`). The interface only
shows what `core/` computes; no physics lives in `ui/`.

| File | What it does |
|---|---|
| `ui/app.py` | page set-up, top navigation, eight screens |
| `ui/kit.py` | the look: one stylesheet and small HTML blocks (statement header, KPI strip, gauges, chips, tables, figures) |
| `ui/models.py` | runs of the models for the screens, each set-up solved once and kept; the default set-ups are solved in the background when the app opens |
| `ui/setup.py` | set-up panels shared by screens (coach choice, the steady operating point used by Air distribution, Sensors and 3D) |
| `ui/drawing.py`, `ui/airviz.py` | coach drawings and air maps as inline SVG, coloured from the theme |
| `ui/anim.py` | 2D playback of a time run (Doors & stops) |
| `ui/scene3d.py`, `ui/assets/` | 3D air view |
| `ui/views/*.py` | one file per screen |
| `ui/static/` | fonts (Geist, Geist Mono, Unbounded, Instrument Serif; SIL Open Font License) and the overview images |
| `.streamlit/config.toml` | light and dark theme, fonts |

Rules the screens follow:

- Every number on a screen is read from a model result, a card, the evidence
  register or a saved run; headlines are written from those numbers.
- Light and dark theme: the app follows the computer's setting; switch in the
  menu (three dots, top right): System, Light or Dark. Drawings take their
  colours from the theme; the data colour scales are the same in 2D and 3D.
- Inputs live in set-up panels: nothing is solved until *Solve* / *Run* is
  pressed, and a solved set-up is kept, so going back is instant. Values stay
  when moving between screens.
- `tests/test_ui_pages.py` opens every screen with Streamlit's AppTest and runs
  the seven tests through the Run screen.

## Learning engine: foundation

`core/learn/` will calibrate the cell model (`core.airflow` + `core.transient`)
against reference data. Phase 1 builds the foundation only: **nothing is
calibrated yet, and no screen uses it.** Calibrated values will reach the
screens only through saved calibrations (phases 2 and 3). `core/rom.py` is a
separate tool that calibrates the multi-zone coach, and it is unchanged.

- **Parameters** (`core/learn/params.py`): there are 19 tunable values. They
  are read from `AirModelParams` and `DynParams` (never copied), so the
  dataclass defaults are the typical values:
  - c_vertical, c_floor, c_lateral, u_background and c_buoyancy;
  - jet reach per duct type, as a stick-breaking pair (upper share, then the
    occupied share of the rest);
  - duct non-uniformity per duct type;
  - capacity per metre;
  - h_interior × interior_area_factor, tuned as **one** product with the split
    kept;
  - door_cd, door_spread_m and supply_lag_s.

  Positive values use a log transform and fractions use a logit.
  `to_vector`, `from_vector` (built with `dataclasses.replace` and new dicts),
  `typical()`, `bounds()` and `parameter_table()` are provided. The typical
  vector gives back the defaults bit for bit. Prior ranges and model-error
  sigmas are in `data/calibration/priors.yaml`; they are all user-defined, see
  "Open evidence items".
- **Reference scenarios** (`core/learn/scenarios.py`): each scenario lives in
  `data/reference/<id>/` as `scenario.yaml` plus `observations.csv`. There are
  three kinds: steady, door_event and pulldown. Each has a status
  (manufactured, cfd or measured) and a source. The coach is a type, a recipe
  or a **bay**; the unit is a card or a **prescribed supply**.
  - Every input is an evidence ID or `{user_defined, unit, note}`. Units are
    converted explicitly; for example, passengers become a fraction of the
    design passengers.
  - The loader refuses: unknown keys, unit mismatches, bare numbers, `param:`
    and `card:` references, observations without sigma, and cfd or measured
    data without a source.
  - Observation rows are `quantity` (zone_mean, probe, metric or series),
    `where`, `t`, `value`, `unit` and `sigma`.
- **CFD Case 2 → scenario** (`from_cfd_case(case, run)`): this refuses a case
  that is not `done`.
  - The observations are the fine-mesh values, and sigma is the GCI band
    (`validation.gci`) from the three meshes.
  - Where convergence is oscillatory or the GCI fails, sigma is the largest
    mesh difference and the row is flagged.
  - The Case 2 case file now has an optional `model_cells` field: the zones
    are the model's cells (floor 0–0.5 m, occupied 0.5–1.7 m, upper to the
    ceiling, times the left, aisle and right thirds), the coach type and the
    bay centre. The loader checks that the layers equal `core.airflow.Z_EDGES`.
    Cases without the field load as before.
- **Bay geometry**: `core.coach_geometry.build_bay(type, x_centre, length)`
  cuts a 2 m slice with symmetry ends.
  - No new equations are needed. A new `CoachGeometry.ends` option
    (`"walls"` by default, `"symmetry"` for a bay) drops the end walls from
    the envelope and the end cells.
  - Outlets are merged over the bay, so the duct non-uniformity has no effect
    inside it.
  - There are no doors. The bay has its own return grille, and its share of
    the supply comes from a `PrescribedSupplyUnit` (`core/learn/supply.py`).
- **Transient options**:
  - `Scenario.initial = {T_C, RH}` (default None, which keeps today's steady
    start) starts the air and the interior mass uniform, with CO2 at the
    outside level.
  - `simulate(..., refresh_buoyancy=True)` (default off, allowed only with
    `initial`) recomputes the buoyant overturning every step.
  - A test checks that existing results equal the values from the code before
    this phase.
- **Prediction** (`core/learn/predict.py`): one value per observation row.
  - Steady scenarios: zone means and probes come from the cell field
    (`core.cellfield.sample`), and metrics are occupied mean, spread,
    head − ankle (E-130/E-128) and others.
  - Time runs: series are interpolated to the observation times.
  - `predict_many` runs in parallel worker processes with one BLAS thread
    each.
- **Manufactured twins**: `python -m core.learn.make_twins` writes 9 scenarios
  (399 observations) to `data/reference/_manufactured/`, all labelled
  **MANUFACTURED: synthetic, not real data**:
  - six steady scenarios (metro, suburban and intercity; 28–40 °C, with and
    without sun, 30–100 % occupancy; held or at fixed part load) with zone
    means, probes, spread and head − ankle;
  - one door opening and two metro stops;
  - a pull-down from a 45 °C soak.

  The values come from a hidden parameter set (inside the priors, 55 % of the
  way from typical to a bound) plus Gaussian noise of the stated sigma. The
  hidden truth and the noise-free values are in `_manufactured/_truth/`, which
  only the tests read. One evaluation of all twins takes about 10 s with 8
  worker processes and about 17 s in one process (this PC, Nov 2026).

## History: saved runs and the team card library (store/)

Every test run made in the interface can be kept, with exactly what produced
it, so the team can find it again, run it again or compare it with another run.

**Where it is kept.** `store/db.py` connects to the team Postgres database
(Supabase) when `.streamlit/secrets.toml` (or the Secrets box of Streamlit
Community Cloud) has a `[database]` section; see
`.streamlit/secrets.example.toml`. Without it, history goes to a local file,
`_local/history.db`, so the software works offline. Both files are git-ignored.
The tables are created on Postgres by `store/migrations/001_history.sql`
(applied to the team project on 7 Dec 2026); the local file gets the same
tables automatically.

**What is stored** (`store/history.py`):

| Table | One row per | Holds |
|---|---|---|
| `cards` | version of a coach or unit card | kind, card id, version, name, the YAML text, content fingerprint (sha256), who saved it, when |
| `runs` | test run | who, when, title, the coach and unit card versions, standards, assumption pack (name and file text), sensors, git commit of the software, sha256 of `evidence/evidence.csv`, verdict counts |
| `run_results` | test inside a run | test, standard, verdict, key result, reason, number of assumed inputs, full detail text |

Rules that keep it traceable:

- A saved card version can never be edited (a database trigger refuses it).
  Changed content becomes the next version; identical content (same fields,
  whatever the comments) re-uses the existing version.
- A run points at the exact card versions it used. The History screen warns
  when `evidence.csv` or the assumption pack has changed since a run, because
  running it again would then use today's files.
- Saving never blocks a test: without a name, or with the database
  unreachable, the run still happens and the Results screen says why it was
  not kept.
- Row level security is on and the Supabase Data API is off: only the
  software, with the database password, reads or writes.

**In the interface.** "Run a test" has a *Your name* box and a third card
source, *Team library* (any saved version). An uploaded card can be saved to
the library with *Save to the team library*. The *History* screen lists runs
(filter by person, search by coach, unit or title), opens one (tests, card
versions, software version, full detail), runs it again from its saved cards,
downloads the cards, and compares two runs test by test and field by field.

Verification: `tests/test_store.py` (versions, no-edit trigger, round trip of
a real suite run, filters, compare, cascade delete, settings, migration file
in step with the table definitions). The same code was also checked against a
local Postgres 16 set up with the migration file.

## Known limitations

1. **No latent degradation**: moisture held on the wet coil is not
   re-evaporated into the supply air during compressor off-cycles — now
   relevant, since on/off and staged control cycle the compressor; the cabin
   humidity during cycling is therefore underestimated.
2. **No part-load degradation curve** (PLF): cycling losses are ignored.
3. **No airflow capacity curve**: capacity does not change with airflow other
   than through the bypass factor.
4. Generic EnergyPlus capacity curve (E-042…E-047) until real unit data; curve
   validity limits unknown (E-048), so the extrapolation flag is `None`.
5. No compressor power (EIR curve E-049 empty): no COP, and outdoor-room /
   chamber plant loads exclude compressor heat.
6. Procedures (piece 6) still run the unit at a fixed part load; the
   controller (piece 7) is available in `core.control` but not yet called
   from procedure files.
7. Single-zone coach: perfectly mixed cabin air, one lumped heat capacity, no
   wall thermal lag, no infiltration.
8. No condensation in the cabin: RH can exceed 100 % without dehumidification.
9. Chamber air is one well-mixed volume; no spatial non-uniformity of air
   temperature, humidity or lamp irradiance (CFD later).
10. Facilities use ideal control (rooms / chamber exactly at setpoint while
    capacity suffices); the plant-capacity check is quasi-steady and ignores
    humidity control.
11. Solar areas are the exterior box (roof L·W, sides L·H), not the developed
    (curved) surface; opaque surfaces use the coach-average k; lamp spectrum
    and incidence are ignored.
12. Fan motor heat is entirely in the air stream; fan power from the card has
    no measurement uncertainty.
13. The rated capacity is taken as the coil's gross capacity at the
    (derived) coil-inlet rating state, for both rating references.
14. Virtual sensors have a fixed calibration error, resolution, first-order
    lag and sampling — no random noise or drift. The uncertainty bound covers
    calibration and resolution only, not the dynamic lag error, so measured
    means must come from (near) steady periods.
15. The single-zone cabin has one air temperature: return_air and cabin_mean
    control sensors see the same air and differ only in probe count and
    errors (location effects need a multi-zone / CFD model).
16. Inverter capacity is modelled as the coil part-load fraction (same L1 coil
    averaging as compressor cycling); no compressor-speed map, no minimum
    speed dynamics. Staged control settles with an offset when stage 1 alone
    is too small (cabin between sp + db/2 and sp + 3·db/2 for two stages).
17. Controller interlocks: minimum on/off times apply to starts and stops
    only, not to stage or capacity changes while running.
18. **The 512K-cell licence limit prevents a fine full-length coach model.**
    CFD covers a chamber section (case 1) and one coach bay (case 2) only.
19. **The front-to-back spread depends on how the coach section is extended**
    to the full coach (zone shares, G_mix, supply and return distribution).
    The calibrated multi-zone parameters are only as good as that extension
    and are valid only inside the DOE bounding box.
20. Only Case 0 (the benchmark) has CFD results, and it passes; cases 1 and 2
    are planned, the 2 % tolerance (E-121) awaits team confirmation, and the
    multi-zone parameters have only been calibrated on manufactured data.
21. The multi-zone ROM is calibrated on steady, sensible-only zone
    temperatures (uniform humidity); dynamic and latent behaviour between
    zones is not calibrated.
22. **Comfort and pull-down procedures run the unit at a fixed part load**
    (full load); the thermostat built in piece 7 (core.control) is not yet
    wired into the procedure runner, so a unit that would cycle down
    over-cools the cabin in mild zones (zone II demo: 19.9 degC). Next step:
    a `controlled` unit mode using the unit card's control_* fields and the
    setpoint curve E-110..E-115.
23. Demonstration results rely on the demo coach card, demo unit cards and
    demo assumption pack: every value there is an assumption with a basis,
    to be replaced by EOG data and the standard pages.
24. The air distribution model is steady (doors closed, constant conditions)
    and has no air speeds: draught at a seat needs CFD. Its mixing and jet
    parameters are typical values, so differences between designs are more
    reliable than absolute temperatures until the Ansys calibration.
25. Coach types are generic typical vehicles, not EOG drawings; replace the
    type values with real drawings when available.
26. The door model has no platform wind, train pressure or passenger
    pumping, so real door exchange can be higher; the door spread, interior
    mass and coil lag are typical values to calibrate (Ansys door case,
    pull-down test).
27. Sensor placement follows UIC 553-1 as read from a text copy without its
    figures (diagonal, seat symbols to confirm); EN 13129 / EN 14750-1 layouts and
    comfort limits are not in yet; vertical differences come from the three-layer
    model.
28. The 3D view shows the zonal model, not CFD: inside a cell the air movement
    is interpolated from the cell-to-cell flows, supply jets are drawn as
    straight schematic paths, and local air speeds (draught near outlets) are
    not resolved -- that needs CFD (step F).
29. The air-age field is for doors closed (steady flows). During a stop the
    door air shows only in the particles' own ages and origins.
30. The particles always move in real time; when the timeline runs faster
    than 1x, the air motion is a live sample of the current state (tick
    *real time at doors* to watch each door opening in real time).
31. The 3D view needs WebGL; it is tested in Chromium (headless, software
    rendering). The page is about 1-2.5 MB.

## Open evidence items

Every evidence row still marked `assumption`, `plot-only assumption`, "to
confirm" or "confirm against the PDF", grouped by who could supply it.
`tests/test_registry.py` fails if an open item is missing from this table. The
EOG grouping is a first guess at that party's scope — reassign rows as needed.
Unit-card fields (e.g. the DHF14's missing rating condition, rating reference
and control type) are reported by `UnitCard.report()`.

**Team (coach thermal data doc)**

| ID | Item | Value | Status | Source / clause | What is open |
|---|---|---|---|---|---|
| E-002 | Coach overall heat transfer coefficient (k-value) | 1.2 W/m2K | assumption | - | placeholder value; needs coach-specific k (test or datasheet) |
| E-034 | Reference coach interior length (air volume) | *empty* | assumption | - | value missing; to confirm |
| E-035 | Reference coach interior width (air volume) | *empty* | assumption | - | value missing; to confirm |
| E-036 | Reference coach interior height (air volume) | *empty* | assumption | - | value missing; to confirm |
| E-037 | Reference coach exterior developed surface Ae (definition E-008) | *empty* | assumption | - | value missing; to confirm |
| E-038 | Reference coach glazing area per side | *empty* | assumption | - | value missing; to confirm |
| E-039 | Reference coach number of seats | *empty* | assumption | - | value missing; to confirm |
| E-040 | Reference coach effective interior heat capacity (air + interior mass) | *empty* | assumption | - | value missing; to confirm |
| E-041 | Reference coach equipment heat load | *empty* | assumption | - | value missing; to confirm |
| E-093 | Reference coach exterior length (solar areas) | *empty* | assumption | - | value missing; to confirm |
| E-094 | Reference coach exterior width (solar areas) | *empty* | assumption | - | value missing; to confirm |
| E-095 | Reference coach exterior height (solar areas) | *empty* | assumption | - | value missing; to confirm |
| E-117 | de Vahl Davis benchmark: average Nusselt number, Ra = 1e3 | 1.118 | literature | de Vahl Davis 1983, Int. J. Numer. Methods Fluids 3, 249-264 / Table V, p. 256 | value from Table V (Nu-bar), cross-checked in later papers; confirm on the printed page |
| E-118 | de Vahl Davis benchmark: average Nusselt number, Ra = 1e4 | 2.243 | literature | de Vahl Davis 1983, Int. J. Numer. Methods Fluids 3, 249-264 / Table V, p. 256 | value from Table V (Nu-bar), cross-checked in later papers; confirm on the printed page |
| E-119 | de Vahl Davis benchmark: average Nusselt number, Ra = 1e5 | 4.519 | literature | de Vahl Davis 1983, Int. J. Numer. Methods Fluids 3, 249-264 / Table V, p. 256 | value from Table V (Nu-bar), cross-checked in later papers; confirm on the printed page |
| E-120 | de Vahl Davis benchmark: average Nusselt number, Ra = 1e6 | 8.800 | literature | de Vahl Davis 1983, Int. J. Numer. Methods Fluids 3, 249-264 / Table V, p. 256 | value from Table V (Nu-bar), cross-checked in later papers; confirm on the printed page |
| E-121 | Case 0 acceptance tolerance on average Nusselt number (relative) | 0.02 | assumption | - | set to 2 % on 4 Nov 2026; team to confirm |

**EOG (supplier / product data)**

| ID | Item | Value | Status | Source / clause | What is open |
|---|---|---|---|---|---|
| E-003 | XPS thermal conductivity | 0.032 W/mK | datasheet | Ravatherm XPS X PLUS datasheet / to confirm | page / product variant to confirm |
| E-030 | Opaque surface solar absorptance | *empty* | assumption | ASHRAE Fundamentals Ch.18 / glazing datasheet, to find | value missing; check against the PDF |
| E-031 | Glazing total solar energy transmittance (g-value) | *empty* | assumption | ASHRAE Fundamentals Ch.18 / glazing datasheet, to find | value missing; check against the PDF |

**Unit manufacturer / EnergyPlus data (unit performance)**

| ID | Item | Value | Status | Source / clause | What is open |
|---|---|---|---|---|---|
| E-048 | DX cooling capacity curve validity limits (x: inlet wet-bulb; y: outdoor dry-bulb) | *empty* | assumption | - | value missing; until filled the extrapolation flag is None |
| E-049 | DX EIR (power) curve coefficients | *empty* | assumption | - | value missing; needed only for compressor power |
| E-050 | Rated sensible heat ratio fallback (unit datasheet gives no SHR) | *empty* | assumption | - | value missing; coil refuses to run for cards without SHR |
| E-051 | DHF14 coil-inlet wet-bulb at rating (ILLUSTRATION ONLY) | 19.4 degC | plot-only assumption | AHRI-style value chosen for illustration; not on the DHF14 datasheet | PLOT-ONLY: illustration value, refused by registry for any calculation |
| E-109 | Number of cabin temperature probes for control (cabin_mean) | *empty* | assumption | - | value missing |

**Test facility operator (CETEMET / unit test lab, sensor certificates)**

| ID | Item | Value | Status | Source / clause | What is open |
|---|---|---|---|---|---|
| E-052 | Unit test room: indoor room dry-bulb control tolerance | *empty* | assumption | - | value missing; to confirm |
| E-053 | Unit test room: indoor room relative humidity control tolerance | *empty* | assumption | - | value missing; to confirm |
| E-054 | Unit test room: outdoor room dry-bulb control tolerance | *empty* | assumption | - | value missing; to confirm |
| E-055 | Unit test room: outdoor room relative humidity control tolerance | *empty* | assumption | - | value missing; to confirm |
| E-056 | Unit test room: indoor room conditioning capacity limit | *empty* | assumption | - | value missing |
| E-057 | Unit test room: outdoor room conditioning capacity limit | *empty* | assumption | - | value missing |
| E-058 | Virtual temperature sensor accuracy (+/-) | *empty* | assumption | - | value missing |
| E-059 | Virtual relative humidity sensor accuracy (+/-) | *empty* | assumption | - | value missing |
| E-060 | Virtual airflow measurement accuracy (+/- relative) | *empty* | assumption | - | value missing |
| E-061 | CETEMET full-coach climatic chamber inside dimensions (L x W x H) | 28 x 5 x 5.5 | literature | ENAC accreditation news page (CETEMET full-coach chamber) | confirm against CETEMET / ENAC data |
| E-062 | Vehicle chamber air temperature control tolerance | *empty* | assumption | - | value missing |
| E-063 | Vehicle chamber relative humidity control tolerance | *empty* | assumption | - | value missing |
| E-064 | Vehicle chamber heating capacity | *empty* | assumption | - | value missing |
| E-065 | Vehicle chamber cooling capacity | *empty* | assumption | - | value missing |
| E-066 | Vehicle chamber air temperature ramp-rate limit | *empty* | assumption | - | value missing |
| E-096 | Temperature sensor resolution | *empty* | assumption | - | value missing |
| E-097 | Temperature sensor first-order time constant | *empty* | assumption | - | value missing |
| E-098 | Temperature sensor sampling period | *empty* | assumption | - | value missing |
| E-099 | Relative humidity sensor resolution | *empty* | assumption | - | value missing |
| E-100 | Relative humidity sensor first-order time constant | *empty* | assumption | - | value missing |
| E-101 | Relative humidity sensor sampling period | *empty* | assumption | - | value missing |
| E-102 | Dew-point hygrometer (chilled mirror) accuracy (+/-) | *empty* | assumption | - | value missing |
| E-103 | Dew-point hygrometer resolution | *empty* | assumption | - | value missing |
| E-104 | Dew-point hygrometer first-order time constant | *empty* | assumption | - | value missing |
| E-105 | Dew-point hygrometer sampling period | *empty* | assumption | - | value missing |
| E-106 | Airflow measurement resolution (relative) | *empty* | assumption | - | value missing |
| E-107 | Airflow measurement first-order time constant | *empty* | assumption | - | value missing |
| E-108 | Airflow measurement sampling period | *empty* | assumption | - | value missing |

**Standard documents and literature (UIC 553, UIC 553-1, EN 13129, EN 14750, EN 14511, ASHRAE, CFD benchmarks)**

| ID | Item | Value | Status | Source / clause | What is open |
|---|---|---|---|---|---|
| E-001 | Passenger sensible heat | 120 W/person | standard | UIC 553 / to confirm | CONFLICT with E-025 (sensible vs. total 120 W/person); clause to confirm |
| E-005 | Specific heat of dry air (enthalpy formula) | 1.006 kJ/(kg.K) | standard | ASHRAE Handbook Fundamentals 2017, Ch.1 / Eq. 32 | equation number: Eq. 32 vs. Eq. 30 (psychrolib) |
| E-006 | Enthalpy of water vapour at 0 C (formula constant) | 2501 kJ/kg | standard | ASHRAE Handbook Fundamentals 2017, Ch.1 / Eq. 32 | equation number: Eq. 32 vs. Eq. 30 (psychrolib) |
| E-007 | Specific heat of water vapour (formula constant) | 1.86 kJ/(kg.K) | standard | ASHRAE Handbook Fundamentals 2017, Ch.1 / Eq. 32 | equation number: Eq. 32 vs. Eq. 30 (psychrolib) |
| E-008 | k-value reference area definition (inner, outer or mean surface) | exterior developed surface Ae incl. roof insulation | standard | UIC 553-1, 2nd ed. 2005 / 7.2.2 | check against the PDF |
| E-009 | k-test temperature difference (inside - outside) | 25 +/- 5 K | standard | UIC 553-1, 2nd ed. 2005 / 7.2.3 | check against the PDF |
| E-010 | k-test outside (chamber) temperature | 5 +/- 2 degC | standard | UIC 553-1, 2nd ed. 2005 / 7.2.3 / Table 117 | DISCREPANCY: +/-5 K (text) vs. +/-2 K (Table 117); +/-2 K used |
| E-011 | k-test steady-state window | 3 h | standard | UIC 553-1, 2nd ed. 2005 / 7.2.3 | check against the PDF |
| E-012 | Interior temperature measuring height | 1.1 m | standard | UIC 553-1, 2nd ed. 2005 / 7.2.2 / App. C, p. 28 | checked in a public copy of the 2nd ed. (Oct 2005) |
| E-013 | Solar intensity, Zone I, 40 degC case | 800 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-014 | Solar intensity, Zone I, 28 degC case | 600 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-015 | Solar intensity, Zone I, 22 degC case | 500 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-016 | Solar intensity, Zone II, 35 degC case | 700 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-017 | Solar intensity, Zone II, 28 degC case | 600 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-018 | Solar intensity, Zone II, 22 degC case | 500 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-019 | Solar intensity, Zone III, 28 degC case | 600 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-020 | Solar intensity, Zone III, 22 degC case | 500 W/m2 | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 | check against the PDF |
| E-021 | Solar factor for vertical surfaces (cos 30 deg) | 0.866 | standard | UIC 553-1, 2nd ed. 2005 / App. B | check against the PDF |
| E-022 | EN 13129 Zone I extreme outside temperature | 45 degC | standard | EN 13129:2016 / to confirm | clause to confirm; check against the PDF |
| E-023 | EN 13129 Zone II design outside temperature | 35 degC | standard | EN 13129:2016 / to confirm | clause to confirm; check against the PDF |
| E-024 | EN 13129 interior comfort band | 24.5 +/- 2.5 degC | standard | EN 13129:2016 / to confirm | clause to confirm; check against the PDF |
| E-025 | Passenger total heat | 120 W/person | standard | UIC 553 / graph, to confirm | graph reading to confirm; CONFLICT with E-001 |
| E-026 | Passenger sensible heat (split of E-025) | *empty* | assumption | - | value missing; check against the PDF |
| E-027 | Passenger latent heat (split of E-025) | *empty* | assumption | - | value missing; check against the PDF |
| E-028 | Fresh air per seat (outside temperature above 26 degC) | 15 m3/(h.seat) | standard | UIC 553 / to confirm | clause to confirm; check against the PDF |
| E-029 | Outside surface heat transfer coefficient | *empty* | assumption | ASHRAE Fundamentals Ch.18 / glazing datasheet, to find | value missing; check against the PDF |
| E-032 | k-test stability criterion inside the steady-state window (max \|dT_in/dt\|) | 0.1 K/h | assumption | - | criterion inside the 3 h window not in notes; 0.1 K/h assumed |
| E-033 | k-test averaging period (k from the mean of the last hour) | 1 h | standard | UIC 553-1, 2nd ed. 2005 / 7.2.3 | check against the PDF |
| E-067 | Number of chamber air temperature probes | 8 | standard | UIC 553-1, 2nd ed. 2005 / App. H | check against the PDF |
| E-068 | Pull-down test cabin temperature setpoint | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-069 | Pull-down test setpoint tolerance | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-070 | Pull-down test maximum time to reach setpoint | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-071 | Chamber relative humidity for cooling tests (pull-down / comfort) | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-072 | Comfort / soak stability window | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-073 | Comfort / soak stability criterion (max cabin drift) | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-074 | Comfort test measurement duration | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm; to confirm |
| E-075 | Unit capacity test acceptance tolerance (measured vs rated) | *empty* | assumption | EN 14511-3 / to confirm | value missing; clause to confirm |
| E-076 | Unit capacity test measurement duration | *empty* | assumption | EN 14511-3 / to confirm | value missing; clause to confirm |
| E-077 | EN 13129 solar intensity, zone I | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm |
| E-078 | EN 13129 solar intensity, zone II | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm |
| E-079 | EN 13129 solar factor for vertical surfaces | *empty* | assumption | EN 13129:2016 / to confirm | value missing; clause to confirm |
| E-080 | UIC 553-1 outside temperature, zone I, 40 degC case | 40 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-081 | UIC 553-1 outside temperature, zone I, 28 degC case | 28 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-082 | UIC 553-1 outside temperature, zone I, 22 degC case | 22 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-083 | UIC 553-1 outside temperature, zone II, 35 degC case | 35 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-084 | UIC 553-1 outside temperature, zone II, 28 degC case | 28 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-085 | UIC 553-1 outside temperature, zone II, 22 degC case | 22 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-086 | UIC 553-1 outside temperature, zone III, 28 degC case | 28 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-087 | UIC 553-1 outside temperature, zone III, 22 degC case | 22 degC | standard | UIC 553-1, 2nd ed. 2005 / 5.4.4 (table) | check against the PDF |
| E-088 | UIC 553-1 comfort test chamber relative humidity | *empty* | assumption | UIC 553-1, 2nd ed. 2005 / to confirm | value missing; clause to confirm |
| E-089 | UIC 553-1 comfort test stability window | *empty* | assumption | UIC 553-1, 2nd ed. 2005 / to confirm | value missing; clause to confirm |
| E-090 | UIC 553-1 comfort test stability criterion (max cabin drift) | *empty* | assumption | UIC 553-1, 2nd ed. 2005 / to confirm | value missing; clause to confirm |
| E-091 | UIC 553-1 comfort test measurement duration | *empty* | assumption | UIC 553-1, 2nd ed. 2005 / to confirm | value missing; clause to confirm |
| E-092 | UIC 553-1 interior temperature requirement (band) | *empty* | assumption | UIC 553-1, 2nd ed. 2005 / to confirm | value missing; clause to confirm |
| E-110 | Setpoint curve point 1: outside temperature | *empty* | assumption | EN 13129:2016 / to confirm | setpoint-curve point; believed 22 + 0.25 (T_out - 19); MUST be confirmed |
| E-111 | Setpoint curve point 1: cabin setpoint | *empty* | assumption | EN 13129:2016 / to confirm | setpoint-curve point; believed 22 + 0.25 (T_out - 19); MUST be confirmed |
| E-112 | Setpoint curve point 2: outside temperature | *empty* | assumption | EN 13129:2016 / to confirm | setpoint-curve point; believed 22 + 0.25 (T_out - 19); MUST be confirmed |
| E-113 | Setpoint curve point 2: cabin setpoint | *empty* | assumption | EN 13129:2016 / to confirm | setpoint-curve point; believed 22 + 0.25 (T_out - 19); MUST be confirmed |
| E-114 | Setpoint curve point 3: outside temperature | *empty* | assumption | EN 13129:2016 / to confirm | setpoint-curve point; believed 22 + 0.25 (T_out - 19); MUST be confirmed |
| E-115 | Setpoint curve point 3: cabin setpoint | *empty* | assumption | EN 13129:2016 / to confirm | setpoint-curve point; believed 22 + 0.25 (T_out - 19); MUST be confirmed |
| E-116 | GCI safety factor Fs (three-grid study) | 1.25 | literature | Celik et al. 2008, J. Fluids Eng. 130(7), 078001 (Procedure for estimation and reporting of uncertainty due to discretization in CFD applications) / page to confirm | clause to confirm |
| E-123 | Boussinesq validity limit on beta * delta T | 0.1 | assumption | - | rule of thumb 0.1 from the brief; stricter criteria exist - confirm |
| E-124 | UIC 553-1 interior measuring point positions along the coach | 0.1667, 0.5, 0.8333 | standard | UIC 553-1, 2nd ed. 2005 / App. C Fig. 3, p. 28 | centre of each third of the passenger area is our reading of Fig. 3 (not legible in the text copy) - confirm |
| E-126 | Upper interior measuring height | 1.7 m | standard | UIC 553-1, 2nd ed. 2005 / App. C, p. 28 | which points use 1.7 m is shown in Fig. 3 - confirm |
| E-128 | Ankle measuring height | 0.1 m | literature | ISO 7726:1998 (via Hodder, REHVA Journal) | confirm against the ISO 7726 table itself |
| E-129 | Abdomen measuring height, seated | 0.6 m | literature | ISO 7726:1998 (via Hodder, REHVA Journal) | confirm against the ISO 7726 table itself |
| E-130 | Head measuring height, seated | 1.1 m | literature | ISO 7726:1998 (via Hodder, REHVA Journal) | confirm against the ISO 7726 table itself |
| E-131 | Head measuring height, standing | 1.7 m | literature | ISO 7726:1998 (via Hodder, REHVA Journal) | confirm against the ISO 7726 table itself |
| E-125 | de Vahl Davis benchmark Prandtl number | 0.71 | literature | de Vahl Davis 1983, Int. J. Numer. Methods Fluids 3, 249-264 / page to confirm | clause to confirm |

**Team (3D view and ventilation)**

| ID | Item | Value | Status | Source / clause | What is open |
|---|---|---|---|---|---|
| E-134 | Lagrangian time scale of the air particles (3D view) | 1.0 s | assumption | - | typical room-air value; affects only how wiggly a particle path looks, not where the air goes over times much longer than T_L |
| E-136 | Air change effectiveness definition | tau_n / mean age in the breathing zone | standard | ANSI/ASHRAE Standard 129-1997 (RA 2002) | definition read from a secondary source (DesignBuilder documentation); confirm against the standard text |

**Learning engine priors (data/calibration/priors.yaml): all user-defined, no source yet**

| Item | Value | Status | What is open |
|---|---|---|---|
| Prior range c_vertical | 0.5 .. 6 (typical 2.0) | user-defined | engineering judgement; to replace with CFD / test evidence |
| Prior range c_floor | 0.15 .. 2 (typical 0.6) | user-defined | as above |
| Prior range c_lateral | 0.2 .. 3 (typical 0.8) | user-defined | as above |
| Prior range u_background | 0.005 .. 0.12 m/s (typical 0.03) | user-defined | as above |
| Prior range c_buoyancy | 0.02 .. 0.5 (typical 0.1) | user-defined | as above |
| Prior range jet reach, upper share (all duct types) | 0.2 .. 0.9 | user-defined | as above |
| Prior range jet reach, occupied share of the rest (all duct types) | 0.4 .. 0.97 | user-defined | as above |
| Prior range duct non-uniformity (all duct types) | 0.01 .. 0.8 | user-defined | as above |
| Prior range capacity per metre | 0.05 .. 0.8 MJ/(K m) (typical 0.2) | user-defined | as above; E-040 (reference coach heat capacity) would anchor it |
| Prior range h_interior x interior_area_factor | 4 .. 30 W/(m2 K) (typical 12) | user-defined | as above |
| Prior range door_cd | 0.3 .. 0.9 (typical 0.6) | user-defined | as above |
| Prior range door_spread_m | 0.5 .. 5 m (typical 2) | user-defined | as above |
| Prior range supply_lag_s | 10 .. 300 s (typical 60) | user-defined | as above |
| Model-error sigma: zone mean / probe / metric / series | 0.5 / 0.8 / 0.5 / 0.7 K | user-defined | to revisit after the first CFD and test comparisons |
| Manufactured-twin noise sigma: zone / probe / metric / series | 0.2 / 0.3 / 0.2 / 0.3 K | user-defined | synthetic data only (core/learn/make_twins.py) |
| Case 2 model_cells: coach type, bay centre, sunny side | intercity_coach, 13.05 m, left | assumption | Fluent team to confirm (ansys/cases/case2_coach_bay/case.yaml) |
