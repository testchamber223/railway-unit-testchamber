"""A prescribed supply instead of a DX unit (CFD cases, measured supply states).

PrescribedSupplyUnit has what core.airflow and core.transient ask of a unit --
``m_supply_kg_s``, ``V_fresh_m3_s`` and ``operate(...)`` -- but its supply state is
FIXED: whatever the return air, mode or part load, it blows supply_T_C /
supply_W at m_supply_kg_s. operate() reports the heat taken out of the mixed
air to reach that state (positive = cooling), in the same CoilResult form as
the DX unit:

    Q_total     = m (h_mixed - h_supply)
    Q_sensible  = m (h(T_mixed, W_supply) - h_supply)
    condensate  = m (W_mixed - W_supply)

That is the whole unit's sensible + latent duty between the mixing box and the
supply (fan heat included), not a coil model. The fresh air follows the DX unit
rule: V_fresh / v(fresh state), mixed adiabatically (core.unit.mixing_box).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from core import psychro
from core.unit import AirState, CoilResult, UnitResult, mixing_box


@dataclass(frozen=True)
class PrescribedSupplyUnit:
    name: str
    supply_T_C: float
    supply_W: float               # kg/kg dry air
    m_supply_kg_s: float          # dry air
    V_fresh_m3_s: float = 0.0
    p: float | None = None

    def __post_init__(self) -> None:
        if not self.m_supply_kg_s > 0:
            raise ValueError("m_supply_kg_s must be > 0")
        if self.V_fresh_m3_s < 0 or self.supply_W < 0:
            raise ValueError("V_fresh_m3_s and supply_W must be >= 0")

    @classmethod
    def from_volume(cls, name: str, supply_T_C: float, supply_W: float, V_supply_m3_s: float,
                    V_fresh_m3_s: float = 0.0, p: float | None = None) -> PrescribedSupplyUnit:
        """Volume flow measured at the supply state -> dry-air mass flow."""
        m = V_supply_m3_s / psychro.specific_volume(supply_T_C, supply_W, p)
        return cls(name, supply_T_C, supply_W, m, V_fresh_m3_s, p)

    def operate(self, T_return: float, W_return: float, T_fresh: float, W_fresh: float,
                Tdb_out: float, mode: str, part_load: float,
                fresh_fraction: float | None = None) -> UnitResult:
        m_s = self.m_supply_kg_s
        if fresh_fraction is None:
            m_f = min(self.V_fresh_m3_s / psychro.specific_volume(T_fresh, W_fresh, self.p), m_s)
        else:
            m_f = fresh_fraction * m_s
        mixed = mixing_box(AirState(T_return, W_return, m_s - m_f),
                           AirState(T_fresh, W_fresh, m_f))
        h_mix = psychro.enthalpy(mixed.T_C, mixed.W)
        h_sup = psychro.enthalpy(self.supply_T_C, self.supply_W)
        q_tot = m_s * (h_mix - h_sup)
        q_sen = m_s * (psychro.enthalpy(mixed.T_C, self.supply_W) - h_sup)
        coil = CoilResult(T_out_C=self.supply_T_C, W_out=self.supply_W, Q_total_W=q_tot,
                          Q_sensible_W=q_sen,
                          shr=q_sen / q_tot if q_tot != 0 else math.nan,
                          condensate_kg_s=m_s * (mixed.W - self.supply_W),
                          wet=self.supply_W < mixed.W, extrapolated=None,
                          Twb_curve_C=math.nan)
        return UnitResult(supply=AirState(self.supply_T_C, self.supply_W, m_s), mixed=mixed,
                          m_fresh_kg_s=m_f, coil=coil, Q_fan_W=0.0, Q_heater_W=0.0)
