"""How well the air distribution delivers supply air: local mean age of air.

LOCAL MEAN AGE OF AIR (Sandberg 1981, "What is ventilation efficiency?",
Building and Environment 16(2):123-135; measured per ISO 16000-8:2007)
    the average time the air at a place has spent in the cabin since it
    entered. Here "entered" = left a SUPPLY OUTLET (age of supply air): it shows
    where the supply air arrives fresh and where it lingers. (Where the FRESH
    outside air goes is the CO2 field.)

In the cell model the age obeys the same steady transport as any carried
quantity (the matrix M of core.airflow: net flows + mixing + outflows), with
a source equal to each cell's air mass (every kilogram ages one second per
second) and age 0 in the supply air:

        M tau = m_air                                  tau in s, per cell

Exact consequence, checked in tests/test_ventilation.py: the columns of M add
up to the outflows, so the outflow-weighted age of the air LEAVING the cabin
equals the nominal time constant

        tau_n = (cabin air mass) / (supply mass flow)

AIR CHANGE EFFECTIVENESS (ANSI/ASHRAE Standard 129-1997 (RA 2002)):
        E = tau_n / <tau>_breathing zone
the age the air would have everywhere if perfectly mixed, divided by the
average age where people breathe. Here the breathing zone is the occupied
layer (0.5-1.7 m, mass-weighted). E = 1 perfect mixing; E > 1 supply air
reaches people sooner than in a mixed cabin; E < 1 supply air short-circuits
to the return.

AIR EXCHANGE EFFICIENCY (Sandberg 1981 / ISO 16000-8):
        eps_a = tau_n / (2 <tau>_cabin)                50 % = perfect mixing

These are properties of the zonal model's flows and mixing, so they inherit
its limits: the mixing conductances are typical starting values until the
Ansys calibration (step F), which can compute the same age field (Fluent
user-defined scalar) for a direct comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.airflow import CabinModel


@dataclass(frozen=True)
class AirAge:
    tau: np.ndarray            # (nx, 3, 3) local mean age of supply air [s]
    tau_n: float               # nominal time constant: cabin air mass / supply flow [s]
    tau_exhaust: float         # outflow-weighted age of the air leaving [s] (= tau_n)
    mean_cabin: float          # mass-weighted mean age in the whole cabin [s]
    mean_occupied: float       # mass-weighted mean age, occupied layer 0.5-1.7 m [s]
    ace_occupied: float        # ASHRAE 129 air change effectiveness, occupied layer [-]
    eps_a: float               # Sandberg / ISO 16000-8 air exchange efficiency [-]

    def summary(self) -> dict[str, float]:
        return {"nominal time constant [s]": self.tau_n,
                "age of air leaving [s]": self.tau_exhaust,
                "mean age, cabin [s]": self.mean_cabin,
                "mean age, occupied layer [s]": self.mean_occupied,
                "air change effectiveness, occupied layer [-]": self.ace_occupied,
                "air exchange efficiency [-]": self.eps_a}


def air_age(m: CabinModel, G_extra: np.ndarray | None = None,
            rho: float | None = None) -> AirAge:
    """Steady local mean age of supply air in every cell (doors closed).

    G_extra: extra mixing on each edge (e.g. m.buoyancy(T) to match a solution
    that included overturning), exactly as CabinModel.transport.
    """
    rho = rho or m.params.rho
    M = m.transport(G_extra)
    m_air = rho * m.vol
    tau = np.linalg.solve(M, m_air)
    out = m.ret + m.exfil
    shape = (m.grid.nx, 3, 3)
    tau3, mass3 = tau.reshape(shape), m_air.reshape(shape)
    tau_n = float(m_air.sum() / sum(m.m_sup.values()))
    mean_cabin = float((tau * m_air).sum() / m_air.sum())
    mean_occ = float((tau3[:, :, 1] * mass3[:, :, 1]).sum() / mass3[:, :, 1].sum())
    return AirAge(tau=tau3, tau_n=tau_n, tau_exhaust=float((out * tau).sum() / out.sum()),
                  mean_cabin=mean_cabin, mean_occupied=mean_occ,
                  ace_occupied=tau_n / mean_occ, eps_a=tau_n / (2 * mean_cabin))
