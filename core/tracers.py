"""Air tracers: particles carried by the zonal model's air (reference implementation).

The 3D view (ui/assets/viewer3d.js) animates thousands of air "parcels". This
module is the same model in Python, so it can be tested; the browser code is
a line-by-line port (plus cosmetic exit animations: a parcel that leaves by a
return grille or a door is shown flying out instead of vanishing).

Every tracer stands for the same mass of air dm = (cabin air mass) / N.

1. SUPPLY JETS. Each outlet releases m_outlet / dm tracers per second at the
   outlet. A tracer flies straight to a point in the cell where the model puts
   that share of the supply: layer drawn from the jet reach (upper / occupied /
   floor, AirModelParams.jet_reach), column from the outlet's column (thirds of
   the panel for a perforated ceiling), x along the outlet. The flight speed is
   schematic (it only decides how long the jet is visible).
2. MEAN FLOW. Free tracers move with the field's mean velocity (core.flowfield,
   staggered interpolation of the model's net face flows).
3. TURBULENCE. Each free tracer carries a fluctuation u' that follows a
   Langevin equation with the local eddy diffusivity D = sigma^2 T_L and the
   Lagrangian time scale T_L (Thomson 1987, J. Fluid Mech. 180, 529-556,
   well-mixed condition for inhomogeneous Gaussian turbulence, per axis):
       du' = -u'/T_L dt + 1/2 (1 + u'^2/sigma^2) d(sigma^2)/dx dt
             + sqrt(2 sigma^2 / T_L) dW
   Over times >> T_L this spreads tracers exactly like the model's mixing
   conductances, and it keeps an evenly spread tracer cloud even (no false
   gathering where mixing is weak). T_L = 1 s is a typical room-air value
   (assumption E-134, display only). |u'| is capped at 6 sigma (a numerical guard
   against a rare large kick where sigma changes fast; it almost never acts).
4. SINKS. A tracer in a cell leaves with rate (return + leakage of that cell)
   / (air mass of the cell): the return grilles and the leakage.
5. DOORS (time runs). An open door swaps e = rho Q (Brown & Solvason, as
   core.transient) each way, shared over the cells around the door with the
   same weights as core.transient: tracers in those cells leave at rate
   e_cell / m_cell, and e / dm new tracers per second enter through the
   opening (the upper half when the outside is warmer, the lower half when it
   is colder) and fly at the opening's mean speed Q / (W H / 2) to a cell
   drawn with the same weights -- exactly where the model puts the door air.

Each tracer carries its AGE (seconds since it entered through an outlet or a
door; tracers present at the start take the model's local mean age, core.
ventilation) and its ORIGIN (which unit, which door, or "already inside").

Consistency checks (tests/test_tracers.py): with sources = supply (+ door
inflow), sinks = return + leakage (+ door outflow) and a mass-conserving mean
flow, the steady tracer density is the same everywhere (air is not created or
lost anywhere), so the number of tracers in each cell must stay proportional
to its air mass, doors open or closed; and the tracers' mean age stays close
to the model's age field.
"""

from __future__ import annotations

import numpy as np

from core.flowfield import FlowField
from evidence.registry import Registry

T_L = Registry().number("E-134", "s")       # Lagrangian time scale [s] (assumption, E-134)
JET_SPEED = {"slot": 1.2, "perforated": 0.5, "nozzle": 1.5}   # schematic flight speed [m/s]
SIGMA2_MIN = 1e-5
UP_MAX_SIGMA = 6.0
ORIGIN_CABIN = -1                           # origin code: already inside at the start
DOOR_ORIGIN0 = 1000                         # origin code of door d = 1000 + d


class Tracers:
    def __init__(self, ff: FlowField, n_target: int = 6000, seed: int = 1,
                 t_l: float = T_L, age0: np.ndarray | None = None):
        self.ff = ff
        self.rng = np.random.default_rng(seed)
        self.t_l = t_l
        self.dm = ff.total_mass / n_target
        self.acc = np.zeros(len(ff.jets))
        self.door_Q = np.zeros(len(ff.door_cells))
        self.door_upper = True                 # outside warmer -> inflow through the upper half
        self.door_acc = np.zeros(len(ff.door_cells))
        self.units = sorted({j.unit for j in ff.jets})
        # start from the steady state: tracers spread by air mass, uniform in each cell
        cells = self.rng.choice(ff.mass.size, size=n_target, p=(ff.mass / ff.mass.sum()).ravel())
        i, j, k = np.unravel_index(cells, ff.mass.shape)
        self.pos = self._in_cell(i, j, k)
        self.up = self._sigma(self.pos) * self.rng.standard_normal((n_target, 3))
        self.jet = np.zeros(n_target, bool)
        self.target = self.pos.copy()
        self.vjet = np.zeros(n_target)
        self.age = (np.zeros(n_target) if age0 is None
                    else np.asarray(age0, float)[i, j, k].copy())
        self.origin = np.full(n_target, ORIGIN_CABIN)

    # ---- helpers ----------------------------------------------------------
    def _in_cell(self, i, j, k) -> np.ndarray:
        """Uniform random points inside cells (i, j, k)."""
        ff, n = self.ff, len(i)
        ze = ff.z_edges
        return np.stack([ff.x0 + (i + self.rng.random(n)) * ff.dx,
                         ff.W / 2 - (j + self.rng.random(n)) * ff.col_width,
                         ze[k] + self.rng.random(n) * (ze[k + 1] - ze[k])], axis=1)

    def _sigma(self, P: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(self.ff.diffusivity(P) / self.t_l, SIGMA2_MIN))

    def _dsigma2(self, P: np.ndarray, h: float = 0.05) -> np.ndarray:
        out = np.zeros_like(P)
        for a in range(3):
            e = np.zeros(3)
            e[a] = h
            out[:, a] = (self.ff.diffusivity(P + e)[:, a]
                         - self.ff.diffusivity(P - e)[:, a]) / (2 * h * self.t_l)
        return out

    def _add(self, P, T, V, origin) -> None:
        self.pos = np.vstack([self.pos, P])
        self.target = np.vstack([self.target, T])
        self.vjet = np.concatenate([self.vjet, V])
        self.up = np.vstack([self.up, np.zeros_like(P)])
        self.jet = np.concatenate([self.jet, np.ones(len(P), bool)])
        self.age = np.concatenate([self.age, np.zeros(len(P))])
        self.origin = np.concatenate([self.origin, origin])

    def _spawn_jets(self, dt: float) -> None:
        ff, rng = self.ff, self.rng
        self.acc += np.array([jt.m for jt in ff.jets]) * dt / self.dm
        n_new = np.floor(self.acc).astype(int)
        self.acc -= n_new
        new_pos, new_tgt, new_v, new_o = [], [], [], []
        ze, w = ff.z_edges, ff.col_width
        reach = np.array(ff.jet_reach)
        for jt, n in zip(ff.jets, n_new):
            if n == 0:
                continue
            x = jt.x0 + rng.random(n) * (jt.x1 - jt.x0)
            if jt.kind == "perforated":
                y0 = (rng.random(n) - 0.5) * 0.7 * ff.W
            else:
                y0 = np.full(n, jt.y)
            cols, shares = zip(*jt.columns)
            col = rng.choice(cols, size=n, p=np.array(shares) / sum(shares))
            layer = rng.choice([2, 1, 0], size=n, p=reach / reach.sum())
            zt = ze[layer] + rng.random(n) * (np.minimum(ze[layer + 1], jt.z) - ze[layer])
            yt = ff.W / 2 - (col + rng.random(n)) * w
            new_pos.append(np.stack([x, y0, np.full(n, jt.z)], axis=1))
            new_tgt.append(np.stack([x, yt, zt], axis=1))
            new_v.append(np.full(n, JET_SPEED[jt.kind]))
            new_o.append(np.full(n, self.units.index(jt.unit)))
        if new_pos:
            self._add(np.vstack(new_pos), np.vstack(new_tgt), np.concatenate(new_v),
                      np.concatenate(new_o))

    # ---- doors ------------------------------------------------------------
    def set_doors(self, Q: list[float] | np.ndarray, outside_warmer: bool = True) -> None:
        """Exchange through each door now (m3/s each way, g.doors order; 0 = closed)."""
        self.door_Q = np.asarray(Q, float)
        self.door_upper = bool(outside_warmer)

    def _door_rates(self) -> np.ndarray:
        """Door outflow per cell [kg/s] (nx, 3, 3)."""
        e = np.zeros(self.ff.mass.size)
        for Q, cells in zip(self.door_Q, self.ff.door_cells):
            if Q > 0:
                for a, w in cells:
                    e[a] += self.ff.rho * Q * w
        return e.reshape(self.ff.mass.shape)

    def _spawn_doors(self, dt: float) -> None:
        ff, rng = self.ff, self.rng
        if not self.door_Q.any():
            return
        self.door_acc += ff.rho * self.door_Q * dt / self.dm
        n_new = np.floor(self.door_acc).astype(int)
        self.door_acc -= n_new
        for d_idx, n in enumerate(n_new):
            if n == 0:
                continue
            d = ff.g.doors[d_idx]
            cells, wts = zip(*ff.door_cells[d_idx])
            pick = rng.choice(len(cells), size=n, p=np.array(wts) / sum(wts))
            a = np.array(cells)[pick]
            i, j, k = a // 9, (a // 3) % 3, a % 3
            z_lo = d.height / 2 if self.door_upper else 0.0
            P = np.stack([d.x + (rng.random(n) - 0.5) * d.width,
                          np.full(n, ff.W / 2 if d.side == "left" else -ff.W / 2),
                          z_lo + rng.random(n) * d.height / 2], axis=1)
            v = self.door_Q[d_idx] / (d.width * d.height / 2)
            self._add(P, self._in_cell(i, j, k), np.full(n, v),
                      np.full(n, DOOR_ORIGIN0 + d_idx))

    def _keep(self, keep: np.ndarray) -> None:
        self.pos, self.up, self.target = self.pos[keep], self.up[keep], self.target[keep]
        self.jet, self.vjet = self.jet[keep], self.vjet[keep]
        self.age, self.origin = self.age[keep], self.origin[keep]

    # ---- one time step ----------------------------------------------------
    def step(self, dt: float) -> None:
        ff, rng = self.ff, self.rng
        self._spawn_jets(dt)
        self._spawn_doors(dt)
        self.age += dt

        # jets (supply and door inflow): straight flight to the target, then free
        J = self.jet
        if J.any():
            d = self.target[J] - self.pos[J]
            dist = np.linalg.norm(d, axis=1)
            step_len = self.vjet[J] * dt
            arrive = dist <= step_len
            mv = np.where(arrive[:, None], d, d / np.maximum(dist, 1e-12)[:, None]
                          * step_len[:, None])
            self.pos[J] += mv
            idx = np.flatnonzero(J)[arrive]
            self.jet[idx] = False
            self.up[idx] = self._sigma(self.pos[idx]) * rng.standard_normal((len(idx), 3))

        # free tracers: mean flow + Langevin turbulence
        F = ~self.jet
        P = self.pos[F]
        s2 = np.maximum(ff.diffusivity(P) / self.t_l, SIGMA2_MIN)
        ds2 = self._dsigma2(P)
        up = self.up[F]
        up = (up + (-up / self.t_l + 0.5 * (1 + up ** 2 / s2) * ds2) * dt
              + np.sqrt(2 * s2 * dt / self.t_l) * rng.standard_normal(up.shape))
        cap = UP_MAX_SIGMA * np.sqrt(s2)
        up = np.clip(up, -cap, cap)
        P = P + (ff.velocity(P) + up) * dt
        lo = np.array([ff.x0, -ff.W / 2, 0.0])
        hi = np.array([ff.x0 + ff.nx * ff.dx, ff.W / 2, ff.H])
        below, above = P < lo, P > hi                 # reflecting walls
        P = np.where(below, 2 * lo - P, P)
        P = np.where(above, 2 * hi - P, P)
        up = np.where(below | above, -up, up)
        self.pos[F], self.up[F] = np.clip(P, lo, hi), up

        # sinks: return grilles, leakage and open doors
        i, j, k = ff.cell_of(self.pos)
        lam = ((ff.sink + self._door_rates()) / ff.mass)[i, j, k]
        leave = (~self.jet) & (rng.random(len(lam)) < 1 - np.exp(-lam * dt))
        self._keep(~leave)

    # ---- diagnostics ------------------------------------------------------
    def counts(self) -> np.ndarray:
        """Free tracers per cell (nx, 3, 3)."""
        i, j, k = self.ff.cell_of(self.pos[~self.jet])
        out = np.zeros_like(self.ff.mass)
        np.add.at(out, (i, j, k), 1)
        return out

    def mean_age(self) -> np.ndarray:
        """Mean age of the free tracers in each cell (nx, 3, 3), NaN where empty."""
        i, j, k = self.ff.cell_of(self.pos[~self.jet])
        s = np.zeros_like(self.ff.mass)
        np.add.at(s, (i, j, k), self.age[~self.jet])
        c = self.counts()
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)

    @property
    def n(self) -> int:
        return len(self.pos)
