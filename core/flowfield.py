"""The zonal model's air movement as a continuous field (for tracers and the 3D view).

core.airflow solves NET mass flows between neighbouring cells (potential flow
from the outlets to the return grilles and leakage) and a MIXING conductance
G on every cell face. This module turns those numbers -- nothing new -- into a
field that can be evaluated at any point:

MEAN VELOCITY (staggered "MAC" interpolation, Harlow & Welch 1965)
    Every cell face carries its net mass flow F [kg/s]; the face velocity is
    F / (rho A). Inside a cell each component is linear between the cell's two
    faces in that direction; wall faces carry zero. The divergence of this
    field inside a cell is exactly (net outflow of the cell) / (rho V), i.e. the
    model's own source - sink: supply where the jets deposit air, return
    grilles and leakage where it leaves. No mass is created or lost.

TURBULENT MIXING (eddy diffusivity)
    A conductance G between two cell centres a distance d apart through a face
    of area A is the same exchange as Fickian diffusion with
        D = G d / (rho A)                                       [m2/s]
    D is stored per cell and direction (mean of the cell's internal faces) and
    read between cell centres with the same trilinear rule as every other value
    (core.cellfield).

The tracer model that moves particles through this field is core.tracers; the
3D view (ui/assets/viewer3d.js) runs the same equations in the browser.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core import cellfield
from core.airflow import (Z_EDGES, CabinModel, _column_of, _supply_map, outlet_shares)
from core.coach_geometry import CoachGeometry

PERFORATED_COLUMNS = ((0, 0.55 / 2.1), (1, 1.0 / 2.1), (2, 0.55 / 2.1))   # as core.airflow


@dataclass(frozen=True)
class Jet:
    """One supply outlet: where its air comes from and where the model deposits it."""

    kind: str
    unit: str
    x0: float
    x1: float
    y: float
    z: float
    m: float                                   # kg/s
    columns: tuple[tuple[int, float], ...]     # (column j, share) the air goes to


@dataclass
class FlowField:
    g: CoachGeometry
    nx: int
    dx: float
    x0: float
    W: float
    H: float
    rho: float
    Fx: np.ndarray            # (nx+1, 3, 3) kg/s through x-faces, + = toward +x
    Fy: np.ndarray            # (nx, 4, 3) kg/s through column faces, + = toward -y
    Fz: np.ndarray            # (nx, 3, 4) kg/s through layer faces, + = up
    D: np.ndarray             # (nx, 3, 3, 3) eddy diffusivity per cell and axis [m2/s]
    mass: np.ndarray          # (nx, 3, 3) kg of air in each cell
    source: np.ndarray        # (nx, 3, 3) kg/s supply deposited by the jets
    sink: np.ndarray          # (nx, 3, 3) kg/s return grilles + leakage
    jets: list[Jet]
    jet_reach: tuple[float, float, float]     # share to (upper, occupied, floor)
    returns: list[dict]       # unit, cell (i, j, k), grille x, y, z
    door_cells: list[list[tuple[int, float]]] = field(default_factory=list)

    # ---- geometry helpers -------------------------------------------------
    @property
    def z_edges(self) -> np.ndarray:
        return np.array([Z_EDGES[0], Z_EDGES[1], Z_EDGES[2], self.H])

    @property
    def col_width(self) -> float:
        return self.W / 3

    def cell_of(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P = np.atleast_2d(P)
        i = np.clip(((P[:, 0] - self.x0) / self.dx).astype(int), 0, self.nx - 1)
        j = np.clip(((self.W / 2 - P[:, 1]) / self.col_width).astype(int), 0, 2)
        k = np.clip(np.searchsorted(self.z_edges[1:3], P[:, 2], side="right"), 0, 2)
        return i, j, k

    # ---- the field --------------------------------------------------------
    def velocity(self, P: np.ndarray) -> np.ndarray:
        """Mean air velocity (x, y, z components, m/s) at points P [n, 3]."""
        P = np.atleast_2d(np.asarray(P, float))
        i, j, k = self.cell_of(P)
        w = self.col_width
        h = np.diff(self.z_edges)[k]
        fx = np.clip((P[:, 0] - (self.x0 + i * self.dx)) / self.dx, 0, 1)
        fy = np.clip((self.W / 2 - P[:, 1]) / w - j, 0, 1)
        fz = np.clip((P[:, 2] - self.z_edges[k]) / h, 0, 1)
        u = ((1 - fx) * self.Fx[i, j, k] + fx * self.Fx[i + 1, j, k]) / (self.rho * w * h)
        vj = ((1 - fy) * self.Fy[i, j, k] + fy * self.Fy[i, j + 1, k]) / (self.rho * self.dx * h)
        wz = ((1 - fz) * self.Fz[i, j, k] + fz * self.Fz[i, j, k + 1]) / (self.rho * self.dx * w)
        return np.stack([u, -vj, wz], axis=1)

    def diffusivity(self, P: np.ndarray) -> np.ndarray:
        """Eddy diffusivity (Dx, Dy, Dz) at points P [n, 3], read like any cell value."""
        P = np.atleast_2d(np.asarray(P, float))
        return np.stack([cellfield.sample(self.g, self.D[..., a], P) for a in range(3)], axis=1)

    def cell_net_outflow(self) -> np.ndarray:
        """Net mass leaving each cell through its faces [kg/s] (must equal source - sink)."""
        return ((self.Fx[1:] - self.Fx[:-1]) + (self.Fy[:, 1:] - self.Fy[:, :-1])
                + (self.Fz[:, :, 1:] - self.Fz[:, :, :-1]))

    @property
    def total_mass(self) -> float:
        return float(self.mass.sum())


def from_model(m: CabinModel, G: np.ndarray | None = None, rho: float | None = None,
               door_cells: list | None = None) -> FlowField:
    """Build the field from a CabinModel (core.airflow.build_model).

    G: mixing conductance per edge to use (default m.G; pass m.G + buoyancy to
    match a solution that included overturning). rho: air density [kg/m3]
    (default the model's parameter value).
    """
    g, grid = m.g, m.grid
    nx = grid.nx
    rho = rho or m.params.rho
    G = m.G if G is None else G
    Fx = np.zeros((nx + 1, 3, 3))
    Fy = np.zeros((nx, 4, 3))
    Fz = np.zeros((nx, 3, 4))
    Dsum = np.zeros((nx, 3, 3, 3))
    Dn = np.zeros((nx, 3, 3, 3))
    for (a, b, A, d, kind), f, ge in zip(m.edges, m.flows, G):
        ia, ja, ka = a // 9, (a // 3) % 3, a % 3
        De = ge * d / (rho * A)
        if kind == "x":
            Fx[ia + 1, ja, ka] = f
            ax = 0
        elif kind == "y":
            Fy[ia, ja + 1, ka] = f
            ax = 1
        else:
            Fz[ia, ja, ka + 1] = f
            ax = 2
        ib, jb, kb = b // 9, (b // 3) % 3, b % 3
        for (ii, jj, kk) in ((ia, ja, ka), (ib, jb, kb)):
            Dsum[ii, jj, kk, ax] += De
            Dn[ii, jj, kk, ax] += 1
    D = np.where(Dn > 0, Dsum / np.maximum(Dn, 1), 0.0)

    s, _ = _supply_map(g, grid, m.m_sup, m.params)
    shape = (nx, 3, 3)
    mass = rho * m.vol.reshape(shape)
    jets = []
    nu = m.params.duct_nonuniformity[g.duct_type]
    for u in g.units:
        outs = [o for o in g.outlets if o.unit == u.name]
        for o, share in zip(outs, outlet_shares(g, u.name, nu)):
            cols = PERFORATED_COLUMNS if o.kind == "perforated" else ((_column_of(o.y, g), 1.0),)
            jets.append(Jet(o.kind, u.name, o.x0, o.x1, o.y, o.z, m.m_sup[u.name] * share, cols))
    returns = []
    for r in g.returns:
        c = m.ret_cell[r.unit]
        returns.append({"unit": r.unit, "cell": (c // 9, (c // 3) % 3, c % 3),
                        "x": r.x, "y": r.y, "z": r.z, "area": r.area})
    return FlowField(g=g, nx=nx, dx=grid.dx, x0=grid.x0, W=g.int_width, H=g.int_height,
                     rho=rho, Fx=Fx, Fy=Fy, Fz=Fz, D=D, mass=mass, source=s.reshape(shape),
                     sink=(m.ret + m.exfil).reshape(shape), jets=jets,
                     jet_reach=tuple(m.params.jet_reach[g.duct_type]), returns=returns,
                     door_cells=[list(c) for c in (door_cells or [])])
