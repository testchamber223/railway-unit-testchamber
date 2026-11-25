"""Zonal air-distribution model of a coach cabin (steady state).

The cabin is split into a grid of air cells:
    i  = 0..nx-1   sections along the coach (about 1 m each)
    j  = 0, 1, 2   left / aisle / right (equal thirds of the inside width)
    k  = 0, 1, 2   floor (0-0.5 m) / occupied (0.5-1.7 m) / upper (1.7 m-ceiling)
(heights after EN 13129-style comfort zones: ankle level, seated/standing
occupants, above heads; 0.5 m and 1.7 m are model choices, not standard values).

AIR MOVEMENT, two parts
1. Net flow (advection), mass-conserving: supply air enters the upper cells
   under each outlet (shares from the duct model below); air leaves through
   the return grille cell of each unit (supply - fresh air) and as
   exfiltration (= the fresh air, spread over all cells by volume, i.e. the
   cabin is slightly over-pressurised). The flow field between cells is the
   potential-flow solution of these sources and sinks on the cell network
   (div f = q, f = K grad p), which conserves mass in every cell exactly.
2. Mixing (turbulent exchange, both ways, no net mass): between neighbouring
   cells, G = c * (local supply) + G0. Jets entrain room air, so mixing is
   strongest under outlets. c and G0 are MODEL PARAMETERS (AirModelParams)
   with typical starting values; Ansys runs (Case 2) are planned to calibrate
   them.

DUCT DISTRIBUTION: a unit's supply splits over the outlets it feeds as
    q_i proportional to sqrt(1 - nu * d_i / d_max)
with d_i the duct distance from the unit; nu ('duct non-uniformity') is about
0.3 for a plain duct with slots and about 0.05 for a pressurised perforated
plenum (typical, approx.; to calibrate).

HEAT, MOISTURE, CO2 (steady balances per cell, solved as linear systems):
    walls/roof/floor/ends  UA = k * Ae shared by inside surface area (E-002 / card)
    sun on the opaque body sol-air excess k * A * alpha * I / h_o (core.loads)
    sun through glass      I * f_vert * A_glass * g, into the cells by the windows
    passengers             sensible / latent per person (E-026 / E-027) in the
                           occupied cells where they sit or stand; CO2 per person
    equipment              upper cells (lighting, electronics)
The units are coupled through core.unit.DXUnit.operate: return air of each unit
(its return cell) + fresh air -> coil -> supply; iterated to convergence.

Energy uses the moist-air heat capacity cp = 1006 + 1860 W J/(kg K) at the
cabin humidity (ASHRAE Fundamentals Ch. 1, approx.); the global energy
balance of the cell model is checked to 1e-6 relative in every solution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from core import psychro
from core.coach_geometry import CoachGeometry
from core.unit import DXUnit

LAYERS = ("floor", "occupied", "upper")
SIDES = ("left", "aisle", "right")
Z_EDGES = (0.0, 0.5, 1.7)              # bottoms of the three layers above the floor [m]


@dataclass(frozen=True)
class AirModelParams:
    """Mixing / distribution parameters (typical values, to be calibrated by CFD)."""

    c_vertical: float = 2.0      # jet entrainment upper<->occupied, x local supply
    c_floor: float = 0.6         # occupied<->floor, x local supply
    c_lateral: float = 0.8       # between columns, x local supply
    u_background: float = 0.03   # background mixing velocity [m/s] -> G0 = rho u A
    duct_nonuniformity: dict = field(default_factory=lambda: {
        "ceiling_slots": 0.30, "perforated_ceiling": 0.05, "side_nozzles": 0.40})
    # where the cold supply jets deliver their air (upper, occupied, floor): cold air
    # is heavy, so part of each jet falls through the occupied zone to the floor.
    # Cooling-mode values, typical for the outlet type, to be calibrated with Ansys.
    jet_reach: dict = field(default_factory=lambda: {
        "ceiling_slots": (0.55, 0.35, 0.10), "perforated_ceiling": (0.70, 0.25, 0.05),
        "side_nozzles": (0.45, 0.35, 0.20)})
    rho: float = 1.18            # air density for G0 [kg/m3]
    c_buoyancy: float = 0.1      # overturning when a lower cell is warmer than the one above:
                                 # u = c_b * sqrt(g * dT / T_abs * h); typical, to be calibrated


@dataclass(frozen=True)
class Conditions:
    """Operating point (all SI; values come from a standard, the card or the user)."""

    T_out: float                  # outside dry-bulb [degC]
    RH_out: float                 # outside relative humidity [-]
    solar: float                  # solar intensity on a horizontal roof [W/m2]
    f_vert: float = 0.866         # factor for vertical surfaces (UIC 553-1 App. B, E-021)
    sunny_side: str = "left"      # side of the coach facing the sun
    occupancy: float = 1.0        # fraction of the design passengers on board
    q_sens_person: float = 70.0   # W/person (E-026)
    q_lat_person: float = 50.0    # W/person (E-027)
    co2_person: float = 5.2e-6    # m3/s CO2 per person (~0.0052 L/s, ASHRAE 62.1, approx.)
    co2_out_ppm: float = 420.0
    k_value: float = 1.2          # W/m2K
    g_value: float = 0.5
    alpha: float = 0.6
    h_o: float = 17.0
    equipment_W: float = 2000.0
    p: float = 101325.0


@dataclass
class UnitState:
    name: str
    part_load: float
    supply_T: float
    supply_W: float
    return_T: float
    return_W: float
    m_supply: float
    m_fresh: float
    coil_total_W: float
    coil_sensible_W: float


@dataclass
class AirflowResult:
    geometry: CoachGeometry
    conditions: Conditions
    dx: float
    T: np.ndarray                 # [nx, 3, 3] degC
    W: np.ndarray                 # kg/kg
    co2: np.ndarray               # ppm
    outlet_flow: list[tuple[float, float, str, float]]   # (x0, x1, unit, kg/s)
    units: list[UnitState]
    energy_residual: float        # relative
    mass_residual: float          # kg/s, worst cell
    iterations: int
    capacity_limited: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def RH(self) -> np.ndarray:
        rh = np.vectorize(lambda t, w: psychro.rh_from_humidity_ratio(t, w, self.conditions.p))
        return rh(self.T, self.W)

    def metrics(self) -> dict[str, float]:
        occ = self.T[:, :, 1]
        return {
            "occupied mean temperature [degC]": float(occ.mean()),
            "occupied spread (max - min) [K]": float(occ.max() - occ.min()),
            "warmest occupied cell [degC]": float(occ.max()),
            "coolest occupied cell [degC]": float(occ.min()),
            "occupied - floor layer [K]": float((self.T[:, :, 1] - self.T[:, :, 0]).mean()),
            "occupied mean RH [%]": float(self.RH[:, :, 1].mean() * 100),
            "max CO2 [ppm]": float(self.co2.max()),
            "supply temperature [degC]": float(np.mean([u.supply_T for u in self.units])),
            "unit part load [-]": float(np.mean([u.part_load for u in self.units])),
            "coil total capacity [kW]": sum(u.coil_total_W for u in self.units) / 1e3,
        }


# --------------------------------------------------------------------------
# geometry of the cell grid
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Grid:
    nx: int
    dx: float
    x0: float                     # interior start (from end A)
    widths: tuple[float, float, float]
    heights: tuple[float, float, float]

    def idx(self, i: int, j: int, k: int) -> int:
        return (i * 3 + j) * 3 + k

    @property
    def n(self) -> int:
        return self.nx * 9

    def volume(self, j: int, k: int) -> float:
        return self.dx * self.widths[j] * self.heights[k]


def make_grid(g: CoachGeometry, target_dx: float = 1.0) -> Grid:
    nx = max(4, int(round(g.int_length / target_dx)))
    H = g.int_height
    if H <= Z_EDGES[2] + 0.2:
        raise ValueError("ceiling too low for the three-layer model")
    heights = (Z_EDGES[1] - Z_EDGES[0], Z_EDGES[2] - Z_EDGES[1], H - Z_EDGES[2])
    w = g.int_width / 3
    return Grid(nx, g.int_length / nx, (g.ext_length - g.int_length) / 2, (w, w, w), heights)


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _column_of(y: float, g: CoachGeometry) -> int:
    w = g.int_width / 3
    if y > w / 2:
        return 0                  # left (+y)
    if y < -w / 2:
        return 2
    return 1


# --------------------------------------------------------------------------
# air: duct split, potential flow, mixing
# --------------------------------------------------------------------------

def outlet_shares(g: CoachGeometry, unit_name: str, nonuniformity: float) -> list[float]:
    """Fraction of a unit's supply leaving each of its outlets (sums to 1)."""
    unit = next(u for u in g.units if u.name == unit_name)
    outs = [o for o in g.outlets if o.unit == unit_name]
    d = [abs((o.x0 + o.x1) / 2 - unit.x) for o in outs]
    dmax = max(d) or 1.0
    w = [math.sqrt(max(1e-6, 1 - nonuniformity * di / dmax)) * (o.x1 - o.x0)
         for di, o in zip(d, outs)]
    tot = sum(w)
    return [wi / tot for wi in w]


def _supply_map(g: CoachGeometry, grid: Grid, m_unit: dict[str, float],
                params: AirModelParams) -> tuple[np.ndarray, list]:
    """Supply mass into each cell [kg/s] and the per-outlet list."""
    s = np.zeros(grid.n)
    reach = params.jet_reach[g.duct_type]
    per_outlet = []
    nu = params.duct_nonuniformity[g.duct_type]
    for u in g.units:
        outs = [o for o in g.outlets if o.unit == u.name]
        for o, share in zip(outs, outlet_shares(g, u.name, nu)):
            m = m_unit[u.name] * share
            per_outlet.append((o.x0, o.x1, u.name, m))
            if o.kind == "perforated":
                # panel spans the middle 70 % of the width: overlap with each third
                targets = [(0, 0.55 / 2.1), (1, 1.0 / 2.1), (2, 0.55 / 2.1)]
            else:
                targets = [(_column_of(o.y, g), 1.0)]
            for i in range(grid.nx):
                xa = grid.x0 + i * grid.dx
                f = _overlap(o.x0, o.x1, xa, xa + grid.dx) / (o.x1 - o.x0)
                if f > 0:
                    for j, wj in targets:
                        for k, wk in zip((2, 1, 0), reach):
                            s[grid.idx(i, j, k)] += m * f * wj * wk
    return s, per_outlet


def _edges(grid: Grid):
    """Neighbour pairs (a, b, face_area, distance, kind)."""
    out = []
    for i in range(grid.nx):
        for j in range(3):
            for k in range(3):
                a = grid.idx(i, j, k)
                if i + 1 < grid.nx:
                    out.append((a, grid.idx(i + 1, j, k), grid.widths[j] * grid.heights[k],
                                grid.dx, "x"))
                if j + 1 < 3:
                    out.append((a, grid.idx(i, j + 1, k), grid.dx * grid.heights[k],
                                grid.widths[j], "y"))
                if k + 1 < 3:
                    out.append((a, grid.idx(i, j, k + 1), grid.dx * grid.widths[j],
                                (grid.heights[k] + grid.heights[k + 1]) / 2, "z"))
    return out


def net_flows(grid: Grid, q: np.ndarray, edges) -> np.ndarray:
    """Potential-flow solution: f_e = K_e (p_a - p_b), sum of flows out of each cell = q."""
    n = grid.n
    Lap = np.zeros((n, n))
    K = np.array([A / d for (_, _, A, d, _) in edges])
    for (a, b, *_), ke in zip(edges, K):
        Lap[a, a] += ke
        Lap[b, b] += ke
        Lap[a, b] -= ke
        Lap[b, a] -= ke
    Lap[0, :] = 0.0
    Lap[0, 0] = 1.0                 # gauge p_0 = 0 (sum of q is zero)
    rhs = q.copy()
    rhs[0] = 0.0
    p = np.linalg.solve(Lap, rhs)
    return np.array([ke * (p[a] - p[b]) for (a, b, *_), ke in zip(edges, K)])


# --------------------------------------------------------------------------
# heat, moisture and CO2 sources per cell
# --------------------------------------------------------------------------

def _surface_area(grid: Grid, end_walls: bool = True) -> np.ndarray:
    """Inside envelope surface (walls, roof, floor, ends) touching each cell [m2].

    end_walls=False for a bay with symmetry ends (CoachGeometry.ends)."""
    area = np.zeros(grid.n)
    for i in range(grid.nx):
        for j in range(3):
            for k in range(3):
                a = grid.idx(i, j, k)
                if j in (0, 2):
                    area[a] += grid.dx * grid.heights[k]                 # side wall
                if k == 2:
                    area[a] += grid.dx * grid.widths[j]                  # roof
                if k == 0:
                    area[a] += grid.dx * grid.widths[j]                  # floor
                if end_walls and i in (0, grid.nx - 1):
                    area[a] += grid.widths[j] * grid.heights[k]          # end wall
    return area


def _sources(g: CoachGeometry, grid: Grid, c: Conditions):
    """(UA per cell [W/K], constant heat per cell [W], water [kg/s], CO2 [m3/s])."""
    n = grid.n
    UA = np.zeros(n)
    Q = np.zeros(n)
    water = np.zeros(n)
    co2 = np.zeros(n)
    area = _surface_area(grid, g.ends == "walls")
    sunny = 0 if c.sunny_side == "left" else 2
    UA[:] = c.k_value * g.envelope_area_Ae * area / area.sum()

    # sun on the opaque body (sol-air excess): roof + sunny side minus its glass/doors
    excess = c.alpha / c.h_o
    roof_W = c.k_value * g.roof_area * excess * c.solar
    side_opaque = g.side_area - g.glazing_area(c.sunny_side) - g.door_area(c.sunny_side)
    side_W = c.k_value * max(side_opaque, 0.0) * excess * c.solar * c.f_vert
    roof_cells = [grid.idx(i, j, 2) for i in range(grid.nx) for j in range(3)]
    side_cells = [grid.idx(i, sunny, k) for i in range(grid.nx) for k in range(3)]
    for a in roof_cells:
        Q[a] += roof_W / len(roof_cells)
    side_area = sum(area[a] for a in side_cells)
    for a in side_cells:
        Q[a] += side_W * area[a] / side_area

    # sun through the glass of the sunny side, into the cells beside each window
    I_v = c.solar * c.f_vert
    for w in g.windows:
        if w.side != c.sunny_side:
            continue
        for i in range(grid.nx):
            xa = grid.x0 + i * grid.dx
            f = _overlap(w.x0, w.x1, xa, xa + grid.dx)
            if f > 0:
                gain = I_v * f * (w.z1 - w.z0) * c.g_value
                Q[grid.idx(i, sunny, 1)] += 0.5 * gain     # sun patch on seats / occupants
                Q[grid.idx(i, sunny, 0)] += 0.5 * gain     # and on the floor

    # passengers: seated in their seat groups, standing on the free floor
    occ = c.occupancy
    per_cell = np.zeros(n)
    for sg in g.seats:
        j = 0 if sg.side == "left" else 2
        for i in range(grid.nx):
            xa = grid.x0 + i * grid.dx
            f = _overlap(sg.x0, sg.x1, xa, xa + grid.dx) / (sg.x1 - sg.x0)
            per_cell[grid.idx(i, j, 1)] += occ * sg.seats * f
    standing = occ * g.standing_passengers
    if standing > 0:
        # free floor: the aisle everywhere + every column where there are no seats
        weight = np.zeros(n)
        seat_x = [(sg.x0, sg.x1) for sg in g.seats]
        for i in range(grid.nx):
            xa = grid.x0 + i * grid.dx
            seated_frac = min(1.0, sum(_overlap(a, b, xa, xa + grid.dx) for a, b in seat_x)
                              / (2 * grid.dx)) if seat_x else 0.0
            weight[grid.idx(i, 1, 1)] += 1.0
            for j in (0, 2):
                weight[grid.idx(i, j, 1)] += max(0.0, 1.0 - seated_frac)
        per_cell += standing * weight / weight.sum()
    Q += per_cell * c.q_sens_person
    co2 += per_cell * c.co2_person
    water += per_cell * c.q_lat_person   # converted to kg/s with h_g(T) by the solver

    # equipment: lighting and electronics at the ceiling
    upper = [grid.idx(i, j, 2) for i in range(grid.nx) for j in range(3)]
    for a in upper:
        Q[a] += c.equipment_W / len(upper)
    return UA, Q, water, co2, per_cell


# --------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------

def _transport_matrix(grid: Grid, edges, flows, G, outflow_extra):
    """Matrix M with M x = (inflows from supply) for a conserved scalar x."""
    n = grid.n
    M = np.zeros((n, n))
    for (a, b, *_), f, gm in zip(edges, flows, G):
        if f > 0:                   # a -> b
            M[a, a] += f
            M[b, a] -= f
        else:
            M[b, b] += -f
            M[a, b] -= -f
        M[a, a] += gm
        M[b, b] += gm
        M[a, b] -= gm
        M[b, a] -= gm
    M[np.diag_indices(n)] += outflow_extra
    return M


@dataclass
class CabinModel:
    """Everything about the cell network that does not change while it runs."""

    g: CoachGeometry
    c: Conditions
    params: AirModelParams
    grid: Grid
    edges: list
    flows: np.ndarray             # net flow on each edge [kg/s], a -> b positive
    G: np.ndarray                 # mixing conductance on each edge [kg/s]
    vol: np.ndarray               # cell volumes [m3]
    area: np.ndarray              # inside surface area of each cell [m2]
    ret: np.ndarray               # return-grille outflow per cell [kg/s]
    exfil: np.ndarray             # leakage outflow per cell [kg/s]
    ret_cell: dict[str, int]
    unit_maps: dict[str, np.ndarray]   # supply per cell from each unit [kg/s]
    per_outlet: list
    m_sup: dict[str, float]
    m_fr: dict[str, float]
    W_out: float
    mass_residual: float

    def sources(self, c: Conditions):
        """(UA, Q0, latent W, CO2, people per cell) for conditions c."""
        return _sources(self.g, self.grid, c)

    def transport(self, G_extra: np.ndarray | None = None) -> np.ndarray:
        G = self.G if G_extra is None else self.G + G_extra
        return _transport_matrix(self.grid, self.edges, self.flows, G, self.ret + self.exfil)

    def buoyancy(self, T: np.ndarray) -> np.ndarray:
        """Extra mixing where a lower cell is warmer than the one above (overturning)."""
        out = np.zeros(len(self.G))
        if self.params.c_buoyancy <= 0:
            return out
        grid = self.grid
        for e, (a, b, A, _d, kind) in enumerate(self.edges):
            if kind != "z":
                continue
            lo, hi = (a, b) if a % 3 < b % 3 else (b, a)
            dT = T[lo] - T[hi]
            if dT > 0:
                h = 0.5 * (grid.heights[lo % 3] + grid.heights[hi % 3])
                u_b = self.params.c_buoyancy * np.sqrt(9.81 * dT / (T[lo] + 273.15) * h)
                out[e] = self.params.rho * u_b * A
        return out


def build_model(g: CoachGeometry, units: dict[str, DXUnit], c: Conditions,
                params: AirModelParams | None = None) -> CabinModel:
    params = params or AirModelParams()
    if set(units) != {u.name for u in g.units}:
        raise ValueError(f"need one DXUnit per roof unit {[u.name for u in g.units]}")
    grid = make_grid(g)
    edges = _edges(grid)
    n = grid.n
    W_out = psychro.humidity_ratio(c.T_out, c.RH_out, c.p)

    m_sup = {name: u.m_supply_kg_s for name, u in units.items()}
    m_fr = {name: min(u.V_fresh_m3_s / psychro.specific_volume(c.T_out, W_out, c.p),
                      u.m_supply_kg_s) for name, u in units.items()}
    s, per_outlet = _supply_map(g, grid, m_sup, params)
    vol = np.array([grid.volume(j, k) for i in range(grid.nx) for j in range(3)
                    for k in range(3)])
    exfil = sum(m_fr.values()) * vol / vol.sum()
    ret = np.zeros(n)
    ret_cell = {}
    for u in g.units:
        i = min(grid.nx - 1, max(0, int((u.x - grid.x0) // grid.dx)))
        ret_cell[u.name] = grid.idx(i, 1, 2)
        ret[ret_cell[u.name]] += m_sup[u.name] - m_fr[u.name]
    q = s - ret - exfil                     # net flow each cell must pass on to its neighbours
    flows = net_flows(grid, q, edges)       # sum of flows out of each cell = q
    div = np.zeros(n)
    for (a, b, *_), f in zip(edges, flows):
        div[a] += f
        div[b] -= f
    mass_res = float(np.abs(div - q).max())

    # mixing conductances (kg/s, both directions)
    s_sec = np.array([s[i * 9:(i + 1) * 9].sum() for i in range(grid.nx)])
    G = []
    for (a, b, A, d, kind) in edges:
        i = a // 9
        g0 = params.rho * params.u_background * A
        if kind == "z":
            k_lo = a % 3
            c_mix = params.c_vertical if k_lo == 1 else params.c_floor
            G.append(g0 + c_mix * s_sec[i] / 3)
        elif kind == "y":
            G.append(g0 + params.c_lateral * s_sec[i] / 3)
        else:
            G.append(g0)
    unit_maps = {u.name: _supply_map(g, grid, {x: (m_sup[x] if x == u.name else 0.0)
                                               for x in units}, params)[0] for u in g.units}
    area = _surface_area(grid, g.ends == "walls")
    return CabinModel(g, c, params, grid, edges, flows, np.array(G), vol, area, ret, exfil,
                      ret_cell, unit_maps, per_outlet, m_sup, m_fr, W_out, mass_res)


def solve(g: CoachGeometry, units: dict[str, DXUnit], c: Conditions,
          part_load: float = 1.0, params: AirModelParams | None = None,
          tol: float = 1e-7, max_iter: int = 200) -> AirflowResult:
    """Steady state at a fixed compressor part load (same for all units)."""
    m = build_model(g, units, c, params)
    grid, n, W_out = m.grid, m.grid.n, m.W_out
    UA, Q0, lat_W, co2_src, _ = m.sources(c)
    Ts = {name: 14.0 for name in units}
    Ws = {name: W_out * 0.8 for name in units}
    Cs = {name: c.co2_out_ppm + 400 for name in units}
    T = np.full(n, 25.0)
    W = np.full(n, W_out)
    unit_states = {}
    G_b = np.zeros(len(m.G))
    fog = False
    for it in range(1, max_iter + 1):
        T_old = T.copy()
        G_b = 0.5 * (G_b + m.buoyancy(T))       # unstable layering (warm under cool) overturns
        M = m.transport(G_b)
        sup_T = sum(m.unit_maps[x] * Ts[x] for x in units)
        sup_W = sum(m.unit_maps[x] * Ws[x] for x in units)
        sup_C = sum(m.unit_maps[x] * Cs[x] for x in units)
        cp = 1006.0 + 1860.0 * float(W.mean())
        T = np.linalg.solve(M + np.diag(UA / cp), sup_T + (Q0 + UA * c.T_out) / cp)
        W = np.linalg.solve(M, sup_W + lat_W / (2501e3 + 1860.0 * T))
        W_sat = np.array([psychro.sat_humidity_ratio(t, c.p) for t in T])
        fog = bool((W > W_sat).any())      # over-cooled humid cabin: water condenses
        W = np.minimum(W, W_sat)
        # CO2 as ppm (volume): source m3/s -> ppm * kg/s via the air density
        rho = 1.0 / psychro.specific_volume(float(T.mean()), float(W.mean()), c.p)
        C = np.linalg.solve(M, sup_C + co2_src * 1e6 * rho)
        new_T, new_W, new_C = {}, {}, {}
        for u in g.units:
            rc = m.ret_cell[u.name]
            res = units[u.name].operate(T[rc], W[rc], c.T_out, W_out, c.T_out, "cooling",
                                        part_load)
            frac = m.m_fr[u.name] / m.m_sup[u.name]
            new_T[u.name], new_W[u.name] = res.supply.T_C, res.supply.W
            new_C[u.name] = frac * c.co2_out_ppm + (1 - frac) * C[rc]
            unit_states[u.name] = UnitState(u.name, part_load, res.supply.T_C, res.supply.W,
                                            T[rc], W[rc], m.m_sup[u.name], m.m_fr[u.name],
                                            res.coil.Q_total_W if res.coil else 0.0,
                                            res.coil.Q_sensible_W if res.coil else 0.0)
        change = max(abs(new_T[x] - Ts[x]) for x in units) + float(np.abs(T - T_old).max())
        for x in units:
            Ts[x] = 0.5 * (Ts[x] + new_T[x])
            Ws[x] = 0.5 * (Ws[x] + new_W[x])
            Cs[x] = 0.5 * (Cs[x] + new_C[x])
        if change < tol:
            break
    else:
        raise RuntimeError(f"airflow model did not converge in {max_iter} iterations")

    # global energy balance of the cell model (sensible, with the cp it was solved with)
    gains = float(np.sum(Q0 + UA * (c.T_out - T)))
    supply_in = float(np.sum(sup_T)) * cp
    leaving = float(np.sum((m.ret + m.exfil) * T)) * cp
    energy_res = abs(gains + supply_in - leaving) / max(abs(gains), 1.0)
    warnings: list[str] = []
    if fog:
        warnings.append("cabin air reaches saturation in some cells (condensation on cold "
                        "surfaces): the units over-cool for this load")
    return AirflowResult(
        geometry=g, conditions=c, dx=grid.dx,
        T=T.reshape(grid.nx, 3, 3), W=W.reshape(grid.nx, 3, 3), co2=C.reshape(grid.nx, 3, 3),
        outlet_flow=m.per_outlet, units=list(unit_states.values()),
        energy_residual=energy_res, mass_residual=m.mass_residual, iterations=it,
        warnings=warnings)


def solve_setpoint(g: CoachGeometry, units: dict[str, DXUnit], c: Conditions,
                   setpoint: float, params: AirModelParams | None = None) -> AirflowResult:
    """Steady state with the units throttled so the occupied mean meets the setpoint.

    Bisection on one common part load in [0, 1]. If full load cannot reach the
    setpoint, the full-load solution is returned with capacity_limited=True.
    """
    full = solve(g, units, c, 1.0, params)
    if full.T[:, :, 1].mean() >= setpoint:
        full.capacity_limited = True
        full.warnings.append(f"full load cannot reach {setpoint:g} degC: occupied mean "
                             f"{full.T[:, :, 1].mean():.2f} degC")
        return full
    lo, hi, best = 0.0, 1.0, full
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        r = solve(g, units, c, mid, params)
        if r.T[:, :, 1].mean() > setpoint:
            lo = mid
        else:
            hi, best = mid, r
        if hi - lo < 1e-3:
            break
    return best
