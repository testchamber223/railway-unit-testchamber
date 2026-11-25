"""Reading a value of the zonal cell model at any point in the cabin.

The zonal model (core.airflow) holds ONE value per cell: about 1 m along the
coach x one third of the width x one of three layers (floor 0-0.5 m,
occupied 0.5-1.7 m, upper 1.7 m-ceiling). Everything that shows a value at a
point -- virtual sensors (core.probes), the 3D view's slices and sensor
spheres (ui/assets/viewer3d.js) -- uses THIS rule, so a sensor and the colour
under it always agree:

    trilinear interpolation between cell centres, constant beyond the outermost
    centres (no extrapolation).

Cell centres: x_i = x0 + (i + 1/2) dx; y_j = +W/3, 0, -W/3 (left, aisle,
right; +y = left); z_k = 0.25 m, 1.1 m, (1.7 m + H)/2. 1.1 m is exactly the
occupied-layer centre and the column centres are the thirds' centres, so a
sensor placed there reads the cell value itself.

This is a display / reading rule, not extra physics: the model resolves the
cells, not the detail between them (that needs CFD, step F).
"""

from __future__ import annotations

import numpy as np

from core.airflow import Z_EDGES
from core.coach_geometry import CoachGeometry


def centres(g: CoachGeometry, nx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cell-centre coordinates along x (nx), y (3: left, aisle, right) and z (3)."""
    x0 = (g.ext_length - g.int_length) / 2
    dx = g.int_length / nx
    xc = x0 + (np.arange(nx) + 0.5) * dx
    yc = np.array([g.int_width / 3, 0.0, -g.int_width / 3])
    zc = np.array([0.5 * (Z_EDGES[0] + Z_EDGES[1]), 0.5 * (Z_EDGES[1] + Z_EDGES[2]),
                   0.5 * (Z_EDGES[2] + g.int_height)])
    return xc, yc, zc


def _axis(c: np.ndarray, v: np.ndarray, descending: bool = False):
    """Lower index and fraction of v between the centres c (clamped)."""
    if descending:                       # y centres run +W/3 -> -W/3
        c, v = -c, -v
    v = np.clip(v, c[0], c[-1])
    i1 = np.clip(np.searchsorted(c, v, side="right"), 1, len(c) - 1)
    i0 = i1 - 1
    f = (v - c[i0]) / (c[i1] - c[i0])
    return i0, f


def weights(g: CoachGeometry, nx: int, x: float, y: float, z: float):
    """[(i, j, k, w)] cell weights of one point (the 8 surrounding centres)."""
    xc, yc, zc = centres(g, nx)
    i0, fx = _axis(xc, np.array([x]))
    j0, fy = _axis(yc, np.array([y]), descending=True)
    k0, fz = _axis(zc, np.array([z]))
    i0, j0, k0, fx, fy, fz = int(i0[0]), int(j0[0]), int(k0[0]), fx[0], fy[0], fz[0]
    out = []
    for i, wx in ((i0, 1 - fx), (i0 + 1, fx)):
        for j, wy in ((j0, 1 - fy), (j0 + 1, fy)):
            for k, wz in ((k0, 1 - fz), (k0 + 1, fz)):
                w = wx * wy * wz
                if w > 0:
                    out.append((i, j, k, float(w)))
    return out


def sample(g: CoachGeometry, field3: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Values of a cell field [nx, 3, 3] at points P [n, 3] (x, y, z), vectorised."""
    P = np.atleast_2d(np.asarray(P, float))
    nx = field3.shape[0]
    xc, yc, zc = centres(g, nx)
    i0, fx = _axis(xc, P[:, 0])
    j0, fy = _axis(yc, P[:, 1], descending=True)
    k0, fz = _axis(zc, P[:, 2])
    out = np.zeros(len(P))
    for di, wx in ((0, 1 - fx), (1, fx)):
        for dj, wy in ((0, 1 - fy), (1, fy)):
            for dk, wz in ((0, 1 - fz), (1, fz)):
                out += wx * wy * wz * field3[i0 + di, j0 + dj, k0 + dk]
    return out
