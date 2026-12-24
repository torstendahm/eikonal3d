"""First-arrival travel times of point sources in a 3-D velocity grid.

The eikonal equation is solved with the fast-marching method (FMM) of Pyrocko
(`pyrocko.modelling.eikonal`). That solver is first-order accurate: on a 250 m
grid its travel times are late by up to 2 %, and the error depends on the
direction of the ray relative to the grid axes. Four measures reduce the
error by about two orders of magnitude (see docs/method.md):

1. Richardson extrapolation. Every problem is solved on the grid (spacing h)
   and on a grid with spacing 2h. The FMM error is proportional to the
   spacing, so it cancels in ``2 * T(h) - T(2h)``.
2. Seeding. The wavefront is strongly curved close to the source, where FMM
   is least accurate. Travel times in a region of `SEED_RADIUS` nodes around
   the source are therefore not computed on the grid itself but given to the
   solver as start values. The seeded region is bounded by a wavefront.
3. Refinement. The start values are computed in the same way on a local grid
   with spacing h / `REFINEMENT`. The start values of that local grid are
   travel times along straight rays.
4. Factoring. The solver also marches the distance from the source (unit
   speed) from the same seeds. Travel time divided by that distance is the
   mean slowness along the ray, in which the errors common to both solutions
   cancel; in a homogeneous model the result is exact. The mean slowness is a
   smooth field, unlike the travel time with its kink at the source, so it is
   the quantity that is extrapolated (1.) and interpolated between the nodes.

The velocity between grid nodes is defined by trilinear interpolation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import partial

import numpy as np
from pyrocko import eikonal_ext
from pyrocko.modelling.eikonal import eikonal_solver_fmm_cartesian
from scipy.ndimage import convolve1d, map_coordinates

SEED_RADIUS = 8
REFINEMENT = 4
SIMPSON = np.array([1.0, 4.0, 2.0, 4.0, 1.0]) / 12.0


@dataclass
class Grid:
    """Scalar field on a regular grid with the same node spacing in all directions."""

    origin: np.ndarray
    """Coordinates of the node with index [0, 0, 0]."""
    spacing: float
    values: np.ndarray
    """Array of shape (nx, ny, nz)."""

    def index(self, points: np.ndarray) -> np.ndarray:
        return (points - self.origin) / self.spacing

    def linear(self, points: np.ndarray) -> np.ndarray:
        """Trilinear interpolation at points of shape (n, 3)."""
        return map_coordinates(self.values, self.index(points).T, order=1, mode="nearest")

    def cubic(self, points: np.ndarray) -> np.ndarray:
        """Cubic Lagrange interpolation at points of shape (n, 3) inside the grid."""
        nodes, weights = [], []
        for size, index in zip(self.values.shape, self.index(points).T, strict=True):
            first = np.clip(np.floor(index).astype(int), 1, size - 3)
            u = index - first
            nodes.append(first[:, None] + np.arange(-1, 3))
            weights.append(
                np.stack(
                    [
                        -u * (u - 1) * (u - 2) / 6,
                        (u + 1) * (u - 1) * (u - 2) / 2,
                        -(u + 1) * u * (u - 2) / 2,
                        (u + 1) * u * (u - 1) / 6,
                    ],
                    axis=1,
                )
            )
        i, j, k = nodes
        stencil = self.values[i[:, :, None, None], j[:, None, :, None], k[:, None, None, :]]
        return np.einsum("nijk,ni,nj,nk->n", stencil, *weights)


def restrict(slowness: np.ndarray) -> np.ndarray:
    """Average a slowness grid onto the grid with twice the node spacing.

    Full weighting keeps the travel time along the grid axes unchanged, also
    where the model varies between neighbouring nodes.
    """
    for axis in range(3):
        slowness = convolve1d(slowness, [0.25, 0.5, 0.25], axis=axis, mode="nearest")
    return slowness[::2, ::2, ::2]


def march(speeds: np.ndarray, times: np.ndarray, spacing: float) -> None:
    """Fast marching, in place. `times` holds start values >= 0 and -1 elsewhere."""
    try:
        eikonal_solver_fmm_cartesian(speeds, times, spacing)
    except eikonal_ext.EikonalExtError as e:
        # Raised after the solution is complete, if a one-sided update was used at some node.
        if "check results" not in str(e):
            raise
        warnings.warn(f"Pyrocko's eikonal solver: {e}", stacklevel=2)


def straight_ray_times(velocity: Grid, source: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Travel times along straight lines from the source to the points."""
    fractions = np.linspace(0.0, 1.0, SIMPSON.size)[:, None, None]
    samples = source + fractions * (points - source)
    slowness = 1.0 / velocity.linear(samples.reshape(-1, 3)).reshape(SIMPSON.size, -1)
    return np.linalg.norm(points - source, axis=1) * (SIMPSON @ slowness)


def seed_block(source, origin, spacing: float, shape) -> tuple[np.ndarray, np.ndarray]:
    """First and last index of the nodes within the seed radius plus a margin of two nodes.

    Both are even, so that the block starts and ends on nodes of the 2h grid.
    """
    center, reach, last_node = (source - origin) / spacing, SEED_RADIUS + 2, np.array(shape) - 1
    first = np.clip(np.floor(center - reach).astype(int), 0, last_node)
    last = np.clip(np.ceil(center + reach).astype(int), 0, last_node)
    return first - first % 2, last + last % 2


class _Field:
    """Travel times of a point source on a grid; `near` gives them within the seed radius."""

    def __init__(self, source, origin, spacing, speeds, near):
        self.source, self.near, self.radius = source, near, SEED_RADIUS * spacing
        shape = speeds[0].shape
        first, last = seed_block(source, origin, spacing, shape)
        block = tuple(slice(a, b + 1) for a, b in zip(first, last, strict=True))
        nodes = origin + spacing * np.moveaxis(np.mgrid[block], 0, -1)

        # Seed the nodes that the wavefront reaches before it leaves the seed radius.
        times = near(nodes.reshape(-1, 3)).reshape(nodes.shape[:-1])
        distance = np.linalg.norm(nodes - source, axis=-1)
        seeded = times < times[distance > self.radius].min(initial=np.inf)
        start = np.full((2, *shape), -1.0)
        start[:, *block] = np.where(seeded, [times, distance], -1.0)

        # Mean slowness along the rays: travel time over distance, both from the solver,
        # on the grid and on the grid with twice the node spacing.
        self.slowness = []
        for step, speed in enumerate(speeds, start=1):
            time, path = start[:, ::step, ::step, ::step].copy()
            march(speed, time, step * spacing)
            march(np.ones_like(speed), path, step * spacing)
            slowness = np.divide(time, path, out=np.zeros_like(time), where=path > 0.0)
            self.slowness.append(Grid(origin, step * spacing, slowness))

    def times(self, points: np.ndarray) -> np.ndarray:
        distance = np.linalg.norm(points - self.source, axis=1)
        fine, coarse = (slowness.cubic(points) for slowness in self.slowness)
        times = (2.0 * fine - coarse) * distance
        near = distance <= self.radius
        if near.any():
            times[near] = self.near(points[near])
        return times


class Solver:
    """Travel times between points in a velocity grid (one seismic phase)."""

    def __init__(self, velocity: Grid):
        shape = velocity.values.shape
        if min(shape) < 7 or any(n % 2 == 0 for n in shape):
            # The 2h grid has to share its first and last nodes with the grid.
            raise ValueError(f"Grid shape {shape}: need an odd number of nodes >= 7 per axis.")
        values = np.ascontiguousarray(velocity.values, float)
        self.velocity = Grid(np.asarray(velocity.origin, float), float(velocity.spacing), values)
        self.speeds = (values, 1.0 / restrict(1.0 / values))

    def traveltimes(self, source: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Travel times [s] from one source to targets of shape (n, 3).

        Coordinates are (east, north, depth) in the frame of the grid. Source
        and targets have to be inside the grid.
        """
        grid = self.velocity
        source, targets = np.asarray(source, float), np.asarray(targets, float)

        # Local grid around the source with a finer spacing, started from straight rays.
        first, last = seed_block(source, grid.origin, grid.spacing, grid.values.shape)
        origin, spacing = grid.origin + grid.spacing * first, grid.spacing / REFINEMENT
        shape = (last - first) * REFINEMENT + 1
        nodes = origin + spacing * np.moveaxis(np.indices(shape), 0, -1)
        slowness = 1.0 / grid.linear(nodes.reshape(-1, 3)).reshape(shape)
        local = _Field(
            source,
            origin,
            spacing,
            (1.0 / slowness, 1.0 / restrict(slowness)),
            near=partial(straight_ray_times, grid, source),
        )
        return _Field(source, grid.origin, grid.spacing, self.speeds, near=local.times).times(
            targets
        )
