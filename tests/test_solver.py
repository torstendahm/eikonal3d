"""Accuracy of the travel times against exact solutions."""

import numpy as np
import pytest
from reference import traveltime_1d

from eikonal3d.solver import Grid, Solver, march

SPACING = 250.0
SHAPE = (97, 97, 65)  # 24 km x 24 km x 16 km
ORIGIN = np.array([-12000.0, -12000.0, -1500.0])
DEPTH = ORIGIN[2] + SPACING * np.arange(SHAPE[2])

# Sources close to the surface (like stations) and off the grid nodes.
SOURCES = np.array([[37.0, -61.0, -564.0], [-7123.0, 5077.0, -802.0]])

# 1-D P-wave model of West Bohemia (Horálek & Šílený, 2013), 600 m above sea level at depth 0.
PROFILE_DEPTH = np.array([200, 300, 400, 700, 1000, 2000, 3000, 5000, 7000, 10000, 20000]) - 600.0
PROFILE_VP = np.array([4320, 4940, 5330, 5430, 5500, 5710, 5840, 5930, 6030, 6170, 6500.0])


def targets(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [rng.uniform(-11000, 11000, n), rng.uniform(-11000, 11000, n), rng.uniform(4000, 13000, n)]
    )


def layered_grid(velocity_of_depth):
    return Grid(ORIGIN, SPACING, np.broadcast_to(velocity_of_depth, SHAPE).copy())


def errors(solver, exact):
    """Errors [s] of the solver for all source-target pairs."""
    points = targets()
    return np.concatenate([solver.traveltimes(s, points) - exact(s, points) for s in SOURCES])


def test_homogeneous():
    velocity = 6000.0
    solver = Solver(layered_grid(np.full(SHAPE[2], velocity)))
    error = errors(solver, lambda s, x: np.linalg.norm(x - s, axis=1) / velocity)
    assert np.abs(error).max() < 1e-9
    assert solver.clean


def test_constant_gradient():
    v0, gradient = 4500.0, 0.2
    solver = Solver(layered_grid(v0 + gradient * DEPTH))

    def exact(source, points):
        r = np.linalg.norm(points - source, axis=1)
        v_source, v_points = v0 + gradient * source[2], v0 + gradient * points[:, 2]
        return np.arccosh(1.0 + (gradient * r) ** 2 / (2.0 * v_source * v_points)) / gradient

    error = errors(solver, exact)
    assert np.abs(error).max() < 2e-3
    assert error.std() < 0.5e-3
    assert solver.clean


@pytest.mark.parametrize("vp_vs, tolerance", [(1.0, 2.5e-3), (1.67, 4e-3)])
def test_steep_near_surface_gradient(vp_vs, tolerance):
    """Realistic profile: the velocity rises by 1 km/s within 200 m below the stations."""
    profile = np.interp(DEPTH, PROFILE_DEPTH, PROFILE_VP) / vp_vs
    solver = Solver(layered_grid(profile))

    def exact(source, points):
        offsets = np.hypot(*(points[:, :2] - source[:2]).T)
        return np.array(
            [
                traveltime_1d(DEPTH, profile, z, source[2], [offset], n_angles=4001)[0]
                for z, offset in zip(points[:, 2], offsets, strict=True)
            ]
        )

    error = errors(solver, exact)
    assert np.abs(error).max() < tolerance
    assert error.std() < tolerance / 3
    assert solver.clean


def test_far_more_accurate_than_plain_fast_marching():
    velocity = 6000.0
    points = targets()
    exact = np.linalg.norm(points - SOURCES[0], axis=1) / velocity
    grid = layered_grid(np.full(SHAPE[2], velocity))

    times = np.full(SHAPE, -1.0)
    node = tuple(np.round((SOURCES[0] - ORIGIN) / SPACING).astype(int))
    times[node] = np.linalg.norm(ORIGIN + SPACING * np.array(node) - SOURCES[0]) / velocity
    assert march(grid.values, times, SPACING)
    plain = Grid(ORIGIN, SPACING, times).linear(points) - exact
    ours = Solver(grid).traveltimes(SOURCES[0], points) - exact
    assert np.abs(plain).max() > 0.02
    assert np.abs(ours).max() < 1e-9


def test_reciprocity_in_3d_model():
    east, north, depth = np.meshgrid(
        *(o + SPACING * np.arange(n) for o, n in zip(ORIGIN, SHAPE, strict=True)),
        indexing="ij",
        sparse=True,
    )
    blob = np.exp(
        -0.5 * (((east - 3000) / 4000) ** 2 + (north / 3000) ** 2 + ((depth - 5000) / 2500) ** 2)
    )
    velocity = (4500.0 + 0.2 * depth) * (1.0 - 0.1 * blob)
    solver = Solver(Grid(ORIGIN, SPACING, velocity))

    a = np.array([[-8030.0, -6020.0, 910.0]])
    b = np.array([[9110.0, 7040.0, 11070.0]])
    forward = solver.traveltimes(a[0], b)[0]
    backward = solver.traveltimes(b[0], a)[0]
    assert forward == pytest.approx(backward, abs=3e-3)
    assert 3.5 < forward < 5.0


def test_targets_next_to_the_source():
    velocity = 5000.0
    solver = Solver(layered_grid(np.full(SHAPE[2], velocity)))
    source = np.array([110.0, -40.0, 3020.0])
    offsets = np.array(
        [[0.0, 0.0, 0.0], [30.0, -20.0, 10.0], [400.0, 300.0, -200.0], [1500.0, 0.0, 900.0]]
    )
    times = solver.traveltimes(source, source + offsets)
    assert times == pytest.approx(np.linalg.norm(offsets, axis=1) / velocity, abs=1e-9)


def test_source_at_model_corner():
    velocity = 5000.0
    solver = Solver(layered_grid(np.full(SHAPE[2], velocity)))
    source = ORIGIN + 2.3 * SPACING
    points = targets(50)
    times = solver.traveltimes(source, points)
    assert times == pytest.approx(np.linalg.norm(points - source, axis=1) / velocity, abs=1e-9)


def test_even_node_counts_are_trimmed():
    grid = Grid(ORIGIN, SPACING, np.full((40, 41, 30), 5000.0))
    assert Solver(grid).velocity.values.shape == (39, 41, 29)
    with pytest.raises(ValueError, match="too small"):
        Solver(Grid(ORIGIN, SPACING, np.full((6, 41, 30), 5000.0)))
