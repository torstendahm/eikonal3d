"""Exact first-arrival times in a 1-D velocity model, independent of the eikonal solver.

The model is flat and the velocity varies linearly with depth between the
nodes of the profile. In such a layer a ray is a circular arc, and its
horizontal range and travel time have closed forms. Rays are shot from the
deeper of the two points with a dense set of take-off angles; the time at a
given offset follows by interpolation.
"""

import numpy as np


def _cross_layer(p, v1, v2, dz):
    """Horizontal range and time of rays with slowness p that cross a layer."""
    e1 = np.sqrt(np.maximum(1.0 - (p * v1) ** 2, 0.0))
    e2 = np.sqrt(np.maximum(1.0 - (p * v2) ** 2, 0.0))
    if abs(v2 - v1) < 1e-9 * v1:
        with np.errstate(divide="ignore"):
            return dz * p * v1 / e1, dz / (v1 * e1)
    gradient = (v2 - v1) / dz
    return (e1 - e2) / (p * gradient), np.log(v2 * (1.0 + e1) / (v1 * (1.0 + e2))) / gradient


def traveltime_1d(z_nodes, v_nodes, z_deep, z_shallow, offsets, n_angles=20001):
    """First-arrival times between two depths at the given horizontal offsets.

    Returns NaN where no ray stays inside the depth range of the profile.
    """
    z_nodes, v_nodes = np.asarray(z_nodes, float), np.asarray(v_nodes, float)
    assert z_deep > z_shallow
    z = np.unique(np.concatenate([z_nodes, [z_deep, z_shallow]]))
    v = np.interp(z, z_nodes, v_nodes)
    layers = list(zip(z[:-1], z[1:], v[:-1], v[1:], strict=True))

    # Take-off angle at the deep point, measured from the upward vertical.
    theta = np.linspace(0.0, np.pi, n_angles + 2)[1:-1]
    p = np.sin(theta) / np.interp(z_deep, z_nodes, v_nodes)
    valid = np.ones(p.shape, bool)
    x, t = np.zeros_like(p), np.zeros_like(p)
    t_vertical = 0.0

    for top, bottom, v1, v2 in layers:
        if top >= z_shallow and bottom <= z_deep:
            valid &= p * max(v1, v2) < 1.0
            dx, dt = _cross_layer(p, v1, v2, bottom - top)
            x, t = x + dx, t + dt
            t_vertical += _cross_layer(np.array([1e-12]), v1, v2, bottom - top)[1][0]

    # Rays that leave the deep point downwards turn below it and come back up.
    down = theta > np.pi / 2
    turned = np.zeros(p.shape, bool)
    for top, bottom, v1, v2 in layers:
        if top < z_deep:
            continue
        crossing = down & ~turned & (p * v2 < 1.0)
        dx, dt = _cross_layer(p[crossing], v1, v2, bottom - top)
        x[crossing] += 2 * dx
        t[crossing] += 2 * dt
        turning = down & ~turned & (p * v2 >= 1.0)
        if turning.any():
            gradient = (v2 - v1) / (bottom - top)
            e1 = np.sqrt(np.maximum(1.0 - (p[turning] * v1) ** 2, 0.0))
            x[turning] += 2 * e1 / (p[turning] * gradient)
            t[turning] += 2 * np.log((1.0 + e1) / (p[turning] * v1)) / gradient
            turned |= turning
    valid &= ~down | turned

    x = np.concatenate([[0.0], x[valid]])
    t = np.concatenate([[t_vertical], t[valid]])
    times = np.full(np.shape(offsets), np.nan)
    for i, offset in enumerate(np.atleast_1d(offsets)):
        d = x - offset
        for j in np.nonzero(d[:-1] * d[1:] <= 0.0)[0]:
            w = 0.0 if d[j] == d[j + 1] else d[j] / (d[j] - d[j + 1])
            times[i] = np.nanmin([times[i], t[j] + w * (t[j + 1] - t[j])])
    return times
