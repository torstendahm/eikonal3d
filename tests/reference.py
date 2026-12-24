"""Exact first-arrival times in a 1-D piecewise-linear velocity model (flat earth)."""
import numpy as np


def _segment(p, v1, v2, dz):
    """Horizontal distance and time of a ray crossing a layer (no turning). p: array."""
    e1 = np.sqrt(np.maximum(1.0 - (p * v1)**2, 0.0))
    e2 = np.sqrt(np.maximum(1.0 - (p * v2)**2, 0.0))
    if abs(v2 - v1) < 1e-9 * v1:
        return dz * p * v1 / e1, dz / (v1 * e1)
    b = (v2 - v1) / dz
    return (e1 - e2) / (p * b), np.log(v2 * (1.0 + e1) / (v1 * (1.0 + e2))) / b


def traveltime_1d(z_nodes, v_nodes, z_src, z_rec, x, ntheta=40001):
    """First-arrival time between depths z_src (deeper) and z_rec (shallower) at offsets x."""
    z_nodes = np.asarray(z_nodes, float)
    v_nodes = np.asarray(v_nodes, float)
    assert z_src > z_rec
    vfun = lambda z: np.interp(z, z_nodes, v_nodes)
    zz = np.unique(np.concatenate([z_nodes, [z_src, z_rec]]))
    vv = vfun(zz)
    v_s = vfun(z_src)
    theta = np.linspace(1e-6, np.pi - 1e-6, ntheta)
    p = np.sin(theta) / v_s
    X = np.zeros_like(p)
    T = np.zeros_like(p)
    ok = np.ones(p.shape, bool)
    # part between receiver and source depth, common to both branches
    for k in range(len(zz) - 1):
        if zz[k] >= z_rec and zz[k + 1] <= z_src:
            ok &= (p * max(vv[k], vv[k + 1]) < 1.0)
            dx, dt = _segment(p, vv[k], vv[k + 1], zz[k + 1] - zz[k])
            X += dx
            T += dt
    # downgoing rays: add twice the leg from the source down to the turning point
    down = theta > np.pi / 2
    Xd = np.zeros_like(p)
    Td = np.zeros_like(p)
    turned = np.zeros(p.shape, bool)
    for k in range(len(zz) - 1):
        if zz[k] < z_src:
            continue
        v1, v2, dz = vv[k], vv[k + 1], zz[k + 1] - zz[k]
        full = down & ~turned & (p * v2 < 1.0)
        dx, dt = _segment(p[full], v1, v2, dz)
        Xd[full] += dx
        Td[full] += dt
        turn = down & ~turned & (p * v2 >= 1.0)
        if turn.any():
            b = (v2 - v1) / dz
            e1 = np.sqrt(np.maximum(1.0 - (p[turn] * v1)**2, 0.0))
            Xd[turn] += e1 / (p[turn] * b)
            Td[turn] += np.log((1.0 + e1) / (p[turn] * v1)) / b
            turned |= turn
    ok &= ~down | turned
    X = np.where(down, X + 2 * Xd, X)
    T = np.where(down, T + 2 * Td, T)
    X, T = X[ok], T[ok]
    # vertical ray (p = 0)
    t_vert = 0.0
    for k in range(len(zz) - 1):
        if zz[k] >= z_rec and zz[k + 1] <= z_src:
            t_vert += _segment(np.array([1e-12]), vv[k], vv[k + 1], zz[k + 1] - zz[k])[1][0]
    X = np.concatenate([[0.0], X])
    T = np.concatenate([[t_vert], T])
    x = np.atleast_1d(np.asarray(x, float))
    out = np.full(x.shape, np.inf)
    for i, xi in enumerate(x):
        d = X - xi
        idx = np.nonzero(d[:-1] * d[1:] <= 0.0)[0]
        for j in idx:
            w = 0.0 if d[j] == d[j + 1] else d[j] / (d[j] - d[j + 1])
            out[i] = min(out[i], T[j] + w * (T[j + 1] - T[j]))
    return out


if __name__ == '__main__':
    # check against the closed form for a constant-gradient medium
    v0, g = 4500.0, 0.2
    z = np.linspace(-2000.0, 40000.0, 400)
    zs, zr = 10000.0, -600.0
    x = np.array([0.0, 100.0, 5e3, 15e3, 25e3, 35e3, 45e3])
    r = np.hypot(x, zs - zr)
    exact = np.arccosh(1.0 + g**2 * r**2 / (2.0 * (v0 + g * zs) * (v0 + g * zr))) / g
    t = traveltime_1d(z, v0 + g * z, zs, zr, x)
    print('max |ref - closed form| =', np.abs(t - exact).max(), 's')
    print(np.c_[x / 1e3, t, exact])
