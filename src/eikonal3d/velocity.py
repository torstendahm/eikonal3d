"""3-D velocity models: NonLinLoc grid files and a simple model builder.

A model is a pair of P- and S-velocity grids in the NonLinLoc 3-D grid format
(http://alomax.free.fr/nlloc/soft7.00/formats.html#_grid_), the de-facto
standard of earthquake location software. Each grid is an ASCII header
(``<root>.P.mod.hdr``) and a binary buffer of float32 values
(``<root>.P.mod.buf``). qseek reads the same files.

Coordinates are (east, north, depth below sea level) in metres relative to a
geographic origin. The grid values are velocities at the nodes; between the
nodes the velocity is interpolated linearly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyrocko import cake, orthodrome
from scipy.ndimage import map_coordinates

from .config import InputError, ModelBuilderConfig, reading
from .solver import Grid

logger = logging.getLogger(__name__)

KM = 1000.0

# Conversion of NonLinLoc grid values to velocity in m/s; `dx` is the node spacing in km.
GRID_TYPES = {
    "VELOCITY": lambda values, dx: values * KM,
    "VELOCITY_METERS": lambda values, dx: values,
    "SLOWNESS": lambda values, dx: KM / values,
    "SLOW_LEN": lambda values, dx: dx * KM / values,
}


def local_positions(lat: float, lon: float, locations) -> np.ndarray:
    """East, north and depth below sea level of Pyrocko stations or events, shape (n, 3).

    East and north are the offsets from the point (lat, lon), computed like
    in qseek. A sensor is `depth` below the surface, which is at `elevation`.
    """
    latlon = np.array([location.effective_latlon for location in locations]).reshape(-1, 2)
    north, east = orthodrome.latlon_to_ne_numpy(lat, lon, *latlon.T)
    depth = [location.depth - location.elevation for location in locations]
    return np.column_stack([east, north, depth])


@dataclass
class VelocityModel:
    lat: float
    lon: float
    """Geographic position of the point east = north = 0."""
    origin: np.ndarray
    """East, north and depth of the node with index [0, 0, 0]."""
    spacing: float
    vp: np.ndarray
    vs: np.ndarray
    """Velocities in m/s, arrays of shape (n_east, n_north, n_depth)."""

    def __post_init__(self):
        # The solver needs an odd number of nodes along each axis: the last
        # plane of nodes is dropped where the number is even.
        odd = tuple(slice(n - (n + 1) % 2) for n in self.vp.shape)
        self.vp, self.vs = self.vp[odd], self.vs[odd]

    @property
    def axes(self) -> list[np.ndarray]:
        """Node coordinates in east, north and depth direction."""
        return [
            o + self.spacing * np.arange(n) for o, n in zip(self.origin, self.vp.shape, strict=True)
        ]

    def grid(self, phase: str) -> Grid:
        """Velocity grid of phase 'P' or 'S'."""
        return Grid(self.origin, self.spacing, {"P": self.vp, "S": self.vs}[phase])

    def positions(self, locations) -> np.ndarray:
        """East, north and depth below sea level of Pyrocko stations or events, shape (n, 3)."""
        return local_positions(self.lat, self.lon, locations)

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Mask of the points inside the model."""
        index = (points - self.origin) / self.spacing
        return np.all((index >= 0) & (index <= np.array(self.vp.shape) - 1), axis=1)

    def contrast(self) -> float:
        """Largest relative velocity difference between neighbouring nodes."""
        steps = (
            np.abs(np.diff(logarithm, axis=axis)).max()
            for logarithm in (np.log(self.vp), np.log(self.vs))
            for axis in range(3)
        )
        return float(np.expm1(max(steps)))

    def resampled(self, spacing: float) -> VelocityModel:
        """Trilinear interpolation onto a grid with a different node spacing."""
        extent = (np.array(self.vp.shape) - 1) * self.spacing
        shape = np.floor(extent / spacing + 1e-9).astype(int) + 1
        index = np.indices(shape) * (spacing / self.spacing)
        vp, vs = (map_coordinates(v, index, order=1, mode="nearest") for v in (self.vp, self.vs))
        return VelocityModel(self.lat, self.lon, self.origin, spacing, vp, vs)

    def save(self, root: str | Path) -> None:
        """Write the NonLinLoc grid files <root>.P.mod.hdr/.buf and <root>.S.mod.hdr/.buf."""
        Path(root).parent.mkdir(parents=True, exist_ok=True)
        nx, ny, nz = self.vp.shape
        x, y, z = self.origin / KM
        d = self.spacing / KM
        header = (
            f"{nx} {ny} {nz}  {x:.6f} {y:.6f} {z:.6f}  {d:.6f} {d:.6f} {d:.6f} VELOCITY FLOAT\n"
            f"TRANSFORM  SIMPLE LatOrig {self.lat:.6f} LongOrig {self.lon:.6f} RotCW 0.000000\n"
        )
        for phase, velocity in (("P", self.vp), ("S", self.vs)):
            Path(f"{root}.{phase}.mod.hdr").write_text(header)
            (velocity / KM).astype(np.float32).tofile(f"{root}.{phase}.mod.buf")

    @classmethod
    def load(cls, root: str | Path) -> VelocityModel:
        """Read the NonLinLoc grid files <root>.P.mod.hdr/.buf and <root>.S.mod.hdr/.buf."""
        grids = [_read_grid(Path(f"{root}.{phase}.mod.hdr")) for phase in "PS"]
        (geometry, vp), (geometry_s, vs) = grids
        if geometry != geometry_s:
            raise InputError(f"The P and S grids of {root} differ in geometry.")
        lat, lon, origin, spacing = geometry
        return cls(lat, lon, np.array(origin), spacing, vp, vs)


def _read_grid(header: Path) -> tuple[tuple, np.ndarray]:
    with reading(header):
        lines = header.read_text().splitlines()
        fields = lines[0].split()
        shape = tuple(int(n) for n in fields[:3])
        origin = tuple(float(x) * KM for x in fields[3:6])
        dx, dy, dz = (float(d) for d in fields[6:9])
        grid_type = fields[9]
        dtype = np.float64 if fields[10:11] == ["DOUBLE"] else np.float32
        transform = next((line.split() for line in lines[1:] if line.startswith("TRANSFORM")), [])
        parameters = dict(zip(transform[2::2], transform[3::2], strict=False))
        if "LatOrig" not in parameters or "LongOrig" not in parameters:
            raise InputError(
                f"{header}: no geographic origin (TRANSFORM ... LatOrig ... LongOrig)."
            )
        lat, lon = float(parameters["LatOrig"]), float(parameters["LongOrig"])
        rotation = float(parameters.get("RotCW", 0.0))
    if not dx == dy == dz:
        raise InputError(f"{header}: the node spacing has to be the same in x, y and z.")
    if grid_type not in GRID_TYPES:
        raise InputError(f"{header}: unsupported grid type {grid_type}, use {list(GRID_TYPES)}.")
    if rotation != 0.0:
        raise InputError(f"{header}: rotated grids are not supported.")
    if transform[1] != "SIMPLE":
        logger.warning(
            "%s: the %s projection is approximated by a local azimuthal projection "
            "around the grid origin.",
            header.name,
            transform[1],
        )

    values = np.fromfile(header.with_suffix(".buf"), dtype=dtype)
    if values.size != np.prod(shape):
        raise InputError(f"{header}: the buffer file does not hold {shape} values.")
    velocity = GRID_TYPES[grid_type](values.reshape(shape).astype(float), dx)
    if not (np.isfinite(velocity).all() and (velocity > 0.0).all()):
        raise InputError(f"{header}: the velocities have to be finite and positive.")
    return (lat, lon, origin, dx * KM), velocity


def build_model(config: ModelBuilderConfig) -> VelocityModel:
    """Create a model from a 1-D background model (pyrocko.cake) and velocity anomalies."""
    ranges = (config.east_range, config.north_range, config.depth_range)
    origin = np.array([r[0] for r in ranges])
    # An even number of cells, as the solver needs an odd number of nodes.
    cells = [2 * round((r[1] - r[0]) / (2 * config.spacing)) for r in ranges]
    axes = [o + config.spacing * np.arange(n + 1) for o, n in zip(origin, cells, strict=True)]
    east, north, depth = np.meshgrid(*axes, indexing="ij", sparse=True)

    # The profile lists every layer boundary twice, and np.interp needs
    # increasing depths: the second entry is moved down by a millimetre.
    path = config.expand_path(config.background_path)
    with reading(path):
        background = cake.load_model(path)
        profile_depth = background.profile("z") - config.background_elevation
    if len(profile_depth) < 2:
        raise InputError(f"{path}: no layers.")
    profile_depth[1:][np.diff(profile_depth) == 0.0] += 1e-3

    # A node gets the mean slowness of the profile within one node spacing,
    # weighted like in linear interpolation between the nodes. Unlike the
    # value at the node, this keeps the vertical travel time through layers
    # that are thinner than the node spacing.
    offsets = config.spacing * (np.arange(-100, 100) + 0.5) / 100
    weights = 1.0 - np.abs(offsets) / config.spacing
    weights /= weights.sum()
    vp, vs = (
        np.tile(
            1.0 / (weights @ (1.0 / np.interp(depth + offsets[:, None], profile_depth, v))),
            (cells[0] + 1, cells[1] + 1, 1),
        )
        for v in (background.profile("vp"), background.profile("vs"))
    )

    for anomaly in config.anomalies:
        change = anomaly.shape(east, north, depth)
        if change.max() < 0.1:
            logger.warning(
                "The anomaly centred at %g, %g, %g m (east, north, depth) lies outside of the "
                "model: less than a tenth of its velocity change is left inside.",
                *anomaly.center,
            )
        vp *= 1.0 + anomaly.dvp_percent / 100.0 * change
        vs *= 1.0 + anomaly.dvs_percent / 100.0 * change

    return VelocityModel(config.origin_lat, config.origin_lon, origin, config.spacing, vp, vs)
