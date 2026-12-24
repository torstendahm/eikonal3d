"""3-D velocity models: NonLinLoc grid files and a simple model builder.

A model is a pair of P- and S-velocity grids in the NonLinLoc 3-D grid format
(http://alomax.free.fr/nlloc/soft7.00/formats.html#_grid_), the de-facto
standard of earthquake location software. Each grid is an ASCII header
(``<root>.P.mod.hdr``) and a binary buffer of float32 values
(``<root>.P.mod.buf``). qseek reads the same files.

Coordinates are (east, north, depth below sea level) in metres relative to a
geographic origin. The positions of stations and events in this frame are
computed with `pyrocko.orthodrome`, as in qseek.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyrocko import cake, orthodrome
from scipy.ndimage import map_coordinates

from .config import ModelBuilderConfig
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

    @property
    def axes(self) -> list[np.ndarray]:
        """Node coordinates in east, north and depth direction."""
        return [
            o + self.spacing * np.arange(n) for o, n in zip(self.origin, self.vp.shape, strict=True)
        ]

    def grid(self, phase: str) -> Grid:
        """Velocity grid of phase 'P' or 'S'."""
        return Grid(self.origin, self.spacing, {"P": self.vp, "S": self.vs}[phase])

    def local(self, lat, lon, depth) -> np.ndarray:
        """Convert geographic positions to (east, north, depth) of shape (n, 3)."""
        lat, lon, depth = np.broadcast_arrays(np.atleast_1d(lat), lon, depth)
        north, east = orthodrome.latlon_to_ne_numpy(self.lat, self.lon, lat, lon)
        return np.column_stack([east, north, depth])

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Mask of the points inside the model.

        The solver needs odd node counts and ignores the last plane of nodes
        along an axis with an even count; points beyond it count as outside.
        """
        index = (points - self.origin) / self.spacing
        shape = np.array(self.vp.shape)
        return np.all((index >= 0) & (index <= shape - 1 - (shape + 1) % 2), axis=1)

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
            raise ValueError(f"The P and S grids of {root} differ in geometry.")
        lat, lon, origin, spacing = geometry
        return cls(lat, lon, np.array(origin), spacing, vp, vs)


def _read_grid(header: Path) -> tuple[tuple, np.ndarray]:
    lines = header.read_text().splitlines()
    fields = lines[0].split()
    shape = tuple(int(n) for n in fields[:3])
    origin = tuple(float(x) * KM for x in fields[3:6])
    dx, dy, dz = (float(d) for d in fields[6:9])
    grid_type = fields[9]
    dtype = np.float64 if fields[10:11] == ["DOUBLE"] else np.float32
    if not dx == dy == dz:
        raise ValueError(f"{header}: the node spacing has to be the same in x, y and z.")
    if grid_type not in GRID_TYPES:
        raise ValueError(f"{header}: unsupported grid type {grid_type}, use {list(GRID_TYPES)}.")

    transform = next((line.split() for line in lines[1:] if line.startswith("TRANSFORM")), [])
    parameters = dict(zip(transform[2::2], transform[3::2], strict=False))
    if "LatOrig" not in parameters or "LongOrig" not in parameters:
        raise ValueError(f"{header}: no geographic origin (TRANSFORM ... LatOrig ... LongOrig).")
    if float(parameters.get("RotCW", 0.0)) != 0.0:
        raise ValueError(f"{header}: rotated grids are not supported.")
    if transform[1] != "SIMPLE":
        logger.warning(
            "%s: the %s projection is approximated by a local azimuthal projection "
            "around the grid origin.",
            header.name,
            transform[1],
        )

    values = np.fromfile(header.with_suffix(".buf"), dtype=dtype)
    if values.size != np.prod(shape):
        raise ValueError(f"{header}: the buffer file does not hold {shape} values.")
    velocity = GRID_TYPES[grid_type](values.reshape(shape).astype(float), dx)
    geometry = (float(parameters["LatOrig"]), float(parameters["LongOrig"]), origin, dx * KM)
    return geometry, velocity


def build_model(config: ModelBuilderConfig) -> VelocityModel:
    """Create a model from a 1-D background model (pyrocko.cake) and Gaussian anomalies."""
    ranges = (config.east_range, config.north_range, config.depth_range)
    origin = np.array([r[0] for r in ranges])
    # An odd number of nodes per axis lets the solver use the grid unchanged.
    cells = [2 * round((r[1] - r[0]) / (2 * config.spacing)) for r in ranges]
    east, north, depth = np.meshgrid(
        *(o + config.spacing * np.arange(n + 1) for o, n in zip(origin, cells, strict=True)),
        indexing="ij",
        sparse=True,
    )

    # The profile has two values at the depth of a discontinuity; np.interp
    # needs increasing depths, so the lower one is moved down by a millimetre.
    background = cake.load_model(config.background_path)
    profile_depth = background.profile("z") - config.background_elevation
    profile_depth[1:][np.diff(profile_depth) == 0.0] += 1e-3
    shape = np.broadcast_shapes(east.shape, north.shape, depth.shape)
    vp, vs = (
        np.broadcast_to(np.interp(depth, profile_depth, background.profile(v)), shape).copy()
        for v in ("vp", "vs")
    )

    for anomaly in config.anomalies:
        offsets = zip((east, north, depth), anomaly.center, anomaly.sigma, strict=True)
        shape_function = np.exp(-0.5 * sum(((x - c) / s) ** 2 for x, c, s in offsets))
        vp *= 1.0 + anomaly.dvp_percent / 100.0 * shape_function
        vs *= 1.0 + anomaly.dvs_percent / 100.0 * shape_function

    return VelocityModel(config.origin_lat, config.origin_lon, origin, config.spacing, vp, vs)
