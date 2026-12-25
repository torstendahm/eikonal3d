"""The YAML configuration file, defined with Pyrocko's guts.

All lengths are in metres, velocities in m/s and times in UTC. Relative paths
refer to the directory of the configuration file (`pyrocko.has_paths`): a
section turns one of its paths into an absolute one with `expand_path`.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import numpy as np
import yaml
from pyrocko import guts
from pyrocko.guts import Float, Int, List, Object, String, Timestamp, Tuple
from pyrocko.has_paths import HasPaths, Path

guts_prefix = "eikonal3d"


class InputError(Exception):
    """Problem with the configuration or an input file; reported without traceback."""


@contextmanager
def reading(path):
    """Report whatever goes wrong while the file `path` is read and parsed as an InputError."""
    try:
        yield
    except (InputError, OSError):
        raise
    except Exception as e:
        raise InputError(f"{path}: {e}") from e


class StationsConfig(HasPaths):
    stationxml_paths = List.T(Path.T(), help="StationXML files; glob patterns are allowed.")
    selection_path = Path.T(
        optional=True,
        help="Text file listing the codes to use, one per line: NET.STA or NET.STA.LOC, "
        "wildcards are allowed. Default: all stations.",
    )
    time = Timestamp.T(
        optional=True,
        help="Use the sensors that were operating at this time. "
        "Default: origin time of the first event.",
    )


class EventGeneratorConfig(Object):
    """Random events, uniformly distributed in a box around a centre point."""

    nevents = Int.T(default=200)
    center_lat = Float.T()
    center_lon = Float.T()
    half_width = Float.T(default=3000.0, help="Half width of the box in east and north direction.")
    depth_range = Tuple.T(2, Float.T(), default=(8000.0, 14000.0), help="Depth below sea level.")
    time_range = Tuple.T(2, Timestamp.T(), help="Time span of the origin times.")
    seed = Int.T(default=1)


class EventsConfig(HasPaths):
    path = Path.T(help="Event catalogue in Pyrocko's event file format.")
    generator = EventGeneratorConfig.T(
        optional=True, help="Settings of `eikonal3d events`, which writes a catalogue to `path`."
    )


class Anomaly(Object):
    """Velocity perturbation of the background model: its size in the centre, and a shape."""

    center = Tuple.T(3, Float.T(), help="East, north and depth below sea level.")
    dvp_percent = Float.T(default=0.0, help="P-velocity change in the centre.")
    dvs_percent = Float.T(default=0.0, help="S-velocity change in the centre.")

    thickness_is = ""
    """How the thickness follows from the settings, for messages."""

    def shape(self, east, north, depth):
        """Share of the velocity change at the given positions: 1 in the centre, 0 far away."""
        raise NotImplementedError

    @property
    def thickness(self) -> float:
        """Smallest extent: between the points with half of the velocity change."""
        raise NotImplementedError

    def size_problems(self):
        """Messages about the values that give the anomaly its size and orientation."""
        raise NotImplementedError

    def problems(self, spacing: float):
        """Messages about values that cannot be used in a grid with this node spacing."""
        if type(self) is Anomaly:
            yield "an anomaly has to be a GaussianAnomaly or an EllipsoidAnomaly"
        elif not np.isfinite(np.hstack([value for _, value in self.T.ipropvals(self)])).all():
            yield "the values of an anomaly have to be finite numbers"
        elif min(self.dvp_percent, self.dvs_percent) <= -100.0:
            yield "an anomaly cannot lower the velocity by 100 % or more"
        elif self.dvp_percent == 0.0 == self.dvs_percent:
            yield "an anomaly needs a dvp_percent or a dvs_percent other than 0"
        elif problems := list(self.size_problems()):
            yield from problems
        elif self.thickness < 2.0 * spacing:
            yield (
                f"an anomaly of {self.thickness:g} m thickness ({self.thickness_is}) is not "
                f"resolved by the grid; at least two node spacings ({2.0 * spacing:g} m) are needed"
            )


class GaussianAnomaly(Anomaly):
    """Velocity perturbation with a Gaussian shape along east, north and depth."""

    sigma = Tuple.T(3, Float.T(), help="Standard deviation in east, north and depth direction.")

    thickness_is = "2.355 times the smallest sigma"

    def shape(self, east, north, depth):
        offsets = zip((east, north, depth), self.center, self.sigma, strict=True)
        return np.exp(-0.5 * sum(((x - c) / s) ** 2 for x, c, s in offsets))

    @property
    def thickness(self) -> float:
        return 2.0 * np.sqrt(2.0 * np.log(2.0)) * min(self.sigma)

    def size_problems(self):
        if min(self.sigma) <= 0.0:
            yield "the sigma of an anomaly has to be positive in all directions"


class EllipsoidAnomaly(Anomaly):
    """Velocity perturbation in a thin, inclined ellipsoid, like a dike or a fault zone.

    The ellipsoid has the axes `length` along strike, `width` down dip and
    `length / aspect_ratio`, its thickness, across. The velocity change is
    largest in the centre, half of that on the surface of the ellipsoid, and
    falls off like a Gaussian: a tenth is left at 1.8 times that size.
    """

    strike = Float.T(default=0.0, help="Direction of `length`, clockwise from north [deg].")
    dip = Float.T(
        default=90.0,
        help="Angle from the horizontal, 0 to 90 deg. As for a fault, the ellipsoid dips to the "
        "right of the strike direction; add 180 deg to the strike for the other side.",
    )
    length = Float.T(help="Extent along strike.")
    width = Float.T(help="Extent down dip (not the thickness).")
    aspect_ratio = Float.T(default=10.0, help="Length divided by thickness.")

    thickness_is = "the smallest of length, width and length / aspect_ratio"

    @property
    def thickness(self) -> float:
        return min(self.length / self.aspect_ratio, self.length, self.width)

    def axes(self) -> np.ndarray:
        """Unit vectors (east, north, down) along strike, down dip and across."""
        strike, dip = np.radians([self.strike, self.dip])
        return np.array(
            [
                [np.sin(strike), np.cos(strike), 0.0],
                [np.cos(strike) * np.cos(dip), -np.sin(strike) * np.cos(dip), np.sin(dip)],
                [np.cos(strike) * np.sin(dip), -np.sin(strike) * np.sin(dip), -np.cos(dip)],
            ]
        )

    def shape(self, east, north, depth):
        offset = [x - c for x, c in zip((east, north, depth), self.center, strict=True)]
        extents = (self.length, self.width, self.length / self.aspect_ratio)
        radius_squared = sum(
            (2.0 * sum(o * a for o, a in zip(offset, axis, strict=True)) / extent) ** 2
            for axis, extent in zip(self.axes(), extents, strict=True)
        )
        return 0.5**radius_squared

    def size_problems(self):
        if min(self.length, self.width, self.aspect_ratio) <= 0.0:
            yield "length, width and aspect_ratio of an ellipsoid anomaly have to be positive"
        if not 0.0 <= self.dip <= 90.0:
            yield "the dip of an ellipsoid anomaly has to be between 0 and 90 degrees"


class ModelBuilderConfig(HasPaths):
    """3-D model made of a 1-D background model and velocity anomalies."""

    origin_lat = Float.T(help="Geographic position of the point east = north = 0.")
    origin_lon = Float.T()
    east_range = Tuple.T(2, Float.T(), help="The ranges are rounded to an even number of cells.")
    north_range = Tuple.T(2, Float.T())
    depth_range = Tuple.T(
        2, Float.T(), help="Depth below sea level. Start above the highest station (negative)."
    )
    spacing = Float.T(help="Node spacing of the grid.")
    background_path = Path.T(help="1-D model in the nd format of pyrocko.cake.")
    background_elevation = Float.T(
        default=0.0, help="Elevation above sea level of depth 0 of the 1-D model."
    )
    anomalies = List.T(
        Anomaly.T(),
        help="Any number of GaussianAnomaly and EllipsoidAnomaly; their changes multiply.",
    )


class VelocityModelConfig(HasPaths):
    path = Path.T(
        help="Root name of the NonLinLoc grid files <path>.P.mod.hdr/.buf and <path>.S.mod.hdr/.buf"
    )
    builder = ModelBuilderConfig.T(
        optional=True, help="Settings of `eikonal3d model`, which writes the grid files to `path`."
    )


class SolverConfig(Object):
    spacing = Float.T(
        optional=True,
        help="Node spacing of the eikonal solver. Default: spacing of the velocity model.",
    )
    nworkers = Int.T(default=4, help="Number of stations that are computed in parallel.")


class OutputConfig(HasPaths):
    path = Path.T(default="output", help="Output directory; figures go to its subdirectory plots.")
    phase_p = String.T(default="cake:P", help="Name of the P phase in the qseek-style output.")
    phase_s = String.T(default="cake:S", help="Name of the S phase in the qseek-style output.")
    pick_noise_p = Float.T(
        default=0.0,
        help='Standard deviation [s] of Gaussian noise added to the "observed" P arrival times.',
    )
    pick_noise_s = Float.T(default=0.0, help="Same for the S arrival times.")
    seed = Int.T(default=1)


class PlotConfig(Object):
    slice_point = Tuple.T(
        3,
        Float.T(),
        optional=True,
        help="East, north and depth of the point through which the velocity model is sliced. "
        "Default: centre of the events.",
    )


class Config(HasPaths):
    stations = StationsConfig.T()
    events = EventsConfig.T()
    velocity_model = VelocityModelConfig.T()
    solver = SolverConfig.T(default=SolverConfig.D())
    output = OutputConfig.T(default=OutputConfig.D())
    plot = PlotConfig.T(default=PlotConfig.D())

    def problems(self):
        """Messages about values that the types alone do not rule out."""
        paths = self.stations.stationxml_paths
        if not paths or all(len(path) == 1 for path in paths):
            yield "stations.stationxml_paths has to be a list of file names"
        if self.solver.nworkers < 1:
            yield "solver.nworkers has to be at least 1"
        if self.solver.spacing is not None and not self.solver.spacing > 0.0:
            yield "solver.spacing has to be positive"
        if self.output.phase_p == self.output.phase_s:
            yield "output.phase_p and output.phase_s have to differ"
        if min(self.output.pick_noise_p, self.output.pick_noise_s, self.output.seed) < 0:
            yield "output.pick_noise_p, pick_noise_s and seed must not be negative"

        builder = self.velocity_model.builder
        if builder is not None:
            if not builder.spacing > 0.0:
                yield "velocity_model.builder.spacing has to be positive"
            origin = (builder.origin_lat, builder.origin_lon, builder.background_elevation)
            if not np.isfinite(origin).all():
                yield "velocity_model.builder: origin and background_elevation have to be finite"
            for name in ("east_range", "north_range", "depth_range"):
                low, high = getattr(builder, name)
                if not high - low >= 6 * builder.spacing:
                    yield f"velocity_model.builder.{name} has to span at least 6 node spacings"
            for anomaly in builder.anomalies:
                yield from anomaly.problems(builder.spacing)

        generator = self.events.generator
        if generator is not None:
            if generator.nevents < 1 or generator.seed < 0 or not generator.half_width > 0.0:
                yield "events.generator: nevents and half_width have to be positive, seed >= 0"
            for name in ("depth_range", "time_range"):
                low, high = getattr(generator, name)
                if low > high:
                    yield f"events.generator.{name} has to be [lower, upper]"


def load_config(path: str) -> Config:
    """Read a configuration file."""
    try:
        config = guts.load(filename=str(path))
    except KeyError as e:
        raise InputError(f"{path}: unknown type tag !{e.args[0]}") from e
    except (guts.ArgumentError, guts.ValidationError, yaml.YAMLError, TypeError) as e:
        message = " ".join(str(e).split())
        if "positional argument" in message:  # guts was given a mapping instead of an object
            message = (
                "a section has no type tag. Every section and every anomaly starts with one, "
                f"for example 'solver: !{guts_prefix}.SolverConfig' (see the example config.yaml)"
            )
        elif isinstance(e, TypeError):
            message = f"a value is missing or of the wrong type ({message})"
        raise InputError(f"{path}: {message}.") from e
    if not isinstance(config, Config):
        raise InputError(f"{path}: the first line has to be '--- !{guts_prefix}.Config'.")
    for problem in config.problems():
        raise InputError(f"{path}: {problem}.")
    config.set_basepath(os.path.dirname(os.path.abspath(path)))
    return config
