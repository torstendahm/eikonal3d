"""The YAML configuration file, defined with Pyrocko's guts.

All lengths are in metres, velocities in m/s and times in UTC. Relative paths
refer to the directory of the configuration file (`pyrocko.has_paths`): a
section turns one of its paths into an absolute one with `expand_path`.
"""

from __future__ import annotations

import os

import yaml
from pyrocko import guts
from pyrocko.guts import Float, Int, List, Object, String, Timestamp, Tuple
from pyrocko.has_paths import HasPaths, Path

guts_prefix = "eikonal3d"


class InputError(Exception):
    """Problem with the configuration or an input file; reported without traceback."""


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


class GaussianAnomaly(Object):
    """Velocity perturbation with a Gaussian shape."""

    center = Tuple.T(3, Float.T(), help="East, north and depth below sea level.")
    sigma = Tuple.T(3, Float.T(), help="Standard deviation in east, north and depth direction.")
    dvp_percent = Float.T(default=0.0, help="P-velocity change in the centre.")
    dvs_percent = Float.T(default=0.0, help="S-velocity change in the centre.")


class ModelBuilderConfig(HasPaths):
    """3-D model made of a 1-D background model and Gaussian anomalies."""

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
    anomalies = List.T(GaussianAnomaly.T())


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
        if self.solver.nworkers < 1:
            yield "solver.nworkers has to be at least 1"
        if self.solver.spacing is not None and self.solver.spacing <= 0.0:
            yield "solver.spacing has to be positive"
        builder, generator = self.velocity_model.builder, self.events.generator
        if builder is not None:
            if builder.spacing <= 0.0:
                yield "velocity_model.builder.spacing has to be positive"
            for name in ("east_range", "north_range", "depth_range"):
                low, high = getattr(builder, name)
                if high - low < 6 * builder.spacing:
                    yield f"velocity_model.builder.{name} has to span at least 6 node spacings"
        if generator is not None:
            if generator.nevents < 1:
                yield "events.generator.nevents has to be at least 1"
            for name in ("depth_range", "time_range"):
                low, high = getattr(generator, name)
                if low > high:
                    yield f"events.generator.{name} has to be [lower, upper]"


def load_config(path: str) -> Config:
    """Read a configuration file."""
    try:
        config = guts.load(filename=str(path))
    except TypeError as e:  # guts was given a plain mapping where it expects a tagged object
        raise InputError(
            f"{path}: a section has no type tag. Every section and every anomaly starts with "
            f"one, for example 'solver: !{guts_prefix}.SolverConfig' (see the example config.yaml)."
        ) from e
    except KeyError as e:
        raise InputError(f"{path}: unknown type tag !{e.args[0]}") from e
    except (guts.ArgumentError, guts.ValidationError, yaml.YAMLError) as e:
        raise InputError(f"{path}: {e}") from e
    if not isinstance(config, Config):
        raise InputError(f"{path}: the first line has to be '--- !{guts_prefix}.Config'.")
    for problem in config.problems():
        raise InputError(f"{path}: {problem}.")
    config.set_basepath(os.path.dirname(os.path.abspath(path)))
    return config
