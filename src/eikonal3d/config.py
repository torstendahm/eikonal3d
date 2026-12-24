"""The YAML configuration file, defined with Pyrocko's guts.

All lengths are in metres, velocities in m/s and times in UTC. Relative paths
are resolved against the directory of the configuration file.
"""

from __future__ import annotations

from pathlib import Path

from pyrocko import guts
from pyrocko.guts import Float, Int, List, Object, String, Timestamp, Tuple

guts_prefix = "eikonal3d"


class StationsConfig(Object):
    stationxml_paths = List.T(String.T(), help="StationXML files; glob patterns are allowed.")
    selection_path = String.T(
        optional=True,
        help="Text file listing the codes to use (NET.STA or NET.STA.LOC, one per line). "
        "Default: all stations.",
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


class EventsConfig(Object):
    path = String.T(help="Event catalogue in Pyrocko's event file format.")
    generator = EventGeneratorConfig.T(
        optional=True, help="Settings of `eikonal3d events`, which writes a catalogue to `path`."
    )


class GaussianAnomaly(Object):
    """Velocity perturbation with a Gaussian shape."""

    center = Tuple.T(3, Float.T(), help="East, north and depth below sea level.")
    sigma = Tuple.T(3, Float.T(), help="Standard deviation in east, north and depth direction.")
    dvp_percent = Float.T(default=0.0, help="P-velocity change in the centre.")
    dvs_percent = Float.T(default=0.0, help="S-velocity change in the centre.")


class ModelBuilderConfig(Object):
    """3-D model made of a 1-D background model and Gaussian anomalies."""

    origin_lat = Float.T(help="Geographic position of the point east = north = 0.")
    origin_lon = Float.T()
    east_range = Tuple.T(2, Float.T())
    north_range = Tuple.T(2, Float.T())
    depth_range = Tuple.T(
        2, Float.T(), help="Depth below sea level. Start above the highest station (negative)."
    )
    spacing = Float.T(help="Node spacing of the grid.")
    background_path = String.T(help="1-D model in the nd format of pyrocko.cake.")
    background_elevation = Float.T(
        default=0.0, help="Elevation above sea level of depth 0 of the 1-D model."
    )
    anomalies = List.T(GaussianAnomaly.T())


class VelocityModelConfig(Object):
    path = String.T(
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
    nworkers = Int.T(default=4, help="Number of parallel processes.")


class OutputConfig(Object):
    path = String.T(
        default="output", help="Output directory; figures go to its subdirectory plots."
    )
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


class Config(Object):
    stations = StationsConfig.T()
    events = EventsConfig.T()
    velocity_model = VelocityModelConfig.T()
    solver = SolverConfig.T(default=SolverConfig.D())
    output = OutputConfig.T(default=OutputConfig.D())
    plot = PlotConfig.T(default=PlotConfig.D())


def load_config(path: str | Path) -> Config:
    """Read a configuration file and make its paths absolute."""
    config = guts.load(filename=str(path))
    if not isinstance(config, Config):
        raise ValueError(f"{path} does not start with '--- !{guts_prefix}.Config'.")
    config.validate()

    def absolute(name: str) -> str:
        return str(Path(path).resolve().parent / name)

    stations = config.stations
    stations.stationxml_paths = [absolute(p) for p in stations.stationxml_paths]
    if stations.selection_path:
        stations.selection_path = absolute(stations.selection_path)
    config.events.path = absolute(config.events.path)
    config.velocity_model.path = absolute(config.velocity_model.path)
    if config.velocity_model.builder:
        builder = config.velocity_model.builder
        builder.background_path = absolute(builder.background_path)
    config.output.path = absolute(config.output.path)
    return config
