"""The YAML configuration file.

All lengths are in metres, velocities in m/s and times in UTC. Relative paths
are resolved against the directory of the configuration file.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, PositiveFloat, PositiveInt
from pydantic import model_validator


def _utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    elif isinstance(value, date) and not isinstance(value, datetime):
        value = datetime(value.year, value.month, value.day)
    if isinstance(value, datetime) and value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value


UTCTime = Annotated[datetime, BeforeValidator(_utc)]
Range = tuple[float, float]


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Stations(Section):
    stationxml: list[str]
    """StationXML files; glob patterns are allowed."""
    selection: Path | None = None
    """Text file listing the codes to use (NET.STA or NET.STA.LOC, one per line)."""
    epoch: UTCTime | None = None
    """Use only sensors that were operating at this time."""


class EventGenerator(Section):
    count: PositiveInt
    center_lat: float
    center_lon: float
    half_width: PositiveFloat
    """Events are uniformly distributed within +- half_width east and north of the centre."""
    depth_range: Range
    """Depth below sea level."""
    time_range: tuple[UTCTime, UTCTime]
    seed: int = 1


class Events(Section):
    path: Path
    """CSV catalogue with the columns uid, time, lat, lon, depth_m."""
    generate: EventGenerator | None = None
    """Settings of `eikonal3d events`, which writes a random catalogue to `path`."""


class Background(Section):
    """1-D velocity profile, linearly interpolated between the given depths."""

    datum_elevation: float = 0.0
    """Elevation above sea level of depth 0 of the profile."""
    depth: list[float]
    vp: list[float]
    vs: list[float] | None = None
    vp_vs: PositiveFloat | None = None

    @model_validator(mode="after")
    def _check(self):
        if (self.vs is None) == (self.vp_vs is None):
            raise ValueError("give either vs or vp_vs")
        if len({len(self.depth), len(self.vp), len(self.vs or self.vp)}) != 1:
            raise ValueError("depth, vp and vs must have the same length")
        if any(b <= a for a, b in zip(self.depth, self.depth[1:], strict=False)):
            raise ValueError("depth must be strictly increasing")
        return self


class Anomaly(Section):
    """Gaussian velocity perturbation."""

    center: tuple[float, float, float]
    """East, north and depth below sea level."""
    sigma: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    """Standard deviations in east, north and depth direction."""
    dvp: float = 0.0
    """Peak P-velocity change in percent."""
    dvs: float = 0.0
    """Peak S-velocity change in percent."""


class ModelBuilder(Section):
    origin_lat: float
    origin_lon: float
    """Geographic position of the point east = north = 0."""
    east_range: Range
    north_range: Range
    depth_range: Range
    """Depth below sea level; start above the highest station (negative values)."""
    spacing: PositiveFloat
    background: Background
    anomalies: list[Anomaly] = []


class VelocityModel(Section):
    path: Path
    """Root name of the NonLinLoc grid files <path>.P.mod.hdr/.buf and <path>.S.mod.hdr/.buf."""
    build: ModelBuilder | None = None
    """Settings of `eikonal3d model`, which writes the grid files to `path`."""


class Solver(Section):
    spacing: PositiveFloat | None = None
    """Grid spacing of the eikonal solver; default is the spacing of the velocity model."""
    workers: PositiveInt = 4
    """Number of parallel processes."""


class Output(Section):
    directory: Path = Path("output")
    phase_p: str = "cake:P"
    phase_s: str = "cake:S"
    """Phase names written to the qseek-style output."""
    pick_noise_p: float = 0.0
    pick_noise_s: float = 0.0
    """Standard deviation [s] of Gaussian noise added to the "observed" arrival times."""
    seed: int = 1


class Config(Section):
    stations: Stations
    events: Events
    velocity_model: VelocityModel
    solver: Solver = Solver()
    output: Output = Output()

    @classmethod
    def load(cls, path: str | Path) -> Config:
        path = Path(path)
        with open(path) as f:
            config = cls.model_validate(yaml.safe_load(f))

        base = path.resolve().parent
        config.stations.stationxml = [str(base / p) for p in config.stations.stationxml]
        if config.stations.selection:
            config.stations.selection = base / config.stations.selection
        config.events.path = base / config.events.path
        config.velocity_model.path = base / config.velocity_model.path
        config.output.directory = base / config.output.directory
        return config
