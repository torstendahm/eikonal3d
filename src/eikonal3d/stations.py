"""Receivers (seismic sensors) from StationXML files."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from glob import glob
from pathlib import Path

from pyrocko.io import stationxml

logger = logging.getLogger(__name__)


@dataclass(frozen=True, order=True)
class Receiver:
    """One sensor location of a station."""

    network: str
    station: str
    location: str
    lat: float
    lon: float
    elevation: float
    """Elevation of the ground surface above sea level [m]."""
    depth: float
    """Depth of the sensor below the surface [m]."""

    @property
    def code(self) -> str:
        return f"{self.network}.{self.station}.{self.location}"

    @property
    def station_code(self) -> str:
        return f"{self.network}.{self.station}"

    @property
    def depth_below_sea_level(self) -> float:
        return self.depth - self.elevation


def load_receivers(
    patterns: list[str],
    selection: Path | None = None,
    epoch: datetime | None = None,
) -> list[Receiver]:
    """Read the sensors from StationXML files.

    Sensors are distinguished by network, station and location code, so the
    sensors of a borehole chain become separate receivers. The coordinates are
    those of the most recent channel epoch, or of the epoch at time `epoch`
    (sensors that were not operating then are left out). Stations without
    channel information yield one receiver at the surface.
    """
    filenames = sorted(name for pattern in patterns for name in glob(pattern))
    if not filenames:
        raise FileNotFoundError(f"No StationXML file matches {patterns}.")

    time = epoch.timestamp() if epoch else None
    epochs: dict[tuple[str, str, str], tuple[float, Receiver]] = {}
    for filename in filenames:
        for network in stationxml.load_xml(filename=filename).network_list:
            for station in network.station_list:
                channels = station.channel_list or [station]
                for channel in channels:
                    start = channel.start_date or 0.0
                    end = channel.end_date or float("inf")
                    if time is not None and not start <= time < end:
                        continue
                    location = getattr(channel, "location_code", "").strip()
                    depth = getattr(channel, "depth", None)
                    receiver = Receiver(
                        network.code,
                        station.code,
                        location,
                        channel.latitude.value,
                        channel.longitude.value,
                        channel.elevation.value,
                        depth.value if depth is not None else 0.0,
                    )
                    key = (network.code, station.code, location)
                    if key not in epochs or start >= epochs[key][0]:
                        epochs[key] = (start, receiver)

    receivers = sorted(receiver for _, receiver in epochs.values())
    if selection:
        codes = _read_codes(selection)
        receivers = [r for r in receivers if codes & {r.station_code, r.code}]
        missing = sorted(codes - {c for r in receivers for c in (r.station_code, r.code)})
        if missing:
            logger.warning(
                "No StationXML metadata for %d of %d selected codes: %s",
                len(missing),
                len(codes),
                ", ".join(missing),
            )
    if not receivers:
        raise ValueError("No receivers left after applying the station selection and epoch.")
    return receivers


def _read_codes(path: Path) -> set[str]:
    """Station codes from a text file with one code per line; '#' starts a comment."""
    lines = (line.split("#")[0].strip() for line in path.read_text().splitlines())
    return {line for line in lines if line}
