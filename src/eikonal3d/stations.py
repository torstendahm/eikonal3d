"""Stations from StationXML files."""

from __future__ import annotations

import logging
from glob import glob
from pathlib import Path

from pyrocko import model
from pyrocko.io import stationxml

logger = logging.getLogger(__name__)


def load_stations(
    patterns: list[str], time: float, selection_path: str | None = None
) -> list[model.Station]:
    """Read the sensors that were operating at `time` from StationXML files.

    Sensors are distinguished by network, station and location code, so the
    sensors of a borehole chain are separate `pyrocko.model.Station` objects
    with their own depth. StationXML without channel information yields one
    sensor per station at the surface.
    """
    filenames = sorted(name for pattern in patterns for name in glob(pattern))
    if not filenames:
        raise FileNotFoundError(f"No StationXML file matches {patterns}.")

    stations: dict[tuple[str, str, str], model.Station] = {}
    for filename in filenames:
        for station in stationxml.load_xml(filename=filename).get_pyrocko_stations(time=time):
            if station.location == "*":
                station.location = ""
            stations.setdefault(station.nsl(), station)

    if selection_path:
        codes = _read_codes(selection_path)
        matched = {nsl: codes & {".".join(nsl[:2]), ".".join(nsl)} for nsl in stations}
        stations = {nsl: station for nsl, station in stations.items() if matched[nsl]}
        missing = sorted(codes - set().union(*matched.values()))
        if missing:
            logger.warning(
                "No StationXML metadata for %d of %d selected codes: %s",
                len(missing),
                len(codes),
                ", ".join(missing),
            )
    return [stations[nsl] for nsl in sorted(stations)]


def _read_codes(path: str) -> set[str]:
    """Station codes from a text file with one code per line; '#' starts a comment."""
    lines = (line.split("#")[0].strip() for line in Path(path).read_text().splitlines())
    return {line for line in lines if line}
