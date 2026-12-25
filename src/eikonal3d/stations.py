"""Stations from StationXML files."""

from __future__ import annotations

import logging
from glob import glob
from pathlib import Path

from pyrocko import model, util
from pyrocko.io import stationxml

from .config import InputError, reading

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
        raise InputError(f"No StationXML file matches {', '.join(patterns)}.")

    stations: dict[tuple[str, str, str], model.Station] = {}
    known = set()  # (network, station) of all stations in the files, whenever they operated
    for filename in filenames:
        with reading(filename):
            inventory = stationxml.load_xml(filename=filename)
        known |= {(n.code, s.code) for n in inventory.network_list for s in n.station_list}
        for station in inventory.get_pyrocko_stations(time=time):
            if station.location == "*":
                station.location = ""
            stations.setdefault(station.nsl(), station)

    if selection_path:
        codes = _read_codes(selection_path)
        matches = {code: util.match_nslcs([code, code + ".*"], list(stations)) for code in codes}
        stations = {nsl: stations[nsl] for nsls in matches.values() for nsl in nsls}
        missing = sorted(code for code, nsls in matches.items() if not nsls)
        idle = [c for c in missing if util.match_nslcs(".".join(c.split(".")[:2]), list(known))]
        reasons = {
            f"have no sensor operating on {util.time_to_str(time, format='%Y-%m-%d')}": idle,
            "have no StationXML metadata": sorted(set(missing) - set(idle)),
        }
        for reason, affected in reasons.items():
            if affected:
                logger.warning(
                    "%d of %d selected codes %s: %s",
                    len(affected),
                    len(codes),
                    reason,
                    ", ".join(affected),
                )
    return [stations[nsl] for nsl in sorted(stations)]


def _read_codes(path: str) -> set[str]:
    """Station codes from a text file with one code per line; '#' starts a comment."""
    with reading(path):
        lines = [line.split("#")[0].strip() for line in Path(path).read_text().splitlines()]
    return {line for line in lines if line}
