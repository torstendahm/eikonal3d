"""Arrival times of all events at all stations, stored in the JSON format of qseek.

The output mirrors the two files that qseek (https://github.com/pyrocko/qseek)
writes, with one JSON object per line and event:

- ``detections.json``: origin time and hypocentre,
- ``detections_receivers.json``: the receivers with their P and S arrival times.

Fields that only make sense for real detections (semblance, uncertainty,
magnitudes) are filled with neutral placeholders.
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyrocko import model, util

from .config import InputError, OutputConfig
from .solver import Solver
from .velocity import VelocityModel

logger = logging.getLogger(__name__)

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.6FRAC"


def compute_traveltimes(
    velocity_model: VelocityModel,
    stations: list[model.Station],
    events: list[model.Event],
    nworkers: int = 1,
) -> np.ndarray:
    """P and S travel times [s] as an array of shape (2, n_events, n_stations).

    Travel times are reciprocal, so the eikonal equation is solved once per
    station and phase, with the station as source, and evaluated at the
    hypocentres. The cost does not depend on the number of events. `nworkers`
    stations are computed at the same time, in threads: Pyrocko's solver
    releases Python's interpreter lock.
    """
    sources = velocity_model.positions(stations)
    targets = velocity_model.positions(events)
    solvers = [Solver(velocity_model.grid(phase)) for phase in "PS"]

    def solve(source: np.ndarray) -> list[np.ndarray]:
        return [solver.traveltimes(source, targets) for solver in solvers]

    table = np.empty((2, len(events), len(stations)))
    start = time.time()
    with ThreadPoolExecutor(nworkers) as pool:
        for i, times in enumerate(pool.map(solve, sources)):
            table[:, :, i] = times
            remaining = (time.time() - start) / (i + 1) * (len(stations) - i - 1)
            logger.info(
                "%3d/%d %-12s about %d:%02d min left",
                i + 1,
                len(stations),
                stations[i].nsl_string().rstrip("."),
                *divmod(round(remaining), 60),
            )
    return table


def _iso(time: float) -> str:
    return util.time_to_str(time, format=TIME_FORMAT) + "Z"


def write_qseek(
    directory: Path,
    velocity_model: VelocityModel,
    stations: list[model.Station],
    events: list[model.Event],
    traveltimes: np.ndarray,
    config: OutputConfig,
) -> None:
    """Write detections.json and detections_receivers.json."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    noise = rng.normal(size=traveltimes.shape) * np.array(
        [config.pick_noise_p, config.pick_noise_s]
    ).reshape(2, 1, 1)
    positions = velocity_model.positions(events)
    axes = velocity_model.axes

    with (
        open(directory / "detections.json", "w") as detections,
        open(directory / "detections_receivers.json", "w") as detections_receivers,
    ):
        for i, event in enumerate(events):
            east, north, depth = (float(x) for x in positions[i])
            # As in qseek, the surface is not a border.
            border = min(
                east - axes[0][0],
                axes[0][-1] - east,
                north - axes[1][0],
                axes[1][-1] - north,
                axes[2][-1] - depth,
            )
            detection = {
                "lat": velocity_model.lat,
                "lon": velocity_model.lon,
                "east_shift": east,
                "north_shift": north,
                "elevation": 0.0,
                "depth": depth,
                "uid": event.name,
                "time": _iso(event.time),
                "semblance": 1.0,
                "n_stations": len(stations),
                "distance_border": border,
                "in_bounds": True,
                "uncertainty": {
                    "east": [0.0, 0.0],
                    "north": [0.0, 0.0],
                    "depth": [0.0, 0.0],
                    "total": 0.0,
                    "horizontal": 0.0,
                    "vertical": 0.0,
                },
                "magnitudes": [],
                "features": [],
            }
            receivers = []
            for j, station in enumerate(stations):
                arrivals = {}
                for k, phase in enumerate((config.phase_p, config.phase_s)):
                    modelled = event.time + traveltimes[k, i, j]
                    arrivals[phase] = {
                        "phase": phase,
                        "model": {"phase": phase, "time": _iso(modelled), "tracer": ""},
                        "observed": {
                            "phase": phase,
                            "time": _iso(modelled + noise[k, i, j]),
                            "detection_value": 1.0,
                            "provider": "",
                        },
                        "station_delay": "PT0S",
                    }
                lat, lon = station.effective_latlon
                receivers.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "east_shift": 0.0,
                        "north_shift": 0.0,
                        "elevation": station.elevation,
                        "depth": station.depth,
                        "network": station.network,
                        "station": station.station,
                        "location": station.location,
                        "phase_arrivals": arrivals,
                    }
                )
            record = {
                "event_uid": event.name,
                "receivers": receivers,
                "n_receivers": len(receivers),
            }
            for file, obj in ((detections, detection), (detections_receivers, record)):
                file.write(json.dumps(obj, separators=(",", ":")) + "\n")


@dataclass
class Results:
    """Content of a qseek-style output directory."""

    lat: float
    lon: float
    """Reference point of the event coordinates."""
    events: np.ndarray
    """East, north and depth of the events, shape (n_events, 3)."""
    stations: list[model.Station]
    traveltimes: np.ndarray
    """Modelled arrival time minus origin time, shape (2, n_events, n_stations); P, then S."""
    observed: np.ndarray
    """The same for the "observed" arrival times, which include the pick noise.
    NaN where an arrival has no observation."""


def _time(text: str) -> float:
    return util.str_to_time(text.rstrip("Z"), format="%Y-%m-%dT%H:%M:%S.OPTFRAC")


def read_qseek(directory: Path, phase_p: str, phase_s: str) -> Results:
    """Read detections.json and detections_receivers.json."""
    try:
        return _read_qseek(directory, phase_p, phase_s)
    except (KeyError, TypeError, ValueError) as e:
        problem = f"{type(e).__name__}: {e}"
        raise InputError(f"{directory}: not in the format of qseek ({problem}).") from e


def _read_qseek(directory: Path, phase_p: str, phase_s: str) -> Results:
    with open(directory / "detections.json") as f:
        detections = [json.loads(line) for line in f]
    with open(directory / "detections_receivers.json") as f:
        records = {r["event_uid"]: r["receivers"] for r in map(json.loads, f)}
    if len(records) != len(detections):
        raise InputError(f"{directory}: the events do not have unique identifiers (uid).")

    keys = ("network", "station", "location", "lat", "lon", "elevation", "depth")
    stations = {
        (r["network"], r["station"], r["location"]): model.Station(**{key: r[key] for key in keys})
        for receivers in records.values()
        for r in receivers
    }
    column = {nsl: j for j, nsl in enumerate(sorted(stations))}
    traveltimes = np.full((2, len(detections), len(stations)), np.nan)
    observed = traveltimes.copy()
    for i, detection in enumerate(detections):
        origin_time = _time(detection["time"])
        for r in records[detection["uid"]]:
            j = column[r["network"], r["station"], r["location"]]
            for k, phase in enumerate((phase_p, phase_s)):
                arrival = r["phase_arrivals"].get(phase)
                if arrival:
                    traveltimes[k, i, j] = _time(arrival["model"]["time"]) - origin_time
                if arrival and arrival["observed"]:
                    observed[k, i, j] = _time(arrival["observed"]["time"]) - origin_time
    if np.isnan(traveltimes).all(axis=(1, 2)).any():
        present = {phase for rs in records.values() for r in rs for phase in r["phase_arrivals"]}
        raise InputError(
            f"{directory}: no arrivals of phase {phase_p} or {phase_s}; "
            f"the files hold {', '.join(sorted(present))} (see output.phase_p and phase_s)."
        )

    events = np.array([[d["east_shift"], d["north_shift"], d["depth"]] for d in detections])
    return Results(
        detections[0]["lat"],
        detections[0]["lon"],
        events,
        [stations[nsl] for nsl in sorted(stations)],
        traveltimes,
        observed,
    )
