"""Arrival times of all events at all receivers, stored in the JSON format of qseek.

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
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from .config import Output
from .events import TIME_FORMAT, Event
from .solver import Grid, Solver
from .stations import Receiver
from .velocity import VelocityModel

logger = logging.getLogger(__name__)

_solvers: list[Solver] = []


def _start_worker(grids: list[Grid]) -> None:
    _solvers[:] = [Solver(grid) for grid in grids]


def _solve(task: tuple[np.ndarray, np.ndarray]) -> tuple[list[np.ndarray], bool]:
    source, targets = task
    times = [solver.traveltimes(source, targets) for solver in _solvers]
    return times, all(solver.clean for solver in _solvers)


def compute_traveltimes(
    model: VelocityModel,
    receivers: list[Receiver],
    events: list[Event],
    workers: int = 1,
) -> np.ndarray:
    """P and S travel times [s] as an array of shape (2, n_events, n_receivers).

    Travel times are reciprocal, so the eikonal equation is solved once per
    receiver and phase, with the receiver as source, and evaluated at the
    hypocentres. The cost does not depend on the number of events.
    """
    sources = model.local(*zip(*((r.lat, r.lon, r.depth_below_sea_level) for r in receivers)))
    targets = model.local(*zip(*((e.lat, e.lon, e.depth) for e in events)))
    grids = [model.grid("P"), model.grid("S")]
    tasks = [(source, targets) for source in sources]

    table = np.empty((2, len(events), len(receivers)))
    clean = True
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(grids,)) as pool:
        for i, (times, ok) in enumerate(pool.map(_solve, tasks)):
            table[:, :, i] = times
            clean &= ok
            logger.info("%3d/%d %s", i + 1, len(receivers), receivers[i].code)
    if not clean:
        logger.warning(
            "Pyrocko's eikonal solver reported 'unexpected/untested code executed, please "
            "check results': it used a simplified update at some nodes. This points to "
            "velocity contrasts that are too sharp for the grid spacing. Compare with a "
            "run at a smaller solver spacing."
        )
    return table


def _iso(time: datetime) -> str:
    return time.strftime(TIME_FORMAT)


def write_qseek(
    directory: Path,
    model: VelocityModel,
    receivers: list[Receiver],
    events: list[Event],
    traveltimes: np.ndarray,
    config: Output,
) -> None:
    """Write detections.json and detections_receivers.json."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    noise = rng.normal(size=traveltimes.shape) * np.array(
        [config.pick_noise_p, config.pick_noise_s]
    ).reshape(2, 1, 1)
    positions = model.local(*zip(*((e.lat, e.lon, e.depth) for e in events)))
    axes = model.axes
    n_stations = len({r.station_code for r in receivers})

    with (
        open(directory / "detections.json", "w") as detections,
        open(directory / "detections_receivers.json", "w") as detections_receivers,
    ):
        for i, event in enumerate(events):
            east, north, depth = (float(x) for x in positions[i])
            border = min(
                east - axes[0][0],
                axes[0][-1] - east,
                north - axes[1][0],
                axes[1][-1] - north,
                axes[2][-1] - depth,
            )
            detection = {
                "lat": model.lat,
                "lon": model.lon,
                "east_shift": east,
                "north_shift": north,
                "elevation": 0.0,
                "depth": depth,
                "uid": event.uid,
                "time": _iso(event.time),
                "semblance": 1.0,
                "n_stations": n_stations,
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
            entries = []
            for j, receiver in enumerate(receivers):
                arrivals = {}
                for k, phase in enumerate((config.phase_p, config.phase_s)):
                    modelled = event.time + timedelta(seconds=float(traveltimes[k, i, j]))
                    observed = modelled + timedelta(seconds=float(noise[k, i, j]))
                    arrivals[phase] = {
                        "phase": phase,
                        "model": {"phase": phase, "time": _iso(modelled), "tracer": ""},
                        "observed": {
                            "phase": phase,
                            "time": _iso(observed),
                            "detection_value": 1.0,
                            "provider": "",
                        },
                        "station_delay": "PT0S",
                    }
                entries.append(
                    {
                        "lat": receiver.lat,
                        "lon": receiver.lon,
                        "east_shift": 0.0,
                        "north_shift": 0.0,
                        "elevation": receiver.elevation,
                        "depth": receiver.depth,
                        "network": receiver.network,
                        "station": receiver.station,
                        "location": receiver.location,
                        "phase_arrivals": arrivals,
                    }
                )
            record = {"event_uid": event.uid, "receivers": entries, "n_receivers": len(entries)}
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
    receivers: list[Receiver]
    traveltimes: np.ndarray
    """Modelled arrival time minus origin time, shape (2, n_events, n_receivers); P, then S."""


def read_qseek(directory: Path, phase_p: str, phase_s: str) -> Results:
    """Read detections.json and detections_receivers.json."""
    with open(directory / "detections.json") as f:
        detections = [json.loads(line) for line in f]
    with open(directory / "detections_receivers.json") as f:
        records = {r["event_uid"]: r["receivers"] for r in map(json.loads, f)}

    def receiver(entry: dict) -> Receiver:
        keys = ("network", "station", "location", "lat", "lon", "elevation", "depth")
        return Receiver(*(entry[key] for key in keys))

    receivers = sorted({receiver(entry) for entries in records.values() for entry in entries})
    column = {r: j for j, r in enumerate(receivers)}
    traveltimes = np.full((2, len(detections), len(receivers)), np.nan)
    for i, detection in enumerate(detections):
        origin_time = datetime.fromisoformat(detection["time"])
        for entry in records[detection["uid"]]:
            for k, phase in enumerate((phase_p, phase_s)):
                arrival = datetime.fromisoformat(entry["phase_arrivals"][phase]["model"]["time"])
                traveltimes[k, i, column[receiver(entry)]] = (arrival - origin_time).total_seconds()

    events = np.array([[d["east_shift"], d["north_shift"], d["depth"]] for d in detections])
    return Results(detections[0]["lat"], detections[0]["lon"], events, receivers, traveltimes)
