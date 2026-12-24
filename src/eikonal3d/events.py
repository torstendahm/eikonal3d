"""Earthquake catalogues: CSV files and random synthetic events."""

from __future__ import annotations

import csv
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from pyrocko import orthodrome

from .config import EventGenerator

COLUMNS = ["uid", "time", "lat", "lon", "depth_m"]
TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


@dataclass(frozen=True)
class Event:
    uid: str
    time: datetime
    """Origin time (UTC)."""
    lat: float
    lon: float
    depth: float
    """Depth below sea level [m]."""


def generate_events(config: EventGenerator) -> list[Event]:
    """Random events, uniformly distributed in a box around a centre point."""
    rng = np.random.default_rng(config.seed)
    east, north = rng.uniform(-config.half_width, config.half_width, (2, config.count))
    depth = rng.uniform(*config.depth_range, config.count)
    lat, lon = orthodrome.ne_to_latlon(config.center_lat, config.center_lon, north, east)

    start, end = config.time_range
    seconds = np.sort(rng.uniform(0.0, (end - start).total_seconds(), config.count))
    return [
        Event(
            uid=str(uuid.UUID(bytes=rng.bytes(16), version=4)),
            time=start + timedelta(seconds=round(float(seconds[i]), 3)),
            lat=round(float(lat[i]), 6),
            lon=round(float(lon[i]), 6),
            depth=round(float(depth[i]), 1),
        )
        for i in range(config.count)
    ]


def write_events(path: Path, events: list[Event]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for e in events:
            writer.writerow([e.uid, e.time.strftime(TIME_FORMAT), e.lat, e.lon, e.depth])


def read_events(path: Path) -> list[Event]:
    """Read a CSV catalogue with the columns uid, time (ISO 8601, UTC), lat, lon, depth_m."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not set(COLUMNS) <= set(rows[0]):
        raise ValueError(f"{path}: expected a CSV file with the columns {', '.join(COLUMNS)}.")
    events = []
    for row in rows:
        time = datetime.fromisoformat(row["time"])
        time = time.replace(tzinfo=UTC) if time.tzinfo is None else time.astimezone(UTC)
        events.append(
            Event(row["uid"], time, float(row["lat"]), float(row["lon"]), float(row["depth_m"]))
        )
    return events
