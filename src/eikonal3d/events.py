"""Random synthetic earthquakes.

Catalogues are stored in Pyrocko's event file format and read and written
with `pyrocko.model.load_events` and `pyrocko.model.dump_events`.
"""

from __future__ import annotations

import uuid

import numpy as np
from pyrocko import model, orthodrome

from .config import EventGeneratorConfig


def generate_events(config: EventGeneratorConfig) -> list[model.Event]:
    """Random events, uniformly distributed in a box around a centre point.

    The event names are random UUIDs, as the event identifiers of qseek.
    Positions are converted with `orthodrome.ne_to_latlon`, like the shifts of
    a location in qseek. It is not the exact inverse of the projection used
    for the model frame: there, the box is up to 0.3 % wider.
    """
    rng = np.random.default_rng(config.seed)
    n = config.nevents
    east, north = rng.uniform(-config.half_width, config.half_width, (2, n))
    depth = rng.uniform(*config.depth_range, n)
    time = np.sort(rng.uniform(*config.time_range, n))
    lat, lon = orthodrome.ne_to_latlon(config.center_lat, config.center_lon, north, east)
    return [
        model.Event(
            name=str(uuid.UUID(bytes=rng.bytes(16), version=4)),
            time=round(float(time[i]), 3),
            lat=round(float(lat[i]), 6),
            lon=round(float(lon[i]), 6),
            depth=round(float(depth[i]), 1),
        )
        for i in range(n)
    ]
