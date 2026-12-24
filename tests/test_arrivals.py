"""Arrival times of events at stations and the qseek-style output."""

import json

import numpy as np
import pytest
from pyrocko import model, orthodrome, util

from eikonal3d.arrivals import compute_traveltimes, read_qseek, write_qseek
from eikonal3d.config import InputError, OutputConfig
from eikonal3d.velocity import VelocityModel

LAT, LON = 50.2, 12.4
VP, VS = 6000.0, 3500.0
TIME = util.str_to_time("2025-09-01 12:00:00")

# Fields of the two files that qseek writes (version 2025).
DETECTION_KEYS = {
    "lat", "lon", "east_shift", "north_shift", "elevation", "depth", "uid", "time", "semblance",
    "n_stations", "distance_border", "in_bounds", "uncertainty", "magnitudes", "features",
}  # fmt: skip
RECEIVER_KEYS = {
    "lat", "lon", "east_shift", "north_shift", "elevation", "depth", "network", "station",
    "location", "phase_arrivals",
}  # fmt: skip


@pytest.fixture(scope="module")
def setup():
    shape = (41, 41, 33)
    velocity_model = VelocityModel(
        LAT,
        LON,
        np.array([-5000.0, -5000.0, -1000.0]),
        250.0,
        np.full(shape, VP),
        np.full(shape, VS),
    )
    stations = []
    for code, north, east, elevation, depth in (
        ("AAA", 1000.0, -2000.0, 500.0, 0.0),
        ("BBB", -3000.0, 2500.0, 300.0, 150.0),
    ):
        lat, lon = orthodrome.ne_to_latlon(LAT, LON, north, east)
        stations.append(
            model.Station(
                network="XX",
                station=code,
                location="",
                lat=float(lat),
                lon=float(lon),
                elevation=elevation,
                depth=depth,
            )  # fmt: skip
        )
    events = []
    for i, (north, east, depth) in enumerate(((0.0, 0.0, 5000.0), (2000.0, -1500.0, 6200.0))):
        lat, lon = orthodrome.ne_to_latlon(LAT, LON, north, east)
        events.append(
            model.Event(
                name=f"event-{i}", time=TIME + 60.0 * i, lat=float(lat), lon=float(lon), depth=depth
            )
        )
    traveltimes = compute_traveltimes(velocity_model, stations, events, nworkers=2)
    return velocity_model, stations, events, traveltimes


def test_traveltimes_in_homogeneous_model(setup):
    velocity_model, stations, events, traveltimes = setup
    sensors = velocity_model.positions(stations)
    hypocentres = velocity_model.positions(events)
    # Sensor depth is counted from the surface, positions from sea level.
    assert sensors[1, 2] == pytest.approx(-150.0)
    distance = np.linalg.norm(hypocentres[:, None] - sensors[None], axis=2)
    assert traveltimes.shape == (2, 2, 2)
    assert traveltimes[0] == pytest.approx(distance / VP, abs=1e-9)
    assert traveltimes[1] == pytest.approx(distance / VS, abs=1e-9)


def test_qseek_files(setup, tmp_path):
    velocity_model, stations, events, traveltimes = setup
    config = OutputConfig(phase_p="cake:P", phase_s="cake:S")
    write_qseek(tmp_path, velocity_model, stations, events, traveltimes, config)

    detections = [json.loads(line) for line in open(tmp_path / "detections.json")]
    receivers = [json.loads(line) for line in open(tmp_path / "detections_receivers.json")]
    assert len(detections) == len(receivers) == 2
    assert set(detections[0]) == DETECTION_KEYS
    assert set(receivers[0]) == {"event_uid", "receivers", "n_receivers"}
    assert (
        [d["uid"] for d in detections]
        == [r["event_uid"] for r in receivers]
        == ["event-0", "event-1"]
    )
    assert detections[1]["time"] == "2025-09-01T12:01:00.000000Z"
    assert (detections[1]["east_shift"], detections[1]["north_shift"]) == pytest.approx(
        (-1500.0, 2000.0), abs=10.0
    )
    assert detections[1]["depth"] == 6200.0
    assert detections[1]["n_stations"] == receivers[1]["n_receivers"] == 2

    receiver = receivers[1]["receivers"][1]
    assert set(receiver) == RECEIVER_KEYS
    assert (receiver["station"], receiver["elevation"], receiver["depth"]) == ("BBB", 300.0, 150.0)
    arrival = receiver["phase_arrivals"]["cake:S"]
    assert set(arrival) == {"phase", "model", "observed", "station_delay"}
    assert arrival["model"]["time"] == arrival["observed"]["time"]  # no pick noise
    modelled = util.str_to_time(arrival["model"]["time"][:-1], format="%Y-%m-%dT%H:%M:%S.OPTFRAC")
    assert modelled - events[1].time == pytest.approx(traveltimes[1, 1, 1], abs=1e-6)

    results = read_qseek(tmp_path, "cake:P", "cake:S")
    assert results.traveltimes == pytest.approx(traveltimes, abs=2e-6)
    assert np.array_equal(results.observed, results.traveltimes)
    assert [s.nsl() for s in results.stations] == [s.nsl() for s in stations]
    assert results.events == pytest.approx(velocity_model.positions(events))

    with pytest.raises(InputError, match="no arrivals of phase P or cake:S.*hold cake:P, cake:S"):
        read_qseek(tmp_path, "P", "cake:S")
    lines = (tmp_path / "detections_receivers.json").read_text().splitlines()
    (tmp_path / "detections_receivers.json").write_text(lines[0] + "\n" + lines[0] + "\n")
    with pytest.raises(InputError, match="unique"):
        read_qseek(tmp_path, "cake:P", "cake:S")


@pytest.mark.parametrize("noisy", [0, 1])
def test_pick_noise_only_changes_the_observed_times(setup, tmp_path, noisy):
    velocity_model, stations, events, traveltimes = setup
    sigma = [0.0, 0.0]
    sigma[noisy] = 0.02
    config = OutputConfig(pick_noise_p=sigma[0], pick_noise_s=sigma[1], seed=5)
    write_qseek(tmp_path, velocity_model, stations, events, traveltimes, config)
    results = read_qseek(tmp_path, "cake:P", "cake:S")
    assert results.traveltimes == pytest.approx(traveltimes, abs=2e-6)
    noise = results.observed - results.traveltimes
    assert 0.002 < np.abs(noise[noisy]).max() < 0.1
    assert np.all(noise[1 - noisy] == 0.0)
