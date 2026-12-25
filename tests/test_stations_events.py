"""Stations from StationXML and random event catalogues."""

import logging
from pathlib import Path

import numpy as np
import pytest
from pyrocko import model, orthodrome, util

from eikonal3d.config import EventGeneratorConfig, InputError
from eikonal3d.events import generate_events
from eikonal3d.stations import load_stations

META = Path(__file__).parent.parent / "meta"
TIME = util.str_to_time("2025-09-01 00:00:00")

STATION_LEVEL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.1">
  <Source>test</Source>
  <Created>2025-01-01T00:00:00</Created>
  <Network code="XX" startDate="2020-01-01T00:00:00">
    <Station code="OLD" startDate="2020-01-01T00:00:00" endDate="2021-01-01T00:00:00">
      <Latitude>50.1</Latitude><Longitude>12.1</Longitude><Elevation>400.0</Elevation>
      <Site><Name>closed</Name></Site>
    </Station>
    <Station code="NEW" startDate="2020-01-01T00:00:00">
      <Latitude>50.2</Latitude><Longitude>12.2</Longitude><Elevation>500.0</Elevation>
      <Site><Name>running</Name></Site>
    </Station>
  </Network>
</FDSNStationXML>
"""


def test_example_stations(caplog):
    with caplog.at_level(logging.WARNING):
        stations = load_stations(
            [str(META / "stationxml" / "*.xml")], TIME, str(META / "stations_names_example.txt")
        )
    assert len({s.nsl()[:2] for s in stations}) == 24
    assert len({s.nsl() for s in stations}) == len(stations)  # one entry per sensor
    assert "GX.STC00, GX.TIS00, SX.MOBS7" in caplog.text

    nkc = next(s for s in stations if s.nsl()[:2] == ("CZ", "NKC"))
    assert (nkc.lat, nkc.lon) == pytest.approx((50.2331, 12.4479), abs=1e-3)
    assert 500.0 < nkc.elevation < 650.0
    # The sensors of the borehole chain differ in depth.
    chain = [s for s in stations if s.station == "LWS00"]
    assert len(chain) > 1
    assert len({s.depth for s in chain}) == len(chain)


def test_selection_by_sensor_and_missing_files(tmp_path):
    selection = tmp_path / "selection.txt"
    selection.write_text("# comment\nCZ.NKC\n6A.LWS00.00  # one sensor of the chain\n")
    stations = load_stations([str(META / "stationxml" / "*.xml")], TIME, str(selection))
    assert sorted(s.nsl() for s in stations) == [("6A", "LWS00", "00"), ("CZ", "NKC", "")]
    with pytest.raises(InputError, match="No StationXML file"):
        load_stations([str(tmp_path / "*.xml")], TIME)


def test_stationxml_without_channels(tmp_path):
    path = tmp_path / "stations.xml"
    path.write_text(STATION_LEVEL_XML)
    stations = load_stations([str(path)], TIME)
    assert [s.nsl() for s in stations] == [("XX", "NEW", "")]
    assert (stations[0].elevation, stations[0].depth) == (500.0, 0.0)
    assert len(load_stations([str(path)], util.str_to_time("2020-06-01 00:00:00"))) == 2


def test_selection_with_wildcards_and_codes_without_station(tmp_path, caplog):
    path = tmp_path / "stations.xml"
    path.write_text(STATION_LEVEL_XML)
    selection = tmp_path / "selection.txt"
    selection.write_text("XX.N*\nXX.OLD\nXX.NONE\n")
    with caplog.at_level(logging.WARNING):
        stations = load_stations([str(path)], TIME, str(selection))
    assert [s.nsl() for s in stations] == [("XX", "NEW", "")]
    assert "1 of 3 selected codes have no sensor operating on 2025-09-01: XX.OLD" in caplog.text
    assert "1 of 3 selected codes have no StationXML metadata: XX.NONE" in caplog.text


def test_random_events(tmp_path):
    config = EventGeneratorConfig(
        nevents=50,
        center_lat=50.2331,
        center_lon=12.4479,
        half_width=3000.0,
        depth_range=(8000.0, 14000.0),
        time_range=(TIME, TIME + 86400.0),
        seed=3,
    )
    events = generate_events(config)
    assert len(events) == 50
    assert len({e.name for e in events}) == 50
    lat, lon = np.array([(e.lat, e.lon) for e in events]).T
    north, east = orthodrome.latlon_to_ne_numpy(config.center_lat, config.center_lon, lat, lon)
    assert np.abs(north).max() < 3010.0 and np.abs(east).max() < 3010.0
    assert np.abs(north).max() > 2500.0  # spread over the box
    assert all(8000.0 <= e.depth <= 14000.0 for e in events)
    assert all(TIME <= e.time <= TIME + 86400.0 for e in events)
    assert [e.time for e in events] == sorted(e.time for e in events)
    assert [e.name for e in generate_events(config)] == [e.name for e in events]

    path = tmp_path / "events.txt"
    model.dump_events(events, str(path))
    loaded = model.load_events(str(path))
    assert [(e.name, e.time, e.lat, e.lon, e.depth) for e in loaded] == [
        (e.name, e.time, e.lat, e.lon, e.depth) for e in events
    ]
