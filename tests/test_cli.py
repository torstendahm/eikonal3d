"""The command line interface, from the configuration file to the figures."""

import json
from pathlib import Path

import pytest

from eikonal3d.cli import main
from eikonal3d.config import load_config

META = Path(__file__).parent.parent / "meta"

CONFIG = f"""--- !eikonal3d.Config
stations: !eikonal3d.StationsConfig
  stationxml_paths: ['{META}/stationxml/*.xml']
  selection_path: selection.txt
events: !eikonal3d.EventsConfig
  path: data/events.txt
  generator: !eikonal3d.EventGeneratorConfig
    nevents: 5
    center_lat: 50.2331
    center_lon: 12.4479
    half_width: 2000.0
    depth_range: [6000.0, 9000.0]
    time_range: ['2025-09-01 00:00:00', '2025-09-02 00:00:00']
velocity_model: !eikonal3d.VelocityModelConfig
  path: models/test
  builder: !eikonal3d.ModelBuilderConfig
    origin_lat: 50.2331
    origin_lon: 12.4479
    east_range: [-8000.0, 8000.0]
    north_range: [-8000.0, 8000.0]
    depth_range: [-1500.0, 12500.0]
    spacing: 500.0
    background_path: '{META}/west_bohemia.nd'
    background_elevation: 600.0
solver: !eikonal3d.SolverConfig
  nworkers: 2
"""


@pytest.fixture
def config_path(tmp_path):
    (tmp_path / "selection.txt").write_text("CZ.NKC\nWB.KOPD\nWB.LBC\nSX.WERD\n")
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    return path


def test_configuration(config_path):
    config = load_config(config_path)
    assert config.events.path == str(config_path.parent / "data" / "events.txt")
    assert config.output.path == str(config_path.parent / "output")
    assert config.velocity_model.builder.anomalies == []
    config_path.write_text(CONFIG.replace("nworkers: 2", "workers: 2"))
    with pytest.raises(Exception, match="workers"):
        load_config(config_path)
    config_path.write_text(CONFIG.replace("--- !eikonal3d.Config\n", ""))
    with pytest.raises(ValueError, match="eikonal3d.Config"):
        load_config(config_path)


def test_example_configuration_is_valid():
    config = load_config(META.parent / "config.yaml")
    assert len(config.velocity_model.builder.anomalies) == 3
    assert config.events.generator.nevents == 200


def test_all_steps(config_path, caplog):
    directory = config_path.parent
    main(["all", str(config_path)])
    assert (directory / "models" / "test.P.mod.hdr").read_text().startswith("33 33 29 ")

    detections = [json.loads(line) for line in open(directory / "output" / "detections.json")]
    receivers = [
        json.loads(line) for line in open(directory / "output" / "detections_receivers.json")
    ]
    assert len(detections) == len(receivers) == 5
    # SX.WERD is selected but outside this small model.
    assert sorted(r["station"] for r in receivers[0]["receivers"]) == ["KOPD", "LBC", "NKC"]
    assert "Skipping 1 stations outside the velocity model: SX.WERD" in caplog.text
    assert all(d["in_bounds"] and d["n_stations"] == 3 for d in detections)

    plots = sorted(p.name for p in (directory / "output" / "plots").glob("*.png"))
    assert plots == [
        "events.png",
        "model_vp.png",
        "model_vpvs.png",
        "model_vs.png",
        "stations_events.png",
        "traveltimes_direction.png",
        "traveltimes_distance.png",
        "traveltimes_stations.png",
    ]

    # Existing input files are kept unless --force is given.
    events = (directory / "data" / "events.txt").read_text()
    with pytest.raises(SystemExit, match="exists already"):
        main(["events", str(config_path)])
    with pytest.raises(SystemExit, match="exists already"):
        main(["model", str(config_path)])
    main(["all", str(config_path)])
    assert (directory / "data" / "events.txt").read_text() == events
    main(["events", str(config_path), "--force"])


def test_events_outside_the_model_are_an_error(config_path):
    config_path.write_text(CONFIG.replace("half_width: 2000.0", "half_width: 20000.0"))
    main(["model", str(config_path)])
    main(["events", str(config_path)])
    with pytest.raises(SystemExit, match="outside the velocity model"):
        main(["run", str(config_path)])
