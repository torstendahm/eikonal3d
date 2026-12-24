"""The command line interface, from the configuration file to the figures."""

import json
from pathlib import Path

import pytest

from eikonal3d.cli import main
from eikonal3d.config import InputError, load_config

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
    time_range: [2025-09-01 00:00:00, 2025-09-02 00:00:00]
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


def read_lines(path):
    return [json.loads(line) for line in open(path)]


def test_configuration(config_path):
    config = load_config(config_path)
    directory = config_path.parent
    assert config.events.expand_path(config.events.path) == str(directory / "data" / "events.txt")
    assert config.output.expand_path(config.output.path) == str(directory / "output")
    assert config.velocity_model.builder.anomalies == []


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("nworkers: 2", "workers: 2", "workers"),
        ("nworkers: 2", "nworkers: 0", "solver.nworkers has to be at least 1"),
        ("--- !eikonal3d.Config\n", "", "first line has to be '--- !eikonal3d.Config'"),
        ("solver: !eikonal3d.SolverConfig", "solver:", "has no type tag"),
        ("!eikonal3d.SolverConfig", "!eikonal3d.Solver", "unknown type tag !eikonal3d.Solver"),
        ("depth_range: [-1500.0, 12500.0]", "depth_range: [12500.0, -1500.0]", "depth_range"),
        ("depth_range: [6000.0, 9000.0]", "depth_range: [9000.0, 6000.0]", "depth_range"),
        ("spacing: 500.0", "spacing: 500.0\n   oops", "config.yaml"),
    ],
)
def test_mistakes_in_the_configuration_are_explained(config_path, old, new, message):
    assert old in CONFIG
    config_path.write_text(CONFIG.replace(old, new))
    with pytest.raises(InputError, match=message):
        load_config(config_path)
    with pytest.raises(SystemExit, match="eikonal3d: error: .*config.yaml"):
        main(["run", str(config_path)])


def test_example_configuration_is_valid():
    config = load_config(META.parent / "config.yaml")
    assert config.velocity_model.builder is not None
    assert config.events.generator is not None


def test_all_steps(config_path, caplog):
    directory = config_path.parent
    events_file = directory / "data" / "events.txt"
    arguments = [str(config_path)]
    with pytest.raises(SystemExit, match="No velocity model .*see `eikonal3d model`"):
        main(["run", *arguments])

    main(["all", *arguments])
    assert (directory / "models" / "test.P.mod.hdr").read_text().startswith("33 33 29 ")
    detections = read_lines(directory / "output" / "detections.json")
    receivers = read_lines(directory / "output" / "detections_receivers.json")
    assert len(detections) == len(receivers) == 5
    # SX.WERD is selected but outside this small model.
    assert sorted(r["station"] for r in receivers[0]["receivers"]) == ["KOPD", "LBC", "NKC"]
    assert "Skipping 1 of 4 sensors outside the velocity model" in caplog.text
    assert all(d["in_bounds"] and d["n_stations"] == 3 for d in detections)
    travel_time_plots = ["traveltimes_direction.png", "traveltimes_distance.png"]
    travel_time_plots.append("traveltimes_stations.png")
    assert sorted(p.name for p in (directory / "output" / "plots").glob("*.png")) == [
        "events.png",
        "model_vp.png",
        "model_vpvs.png",
        "model_vs.png",
        "stations_events.png",
        *travel_time_plots,
    ]

    # Nothing is generated again as long as the settings are the same.
    written = events_file.stat().st_mtime_ns
    main(["events", *arguments])
    main(["model", *arguments])
    assert events_file.stat().st_mtime_ns == written

    # Other settings: the old catalogue is not used any more, and `all` replaces it.
    config_path.write_text(CONFIG.replace("nevents: 5", "nevents: 3"))
    with pytest.raises(SystemExit, match="Event catalogue .* was not generated from the settings"):
        main(["run", *arguments])
    main(["events", *arguments])
    caplog.clear()
    for name in travel_time_plots:
        (directory / "output" / "plots" / name).unlink()
    main(["plot", *arguments])
    assert "older than the velocity model or the event catalogue" in caplog.text
    assert not (directory / "output" / "plots" / travel_time_plots[0]).exists()
    main(["all", *arguments])
    assert len(read_lines(directory / "output" / "detections.json")) == 3
    assert (directory / "output" / "plots" / travel_time_plots[0]).exists()

    # Files that eikonal3d did not generate are only replaced with --force.
    (directory / "data" / "events.txt.settings.yaml").unlink()
    with pytest.raises(SystemExit, match="was not generated by eikonal3d; --force replaces it"):
        main(["all", *arguments])
    main(["events", *arguments, "--force"])
    main(["run", *arguments])


def test_solver_spacing(config_path):
    directory = config_path.parent
    main(["model", str(config_path)])
    main(["events", str(config_path)])
    main(["run", str(config_path)])
    coarse = (directory / "output" / "detections_receivers.json").read_text()
    config_path.write_text(CONFIG.replace("nworkers: 2", "nworkers: 2\n  spacing: 250.0"))
    main(["run", str(config_path)])
    fine = (directory / "output" / "detections_receivers.json").read_text()
    # The arrival times change in the milliseconds, the rest stays the same.
    assert fine != coarse
    assert len(fine) == len(coarse)
    assert sum(a != b for a, b in zip(fine, coarse, strict=True)) < 0.02 * len(fine)


def test_events_that_cannot_be_used(config_path):
    main(["model", str(config_path)])
    config_path.write_text(CONFIG.replace("half_width: 2000.0", "half_width: 20000.0"))
    main(["events", str(config_path)])
    with pytest.raises(SystemExit, match="events are outside the velocity model, the first one"):
        main(["run", str(config_path)])

    # A catalogue of the user: no generator section, and events without names.
    generator = CONFIG[CONFIG.index("  generator:") : CONFIG.index("velocity_model:")]
    config_path.write_text(CONFIG.replace(generator, ""))
    events_file = config_path.parent / "data" / "events.txt"
    events_file.write_text(
        "time = 2025-09-01 10:00:00\nlatitude = 50.23\nlongitude = 12.45\ndepth = 9000\n"
        "--------------------------------------------\n"
        "time = 2025-09-01 11:00:00\nlatitude = 50.24\nlongitude = 12.45\ndepth = 8000\n"
    )
    with pytest.raises(SystemExit, match="each with its own name"):
        main(["run", str(config_path)])
    with pytest.raises(SystemExit, match="no events.generator section"):
        main(["events", str(config_path)])


def test_no_station_left(config_path):
    main(["model", str(config_path)])
    main(["events", str(config_path)])
    config_path.write_text(CONFIG.replace("selection_path: selection.txt", "time: 1990-01-01"))
    with pytest.raises(SystemExit, match="No station left: .* operating on 1990-01-01"):
        main(["run", str(config_path)])
