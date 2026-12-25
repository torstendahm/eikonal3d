"""The command line interface, from the configuration file to the figures."""

import json
from pathlib import Path

import pytest

from eikonal3d.cli import load_inputs, main
from eikonal3d.config import InputError, load_config
from eikonal3d.velocity import VelocityModel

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


def ellipsoid(**values) -> tuple[str, str]:
    """Replacement that adds an ellipsoid anomaly to CONFIG, whose node spacing is 500 m."""
    settings = {"length": 8000.0, "width": 4000.0, "aspect_ratio": 8.0, "dip": 80.0}
    settings |= {"dvs_percent": -10.0} | values
    lines = [f"      {key}: {value}" for key, value in settings.items()]
    anomaly = (
        "    anomalies:\n    - !eikonal3d.EllipsoidAnomaly\n      center: [0.0, 0.0, 6000.0]\n"
    )
    old = "    background_elevation: 600.0"
    return old, old + "\n" + anomaly + "\n".join(lines)


def gaussian(**values) -> tuple[str, str]:
    """Replacement that adds a Gaussian anomaly to CONFIG."""
    settings = {"center": [0.0, 0.0, 6000.0], "sigma": [3000.0, 3000.0, 2000.0]}
    settings |= {"dvp_percent": 5.0} | values
    lines = [f"      {key}: {value}".replace("'", "") for key, value in settings.items()]
    old = "    background_elevation: 600.0"
    return old, f"{old}\n    anomalies:\n    - !eikonal3d.GaussianAnomaly\n" + "\n".join(lines)


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("nworkers: 2", "workers: 2", "workers"),
        (*ellipsoid(dip=100.0), "dip of an ellipsoid anomaly has to be between 0 and 90"),
        (*ellipsoid(width=0.0), "length, width and aspect_ratio .* have to be positive"),
        (*ellipsoid(aspect_ratio=10.0), "800 m .* is not resolved by the grid; .*1000 m"),
        (*ellipsoid(dvs_percent=-100.0), "cannot lower the velocity by 100 %"),
        (*ellipsoid(dip=-10.0), "dip of an ellipsoid anomaly has to be between 0 and 90"),
        (*ellipsoid(dvs_percent=0.0), "needs a dvp_percent or a dvs_percent other than 0"),
        (*ellipsoid(strike=".nan"), "values of an anomaly have to be finite numbers"),
        (*ellipsoid(length=".inf"), "values of an anomaly have to be finite numbers"),
        (*gaussian(dvp_percent=-100.0), "cannot lower the velocity by 100 %"),
        (
            *gaussian(sigma=[3000.0, 3000.0, 400.0]),
            "941.9.* m thickness .*smallest sigma.* not resolved",
        ),
        (*gaussian(center=[0.0, ".nan", 0.0]), "values of an anomaly have to be finite numbers"),
        (
            "    background_elevation: 600.0",
            "    background_elevation: 600.0\n    anomalies:\n    - !eikonal3d.Anomaly\n"
            "      center: [0.0, 0.0, 0.0]\n      dvp_percent: 5.0",
            "has to be a GaussianAnomaly or an EllipsoidAnomaly",
        ),
        ("origin_lat: 50.2331", "origin_lat: .nan", "origin and background_elevation"),
        ("nworkers: 2", "nworkers: 0", "solver.nworkers has to be at least 1"),
        ("--- !eikonal3d.Config\n", "", "first line has to be '--- !eikonal3d.Config'"),
        ("solver: !eikonal3d.SolverConfig", "solver:", "has no type tag"),
        ("!eikonal3d.SolverConfig", "!eikonal3d.Solver", "unknown type tag !eikonal3d.Solver"),
        ("depth_range: [-1500.0, 12500.0]", "depth_range: [12500.0, -1500.0]", "depth_range"),
        ("depth_range: [6000.0, 9000.0]", "depth_range: [9000.0, 6000.0]", "depth_range"),
        ("half_width: 2000.0", "half_width: -2000.0", "half_width"),
        ("nworkers: 2", "nworkers:", "a value is missing or of the wrong type"),
        ("stationxml_paths: [", "stationxml_paths: abc #[", "has to be a list of file names"),
        (
            "nworkers: 2",
            "nworkers: 2\noutput: !eikonal3d.OutputConfig\n  phase_s: cake:P",
            "differ",
        ),
        (*gaussian(sigma=[0.0, 1.0, 1.0]), "sigma of an anomaly"),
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


@pytest.mark.parametrize("name", ["config.yaml", "config_dike.yaml", "config_dike_125.yaml"])
def test_example_configurations_are_valid(name):
    config = load_config(META.parent / name)
    assert config.velocity_model.builder.anomalies
    assert config.events.generator is not None


def test_configuration_with_an_ellipsoid_anomaly(config_path):
    config_path.write_text(CONFIG.replace(*ellipsoid(strike=340.0, dvp_percent=-5.0)))
    (anomaly,) = load_config(config_path).velocity_model.builder.anomalies
    assert (anomaly.strike, anomaly.dip, anomaly.thickness) == (340.0, 80.0, 1000.0)
    main(["model", str(config_path)])
    main(["model", str(config_path)])  # up to date


def test_thin_anomalies_are_reported(config_path, caplog):
    main(["events", str(config_path)])

    def warning(config):
        config_path.write_text(config)
        if "builder:" in config:
            main(["model", str(config_path)])
        caplog.clear()
        load_inputs(load_config(config_path))
        return next((r.getMessage() for r in caplog.records if "thinnest anomaly" in r.message), "")

    # An ellipsoid of 1000 m thickness in a grid of 500 m spacing.
    dike = CONFIG.replace(*ellipsoid())
    assert "is 1000 m thick, fewer than 8 nodes of the solver (500 m spacing)" in warning(dike)
    assert "a solver.spacing of 125 m or less" in warning(dike)
    assert not warning(CONFIG.replace(*ellipsoid(aspect_ratio=2.0)))
    # What counts is the spacing of the solver, and the advice is one that ends the warning.
    assert "(250 m spacing)" in warning(
        dike.replace("nworkers: 2", "nworkers: 2\n  spacing: 250.0")
    )
    assert not warning(dike.replace("nworkers: 2", "nworkers: 2\n  spacing: 125.0"))
    third = CONFIG.replace(*ellipsoid(aspect_ratio=6.0))
    assert "is 1333.33 m thick" in warning(third)
    assert "a solver.spacing of 166.6 m or less" in warning(third)
    assert not warning(third.replace("nworkers: 2", "nworkers: 2\n  spacing: 166.6"))

    # A Gaussian is as thick as 2.355 times its smallest sigma; the thinnest anomaly counts.
    thin = "\n    - !eikonal3d.GaussianAnomaly\n      center: [0.0, 0.0, 3000.0]\n"
    thin += "      sigma: [4000.0, 600.0, 3000.0]\n      dvp_percent: 5.0"
    assert "is 1412.89 m thick" in warning(CONFIG.replace(*gaussian(sigma=[4000.0, 600.0, 3000.0])))
    assert not warning(CONFIG.replace(*gaussian(sigma=[4000.0, 1800.0, 3000.0])))
    old, new = ellipsoid(aspect_ratio=2.0)
    assert "is 1412.89 m thick" in warning(CONFIG.replace(old, new + thin))
    old, new = gaussian(sigma=[4000.0, 600.0, 3000.0])
    assert "is 1000 m thick" in warning(
        CONFIG.replace(old, new + ellipsoid()[1].split("anomalies:")[1])
    )

    # Grid files that are used as they are have no anomalies to judge.
    generated = dike[dike.index("  builder:") : dike.index("solver:")]
    assert not warning(dike.replace(generated, ""))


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
    with pytest.raises(SystemExit, match="Event catalogue .* was generated with other settings"):
        main(["run", *arguments])
    main(["events", *arguments])
    caplog.clear()
    main(["plot", *arguments])
    assert "were not computed from this velocity model, event catalogue" in caplog.text
    main(["all", *arguments])
    assert len(read_lines(directory / "output" / "detections.json")) == 3


def test_files_and_settings_that_do_not_belong_together(config_path, tmp_path, caplog):
    directory = config_path.parent
    events_file = directory / "data" / "events.txt"
    arguments = [str(config_path)]
    background = tmp_path / "background.nd"
    background.write_text((META / "west_bohemia.nd").read_text())
    config = CONFIG.replace(f"{META}/west_bohemia.nd", str(background))
    config_path.write_text(config)
    main(["all", *arguments])

    def plot_is_refused():
        caplog.clear()
        main(["plot", *arguments])
        return "were not computed from this velocity model, event catalogue" in caplog.text

    assert not plot_is_refused()

    # The 1-D model belongs to the settings of the velocity model.
    background.write_text(background.read_text().replace("3.0   5.84", "3.0   5.90"))
    assert "5.90" in background.read_text()
    with pytest.raises(SystemExit, match="Velocity model .* was generated with other settings"):
        main(["run", *arguments])
    main(["model", *arguments])
    assert plot_is_refused()
    main(["run", *arguments])
    assert not plot_is_refused()

    # Arrival times also depend on the stations and on the settings of solver and output.
    for old, new in (
        ("selection_path: selection.txt", "selection_path: fewer.txt"),
        ("nworkers: 2", "nworkers: 2\n  spacing: 250.0"),
        ("nworkers: 2", "nworkers: 2\noutput: !eikonal3d.OutputConfig\n  pick_noise_p: 0.01"),
    ):
        (directory / "fewer.txt").write_text("CZ.NKC\n")
        config_path.write_text(config.replace(old, new))
        assert plot_is_refused()
    config_path.write_text(config)
    assert not plot_is_refused()

    # A catalogue of the user in the place of the generated one is left alone.
    own = events_file.read_text().replace("depth = ", "depth = 1")
    events_file.write_text(own)
    for command in ("events", "run", "all"):
        with pytest.raises(SystemExit, match="is not what eikonal3d generated"):
            main([command, *arguments])
    assert events_file.read_text() == own
    main(["events", *arguments, "--force"])
    assert events_file.read_text() != own
    main(["run", *arguments])

    # So are files without a record, and those of a generation that did not finish.
    (directory / "models" / "test.settings.yaml").unlink()
    with pytest.raises(SystemExit, match="--force replaces it"):
        main(["model", *arguments])
    with pytest.raises(SystemExit, match="`eikonal3d model --force` replaces it"):
        main(["run", *arguments])


def test_generation_that_does_not_finish(config_path, monkeypatch):
    main(["model", str(config_path)])

    def save(self, root):
        Path(f"{root}.P.mod.buf").write_bytes(b"")
        raise OSError("disk full")

    config_path.write_text(
        CONFIG.replace("background_elevation: 600.0", "background_elevation: 0.0")
    )
    monkeypatch.setattr(VelocityModel, "save", save)
    with pytest.raises(SystemExit, match="disk full"):
        main(["model", str(config_path)])
    monkeypatch.undo()

    # The files are neither those of the old settings nor those of the new ones.
    for config in (CONFIG, config_path.read_text()):
        config_path.write_text(config)
        with pytest.raises(SystemExit, match="its generation did not finish"):
            main(["model", str(config_path)])
    main(["model", str(config_path), "--force"])
    main(["model", str(config_path)])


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

    # A catalogue of the user: no generator section.
    generator = CONFIG[CONFIG.index("  generator:") : CONFIG.index("velocity_model:")]
    config_path.write_text(CONFIG.replace(generator, ""))
    with pytest.raises(SystemExit, match="no events.generator section"):
        main(["events", str(config_path)])
    events_file = config_path.parent / "data" / "events.txt"
    event = "time = 2025-09-01 10:00:00\nlatitude = 50.23\nlongitude = 12.45\n"
    separator = "--------------------------------------------\n"
    for text, message in (
        (event + "depth = 9000\n" + separator + event + "depth = 8000\n", "its own name"),
        ("name = a\n" + event, "every event needs a time and a depth"),
        (
            "name = a\nlatitude = 50.23\nlongitude = 12.45\ndepth = 9000\n",
            "needs a time and a depth",
        ),
        ("name = a\n" + event + "depth = deep\n", "events.txt: "),
    ):
        events_file.write_text(text)
        with pytest.raises(SystemExit, match=message):
            main(["run", str(config_path)])


def test_models_that_cannot_be_used(config_path, tmp_path, caplog):
    main(["events", str(config_path)])
    # A step from 3 to 6 km/s: the model is built, but the solver is not made for it.
    background = tmp_path / "step.nd"
    background.write_text("0 3.0 1.7 2.6\n1.6 3.0 1.7 2.6\n1.6 6.0 3.5 2.7\n30 6.0 3.5 2.7\n")
    config_path.write_text(CONFIG.replace(f"{META}/west_bohemia.nd", str(background)))
    main(["model", str(config_path)])
    main(["plot", str(config_path)])
    assert "The velocity model has sharp contrasts" in caplog.text

    config_path.write_text(CONFIG.replace("nworkers: 2", "nworkers: 2\n  spacing: 3000.0"))
    main(["model", str(config_path)])
    with pytest.raises(SystemExit, match="at least 7 are needed along each axis"):
        main(["run", str(config_path)])
    assert "solver.spacing is larger than the node spacing" in caplog.text

    generated = CONFIG[CONFIG.index("  builder:") : CONFIG.index("solver:")]
    config_path.write_text(CONFIG.replace(generated, ""))
    header = config_path.parent / "models" / "test.P.mod.hdr"
    text = header.read_text()
    for broken, message in (
        ("", "test.P.mod.hdr: "),
        ("some text\n", "test.P.mod.hdr: "),
        (text.replace("LatOrig 50", "LatOrig north"), "test.P.mod.hdr: "),
        (text.replace("33 33 29", "2 33 29"), "buffer file does not hold"),
    ):
        header.write_text(broken)
        with pytest.raises(SystemExit, match=message):
            main(["run", str(config_path)])


def test_no_station_left(config_path):
    main(["model", str(config_path)])
    main(["events", str(config_path)])
    config_path.write_text(CONFIG.replace("selection_path: selection.txt", "time: 1990-01-01"))
    with pytest.raises(SystemExit, match="No station left: .* operating on 1990-01-01"):
        main(["run", str(config_path)])
