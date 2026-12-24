"""Command line interface."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
from pyrocko import model, util

from .arrivals import (
    compute_traveltimes,
    event_positions,
    read_qseek,
    station_positions,
    write_qseek,
)
from .config import Config, load_config
from .events import generate_events
from .stations import load_stations
from .velocity import VelocityModel, build_model

logger = logging.getLogger("eikonal3d")


def _model_exists(config: Config) -> bool:
    return Path(f"{config.velocity_model.path}.P.mod.hdr").exists()


def make_model(config: Config, force: bool = False) -> None:
    """Build the 3-D velocity model from the `velocity_model.builder` settings."""
    path = config.velocity_model.path
    if config.velocity_model.builder is None:
        raise SystemExit("The configuration has no velocity_model.builder section.")
    if _model_exists(config) and not force:
        raise SystemExit(f"Velocity model {path} exists already; use --force to overwrite it.")
    velocity_model = build_model(config.velocity_model.builder)
    velocity_model.save(path)
    logger.info(
        "Wrote velocity model %s.{P,S}.mod.{hdr,buf}: %s nodes, %g m spacing",
        path,
        "x".join(map(str, velocity_model.vp.shape)),
        velocity_model.spacing,
    )


def make_events(config: Config, force: bool = False) -> None:
    """Write a random event catalogue from the `events.generator` settings."""
    path = Path(config.events.path)
    if config.events.generator is None:
        raise SystemExit("The configuration has no events.generator section.")
    if path.exists() and not force:
        raise SystemExit(f"Event catalogue {path} exists already; use --force to overwrite it.")
    events = generate_events(config.events.generator)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.dump_events(events, str(path))
    logger.info("Wrote %d events to %s", len(events), path)


def load_inputs(config: Config) -> tuple[VelocityModel, list[model.Station], list[model.Event]]:
    """Read the velocity model, the events and the stations inside the model."""
    velocity_model = VelocityModel.load(config.velocity_model.path)
    if config.solver.spacing and config.solver.spacing != velocity_model.spacing:
        velocity_model = velocity_model.resampled(config.solver.spacing)
    logger.info(
        "Velocity model: %s nodes, %g m spacing",
        "x".join(map(str, velocity_model.vp.shape)),
        velocity_model.spacing,
    )

    events = model.load_events(config.events.path)
    if not events:
        raise SystemExit(f"No events in {config.events.path}.")
    inside = velocity_model.inside(event_positions(velocity_model, events))
    if not inside.all():
        names = [e.name for e, ok in zip(events, inside, strict=True) if not ok]
        raise SystemExit(f"{len(names)} events are outside the velocity model: {names[:5]} ...")

    station_time = config.stations.time or events[0].time
    stations = load_stations(
        config.stations.stationxml_paths, station_time, config.stations.selection_path
    )
    inside = velocity_model.inside(station_positions(velocity_model, stations))
    if not inside.all():
        names = [s.nsl_string() for s, ok in zip(stations, inside, strict=True) if not ok]
        logger.warning(
            "Skipping %d stations outside the velocity model: %s", len(names), ", ".join(names)
        )
        stations = [s for s, ok in zip(stations, inside, strict=True) if ok]
    if not stations:
        raise SystemExit(
            f"No station operating on {util.time_to_str(station_time)} is selected and "
            "inside the velocity model."
        )
    return velocity_model, stations, events


def run(config: Config) -> None:
    """Compute the arrival times and write them in the format of qseek."""
    velocity_model, stations, events = load_inputs(config)
    logger.info(
        "Computing P and S travel times of %d events at %d sensors of %d stations",
        len(events),
        len(stations),
        len({s.nsl()[:2] for s in stations}),
    )
    start = time.time()
    traveltimes = compute_traveltimes(velocity_model, stations, events, config.solver.nworkers)
    logger.info("Done in %.0f s", time.time() - start)

    write_qseek(
        Path(config.output.path), velocity_model, stations, events, traveltimes, config.output
    )
    logger.info("Wrote %s/detections.json and detections_receivers.json", config.output.path)


def plot(config: Config) -> None:
    """Plot stations and events, the velocity model and, if computed, the travel times."""
    from . import plotting

    velocity_model, stations, events = load_inputs(config)
    station_xyz = station_positions(velocity_model, stations)
    event_xyz = event_positions(velocity_model, events)
    names = [".".join(s.nsl()[:2]) for s in stations]
    output = Path(config.output.path)
    directory = output / "plots"

    point = config.plot.slice_point or event_xyz.mean(axis=0)
    paths = plotting.plot_geometry(velocity_model, station_xyz, event_xyz, names, directory)
    paths += plotting.plot_model(velocity_model, station_xyz, event_xyz, np.array(point), directory)
    if (output / "detections_receivers.json").exists():
        results = read_qseek(output, config.output.phase_p, config.output.phase_s)
        paths += plotting.plot_traveltimes(results, directory)
    else:
        logger.info("No arrival times in %s yet: `eikonal3d run` computes them.", output)
    for path in paths:
        logger.info("Wrote %s", path)


def run_all(config: Config, force: bool = False) -> None:
    """Build the model and the catalogue if they do not exist yet, then run and plot."""
    if force or not _model_exists(config):
        make_model(config, force)
    else:
        logger.info("Using the existing velocity model %s", config.velocity_model.path)
    if force or not Path(config.events.path).exists():
        make_events(config, force)
    else:
        logger.info("Using the existing event catalogue %s", config.events.path)
    run(config)
    plot(config)


COMMANDS = {"model": make_model, "events": make_events, "run": run, "plot": plot, "all": run_all}
OVERWRITING = ("model", "events", "all")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="eikonal3d",
        description="Synthetic P- and S-wave arrival times in a 3-D velocity model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, function in COMMANDS.items():
        sub = subparsers.add_parser(name, help=function.__doc__, description=function.__doc__)
        sub.add_argument("config", help="configuration file (YAML)")
        if name in OVERWRITING:
            sub.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    config = load_config(args.config)
    if args.command in OVERWRITING:
        COMMANDS[args.command](config, args.force)
    else:
        COMMANDS[args.command](config)


if __name__ == "__main__":
    main()
