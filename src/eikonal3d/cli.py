"""Command line interface."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from .arrivals import compute_traveltimes, write_qseek
from .config import Config
from .events import generate_events, read_events, write_events
from .stations import load_receivers
from .velocity import VelocityModel, build_model

logger = logging.getLogger("eikonal3d")


def _model_exists(config: Config) -> bool:
    return Path(f"{config.velocity_model.path}.P.mod.hdr").exists()


def make_model(config: Config, force: bool = False) -> None:
    """Build the 3-D velocity model from the `velocity_model.build` settings."""
    path = config.velocity_model.path
    if config.velocity_model.build is None:
        raise SystemExit("The configuration has no velocity_model.build section.")
    if _model_exists(config) and not force:
        raise SystemExit(f"Velocity model {path} exists already; use --force to overwrite it.")
    model = build_model(config.velocity_model.build)
    model.save(path)
    logger.info(
        "Wrote velocity model %s.{P,S}.mod.{hdr,buf}: %s nodes, %g m spacing",
        path,
        "x".join(str(n) for n in model.vp.shape),
        model.spacing,
    )


def make_events(config: Config, force: bool = False) -> None:
    """Write a random event catalogue from the `events.generate` settings."""
    path = config.events.path
    if config.events.generate is None:
        raise SystemExit("The configuration has no events.generate section.")
    if path.exists() and not force:
        raise SystemExit(f"Event catalogue {path} exists already; use --force to overwrite it.")
    events = generate_events(config.events.generate)
    write_events(path, events)
    logger.info("Wrote %d events to %s", len(events), path)


def run(config: Config) -> None:
    """Compute the arrival times and write them in the format of qseek."""
    model = VelocityModel.load(config.velocity_model.path)
    if config.solver.spacing and config.solver.spacing != model.spacing:
        model = model.resampled(config.solver.spacing)
    logger.info(
        "Velocity model: %s nodes, %g m spacing", "x".join(map(str, model.vp.shape)), model.spacing
    )

    stations = config.stations
    receivers = load_receivers(stations.stationxml, stations.selection, stations.epoch)
    positions = model.local(*zip(*((r.lat, r.lon, r.depth_below_sea_level) for r in receivers)))
    inside = model.inside(positions)
    if not inside.all():
        outside = [r.code for r, ok in zip(receivers, inside) if not ok]
        logger.warning(
            "Skipping %d receivers outside the velocity model: %s", len(outside), ", ".join(outside)
        )
        receivers = [r for r, ok in zip(receivers, inside) if ok]
    if not receivers:
        raise SystemExit("No receiver is inside the velocity model.")

    events = read_events(config.events.path)
    inside = model.inside(model.local(*zip(*((e.lat, e.lon, e.depth) for e in events))))
    if not inside.all():
        outside = [e.uid for e, ok in zip(events, inside) if not ok]
        raise SystemExit(f"{len(outside)} events are outside the velocity model: {outside[:5]} ...")

    logger.info(
        "Computing P and S travel times of %d events at %d receivers (%d stations)",
        len(events),
        len(receivers),
        len({r.station_code for r in receivers}),
    )
    start = time.time()
    traveltimes = compute_traveltimes(model, receivers, events, config.solver.workers)
    logger.info("Done in %.0f s", time.time() - start)

    directory = config.output.directory
    write_qseek(directory, model, receivers, events, traveltimes, config.output)
    logger.info("Wrote %s/detections.json and detections_receivers.json", directory)


def plot(config: Config) -> None:
    """Plot stations and events, the velocity model and the travel times."""
    from .plotting import plot_all

    for path in plot_all(config):
        logger.info("Wrote %s", path)


def run_all(config: Config, force: bool = False) -> None:
    """Build the model and the catalogue if they do not exist yet, then run and plot."""
    if force or not _model_exists(config):
        make_model(config, force)
    else:
        logger.info("Using the existing velocity model %s", config.velocity_model.path)
    if force or not config.events.path.exists():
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
    config = Config.load(args.config)
    if args.command in OVERWRITING:
        COMMANDS[args.command](config, args.force)
    else:
        COMMANDS[args.command](config)


if __name__ == "__main__":
    main()
