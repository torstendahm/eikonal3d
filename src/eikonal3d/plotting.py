"""Figures of the stations and events, the velocity model and the travel times.

Colours have a fixed meaning in all figures: blue for P waves, orange for S
waves and green for the ratio of the two; stations and events are black.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator
from pyrocko import orthodrome

from .arrivals import Results
from .velocity import VelocityModel

KM = 1000.0

INK, SECONDARY, AXIS, GRID = "#191919", "#666666", "#c2c2c2", "#e7e7e7"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
# Single-hue ramps for magnitudes; the diverging ramp is red for slow and blue for fast.
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGES = ["#fde3d5", "#fbc0a2", "#f79a6b", "#f47230", "#cc5518", "#a03f0e", "#732c08"]
GREENS = ["#d3f5ec", "#a0e8d6", "#5fd6bb", "#00b894", "#00957a", "#00705c", "#004a3d"]
SLOW_FAST = ["#7a1719", "#ec4647", "#efefef", "#257de0", "#0e3d7e"]

STYLE = {
    "font.size": 9,
    "text.color": INK,
    "axes.titlesize": 9,
    "axes.titlelocation": "left",
    "axes.labelcolor": SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.axisbelow": True,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": SECONDARY,
    "ytick.labelcolor": SECONDARY,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.facecolor": "white",
}
REFERENCE_LINE = {"color": SECONDARY, "linewidth": 1.2, "linestyle": (0, (6, 4))}
STATION = {"marker": "^", "s": 38, "color": INK, "edgecolors": "white", "linewidths": 0.8}
EVENT = {"marker": "o", "s": 9, "color": INK, "edgecolors": "white", "linewidths": 0.4}
# Events where they are not the subject of the figure and must not hide what is below them.
EVENT_FAINT = {"marker": "o", "s": 4, "color": INK, "alpha": 0.3, "linewidths": 0}


def _colormap(colors: list[str]) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("ramp", colors)


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def _three_views(velocity_model: VelocityModel, extent, count: int = 1, map_width: float = 5.0):
    """Figure with `count` views of a volume, all panels of a view at the same scale.

    A view is a map with a west-east depth section below it and a south-north
    depth section to its right; the corner below the latter is free. `extent`
    holds (min, max) of east, north and depth in km in the frame of the model.
    Returns the figure and, for every view, the axes of the map, the two
    sections and the corner.
    """
    lat, lon = velocity_model.lat, velocity_model.lon
    origin = f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.4f}°{'E' if lon >= 0 else 'W'}"
    (e0, e1), (n0, n1), (z0, z1) = extent
    scale = map_width / (e1 - e0)
    height, thickness = scale * (n1 - n0), scale * (z1 - z0)
    left, right, bottom, top, gap = 0.7, 0.35, 0.95, 0.85, 0.12
    view_width = left + map_width + gap + thickness + right
    fig_width, fig_height = count * view_width, bottom + thickness + gap + height + top
    fig = Figure(figsize=(fig_width, fig_height))

    def axes(x, y, width, height, **kwargs):
        rect = [x / fig_width, y / fig_height, width / fig_width, height / fig_height]
        return fig.add_axes(rect, **kwargs)

    views = []
    for i in range(count):
        x, y = i * view_width + left, bottom + thickness + gap
        ax_map = axes(x, y, map_width, height)
        ax_we = axes(x, bottom, map_width, thickness, sharex=ax_map)
        ax_sn = axes(x + map_width + gap, y, thickness, height, sharey=ax_map)
        corner = axes(x + map_width + gap, bottom, thickness, thickness, sharey=ax_we)
        ax_map.set(xlim=(e0, e1), ylim=(n0, n1), ylabel="North [km]")
        ax_we.set(ylim=(z1, z0), xlabel=f"East of {origin} [km]", ylabel="Depth [km]")
        ax_sn.set(xlim=(z0, z1), xlabel="Depth [km]")
        ax_sn.xaxis.tick_top()
        ax_we.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax_sn.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax_sn.xaxis.set_label_position("top")
        ax_map.tick_params(labelbottom=False)
        ax_sn.tick_params(labelleft=False)
        corner.tick_params(labelleft=False)
        views.append((ax_map, ax_we, ax_sn, corner))
    return fig, views


def _title(ax, title: str, subtitle: str) -> None:
    """Bold title and a subtitle above the upper left corner of an axes."""
    lines = subtitle.count("\n") + 1
    ax.annotate(
        subtitle, (0, 1), (0, 6), "axes fraction", "offset points", va="bottom", color=SECONDARY
    )
    ax.annotate(
        title,
        (0, 1),
        (0, 10 + 12 * lines),
        "axes fraction",
        "offset points",
        va="bottom",
        fontsize=11,
        weight="bold",
    )


def _header(fig: Figure, title: str, subtitle: str) -> None:
    """Bold title and a subtitle in a band at the top of a figure with constrained layout."""
    height = 72 * fig.get_figheight()
    band = 28 + 14 * (subtitle.count("\n") + 1)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - band / height))
    fig.text(0.01, 1 - 6 / height, title, va="top", fontsize=11, weight="bold")
    fig.text(0.01, 1 - 23 / height, subtitle, va="top", color=SECONDARY)


def _scatter_views(view, stations: np.ndarray, events: np.ndarray, event_style: dict) -> None:
    """Draw stations and events (east, north, depth in km) in the three panels of a view."""
    for ax, (i, j) in zip(view, ((0, 1), (0, 2), (2, 1)), strict=False):
        ax.scatter(events[:, i], events[:, j], zorder=3, **event_style)
        ax.scatter(stations[:, i], stations[:, j], zorder=4, **STATION)


def _label_stations(ax, names: list[str], positions: np.ndarray, fontsize: float = 7) -> None:
    """Write the station codes next to the stations, where they overlap least with others."""
    anchors = ax.transData.transform(positions) * 72 / ax.figure.dpi  # in points
    taken = [(x - 5, y - 5, x + 5, y + 5) for x, y in anchors]  # the station symbols
    sides = [(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    for name, position, (x, y) in zip(names, positions, anchors, strict=True):
        width, height = 0.68 * fontsize * len(name), fontsize

        def box(side, x=x, y=y, width=width, height=height):
            left = x + 6 * side[0] - width * (1 - side[0]) / 2
            lower = y + 6 * side[1] - height * (1 - side[1]) / 2
            return left, lower, left + width, lower + height

        def overlap(side):
            a = box(side)
            return sum(
                max(min(a[2], b[2]) - max(a[0], b[0]), 0)
                * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
                for b in taken
            )

        side = min(sides, key=overlap)
        taken.append(box(side))
        ax.annotate(
            name,
            position,
            (6 * side[0], 6 * side[1]),
            textcoords="offset points",
            ha=("right", "center", "left")[side[0] + 1],
            va=("top", "center", "bottom")[side[1] + 1],
            fontsize=fontsize,
            path_effects=[withStroke(linewidth=1.5, foreground="white")],
            zorder=5,
        )


@matplotlib.rc_context(STYLE)
def plot_geometry(
    velocity_model: VelocityModel,
    stations: np.ndarray,
    events: np.ndarray,
    names: list[str],
    directory: Path,
) -> list[Path]:
    """Map and depth sections of stations and events: the whole model, and the hypocentres.

    `stations` and `events` are positions (east, north, depth) in m in the
    frame of the model, `names` the codes of the stations.
    """
    stations, events = stations / KM, events / KM
    # One label per station: the sensors of a borehole chain share their code.
    codes = sorted(set(names))
    labelled = stations[[names.index(code) for code in codes], :2]
    model_extent = [(axis[0] / KM, axis[-1] / KM) for axis in velocity_model.axes]
    low, high = np.floor(events.min(axis=0) - 0.5), np.ceil(events.max(axis=0) + 0.5)
    figures = [
        (
            "stations_events.png",
            7.0,
            model_extent,
            EVENT_FAINT,
            "Stations and events",
            f"{len(codes)} stations with {len(names)} sensors and {len(events)} events.\n"
            "The frame is the boundary of the velocity model. Depth below sea level.",
        ),
        (
            "events.png",
            5.0,
            list(zip(low, high, strict=True)),
            EVENT,
            "Hypocentres",
            f"{len(events)} events and the stations above them. Depth below sea level.",
        ),
    ]
    paths = []
    for filename, map_width, extent, event_style, title, subtitle in figures:
        fig, (view,) = _three_views(velocity_model, extent, map_width=map_width)
        ax_map, _, _, corner = view
        _scatter_views(view, stations, events, event_style)
        _label_stations(ax_map, codes, labelled)
        _title(ax_map, title, subtitle)
        corner.axis("off")
        for label, style in (("Station", STATION), ("Event", event_style)):
            corner.scatter([], [], label=label, **style)
        corner.legend(loc="center", handletextpad=0.2)
        paths.append(_save(fig, directory / filename))
    return paths


def _slices(fig, view, axes, index, field, colors, limits, label) -> None:
    """Draw the three slices of a field through the node `index`, and its depth profile."""
    ax_map, ax_we, ax_sn, corner = view
    east, north, depth = axes
    i, j, k = index
    half = (east[1] - east[0]) / 2
    cmap, norm = _colormap(colors), Normalize(*limits)

    def image(ax, values, x, y):
        """Draw `values`, indexed [x, y], without changing the axis limits."""
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.imshow(
            values.T,
            origin="lower",
            extent=(x[0] - half, x[-1] + half, y[0] - half, y[-1] + half),
            cmap=cmap,
            norm=norm,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set(xlim=xlim, ylim=ylim)

    image(ax_map, field[:, :, k], east, north)
    image(ax_we, field[:, j, :], east, depth)
    image(ax_sn, field[i, :, :].T, depth, north)
    for ax, x, y in (
        (ax_map, east[i], north[j]),
        (ax_we, east[i], depth[k]),
        (ax_sn, depth[k], north[j]),
    ):
        ax.axvline(x, **REFERENCE_LINE)
        ax.axhline(y, **REFERENCE_LINE)

    # Depth profile below the crossing point and the range of the values at each depth.
    # Its value axis is the colour bar below it.
    low, high = field.min(axis=(0, 1)), field.max(axis=(0, 1))
    corner.fill_betweenx(depth, low, high, color=AXIS, linewidth=0)
    corner.plot(field[i, j, :], depth, color=INK, linewidth=1.5)
    corner.set_xlim(*limits)
    corner.tick_params(labelbottom=False)
    box = corner.get_position()
    strip = 0.1 / fig.get_figheight()
    colorbar = fig.colorbar(
        ScalarMappable(norm, cmap),
        cax=fig.add_axes([box.x0, box.y0 - 1.6 * strip, box.width, strip]),
        orientation="horizontal",
    )
    colorbar.set_label(label)
    colorbar.outline.set_visible(False)


@matplotlib.rc_context(STYLE)
def plot_model(
    velocity_model: VelocityModel,
    stations: np.ndarray,
    events: np.ndarray,
    point: np.ndarray,
    directory: Path,
) -> list[Path]:
    """Slices of Vp, Vs and Vp/Vs through the grid node closest to `point`.

    `stations`, `events` and `point` are positions (east, north, depth) in m.
    """
    axes = [axis / KM for axis in velocity_model.axes]
    extent = [(axis[0], axis[-1]) for axis in axes]
    index = [int(np.abs(axis - x / KM).argmin()) for axis, x in zip(axes, point, strict=True)]
    east, north, depth = (axis[n] for axis, n in zip(axes, index, strict=True))
    subtitle = (
        f"Map at {depth:.1f} km depth; sections at {north:.1f} km north and {east:.1f} km east.\n"
        "Lower right: profile where the dashed lines cross, and range in the model."
    )

    def figure(filename, panels):
        fig, views = _three_views(velocity_model, extent, len(panels))
        for view, (title, field, colors, limits, label) in zip(views, panels, strict=True):
            _slices(fig, view, axes, index, field, colors, limits, label)
            _scatter_views(view, stations / KM, events / KM, EVENT_FAINT)
            _title(view[0], title, subtitle)
        return _save(fig, directory / filename)

    paths = []
    for phase, velocity, colors in (
        ("P", velocity_model.vp / KM, BLUES),
        ("S", velocity_model.vs / KM, ORANGES),
    ):
        # The median, unlike the mean, is not shifted by the anomalies themselves.
        deviation = 100.0 * (velocity / np.median(velocity, axis=(0, 1)) - 1.0)
        limit = max(np.abs(deviation).max(), 1.0)
        panels = [
            (
                f"{phase} velocity",
                velocity,
                colors,
                (velocity.min(), velocity.max()),
                f"V{phase.lower()} [km/s]",
            ),
            (
                f"{phase} velocity: deviation from the median of each depth",
                deviation,
                SLOW_FAST,
                (-limit, limit),
                "Deviation [%]",
            ),
        ]
        paths.append(figure(f"model_v{phase.lower()}.png", panels))

    ratio = velocity_model.vp / velocity_model.vs
    limits = (ratio.min(), max(ratio.max(), ratio.min() + 0.02))
    paths.append(figure("model_vpvs.png", [("Vp/Vs", ratio, GREENS, limits, "Vp/Vs")]))
    return paths


def _offsets(results: Results, events: np.ndarray) -> np.ndarray:
    """Vectors (east, north, depth) from events (n, 3) to the stations: (n, n_stations, 3)."""
    lat, lon = np.array([station.effective_latlon for station in results.stations]).T
    north, east = orthodrome.latlon_to_ne_numpy(results.lat, results.lon, lat, lon)
    depth = [station.depth - station.elevation for station in results.stations]
    return np.column_stack([east, north, depth])[None] - events[:, None]


def _chart(ax, grid: str) -> None:
    """Axes of a chart: open frame and a hairline grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid)
    ax.tick_params(length=0)


@matplotlib.rc_context(STYLE)
def plot_traveltimes(results: Results, directory: Path) -> list[Path]:
    """Travel times (arrival time minus origin time) against distance and direction."""
    tp, ts = results.traveltimes
    n_events, n_stations = tp.shape
    distance = np.linalg.norm(_offsets(results, results.events), axis=2)
    count = f"{n_events} events at {n_stations} sensors"

    # Travel time against distance, and Wadati diagram.
    fig = Figure(figsize=(10, 4.9), layout="constrained")
    ax_time, ax_wadati = fig.subplots(1, 2)
    farthest = np.unravel_index(distance.argmax(), distance.shape)
    for times, color, name in ((tp, BLUE, "P"), (ts, ORANGE, "S")):
        ax_time.scatter(distance / KM, times, s=5, color=color, alpha=0.35, linewidths=0)
        ax_time.annotate(
            name,
            (distance[farthest] / KM, times[farthest]),
            (8, 0),
            textcoords="offset points",
            va="center",
            weight="bold",
        )
    ax_time.set(xlabel="Hypocentral distance [km]", ylabel="Travel time [s]")
    ax_time.set(xlim=(0, None), ylim=(0, None), title="Travel time against distance")

    slope = (tp * (ts - tp)).sum() / (tp * tp).sum()
    ax_wadati.scatter(tp, ts - tp, s=5, color=GREEN, alpha=0.35, linewidths=0)
    ax_wadati.plot([0, tp.max()], [0, slope * tp.max()], **REFERENCE_LINE)
    ax_wadati.annotate(
        f"Line through the origin:\nslope {slope:.3f}, Vp/Vs = {1 + slope:.3f}",
        (0.6 * tp.max(), 0.6 * slope * tp.max()),
        (10, -24),
        textcoords="offset points",
    )
    ax_wadati.set(xlabel="P travel time [s]", ylabel="S minus P travel time [s]")
    ax_wadati.set(xlim=(0, None), ylim=(0, None), title="Wadati diagram")
    for ax in (ax_time, ax_wadati):
        _chart(ax, "both")
    _header(fig, "Travel times of P and S waves", f"Arrival time minus origin time, {count}.")
    paths = [_save(fig, directory / "traveltimes_distance.png")]

    # Direction of the stations as seen from the centre of the events.
    east, north, _ = _offsets(results, results.events.mean(axis=0)[None])[0].T
    azimuth = np.degrees(np.arctan2(east, north)) % 360.0
    epicentral = np.hypot(east, north) / KM

    # Statistics for each station, ordered by azimuth.
    order = np.lexsort((epicentral, azimuth))
    rows = np.arange(n_stations)
    fig = Figure(figsize=(10, 1.5 + 0.22 * n_stations), layout="constrained")
    ax_distance, *ax_times = fig.subplots(1, 4, sharey=True, width_ratios=[1, 2, 2, 2])
    ax_distance.barh(rows, epicentral[order], height=0.45, color=AXIS)
    ax_distance.set(xlabel="Epicentral distance [km]", ylim=(n_stations - 0.4, -0.6))
    ax_distance.set_yticks(rows, [results.stations[k].nsl_string().rstrip(".") for k in order])
    statistics = [
        ("P travel time [s]", tp, BLUE),
        ("S travel time [s]", ts, ORANGE),
        ("S / P travel time", ts / tp, GREEN),
    ]
    for ax, (label, values, color) in zip(ax_times, statistics, strict=True):
        low, q1, median, q3, high = np.percentile(values[:, order], [0, 25, 50, 75, 100], axis=0)
        ax.hlines(rows, low, high, color=SECONDARY, linewidth=0.8)
        ax.hlines(rows, q1, q3, color=color, linewidth=5)
        ax.plot(median, rows, "o", markersize=4.5, color=INK, markeredgecolor="white")
        ax.set_xlabel(label)
    in_margin = {"textcoords": "offset points", "color": SECONDARY, "fontsize": 8}
    ax = ax_times[-1]
    ax.annotate("Azimuth", (1, 1), (6, 4), "axes fraction", **in_margin)
    for row, k in zip(rows, order, strict=True):
        ax.annotate(
            f"{azimuth[k]:.0f}°",
            (1, row),
            (6, 0),
            ax.get_yaxis_transform(),
            va="center",
            **in_margin,
        )
    for ax in (ax_distance, *ax_times):
        _chart(ax, "x")
    _header(
        fig,
        "Travel times at each station, ordered by azimuth",
        f"Arrival time minus origin time, {count}. Azimuth and distance from the centre of the "
        "events.\nDot: median; bar: central half of the events; line: all events.",
    )
    paths.append(_save(fig, directory / "traveltimes_stations.png"))

    # Mean velocity along the path and S/P ratio as a function of direction.
    quantities = [
        ("Mean P velocity along the path [km/s]", distance / tp / KM, BLUES),
        ("Mean S velocity along the path [km/s]", distance / ts / KM, ORANGES),
        ("S / P travel time", ts / tp, GREENS),
    ]
    # The distance labels go into the widest gap between the stations.
    sorted_azimuth = np.sort(azimuth)
    gaps = np.diff(sorted_azimuth, append=sorted_azimuth[0] + 360.0)
    label_azimuth = sorted_azimuth[gaps.argmax()] + gaps.max() / 2
    fig = Figure(figsize=(11, 4.9), layout="constrained")
    polar = fig.subplots(1, 3, subplot_kw={"projection": "polar"})
    for ax, (label, values, colors) in zip(polar, quantities, strict=True):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        marks = ax.scatter(
            np.radians(azimuth),
            epicentral,
            c=values.mean(axis=0),
            cmap=_colormap(colors[2:]),  # light colours would vanish on the white background
            s=48,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax.set_thetagrids(range(0, 360, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
        ax.set_rlim(0, None)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter("{x:.0f} km")
        ax.set_rlabel_position(label_azimuth)
        ax.spines["polar"].set_visible(False)
        colorbar = fig.colorbar(marks, ax=ax, orientation="horizontal", shrink=0.75, pad=0.08)
        colorbar.set_label(label)
        colorbar.locator = MaxNLocator(4)
        colorbar.update_ticks()
        colorbar.outline.set_visible(False)
    _header(
        fig,
        "Travel times in different directions",
        f"Each dot is a sensor at its azimuth and epicentral distance from the centre of the "
        f"events; mean over {n_events} events.\n"
        "Velocity along the path: hypocentral distance divided by travel time.",
    )
    paths.append(_save(fig, directory / "traveltimes_direction.png"))
    return paths
