"""Figures of the stations and events, the velocity model and the travel times.

Colours have a fixed meaning: quantities of P waves are blue, those of S waves
orange and ratios of the two green; stations and events are black. Deviations
from a reference are red where the model is slow and blue where it is fast.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator

from .arrivals import Results
from .velocity import VelocityModel, local_positions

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
# Events in the overview, where single events cannot be told apart anyway.
EVENT_FAINT = {"marker": "o", "s": 4, "color": INK, "alpha": 0.3, "linewidths": 0}
# Coordinates (0: east, 1: north, 2: depth) on the x and y axis of the map and the two sections.
VIEW_AXES = ((0, 1), (0, 2), (2, 1))
# Sides of a station on which its label can be, in the order of preference.
SIDES = np.array([(1, 1), (-1, 1), (1, -1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)])
LABEL_SIZE = 7
LABEL_OFFSET = 6  # points between a station and its label
LABEL_CLEARANCE = 1.5 * LABEL_OFFSET  # points between a label and another station
MARKER_SIZE = 5  # points from the centre of a station marker to its edge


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


def _scatter(view, points: np.ndarray, **style) -> None:
    """Draw points (east, north, depth in km) in the map and the two sections of a view."""
    for ax, (i, j) in zip(view, VIEW_AXES, strict=False):
        ax.scatter(points[:, i], points[:, j], **style)


def _label_stations(ax, names: list[str], positions: np.ndarray) -> None:
    """Write the station codes next to the stations.

    A label goes to a side of its station where it does not overlap with
    other stations or the labels placed before it. Where no side is free, as
    in a dense network, and for stations outside the axes, it is left out.
    """
    points = 72 / ax.figure.dpi
    anchors = ax.transData.transform(positions) * points
    frame = ax.get_window_extent().get_points() * points
    taken = np.empty((2, 0, 2))  # lower and upper corners of the labels so far
    for name, position, anchor in zip(names, positions, anchors, strict=True):
        if np.any(anchor < frame[0]) or np.any(anchor > frame[1]):
            continue
        # A label keeps clear of the other stations, so that it is closest to
        # its own; of stations at the same place, only of the marker.
        same_place = np.abs(anchors - anchor).max(axis=1) < MARKER_SIZE
        margin = np.where(same_place, MARKER_SIZE, LABEL_CLEARANCE)[:, None]
        lower = np.vstack([anchors - margin, taken[0]])
        upper = np.vstack([anchors + margin, taken[1]])

        size = np.array([0.74 * LABEL_SIZE * len(name), LABEL_SIZE])
        corners = (
            anchor + LABEL_OFFSET * SIDES + size * (SIDES - 1) / 2
        )  # of the eight possible boxes
        overlap = np.minimum(corners[:, None] + size, upper) - np.maximum(corners[:, None], lower)
        inside = np.minimum(corners + size, frame[1]) - np.maximum(corners, frame[0])
        crowding = overlap.clip(0).prod(axis=2).sum(axis=1) - inside.clip(0).prod(axis=1)
        best = crowding.argmin()
        if crowding[best] > -0.95 * size.prod():
            continue
        taken = np.hstack([taken, [[corners[best]], [corners[best] + size]]])
        ax.annotate(
            name,
            position,
            LABEL_OFFSET * SIDES[best],
            textcoords="offset points",
            ha=("right", "center", "left")[SIDES[best, 0] + 1],
            va=("top", "center", "bottom")[SIDES[best, 1] + 1],
            fontsize=LABEL_SIZE,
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

    def figure(filename, extent, map_width, event_style, title, subtitle):
        fig, (view,) = _three_views(velocity_model, extent, map_width=map_width)
        ax_map, _, _, corner = view
        _scatter(view, events, zorder=3, **event_style)
        _scatter(view, stations, zorder=4, **STATION)
        _label_stations(ax_map, codes, labelled)
        _title(ax_map, title, subtitle)
        corner.axis("off")
        for label, style in (("Station", STATION), ("Event", event_style)):
            corner.scatter([], [], label=label, **style)
        corner.legend(loc="center", handletextpad=0.2)
        return _save(fig, directory / filename)

    low, high = np.floor(events.min(axis=0) - 0.5), np.ceil(events.max(axis=0) + 0.5)
    return [
        figure(
            "stations_events.png",
            [(axis[0] / KM, axis[-1] / KM) for axis in velocity_model.axes],
            7.0,
            EVENT_FAINT,
            "Stations and events",
            f"{len(codes)} stations with {len(names)} sensors and {len(events)} events.\n"
            "The frame is the boundary of the velocity model. Depth below sea level.",
        ),
        figure(
            "events.png",
            list(zip(low, high, strict=True)),
            5.0,
            EVENT,
            "Hypocentres",
            f"{len(events)} events and the stations above them. Depth below sea level.",
        ),
    ]


def _slices(fig, view, axes, index, field, colors, limits, label) -> None:
    """Draw the three slices of a field through the node `index`, and its depth profile."""
    ax_map, ax_we, ax_sn, corner = view
    east, north, depth = axes
    i, j, k = index
    half = (east[1] - east[0]) / 2
    cmap, norm = _colormap(colors), Normalize(*limits)

    slices = (
        (ax_map, field[:, :, k], east, north, east[i], north[j]),
        (ax_we, field[:, j, :], east, depth, east[i], depth[k]),
        (ax_sn, field[i, :, :].T, depth, north, depth[k], north[j]),
    )
    for ax, values, x, y, x_slice, y_slice in slices:
        ax.imshow(
            values.T,
            origin="lower",
            extent=(x[0] - half, x[-1] + half, y[0] - half, y[-1] + half),
            cmap=cmap,
            norm=norm,
            aspect="auto",
            interpolation="nearest",
        )
        ax.axvline(x_slice, **REFERENCE_LINE)
        ax.axhline(y_slice, **REFERENCE_LINE)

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
        f"Map at {depth:g} km depth; sections at {north:g} km north and {east:g} km east.\n"
        "Lower right: profile where the dashed lines cross, and range in the model.\n"
        "Triangles: stations. Box: region of the events."
    )
    low, high = events.min(axis=0) / KM, events.max(axis=0) / KM

    def figure(filename, panels):
        fig, views = _three_views(velocity_model, extent, len(panels))
        for view, (title, field, colors, limits, label) in zip(views, panels, strict=True):
            _slices(fig, view, axes, index, field, colors, limits, label)
            _scatter(view, stations / KM, zorder=4, **STATION)
            for ax, (i, j) in zip(view, VIEW_AXES, strict=False):
                size = high[i] - low[i], high[j] - low[j]
                ax.add_patch(Rectangle((low[i], low[j]), *size, fill=False, edgecolor=INK))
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


def _chart(ax, grid: str) -> None:
    """Axes of a chart: open frame and a hairline grid."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid)
    ax.tick_params(length=0)


def _distance_figure(tp, ts, distance, data: str) -> Figure:
    """Travel time against hypocentral distance, and Wadati diagram."""
    fig = Figure(figsize=(10, 4.9), layout="constrained")
    ax_time, ax_wadati = fig.subplots(1, 2)
    known = np.isfinite(tp) & np.isfinite(ts)
    farthest = np.unravel_index(np.where(known, distance, 0.0).argmax(), distance.shape)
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

    slope = (tp * (ts - tp))[known].sum() / (tp * tp)[known].sum()
    longest = tp[known].max()
    ax_wadati.scatter(tp, ts - tp, s=5, color=GREEN, alpha=0.35, linewidths=0)
    ax_wadati.plot([0, longest], [0, slope * longest], **REFERENCE_LINE)
    ax_wadati.annotate(
        f"Line through the origin: slope {slope:.3f}.\n"
        f"Vp/Vs = {1 + slope:.3f} is an average along all\n"
        "ray paths, not the value at the sources.",
        (0.6 * longest, 0.6 * slope * longest),
        (10, -40),
        textcoords="offset points",
    )
    ax_wadati.set(xlabel="P travel time [s]", ylabel="S minus P travel time [s]")
    ax_wadati.set(xlim=(0, None), ylim=(0, None), title="Wadati diagram")
    for ax in (ax_time, ax_wadati):
        _chart(ax, "both")
    _header(fig, "Travel times of P and S waves", f"Arrival time minus origin time, {data}.")
    return fig


def _station_figure(tp, ts, labels: list[str], azimuth, epicentral, data: str) -> Figure:
    """Range of the travel times at each sensor; the sensors are ordered by azimuth."""
    order = np.lexsort((epicentral, azimuth))
    rows = np.arange(len(labels))
    fig = Figure(figsize=(10, 1.5 + 0.22 * len(labels)), layout="constrained")
    ax_distance, *ax_times = fig.subplots(1, 4, sharey=True, width_ratios=[1, 2, 2, 2])
    ax_distance.barh(rows, epicentral[order], height=0.45, color=AXIS)
    ax_distance.set(xlabel="Epicentral distance [km]", ylim=(len(labels) - 0.4, -0.6))
    ax_distance.set_yticks(rows, [labels[k] for k in order])
    statistics = (
        ("P travel time [s]", tp, BLUE),
        ("S travel time [s]", ts, ORANGE),
        ("S / P travel time", ts / tp, GREEN),
    )
    for ax, (label, values, color) in zip(ax_times, statistics, strict=True):
        quantiles = np.nanpercentile(values[:, order], [0, 25, 50, 75, 100], axis=0)
        low, q1, median, q3, high = quantiles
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
        f"Arrival time minus origin time, {data}.\n"
        "Azimuth and distance from the centre of the events. "
        "Dot: median; bar: central half of the events; line: all events.",
    )
    return fig


def _direction_figure(tp, ts, distance, azimuth, epicentral) -> Figure:
    """Mean velocity along the path and S/P ratio at the azimuth and distance of each sensor."""
    quantities = (
        ("Mean P velocity along the path [km/s]", distance / tp / KM, BLUES),
        ("Mean S velocity along the path [km/s]", distance / ts / KM, ORANGES),
        ("S / P travel time", ts / tp, GREENS),
    )
    # The distance labels go into the widest gap between the stations. The
    # outermost one is left out: it would run into the labels of the directions.
    sorted_azimuth = np.sort(azimuth)
    gaps = np.diff(sorted_azimuth, append=sorted_azimuth[0] + 360.0)
    label_azimuth = sorted_azimuth[gaps.argmax()] + gaps.max() / 2
    limit = 1.05 * epicentral.max()

    def distance_label(value, _):
        return f"{value:.0f} km" if value < 0.85 * limit else ""

    fig = Figure(figsize=(11, 4.9), layout="constrained")
    polar = fig.subplots(1, 3, subplot_kw={"projection": "polar"})
    for ax, (label, values, colors) in zip(polar, quantities, strict=True):
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        marks = ax.scatter(
            np.radians(azimuth),
            epicentral,
            c=np.nanmean(values, axis=0),
            cmap=_colormap(colors[2:]),  # light colours would vanish on the white background
            s=48,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )
        ax.set_thetagrids(range(0, 360, 45), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
        ax.set_rlim(0, limit)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_formatter(distance_label)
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
        f"events; mean over {len(tp)} events.\n"
        "Velocity along the path: hypocentral distance divided by travel time.",
    )
    return fig


def shown_times(results: Results) -> tuple[np.ndarray, np.ndarray, str]:
    """P and S travel times that the figures show, and a description of them.

    These are the "observed" times, which include the pick noise, and the
    modelled times where an arrival has no observation.
    """
    picked = np.isfinite(results.observed)
    tp, ts = np.where(picked, results.observed, results.traveltimes)
    noise = [  # root mean square in ms: the noise has no mean
        1e3 * np.sqrt(np.mean(difference[mask] ** 2)) if mask.any() else 0.0
        for difference, mask in zip(results.observed - results.traveltimes, picked, strict=True)
    ]
    data = f"{tp.shape[0]} events at {tp.shape[1]} sensors"
    if max(noise) >= 0.005:
        data += f", with pick noise (standard deviation {noise[0]:.2g} ms for P, "
        data += f"{noise[1]:.2g} ms for S)"
    if not picked.all():
        data += f"; {100 * (1 - picked.mean()):.0f} % of the times are modelled, not observed"
    return tp, ts, data


@matplotlib.rc_context(STYLE)
def plot_traveltimes(results: Results, directory: Path) -> list[Path]:
    """Travel times (arrival time minus origin time) against distance and direction."""
    tp, ts, data = shown_times(results)
    stations = local_positions(results.lat, results.lon, results.stations)
    distance = np.linalg.norm(stations - results.events[:, None], axis=2)
    # Direction of the stations as seen from the centre of the events.
    east, north, _ = (stations - results.events.mean(axis=0)).T
    azimuth = np.degrees(np.arctan2(east, north)) % 360.0
    epicentral = np.hypot(east, north) / KM
    labels = [station.nsl_string().rstrip(".") for station in results.stations]

    figures = {
        "traveltimes_distance.png": _distance_figure(tp, ts, distance, data),
        "traveltimes_stations.png": _station_figure(tp, ts, labels, azimuth, epicentral, data),
        "traveltimes_direction.png": _direction_figure(tp, ts, distance, azimuth, epicentral),
    }
    return [_save(fig, directory / name) for name, fig in figures.items()]
