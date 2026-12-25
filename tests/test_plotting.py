"""Tests of what the figures show; how they look is judged by eye."""

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from pyrocko import model

from eikonal3d.arrivals import Results
from eikonal3d.plotting import STYLE, _label_stations, plot_traveltimes, shown_times


def results(observed):
    stations = [
        model.Station("XX", f"S{k}", "", lat=50.0 + 0.05 * k, lon=12.0, elevation=500.0, depth=0.0)
        for k in range(3)
    ]
    events = np.array([[0.0, 0.0, 9000.0], [500.0, -500.0, 8000.0]])
    traveltimes = np.array([[[2.0, 3.0, 4.0], [2.1, 3.1, 4.1]], [[3.4, 5.1, 6.8], [3.6, 5.3, 7.0]]])
    return Results(50.0, 12.0, events, stations, traveltimes, observed(traveltimes))


def test_figures_show_the_observed_times():
    noisy = results(lambda times: times + [[[0.01, -0.01, 0.01]], [[0.03, -0.03, 0.03]]])
    tp, ts, data = shown_times(noisy)
    np.testing.assert_allclose(tp - noisy.traveltimes[0], [[0.01, -0.01, 0.01]] * 2)
    np.testing.assert_allclose(ts - noisy.traveltimes[1], [[0.03, -0.03, 0.03]] * 2)
    assert "2 events at 3 sensors, with pick noise" in data
    assert "10 ms for P, 30 ms for S" in data

    tp, ts, data = shown_times(results(lambda times: times))
    assert data == "2 events at 3 sensors"


def test_times_without_observation(tmp_path):
    def some_missing(times):
        observed = times + 0.02
        observed[:, 0, :2] = np.nan
        return observed

    gaps = results(some_missing)
    tp, ts, data = shown_times(gaps)
    np.testing.assert_allclose(tp[0], [2.0, 3.0, 4.02])
    assert "20 ms for P, 20 ms for S" in data  # of the picks there are, not of all times
    assert "33 % of the times are modelled, not observed" in data

    # An arrival that is missing altogether leaves a gap, not an empty figure.
    gaps.traveltimes[:, 1, 2] = np.nan
    gaps.observed[:, 1, 2] = np.nan
    assert len(plot_traveltimes(gaps, tmp_path)) == 3


@matplotlib.rc_context(STYLE)
def test_station_labels_do_not_collide():
    random = np.random.default_rng(1)
    positions = random.uniform(-20e3, 20e3, (40, 2))
    # Two stations at nearly the same place, a dense group, where the station
    # in the middle has no free side, and a station just outside of the axes.
    group = np.array([[east, north] for east in (-1e3, 0.0, 1e3) for north in (-1e3, 0.0, 1e3)])
    twins = [[-15e3, 21e3], [-14.9e3, 21e3]]
    positions = np.vstack([positions, twins, group + [12e3, -15e3], [[22.2e3, 21e3]]])
    names = [f"XX.STA{k:02d}" for k in range(len(positions))]

    fig = Figure(figsize=(7, 7), dpi=100)
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    ax.set(xlim=(-22e3, 22e3), ylim=(-22e3, 22e3))
    _label_stations(ax, names, positions)

    renderer = FigureCanvasAgg(fig).get_renderer()
    labels = [child for child in ax.get_children() if isinstance(child, Annotation)]
    boxes = {label.get_text(): label.get_window_extent(renderer) for label in labels}
    assert 25 < len(boxes) < len(names)
    assert names[-1] not in boxes
    assert names[-6] not in boxes
    assert names[40] in boxes and names[41] in boxes

    frame = ax.get_window_extent(renderer)
    anchors = dict(zip(names, ax.transData.transform(positions), strict=True))
    for name, box in boxes.items():
        assert frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
        assert not any(box.overlaps(other) for key, other in boxes.items() if key != name)
        # The label is closest to its own station.
        centre = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2])
        extent = np.array([box.width, box.height]) / 2
        distance = {
            key: np.linalg.norm(np.maximum(np.abs(anchor - centre) - extent, 0.0))
            for key, anchor in anchors.items()
        }
        assert distance[name] < min(distance.values()) + 1.5
