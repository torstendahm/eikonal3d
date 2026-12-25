"""Velocity model files and the model builder."""

import numpy as np
import pytest
from pyrocko import model as pyrocko_model

from eikonal3d.config import EllipsoidAnomaly, GaussianAnomaly, InputError, ModelBuilderConfig
from eikonal3d.solver import Solver
from eikonal3d.velocity import VelocityModel, build_model


def small_model():
    rng = np.random.default_rng(0)
    vp = 5000.0 + 500.0 * rng.random((5, 7, 9))
    return VelocityModel(50.2, 12.4, np.array([-1000.0, -1500.0, -500.0]), 250.0, vp, vp / 1.7)


def test_nonlinloc_files_round_trip(tmp_path):
    model = small_model()
    model.save(tmp_path / "sub" / "model")
    header = (tmp_path / "sub" / "model.P.mod.hdr").read_text().splitlines()
    assert header[0].split() == "5 7 9 -1.000000 -1.500000 -0.500000".split() + ["0.250000"] * 3 + [
        "VELOCITY",
        "FLOAT",
    ]
    assert header[1].split()[:2] == ["TRANSFORM", "SIMPLE"]
    assert (tmp_path / "sub" / "model.S.mod.buf").stat().st_size == 5 * 7 * 9 * 4

    loaded = VelocityModel.load(tmp_path / "sub" / "model")
    assert (loaded.lat, loaded.lon, loaded.spacing) == (50.2, 12.4, 250.0)
    assert loaded.origin == pytest.approx(model.origin)
    assert loaded.vp == pytest.approx(model.vp, rel=1e-6)
    assert loaded.vs == pytest.approx(model.vs, rel=1e-6)


def test_reads_slowness_times_length_grids(tmp_path):
    """SLOW_LEN is the grid type that NonLinLoc's Vel2Grid writes."""
    model = small_model()
    model.save(tmp_path / "model")
    for phase, velocity in (("P", model.vp), ("S", model.vs)):
        header = tmp_path / f"model.{phase}.mod.hdr"
        header.write_text(header.read_text().replace("VELOCITY", "SLOW_LEN"))
        (0.25 / (velocity / 1000.0)).astype(np.float32).tofile(tmp_path / f"model.{phase}.mod.buf")
    assert VelocityModel.load(tmp_path / "model").vp == pytest.approx(model.vp, rel=1e-6)


def test_rejects_files_that_cannot_be_used(tmp_path):
    model = small_model()
    model.save(tmp_path / "model")
    header = tmp_path / "model.P.mod.hdr"
    text = header.read_text()
    header.write_text(text.replace("RotCW 0.000000", "RotCW 30.0"))
    with pytest.raises(InputError, match="rotated"):
        VelocityModel.load(tmp_path / "model")
    header.write_text(text.replace("0.250000 VELOCITY", "0.500000 VELOCITY"))
    with pytest.raises(InputError, match="spacing"):
        VelocityModel.load(tmp_path / "model")
    header.write_text(text.replace("5 7 9", "5 7 8"))
    with pytest.raises(InputError, match="buffer"):
        VelocityModel.load(tmp_path / "model")
    header.write_text(text)
    np.zeros(5 * 7 * 9, dtype=np.float32).tofile(tmp_path / "model.P.mod.buf")
    with pytest.raises(InputError, match="positive"):
        VelocityModel.load(tmp_path / "model")


def test_positions_and_bounds():
    model = small_model()
    station = pyrocko_model.Station(lat=50.2, lon=12.4, elevation=450.0, depth=100.0)
    event = pyrocko_model.Event(lat=50.21, lon=12.4, depth=300.0)
    positions = model.positions([station, event])
    # A sensor is `depth` below the surface; positions are relative to sea level.
    assert positions[0] == pytest.approx((0.0, 0.0, -350.0), abs=1e-6)
    assert positions[1] == pytest.approx((0.0, 1112.0, 300.0), abs=2.0)
    assert model.positions([]).shape == (0, 3)

    # The model spans -1000 to 0 m east, -1500 to 0 m north and -500 to 1500 m depth.
    points = np.array([[-1000.0, 0.0, -500.0], [-1010.0, -900.0, 100.0], [-400.0, -900.0, 1510.0]])
    assert model.inside(points).tolist() == [True, False, False]


def test_contrast_between_neighbouring_nodes():
    vp = np.full((5, 7, 9), 5000.0)
    vp[:, 3:, :] = 6000.0
    model = VelocityModel(50.2, 12.4, np.zeros(3), 250.0, vp, vp / 1.7)
    assert model.contrast() == pytest.approx(0.2)


def test_even_node_counts_lose_their_last_plane():
    model = small_model()
    even = VelocityModel(50.2, 12.4, model.origin, 250.0, model.vp[:4, :, :8], model.vs[:4, :, :8])
    assert even.vp.shape == even.vs.shape == (3, 7, 7)
    assert even.inside(np.array([[-500.0, -900.0, 100.0], [-400.0, -900.0, 100.0]])).tolist() == [
        True,
        False,
    ]


def test_resampling_keeps_the_values_at_common_nodes():
    model = small_model()
    fine = model.resampled(125.0)
    assert fine.vp.shape == (9, 13, 17)
    assert fine.vp[::2, ::2, ::2] == pytest.approx(model.vp)
    assert fine.vp[1, 0, 0] == pytest.approx((model.vp[0, 0, 0] + model.vp[1, 0, 0]) / 2)
    assert fine.axes[2][-1] == model.axes[2][-1]


def test_builder(tmp_path):
    # 4 to 5 km/s in the first kilometre, 6 km/s below; depth 0 is 500 m above sea level.
    (tmp_path / "background.nd").write_text(
        "0.0 4.0 2.0 2.6\n1.0 5.0 2.5 2.6\n1.0 6.0 3.0 2.7\n10.0 6.0 3.0 2.7\n"
    )
    config = ModelBuilderConfig(
        origin_lat=50.2,
        origin_lon=12.4,
        east_range=(-2000.0, 2000.0),
        north_range=(-2000.0, 2100.0),
        depth_range=(-1000.0, 3000.0),
        spacing=250.0,
        background_path="background.nd",
        background_elevation=500.0,
        anomalies=[
            GaussianAnomaly(
                center=(500.0, -750.0, 2000.0),
                sigma=(500.0, 1000.0, 250.0),
                dvp_percent=-10.0,
                dvs_percent=5.0,
            )
        ],
    )
    config.set_basepath(str(tmp_path))
    model = build_model(config)
    # Even number of cells: the northern edge is rounded from 2100 to 2000 m.
    assert model.vp.shape == (17, 17, 17)
    east, north, depth = model.axes
    assert (north[0], north[-1]) == (-2000.0, 2000.0)

    def profile(z):
        return np.where(z < -500.0, 4000.0, np.where(z < 500.0, 4500.0 + z, 6000.0))

    # A node holds the mean slowness around it, weighted like in linear interpolation.
    for k in (0, 2, 3, 6, 7):  # above the surface, at it, in the gradient, around the step
        z = depth[k] + np.linspace(-250.0, 250.0, 5001)
        weights = 250.0 - np.abs(z - depth[k])
        mean = weights.sum() / (weights / profile(z)).sum()
        assert model.vp[0, 0, k] == pytest.approx(mean, rel=1e-3)
    assert 5300.0 < model.vp[0, 0, 6] < 5500.0  # the node on the step from 5 to 6 km/s
    # This keeps the vertical travel time through the model.
    exact = 500.0 / 4000.0 + np.log(5000.0 / 4000.0) + 2500.0 / 6000.0
    assert np.trapezoid(1.0 / model.vp[0, 0], depth) == pytest.approx(exact, abs=1e-4)
    assert model.vp[0, 0] / model.vs[0, 0] == pytest.approx(2.0)

    # The anomaly: full size at its centre, exp(-1/2) of it one sigma away in each direction.
    i, j, k = 10, 5, 12  # 500 m east, -750 m north, 2000 m depth
    assert (east[i], north[j], depth[k]) == (500.0, -750.0, 2000.0)
    assert model.vp[i, j, k] == pytest.approx(0.9 * 6000.0)
    assert model.vs[i, j, k] == pytest.approx(1.05 * 3000.0)
    one_sigma = 6000.0 * (1.0 - 0.1 * np.exp(-0.5))
    assert model.vp[i + 2, j, k] == pytest.approx(one_sigma)
    assert model.vp[i, j + 4, k] == pytest.approx(one_sigma)
    assert model.vp[i, j, k + 1] == pytest.approx(one_sigma)


def test_several_anomalies_multiply_the_background(tmp_path, caplog):
    (tmp_path / "background.nd").write_text("0.0 4.0 2.0 2.6\n3.0 6.0 3.5 2.6\n")
    anomalies = [
        GaussianAnomaly(center=(500.0, 0.0, 500.0), sigma=(800.0, 300.0, 600.0), dvp_percent=-10.0),
        EllipsoidAnomaly(
            center=(-500.0, 500.0, 2000.0), strike=30.0, dip=60.0, length=3000.0, width=2000.0,
            aspect_ratio=5.0, dvp_percent=20.0, dvs_percent=-5.0,
        ),
    ]  # fmt: skip
    # Thickness: between the points with half of the change, along the thinnest direction.
    assert anomalies[0].thickness == pytest.approx(2.3548 * 300.0, rel=1e-4)
    assert anomalies[0].shape(500.0, 0.5 * anomalies[0].thickness, 500.0) == pytest.approx(0.5)

    def build(anomalies):
        config = ModelBuilderConfig(
            origin_lat=50.2, origin_lon=12.4, east_range=(-2000.0, 2000.0),
            north_range=(-2000.0, 2000.0), depth_range=(0.0, 3000.0), spacing=250.0,
            background_path="background.nd", anomalies=anomalies,
        )  # fmt: skip
        config.set_basepath(str(tmp_path))
        return build_model(config)

    background, model = build([]), build(anomalies)
    assert background.vp.min() < 4200.0 and background.vp.max() > 5800.0
    east, north, depth = np.meshgrid(*model.axes, indexing="ij", sparse=True)
    first, second = (anomaly.shape(east, north, depth) for anomaly in anomalies)
    assert model.vp == pytest.approx(background.vp * (1.0 - 0.1 * first) * (1.0 + 0.2 * second))
    assert model.vs == pytest.approx(background.vs * (1.0 - 0.05 * second))
    assert "outside of the model" not in caplog.text

    # An anomaly that has no effect is most likely a mistake.
    far = GaussianAnomaly(center=(9000.0, 0.0, 500.0), sigma=(800.0, 800.0, 600.0), dvp_percent=5.0)
    assert build([far]).vp == pytest.approx(background.vp, rel=1e-6)
    assert "The anomaly centred at 9000, 0, 500 m" in caplog.text


# A dike that strikes north-north-west and dips steeply to the east-north-east.
DIKE = EllipsoidAnomaly(
    center=(1000.0, -500.0, 6000.0),
    strike=340.0,
    dip=80.0,
    length=12000.0,
    width=8000.0,
    aspect_ratio=12.0,
    dvp_percent=-10.0,
    dvs_percent=-20.0,
)
# Its axes, written out: along strike, down dip (towards azimuth 70 degrees) and across.
UP, TO_70_DEGREES = np.array([0.0, 0.0, -1.0]), np.array([0.9397, 0.3420, 0.0])
ALONG = np.array([-0.3420, 0.9397, 0.0])
DOWN_DIP = 0.1736 * TO_70_DEGREES - 0.9848 * UP
ACROSS = 0.9848 * TO_70_DEGREES + 0.1736 * UP


def test_ellipsoid_anomaly_has_the_given_strike_dip_and_size():
    def share(offset):
        return float(DIKE.shape(*(np.array(DIKE.center) + offset)))

    assert DIKE.thickness == 1000.0  # length / aspect ratio
    narrow = EllipsoidAnomaly(center=(0.0, 0.0, 0.0), length=8000.0, width=300.0, aspect_ratio=4.0)
    assert narrow.thickness == 300.0  # the smallest extent
    assert share(np.zeros(3)) == 1.0
    # Half of the change on the surface of the ellipsoid, at the ends of its three axes.
    for extent, axis in ((12000.0, ALONG), (8000.0, DOWN_DIP), (1000.0, ACROSS)):
        for end in (-0.5, 0.5):
            assert share(end * extent * axis) == pytest.approx(0.5, abs=2e-3)
        assert share(extent * axis) == pytest.approx(0.5**4, abs=2e-3)  # a Gaussian
    # It dips to the right of the strike direction: not to the west-south-west.
    assert share(4000.0 * DOWN_DIP * [-1.0, -1.0, 1.0]) < 0.01

    # Vertical, the dip direction does not matter; horizontal, the strike only turns it.
    vertical = EllipsoidAnomaly(center=(0.0, 0.0, 0.0), strike=90.0, length=8000.0, width=4000.0)
    for offset, extent in (([1, 0, 0], 8000.0), ([0, 0, 1], 4000.0), ([0, 1, 0], 800.0)):
        for end in (-0.5, 0.5):
            assert vertical.shape(*(end * extent * np.array(offset))) == pytest.approx(0.5)
    sill = EllipsoidAnomaly(center=(0.0, 0.0, 0.0), dip=0.0, length=8000.0, width=4000.0)
    for offset, extent in (([0, 1, 0], 8000.0), ([1, 0, 0], 4000.0), ([0, 0, 1], 800.0)):
        for end in (-0.5, 0.5):
            assert sill.shape(*(end * extent * np.array(offset))) == pytest.approx(0.5)


@pytest.fixture(scope="module")
def dike_model(tmp_path_factory):
    directory = tmp_path_factory.mktemp("dike")
    (directory / "homogeneous.nd").write_text("0.0 5.0 3.0 2.6\n20.0 5.0 3.0 2.6\n")
    config = ModelBuilderConfig(
        origin_lat=50.2,
        origin_lon=12.4,
        east_range=(-7000.0, 9000.0),
        north_range=(-8000.0, 8000.0),
        depth_range=(0.0, 12000.0),
        spacing=250.0,
        background_path="homogeneous.nd",
        anomalies=[DIKE],
    )
    config.set_basepath(str(directory))
    return build_model(config)


def test_builder_with_ellipsoid_anomaly(dike_model):
    east, north, depth = np.meshgrid(*dike_model.axes, indexing="ij", sparse=True)
    share = DIKE.shape(east, north, depth)
    assert dike_model.vp == pytest.approx(5000.0 * (1.0 - 0.1 * share))
    assert dike_model.vs == pytest.approx(3000.0 * (1.0 - 0.2 * share))
    centre = np.array([DIKE.center])
    assert dike_model.grid("P").linear(centre) == pytest.approx(4500.0)
    assert dike_model.grid("S").linear(centre) == pytest.approx(2400.0)
    # In map view through the centre, the slow zone is long along strike and thin across.
    slow = dike_model.grid("P").linear(centre + 3000.0 * ALONG)
    assert slow == pytest.approx(5000.0 * (1.0 - 0.1 * 0.5**0.25), rel=2e-3)
    assert dike_model.grid("P").linear(centre + 3000.0 * ACROSS) == pytest.approx(5000.0)


@pytest.mark.parametrize(
    ("phase", "velocity", "change"), [("P", 5000.0, -0.1), ("S", 3000.0, -0.2)]
)
def test_waves_that_cross_the_dike_are_late(dike_model, phase, velocity, change):
    centre = np.array(DIKE.center)
    solver = Solver(dike_model.grid(phase))
    # Straight across through the centre, 4 km to each side: the sheet is too
    # wide to go around, and the delay is that of the straight path.
    s = np.linspace(-4000.0, 4000.0, 80001)
    slowness = 1.0 / (velocity * (1.0 + change * 0.5 ** ((2.0 * s / 1000.0) ** 2)))
    straight = np.trapezoid(slowness, s)
    delay = straight - 8000.0 / velocity
    assert delay > 0.02  # 23 ms for P, 83 ms for S
    crossing = solver.traveltimes(centre + 4000.0 * ACROSS, np.array([centre - 4000.0 * ACROSS]))
    assert crossing[0] == pytest.approx(straight, abs=0.04 * delay)

    # Along the dike, 4 km to its side, nothing is late.
    beside = solver.traveltimes(
        centre + 4000.0 * ACROSS - 3000.0 * ALONG,
        np.array([centre + 4000.0 * ACROSS + 3000.0 * ALONG + 2000.0 * DOWN_DIP]),
    )
    assert beside[0] == pytest.approx(np.hypot(6000.0, 2000.0) / velocity, abs=3e-4)

    # Down the middle of the dike, the first wave runs along the edge of the
    # slow zone: it is earlier than the straight one, but later than one that
    # only has to leave the dike.
    s = np.linspace(-3000.0, 3000.0, 60001)
    straight = np.trapezoid(1.0 / (velocity * (1.0 + change * 0.5 ** ((s / 4000.0) ** 2))), s)
    inside = solver.traveltimes(centre - 3000.0 * DOWN_DIP, np.array([centre + 3000.0 * DOWN_DIP]))
    assert 6000.0 / velocity + 0.5 * delay < inside[0] < straight - 0.5 * delay
