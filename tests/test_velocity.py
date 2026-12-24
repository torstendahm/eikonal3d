"""Velocity model files and the model builder."""

import numpy as np
import pytest

from eikonal3d.config import GaussianAnomaly, ModelBuilderConfig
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
    with pytest.raises(ValueError, match="rotated"):
        VelocityModel.load(tmp_path / "model")
    header.write_text(text.replace("0.250000 VELOCITY", "0.500000 VELOCITY"))
    with pytest.raises(ValueError, match="spacing"):
        VelocityModel.load(tmp_path / "model")
    header.write_text(text.replace("5 7 9", "5 7 8"))
    with pytest.raises(ValueError, match="buffer"):
        VelocityModel.load(tmp_path / "model")


def test_local_coordinates_and_bounds():
    model = small_model()
    east, north, depth = model.local(50.2, 12.4, 300.0)[0]
    assert (east, north, depth) == pytest.approx((0.0, 0.0, 300.0), abs=1e-6)
    east, north, _ = model.local(50.21, 12.4, 0.0)[0]
    assert east == pytest.approx(0.0, abs=1.0)
    assert north == pytest.approx(1112.0, abs=2.0)

    # The model spans -1000 to 0 m east, -1500 to 0 m north and -500 to 1500 m depth.
    points = np.array([[-1000.0, 0.0, -500.0], [-1010.0, -900.0, 100.0], [-400.0, -900.0, 1510.0]])
    assert model.inside(points).tolist() == [True, False, False]
    # With an even number of nodes the solver does not use the last plane.
    even = VelocityModel(50.2, 12.4, model.origin, 250.0, model.vp[:4], model.vs[:4])
    points = np.array([[-500.0, -900.0, 100.0], [-400.0, -900.0, 100.0]])
    assert even.inside(points).tolist() == [True, False]


def test_resampling_keeps_the_values_at_common_nodes():
    model = small_model()
    fine = model.resampled(125.0)
    assert fine.vp.shape == (9, 13, 17)
    assert fine.vp[::2, ::2, ::2] == pytest.approx(model.vp)
    assert fine.vp[1, 0, 0] == pytest.approx((model.vp[0, 0, 0] + model.vp[1, 0, 0]) / 2)
    assert fine.axes[2][-1] == model.axes[2][-1]


def test_builder(tmp_path):
    background = tmp_path / "background.nd"
    background.write_text("0.0 4.0 2.0 2.6\n1.0 5.0 2.5 2.6\n1.0 6.0 3.0 2.7\n10.0 6.0 3.0 2.7\n")
    config = ModelBuilderConfig(
        origin_lat=50.2,
        origin_lon=12.4,
        east_range=(-2000.0, 2000.0),
        north_range=(-2000.0, 2100.0),
        depth_range=(-1000.0, 3000.0),
        spacing=250.0,
        background_path=str(background),
        background_elevation=500.0,
        anomalies=[
            GaussianAnomaly(
                center=(0.0, 0.0, 2000.0),
                sigma=(500.0, 500.0, 500.0),
                dvp_percent=-10.0,
                dvs_percent=5.0,
            )
        ],
    )
    model = build_model(config)
    # Odd node counts: the northern edge is rounded from 2100 to 2000 m.
    assert model.vp.shape == (17, 17, 17)
    east, north, depth = model.axes
    assert (north[0], north[-1]) == (-2000.0, 2000.0)
    corner = dict(zip(depth, model.vp[0, 0], strict=True))
    # Depth 0 of the background model is 500 m above sea level.
    assert corner[-1000.0] == pytest.approx(4000.0)  # above the model: first value
    assert corner[-500.0] == pytest.approx(4000.0, rel=1e-3)
    assert corner[0.0] == pytest.approx(4500.0, rel=1e-3)  # gradient layer
    assert corner[750.0] == pytest.approx(6000.0, rel=1e-3)  # below the discontinuity at 1 km
    assert model.vp[8, 8, 12] == pytest.approx(0.9 * 6000.0)
    assert model.vs[8, 8, 12] == pytest.approx(1.05 * 3000.0)
