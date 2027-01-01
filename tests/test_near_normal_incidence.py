"""The warning that the backscattered power may be wrong near normal incidence
(`scotty.diagnostics.near_normal`, 4.1.0)"""

import logging

import numpy as np
import pytest

from scotty.beam_me_up import beam_me_up
from scotty.diagnostics.near_normal import (
    CutoffBeam,
    _slab_power_ratio,
    describe_cutoff,
    find_power_ratio,
    near_normal_incidence_message,
)
from scotty.init_bruv import get_parameters_for_Scotty


def beam(angle=8.0, KW=3.0, wr=0.3, ff=1.0, width_ratio=5.0):
    return CutoffBeam(angle, KW, wr, ff, width_ratio)


@pytest.mark.parametrize(
    ("KW", "wr", "ff", "t_edge", "expected"),
    [
        # From the script the full-wave comparison used, which checks the
        # slab's formula against the exact (Airy) field in the slab, with its
        # integral along the whole of a long slab
        (1.5, 0.3, 1.0, 40.0, 1.488436),
        (3.0, 0.3, 1.0, 40.0, 1.288684),
        (3.0, 0.3, 3.0, 40.0, 1.809504),
        (4.1, 0.35, 2.0, 40.0, 1.499262),
        (6.0, 0.1, 1.5, 40.0, 1.067710),
    ],
)
def test_ratio_is_that_of_the_slab(KW, wr, ff, t_edge, expected):
    angle = np.degrees(np.arctan(1 / t_edge))
    assert find_power_ratio(beam(angle, KW, wr, ff)) == pytest.approx(
        expected, rel=1e-3
    )


@pytest.mark.parametrize("angle", [5.0, 15.0, 30.0, 50.0, 70.0])
def test_a_wide_beam_on_a_gently_curved_ray_has_no_error(angle):
    """There the two powers must agree, whatever the angle"""
    assert _slab_power_ratio(beam(angle, 20.0, 0.02)) == pytest.approx(1, abs=0.01)


def test_the_ratio_depends_little_on_the_angle():
    """The angle only sets where the slab ends"""
    ratios = [_slab_power_ratio(beam(angle)) for angle in (5.0, 15.0, 30.0, 40.0)]
    assert np.ptp(ratios) < 0.03


def test_a_straight_ray_gets_no_estimate():
    assert find_power_ratio(beam(80.0, 50.0, 0.0)) is None


def test_the_reason_given_is_the_one_that_applies():
    near = near_normal_incidence_message(beam(8.0), 1.1)[1]
    ratio = near_normal_incidence_message(beam(23.0), 1.8)[1]
    both = near_normal_incidence_message(beam(8.0), 1.8)[1]
    assert "near normal incidence, where" in near and "leaves out part" not in near
    assert "near normal incidence, where" not in ratio and "leaves out part" in ratio
    assert "near normal incidence, where" in both and "leaves out part" in both


@pytest.mark.parametrize("outside", [dict(wr=0.39), dict(wr=0.08), dict(KW=0.99), dict(ff=4.1)])
def test_no_estimate_outside_the_tested_range(outside):
    b = beam(**outside)
    assert find_power_ratio(b) is None
    warn, text = near_normal_incidence_message(b, None)
    assert warn  # the angle is below 10 degrees
    assert "No estimate" in text


@pytest.mark.parametrize(
    ("angle", "ratio", "expected"),
    [(9.9, 1.1, True), (10.1, 1.1, False), (15.0, 1.31, True), (15.0, None, False)],
)
def test_when_it_warns(angle, ratio, expected):
    warn, text = near_normal_incidence_message(beam(angle), ratio)
    assert warn is expected
    assert f"{angle:.1f} deg from normal incidence" in text


def test_a_beam_not_much_wider_along_B_is_mentioned():
    assert "31 %" in near_normal_incidence_message(beam(width_ratio=2.0), 1.2)[1]
    assert "31 %" not in near_normal_incidence_message(beam(width_ratio=4.0), 1.2)[1]


def test_describe_cutoff():
    """Widths 4 mm across B and 20 mm along it, tilted: M_S is what is left
    after the Gaussian is summed along B (x)"""
    K, K0, curvature = 200.0, 1200.0, 25.0
    M_xx, M_xy, M_yy = 2j / 0.02**2 + 900, 3000 - 2000j, 2j / 0.004**2 + 4e4
    b = describe_cutoff(K, K0, curvature, M_xx, M_xy, M_yy)
    # Sum exp(i r.M.r / 2) along x numerically, at three y
    x = np.linspace(-0.3, 0.3, 60001)
    y = np.array([0.0, 1e-3])
    field = [
        np.sum(np.exp(0.5j * (M_xx * x**2 + 2 * M_xy * x * v + M_yy * v**2))) for v in y
    ]
    M_S = 2 * np.log(field[1] / field[0]) / (1j * y[1] ** 2)
    W = np.sqrt(2 / M_S.imag)
    assert b.K_times_width == pytest.approx(K * W, rel=1e-6)
    assert b.width_over_ray_radius == pytest.approx(W * curvature, rel=1e-6)
    assert b.wavefront_factor == pytest.approx(
        abs(M_S) / M_S.imag, rel=1e-6
    )  # |a| / Re a of the Gaussian exp(-a y^2 / 2)
    assert b.angle_deg == pytest.approx(np.degrees(np.arcsin(K / K0)))


@pytest.mark.parametrize(("poloidal", "near"), [(6.0, False), (1.0, True)])
def test_runs_say_it(tmp_path, caplog, poloidal, near):
    """DBS_synthetic is about 23 deg from normal incidence at its cut-off as
    shipped, and about 7.5 deg when launched at 1 deg"""
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(
        poloidal_launch_angle_Torbeam=poloidal,
        len_tau=1002,
        output_path=tmp_path,
        write_output=False,
        console_log_level="INFO",
    )
    with caplog.at_level(logging.INFO, logger="scotty"):
        dt = beam_me_up(**kwargs)
    said = [r for r in caplog.records if "deg from normal incidence" in r.getMessage()]
    assert len(said) == 1
    i = int(dt["beam"]["cutoff_index"])
    K = dt["solver"]["K_output_magnitude"].values
    angle = np.degrees(np.arcsin(K[i] / (2 * np.pi * 55e9 / 299792458.0)))
    assert bool(angle < 10) == near
    assert f"is {angle:.1f} deg from normal incidence" in said[0].getMessage()
    if near:
        assert said[0].levelname == "WARNING"
