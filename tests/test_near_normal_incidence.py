"""The warning that the backscattered power may be wrong near normal incidence
(`scotty.diagnostics.near_normal`, 4.1.0)"""

import logging

import numpy as np
import pytest

from scotty.beam_me_up import beam_me_up
from scotty.diagnostics.near_normal import (
    CutoffBeam,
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
        # slab's formula against the exact (Airy) field in the slab
        (1.5, 0.3, 1.0, 2.4, 1.459192539647429),
        (3.0, 0.3, 1.0, 8.0, 1.2884971337060003),
        (3.0, 0.3, 3.0, 2.4, 1.7890532645476194),
        (4.1, 0.35, 2.0, 8.0, 1.4990269711513327),
        (6.0, 0.1, 1.5, 2.4, 1.0466114657634862),
    ],
)
def test_ratio_is_that_of_the_slab(KW, wr, ff, t_edge, expected):
    angle = np.degrees(np.arctan(1 / t_edge))
    assert find_power_ratio(beam(angle, KW, wr, ff)) == pytest.approx(
        expected, rel=1e-9
    )


@pytest.mark.parametrize("outside", [dict(wr=0.39), dict(KW=0.99), dict(ff=4.1)])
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
