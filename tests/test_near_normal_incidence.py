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


def find_values(dt, name):
    """The variable of that name, whichever group of the output it is in"""
    (found,) = [g.ds[name].values for g in dt.subtree if name in g.ds.variables]
    return found


def beam(angle=2.0, KW=3.0, wr=0.3, ff=1.0, width_ratio=5.0):
    return CutoffBeam(np.sin(np.radians(angle)), KW, wr, ff, width_ratio)


@pytest.mark.parametrize(
    ("KW", "wr", "ff", "t_edge", "expected"),
    [
        # From a separate calculation, checked against the exact field in the
        # slab, with its integral along the whole of a long slab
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


@pytest.mark.parametrize(
    "outside", [dict(wr=0.39), dict(wr=0.08), dict(KW=0.99), dict(ff=4.1)]
)
def test_no_estimate_outside_the_tested_range(outside):
    b = beam(**outside)
    assert find_power_ratio(b) is None
    warn, text = near_normal_incidence_message(b, None)
    assert warn  # K / K_0 is below 0.05
    assert "No estimate" in text


@pytest.mark.parametrize("ratio", [None, 1.1, 1.8])
@pytest.mark.parametrize(("K_over_K0", "expected"), [(0.0499, True), (0.05, False)])
def test_when_it_warns(K_over_K0, ratio, expected):
    b = beam()._replace(K_over_K0=K_over_K0)
    warn, text = near_normal_incidence_message(b, ratio)
    assert warn is expected
    assert ("may be wrong" in text) is expected
    assert f"K / K_0 = {K_over_K0:.4f}" in text


def test_a_beam_not_much_wider_along_B_is_mentioned():
    assert "31 %" in near_normal_incidence_message(beam(width_ratio=2.0), 1.2)[1]
    assert "31 %" not in near_normal_incidence_message(beam(width_ratio=4.0), 1.2)[1]


def test_an_extrapolated_estimate_is_called_one():
    tested = beam()._replace(K_over_K0=0.3)
    for other, outside in [
        (tested, False),
        (tested._replace(K_over_K0=0.025), True),
        (tested._replace(K_over_K0=0.6), True),
        (tested._replace(K_times_width=16.0), True),
    ]:
        text = near_normal_incidence_message(other, 1.2)[1]
        assert ("it is an extrapolation" in text) is outside
        assert "with nothing below 0.4 K" in text


def test_describe_cutoff():
    """Widths 4 mm across B and 20 mm along it, tilted: M_S is what is left
    after the Gaussian is summed along B (x)"""
    K, K0, curvature = 200.0, 1200.0, 25.0
    M_xx, M_xy, M_yy = 2j / 0.02**2 + 900, 3000 - 2000j, 2j / 0.004**2 + 4e4
    b = describe_cutoff(K, K0, curvature, M_xx, M_xy, M_yy)
    # Sum exp(i r.M.r / 2) along x numerically, at two y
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
    assert b.K_over_K0 == pytest.approx(K / K0)


@pytest.mark.parametrize(("poloidal", "near"), [(6.0, False), (-0.5, True)])
def test_runs_say_it(tmp_path, caplog, poloidal, near):
    """DBS_synthetic has K / K_0 of about 0.4 at its cut-off as shipped, and about
    0.025 when launched at -0.5 deg"""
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
    said = [r for r in caplog.records if "K / K_0 = " in r.getMessage()]
    assert len(said) == 1
    i = int(dt["beam"]["cutoff_index"])
    K = dt["solver"]["K_output_magnitude"].values
    K_over_K0 = K[i] / (2 * np.pi * 55e9 / 299792458.0)
    assert bool(K_over_K0 < 0.05) == near
    text = said[0].getMessage()
    assert f"K / K_0 = {K_over_K0:.4f} at the cut-off" in text
    # The other numbers, from the output
    M = [find_values(dt, name)[i] for name in ("M_xx", "M_xy", "M_yy")]
    M_S = M[2] - M[1] ** 2 / M[0]
    W = np.sqrt(2 / M_S.imag)
    curvature = find_values(dt, "ray_curvature_kappa_magnitude")[i]
    assert f"K W = {K[i] * W:.3g}," in text
    assert f"W / R_ray = {W * curvature:.2f} and" in text
    assert f"wavefront factor of {abs(M_S) / M_S.imag:.2f} (" in text
    assert said[0].levelname == ("WARNING" if near else "INFO")
    # The ray curves too sharply near normal incidence for an estimate
    assert ("No estimate" in text) == near


@pytest.mark.parametrize(
    "changes",
    [
        dict(poloidal_launch_angle_Torbeam=-0.5, ray_tracing_flag=True),
        dict(B_T_axis=1.2),  # stopped at the second harmonic, before its cut-off
    ],
)
def test_runs_that_say_nothing(tmp_path, caplog, changes):
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(
        len_tau=202, output_path=tmp_path, write_output=False, console_log_level="INFO"
    )
    kwargs.update(changes)
    with caplog.at_level(logging.INFO, logger="scotty"):
        beam_me_up(**kwargs)
    assert not [r for r in caplog.records if "K / K_0 = " in r.getMessage()]
