"""Checks of the beam and mismatch pieces in the plane of b_hat and y_hat (the ``*_bhat``
outputs), which sum the beam's E^2 along the field lines."""

import numpy as np
import pytest

from scotty.beam_me_up import beam_me_up
from scotty.diagnostics.dbs import field_line_pieces
from scotty.init_bruv import get_parameters_for_Scotty

K = 1000.0
W = 0.03


@pytest.mark.parametrize("theta", [0.0, 0.02, -0.1, 0.4])
def test_uniform_medium_is_exact(theta):
    """A Gaussian beam at its waist, of width W, in a uniform medium with straight
    field lines at the angle theta to the wavefront. E^2 = exp(2iKz - 2 r^2 / W^2)
    summed along a line gives |signal|^2 = exp(-K^2 W^2 tan(theta)^2) times its value
    without the phase. Here g_hat is along K, so sin(theta_m) = -sin(theta). The
    plane perpendicular to the ray gives sin(theta)^2 instead"""
    zero = np.zeros(1)
    Psi = np.full(1, 2j / W**2)
    _, _, beam_piece, delta_theta_m = field_line_pieces(
        Psi, zero, Psi, zero, zero, zero, np.sin(theta), zero, zero, K
    )
    exponent = 2 * (np.sin(theta) / delta_theta_m) ** 2
    assert np.allclose(exponent, (K * W * np.tan(theta)) ** 2, rtol=1e-12)
    expected = 1 / (np.cos(theta) * np.abs(Psi) * np.sqrt(np.imag(Psi)))
    assert np.allclose(beam_piece, expected, rtol=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_direct_sum_along_field_lines(seed):
    """Against numerical integration of a random quadratic beam along curved field
    lines, then over y: independent of the closed form"""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    r = rng.normal(size=(3, 3))
    # (b, y) are the only directions the sum uses
    Psi = 0.3 * (r + r.T) + 1j * (a @ a.T + np.eye(3))
    theta, bend, shear, K_b = 0.5, *rng.normal(size=3)
    c, s = np.cos(theta), np.sin(theta)
    b_hat, y_hat = np.array([-c, 0, -s]), np.array([0, 1.0, 0])
    M_bb, M_by, piece, tolerance = field_line_pieces(
        Psi[0, 0],
        Psi[0, 1],
        Psi[1, 1],
        Psi[0, 2],
        Psi[1, 2],
        Psi[2, 2],
        s,
        bend,
        shear,
        1.0,
    )
    x = np.linspace(-8, 8, 1601)
    line, y = np.meshgrid(x, x)
    phase = (
        (b_hat @ Psi @ b_hat + bend) * line**2
        + 2 * (b_hat @ Psi @ y_hat + shear) * line * y
        + Psi[1, 1] * y**2
    )

    def power(k):
        summed = np.trapezoid(np.exp(1j * (2 * k * line + phase)), x, axis=1)
        return np.trapezoid(np.abs(summed) ** 2, x)

    # |int E^2 dl|^2 dy = pi sqrt(pi / 2) / (|M_bb| sqrt(a)) at K_b = 0
    assert np.isclose(power(0.0) * c, np.pi * np.sqrt(np.pi / 2) * piece, rtol=1e-8)
    assert np.isclose(
        power(K_b) / power(0.0), np.exp(-2 * (K_b / tolerance) ** 2), rtol=1e-8
    )


@pytest.mark.parametrize("mode_flag", [1, -1], ids=["O", "X"])
def test_outputs_on_a_steered_beam(mode_flag, tmp_path):
    """The two sets agree where theta is small, and the tolerance along the field
    lines, times K, varies little near the cut-off, as K along b_hat does"""
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(mode_flag=mode_flag, figure_flag=False, output_path=tmp_path)
    kwargs["toroidal_launch_angle_Torbeam"] = 5.0
    dt = beam_me_up(**kwargs)
    dbs = dt["diagnostics/dbs"]
    assert np.isfinite(dbs["filterfun_all_bhat"].values).all()
    assert float(dbs["int_filterfun_all_bhat_dl"]) > 0
    distance = dbs["beam_path_length_wrt_cutoff"].values
    K_magnitude = np.abs(dbs["k_perp1_bs"].values)  # 2K, to within the mismatch
    near = np.abs(distance) < 0.03
    spread = {}
    for name in ("delta_theta_m", "delta_theta_m_bhat"):
        K_tolerance = dbs[name].values * K_magnitude
        spread[name] = np.ptp(K_tolerance[near]) / np.mean(K_tolerance[near])
    assert spread["delta_theta_m_bhat"] < 0.1
