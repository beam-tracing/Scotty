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
    field lines at the angle theta to the wavefront, without its spreading. E^2 = exp(2iKz - 2 r^2 / W^2)
    summed along a line gives |signal|^2 = exp(-K^2 W^2 tan(theta)^2) times its value
    without the phase. Here g_hat is along K, so sin(theta_m) = -sin(theta). The
    pieces of the plane perpendicular to the ray give theta^2 instead of
    tan(theta)^2"""
    zero = np.zeros(1)
    Psi = np.full(1, 2j / W**2)
    _, _, beam_piece, delta_theta_m = field_line_pieces(
        Psi, zero, Psi, zero, zero, zero, np.sin(theta), zero, zero, K
    )
    exponent = 2 * (np.sin(theta) / delta_theta_m) ** 2
    assert np.allclose(exponent, (K * W * np.tan(theta)) ** 2, rtol=1e-12, atol=0)
    expected = 1 / (np.cos(theta) * np.abs(Psi) * np.sqrt(np.imag(Psi)))
    assert np.allclose(beam_piece, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("seed", range(5))
def test_direct_sum_along_field_lines(seed):
    """Against numerical integration of a random quadratic beam along field lines that
    curve and turn, then over y. The lines are built to second order from a random
    gradient of b_hat, so this checks the closed form and its two gradient terms"""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    r = rng.normal(size=(3, 3))
    # (b, y) are the only directions the sum uses
    Psi = 0.3 * (r + r.T) + 1j * (a @ a.T + np.eye(3))
    theta, K_b = 0.5, rng.normal()
    c, s = np.cos(theta), np.sin(theta)
    b_hat, y_hat = np.array([-c, 0, -s]), np.array([0, 1.0, 0])
    # grad_bhat[i, j] = d b_j / d x_i, with b_hat of unit length
    grad_bhat = rng.normal(size=(3, 3)) @ (np.eye(3) - np.outer(b_hat, b_hat))
    K_perp = rng.normal(size=3)
    K_perp -= (K_perp @ b_hat) * b_hat
    bend = b_hat @ grad_bhat @ K_perp
    shear = y_hat @ grad_bhat @ K_perp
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
    straight = line[..., None] * b_hat + y[..., None] * y_hat
    # The field line through y y_hat: d(position)/d(line) = b_hat at that position
    curved = (line * y)[..., None] * (y_hat @ grad_bhat) + (line**2 / 2)[
        ..., None
    ] * (b_hat @ grad_bhat)
    phase = np.einsum("...i,ij,...j", straight, Psi, straight) + 2 * curved @ K_perp

    def power(k):
        summed = np.trapezoid(np.exp(1j * (2 * k * line + phase)), x, axis=1)
        return np.trapezoid(np.abs(summed) ** 2, x)

    # |int E^2 dl|^2 dy = pi sqrt(pi / 2) / (|M_bb| sqrt(a)) at K_b = 0
    assert np.isclose(
        power(0.0) * c, np.pi * np.sqrt(np.pi / 2) * piece, rtol=1e-8, atol=0
    )
    assert np.isclose(
        power(K_b) / power(0.0), np.exp(-2 * (K_b / tolerance) ** 2), rtol=1e-8, atol=0
    )


LAB = (
    "K_output_cartesian",
    "Psi_3D_output_labframe_cartesian",
    "b_hat_cartesian",
    "g_hat_cartesian",
    "grad_bhat_cartesian",
)


@pytest.fixture(scope="module", params=[1, -1], ids=["O", "X"])
def steered_run(request, tmp_path_factory):
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(mode_flag=request.param, figure_flag=False)
    kwargs["output_path"] = tmp_path_factory.mktemp("field_line_pieces")
    kwargs["toroidal_launch_angle_Torbeam"] = 5.0
    return beam_me_up(**kwargs)


def find(dt, name):
    """The variable ``name``, whichever output group holds it"""
    for node in dt.subtree:
        if name in node.data_vars:
            return node[name].values
    raise KeyError(name)


def test_outputs_against_the_lab_frame(steered_run):
    """The outputs against the same formula evaluated from the 3D Psi and the vectors in the
    lab frame, without the beam-frame components of Psi or theta"""
    dt = steered_run
    dbs = dt["diagnostics/dbs"]
    K, Psi, b, g, D = (find(dt, n) for n in LAB)
    y = np.cross(b, g)
    y /= np.linalg.norm(y, axis=1)[:, None]
    x = np.cross(y, g)
    x /= np.linalg.norm(x, axis=1)[:, None]
    bend = np.einsum("nij,nj->ni", D, K)

    def along(u, v):
        return np.einsum("ni,nij,nj->n", u, Psi, v)

    M_bb = along(b, b) + np.sum(b * bend, axis=1)
    M_by = along(b, y) + np.sum(y * bend, axis=1)
    width = np.imag(along(y, y) - M_by**2 / M_bb)
    det = along(x, x).imag * along(y, y).imag - along(x, y).imag ** 2
    cos_theta = np.linalg.norm(np.cross(g, b), axis=1) / np.linalg.norm(g, axis=1)
    beam = det * cos_theta / (np.abs(M_bb) * np.sqrt(2 * width))
    beam = beam * float(find(dt, "beam_waist"))
    K_b = np.sum(K * b, axis=1)
    # 2 (K.b)^2 [Im(1/M_bb) + Im(M_by/M_bb)^2 / width]
    exponent = 2 * K_b**2 * (np.imag(1 / M_bb) + np.imag(M_by / M_bb) ** 2 / width)
    # y_hat's sign is a convention, so M_by is compared up to it
    sign = np.sign(np.sum(y * find(dt, "y_hat_cartesian"), axis=1))
    np.testing.assert_allclose(dbs["M_bb"].values, M_bb, rtol=1e-6)
    scale = np.abs(M_bb).max()
    np.testing.assert_allclose(dbs["M_by"].values, sign * M_by, atol=1e-8 * scale)
    np.testing.assert_allclose(dbs["filterfun_b_bhat"].values, beam, rtol=1e-6)
    np.testing.assert_allclose(
        dbs["filterfun_m_bhat"].values, np.exp(exponent), rtol=1e-6
    )


def test_product_and_integral(steered_run):
    """filterfun_all_bhat is the product of its four pieces, and its integral is over
    the path in the plasma. All of this run's path is in the plasma"""
    dbs = steered_run["diagnostics/dbs"]
    names = ("filterfun_p", "filterfun_r", "filterfun_b_bhat", "filterfun_m_bhat")
    product = np.prod([find(steered_run, n) for n in names], axis=0)
    inside = dbs["in_plasma"].values
    expected = np.where(inside, product, 0.0)
    np.testing.assert_allclose(dbs["filterfun_all_bhat"].values, expected, rtol=1e-12)
    length = find(steered_run, "beam_path_length")
    integral = np.trapezoid(expected, length)
    np.testing.assert_allclose(dbs["int_filterfun_all_bhat_dl"], integral, rtol=1e-3)


def test_tolerance_varies_little_near_the_cutoff(steered_run):
    """With straight field lines in a flat cut-off surface, K along b_hat is constant
    for each plane wave in the beam, so its spread is too, and K times the tolerance is
    constant. Here it is only nearly so: 10% within 3 cm is an empirical bound"""
    dbs = steered_run["diagnostics/dbs"]
    near = np.abs(dbs["beam_path_length_wrt_cutoff"].values) < 0.03
    K_magnitude = np.linalg.norm(find(steered_run, LAB[0]), axis=1)[near]
    tolerance = K_magnitude * dbs["delta_theta_m_bhat"].values[near]
    assert np.ptp(tolerance) / np.mean(tolerance) < 0.1
