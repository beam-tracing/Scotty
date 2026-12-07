r"""The beam-tracing equation for Psi, the vacuum Gaussian beam, and the sign of
the launch curvature.

Each test checks Scotty against an answer worked out independently of it.

1. ``d_beam_parameters_d_tau`` (dPsi/dtau, eq. (27) of Hall-Chen, Parra &
   Hillesheim, PPCF 64, 095002 (2022)) against the linearised ray flow of a
   quadratic Hamiltonian H = 1/2 z^T M z + b^T z, z = (q, K). Neighbouring
   rays obey d(dq)/dtau = C dq + B dK and d(dK)/dtau = -A dq - C^T dK, with
   A = grad grad H, B = gradK gradK H and C_ij = d2H / dK_i dq_j, and the beam's
   Psi maps dq to dK. So Psi(tau) = (Phi_Kq + Phi_KK Psi_0)(Phi_qq + Phi_qK
   Psi_0)^-1 with Phi(tau) = expm(tau [[C, B], [-A, -C^T]]), the exact
   propagator, and dPsi/dtau at tau = 0 is taken from it by a centred
   difference. C is not symmetric, so a missing or misplaced transpose of
   gradK grad H shows (in the off-diagonal entries). Both geometries; in
   cylindrical geometry H does not depend on zeta, as Scotty assumes.
2. ``propagate_beam`` and ``propagate_circular_beam`` against the textbook
   Gaussian beam (Siegman, *Lasers*, 1986, ch. 17; Goldsmith, *Quasioptical
   Systems*, 1998, ch. 2): W(z) = w_0 sqrt(1 + (z/z_R)^2),
   1/R(z) = z / (z^2 + z_R^2), z_R = K_0 w_0^2 / 2, with z measured from the
   waist and z > 0 after it.
3. The sign of ``launch_beam_curvature`` (negative converging): full runs of
   ``circular_case`` against the textbook beam over the vacuum path from the
   antenna to the first saved point, and ``circular_gaussian_Psi_w`` alone.

Scotty's convention for Psi_w (the 2022 paper: the field is A exp(i s), and
Psi = grad grad s) against the textbook beam, whose field (with the same
exp(-i Omega t) time dependence) is exp(i K_0 z + i K_0 r^2 / (2 R) - r^2 / W^2):
the phase s has 1/2 Re(Psi_w) r^2 = K_0 r^2 / (2 R), so Re(Psi_w) = K_0 / R,
and exp(-1/2 Im(Psi_w) r^2) = exp(-r^2 / W^2), so Im(Psi_w) = 2 / W^2. The
wavefronts s = const are z = const - r^2 / (2 R): for R > 0 the centre is
ahead, a diverging beam (after the waist), and R < 0 is converging. This is
the convention of the docstrings of ``scotty/antenna/gaussian.py``. (Goldsmith writes the phase as
exp(-i k z), the complex conjugate; the widths and the sign of R are the same.)
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import constants
from scipy.linalg import expm
from unittest.mock import MagicMock

from scotty.antenna.gaussian import (
    circular_gaussian_Psi_w,
    propagate_beam,
    propagate_circular_beam,
)
from scotty.beam_me_up import beam_me_up
from scotty.beam_solver import (
    d_beam_parameters_d_tau,
    pack_beam_parameters,
    unpack_beam_parameters,
)
from scotty.geometry import MagneticField_Cartesian, MagneticField_Cylindrical
from scotty.hamiltonian import Hamiltonian
from scotty.logger import config_logger

from analytic_cases import circular_case


@pytest.fixture(scope="module", autouse=True)
def trace_level(tmp_path_factory):
    """The solvers use `log.trace`, a custom level registered by
    `config_logger` (as in tests/test_beam_solver_rhs.py)"""
    config_logger("warning", None, tmp_path_factory.mktemp("log"), "")


# ===================================================== item 1: dPsi/dtau

# Coordinates in the order of z = (q0, q1, q2, K0, K1, K2), and the names
# `Hamiltonian.derivatives` gives them in each geometry
NAMES = {
    "cylindrical": ("R", "zeta", "Z", "KR", "Kzeta", "KZ"),
    "cartesian": ("X", "Y", "Z", "KX", "KY", "KZ"),
}

# Spacing of Scotty's finite differences. Its stencils (centred in K, forward
# in q in cylindrical geometry) are second order, so they are exact for a
# quadratic at any spacing; only round-off is left, about
# eps |H| / spacing^2 = 2e-16 * 30 / 1e-4, below 1e-10.
SPACING = 1e-2

Q_POINT = np.array([1.2, 0.3, 2.3])
K_POINT = np.array([0.7, -0.4, 0.5])


def quadratic_coefficients(geometry):
    """M (6x6, symmetric, blocks [[A, C^T], [C, B]]) and b for
    H = 1/2 z^T M z + b^T z. All three blocks are nonzero, and
    C_ij = d2H / dK_i dq_j is not symmetric. In cylindrical geometry H does not
    depend on zeta = q1: row and column 1 of A, column 1 of C and b_1 are 0."""
    A = np.array([[1.3, 0.4, -0.7], [0.4, 0.9, 0.25], [-0.7, 0.25, 2.1]])
    B = np.array([[0.8, -0.3, 0.5], [-0.3, 1.6, 0.2], [0.5, 0.2, 1.1]])
    C = np.array([[0.6, -0.9, 1.4], [0.35, 0.75, -0.5], [-1.2, 0.45, 0.3]])
    b = np.array([0.2, -0.15, 0.4, -0.3, 0.25, 0.1])
    if geometry == "cylindrical":
        A[1, :] = A[:, 1] = 0.0
        C[:, 1] = 0.0
        b[1] = 0.0
    # Still not symmetric: C_02 = 1.4 against C_20 = -1.2, C_12 = -0.5 against
    # C_21 = 0.45 (and C_10 = 0.35 against C_01 = -0.9 in Cartesian geometry)
    M = np.block([[A, C.T], [C, B]])
    return M, b


class QuadraticHamiltonian(Hamiltonian):
    """H = 1/2 z^T M z + b^T z, with a mocked `field` that sets the geometry.
    The pattern (a `Hamiltonian` subclass with a `MagicMock` field and its own
    `spacings`) is copied from `ExponentialHamiltonian` in
    tests/test_beam_solver_rhs.py."""

    def __init__(self, geometry):
        spec = (
            MagneticField_Cartesian
            if geometry == "cartesian"
            else MagneticField_Cylindrical
        )
        self.field = MagicMock(spec=spec)
        self.spacings = {name: SPACING for name in ("q0", "q1", "q2", "K0", "K1", "K2")}
        self.M, self.b = quadratic_coefficients(geometry)

    def __call__(self, q0, q1, q2, K0, K1, K2):
        z = np.broadcast_arrays(q0, q1, q2, K0, K1, K2)
        return sum(
            0.5 * self.M[i, j] * z[i] * z[j] for i in range(6) for j in range(6)
        ) + sum(self.b[i] * z[i] for i in range(6))


def _index_pair(key, names):
    """(i, j) in z of a second-derivative key such as 'd2H_dR_dKZ' or
    'd2H_dKR2'"""
    body = key[len("d2H_d") :]
    if "_d" in body:
        first, second = body.split("_d")
    else:
        first = second = body[:-1]  # 'KR2' -> 'KR'
    return names.index(first), names.index(second)


def psi_from_ray_flow(M, Psi_0, tau):
    """Psi(tau) from the exact propagator of the linearised ray flow of
    H = 1/2 z^T M z + b^T z (b drops out of the linearised flow)"""
    A, C, B = M[:3, :3], M[3:, :3], M[3:, 3:]
    Phi = expm(tau * np.block([[C, B], [-A, -C.T]]))
    Phi_qq, Phi_qK, Phi_Kq, Phi_KK = Phi[:3, :3], Phi[:3, 3:], Phi[3:, :3], Phi[3:, 3:]
    return (Phi_Kq + Phi_KK @ Psi_0) @ np.linalg.inv(Phi_qq + Phi_qK @ Psi_0)


# Fourth-order centred difference of Psi(tau) about tau = 0. Its truncation
# error scales as h^4: measured (outside the test) at 1.4e-8, against entries
# up to 10, with h = 1e-3, so about 2e-11 at h = 2e-4. Its round-off, from
# expm and the inverse, is about eps |Psi| / h = 2e-16 * 3 / 2e-4 = 3e-12.
TAU_STEP = 2e-4

# Complex symmetric Psi_0 with nonzero real and imaginary parts, and nonzero
# off-diagonal entries
PSI_0 = np.array([[0.9, -0.4, 0.3], [-0.4, 1.5, 0.6], [0.3, 0.6, 0.7]]) + 1j * np.array(
    [[2.0, 0.5, -0.3], [0.5, 1.2, 0.2], [-0.3, 0.2, 1.8]]
)


def expected_dPsi_dtau(M):
    h = TAU_STEP
    Psi = {s: psi_from_ray_flow(M, PSI_0, s * h) for s in (-2, -1, 1, 2)}
    return (-Psi[2] + 8 * Psi[1] - 8 * Psi[-1] + Psi[-2]) / (12 * h)


@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_quadratic_stub_second_derivatives_exact(geometry):
    """Scotty's finite-difference second derivatives of the quadratic are the
    entries of M, key by key (read by name, not through `hessians`), to
    round-off. Tolerance 1e-8 absolute: the round-off measured at SPACING is
    1.0e-10 (Cartesian) and 5.6e-11 (cylindrical), and the entries of M are
    of order 1."""
    H = QuadraticHamiltonian(geometry)
    dH = H.derivatives(Q_POINT, K_POINT, second_order=True)
    keys = [key for key in dH if key.startswith("d2H_")]
    assert len(keys) == (15 if geometry == "cylindrical" else 21)
    for key in keys:
        i, j = _index_pair(key, NAMES[geometry])
        assert_allclose(dH[key], H.M[i, j], rtol=0, atol=1e-8, err_msg=key)


def test_expected_dPsi_dtau_is_symmetric_and_C_not():
    """The set-up can see a transpose error: C is not symmetric, the expected
    dPsi/dtau is (it is the derivative of a symmetric Psi), and its
    off-diagonal entries are not small"""
    for geometry in ("cartesian", "cylindrical"):
        M, _ = quadratic_coefficients(geometry)
        C = M[3:, :3]
        assert np.max(np.abs(C - C.T)) > 0.5
        dPsi = expected_dPsi_dtau(M)
        assert_allclose(dPsi, dPsi.T, rtol=0, atol=1e-10)
        off_diagonal = dPsi[~np.eye(3, dtype=bool)]
        assert np.min(np.abs(off_diagonal)) > 0.05 * np.max(np.abs(dPsi))


@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_dPsi_dtau_is_the_linearised_ray_flow(geometry):
    """dPsi/dtau from `d_beam_parameters_d_tau` equals the centred difference
    of the exact Psi(tau) of the linearised ray flow, every entry (the packed
    state keeps the upper triangle, I <= J, which holds every off-diagonal
    pair once; the unpacked matrix is compared in full).

    Tolerance: 1e-8 of the largest entry (9.8 Cartesian, 6.6 cylindrical).
    The errors left are Scotty's finite-difference round-off (about 1e-10)
    and the centred difference (a few 1e-11); measured, the largest entry is
    off by 5.0e-10 (Cartesian) and 2.4e-10 (cylindrical), 5e-11 and 4e-11 of
    the largest entry. A dropped or misplaced transpose of gradK grad H
    changes the result by 0.39 to 0.78 of the largest entry."""
    H = QuadraticHamiltonian(geometry)
    state = pack_beam_parameters(Q_POINT, K_POINT, PSI_0)
    _, _, dPsi_dtau = unpack_beam_parameters(d_beam_parameters_d_tau(0.0, state, H))

    expected = expected_dPsi_dtau(H.M)
    scale = np.max(np.abs(expected))
    assert_allclose(dPsi_dtau, expected, rtol=0, atol=1e-8 * scale)


@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_ray_part_of_quadratic(geometry):
    """With the same stub, dq/dtau = dH/dK = C q + B K + b_K and
    dK/dtau = -dH/dq = -(A q + C^T K + b_q), worked out from M and b. This
    checks the stub's first derivatives (the ray part itself is tested in
    tests/test_beam_solver_rhs.py). Tolerance as for the second derivatives
    (first derivatives have less round-off)."""
    H = QuadraticHamiltonian(geometry)
    state = pack_beam_parameters(Q_POINT, K_POINT, PSI_0)
    dq_dtau, dK_dtau, _ = unpack_beam_parameters(d_beam_parameters_d_tau(0.0, state, H))
    z = np.concatenate([Q_POINT, K_POINT])
    grad_z_H = H.M @ z + H.b
    if geometry == "cylindrical":
        grad_z_H[1] = 0.0  # Scotty fills dH/dzeta with 0; so does M here
    assert_allclose(dq_dtau, grad_z_H[3:], rtol=0, atol=1e-8)
    assert_allclose(dK_dtau, -grad_z_H[:3], rtol=0, atol=1e-8)


# ========================================== item 2: the vacuum Gaussian beam

FREQ_GHZ = 55.0
K0 = 2 * np.pi * FREQ_GHZ * 1e9 / constants.c  # vacuum wavenumber, m^-1


def rayleigh_length(w0):
    """z_R = K_0 w_0^2 / 2"""
    return 0.5 * K0 * w0**2


def textbook_width(w0, z):
    """W(z) = w_0 sqrt(1 + (z / z_R)^2)"""
    return w0 * np.sqrt(1 + (z / rayleigh_length(w0)) ** 2)


def textbook_curvature(w0, z):
    """1 / R(z) = z / (z^2 + z_R^2)"""
    return z / (z**2 + rayleigh_length(w0) ** 2)


def textbook_waist(width, curvature):
    """w_0 and the signed distance z from the waist of a beam of width W and
    curvature 1/R, inverting the two formulas above (Siegman, ch. 17:
    w_0^2 = W^2 / (1 + (K_0 W^2 / (2 R))^2), z = R / (1 + (2 R / (K_0 W^2))^2)).
    With a = 2 / (K_0 W^2): z = (1/R) / ((1/R)^2 + a^2), negative for a
    converging beam."""
    a = 2 / (K0 * width**2)
    w0 = width / np.sqrt(1 + (curvature / a) ** 2)
    z = curvature / (curvature**2 + a**2)
    return w0, z


@pytest.mark.parametrize("width, curvature", [(0.04, -0.25), (0.03, 1.0), (0.05, 0.0)])
def test_textbook_waist_inverts_the_textbook_beam(width, curvature):
    """The inversion used below is right: W(z) and 1/R(z) at the z it gives
    are the width and curvature put in. Round-off only (rtol 1e-12)."""
    w0, z = textbook_waist(width, curvature)
    assert_allclose(textbook_width(w0, z), width, rtol=1e-12)
    assert_allclose(textbook_curvature(w0, z), curvature, rtol=1e-12, atol=1e-15)


W0 = 0.03  # waist, m; z_R = 0.519 m at 55 GHz


@pytest.mark.parametrize("distance_over_z_R", [0.3, 2.0])
def test_from_a_waist_circular(distance_over_z_R):
    """`propagate_circular_beam`: from a waist (curvature 0,
    W = w_0) over d before and after z_R, W and 1/R are the textbook W(d) and
    1/R(d). Closed forms on both sides: round-off only (rtol 1e-12)."""
    d = distance_over_z_R * rayleigh_length(W0)
    width, curvature = propagate_circular_beam(W0, 0.0, d, FREQ_GHZ)
    assert_allclose(width, textbook_width(W0, d), rtol=1e-12)
    assert_allclose(curvature, textbook_curvature(W0, d), rtol=1e-12)


@pytest.mark.parametrize("distance_over_z_R", [0.3, 2.0])
def test_from_a_waist_Psi_w(distance_over_z_R):
    """`propagate_beam`: Psi_w = 2i / w_0^2 * 1 at the waist
    becomes (K_0 / R(d) + 2i / W(d)^2) * 1 after d. Two 2x2 inversions of a
    well-conditioned matrix: rtol 1e-12, and the off-diagonal entries stay 0."""
    d = distance_over_z_R * rayleigh_length(W0)
    Psi_w = propagate_beam(2j / W0**2 * np.eye(2), d, FREQ_GHZ)
    expected = K0 * textbook_curvature(W0, d) + 2j / textbook_width(W0, d) ** 2
    assert_allclose(np.diag(Psi_w), [expected, expected], rtol=1e-12)
    assert_allclose(Psi_w[0, 1], 0.0, atol=1e-12 * abs(expected))
    assert_allclose(Psi_w[1, 0], 0.0, atol=1e-12 * abs(expected))


@pytest.mark.parametrize("curvature", [-0.25, -1.0])
def test_converging_beam_reaches_its_waist(curvature):
    """A converging beam (curvature < 0, W = 4 cm) propagated by its
    textbook distance to the waist, -z > 0, has curvature 0 and width w_0, both
    from the textbook formulas here (not from Scotty's `find_waist` or
    `find_distance_from_waist`). Round-off: rtol 1e-12 on the width, and
    |1/R| below 1e-12 m^-1 (z = z_0 - z_0 is a few 1e-17 m, over
    z_R^2 = 0.85 m^2)."""
    width = 0.04
    w0, z = textbook_waist(width, curvature)
    assert z < 0  # converging: before the waist
    width_out, curvature_out = propagate_circular_beam(width, curvature, -z, FREQ_GHZ)
    assert_allclose(width_out, w0, rtol=1e-12)
    assert abs(curvature_out) < 1e-12


def test_diverging_beam_propagated_forward():
    """A diverging beam (curvature +1/4 m^-1, W = 4 cm), after
    0.5 m, has the textbook W and 1/R at z + 0.5 m. Round-off: rtol 1e-12."""
    width, curvature, d = 0.04, 0.25, 0.5
    w0, z = textbook_waist(width, curvature)
    assert z > 0  # diverging: after the waist
    width_out, curvature_out = propagate_circular_beam(width, curvature, d, FREQ_GHZ)
    assert_allclose(width_out, textbook_width(w0, z + d), rtol=1e-12)
    assert_allclose(curvature_out, textbook_curvature(w0, z + d), rtol=1e-12)


def test_non_circular_Psi_w_propagates_axis_by_axis():
    """A diagonal Psi_w with a converging axis (W = 4 cm,
    1/R = -1/2 m^-1) and a diverging one (W = 2.5 cm, 1/R = +1 m^-1) propagates
    each axis by its own 1D textbook law, here over 0.6 m (past the first
    axis's waist). Round-off: rtol 1e-12, off-diagonal entries 0."""
    axes = [(0.04, -0.5), (0.025, 1.0)]
    d = 0.6
    Psi_w = np.diag([K0 * c + 2j / W**2 for W, c in axes])
    Psi_w_out = propagate_beam(Psi_w, d, FREQ_GHZ)
    expected = []
    for W, c in axes:
        w0, z = textbook_waist(W, c)
        expected.append(
            K0 * textbook_curvature(w0, z + d) + 2j / textbook_width(w0, z + d) ** 2
        )
    assert_allclose(np.diag(Psi_w_out), expected, rtol=1e-12)
    assert_allclose(Psi_w_out[0, 1], 0.0, atol=1e-12 * abs(expected[0]))
    assert_allclose(Psi_w_out[1, 0], 0.0, atol=1e-12 * abs(expected[0]))


# ================================== item 3: the sign of the launch curvature

LAUNCH_WIDTH = 0.04  # m, as in circular_case
LAUNCH_CURVATURES = (-0.25, 0.25, -1.0)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Full runs of `circular_case` (vacuum launch, `vacuum_analytic`) for
    each launch curvature; only the solver output is needed"""
    out = {}
    for curvature in LAUNCH_CURVATURES:
        path = str(tmp_path_factory.mktemp(f"curv{curvature}")) + "/"
        dt = beam_me_up(
            **circular_case(
                path,
                launch_beam_curvature=curvature,
                analysis_flag=False,
                dbs_analysis_flag=False,
                write_output=False,
            )
        )
        out[curvature] = dt["solver"].ds
    return out


def widths_at_first_point(solver):
    """Beam widths at the first saved point, from Im(Psi) there projected on
    the plane perpendicular to the vacuum path from the antenna (the two
    nonzero eigenvalues are 2 / W^2), and the length of that path. The antenna
    is at zeta = 0, so its Cartesian position is (R, 0, Z) of the input."""
    R, _, Z = circular_case("unused/")["launch_position"]
    q_launch = np.array([R, 0.0, Z])
    q_first = solver["q_output_cartesian"].values[0]
    path = q_first - q_launch
    distance = np.linalg.norm(path)
    t = path / distance
    P = np.eye(3) - np.outer(t, t)
    Im_Psi = np.imag(solver["Psi_3D_output_labframe_cartesian"].values[0])
    eigenvalues = np.linalg.eigvalsh(P @ Im_Psi @ P)
    widths = np.sqrt(2 / eigenvalues[1:])  # the two largest; the first is ~0
    return widths, distance


def textbook_width_after(curvature, distance):
    w0, z = textbook_waist(LAUNCH_WIDTH, curvature)
    return textbook_width(w0, z + distance)


@pytest.mark.parametrize("curvature", LAUNCH_CURVATURES)
def test_first_point_width_is_the_textbook_one(runs, curvature):
    """The width at the first saved point (Im(Psi) only: the
    continuous boundary condition at the plasma edge changes Re(Psi)) is the
    textbook width of a beam launched with W = 4 cm and this curvature, after
    the vacuum path's length. Both principal widths (the beam is circular).
    Tolerance rtol 1e-10: the vacuum propagation is analytic and the path
    length is taken from the saved entry point itself, so only round-off is
    left; measured, 2e-13 for all three curvatures (widths 4.275, 5.274 and
    3.049 cm after 0.596 m). A sign error in the launch curvature changes the
    width by 20 per cent."""
    widths, distance = widths_at_first_point(runs[curvature])
    expected = textbook_width_after(curvature, distance)
    assert_allclose(widths, [expected, expected], rtol=1e-10)


def test_negative_launch_curvature_is_converging(runs):
    """Launched at 4 cm, the -1/4 m^-1 beam is narrower at the first
    saved point than the +1/4 m^-1 beam (it passes its waist 0.2 m out and has
    widened again by the entry, so it is not narrower than launched), and the
    -1 m^-1 beam is narrower than launched."""
    minus, _ = widths_at_first_point(runs[-0.25])
    plus, _ = widths_at_first_point(runs[0.25])
    strong, _ = widths_at_first_point(runs[-1.0])
    assert np.all(minus < plus)
    assert np.all(strong < LAUNCH_WIDTH)


@pytest.mark.parametrize("curvature", [-0.25, 0.25, -1.0])
def test_circular_gaussian_Psi_w_sign(curvature):
    """Re(Psi_w) = K_0 / R, negative for a negative (converging)
    curvature, and Im(Psi_w) = 2 / W^2, on the diagonal of a 2x2. Round-off:
    rtol 1e-12."""
    Psi_w = circular_gaussian_Psi_w(K0, LAUNCH_WIDTH, curvature)
    assert np.sign(Psi_w[0, 0].real) == np.sign(curvature)
    expected = (K0 * curvature + 2j / LAUNCH_WIDTH**2) * np.eye(2)
    assert_allclose(Psi_w, expected, rtol=1e-12)
