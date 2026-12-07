r"""Tests of the mismatch angle, sin theta_m = K_hat . b_hat, and of the sign of
B_T on its own.

Every run is a beam steered toroidally (``steered_circular_case`` in
``analytic_cases.py``) in the analytic circular field, because with a 0 degree
toroidal launch K_zeta = 0 and B_T never enters sin theta_m.

Item 1, sin theta_m = K_hat . b_hat (eq. (109) of Hall-Chen, Parra & Hillesheim,
PPCF 64, 095002 (2022), also the caption of its figure 2):

- ``test_sin_theta_m_cylindrical``: b_hat computed here from the formulas of the
  analytic field (``CircularFluxSurfaceField``'s docstring; signs below), K
  from the saved ``K_output_cylindrical`` with its middle component divided by
  R (it is R k_zeta, the conserved toroidal momentum), dotted in cylindrical
  components (R, zeta, Z), against the saved ``sin_theta_m``, for both signs
  of B_T.
- ``test_sin_theta_m_cartesian``: the same, with b_hat and K turned into the
  Cartesian frame here (X = R cos zeta, Y = R sin zeta, Z = Z), dotted there,
  and compared also with the saved ``b_hat_cartesian`` and
  ``K_output_cartesian``, so a failure says which conversion is wrong.
- ``test_steered_case_sees_the_sign``: guards the case. |theta_m| at the
  cut-off is a few degrees, and changing the sign of B_T changes sin theta_m
  there by far more than the tolerances below.

Item 2, the sign of B_T on its own (symmetries of the ray equations: the
cold-plasma ray Hamiltonian depends on K and the field only through the dot
products |K|, |B| and (K_hat . b_hat)^2, so it is even in b_hat):

- ``test_flipping_b_hat_leaves_the_ray`` (purely toroidal field, B_p_a = 0):
  B_T -> -B_T is b_hat -> -b_hat, which leaves the Hamiltonian unchanged, so
  q(tau) and K(tau) must be the same and sin theta_m exactly opposite.
- ``test_zeta_reflection_of_K_and_b_hat`` (B_p_a = 0.1 T): the map that
  changes the sign of the zeta components, (V_R, V_zeta, V_Z) ->
  (V_R, -V_zeta, V_Z), applied to K and b_hat alike, with zeta -> -zeta. It
  takes the field (B_R, B_T, B_Z)(R, Z) to (B_R, -B_T, B_Z)(R, Z), the case
  with -B_T and the same B_p, and a beam steered by +phi to one steered by
  -phi (the launch point is at zeta = 0). The map is orthogonal, so it leaves
  every dot product, hence |K|, |B| and K_hat . b_hat, unchanged, and maps a
  solution of the ray equations to a solution. Hence the run (-B_T, -phi) has
  the same R, Z, K_R, K_Z as (+B_T, +phi), the opposite zeta and K_zeta, and
  the *same* sin theta_m. This is a symmetry of the ray Hamiltonian, not the
  physical mirror image: B is an axial vector, so the mirror image of the
  (+B_T, +B_p) field is (+B_T, -B_p); the map here is that mirror image
  followed by b_hat -> -b_hat, which the Hamiltonian, even in b_hat, allows.
  It does not hold for the polarisation, whose gyrotropic (off-diagonal)
  term of the dielectric tensor changes sign under an improper map of b_hat.
- ``test_K_zeta_is_conserved_launch_value``: a convention pin (regression
  test), with no source outside Scotty. R k_zeta is conserved in an
  axisymmetric field, and Scotty sets it at launch to
  -K_0 sin(phi_t) cos(phi_p) R_launch (TORBEAM's angles), so a +phi launch
  gives K_zeta < 0. The test pins how the sign of the toroidal launch angle
  maps to K_zeta, so that a change to it shows.
- ``test_B_magnitude_ignores_sign``: |B| along the ray, computed here from the
  formulas, does not depend on the sign of B_T_axis, and agrees with the saved
  ``B_magnitude`` for both signs.

Field formulas used here (``CircularFluxSurfaceField``): B_T = B_T_axis
R_axis / R, psi_pol = (r/a)^2 with r^2 = (R - R_axis)^2 + Z^2, |B_p| = B_p_a
(r/a) R_axis / R. Direction of B_p: B_R = +B_p Z / r, the sign of eq. (81) of
the 2022 paper, and B_Z = -B_p (R - R_axis) / r, eq. (82) with its sign flipped
so that B_p is tangent to the flux surfaces (the docstring says it "fixes the
sign" of eqs. 81-82). That is B_p = grad(zeta) x grad(Psi), with Psi = B_p_a a
R_axis psi_pol / 2. (The docstring's words "the gradient of Psi crossed with
grad zeta" give the opposite sign: not relied on here.)

Each run is made once (module-scoped fixture), with ``len_tau = LEN_TAU`` and
``rtol = RTOL``; the tolerances are stated where they are used.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import constants

from scotty.beam_me_up import beam_me_up

from analytic_cases import steered_circular_case

# The case's parameters, restated so the formulas below don't read them back
# from Scotty
R_AXIS = 1.5  # m
MINOR_RADIUS_A = 0.5  # m
B_P_A = 0.1  # T
LAUNCH_FREQ_GHZ = 55.0
POLOIDAL_LAUNCH_DEG = 6.0
R_LAUNCH = 2.587  # m

# Toroidal steering: small, but |theta_m| at the cut-off is then a few degrees
TOROIDAL_DEG = 0.5

LEN_TAU = 102
RTOL = 1e-5

# Same saved data on both sides, analytic formulas: only round-off
# (a few tens of operations on O(1) numbers, epsilon = 2.2e-16)
ROUNDOFF = 1e-12

# A bound on the solver's error in one run, from its settings: the adaptive
# solver keeps each step's local error below rtol |y| (+ atol), so the global
# error is a few rtol of each quantity's scale. 10 rtol leaves a margin; the
# sign errors these tests are for change sin theta_m by about 0.1.
SOLVER_TOL = 10 * RTOL

K_0 = 2 * np.pi * LAUNCH_FREQ_GHZ * 1e9 / constants.c  # vacuum wavenumber, m^-1

# Two runs that a symmetry says are the same, compared component by component,
# each at its own scale: R_launch for q, K_0 for K_R and K_Z, K_0 R_launch for
# K_zeta (= R k_zeta). Measured on these runs at RTOL (largest difference
# along the ray):
# - b_hat -> -b_hat (B_p = 0): q and K bit-identical and sin theta_m exactly
#   opposite, since the arithmetic is the same on a negated b_hat. The
#   tolerance is round-off, ROUNDOFF of each scale.
# - the zeta reflection: |dR| = 3.0e-8 m, |dZ| = 9.8e-9 m,
#   |dzeta| = 8.8e-10 rad, |dK_R| = 2.9e-7 K_0, |dK_Z| = 6.2e-8 K_0,
#   |dK_zeta| = 0 (K_zeta is conserved exactly, and sin(-phi) = -sin(phi)),
#   |d sin theta_m| = 1.8e-9. These are NOT the solver's error: the two runs
#   end at the same tau and take the same steps, so most of the solver's
#   error cancels between them. Each run's own error (against the same run at
#   rtol 1e-10) is larger: |dZ| = 9.0e-6 m, |dK_R| = 2.3e-5 K_0,
#   |dK_Z| = 3.1e-5 K_0, |d sin theta_m| = 5.2e-7. The tolerances are about
#   three times that per-run error, so that the test doesn't rely on the two
#   runs following each other step for step; they are still about 1e5 below
#   the change of about 0.1 in sin theta_m that a sign error makes.
REFLECTED_TOL_Q = 3e-5  # m
REFLECTED_TOL_K_R = 1e-4 * K_0  # m^-1
REFLECTED_TOL_K_Z = 1e-4 * K_0  # m^-1
REFLECTED_TOL_K_ZETA = ROUNDOFF * K_0 * R_LAUNCH  # m^-1 m
REFLECTED_TOL_SIN = 2e-6

# (B_T sign, toroidal steering sign, B_p_a) of each run
RUNS = {
    "plus": (+1, +1, B_P_A),
    "minus": (-1, +1, B_P_A),
    "reflected": (-1, -1, B_P_A),
    "toroidal_plus": (+1, +1, 0.0),
    "toroidal_minus": (-1, +1, 0.0),
}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Each run of RUNS, made once, on first use"""
    made = {}

    def get(name):
        if name not in made:
            B_T_sign, steer_sign, B_p_a = RUNS[name]
            kwargs = steered_circular_case(
                str(tmp_path_factory.mktemp(name)) + "/",
                B_T_sign,
                steer_sign * TOROIDAL_DEG,
                B_p_a=B_p_a,
                len_tau=LEN_TAU,
                rtol=RTOL,
                dbs_analysis_flag=False,
                write_output=False,
            )
            made[name] = beam_me_up(**kwargs)
        return made[name]

    return get


def solver(dt, name):
    """A copy, so that a test can't change the cached run for the next ones"""
    return np.array(dt["solver"][name].values, dtype=float)


def beam(dt, name):
    """A copy, as in `solver`"""
    return np.array(dt["beam"][name].values, dtype=float)


def assert_components_close(actual, desired, atols, err_msg):
    """Compare (N, 3) arrays column by column, each with its own atol"""
    for i, atol in enumerate(atols):
        assert_allclose(
            actual[:, i],
            desired[:, i],
            rtol=0,
            atol=atol,
            err_msg=f"{err_msg} (component {i})",
        )


def field_cylindrical(R, Z, B_T_axis, B_p_a):
    """(B_R, B_zeta, B_Z) of the analytic field, from the formulas above"""
    r = np.hypot(R - R_AXIS, Z)
    B_p = B_p_a * (r / MINOR_RADIUS_A) * R_AXIS / R
    with np.errstate(invalid="ignore", divide="ignore"):
        B_R = np.where(r > 0, B_p * Z / r, 0.0)
        B_Z = np.where(r > 0, -B_p * (R - R_AXIS) / r, 0.0)
    B_zeta = B_T_axis * R_AXIS / R
    return np.stack([B_R, B_zeta, B_Z], axis=-1)


def cylindrical_to_cartesian(V_cyl, zeta):
    """Vector components (V_R, V_zeta, V_Z) at toroidal angle zeta to
    (V_X, V_Y, V_Z), with X = R cos zeta, Y = R sin zeta, Z = Z, so that
    R_hat = (cos zeta, sin zeta, 0) and zeta_hat = (-sin zeta, cos zeta, 0)"""
    V_R, V_zeta, V_Z = V_cyl.T
    return np.stack(
        [
            V_R * np.cos(zeta) - V_zeta * np.sin(zeta),
            V_R * np.sin(zeta) + V_zeta * np.cos(zeta),
            V_Z,
        ],
        axis=-1,
    )


def expected_vectors(dt, name):
    """b_hat and K (as a vector, k_zeta = K_zeta / R) in cylindrical components,
    from the saved q and K_output_cylindrical"""
    B_T_sign, _, B_p_a = RUNS[name]
    R, zeta, Z = solver(dt, "q_output_cylindrical").T
    B = field_cylindrical(R, Z, B_T_sign * 1.0, B_p_a)
    b_hat = B / np.linalg.norm(B, axis=1)[:, None]
    K_R, K_zeta, K_Z = solver(dt, "K_output_cylindrical").T
    # K_output_cylindrical's middle component is R k_zeta, not k_zeta
    K_vec = np.stack([K_R, K_zeta / R, K_Z], axis=-1)
    return R, zeta, Z, b_hat, K_vec


# ---------------------------------------------------------------- item 1


@pytest.mark.parametrize("name", ["plus", "minus"])
def test_sin_theta_m_cylindrical(runs, name):
    """Saved sin theta_m = K_hat . b_hat, dotted here in (R, zeta, Z)"""
    dt = runs(name)
    _, _, _, b_hat, K_vec = expected_vectors(dt, name)
    expected = np.sum(b_hat * K_vec, axis=1) / np.linalg.norm(K_vec, axis=1)
    assert_allclose(
        beam(dt, "sin_theta_m"),
        expected,
        rtol=0,
        atol=ROUNDOFF,
        err_msg=f"sin theta_m != b_hat . K_hat (cylindrical), B_T sign {RUNS[name][0]}",
    )


@pytest.mark.parametrize("name", ["plus", "minus"])
def test_sin_theta_m_cartesian(runs, name):
    """Saved b_hat, K and sin theta_m against those turned into (X, Y, Z) here"""
    dt = runs(name)
    _, zeta, _, b_hat, K_vec = expected_vectors(dt, name)
    b_hat_cart = cylindrical_to_cartesian(b_hat, zeta)
    K_cart = cylindrical_to_cartesian(K_vec, zeta)
    expected = np.sum(b_hat_cart * K_cart, axis=1) / np.linalg.norm(K_cart, axis=1)

    # Scotty's own Cartesian b_hat and K, which its sin theta_m is made from
    assert_allclose(
        beam(dt, "b_hat_cartesian"),
        b_hat_cart,
        rtol=0,
        atol=ROUNDOFF,
        err_msg=f"saved b_hat_cartesian, B_T sign {RUNS[name][0]}",
    )
    assert_allclose(
        solver(dt, "K_output_cartesian"),
        K_cart,
        rtol=0,
        atol=ROUNDOFF * K_0,
        err_msg="saved K_output_cartesian",
    )
    assert_allclose(
        beam(dt, "sin_theta_m"),
        expected,
        rtol=0,
        atol=ROUNDOFF,
        err_msg=f"sin theta_m != b_hat . K_hat (Cartesian), B_T sign {RUNS[name][0]}",
    )


def test_steered_case_sees_the_sign(runs):
    """|theta_m| at the cut-off (taken as the point of least |K|) is a few
    degrees, and the sign of B_T changes it by far more than SOLVER_TOL"""
    sin_at_cutoff = {}
    for name in ["plus", "minus"]:
        dt = runs(name)
        i_cutoff = np.argmin(solver(dt, "K_output_magnitude"))
        sin_at_cutoff[name] = beam(dt, "sin_theta_m")[i_cutoff]
    theta_m_deg = np.rad2deg(np.arcsin(np.abs(list(sin_at_cutoff.values()))))
    assert np.all((theta_m_deg > 1.0) & (theta_m_deg < 20.0)), theta_m_deg
    assert abs(sin_at_cutoff["plus"] - sin_at_cutoff["minus"]) > 100 * SOLVER_TOL


# ---------------------------------------------------------------- item 2


def test_flipping_b_hat_leaves_the_ray(runs):
    """B_T -> -B_T with B_p = 0: same q and K, opposite sin theta_m"""
    plus, minus = runs("toroidal_plus"), runs("toroidal_minus")
    # bit-identical when measured: round-off of each component's scale
    assert_components_close(
        solver(minus, "q_output_cylindrical"),
        solver(plus, "q_output_cylindrical"),
        ROUNDOFF * np.array([R_LAUNCH, 1.0, R_LAUNCH]),  # zeta in radians
        "q changed when B_T changed sign (B_p = 0)",
    )
    assert_components_close(
        solver(minus, "K_output_cylindrical"),
        solver(plus, "K_output_cylindrical"),
        ROUNDOFF * np.array([K_0, K_0 * R_LAUNCH, K_0]),  # middle is R k_zeta
        "K changed when B_T changed sign (B_p = 0)",
    )
    sin_plus = beam(plus, "sin_theta_m")
    sin_minus = beam(minus, "sin_theta_m")
    # the guard: K_zeta != 0, so sin theta_m isn't zero to begin with
    assert np.max(np.abs(sin_plus)) > 100 * SOLVER_TOL
    assert_allclose(
        sin_minus,
        -sin_plus,
        rtol=0,
        atol=ROUNDOFF,
        err_msg="sin theta_m did not change sign with B_T (B_p = 0)",
    )


def test_zeta_reflection_of_K_and_b_hat(runs):
    """(-B_T, -phi) against (+B_T, +phi): the same R, Z, K_R, K_Z and
    sin theta_m, opposite zeta and K_zeta (module notes)"""
    plus, reflected = runs("plus"), runs("reflected")
    flip = np.array([1.0, -1.0, 1.0])  # (R, zeta, Z) components under the map
    assert_components_close(
        solver(reflected, "q_output_cylindrical"),
        solver(plus, "q_output_cylindrical") * flip,
        # zeta in radians, at the scale R_launch of the other two
        [REFLECTED_TOL_Q, REFLECTED_TOL_Q / R_LAUNCH, REFLECTED_TOL_Q],
        "q of (-B_T, -phi) is not the zeta reflection of (+B_T, +phi)",
    )
    assert_components_close(
        solver(reflected, "K_output_cylindrical"),
        solver(plus, "K_output_cylindrical") * flip,
        [REFLECTED_TOL_K_R, REFLECTED_TOL_K_ZETA, REFLECTED_TOL_K_Z],
        "K of (-B_T, -phi) is not the zeta reflection of (+B_T, +phi)",
    )
    assert_allclose(
        beam(reflected, "sin_theta_m"),
        beam(plus, "sin_theta_m"),
        rtol=0,
        atol=REFLECTED_TOL_SIN,
        err_msg="sin theta_m of (-B_T, -phi) differs from (+B_T, +phi)",
    )


@pytest.mark.parametrize("name", ["plus", "reflected", "toroidal_plus"])
def test_K_zeta_is_conserved_launch_value(runs, name):
    """Convention pin: K_zeta = -K_0 sin(phi_t) cos(phi_p) R_launch all along"""
    dt = runs(name)
    steer_sign = RUNS[name][1]
    phi_t = np.deg2rad(steer_sign * TOROIDAL_DEG)
    phi_p = np.deg2rad(POLOIDAL_LAUNCH_DEG)
    expected = -K_0 * np.sin(phi_t) * np.cos(phi_p) * R_LAUNCH
    # R k_zeta is conserved exactly by the equations (dK_zeta/dtau = -dH/dzeta
    # = 0); the tolerance allows the solver's error all the same
    assert_allclose(
        solver(dt, "K_output_cylindrical")[:, 1],
        expected,
        rtol=SOLVER_TOL,
        atol=0,
        err_msg="K_zeta along the ray != -K_0 sin(phi_t) cos(phi_p) R_launch",
    )


@pytest.mark.parametrize("name", ["minus", "toroidal_minus", "plus"])
def test_B_magnitude_ignores_sign(runs, name):
    """Saved |B| along the ray against the formulas, for either sign of B_T"""
    dt = runs(name)
    _, _, B_p_a = RUNS[name]
    R, _, Z = solver(dt, "q_output_cylindrical").T
    # |B| = sqrt((B_T_axis R_axis / R)^2 + B_p^2) with |B_T_axis| = 1 T,
    # whatever its sign
    B_p = B_p_a * (np.hypot(R - R_AXIS, Z) / MINOR_RADIUS_A) * R_AXIS / R
    expected = np.hypot(R_AXIS / R, B_p)
    assert_allclose(
        beam(dt, "B_magnitude"),
        expected,
        rtol=ROUNDOFF,
        err_msg=f"|B| along the ray, B_T sign {RUNS[name][0]}",
    )
