"""The optional JAX derivatives of H (`scotty.jax_hamiltonian`), against
Scotty's finite differences. The tests that need jax are skipped without it."""

import importlib
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import constants

from scotty.beam_me_up import beam_me_up
from scotty.checks import Parameters
from scotty.geometry import (
    CircularFluxSurfaceField,
    EFITField,
    InterpolatedField_Cartesian,
    InterpolatedField_Cylindrical,
)
from scotty.hamiltonian import Hamiltonian
from scotty.init_bruv import get_parameters_for_Scotty
from scotty.profile_fit import (
    LinearFit,
    PolynomialFit,
    QuadraticFit,
    SmoothingSplineFit,
    TanhFit,
)

OMEGA = 2 * np.pi * 55e9
DELTAS = np.array([1e-5, 1e-5, 0.1, 0.1, 0.1])
R_AXIS, A = 1.5, 0.5
CIRCULAR = CircularFluxSurfaceField(1.5, R_AXIS, A, 0.2)

# (R, zeta, Z, K_R, K_zeta, K_Z) inside the plasma, K of about vacuum size
POINTS = np.array(
    [
        [1.62, 0.0, 0.1, 600.0, 250.0 * 1.62, -400.0],
        [1.35, 0.3, -0.2, -300.0, 500.0 * 1.35, 700.0],
        [1.55, 0.0, 0.33, 900.0, -100.0 * 1.55, 200.0],
    ]
)


def _grid_fields():
    R = np.linspace(0.9, 2.1, 61)
    Z = np.linspace(-0.7, 0.7, 71)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    psi = CIRCULAR.polflux(RR, 0, ZZ)
    interpolated = InterpolatedField_Cylindrical(
        R,
        Z,
        CIRCULAR.B_R(RR, 0, ZZ),
        CIRCULAR.B_T(RR, 0, ZZ),
        CIRCULAR.B_Z(RR, 0, ZZ),
        psi,
        5,
        0,
    )
    psi_1D = np.linspace(0, 1, 41)
    efit = EFITField(R, Z, 2.25 * (1 - 0.05 * psi_1D), psi, 0.0, 0.075, psi_1D)
    return interpolated, efit


INTERPOLATED, EFIT = _grid_fields()


def _small_grid_fields():
    """The circular field on a grid inside the plasma, so that the edge of
    the splines' knot box is where n_e > 0 and the field matters. EFIT's B
    is the gradient of its poloidal-flux spline (`_spline2d_gradient`), the
    interpolated field's B its own splines (`_spline2d`)"""
    R = np.linspace(1.3, 1.7, 41)
    Z = np.linspace(-0.2, 0.2, 41)
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    psi = CIRCULAR.polflux(RR, 0, ZZ)
    interpolated = InterpolatedField_Cylindrical(
        R,
        Z,
        CIRCULAR.B_R(RR, 0, ZZ),
        CIRCULAR.B_T(RR, 0, ZZ),
        CIRCULAR.B_Z(RR, 0, ZZ),
        psi,
        5,
        0,
    )
    psi_1D = np.linspace(0, 1, 41)
    efit = EFITField(R, Z, 2.25 * (1 - 0.05 * psi_1D), psi, 0.0, 0.075, psi_1D)
    return {"interpolated": interpolated, "efit": efit}


SMALL_GRID = _small_grid_fields()
PSI_DATA = np.linspace(0, 1.1, 30)
PROFILES = {
    "quadratic": QuadraticFit(1.0, 4.0),
    "linear": LinearFit(1.0, 4.0),
    "tanh": TanhFit(1.0, 4.0, -2.0),
    "polynomial": PolynomialFit(1.0, -1.0, 0.5, -3.5, 4.0),
    "spline": SmoothingSplineFit(
        1.0, PSI_DATA, 4.0 * np.clip(1 - PSI_DATA**1.5, 0, None)
    ),
    # Data ending at the zero point, as in some measured profiles: the spline
    # is held constant (ext=3) from the edge on
    "spline_to_edge": SmoothingSplineFit(
        1.0, np.linspace(0, 1, 30), 4.0 * (1 - np.linspace(0, 1, 30) ** 1.5)
    ),
    # Data ending at 1.0, inside the zero point 1.2: the plasma starts at the
    # data end (`set_poloidal_flux_enter`), beyond which the spline is held
    "spline_data_end": SmoothingSplineFit(
        1.2, np.linspace(0, 1, 40), 4.0 * (1 - np.linspace(0, 1, 40) ** 1.5)
    ),
    # Data from 0.15 to 0.35 only: the first of `POINTS` (psi = 0.10) is further
    # in, where the spline holds its first value, and the last (0.45) further
    # out, where it holds its last
    "spline_held": SmoothingSplineFit(
        1.0, np.linspace(0.15, 0.35, 20), 4.0 * (1 - np.linspace(0.15, 0.35, 20) ** 1.5)
    ),
}
CASES = [
    (CIRCULAR, "quadratic", None),
    (INTERPOLATED, "spline", None),
    (EFIT, "spline", QuadraticFit(1.0, 5.0)),
    (CIRCULAR, "linear", None),
    (CIRCULAR, "tanh", None),
    (CIRCULAR, "polynomial", None),
    (CIRCULAR, "spline_held", None),
    # Electron cyclotron frequency above the beam's (1.4 to 1.7 times)
    (CircularFluxSurfaceField(3.0, R_AXIS, A, 0.2), "quadratic", None),
]


def _pair(field, density, temperature, mode):
    pytest.importorskip("jax")
    make = lambda method: Hamiltonian(
        OMEGA, mode, DELTAS, field, PROFILES[density], temperature, method
    )
    return make("finite-difference"), make("jax")


@pytest.mark.parametrize("mode", (1, -1))
@pytest.mark.parametrize("field, density, temperature", CASES)
def test_jax_matches_finite_differences(field, density, temperature, mode):
    """Same keys in the same order, and every derivative agrees with the
    finite differences to their error, measured on that derivative's own
    scale (its largest size over the points): at most about 2e-5 at
    Scotty's default steps, so 1e-4 here. A per-name scale is needed
    because the derivatives with respect to K are 1e-6 of the spatial ones;
    a common floor would let any of them be wrong."""
    fd, jx = _pair(field, density, temperature, mode)
    d_fd, d_jx = [], []
    for p in POINTS:
        q, K = p[:3], p[3:]
        assert np.isclose(jx._jax.H(q, K), fd(q, K), rtol=0, atol=1e-13)
        d_fd.append(fd.derivatives(q, K, second_order=True))
        d_jx.append(jx.derivatives(q, K, second_order=True))
        assert list(d_jx[-1]) == list(d_fd[-1])
    for name in d_fd[0]:
        exact = np.array([float(d[name]) for d in d_jx])
        approx = np.array([float(d[name]) for d in d_fd])
        scale = np.max(np.abs(exact))
        if scale == 0:  # d/dzeta: H is axisymmetric
            assert np.all(approx == 0), name
            continue
        assert np.max(np.abs(approx - exact)) <= 1e-4 * scale, name


def test_jax_matches_finite_differences_at_alpha_zero():
    """Where alpha = 0 (the coefficient of the squared root in the Booker
    equation; for K perpendicular to B, the upper hybrid layer), one of the two
    ways of writing the root is 0/0. The other, which `find_Booker_root` takes,
    is regular there for this mode, and so must the JAX version be"""
    pytest.importorskip("jax")
    q, K = POINTS[0, :3], POINTS[0, 3:]
    B = np.array(
        [np.squeeze(f(*q)) for f in (CIRCULAR.B_R, CIRCULAR.B_T, CIRCULAR.B_Z)]
    )
    K_vec = np.array([K[0], K[1] / q[0], K[2]])
    sin_sq = (B @ K_vec) ** 2 / (B @ B) / (K_vec @ K_vec)
    Y_sq = B @ B * (constants.e / (constants.m_e * OMEGA)) ** 2
    # alpha = 1 - X (sin^2 + cos^2 / (1 - Y^2)) = 0, solved for the density
    X = 1 / (sin_sq + (1 - sin_sq) / (1 - Y_sq))
    n_e = X * constants.epsilon_0 * constants.m_e * OMEGA**2 / constants.e**2 / 1e19
    psi = float(np.squeeze(CIRCULAR.polflux(*q)))
    density = QuadraticFit(1.0, float(n_e / (1 - psi**2)))
    fd, jx = (
        Hamiltonian(OMEGA, 1, DELTAS, CIRCULAR, density, None, method)
        for method in ("finite-difference", "jax")
    )
    assert np.isclose(jx._jax.H(q, K), fd(q, K), rtol=0, atol=1e-12)
    exact, approx = (h.derivatives(q, K, second_order=True) for h in (jx, fd))
    assert _max_scaled_difference(approx, exact) <= 1e-4


def test_jax_first_derivatives_converge():
    """|FD - JAX| falls by 4 when the steps are halved: JAX is the limit"""
    _, jx = _pair(CIRCULAR, "spline", None, 1)
    q, K = POINTS[0, :3], POINTS[0, 3:]
    exact = jx.derivatives(q, K)
    errors = []
    for factor in (1, 0.5):
        fd = Hamiltonian(OMEGA, 1, DELTAS * factor, CIRCULAR, PROFILES["spline"])
        d = fd.derivatives(q, K)
        errors.append(
            np.array(
                [abs(d[n] - exact[n]) for n in ("dH_dR", "dH_dZ", "dH_dKR", "dH_dKZ")]
            )
        )
    assert np.all(errors[0] / errors[1] > 3)


@pytest.mark.parametrize("second_order", (False, True))
def test_jax_batch_matches_single(second_order):
    """(3, N) input, N not a power of two (padded internally), gives (N,)
    arrays equal to the single-point values"""
    _, jx = _pair(EFIT, "spline", None, -1)
    batch = jx.derivatives(POINTS[:, :3].T, POINTS[:, 3:].T, second_order)
    for i, p in enumerate(POINTS):
        single = jx.derivatives(p[:3], p[3:], second_order)
        for name, value in single.items():
            assert np.shape(value) == ()
            assert batch[name].shape == (len(POINTS),)
            assert np.isclose(
                batch[name][i], value, rtol=1e-12, atol=1e-12 * abs(value) + 1e-300
            )
    assert np.all(batch["dH_dzeta"] == 0)


@pytest.mark.parametrize("density", ("quadratic", "spline_to_edge"))
@pytest.mark.parametrize("mode", (1, -1))
def test_jax_derivatives_at_plasma_edge(mode, density):
    """Outside the plasma (n_e = 0) every derivative is finite and equals the
    vacuum one; approaching the edge from inside (n_e -> 0) the second
    derivatives tend smoothly to their limit. The first form of the module
    gave NaN outside, from sqrt(n_e) in Omega_pe^2 / Omega^2, and second
    derivatives of 1e10 just inside, from autodiff through sqrt(disc) with
    disc ~ (Omega_pe^2 / Omega^2)^2 (seen on a spherical-tokamak ray at rtol
    1e-4)"""
    fd, jx = _pair(CIRCULAR, density, None, mode)
    K = POINTS[0, 3:]
    outside = np.array([R_AXIS + 1.05 * A, 0.0, 0.0])
    d_jx = jx.derivatives(outside, K, second_order=True)
    assert list(d_jx) == list(fd.derivatives(outside, K, second_order=True))
    # In vacuum H = (K_R^2 + K_zeta^2 / R^2 + K_Z^2) / k0^2 - 1 exactly
    R, (K_R, K_zeta, K_Z), k0sq = outside[0], K, jx.wavenumber**2
    vacuum = dict.fromkeys(d_jx, 0.0)
    vacuum.update(
        dH_dR=-2 * K_zeta**2 / (R**3 * k0sq),
        dH_dKR=2 * K_R / k0sq,
        dH_dKzeta=2 * K_zeta / (R**2 * k0sq),
        dH_dKZ=2 * K_Z / k0sq,
        d2H_dR2=6 * K_zeta**2 / (R**4 * k0sq),
        d2H_dKR2=2 / k0sq,
        d2H_dKzeta2=2 / (R**2 * k0sq),
        d2H_dKZ2=2 / k0sq,
        d2H_dR_dKzeta=-4 * K_zeta / (R**3 * k0sq),
    )
    for name, value in vacuum.items():
        assert np.isclose(d_jx[name], value, rtol=1e-12, atol=1e-18), name
    # psi = 1 - eps along the outboard midplane, n_e ~ 8 eps
    inside = [
        jx.derivatives(np.array([R_AXIS + A * np.sqrt(1 - eps), 0.0, 0.0]), K, True)
        for eps in (1e-8, 1e-12)
    ]
    # Terms of order Omega_pe^2 / Omega^2 vanish as eps (dH_dZ on the
    # midplane, for one), so
    # compare against the size of the derivatives of the same order
    for order in ("dH_", "d2H_"):
        names = [n for n in inside[0] if n.startswith(order)]
        size = max(abs(float(inside[0][n])) for n in names)
        for name in names:
            assert np.isfinite(inside[1][name]), name
            assert (
                abs(float(inside[1][name]) - float(inside[0][name])) <= 1e-6 * size
            ), name
    # On the edge itself (psi = 1 exactly, where the fit is also zero) and
    # just beyond it, the derivatives are the plasma side's, as the finite
    # differences take them at the entry point (`auto_delta_sign`); before,
    # psi rounding to the edge gave the vacuum side (a spherical-tokamak ray,
    # launch moved by one ulp; and for a spline whose data end at the edge, half
    # the plasma side's derivative there and none beyond, from its hold)
    for psi in (1.0, 1 + 1e-12):
        on_edge = jx.derivatives(
            np.array([R_AXIS + A * np.sqrt(psi), 0.0, 0.0]), K, True
        )
        for order in ("dH_", "d2H_"):
            names = [n for n in on_edge if n.startswith(order)]
            size = max(abs(float(inside[1][n])) for n in names)
            for name in names:
                assert (
                    abs(float(on_edge[name]) - float(inside[1][name])) <= 1e-6 * size
                ), (psi, name)


def _plasma_side(jx, psi_values, K):
    """Derivatives at psi on the outboard midplane of the circular field"""
    return [
        jx.derivatives(np.array([R_AXIS + A * np.sqrt(psi), 0.0, 0.0]), K, True)
        for psi in psi_values
    ]


def _max_scaled_difference(a, b):
    """max |a - b| over the derivatives, each on the size of the derivatives
    of its order (first or second) in b"""
    worst = 0.0
    for order in ("dH_", "d2H_"):
        names = [n for n in b if n.startswith(order)]
        size = max(abs(float(b[n])) for n in names)
        worst = max(worst, max(abs(float(a[n]) - float(b[n])) / size for n in names))
    return worst


@pytest.mark.parametrize("mode", (1, -1))
def test_jax_derivatives_at_spline_data_end(mode):
    """A spline whose data end (psi = 1) inside its zero point (1.2): the
    plasma starts at the data end, where the held spline has a kink. On it
    and just beyond, the derivatives are the plasma side's, as the finite
    differences take them at the entry (`auto_delta_sign`). Before, the band
    was about the zero point, so the held, vacuum side was taken there: dH/dR
    of -1.3e-2 against the finite differences' -6.3 at the entry of a ray
    in such a profile, and Psi 99% off over it"""
    pytest.importorskip("jax")
    K = POINTS[0, 3:]
    make = lambda **kwargs: Hamiltonian(
        OMEGA,
        mode,
        DELTAS,
        CIRCULAR,
        PROFILES["spline_data_end"],
        None,
        "jax",
        **kwargs,
    )
    jx = make()
    inside = _plasma_side(jx, (1 - 1e-8, 1 - 1e-12), K)
    assert _max_scaled_difference(inside[1], inside[0]) <= 1e-6
    for on_edge in _plasma_side(jx, (1.0, 1 + 1e-12), K):
        assert _max_scaled_difference(on_edge, inside[1]) <= 1e-6
    # After the derivatives, so that a band about the zero point fails on
    # them, not on this bookkeeping
    assert float(jx._jax.params["psi_enter"]) == 1.0  # the data end, by default
    # poloidal_flux_enter given is used: about the zero point instead, the
    # band misses the data end, and beyond it the held side is taken
    beyond = _plasma_side(make(poloidal_flux_enter=1.2), (1 + 1e-12,), K)[0]
    assert _max_scaled_difference(beyond, inside[1]) > 1e-2


class _HamiltoniansMade(Exception):
    """Raised by the spy below once beam_me_up has made its Hamiltonians"""


def test_beam_me_up_passes_poloidal_flux_enter_to_jax(monkeypatch, tmp_path):
    """beam_me_up hands its poloidal_flux_enter to the Hamiltonians, so that
    the JAX backend's edge band sits where the ray enters. Here the entry
    (0.99, a discontinuous boundary condition) lies inside the density's zero
    point (1.0), where the Hamiltonian's own default would put it; without the
    hand-over the band would sit at the zero point and the entry's derivatives
    would not be the plasma side's"""
    pytest.importorskip("jax")
    # The module, not the function that `scotty` exports under its name
    module = importlib.import_module("scotty.beam_me_up")

    made = []

    def spy(*args, **kwargs):
        made.extend(module_initialise(*args, **kwargs))
        raise _HamiltoniansMade

    module_initialise = module.initialise_hamiltonians
    monkeypatch.setattr(module, "initialise_hamiltonians", spy)
    parameters = get_parameters_for_Scotty("DBS_synthetic")
    parameters.update(
        poloidal_flux_enter=0.99,
        Psi_BC_flag="discontinuous",
        derivative_method="jax",
        console_log_level="WARNING",
        output_path=str(tmp_path) + "/",
    )
    with pytest.raises(_HamiltoniansMade):
        beam_me_up(**parameters)
    assert len(made) == 2
    for hamiltonian in made:
        assert float(hamiltonian._jax.params["psi_enter"]) == 0.99


@pytest.mark.parametrize("field", ("interpolated", "efit"))
@pytest.mark.parametrize("mode", (1, -1))
def test_jax_2D_spline_held_at_knot_box_edge(mode, field):
    """On the edge of the field splines' knot box the derivatives are the
    inside's, the field's own derivatives included, which `jnp.clip` alone
    would not pass on there"""
    pytest.importorskip("jax")
    jx = Hamiltonian(
        OMEGA, mode, DELTAS, SMALL_GRID[field], PROFILES["quadratic"], None, "jax"
    )
    K = POINTS[0, 3:]
    edge = jx.derivatives(np.array([1.3, 0.0, 0.05]), K, True)
    inside = jx.derivatives(np.array([1.3 + 1e-9, 0.0, 0.05]), K, True)
    assert _max_scaled_difference(edge, inside) <= 1e-6


@pytest.mark.parametrize("mode", (1, -1))
def test_jax_whole_ray_matches_finite_differences(tmp_path, mode):
    """A whole beam through `beam_me_up` (DBS_synthetic, both modes): with
    the solver's tolerance tight enough that its own error is below the
    finite differences', the two methods give the same ray and beam to the
    finite differences' error. Measured: q 4e-10 and 9e-10, K 2e-9 and
    9e-9, Psi 6e-5 and 9e-6 (mode 1 and -1), relative to their largest
    sizes. The output records the method"""
    pytest.importorskip("jax")
    out = {}
    for method in ("finite-difference", "jax"):
        parameters = get_parameters_for_Scotty("DBS_synthetic")
        parameters.update(
            len_tau=12,
            rtol=1e-7,
            atol=1e-10,
            mode_flag=mode,
            derivative_method=method,
            console_log_level="WARNING",
            output_path=str(tmp_path) + "/",
            output_filename_suffix=f"_{method}",
        )
        dt = beam_me_up(**parameters)
        assert str(dt["inputs"]["derivative_method"].values) == method
        out[method] = dt["solver"].ds
    for name, tolerance in (
        ("q_output_cartesian", 1e-8),
        ("K_output_cartesian", 1e-7),
        ("Psi_3D_output_labframe_cartesian", 1e-3),
    ):
        a = out["finite-difference"][name].values
        b = out["jax"][name].values
        assert a.shape == b.shape, name
        assert np.max(np.abs(a - b)) <= tolerance * np.max(np.abs(a)), name


def test_jax_rejects_unsupported_profile():
    """A density profile with no JAX version (a plain function here) is
    refused with a message naming the profiles that have one and the way out"""
    pytest.importorskip("jax")
    with pytest.raises(
        NotImplementedError, match="does not support the profile.*finite-difference"
    ):
        Hamiltonian(OMEGA, 1, DELTAS, CIRCULAR, lambda psi: 1 - psi, None, "jax")


class _OtherField(CircularFluxSurfaceField):
    """A subclass, whose field the JAX version can't know"""


class _OtherProfile(QuadraticFit):
    """A subclass, whose profile the JAX version can't know"""


_X = np.linspace(-2.1, 2.1, 6)
_ONES = np.ones((6, 6, 6))


@pytest.mark.parametrize(
    "field, density, message",
    [
        (_OtherField(1.5, R_AXIS, A, 0.2), QuadraticFit(1.0, 4.0), "the field _Other"),
        (CIRCULAR, _OtherProfile(1.0, 4.0), "the profile _OtherProfile"),
        (
            InterpolatedField_Cartesian(
                _X, _X, _X, _ONES, _ONES, _ONES, _ONES, "linear"
            ),
            QuadraticFit(1.0, 4.0),
            "cylindrical fields only",
        ),
    ],
    ids=["field-subclass", "profile-subclass", "cartesian-field"],
)
def test_jax_rejects_unsupported_set_ups(field, density, message):
    pytest.importorskip("jax")
    cartesian = isinstance(field, InterpolatedField_Cartesian)
    deltas = np.append(1e-5, DELTAS) if cartesian else DELTAS
    with pytest.raises(NotImplementedError, match=message):
        Hamiltonian(OMEGA, 1, deltas, field, density, None, "jax")


def test_jax_rejects_cartesian_geometry(tmp_path):
    """`beam_me_up` refuses it before anything is solved or JAX is imported"""
    parameters = get_parameters_for_Scotty("DBS_synthetic")
    parameters.update(
        geometry="cartesian", derivative_method="jax", output_path=tmp_path
    )
    with pytest.raises(NotImplementedError, match="geometry='cylindrical' only"):
        beam_me_up(**parameters)


def test_jax_refuses_single_precision():
    """If other code switches JAX's 64-bit mode off after Scotty switched it
    on, the derivatives raise rather than silently lose precision, and so does
    making the parameters, which would stay in single precision"""
    jax = pytest.importorskip("jax")
    _, jx = _pair(CIRCULAR, "quadratic", None, 1)
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(RuntimeError, match="64-bit mode"):
            jx.derivatives(POINTS[0, :3], POINTS[0, 3:])
        with pytest.raises(RuntimeError, match="64-bit mode"):
            _pair(CIRCULAR, "quadratic", None, 1)
    finally:
        jax.config.update("jax_enable_x64", True)


def test_unknown_derivative_method_raises():
    with pytest.raises(ValueError):
        Hamiltonian(OMEGA, 1, DELTAS, CIRCULAR, PROFILES["quadratic"], None, "autodiff")


# K step near an O-mode cut-off, 0.01 degrees off normal incidence
# (DBS_synthetic, O mode, launched at Z = 0, |K| at the cut-off 0.88 /m).
# Measured: with delta_K 0.1 and 0.05, int loc_b dl differs by 1.1e-6, against
# 4.5e-4 at exact normal incidence, where the error goes as the H residual over
# the step.


def _tilted_cutoff_beam(tmp_path, suffix, **overrides):
    parameters = get_parameters_for_Scotty("DBS_synthetic")
    parameters.update(
        mode_flag=1,
        poloidal_launch_angle_Torbeam=0.01,
        toroidal_launch_angle_Torbeam=0.0,
        launch_position=np.array([2.587, 0.0, 0.0]),
        rtol=1e-7,
        atol=1e-10,
        figure_flag=False,
        console_log_level="WARNING",
        output_path=str(tmp_path) + "/",
        output_filename_suffix=suffix,
    )
    parameters.update(overrides)
    return beam_me_up(**parameters)


def _int_loc_b(dt):
    values = dt["diagnostics/dbs"]["int_filterfun_b_dl"].values
    return float(np.real(np.asarray(values).ravel()[-1]))


def test_beam_converged_in_K_step_near_cutoff(tmp_path):
    """Halving the K step from Scotty's default (0.1 /m) changes int loc_b dl
    by less than 1e-5 on a ray whose |K| at the cut-off is above the step.
    Measured: 1.1e-6."""
    ints = []
    for step in (0.1, 0.05):
        dt = _tilted_cutoff_beam(
            tmp_path,
            f"_dK{step}",
            delta_K_R=step,
            delta_K_zeta=step,
            delta_K_Z=step,
        )
        cutoff = int(dt["beam"]["cutoff_index"].values)
        # the regime this test is for: |K| at the cut-off above the step
        assert dt["solver"]["K_output_magnitude"].values[cutoff] > 2 * step
        ints.append(_int_loc_b(dt))
    assert abs(ints[1] - ints[0]) <= 1e-5 * abs(ints[0])


def test_jax_beam_passes_tilted_cutoff(tmp_path):
    """With exact derivatives the beam gets past the cut-off 0.01 degrees off
    normal incidence. At exact normal incidence it stops there with a
    RuntimeError, a documented limitation: Psi_RR has a pole at the cut-off."""
    pytest.importorskip("jax")
    dt = _tilted_cutoff_beam(tmp_path, "_jax", derivative_method="jax")
    tau = dt["solver"]["tau"].values
    cutoff = int(dt["beam"]["cutoff_index"].values)
    assert 0 < cutoff < len(tau) - 1  # the beam continues beyond the cut-off
    assert np.isfinite(_int_loc_b(dt))


def _spline(start, end, order=3):
    psi = np.linspace(start, end, 41)
    return SmoothingSplineFit(1.0, psi, 4.0 * (1.0 - psi**2), order)


@pytest.mark.parametrize(
    "kwargs, refused",
    [
        (dict(density_fit_method=_spline(0.5, 1.0)), "density at poloidal flux 0.5"),
        (dict(density_fit_method=_spline(0.0, 1.0, order=1)), "kink in the density"),
        # The beam turns at 0.448, outside the start of these data
        (dict(density_fit_method=_spline(0.4, 1.0)), None),
        (dict(density_fit_method=_spline(0.5, 1.0), ray_tracing_flag=True), None),
        (
            dict(
                density_fit_method=_spline(0.5, 1.0),
                derivative_method="finite-difference",
            ),
            None,
        ),
        (
            dict(temperature_fit_method=_spline(0.0, 0.8), relativistic_flag=True),
            "temperature at poloidal flux 0.8",
        ),
        (dict(temperature_fit_method=_spline(0.0, 0.8)), None),
    ],
    ids=[
        "density-0.5",
        "density-order-1",
        "density-0.4",
        "ray-only",
        "finite-difference",
        "temperature-0.8",
        "not-relativistic",
    ],
)
def test_jax_refuses_a_beam_that_crossed_a_kink(tmp_path, kwargs, refused):
    """JAX derivatives miss the jump in Psi at a kink, so a run whose beam crossed
    one is refused, but not a beam that stays outside it, a ray-tracing run,
    finite differences, or a kink in a temperature that isn't used"""
    parameters = get_parameters_for_Scotty("DBS_synthetic")
    parameters.update(
        derivative_method="jax",
        len_tau=12,
        dbs_analysis_flag=False,
        console_log_level="WARNING",
        output_path=tmp_path,
    )
    parameters.update(kwargs)
    if parameters["derivative_method"] == "jax":
        pytest.importorskip("jax")
    if refused is None:
        beam_me_up(**parameters)
        return
    with pytest.raises(NotImplementedError, match=refused):
        beam_me_up(**parameters)


@pytest.mark.parametrize(
    "outermost, enter, refused",
    [(1.1, 1.1, True), (0.95, 1.1, False), (1.1, 1.0, False)],
)
def test_jax_kink_where_the_density_starts(outermost, enter, refused):
    """A beam launched in the plasma that leaves it at 1.1 crosses the kink where
    the density starts, at 1. A kink at the plasma's edge isn't crossed, even if
    output points lie outside"""
    params = SimpleNamespace(
        derivative_method="jax",
        poloidal_flux_enter=enter,
        q_output=np.array([[0.7, 0.0, 0.0], [outermost, 0.0, 0.0]]),
    )
    field = SimpleNamespace(polflux=lambda R, zeta, Z: R)
    # 4 (1 - psi), clipped at zero from 1 to the zero point, 1.2
    arguments = params, PolynomialFit(1.2, -4.0, 4.0), None, field
    if refused:
        with pytest.raises(NotImplementedError, match="density at poloidal flux 1,"):
            Parameters.refuse_jax_kink_crossings(*arguments)
    else:
        Parameters.refuse_jax_kink_crossings(*arguments)
