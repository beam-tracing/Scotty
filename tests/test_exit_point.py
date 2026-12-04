"""Integrals along the beam include the end slab, so they converge at second
order in len_tau.

The output `tau` points stop one step short of tau_leave, the `tau` where the
beam leaves the plasma (``endpoint=False``; every output point stays a regular
point of the solve). A trapezoid over the output points alone misses the last
slab, about F_end x dl, so P = ``int_filterfun_all_dl`` converged only as
1/len_tau whenever F was still large at the exit (2.3 % low at len_tau 1002
on one such case). The solver output stores ``tau_leave``, and `dbs_analysis`
adds that slab to every integral, with the integrand
extrapolated linearly, when the ray stopped where it leaves the plasma
(``left_plasma``) rather than at a resonance.
filterfun_p is |e* . C . e|^2 with epsilon - 1 = (Omega_pe/Omega)^2 C, finite as
n_e -> 0, rather than |e* . (epsilon - 1) . e|^2 / n_e^2 set to zero below
n_e = 1e-6.

The case is the DBS_synthetic preset (O-mode), tight tolerances. F at the exit
is 4.4 % of its peak. Without the slab, P at len_tau 201, 401, 801 was
0.7497088, 0.7505060, 0.7509042 (differences in ratio 2.0); with it,
0.7513070, 0.7513037, 0.7513027.
"""

import numpy as np
import pytest

from scotty.beam_me_up import beam_me_up
from scotty.init_bruv import get_parameters_for_Scotty
from scotty.profile_fit import QuadraticFit

LADDER = (201, 401, 801)


@pytest.fixture(scope="module")
def ladder(tmp_path_factory):
    result = {}
    for len_tau in LADDER:
        kwargs = get_parameters_for_Scotty("DBS_synthetic")
        kwargs.update(
            figure_flag=False,
            output_path=str(tmp_path_factory.mktemp(f"len_tau_{len_tau}")) + "/",
            len_tau=len_tau,
            rtol=1e-8,
            atol=1e-11,
        )
        result[len_tau] = beam_me_up(**kwargs)
    return result


def test_beam_ends_inside_F(ladder):
    """The test means something only if F is not small at the exit"""
    F = ladder[LADDER[-1]]["diagnostics/dbs"]["filterfun_all"].values
    assert F[-1] > 0.02 * F.max()


def test_tau_leave_stored(ladder):
    """tau_leave is in the solver output, just beyond the last output point"""
    out = ladder[LADDER[-1]]["solver"]
    tau = out["tau"].values
    tau_leave = float(out["tau_leave"])
    assert tau[-1] < tau_leave < tau[-1] + 1.5 * (tau[-1] - tau[-2])


@pytest.mark.parametrize("mode_flag, relativistic", [(1, False), (-1, True)])
def test_filterfun_p(mode_flag, relativistic):
    """filterfun_p is |e* . (epsilon - 1) . e|^2 / (Omega_pe / Omega)^4 where the
    density is not small, and continues smoothly to the entry point, where the
    density is zero"""
    kwargs = get_parameters_for_Scotty("DBS_synthetic")
    kwargs.update(
        mode_flag=mode_flag, toroidal_launch_angle_Torbeam=5.0, write_output=False
    )
    if relativistic:
        kwargs.update(
            relativistic_flag=True, temperature_fit_method=QuadraticFit(1.0, 3.0)
        )
    dt = beam_me_up(**kwargs)
    beam, filterfun_p = dt["beam"], dt["diagnostics/dbs"]["filterfun_p"].values
    perp, para, g = (beam[f"epsilon_{k}"].values for k in ("perp", "para", "g"))
    e1, e2, e3 = beam["e_hat"].values.T
    # epsilon has -i epsilon_g in its 12-element (see `find_H_Cardano_eigh`)
    quadratic_form = (
        (perp - 1) * (abs(e1) ** 2 + abs(e2) ** 2)
        + (para - 1) * abs(e3) ** 2
        - 2 * np.real(1j * g * np.conj(e1) * e2)
    )
    dense = beam["electron_density"].values > 0.1
    assert dense.sum() > 1000
    expected = quadratic_form**2 / beam["normalised_omega_pe"].values ** 4
    np.testing.assert_allclose(filterfun_p[dense], expected[dense], rtol=1e-9)
    assert beam["electron_density"].values[0] <= 1e-6
    extrapolated = 2 * filterfun_p[1] - filterfun_p[2]
    assert filterfun_p[0] == pytest.approx(extrapolated, rel=1e-4)


def test_ray_tracing_run_has_the_end_slab():
    """A run without the beam has the same ray, so the same filterfun_p integral
    and the same tau_leave"""
    out = {}
    for ray_only in (False, True):
        kwargs = get_parameters_for_Scotty("DBS_synthetic")
        kwargs.update(ray_tracing_flag=ray_only, write_output=False, len_tau=201)
        kwargs.update(rtol=1e-8, atol=1e-11)
        out[ray_only] = beam_me_up(**kwargs)
    ray, beam = out[True], out[False]
    assert float(ray["solver"]["tau_leave"]) == float(beam["solver"]["tau_leave"])
    assert bool(ray["solver"]["left_plasma"])
    assert float(ray["diagnostics/dbs"]["int_filterfun_p_dl"]) == pytest.approx(
        float(beam["diagnostics/dbs"]["int_filterfun_p_dl"]), rel=1e-6
    )


def test_P_converges_at_second_order(ladder):
    P = [float(ladder[n]["diagnostics/dbs"]["int_filterfun_all_dl"]) for n in LADDER]
    ratio = (P[1] - P[0]) / (P[2] - P[1])
    # First order (no end slab) gives 2, second order 4; measured 3.1, as the
    # gaps (3.3e-6, 1.1e-6) are near the solver's tolerance
    assert ratio > 2.5
    # The gap at the finest is small next to the first-order gap, 5.3e-4
    assert abs(P[2] - P[1]) / P[2] < 5e-6


@pytest.mark.parametrize("toroidal_angle", [0.0, 4.0])
def test_vacuum_stretch_has_no_weight(tmp_path, ladder, toroidal_angle):
    """The integrals count only the plasma, from its edge, so a run that traces
    the vacuum too (``vacuum_numerical``) gets the same P, int_filterfun_all_dl,
    as one launched at the edge. They differ by 1.1e-4 (0 degrees) and 9.3e-5
    (4 degrees) at any len_tau. Counting the vacuum gave P = 0.928, not 0.751, and
    counting whole steps only was 6.0e-4 off (both at 0 degrees)"""

    def run(**extra):
        kwargs = get_parameters_for_Scotty("DBS_synthetic")
        kwargs.update(
            figure_flag=False,
            output_path=str(tmp_path) + "/",
            len_tau=LADDER[-1],
            rtol=1e-8,
            atol=1e-11,
            toroidal_launch_angle_Torbeam=toroidal_angle,
            **extra,
        )
        return beam_me_up(**kwargs)["diagnostics/dbs"]

    dbs = run(
        launch_flag="vacuum_numerical",
        Psi_BC_flag=None,
        # JAX derivatives are refused with this launch: they miss the jump in
        # Psi at the density kink at the edge (test_checks.py,
        # test_vacuum_numerical_refuses_jax_derivatives)
        derivative_method="finite-difference",
    )
    P_vacuum = float(dbs["int_filterfun_all_dl"])
    # The vacuum stretch is outside, the end inside
    assert not dbs["in_plasma"].values[: len(dbs["in_plasma"]) // 4].any()
    assert dbs["in_plasma"].values[-1]
    # The arrays are 0 in vacuum
    for name in ("filterfun_p", "filterfun_all"):
        assert not dbs[name].values[~dbs["in_plasma"].values].any()
    if toroidal_angle == 0.0:
        edge = ladder[LADDER[-1]]["diagnostics/dbs"]
    else:
        edge = run()
    P_edge = float(edge["int_filterfun_all_dl"])
    assert abs(P_vacuum - P_edge) / P_edge < 3e-4
    # The step across the edge has a point with no density, where the two modes
    # are degenerate. With any polarisation there, not the limit of the beam's
    # mode, this is 5e-4 off at 4 degrees (1.2e-5 with the limit)
    assert float(dbs["int_filterfun_p_dl"]) == pytest.approx(
        float(edge["int_filterfun_p_dl"]), rel=1e-4
    )


def test_left_plasma_stored(ladder):
    """The DBS_synthetic ray stops where it leaves the plasma, not at a
    resonance, so the end slab is added"""
    assert bool(ladder[LADDER[-1]]["solver"]["left_plasma"])


def test_no_end_slab_at_a_resonance_stop(tmp_path):
    """A ray that stops at the first harmonic of the electron cyclotron
    resonance (as `test_resonance.py::test_fund_1`) did not leave the plasma:
    its integrals are the plasma trapezoid over the output points alone, with
    no end slab toward the resonance"""
    from scotty.diagnostics.dbs import plasma_trapezoid_terms

    kwargs = {
        "geometry": "cylindrical",
        "poloidal_launch_angle_Torbeam": 3,
        "toroidal_launch_angle_Torbeam": 0,
        "launch_freq_GHz": 33,
        "mode_flag": 1,
        "launch_beam_width": 0.04,
        "launch_beam_curvature": -0.25,
        "launch_position": np.array([3, 0, 0]),
        "density_fit_parameters": np.array([1.0]),
        "delta_R": -0.00001,
        "delta_Z": 0.00001,
        "density_fit_method": "quadratic",
        "find_B_method": "analytical",
        "launch_flag": "vacuum_analytic",
        "Psi_BC_flag": "continuous",
        "figure_flag": False,
        "poloidal_flux_enter": 1.0,
        "B_T_axis": 1.5,
        "B_p_a": 0.1,
        "R_axis": 1.5,
        "minor_radius_a": 0.5,
        "output_path": str(tmp_path) + "/",
    }
    dt = beam_me_up(**kwargs)
    solver, dbs = dt["solver"], dt["diagnostics/dbs"]
    assert not bool(solver["left_plasma"])
    assert float(solver["tau_leave"]) > solver["tau"].values[-1]
    assert dbs["in_plasma"].values[-1]
    F = dbs["filterfun_all"].values
    assert F[-1] > 0
    without_slab = np.sum(
        plasma_trapezoid_terms(
            F,
            dt["beam"]["beam_path_length"].values,
            dt["beam"]["polflux"].values,
            float(dt["inputs"]["poloidal_flux_enter"]),
        )
    )
    np.testing.assert_allclose(
        float(dbs["int_filterfun_all_dl"]), without_slab, rtol=1e-12
    )


def test_end_slab_of_a_linear_integrand_is_exact():
    """y = 1 + l on l in [0, 1], all inside, with a slab of 0.25: the
    trapezoid and the linearly extrapolated slab are both exact for a line,
    so the integral is that of y over [0, 1.25]"""
    from scotty.diagnostics.dbs import integral_along_ray

    l = np.linspace(0.0, 1.0, 11)
    total = integral_along_ray(1 + l, l, np.zeros_like(l), 1.0, 0.25)
    np.testing.assert_allclose(total, 1.25 + 1.25**2 / 2, rtol=1e-14)


def test_end_slab_clamped_at_zero():
    """y = 1 - l on l in [0, 0.9], with a slab of 0.3: the line reaches
    -0.2 at the slab's end, which is clamped to 0, so the slab is
    0.5 x (0.1 + 0) x 0.3 = 0.015 (unclamped it would be -0.015)"""
    from scotty.diagnostics.dbs import integral_along_ray

    l = np.linspace(0.0, 0.9, 10)
    total = integral_along_ray(1 - l, l, np.zeros_like(l), 1.0, 0.3)
    np.testing.assert_allclose(total, (0.9 - 0.9**2 / 2) + 0.015, rtol=1e-13)


def test_no_end_slab_when_the_ray_ends_outside():
    """The last point outside the plasma (psi > psi_enter): no slab, only
    the plasma part of the trapezoid (here l <= 0.5, exactly 0.5)"""
    from scotty.diagnostics.dbs import integral_along_ray

    l = np.linspace(0.0, 1.0, 11)
    total = integral_along_ray(np.ones_like(l), l, 0.5 + l, 1.0, 0.25)
    np.testing.assert_allclose(total, 0.5, rtol=1e-14)
    assert integral_along_ray(np.ones_like(l), l, 0.5 + l, 1.0, 0.0) == total


def test_in_plasma_output(ladder):
    """`in_plasma` marks the points inside the plasma (a marker, not the
    integrals' quadrature weights)"""
    d = ladder[LADDER[-1]]["diagnostics/dbs"]
    assert d["in_plasma"].dtype == bool
    assert d["in_plasma"].values[1:].all()


X_EDGE = 0.3137  # off the grids linspace(0, 1, n), n = 41, 81, 161, 321


def _edge_error(n, entry, curved=False):
    """Error of the plasma-only trapezoid of y = exp(x) on [0, 1]. Entry: the
    plasma is x >= X_EDGE; exit: x <= 1 - X_EDGE. psi is linear in x, or
    curved (quadratic, still monotonic) with the same edge."""
    x = np.linspace(0.0, 1.0, n)
    y = np.exp(x)
    from scotty.diagnostics.dbs import plasma_trapezoid_terms

    s = (X_EDGE - x) if entry else (x - (1.0 - X_EDGE))  # > 0 outside
    psi = 1.0 + s + (s * s if curved else 0.0)
    total = np.sum(plasma_trapezoid_terms(y, x, psi, 1.0))
    exact = np.e - np.exp(X_EDGE) if entry else np.exp(1.0 - X_EDGE) - 1.0
    return abs(float(total) - exact)


@pytest.mark.parametrize("entry", [True, False])
def test_plasma_trapezoid_second_order(entry):
    """With the edge off the grid and psi linear, the step across the edge
    counts in part, so the error falls by 4 per halving of the step. A 0/1
    mask (whole steps only) gives ratios 1.0, 2.2 here (2.6 at n 321) and fails."""
    errors = [_edge_error(n, entry) for n in (41, 81, 161)]
    for coarse, fine in zip(errors, errors[1:]):
        assert 3.5 < coarse / fine < 4.5, errors


@pytest.mark.parametrize("entry", [True, False])
def test_plasma_trapezoid_curved_psi_bounded(entry):
    """With psi curved, the edge found by interpolating psi linearly is
    second order only as a bound (the coefficient depends on where the edge
    falls in its step), so check err * n**2 stays bounded rather than a
    ratio. Here err * n**2 is 0.008 to 0.43 (n 41 to 321); a 0/1 mask, first
    order, grows as n."""
    for n in (41, 81, 161, 321):
        err = _edge_error(n, entry, curved=True)
        assert err * n**2 < 1.0, (n, err)


def test_plasma_trapezoid_outside_counts_nothing():
    from scotty.diagnostics.dbs import plasma_trapezoid_terms

    x = np.linspace(0, 1, 11)
    assert np.sum(plasma_trapezoid_terms(np.ones(11), x, x + 2.0, 1.0)) == 0
    np.testing.assert_allclose(
        np.sum(plasma_trapezoid_terms(np.exp(x), x, x, 1.0)),
        np.trapezoid(np.exp(x), x),
    )
