# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
"""The diffrax beam solve (`scotty.jax_beam_solver`): its right-hand side
against the SciPy path's, its failure handling on toy equations, and a whole
beam against the SciPy solve"""

import re

import numpy as np
import pytest
from scipy.integrate import solve_ivp

pytest.importorskip("jax")
pytest.importorskip("diffrax")

import diffrax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from scotty import jax_beam_solver as JB  # noqa: E402
from scotty.beam_me_up import beam_me_up  # noqa: E402
from scotty.beam_solver import (
    beam_tracing,
    d_beam_parameters_d_tau,
    pack_beam_parameters,
)  # noqa: E402
from scotty.hamiltonian import Hamiltonian  # noqa: E402
from scotty.init_bruv import get_parameters_for_Scotty  # noqa: E402
from test_jax_hamiltonian import CASES, DELTAS, OMEGA, POINTS, PROFILES  # noqa: E402

ONES = np.ones(18)


def _random_Psi(rng):
    A = rng.normal(size=(3, 3)) * 3e3 + 1j * rng.normal(size=(3, 3)) * 1e3
    return A + A.T  # complex symmetric, off-diagonals nonzero


@pytest.mark.parametrize("mode", (1, -1))
@pytest.mark.parametrize("field, density, temperature", CASES)
def test_rhs_matches_scipy_path(field, density, temperature, mode):
    """`_beam_rhs` against `d_beam_parameters_d_tau` with the same JAX
    derivatives, at points with K_zeta and the off-diagonal Psi nonzero: the
    same equation, block orientation included, to rounding"""
    h = Hamiltonian(OMEGA, mode, DELTAS, field, PROFILES[density], temperature, "jax")
    rng = np.random.default_rng(7)
    for v in POINTS:
        y = pack_beam_parameters(v[:3], v[3:], _random_Psi(rng))
        expected = d_beam_parameters_d_tau(0.0, y, h)
        got = np.asarray(
            JB._beam_rhs(0.0, jnp.asarray(y), h._jax.params, h._jax.static)
        )
        for block in (slice(0, 3), slice(3, 6), slice(6, 18)):
            scale = np.max(np.abs(expected[block]))
            assert np.max(np.abs(got[block] - expected[block])) <= 1e-12 * scale


# Toy right-hand sides, rhs(t, y, args, static), on the 18-real state


def _decay(t, y, args, static):
    return -y


def _pole(t, y, args, static):
    # y_0' = y_0^2 from y_0 = 1: y_0 = 1 / (1 - t), infinite at t = 1
    return jnp.zeros_like(y).at[0].set(y[0] ** 2)


def _nan_beyond(t, y, args, static):
    return jnp.where(t > args, jnp.nan, -y)


_calls = []


def _counting(t, y, args, static):
    jax.debug.callback(lambda: _calls.append(1))
    # stiff enough at the start to make the controller reject steps
    return -y * (1 + 200 * jnp.exp(-50 * t))


def _y0():
    y0 = np.zeros(18)
    y0[0] = 1.0
    y0[3] = 2.0
    return y0


def test_decay_solved():
    ts = np.linspace(0, 2, 11)
    status, nfev, duration, tau, ys = JB.integrate(
        _decay, None, None, _y0(), ONES, 2.0, ts, 1e-10, 1e-13
    )
    assert status == 0 and ys.shape == (11, 18)
    np.testing.assert_allclose(ys[:, 0], np.exp(-ts), rtol=1e-8)
    np.testing.assert_array_equal(tau, ts)


def test_nfev_counts_evaluations():
    """nfev = 6 steps + 1, which is short by one for each rejected try of the
    first step (each evaluates all seven stages, one more than counted)"""
    _calls.clear()
    ts = np.linspace(0, 3, 9)
    status, nfev, *_ = JB.integrate(
        _counting, "counting", None, _y0(), ONES, 3.0, ts, 1e-8, 1e-11
    )
    jax.effects_barrier()
    calls = len(_calls)
    rejected = int(
        JB._jit_solve(
            _counting,
            "counting",
            JB.MAX_STEPS,
            JB._PID,
            jnp.asarray(_y0()),
            jnp.ones(18),
            3.0,
            jnp.asarray(np.concatenate([ts, np.full(JB._padded_size(9) - 9, 3.0)])),
            1e-8,
            1e-11,
            10 * float(np.spacing(3.0)),
            None,
        )[3]
    )
    assert rejected > 0
    assert 0 <= calls - nfev <= rejected


def test_rejections_happen_in_count_test():
    # the count test is meant to include rejected steps
    z0 = jnp.asarray(_y0())
    out = JB._jit_solve(
        _counting,
        "counting2",
        JB.MAX_STEPS,
        JB._PID,
        z0,
        jnp.ones(18),
        3.0,
        jnp.linspace(0, 3, 16),
        1e-8,
        1e-11,
        1e-14,
        None,
    )
    assert int(out[3]) > 0


def _failure_message(excinfo):
    m = re.search(
        r"failed at tau = (\S+) of (\S+) \((\d+) of (\d+) points\), last at q = \[([^\]]*)\]",
        str(excinfo.value),
    )
    assert m, str(excinfo.value)
    return (
        float(m.group(1)),
        int(m.group(3)),
        int(m.group(4)),
        np.array(m.group(5).split(), float),
    )


def test_pole_raises_with_points_reached():
    ts = np.linspace(0, 2, 21)  # the pole is at t = 1
    with pytest.raises(RuntimeError, match="Beam solver failed") as excinfo:
        JB.integrate(_pole, None, None, _y0(), ONES, 2.0, ts, 1e-8, 1e-11)
    tau_reached, reached, n, q_last = _failure_message(excinfo)
    # As SciPy's RK45, which also saves the point at the pole itself (11 of 21)
    # before failing just past it
    assert n == 21 and reached in (10, 11) and tau_reached <= 1
    assert tau_reached == pytest.approx(ts[reached - 1])
    if tau_reached < 1:
        assert q_last[0] == pytest.approx(1 / (1 - tau_reached), rel=1e-5)
    else:
        assert np.isfinite(q_last[0]) and q_last[0] > 1e6


def test_nan_beyond_tau_raises():
    ts = np.linspace(0, 1, 11)
    with pytest.raises(RuntimeError, match="minimum step size") as excinfo:
        JB.integrate(_nan_beyond, None, 0.55, _y0(), ONES, 1.0, ts, 1e-8, 1e-11)
    tau_reached, reached, n, q_last = _failure_message(excinfo)
    assert reached == 6 and tau_reached == pytest.approx(0.5)
    assert q_last[0] == pytest.approx(np.exp(-0.5), rel=1e-6)


def test_max_steps_raises():
    with pytest.raises(RuntimeError, match="took more than 5 steps") as excinfo:
        JB.integrate(
            _decay,
            None,
            None,
            _y0(),
            ONES,
            50.0,
            np.linspace(0, 50, 11),
            1e-12,
            1e-15,
            max_steps=5,
        )
    _, reached, n, _ = _failure_message(excinfo)
    assert reached < n


@pytest.mark.parametrize("t1, ts", ((0.0, np.zeros(1)), (1.0, np.zeros(0))))
def test_nothing_to_solve_raises(t1, ts):
    with pytest.raises(RuntimeError, match="no output points"):
        JB.integrate(_decay, None, None, _y0(), ONES, t1, ts, 1e-8, 1e-11)


def test_beam_without_output_points_raises():
    q, K, Psi, h = _steered_start("jax")
    with pytest.raises(RuntimeError, match=r"no output points \(tau_leave = 1.0\)"):
        JB.beam_tracing_diffrax(1.0, np.zeros(0), q, K, Psi, h, 1e-4, 1e-7)


def _oscillate(t, y, args, static):
    return jnp.concatenate([y[9:], -y[:9]])


@pytest.mark.parametrize(
    "rtol, atol, scale", ((1e-13, 1e-7, 100.0), (1e-6, 1e-13, 1.0))
)
def test_each_tolerance_means_what_it_does_in_scipy(rtol, atol, scale):
    """With only atol (on y / scale) or only rtol setting the step, the solve
    takes about as many evaluations as SciPy's RK45 with the same tolerances
    (measured: 1.23 and 0.92 times). A factor of 1000 in the tolerance that
    matters changes the count about fourfold"""
    ts = np.linspace(0, 30, 4)
    nfev = JB.integrate(
        _oscillate, None, None, np.ones(18), np.full(18, scale), 30.0, ts, rtol, atol
    )[1]
    expected = solve_ivp(
        lambda t, y: np.concatenate([y[9:], -y[:9]]),
        (0, 30),
        np.ones(18),
        rtol=rtol,
        atol=np.full(18, atol * scale),
    ).nfev
    assert 0.7 <= nfev / expected <= 1.5


def _steered_start(derivative_method):
    """q, K and Psi (K and Psi both with scales other than 1) and the
    Hamiltonian of one test case"""
    field, density, temperature = CASES[0]
    h = Hamiltonian(
        OMEGA, -1, DELTAS, field, PROFILES[density], temperature, derivative_method
    )
    return POINTS[0][:3], POINTS[0][3:], _random_Psi(np.random.default_rng(3)), h


class _Captured(Exception):
    pass


def test_tolerances_are_scipys(monkeypatch):
    """The two beam solves hand their solvers the same start, rtol and
    absolute tolerance per component (diffrax's atol applies to y / scale)"""
    q, K, Psi, h = _steered_start("jax")
    got = {}

    def scipy_solver(fun, t_span, y0, **kwargs):
        got["scipy"] = dict(y0=y0, rtol=kwargs["rtol"], atol=kwargs["atol"])
        raise _Captured

    def diffrax_solver(
        rhs, static, max_steps, pid, z0, scale, t1, ts, rtol, atol, *rest
    ):
        got["diffrax"] = dict(y0=z0 * scale, rtol=rtol, atol=atol * scale)
        raise _Captured

    monkeypatch.setattr("scotty.beam_solver.solve_ivp", scipy_solver)
    monkeypatch.setattr(JB, "_jit_solve", diffrax_solver)
    for solve in (beam_tracing, JB.beam_tracing_diffrax):
        with pytest.raises(_Captured):
            solve(1.0, np.linspace(0, 1, 5), q, K, Psi, h, 3e-5, 2e-8)
    # q, K and Psi have different absolute tolerances here
    assert len(np.unique(got["scipy"]["atol"])) == 3
    assert got["scipy"]["rtol"] == got["diffrax"]["rtol"] == 3e-5
    for name in ("y0", "atol"):
        np.testing.assert_allclose(got["diffrax"][name], got["scipy"][name], rtol=1e-14)


def test_needs_a_hamiltonian_with_jax_derivatives():
    q, K, Psi, h = _steered_start("finite-difference")
    with pytest.raises(ValueError, match="needs a Hamiltonian made with"):
        JB.beam_tracing_diffrax(1.0, np.linspace(0, 1, 5), q, K, Psi, h, 1e-4, 1e-7)


@pytest.mark.parametrize("mode", (1, -1))
def test_diffrax_beam_matches_scipy(tmp_path, monkeypatch, mode):
    """A whole beam (DBS_synthetic) with the diffrax ray and beam solves against
    SciPy's, both with JAX derivatives at a tight tolerance: the same output
    points, ray and beam to the solvers' tolerance, and the method saved. Both
    diffrax solves run when asked for, and only then"""
    import scotty.jax_ray_solver as JR

    solves = []

    def count(module, name):
        solve = getattr(module, name)

        def counted(*args, **kwargs):
            solves.append((method, name))
            return solve(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    count(JR, "ray_solve_diffrax")
    count(JB, "beam_tracing_diffrax")
    out = {}
    for method in ("scipy", "diffrax"):
        parameters = get_parameters_for_Scotty("DBS_synthetic")
        parameters.update(
            len_tau=40,
            rtol=1e-9,
            atol=1e-12,
            mode_flag=mode,
            derivative_method="jax",
            solver_method=method,
            console_log_level="WARNING",
            output_path=str(tmp_path) + "/",
            output_filename_suffix=f"_{method}",
        )
        out[method] = beam_me_up(**parameters)
    assert solves == [
        ("diffrax", "ray_solve_diffrax"),
        ("diffrax", "beam_tracing_diffrax"),
    ]
    assert str(out["diffrax"]["inputs"].ds["solver_method"].values) == "diffrax"
    a, b = (out[m]["solver"].ds for m in ("scipy", "diffrax"))
    for name, tolerance in (
        ("tau", 1e-8),
        ("q_output_cartesian", 1e-8),
        ("K_output_cartesian", 1e-7),
        ("Psi_3D_output_labframe_cartesian", 1e-5),
    ):
        assert a[name].shape == b[name].shape, name
        x, y = a[name].values, b[name].values
        assert np.max(np.abs(x - y)) <= tolerance * np.max(np.abs(x)), name


def test_diffrax_beam_ends_inside_the_plasma(monkeypatch):
    """The beam solve ends at the last output point, inside the plasma edge, and
    the output points stay on the dispersion relation. With an end at tau_leave
    the last step of this beam crosses the kink in the density at the edge, and
    the last points are off by more than rtol"""
    integrate, solve = JB.integrate, JB.beam_tracing_diffrax
    tau_leave, ends = [], []

    def kept(**kwargs):
        tau_leave.append(kwargs["tau_leave"])
        return solve(**kwargs)

    def ending_at(choose):
        def solver(rhs, static, params, y0, scale, t1, ts, rtol, atol):
            ends.append((t1, ts[-1]))
            t1 = choose(t1)
            return integrate(rhs, static, params, y0, scale, t1, ts, rtol, atol)

        return solver

    def largest_H(choose):
        monkeypatch.setattr(JB, "integrate", ending_at(choose))
        parameters = get_parameters_for_Scotty("DBS_synthetic")
        parameters.update(
            rtol=1e-3,
            mode_flag=-1,
            toroidal_launch_angle_Torbeam=10.0,
            derivative_method="jax",
            solver_method="diffrax",
            console_log_level="WARNING",
            write_output=False,
        )
        return np.max(np.abs(beam_me_up(**parameters)["beam"].ds["H_Booker"].values))

    monkeypatch.setattr(JB, "beam_tracing_diffrax", kept)
    assert largest_H(lambda t1: t1) < 1e-5
    assert ends[0][0] == ends[0][1] < tau_leave[0]
    assert largest_H(lambda t1: tau_leave[-1]) > 1e-3


def test_nonfinite_output_on_success_raises(monkeypatch):
    """A solve that reports success with a non-finite output raises (the guard
    after the failure branch)"""

    def fake(rhs, static, max_steps, pid, z0, scale, t1, ts, *rest):
        ys = jnp.ones((len(ts), 18)).at[3, 0].set(jnp.inf)
        return ys, diffrax.RESULTS.successful, 5, 0

    monkeypatch.setattr(JB, "_jit_solve", fake)
    with pytest.raises(
        RuntimeError, match="reported success but its output is not finite at 1 of 9"
    ):
        JB.integrate(
            _decay, None, None, _y0(), ONES, 1.0, np.linspace(0, 1, 9), 1e-8, 1e-11
        )
