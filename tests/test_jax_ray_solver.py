# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
"""The diffrax ray solve (`scotty.jax_ray_solver`): its event values and
right-hand side against the SciPy path's, SciPy's event rules on toy
equations, every way the solve ends, and whole rays and beams against the
SciPy solve"""

import inspect

import numpy as np
import pytest
from scipy import constants
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

pytest.importorskip("jax")
pytest.importorskip("diffrax")

import diffrax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from scotty import jax_ray_solver as JR  # noqa: E402
from scotty.beam_me_up import beam_me_up  # noqa: E402
from scotty.geometry import CircularFluxSurfaceField  # noqa: E402
from scotty.hamiltonian import Hamiltonian  # noqa: E402
from scotty.init_bruv import get_parameters_for_Scotty  # noqa: E402
from scotty.profile_fit import LinearFit, TanhFit  # noqa: E402
from scotty.ray_solver import (  # noqa: E402
    _UPPER_HYBRID_MARGIN,
    _find_UH_ratio,
    _find_gyro_ratio,
    d_ray_parameters_d_tau,
    make_solver_events,
    ray_tracing,
)
from test_jax_hamiltonian import CASES, DELTAS, OMEGA, POINTS, PROFILES  # noqa: E402


def _args(h, psi_enter, side):
    field = h.field
    box = [
        min(field.R_coord),
        max(field.R_coord),
        min(field.Z_coord),
        max(field.Z_coord),
    ]
    return {
        "ham": h._jax.params,
        "psi_enter": jnp.asarray(psi_enter),
        "box": jnp.asarray(np.array(box, float)),
        "upper_hybrid_side": jnp.asarray(side),
        "upper_hybrid_margin": jnp.asarray(_UPPER_HYBRID_MARGIN),
        "continue_profiles": jnp.asarray(False),
    }


@pytest.mark.parametrize("side", (1.0, -1.0))
@pytest.mark.parametrize("mode", (1, -1))
@pytest.mark.parametrize("field, density, temperature", CASES)
def test_event_values_match_scipy_events(field, density, temperature, mode, side):
    """`_event_values` against `make_solver_events` at points with K_zeta
    nonzero, with and without a temperature (the relativistic mass): the same
    values to rounding, but ``leave_simulation``, whose sign only is SciPy's
    (see the module); and the right-hand side against
    `d_ray_parameters_d_tau` with the same JAX derivatives"""
    h = Hamiltonian(OMEGA, mode, DELTAS, field, PROFILES[density], temperature, "jax")
    psi_enter = 0.9
    events = make_solver_events(
        psi_enter, OMEGA, field, X_mode=True, upper_hybrid_side=side
    )
    args = _args(h, psi_enter, side)
    # The points, and one outside the grid box for leave_simulation's sign
    outside = np.array([max(field.R_coord) + 0.05, 0.0, 0.0, 600.0, 250.0, -400.0])
    for y in (*POINTS, outside):
        got = np.asarray(JR._event_values(jnp.asarray(y), args, h._jax.static))
        for j, name in enumerate(JR.EVENT_NAMES):
            expected = events[name](0.0, y, h)
            if name == "leave_simulation":
                assert np.sign(got[j]) == expected, name
            else:
                assert abs(got[j] - expected) <= 1e-12 * max(1.0, abs(expected)), name
        if y is outside:
            continue
        rhs = np.asarray(JR._ray_rhs(jnp.asarray(y), args, h._jax.static))
        expected = d_ray_parameters_d_tau(0.0, y, h)
        for block in (slice(0, 3), slice(3, 6)):
            scale = np.max(np.abs(expected[block]))
            assert np.max(np.abs(rhs[block] - expected[block])) <= 1e-12 * scale


def test_event_settings_match_scipy():
    """The directions and terminal flags are those of `make_solver_events`"""
    events = make_solver_events(
        0.9, OMEGA, CASES[0][0], X_mode=True, upper_hybrid_side=1.0
    )
    for name in JR.EVENT_NAMES:
        assert JR.DIRECTIONS[name] == events[name].direction, name
        assert JR.TERMINAL[name] == events[name].terminal, name


# Toy equations, rhs(y, args, static) and cond(y, args, static), on a state of
# six: y_0 = t (y_0' = 1), y_1 = exp(-t). With a constant step of 0.25, the
# step ends are known, and so is where each condition crosses zero


def _clock(y, args, static):
    return jnp.zeros_like(y).at[0].set(1.0).at[1].set(-y[1])


def _clock_nan(y, args, static):
    # The right-hand side is NaN beyond t = args["t_nan"]
    return jnp.where(y[0] > args["t_nan"], jnp.nan, _clock(y, args, static))


def _levels(y, args, static):
    # One condition per level: t - level
    return y[0] - args["levels"]


def _levels_nan(y, args, static):
    # As `_levels`, with the first condition NaN beyond t = args["t_nan"]
    values = y[0] - args["levels"]
    return values.at[0].set(jnp.where(y[0] > args["t_nan"], jnp.nan, values[0]))


def _toy(
    levels,
    directions,
    terminal,
    rhs=_clock,
    cond=_levels,
    tau_max=2.0,
    step=0.25,
    **extra,
):
    y0 = np.zeros(6)
    y0[1] = 1.0
    args = {"levels": jnp.asarray(np.asarray(levels, float)), **extra}
    return JR.solve_with_events(
        rhs,
        cond,
        None,
        args,
        y0,
        [f"e{j}" for j in range(len(levels))],
        directions,
        terminal,
        1e-8,
        1e-11,
        tau_max,
        controller=None if step is None else diffrax.ConstantStepSize(),
        dt0=step,
    )


def test_event_at_a_step_end():
    """A terminal event at a step end (t = 0.5): the ray stops there. Dopri5's
    clock reaches 0.4999999999999999 at the second step end, so the condition
    is -1e-16 there and the root is found in the next step, at its start
    (brentq gives 0.5): hence 0.5 twice in ``t``, the step start and the stop.
    SciPy's rule for a value exactly zero at a step end (g_new >= 0) is
    tested in `test_scan_events_rules`"""
    out = _toy([0.5], [1.0], [True])
    assert out["status"] == 1
    assert list(out["t_events"]["e0"]) == [0.5]
    np.testing.assert_array_equal(out["t"], [0.0, 0.25, 0.5, 0.5])
    np.testing.assert_allclose(
        out["y_events"]["e0"][0, :2], [0.5, np.exp(-0.5)], rtol=1e-6
    )


def test_earliest_terminal_event_in_a_step_wins():
    """Two terminal layers in one step (0.5 to 0.75): the earlier in tau stops
    the ray, whatever the order of the events (diffrax's own rule takes the
    first listed), and the later one is not recorded"""
    out = _toy([0.7, 0.6], [1.0, 1.0], [True, True])
    assert list(out["t_events"]["e0"]) == []
    assert out["t_events"]["e1"] == pytest.approx([0.6], abs=1e-12)
    assert out["t"][-1] == pytest.approx(0.6, abs=1e-12)
    np.testing.assert_allclose(out["sol"](0.6)[:2], [0.6, np.exp(-0.6)], rtol=1e-6)


def test_non_terminal_events_recorded_up_to_the_stop():
    """A non-terminal event (as leave_LCFS) is recorded in earlier steps and
    in the stopping step before the terminal root, but not after it"""
    out = _toy([0.3, 0.55, 0.6, 0.7], [1.0, 1.0, 1.0, 1.0], [False, False, True, False])
    assert out["t_events"]["e0"] == pytest.approx([0.3], abs=1e-12)
    assert out["t_events"]["e1"] == pytest.approx([0.55], abs=1e-12)
    assert out["t_events"]["e2"] == pytest.approx([0.6], abs=1e-12)
    assert list(out["t_events"]["e3"]) == []
    assert out["y_events"]["e3"].shape == (0, 6)


def test_directions():
    """A crossing against an event's direction doesn't fire it: t - 0.3 goes
    up, so direction -1 ignores it, and 0.4 - t (as -(t - 0.4)) goes down"""
    out = _toy([0.3, 0.6], [-1.0, 0.0], [True, True])
    assert list(out["t_events"]["e0"]) == []
    assert out["t_events"]["e1"] == pytest.approx([0.6], abs=1e-12)


def _below(y, args, static):
    # One condition per level: level - y[1] (y[1] = exp(-t) falling through it)
    return args["levels"] - y[1]


def _last_step_toy(resolve=True, rhs=_clock, stop=0.6, second=None):
    """One step of 1 from t = 0, in which y[1] = exp(-t) falls through
    exp(-stop): terminal, and the stop. With ``second``, another event, not
    terminal, where it falls through exp(-second)"""
    y0 = np.zeros(6)
    y0[1] = 1.0
    stops = [stop] if second is None else [stop, second]
    return JR.solve_with_events(
        rhs,
        _below,
        None,
        {"levels": jnp.exp(-jnp.asarray(stops))},
        y0,
        ["e0", "e1"][: len(stops)],
        [1.0, 1.0][: len(stops)],
        [True, False][: len(stops)],
        1e-10,
        1e-13,
        2.0,
        controller=diffrax.ConstantStepSize(),
        dt0=1.0,
        resolve_last_step=("e0",) if resolve else (),
    )


def test_last_step_solved_again(caplog):
    """The dense output inside a long step is off by 1e-5 or more, and the root
    placed on it by 1e-3. The step solved again ends within 1e-6 of the event (the
    square of 1e-3, after one Newton step), and the dense output follows the
    solution to the solver's tolerance"""
    with caplog.at_level("WARNING", logger="scotty.jax_ray_solver"):
        plain, out = _last_step_toy(resolve=False), _last_step_toy()
    assert caplog.text == ""
    assert plain["last_step_resolved"] is None
    assert abs(plain["t"][-1] - 0.6) > 5e-4
    assert abs(plain["sol"](0.3)[1] - np.exp(-0.3)) > 1e-5
    resolved = out["last_step_resolved"]
    assert resolved["message"] == "successful"
    assert resolved["tau_placed"] == plain["t"][-1]
    assert out["t"][-1] == resolved["tau_end"] == pytest.approx(0.6, abs=1e-6)
    assert out["stop"] == "e0" and list(out["t_events"]["e0"]) == [out["t"][-1]]
    taus = np.linspace(0.0, out["t"][-1], 7)
    np.testing.assert_allclose(out["sol"](taus)[1], np.exp(-taus), rtol=1e-8)
    np.testing.assert_allclose(out["y_events"]["e0"][0, :2], [0.6, np.exp(-0.6)], 1e-6)
    # The step ends are the re-solve's, from the step's start
    assert out["t"][0] == 0.0 and len(out["t"]) > 3
    assert np.all(np.diff(out["t"]) > 0)


def test_other_roots_past_the_re_solved_end_are_moved_onto_it():
    """An event that is not terminal just before the stop, on the first solve:
    the re-solve ends before the root placed for it, which is moved onto the
    end, inside the dense output"""
    plain = _last_step_toy(resolve=False, stop=0.9, second=0.9 - 1e-7)
    out = _last_step_toy(stop=0.9, second=0.9 - 1e-7)
    assert len(plain["t_events"]["e1"]) == 1
    assert out["t"][-1] < plain["t_events"]["e1"][0] < plain["t"][-1]
    assert list(out["t_events"]["e1"]) == [out["t"][-1]]
    assert np.all(np.isfinite(out["y_events"]["e1"]))


def test_re_solve_failed_by_diffrax_keeps_the_first_solve(monkeypatch, caplog):
    """A re-solve that diffrax ends early, at its largest number of steps: it is
    reported and not used, and the output is the first solve's"""
    plain = _last_step_toy(resolve=False)
    monkeypatch.setattr(JR, "MAX_RESOLVE_STEPS", 2)
    with caplog.at_level("WARNING", logger="scotty.jax_ray_solver"):
        out = _last_step_toy()
    assert "could not be solved again" in caplog.text
    assert out["last_step_resolved"]["message"] != "successful"
    assert out["nfev"] == plain["nfev"] + out["last_step_resolved"]["nfev"]
    np.testing.assert_array_equal(out["t"], plain["t"])
    np.testing.assert_array_equal(out["t_events"]["e0"], plain["t_events"]["e0"])
    taus = np.linspace(0.0, out["t"][-1], 13)
    np.testing.assert_array_equal(out["sol"](taus), plain["sol"](taus))


@pytest.mark.parametrize("what", ("second re-solve fails", "no rate", "NaN"))
def test_first_re_solve_kept(monkeypatch, caplog, what):
    """Where the second re-solve fails, or the Newton step before it is infinite
    or NaN, the first re-solve, to the placed root, is kept"""
    if what == "second re-solve fails":
        resolve_last_step, calls = JR._resolve_last_step, []

        def second_fails(*a, **k):
            calls.append(1)
            tail, ys, report = resolve_last_step(*a, **k)
            if len(calls) == 1:
                return tail, ys, report
            return None, ys, dict(report, message="made to fail")

        monkeypatch.setattr(JR, "_resolve_last_step", second_fails)
    else:
        value = np.array([1e-6 if what == "no rate" else np.nan])
        monkeypatch.setattr(JR, "_cond_and_rate", lambda *a: (value, np.zeros(1)))
    with caplog.at_level("WARNING", logger="scotty.jax_ray_solver"):
        out = _last_step_toy()
    if what == "second re-solve fails":
        assert "made to fail" in caplog.text
    else:
        assert caplog.text == ""
    resolved = out["last_step_resolved"]
    assert out["t"][-1] == resolved["tau_end"] == resolved["tau_placed"]
    taus = np.linspace(0.0, out["t"][-1], 7)
    np.testing.assert_allclose(out["sol"](taus)[1], np.exp(-taus), rtol=1e-8)


def test_no_re_solve_for_a_root_at_the_step_start():
    """The event at a step end (t = 0.5, as `test_event_at_a_step_end`) is
    found at the start of the next step, so the last step's span to it is
    zero: there is nothing to solve again, and the ray stops at 0.5 with no
    re-solve and no extra evaluations. It rests on rounding: the clock
    reaches 0.4999999999999999 at the second step's end, so the root is
    placed at the third step's start. A diffrax or XLA that rounds the other
    way would put the root at the second step's end and the test would no
    longer reach the guard on a zero span (the t assert then fails)"""
    y0 = np.zeros(6)
    y0[1] = 1.0
    out = JR.solve_with_events(
        _clock,
        _levels,
        None,
        {"levels": jnp.asarray([0.5])},
        y0,
        ["e0"],
        [1.0],
        [True],
        1e-8,
        1e-11,
        2.0,
        controller=diffrax.ConstantStepSize(),
        dt0=0.25,
        resolve_last_step=("e0",),
    )
    assert out["last_step_resolved"] is None
    np.testing.assert_array_equal(out["t"], [0.0, 0.25, 0.5, 0.5])
    assert out["nfev"] == 6 * out["num_steps"] + 1


_CALLS = []


def _clock_counted(y, args, static):
    # `_clock`, recording each evaluation
    jax.debug.callback(lambda t: _CALLS.append(np.size(t)), y[0])
    return _clock(y, args, static)


def test_nfev_counts_every_evaluation():
    """``nfev`` against a count of the right-hand side's evaluations. The
    re-solves' first step is the whole span, which is rejected; diffrax 0.7
    would then evaluate the first stage again on each rejected try before the
    first accepted step, which 6 * num_steps + 1 does not count. The solver
    hands diffrax that stage, so the counts agree"""
    _CALLS.clear()
    out = _last_step_toy(rhs=_clock_counted)
    jax.effects_barrier()
    assert out["nfev"] == sum(_CALLS) > 6 * out["num_steps"] + 1


@pytest.mark.parametrize("name", sorted(PROFILES))
def test_profiles_continued_past_the_edge(name):
    """Past the edge, the continued profile is the tangent line there, from the
    plasma side; at the edge and inside, it is the profile, with its gradient
    (at the edge itself, where a launch can be, as just inside). A profile that
    has ended inside the edge is left as it is"""
    from scotty.jax_hamiltonian import _profile, _profile_spec

    static, p = _profile_spec(PROFILES[name])
    p = jax.tree_util.tree_map(jnp.asarray, p)
    psi_0 = float(p["psi_0"])
    for edge in (psi_0, 0.95 * psi_0, 1.1 * psi_0):
        edge = jnp.asarray(edge)
        f = lambda x: _profile(static, p, x, edge)  # noqa: E731
        g = lambda x: JR._continued_profile(static, p, x, edge)  # noqa: E731
        for x in (0.3 * edge, 0.999 * edge, edge):
            assert float(g(x)) == float(f(x))
            np.testing.assert_allclose(jax.grad(g)(x), jax.grad(f)(x), rtol=1e-12)
        x = 1.05 * edge
        if edge > psi_0:
            assert g(x) == 0 and jax.grad(g)(x) == 0
            continue
        slope = float(jax.grad(f)(edge))
        np.testing.assert_allclose(g(x), f(edge) + slope * (x - edge), rtol=1e-12)
        np.testing.assert_allclose(jax.grad(g)(x), slope, rtol=1e-12)


def test_adaptive_steps_place_the_root():
    """With the adaptive controller (the default), the root is placed on the
    dense output to brentq's tolerance"""
    out = _toy([1.234], [1.0], [True], step=None)
    assert out["t_events"]["e0"] == pytest.approx([1.234], abs=1e-12)
    assert out["num_steps"] >= 1


def _straight(y, args, static):
    # y_0 = t and nothing else, so the error estimate sets no limit on the step
    return jnp.zeros_like(y).at[0].set(1.0)


def test_no_step_longer_than_the_largest():
    out = _toy([3000.0], [1.0], [True], rhs=_straight, tau_max=1e4, step=None)
    assert out["t"][-1] == pytest.approx(3000.0)
    assert np.diff(out["t"]).max() == pytest.approx(JR.MAX_STEP)


def test_tau_max_reached_raises_status_0():
    with pytest.raises(RuntimeError, match="Ray has not left plasma/simulation region"):
        _toy([5.0], [1.0], [True])


def test_max_steps_raises_status_minus_1():
    with pytest.raises(
        RuntimeError, match="Integration step failed.*took more than 3 steps"
    ):
        y0 = np.zeros(6)
        y0[1] = 1.0
        JR.solve_with_events(
            _clock,
            _levels,
            None,
            {"levels": jnp.asarray([5.0])},
            y0,
            ["e0"],
            [1.0],
            [True],
            1e-8,
            1e-11,
            10.0,
            max_steps=3,
            controller=diffrax.ConstantStepSize(),
            dt0=0.25,
        )


def test_nan_rhs_raises_status_minus_1():
    """A right-hand side that turns NaN (as off the grid) fails as SciPy's
    status -1, with diffrax's reason and where"""
    with pytest.raises(RuntimeError, match="Integration step failed") as excinfo:
        _toy([5.0], [1.0], [True], rhs=_clock_nan, step=None, t_nan=jnp.asarray(0.5))
    assert "at tau = 0.5" in str(excinfo.value)


def test_nan_condition_is_never_active():
    """A condition that turns NaN fires nowhere, as in SciPy (its comparisons
    are false), and doesn't stop the solve: a later terminal event still
    stops the ray. The first condition (t - 0.9) is NaN beyond t = 0.5"""
    for step in (0.25, None):
        out = _toy(
            [0.9, 1.2],
            [1.0, 1.0],
            [True, True],
            cond=_levels_nan,
            step=step,
            t_nan=jnp.asarray(0.5),
        )
        assert list(out["t_events"]["e0"]) == []
        assert out["t_events"]["e1"] == pytest.approx([1.2], abs=1e-12)


def test_nan_condition_with_direction_0_fails():
    """A condition with direction 0 that turns NaN stops the solve with
    status -1: diffrax's own terminal check sees it as a crossing. Here
    diffrax departs from SciPy, which ignores the NaN. The resonance events
    have direction 0, so a resonance condition that turns NaN ends a diffrax
    solve where SciPy's carries on"""
    with pytest.raises(RuntimeError, match="Integration step failed"):
        _toy(
            [0.9, 1.2],
            [0.0, 1.0],
            [True, True],
            cond=_levels_nan,
            t_nan=jnp.asarray(0.5),
        )


def test_scan_events_rules():
    """`scan_events` alone: SciPy's crossing rule, including a value that
    touches zero and stays there, active in every step it touches, as in
    SciPy's ``find_active_events``"""
    ts = np.array([0.0, 1.0, 2.0, 3.0])
    gs = np.array([[-1.0], [0.0], [0.0], [1.0]])
    k, tau, roots = JR.scan_events(
        ts, gs, [1.0], [True], lambda t, j: np.interp(t, ts, gs[:, j])
    )
    # SciPy's rule: (g <= 0) & (g_new >= 0), first in the step 0 to 1
    assert (k, tau, roots) == (1, 1.0, [[1.0]])
    k, tau, roots = JR.scan_events(
        ts, gs, [1.0], [False], lambda t, j: np.interp(t, ts, gs[:, j])
    )
    assert k is None and roots == [[1.0, 1.0, 2.0]]


# Whole rays


def _upper_hybrid_case():
    """An X-mode ray in the circular field that heads into the upper hybrid
    layer: launched inside the plasma at omega_pe^2 / omega^2 = 1 and
    omega_ce / omega = 0.6 on the outboard midplane (between the upper hybrid
    layer and the L cut-off, as in test_resonance_upper_hybrid.py, whose field
    is Cartesian), K along +R on the X-mode's root (mode_flag -1, n = 1 there),
    down the density gradient. B falls as 1 / R, so omega_ce / omega stays
    above 0.5 up to the layer (0.565 there)"""
    B_axis, R_axis, a = 1.5, 1.5, 0.5
    field = CircularFluxSurfaceField(B_axis, R_axis, a, 0.2)
    psi_launch = 0.25
    R_launch = R_axis + a * np.sqrt(psi_launch)
    omega = constants.e * B_axis * R_axis / R_launch / (constants.m_e * 0.6)
    n_cutoff = constants.epsilon_0 * constants.m_e * omega**2 / constants.e**2 / 1e19
    h = Hamiltonian(
        omega,
        -1,
        DELTAS,
        field,
        LinearFit(1.0, n_cutoff / (1 - psi_launch)),
        None,
        "jax",
    )
    q = np.array([R_launch, 0.0, 0.02])
    k0 = omega / constants.c
    k = brentq(lambda k: h(q, np.array([k, 0.0, 0.0])), 0.5 * k0, 1.5 * k0)
    return h, q, np.array([k, 0.0, 0.0])


@pytest.mark.parametrize("flag", ("stop", "raise"))
def test_upper_hybrid_stop_matches_scipy(flag):
    """The X-mode case stops at (or raises at) the upper hybrid event in both
    solvers, at the same tau to the tolerances. Measured 2026-11-29: tau
    44.3457, agreeing to 3e-11 at rtol 1e-8"""
    h, q, K = _upper_hybrid_case()
    assert _find_UH_ratio(q, h.angular_frequency, h.field, h) > 1 + _UPPER_HYBRID_MARGIN
    out = {}
    for method in ("scipy", "diffrax"):
        call = lambda: ray_tracing(  # noqa: E731
            q,
            K,
            1.0,
            h,
            True,
            1e-8,
            1e-11,
            102,
            upper_hybrid_flag=flag,
            X_mode=True,
            solver_method=method,
        )
        if flag == "raise":
            with pytest.raises(RuntimeError, match="upper hybrid") as excinfo:
                call()
            out[method] = float(str(excinfo.value).split("tau = ")[1].split(",")[0])
        else:
            status, _, _, tau, _, _, qK = call()
            assert status == 1
            out[method] = tau
            UH_end = _find_UH_ratio(qK[:3, -2], h.angular_frequency, h.field, h)
            assert 1 + _UPPER_HYBRID_MARGIN < UH_end < 1.05, method
    if flag == "raise":
        assert out["diffrax"] == pytest.approx(out["scipy"], rel=1e-8)
    else:
        assert out["diffrax"].shape == out["scipy"].shape
        np.testing.assert_allclose(out["diffrax"], out["scipy"], rtol=1e-8)


_CIRCULAR = (1.5, 1.5, 0.5, 0.2)  # B_T_axis, R_axis, a, B_p_a


def _root_K(h, q, direction, k0):
    """K along ``direction`` on the Hamiltonian's root, between 0.3 and 1.7 k0"""
    direction = np.asarray(direction, float)
    return brentq(lambda k: h(q, k * direction), 0.3 * k0, 1.7 * k0) * direction


def _both_solvers(h, q, K, psi_enter, X_mode, rtol=1e-6, **flags):
    """ray_tracing with each solver at rtol 1e-8: both stop (status 1) at the
    same output points, to ``rtol`` of tau_end. Returns SciPy's (tau, qK)"""
    out = {}
    for method in ("scipy", "diffrax"):
        status, _, _, tau, _, _, qK = ray_tracing(
            q,
            K,
            psi_enter,
            h,
            True,
            1e-8,
            1e-11,
            102,
            X_mode=X_mode,
            solver_method=method,
            **flags,
        )
        assert status == 1, method
        out[method] = tau, qK
    (tau_s, qK_s), (tau_d, qK_d) = out["scipy"], out["diffrax"]
    assert tau_d.shape == tau_s.shape
    assert np.max(np.abs(tau_d - tau_s)) <= rtol * tau_s[-1]
    return tau_s, qK_s


@pytest.mark.parametrize("direction", ([1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]))
@pytest.mark.parametrize("mode", (1, -1))
def test_leave_simulation_matches_scipy(mode, direction):
    """A grid smaller than the plasma (grid_buffer_factor 0.8): a ray from
    near the axis, at 130 GHz (above the second harmonic everywhere on the
    grid), leaves the grid through each edge before it leaves the plasma, in
    both modes. Measured 2026-11-29: tau agrees to 1.6e-7 of tau_end at worst
    (X-mode, inboard), as SciPy places the root of its +-1 condition"""
    field = CircularFluxSurfaceField(*_CIRCULAR, grid_buffer_factor=0.8)
    omega = 2 * np.pi * 130e9
    h = Hamiltonian(omega, mode, DELTAS, field, LinearFit(1.0, 1.0), None, "jax")
    q = np.array([1.51, 0.0, 0.01])
    tau, qK = _both_solvers(
        h, q, _root_K(h, q, direction, omega / constants.c), 0.9, mode == -1
    )
    # The last point, about 0.004 m from the edge; without leave_simulation
    # the ray ends about 0.065 m from it
    R, Z = qK[0, -1], qK[2, -1]
    edge = 1.5 + 0.4 * direction[0] if direction[0] else 0.4 * direction[2]
    assert abs((R if direction[0] else Z) - edge) < 0.01


def test_O_mode_through_the_upper_hybrid_layer_matches_scipy():
    """An O-mode ray (no upper hybrid event) launched at omega_ce / omega =
    0.8 and omega_pe^2 / omega^2 = 0.2, where omega_UH / omega = 0.92, heading inward: it
    crosses the upper hybrid layer and stops short of the first harmonic in
    both solvers. Measured 2026-11-29: tau agrees to 2e-9 of tau_end"""
    field = CircularFluxSurfaceField(*_CIRCULAR)
    R_launch = 1.9
    psi_launch = ((R_launch - 1.5) / 0.5) ** 2
    omega = constants.e * 1.5 * 1.5 / R_launch / (constants.m_e * 0.8)
    n_cutoff = constants.epsilon_0 * constants.m_e * omega**2 / constants.e**2 / 1e19
    h = Hamiltonian(
        omega,
        1,
        DELTAS,
        field,
        LinearFit(1.0, 0.2 * n_cutoff / (1 - psi_launch)),
        None,
        "jax",
    )
    q = np.array([R_launch, 0.0, 0.0])
    assert _find_UH_ratio(q, omega, field, h) < 1
    tau, qK = _both_solvers(
        h, q, _root_K(h, q, [-1, 0, 0], omega / constants.c), 0.9, False, rtol=1e-8
    )
    assert _find_UH_ratio(qK[:3, -2], omega, field, h) > 1
    assert 0.99 < _find_gyro_ratio(qK[:3, -2], omega, field, h) < 1


def test_X_mode_through_the_second_harmonic_matches_scipy():
    """An X-mode ray that is let through the second harmonic (from omega_ce /
    omega = 0.42 to above 0.6) and leaves the plasma on the far side. The second
    harmonic's event is then not among the ray's, which has the upper hybrid's in
    its place: each has to be looked up by its name. The stop agrees to 8e-10 of
    tau_end, but the output point at the smallest |K|, a flat minimum, only to
    1e-6"""
    field = CircularFluxSurfaceField(*_CIRCULAR)
    q = np.array([1.9, 0.0, 0.02])
    omega = constants.e * field.magnitude(*q) / (constants.m_e * 0.42)
    n_cutoff = constants.epsilon_0 * constants.m_e * omega**2 / constants.e**2 / 1e19
    h = Hamiltonian(
        omega, -1, DELTAS, field, LinearFit(1.0, 0.15 * n_cutoff), None, "jax"
    )
    K = _root_K(h, q, [-1, 0, 0], omega / constants.c)
    tau, qK = _both_solvers(h, q, K, 0.9, True, 1e-5, second_harmonic_flag="pass")
    assert _find_gyro_ratio(qK[:3, -1], omega, field, h) > 0.6


def test_upper_hybrid_from_below_matches_scipy():
    """An X-mode ray that starts where omega_UH < omega, at low density near the
    first harmonic: it stops `_UPPER_HYBRID_MARGIN` below the upper hybrid layer,
    and not above it, as a ray that starts above does"""
    field = CircularFluxSurfaceField(*_CIRCULAR)
    q = np.array([1.9, 0.0, 0.0])
    omega = constants.e * field.magnitude(*q) / (constants.m_e * 0.95)
    n_cutoff = constants.epsilon_0 * constants.m_e * omega**2 / constants.e**2 / 1e19
    h = Hamiltonian(
        omega, -1, DELTAS, field, LinearFit(1.0, 0.01 * n_cutoff), None, "jax"
    )
    K = _root_K(h, q, [-1, 0, 0], omega / constants.c)
    assert _find_UH_ratio(q, omega, field, h) < 0.96
    tau, qK = _both_solvers(h, q, K, 0.9, True, rtol=1e-7)
    # The output points are evenly spaced, and the next one would be the stop
    stop = 2 * qK[:3, -1] - qK[:3, -2]
    UH_ratio = _find_UH_ratio(stop, omega, field, h)
    assert UH_ratio == pytest.approx(1 - _UPPER_HYBRID_MARGIN, abs=1e-3)


def test_first_harmonic_from_within_its_margin_matches_scipy():
    """An O-mode ray that starts 5e-4 below the first harmonic in omega_ce /
    omega, on the inboard side, turns at its cut-off and comes back to the same
    layer. It starts within the margin of 1e-3, so where the output stops has to
    be searched for from the solver's last step outside the margin, not from the
    launch: each solver has to hand over its step ends, not only the first"""
    field = CircularFluxSurfaceField(*_CIRCULAR)
    q = np.array([1.1, 0.0, -0.02])
    omega = constants.e * field.magnitude(*q) / (constants.m_e * (1 - 5e-4))
    n_cutoff = constants.epsilon_0 * constants.m_e * omega**2 / constants.e**2 / 1e19
    h = Hamiltonian(
        omega, 1, DELTAS, field, LinearFit(1.0, 1.5 * n_cutoff), None, "jax"
    )
    tau, qK = _both_solvers(
        h, q, _root_K(h, q, [1, 0, 0], omega / constants.c), 0.9, False, rtol=1e-7
    )
    assert qK[0].max() > 1.2 and qK[3, -1] < 0
    # The output points are evenly spaced, and the next one would be the stop:
    # extrapolated from the last three
    stop = 3 * qK[:3, -1] - 3 * qK[:3, -2] + qK[:3, -3]
    assert _find_gyro_ratio(stop, omega, field, h) == pytest.approx(1 - 1e-3, abs=2e-5)


def test_leave_LCFS_before_leave_plasma_matches_scipy():
    """psi_enter 1.2, beyond the last closed flux surface: the ray crosses
    leave_LCFS (not terminal) and stops at leave_plasma, in both solvers.
    Measured 2026-11-29: tau agrees to 8e-9 of tau_end"""
    field = CircularFluxSurfaceField(*_CIRCULAR, grid_buffer_factor=1.4)
    omega = 2 * np.pi * 130e9
    h = Hamiltonian(omega, 1, DELTAS, field, LinearFit(1.0, 1.0), None, "jax")
    q = np.array([1.8, 0.0, 0.02])
    K = _root_K(h, q, [1, 0, 0], omega / constants.c)
    tau, qK = _both_solvers(h, q, K, 1.2, False, rtol=1e-7)
    assert 1.0 < field.polflux(*qK[:3, -2]) < 1.2
    # ray_tracing ends at leave_plasma whether or not leave_LCFS was seen, so
    # check diffrax records leave_LCFS, before leave_plasma
    t_events = JR.ray_solve_diffrax(
        q,
        K,
        1.2,
        h,
        1e-8,
        1e-11,
        1e5,
        ["leave_plasma", "leave_LCFS", "leave_simulation"],
        None,
        0.0,
    )["t_events"]
    assert len(t_events["leave_LCFS"]) == 1 and len(t_events["leave_plasma"]) == 1
    assert t_events["leave_LCFS"][0] < t_events["leave_plasma"][0]
    assert len(t_events["leave_simulation"]) == 0


def _clock_oscillators(y, args, static):
    return jnp.array([1.0, y[2], -y[1], y[4], -y[3], 0.0])


@pytest.mark.parametrize("rtol, atol", ((1e-13, 1e-6), (1e-6, 1e-13)))
def test_each_tolerance_means_what_it_does_in_scipy(rtol, atol):
    """With only atol or only rtol setting the step, the solve takes about as
    many evaluations as SciPy's RK45 with the same tolerances (measured:
    1.18 and 0.93 times). A factor of 1000 in the tolerance that matters
    changes the count about fourfold"""
    # Of size 100, so that swapping the two tolerances changes the step too
    y0 = np.array([0.0, 100.0, 0.0, 100.0, 0.0, 0.0])
    nfev = JR.solve_with_events(
        _clock_oscillators,
        _levels,
        None,
        {"levels": jnp.asarray([30.0])},
        y0,
        ["e0"],
        [1.0],
        [True],
        rtol,
        atol,
        40.0,
    )["nfev"]
    expected = solve_ivp(
        lambda t, y: [1.0, y[2], -y[1], y[4], -y[3], 0.0],
        (0, 40),
        y0,
        rtol=rtol,
        atol=atol,
        events=_at_30,
    ).nfev
    assert 0.7 <= nfev / expected <= 1.5


def _at_30(t, y):
    return y[0] - 30.0


_at_30.terminal = True


@pytest.mark.parametrize(
    "frequency, angle", ((55e9, 5.0), (55e9, 2.0), (52.485e9, 4.0))
)
def test_shallow_X_mode_below_the_first_harmonic_leaves(frequency, angle):
    """X-mode rays below the first harmonic (the Hamiltonian's root +1 there),
    started on the plasma edge a few degrees from its tangent. Their refractive
    index rises with density, so a density continued past the edge, and so
    negative, would bend them back into the plasma within a step, and they would
    stop at two or three times the right tau"""
    field = CircularFluxSurfaceField(3.0, 1.5, 0.5, 0.4)
    omega = 2 * np.pi * frequency
    h = Hamiltonian(omega, 1, DELTAS, field, TanhFit(1.0, 4.0, -10.0), None, "jax")
    q = np.array([2.0 - 5e-14, 0.0, 0.0])
    assert _find_gyro_ratio(q, omega, field, h) > 1
    angle = np.radians(angle)
    K = omega / constants.c * np.array([-np.sin(angle), 0.0, np.cos(angle)])
    tau = {}
    for method, rtol in (("scipy", 1e-9), ("diffrax", 1e-4)):
        tau[method] = ray_tracing(
            q,
            K,
            1.0,
            h,
            True,
            rtol,
            rtol * 1e-3,
            102,
            X_mode=True,
            solver_method=method,
        )[3][-1]
    assert tau["diffrax"] == pytest.approx(tau["scipy"], rel=1e-2)


def test_ray_from_outside_the_plasma_matches_scipy():
    """A ray that starts in vacuum, at poloidal flux 1.1, and goes in through the
    density's start: it needs the density as it is there, zero, and not continued
    past the edge"""
    field = CircularFluxSurfaceField(*_CIRCULAR, grid_buffer_factor=1.4)
    omega = 2 * np.pi * 130e9
    h = Hamiltonian(omega, 1, DELTAS, field, LinearFit(1.0, 3.0), None, "jax")
    q = np.array([1.5 + 0.5 * np.sqrt(1.1), 0.0, 0.02])
    K = np.array([-omega / constants.c, 0.0, 0.0])
    assert h.field.polflux(*q) > 1.09
    tau, qK = _both_solvers(h, q, K, 1.0, False, rtol=1e-6)
    assert field.polflux(*qK[:3, len(tau) // 2]) < 0.5


class _Captured(Exception):
    pass


def _edge_and_vacuum_rays():
    # An O-mode ray from the plasma edge, and one from vacuum outside it
    field = CircularFluxSurfaceField(1.5, 1.5, 0.5, 0.2, grid_buffer_factor=1.4)
    omega = 2 * np.pi * 130e9
    h = Hamiltonian(omega, 1, DELTAS, field, LinearFit(1.0, 3.0), None, "jax")
    K = np.array([-omega / constants.c, 0.0, 0.0])
    return [
        (np.array([1.5 + 0.5 * np.sqrt(psi), 0.0, 0.0]), K, h, None)
        for psi in (1.0, 1.1)
    ]


def _shallow_O_and_X_rays():
    # Below the first harmonic, an O-mode ray (the Hamiltonian's root -1 there)
    # and an X-mode ray above the upper hybrid layer, from the edge at 4 and 5
    # degrees from its tangent
    field = CircularFluxSurfaceField(3.0, 1.5, 0.5, 0.4)
    omega = 2 * np.pi * 55e9
    q = np.array([2.0 - 5e-14, 0.0, 0.0])
    density = TanhFit(1.0, 4.0, -10.0)
    rays = []
    for mode, side, degrees in ((-1, None, 4.0), (1, 1.0, 5.0)):
        angle = np.radians(degrees)
        K = omega / constants.c * np.array([-np.sin(angle), 0.0, np.cos(angle)])
        h = Hamiltonian(omega, mode, DELTAS, field, density, None, "jax")
        rays.append((q, K, h, side))
    return rays


@pytest.mark.parametrize("rays", (_edge_and_vacuum_rays, _shallow_O_and_X_rays))
def test_which_rays_have_continued_profiles(monkeypatch, rays):
    """Of each two rays, the first has the profiles continued past the plasma
    edge, and the second, which starts outside the edge or would be turned back
    by them, has the profiles as they are (`JR.ray_solve_diffrax`). Both leave
    the plasma"""
    continued = []
    solve = JR._solve

    def spy(*arguments):
        continued.append(bool(arguments[-1]["continue_profiles"]))
        return solve(*arguments)

    monkeypatch.setattr(JR, "_solve", spy)
    for q, K, h, side in rays():
        out = JR.ray_solve_diffrax(
            q, K, 1.0, h, 1e-6, 1e-9, 1e5, ["leave_plasma"], side, 0.0
        )
        assert out["stop"] == "leave_plasma"
    assert continued == [True, False]


def test_tolerances_are_scipys(monkeypatch):
    """The two ray solves hand their solvers the same start, rtol, atol,
    tau_max and largest step"""
    h = Hamiltonian(
        OMEGA, 1, DELTAS, CASES[0][0], PROFILES[CASES[0][1]], CASES[0][2], "jax"
    )
    q, K = POINTS[0][:3], POINTS[0][3:]
    got = {}

    def scipy_solver(fun, t_span, y0, rtol, atol, **kwargs):
        got["scipy"] = [*y0, rtol, atol, t_span[1]]
        assert kwargs["max_step"] == JR.MAX_STEP
        raise _Captured

    def diffrax_solver(*args):
        # As `_solve`'s arguments: ..., y0, tau_max, rtol, atol, dtmin, args
        y0, tau_max, rtol, atol = args[-6:-2]
        got["diffrax"] = [*y0, rtol, atol, tau_max]
        raise _Captured

    monkeypatch.setattr("scotty.ray_solver.solve_ivp", scipy_solver)
    monkeypatch.setattr(JR, "_solve", diffrax_solver)
    for method in ("scipy", "diffrax"):
        with pytest.raises(_Captured):
            ray_tracing(
                q,
                K,
                1.0,
                h,
                False,
                3e-5,
                2e-8,
                10,
                tau_max=3e4,
                X_mode=False,
                solver_method=method,
            )
    assert got["scipy"][-3:] == [3e-5, 2e-8, 3e4]
    np.testing.assert_array_equal(got["diffrax"], got["scipy"])


def test_needs_jax_hamiltonian():
    h = Hamiltonian(
        OMEGA, 1, DELTAS, CASES[0][0], PROFILES["quadratic"], None, "finite-difference"
    )
    with pytest.raises(
        ValueError, match="needs a Hamiltonian made with derivative_method='jax'"
    ):
        JR.ray_solve_diffrax(
            POINTS[0][:3],
            POINTS[0][3:],
            1.0,
            h,
            1e-8,
            1e-11,
            1e5,
            ["leave_plasma"],
            None,
            0.0,
        )


@pytest.mark.parametrize("mode", (1, -1))
def test_diffrax_ray_matches_scipy(tmp_path, monkeypatch, mode):
    """DBS_synthetic, ray only, with the diffrax solve against SciPy's, both with
    JAX derivatives, at a tight tolerance: the same output points and the same ray
    to the solvers' tolerance, and the method saved. The diffrax ray solve runs
    when asked for, and only then. `test_diffrax_beam_matches_scipy` is the same
    for a beam"""
    solves = []
    solve = JR.ray_solve_diffrax

    def counted(*args, **kwargs):
        solves.append(method)
        return solve(*args, **kwargs)

    monkeypatch.setattr(JR, "ray_solve_diffrax", counted)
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
            ray_tracing_flag=True,
            figure_flag=False,
            console_log_level="WARNING",
            output_path=str(tmp_path) + "/",
            output_filename_suffix=f"_{method}",
        )
        out[method] = beam_me_up(**parameters)
    assert solves == ["diffrax"]
    assert str(out["diffrax"]["inputs"].ds["solver_method"].values) == "diffrax"
    a, b = (out[m]["solver"].ds for m in ("scipy", "diffrax"))
    names = [("tau", 1e-8), ("q_output_cartesian", 1e-8), ("K_output_cartesian", 1e-7)]
    for name, tolerance in names:
        assert name in a, name
        assert a[name].shape == b[name].shape, name
        x, y = a[name].values, b[name].values
        assert np.max(np.abs(x - y)) <= tolerance * np.max(np.abs(x)), name


@pytest.mark.parametrize("enter", (None, 0.95, 0.99))
@pytest.mark.parametrize("mode", (1, -1))
def test_dbs_ray_end(monkeypatch, tmp_path, mode, enter):
    """The end of DBS_synthetic's ray, with the plasma's edge at the density's
    start (None) and inside it, where the density is cut off
    (``Psi_BC_flag="discontinuous"``): where the ray stops, and K there, against
    SciPy's solve at rtol 1e-11, at three tolerances. The bounds are about three
    times the largest of the six cases. At rtol 1e-4, the default, both are to be
    no worse than SciPy's"""
    import scotty.ray_solver as RS

    kept = {}
    solve_ivp, solve_diffrax = RS.solve_ivp, JR.ray_solve_diffrax

    def keep_scipy(*a, **k):
        kept["scipy"] = a, k
        return solve_ivp(*a, **k)

    def keep_diffrax(*a, **k):
        kept["diffrax"] = a, k
        return solve_diffrax(*a, **k)

    monkeypatch.setattr(RS, "solve_ivp", keep_scipy)
    monkeypatch.setattr(JR, "ray_solve_diffrax", keep_diffrax)
    parameters = get_parameters_for_Scotty("DBS_synthetic")
    parameters.update(
        mode_flag=mode,
        derivative_method="jax",
        ray_tracing_flag=True,
        figure_flag=False,
        console_log_level="WARNING",
        output_path=str(tmp_path) + "/",
    )
    if enter is not None:
        parameters.update(poloidal_flux_enter=enter, Psi_BC_flag="discontinuous")
    for method in ("scipy", "diffrax"):
        beam_me_up(**dict(parameters, solver_method=method))

    a, k = kept["scipy"]
    reference = solve_ivp(*a, **dict(k, rtol=1e-11, atol=1e-14))
    tau_end = reference.t[-1]

    def errors(sol, end):
        tau = min(end, tau_end)
        K, K_reference = sol(tau)[3:], reference.sol(tau)[3:]
        dK = np.max(np.abs(K - K_reference)) / np.max(np.abs(K_reference))
        return abs(end - tau_end) / tau_end, dK

    bind = inspect.signature(solve_diffrax).bind
    arguments = bind(*kept["diffrax"][0], **kept["diffrax"][1]).arguments
    for rtol, dtau_max, dK_max in (
        (1e-4, 5e-7, 1e-3 if mode == 1 else 1e-6),
        (1e-6, 7e-8, 1e-6),
        (1e-8, 2e-9, 2.5e-9),
    ):
        out = solve_diffrax(**dict(arguments, rtol=rtol, atol=rtol * 1e-3))
        assert out["stop"] == "leave_plasma"
        dtau, dK = errors(out["sol"], out["t"][-1])
        assert dtau < dtau_max and dK < dK_max, (rtol, dtau, dK)
        if rtol == 1e-4:
            scipy = solve_ivp(*a, **dict(k, rtol=rtol, atol=rtol * 1e-3))
            dtau_scipy, dK_scipy = errors(scipy.sol, scipy.t[-1])
            assert dtau <= dtau_scipy and dK <= dK_scipy
