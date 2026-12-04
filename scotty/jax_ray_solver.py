# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
r"""The ray solve of `scotty.ray_solver.ray_tracing` with the ODE solver of
`diffrax <https://docs.kidger.site/diffrax/>`_, compiled by JAX, instead of
SciPy's ``solve_ivp``.

This is optional, and is used with ``beam_me_up(..., derivative_method="jax",
solver_method="diffrax")``. It needs the packages jax and diffrax, which
Scotty's extra ``jax`` installs (``pip install scotty-beam-tracing[jax]``,
on Python 3.11 or later).

The equations (dq/dtau = dH/dK, dK/dtau = -dH/dq), the tolerances and the
largest step (500) are those of the SciPy solve, and the method is
Dormand--Prince 5(4), as RK45, with the step-size controller of
`scotty.jax_beam_solver`. The two solvers take different steps, so they agree
to within their tolerances, not to rounding.

The events are SciPy's (`scotty.ray_solver.make_solver_events`), with the
same rules, worked out in two parts:

1. diffrax finds the first step in which a terminal condition changes sign
   (with SciPy's direction for each) and stops at the end of that step,
   keeping every step end and the dense output. diffrax's own rules differ
   from SciPy's: of several conditions in one step it reports the first in its
   list rather than the earliest in ``tau``, and its up-crossing needs the new
   value to be > 0 where SciPy's needs >= 0. So its stop is used only as the
   end of the solve.
2. Python then redoes what ``solve_ivp`` does at the end of every step, on the
   saved step ends (`scan_events`): SciPy's crossing rule for every event
   (``leave_LCFS``, which is not terminal, included), each root placed by
   ``brentq`` on the dense output with SciPy's tolerances, and the solve ended
   at the first step with a terminal event, keeping only the roots up to the
   first terminal one in that step. This gives SciPy's ``t_events`` and
   ``y_events`` up to the interpolant, so the rest of `ray_tracing` is the
   same for both solvers.
3. If the solve stopped at the plasma edge (``leave_plasma``), the step in
   which the edge falls is solved again from its start, ending on the edge
   (`_end_on_event`), and the dense output from the step's start on comes
   from that solve.

The density has a kink where it starts, which a step across the plasma edge
would fit with one polynomial on both sides. The ray stops there, so nothing
of it lies past the edge. In the ray's equations, the density and the
temperature past the edge are therefore continued along their tangent lines
at the edge (`_continued_profile`), so that the last step sees no kink. This is
not done for the X-mode above the upper hybrid layer, which it could turn back
below the first harmonic (see `ray_solve_diffrax`). The events use the profiles as they are.

``leave_simulation`` is here the signed distance to the field's (R, Z) grid
box, positive inside, rather than SciPy's +1 inside and -1 outside: zero on
the same boundary, with the same sign on each side, but continuous, so that
its root is placed by the interpolant (SciPy places it to within ``brentq``'s
tolerance of the step where the sign flips). ``reach_K_min`` is not included:
`ray_tracing` does not use its result (the cut-off comes from minimising
``|K|``).

The solve is one compiled function, module-level, with the field, profiles
and tolerances as its arguments, so it compiles once per kind of set-up and
set of events. The first solve of a process includes the compile (seconds).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import constants
from scipy.optimize import brentq

try:
    import diffrax
    import equinox as eqx
except ImportError as error:  # pragma: no cover - exercised without diffrax
    raise ImportError(
        "solver_method='diffrax' needs the optional package diffrax, which "
        "Scotty's extra 'jax' installs on Python 3.11 or later "
        "(pip install scotty-beam-tracing[jax]); "
        "Scotty's default, solver_method='scipy', does not"
    ) from error

# Imported before any array is made: it switches on JAX's 64-bit mode
from scotty.jax_hamiltonian import (
    _H,
    _field_RZ,
    _padded_size,
    _profile,
)  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from scotty.jax_beam_solver import _PID, _failure  # noqa: E402

log = logging.getLogger(__name__)

# The events in the order of `_event_values`, and SciPy's settings for them
# (`scotty.ray_solver.make_solver_events`): direction +1 fires from - to +, -1
# from + to -, 0 either way
EVENT_NAMES = (
    "leave_plasma",
    "leave_LCFS",
    "leave_simulation",
    "first_harmonic",
    "second_harmonic",
    "upper_hybrid",
)
DIRECTIONS = {
    "leave_plasma": 1.0,
    "leave_LCFS": 1.0,
    "leave_simulation": -1.0,
    "first_harmonic": 0.0,
    "second_harmonic": 0.0,
    "upper_hybrid": 0.0,
}
TERMINAL = {name: name != "leave_LCFS" for name in EVENT_NAMES}

# The terminal events whose step is solved again, ending on the event (see the
# module). The dense output inside a long last step is less accurate than its
# end, and both the stop and the last output points are taken from it
RESOLVE_LAST_STEP = ("leave_plasma",)

# How far past the edge, in poloidal flux, a ray may start and still have the
# profiles continued past the edge: the launch position is on the edge to
# within rounding
START_MARGIN = 1e-9

# The largest step in tau, as SciPy's `max_step=500` in `ray_tracing`
MAX_STEP = 500.0

# The steps diffrax may try (accepted and rejected). Its saved steps and dense
# output are allocated up front, about 500 B a step, so this is not a loose
# guard as in `scotty.jax_beam_solver`. The longest ray solve we have seen
# took 345 steps (a spherical-tokamak ray at rtol 1e-10; DBS_synthetic O and X
# 147 and 138), and 2**13 is about 24 times that, at about 4 MB a ray
MAX_STEPS = 2**13

# The steps a re-solve of the last step may try (`_resolve_last_step`): it
# spans one step of the first solve, at the same tolerances
MAX_RESOLVE_STEPS = 2**8

# SciPy's tolerance for placing an event (`scipy.integrate._ivp.ivp`)
_EPS = np.finfo(float).eps

STATUS_0_MESSAGE = (
    "Ray has not left plasma/simulation region; increase `tau_max` or choose "
    "different initial conditions"
)
STATUS_MINUS_1_MESSAGE = (
    "Integration step failed. Check that (i) ray does not leave interpolation "
    "region; and (ii) density interpolation is not negative"
)


##################################################
#
# THE EVENT FUNCTIONS AND THE RIGHT-HAND SIDE
#
##################################################


def _event_values(y, args, static):
    """The values of the event functions of `EVENT_NAMES` at the state ``y`` =
    (R, zeta, Z, K_R, K_zeta, K_Z), as those of `make_solver_events` (but
    ``leave_simulation``: see the module), an array of six. ``args`` holds the
    Hamiltonian's parameters (``"ham"``, from
    `scotty.jax_hamiltonian.JaxDerivatives`), the poloidal flux where the ray
    entered the plasma (``"psi_enter"``), the field's grid box (``"box"``:
    R_min, R_max, Z_min, Z_max), the side of the upper hybrid layer the ray
    starts on (``"upper_hybrid_side"``, +1 or -1; any value for the O-mode)
    and the upper hybrid margin (``"upper_hybrid_margin"``)"""
    _, density_static, temperature_static = static
    field_static = static[0]
    p = args["ham"]
    R, Z = y[0], y[2]
    B, psi = _field_RZ(field_static, p["field"], R, Z)
    B_magnitude = jnp.sqrt(B[0] ** 2 + B[1] ** 2 + B[2] ** 2)
    m_e = constants.m_e
    if temperature_static[0] != "none":
        # `scotty.fun_general.find_electron_mass`: the relativistic correction
        T_e = _profile(temperature_static, p["temperature"], psi, p["psi_enter"])
        m_e = (1 + T_e * 4.892e-3) * constants.m_e
    omega = p["omega"]
    # `find_normalised_gyro_ang_freq` and `find_normalised_plasma_ang_freq`
    gyro_ratio = constants.e * B_magnitude / (m_e * omega)
    n_e = _profile(density_static, p["density"], psi, p["psi_enter"])
    plasma_ratio = (
        constants.e * jnp.sqrt(n_e * 1e19 / (constants.epsilon_0 * m_e))
    ) / omega
    UH_ratio = jnp.sqrt(gyro_ratio**2 + plasma_ratio**2)
    box = args["box"]
    distance_inside = jnp.minimum(
        jnp.minimum(R - box[0], box[1] - R), jnp.minimum(Z - box[2], box[3] - Z)
    )
    return jnp.stack(
        [
            psi - args["psi_enter"],
            psi - 1.0,
            distance_inside,
            gyro_ratio - 1,
            gyro_ratio - 0.5,
            args["upper_hybrid_side"] * (UH_ratio - 1) - args["upper_hybrid_margin"],
        ]
    )


def _continued_profile(static, p, psi, psi_edge):
    """`scotty.jax_hamiltonian._profile`, continued past ``psi_edge`` along its
    tangent line there, taken from the plasma side, so that neither the value
    nor the gradient jumps at the edge. A profile whose zero point is inside
    ``psi_edge`` is zero there already, and is left as it is"""
    inside = (psi <= psi_edge) | (psi_edge > p["psi_0"])
    # Not jnp.minimum, whose derivative is a half where the two are equal, as
    # they can be at the launch position
    value = _profile(static, p, jnp.where(inside, psi, psi_edge), psi_edge)
    edge_value, edge_slope = jax.jvp(
        lambda x: _profile(static, p, x, psi_edge),
        (psi_edge,),
        (jnp.ones_like(psi_edge),),
    )
    return jnp.where(inside, value, edge_value + edge_slope * (psi - psi_edge))


def _ray_rhs(y, args, static):
    """dq/dtau = dH/dK and dK/dtau = -dH/dq, with H's gradient over (q, K) from
    `scotty.jax_hamiltonian` (as `scotty.ray_solver.d_ray_parameters_d_tau`),
    and the profiles continued past the edge if ``args["continue_profiles"]``"""

    def profile(profile_static, p, psi, psi_enter):
        return jnp.where(
            args["continue_profiles"],
            _continued_profile(profile_static, p, psi, psi_enter),
            _profile(profile_static, p, psi, psi_enter),
        )

    gradient = jax.grad(_H)(y, args["ham"], static, profile)
    return jnp.concatenate([gradient[3:], -gradient[:3]])


class _Selected(eqx.Module):
    """The values ``indices`` of ``cond(y, args, static)``. An equinox module
    with static fields, so that two with the same ``cond`` and ``indices`` are
    equal and share compiled code"""

    cond: Callable = eqx.field(static=True)
    indices: Tuple[int, ...] = eqx.field(static=True)

    def __call__(self, y, args, static):
        values = self.cond(y, args, static)
        return jnp.stack([values[i] for i in self.indices])


##################################################
#
# THE COMPILED SOLVE
#
##################################################

_DIFFRAX_DIRECTION = {1.0: True, -1.0: False, 0.0: None}


@eqx.filter_jit
def _solve(
    rhs,
    cond,
    static,
    terminal,
    directions,
    controller,
    dt0,
    pid,
    max_steps,
    y0,
    t1,
    rtol,
    atol,
    dtmin,
    args,
):
    """dy/dt = rhs(y, args, static) from t = 0 to t1, stopped by diffrax at the
    end of the first step in which a terminal condition, ``cond(y, args,
    static)[j]`` for j in ``terminal``, crosses zero in its direction (+1, -1
    or 0, in ``directions``). ``controller`` is None for the PI controller of
    `scotty.jax_beam_solver` (with ``pid``, ``rtol``, ``atol``, the largest
    step `MAX_STEP` and ``dtmin``, and ``dt0`` None), or another diffrax
    step-size controller, with its first step ``dt0`` (for tests). Everything
    but the arrays is static. Returns the saved step ends (t = 0 first, inf
    after the last), the states there, the dense output, the result and the
    step counts"""

    def term(t, y, a):
        del t
        return rhs(y, a, static)

    if controller is None:
        controller = diffrax.PIDController(
            rtol=rtol,
            atol=atol,
            pcoeff=pid[0],
            icoeff=pid[1],
            dtmax=MAX_STEP,
            dtmin=dtmin,
            force_dtmin=False,
        )

    def condition(j):
        def cond_fn(t, y, a, **kwargs):
            del t, kwargs
            return cond(y, a, static)[j]

        return cond_fn

    event = diffrax.Event(
        tuple(condition(j) for j in terminal),
        root_finder=None,
        direction=tuple(_DIFFRAX_DIRECTION[d] for d in directions),
    )
    # The first stage at t = 0 handed to diffrax, as in `_resolve`, so that a
    # rejected first step does not evaluate it again
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(term),
        diffrax.Dopri5(),
        t0=0.0,
        t1=t1,
        dt0=dt0,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(t0=True, steps=True, dense=True),
        stepsize_controller=controller,
        event=event,
        max_steps=max_steps,
        throw=False,
        solver_state=(jnp.array(False), rhs(y0, args, static)),
    )
    return (
        sol.ts,
        sol.ys,
        sol.interpolation,
        sol.result,
        sol.stats["num_steps"],
        sol.stats["num_accepted_steps"],
        sol.stats["num_rejected_steps"],
    )


@eqx.filter_jit
def _resolve(rhs, static, pid, max_steps, y0, t0, t1, rtol, atol, dtmin, args):
    """dy/dt = rhs(y, args, static) from t0 to t1 with no events, with the
    PI controller of `_solve`: the last step again, ending on the terminal
    event (see `_end_on_event`). Returns the saved step ends (inf after
    the last), the states there, the dense output, the result and the step
    counts"""

    def term(t, y, a):
        del t
        return rhs(y, a, static)

    controller = diffrax.PIDController(
        rtol=rtol,
        atol=atol,
        pcoeff=pid[0],
        icoeff=pid[1],
        dtmax=MAX_STEP,
        dtmin=dtmin,
        force_dtmin=False,
    )
    # Dopri5's first stage at t0, evaluated once and handed to diffrax as
    # its FSAL state with first_step False. Left to itself, diffrax 0.7
    # keeps first_step True until the first step is accepted and so
    # evaluates rhs at t0 again on every rejected try before it, which the
    # count 6 * num_steps + 1 in `_resolve_last_step` would miss. The first
    # step here is the whole span and is often rejected.
    solver_state = (jnp.array(False), rhs(y0, args, static))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(term),
        diffrax.Dopri5(),
        t0=t0,
        t1=t1,
        dt0=t1 - t0,
        y0=y0,
        args=args,
        saveat=diffrax.SaveAt(steps=True, dense=True),
        stepsize_controller=controller,
        max_steps=max_steps,
        throw=False,
        solver_state=solver_state,
    )
    return (
        sol.ts,
        sol.ys,
        sol.interpolation,
        sol.result,
        sol.stats["num_steps"],
        sol.stats["num_accepted_steps"],
        sol.stats["num_rejected_steps"],
    )


@eqx.filter_jit
def _evaluate(interpolation, t):
    return interpolation.evaluate(t)


@eqx.filter_jit
def _evaluate_batch(interpolation, ts):
    return jax.vmap(interpolation.evaluate)(ts)


@eqx.filter_jit
def _cond_at(interpolation, t, cond, args, static):
    return cond(interpolation.evaluate(t), args, static)


@eqx.filter_jit
def _cond_and_rate(y, rhs, cond, static, args):
    """The conditions at the state y, and their rates of change in t"""
    return jax.jvp(lambda y: cond(y, args, static), (y,), (rhs(y, args, static),))


@eqx.filter_jit
def _cond_batch(ys, cond, args, static):
    return jax.vmap(lambda y: cond(y, args, static))(ys)


class DenseOutput:
    """The dense output, called as SciPy's `OdeSolution`: shape (6,) at a
    scalar ``tau``, (6, N) at an array of N. The arrays are padded to the next
    power of two, so that nearby N share compiled code.

    With ``tail`` = (tau_split, interpolation of the re-solved last step), the
    tail's interpolation is used from ``tau_split`` on, and the solve's
    before it (see `solve_with_events`)"""

    def __init__(self, interpolation, tail=None):
        self.interpolation = interpolation
        self.tail = tail

    def _one(self, interpolation, tau):
        if tau.ndim == 0:
            return np.asarray(_evaluate(interpolation, jnp.asarray(tau)))
        flat = tau.ravel()
        n = flat.size
        padded = np.concatenate([flat, np.full(_padded_size(n) - n, flat[0])])
        return np.asarray(_evaluate_batch(interpolation, jnp.asarray(padded)))[:n].T

    def __call__(self, tau):
        tau = np.asarray(tau, dtype=float)
        if tau.ndim > 0 and tau.size == 0:
            return np.zeros((6, 0))
        if self.tail is None:
            return self._one(self.interpolation, tau)
        tau_split, tail = self.tail
        late = tau >= tau_split
        if tau.ndim == 0:
            return self._one(tail if late else self.interpolation, tau)
        flat, late = tau.ravel(), late.ravel()
        values = np.empty((6, flat.size))
        if (~late).any():
            values[:, ~late] = self._one(self.interpolation, flat[~late])
        if late.any():
            values[:, late] = self._one(tail, flat[late])
        return values


##################################################
#
# SCIPY'S EVENT RULES, ON THE SAVED STEPS
#
##################################################


def _place_root(g: Callable[[float], float], t_old: float, t_new: float) -> float:
    """The root of ``g`` in [t_old, t_new], by ``brentq`` with SciPy's
    tolerances (`scipy.integrate._ivp.ivp.solve_event_equation`). ``g`` is on
    the dense output, whose values at the step ends can differ from the saved
    ones by rounding: where that leaves both ends on the same side of zero,
    the end nearer zero is taken"""
    g_old, g_new = g(t_old), g(t_new)
    if g_old == 0:
        return t_old
    if g_new == 0:
        return t_new
    if np.sign(g_old) == np.sign(g_new) or not (
        np.isfinite(g_old) and np.isfinite(g_new)
    ):
        return t_old if abs(g_old) < abs(g_new) else t_new
    return brentq(g, t_old, t_new, xtol=4 * _EPS, rtol=4 * _EPS)


def scan_events(
    ts: np.ndarray,
    gs: np.ndarray,
    directions: Sequence[float],
    terminal: Sequence[bool],
    g_at: Callable[[float, int], float],
) -> Tuple[Optional[int], Optional[float], List[List[float]]]:
    """SciPy's event handling (`scipy.integrate.solve_ivp`, at the end of each
    step) on the steps from ``ts[k-1]`` to ``ts[k]``, with the event values
    ``gs`` (shape (len(ts), number of events)) at the step ends.

    An event is active in a step where it goes from <= 0 to >= 0 (direction
    +1), from >= 0 to <= 0 (-1), or either (0). Each active event is placed by
    `_place_root` on ``g_at(t, j)``, event j at t on the dense output. At the
    first step with an active terminal event, the roots are sorted, those
    after the first terminal one are dropped, and the scan ends.

    Returns the index k of that step's end (None if no terminal event is
    found), the ``tau`` of the first terminal root there (None likewise), and
    the roots of each event, in lists."""
    directions = np.asarray(directions, float)
    terminal = np.asarray(terminal, bool)
    old, new = gs[:-1], gs[1:]
    up = (old <= 0) & (new >= 0)
    down = (old >= 0) & (new <= 0)
    active = (
        (up & (directions > 0))
        | (down & (directions < 0))
        | ((up | down) & (directions == 0))
    )
    t_events: List[List[float]] = [[] for _ in directions]
    for k in np.nonzero(active.any(axis=1))[0]:
        indices = np.nonzero(active[k])[0]
        roots = np.array(
            [
                _place_root(lambda t, j=j: g_at(t, j), float(ts[k]), float(ts[k + 1]))
                for j in indices
            ]
        )
        stop = bool(terminal[indices].any())
        if stop:
            order = np.argsort(roots, kind="stable")
            indices, roots = indices[order], roots[order]
            first = int(np.nonzero(terminal[indices])[0][0])
            indices, roots = indices[: first + 1], roots[: first + 1]
        for j, root in zip(indices, roots):
            t_events[j].append(float(root))
        if stop:
            return int(k + 1), float(roots[-1]), t_events
    return None, None, t_events


##################################################
#
# THE SOLVE WITH EVENTS
#
##################################################


def _resolve_last_step(
    rhs: Callable,
    static: Any,
    args: Any,
    y_start: np.ndarray,
    t_start: float,
    tau_end: float,
    rtol: float,
    atol: float,
    dtmin: float,
    pid: Optional[Tuple[float, float]],
) -> Tuple[Any, Dict[str, Any]]:
    """The solve from the start of the last step, ``t_start`` and
    ``y_start``, to the terminal event at ``tau_end``, with the same
    tolerances, a PID controller with ``pid`` (Scotty's default if None; a
    caller's own controller and ``dt0`` are not used) and a first step of the
    whole span. Returns its interpolation (None if it failed), the states at
    its step ends, and a dict of its ``t`` (the step ends, without
    ``t_start``), ``nfev``, step counts and diffrax message"""
    ts, ys, interpolation, result, num_steps, num_accepted, num_rejected = (
        jax.block_until_ready(
            _resolve(
                rhs,
                static,
                tuple(float(c) for c in (_PID if pid is None else pid)),
                MAX_RESOLVE_STEPS,
                jnp.asarray(np.asarray(y_start, dtype=float)),
                jnp.asarray(float(t_start)),
                jnp.asarray(float(tau_end)),
                jnp.asarray(float(rtol)),
                jnp.asarray(float(atol)),
                jnp.asarray(dtmin),
                args,
            )
        )
    )
    num_steps = int(num_steps)
    num_accepted, num_rejected = int(num_accepted), int(num_rejected)
    t = np.asarray(ts)[:num_accepted]
    ys = np.asarray(ys)[:num_accepted]
    report = {
        "t": t,
        "nfev": 6 * num_steps + 1,
        "num_steps": num_steps,
        "num_accepted_steps": num_accepted,
        "num_rejected_steps": num_rejected,
        "message": diffrax.RESULTS[result] or "successful",
    }
    ok = bool(result == diffrax.RESULTS.successful) and num_accepted > 0
    return (interpolation if ok else None), ys, report


def _end_on_event(
    rhs: Callable,
    cond: Callable,
    static: Any,
    args: Any,
    j: int,
    y_start: np.ndarray,
    t_start: float,
    tau_placed: float,
    rtol: float,
    atol: float,
    dtmin: float,
    pid: Optional[Tuple[float, float]],
) -> Tuple[Any, Dict[str, Any]]:
    """The last step, from ``t_start`` and ``y_start``, solved again to end
    where condition j is zero: first to ``tau_placed``, the root placed on the
    first solve's dense output, then, after one Newton step on the end (the
    condition over its rate of change there), once more. Returns the last
    successful re-solve's interpolation (None if there is none), and a dict of
    ``tau_placed``, ``tau_end`` (its end), ``t`` (its step ends), ``message``
    (diffrax's, of the last re-solve tried) and ``nfev`` (of both)"""
    kept = None
    report = {"tau_placed": tau_placed, "tau_end": tau_placed, "nfev": 0}
    end = tau_placed
    for attempt in (1, 2):
        interpolation, ys, solve = _resolve_last_step(
            rhs, static, args, y_start, t_start, end, rtol, atol, dtmin, pid
        )
        report["nfev"] += solve["nfev"]
        report["message"] = solve["message"]
        if interpolation is None:
            log.warning(
                "The diffrax ray solve's last step could not be solved again "
                f"from tau = {t_start} to {end} ({solve['message']}); the output "
                "near the end may carry an error of the order of the tolerance"
            )
            break
        kept = interpolation
        report.update(tau_end=end, t=solve["t"])
        if attempt == 2:
            break
        value, rate = _cond_and_rate(jnp.asarray(ys[-1]), rhs, cond, static, args)
        report["nfev"] += 1
        with np.errstate(divide="ignore", invalid="ignore"):
            move = float(-np.asarray(value)[j] / np.asarray(rate)[j])
        # The root is placed to about the tolerance, so a move of half the step
        # or more (a ray that grazes the edge, say), or NaN, is no correction
        if not abs(move) < 0.5 * (tau_placed - t_start):
            break
        end = tau_placed + move
    return kept, report


def solve_with_events(
    rhs: Callable,
    cond: Callable,
    static: Any,
    args: Any,
    y0: np.ndarray,
    names: Sequence[str],
    directions: Sequence[float],
    terminal: Sequence[bool],
    rtol: float,
    atol: float,
    tau_max: float,
    max_steps: int = MAX_STEPS,
    controller: Any = None,
    dt0: Optional[float] = None,
    pid: Optional[Tuple[float, float]] = None,
    condition_indices: Optional[Sequence[int]] = None,
    resolve_last_step: Sequence[str] = (),
) -> Dict[str, Any]:
    """Solve dy/dt = rhs(y, args, static) from 0 to ``tau_max`` with the events
    ``names``, whose values are ``cond(y, args, static)[condition_indices[j]]``
    (by default index j), with SciPy's rules (see the module). ``rhs`` and
    ``cond`` must be module-level functions for the compiled code to be
    reused between calls.

    If the terminal event that stops the solve is one of
    ``resolve_last_step``, the step in which it falls is solved again to end on
    the event (`_end_on_event`). Its end is then the stop: the last of ``t`` and
    the event's entry in ``t_events`` (roots of other events past it are moved
    onto it), and the dense output from the step's start on comes from the
    re-solve.

    Returns a dict: ``status`` (1), ``nfev`` (with the re-solve's), ``duration``
    (s, with the compile on a first call), ``t`` (the step ends, the last one
    the terminal event's ``tau``), ``stop`` (the name of that event),
    ``last_step_resolved`` (None if not re-solved; else `_end_on_event`'s
    dict, whose ``nfev`` is part of the solve's), ``t_events`` and ``y_events`` (dicts by name,
    as `solve_ivp`'s lists), ``sol`` (the dense output, callable as SciPy's),
    the diffrax ``result`` and the step counts of the first solve. Raises
    SciPy's `RuntimeError` messages of
    `scotty.ray_solver.ray_tracing` for status 0 (``tau_max`` reached with no
    terminal event) and -1 (any other failure)"""
    if not jax.config.jax_enable_x64:  # pragma: no cover - set on import
        raise RuntimeError("The diffrax ray solve needs JAX's 64-bit mode")
    names = tuple(names)
    if condition_indices is None:
        condition_indices = range(len(names))
    selected = _Selected(cond, tuple(int(i) for i in condition_indices))
    terminal = tuple(bool(t) for t in terminal)
    directions = tuple(float(d) for d in directions)
    terminal_indices = tuple(j for j, is_terminal in enumerate(terminal) if is_terminal)
    tau_max = float(tau_max)
    # As SciPy's "step size is less than spacing between numbers"
    dtmin = 10 * float(np.spacing(tau_max))
    y0 = np.asarray(y0, dtype=float)

    start = time.perf_counter()
    ts, ys, interpolation, result, num_steps, num_accepted, num_rejected = (
        jax.block_until_ready(
            _solve(
                rhs,
                selected,
                static,
                terminal_indices,
                tuple(directions[j] for j in terminal_indices),
                controller,
                dt0,
                tuple(float(c) for c in (_PID if pid is None else pid)),
                int(max_steps),
                jnp.asarray(y0),
                jnp.asarray(tau_max),
                jnp.asarray(float(rtol)),
                jnp.asarray(float(atol)),
                jnp.asarray(dtmin),
                args,
            )
        )
    )
    num_steps, num_accepted, num_rejected = (
        int(num_steps),
        int(num_accepted),
        int(num_rejected),
    )
    # t = 0 and the accepted steps' ends; the rest of the buffer is inf
    n_saved = num_accepted + 1
    ts = np.asarray(ts)[:n_saved]
    ys = np.asarray(ys)[:n_saved]
    padded = np.concatenate(
        [ys, np.repeat(ys[:1], _padded_size(n_saved) - n_saved, axis=0)]
    )
    gs = np.asarray(_cond_batch(jnp.asarray(padded), selected, args, static))[:n_saved]

    def g_at(t, j):
        return float(_cond_at(interpolation, jnp.asarray(t), selected, args, static)[j])

    k_end, tau_end, roots = scan_events(ts, gs, directions, terminal, g_at)
    # Dopri5 is first-same-as-last: six new evaluations a step, tried or
    # accepted, and one at the start (`_solve` hands it to diffrax)
    nfev = 6 * num_steps + 1

    # The terminal event that stopped the solve, and the re-solve of its step
    stop_name = None
    if k_end is not None:
        stop_name = next(
            name
            for j, name in enumerate(names)
            if terminal[j] and roots[j] and roots[j][-1] == tau_end
        )
    tail = None
    resolve = None
    t_start = float(ts[k_end - 1]) if k_end is not None else None
    if stop_name in tuple(resolve_last_step) and tau_end > t_start:
        j_stop = names.index(stop_name)
        tail, resolve = _end_on_event(
            rhs,
            selected,
            static,
            args,
            j_stop,
            ys[k_end - 1],
            t_start,
            tau_end,
            rtol,
            atol,
            dtmin,
            pid,
        )
        nfev += resolve["nfev"]
        if tail is not None:
            tau_end = resolve["tau_end"]
            # The stop's root becomes the re-solve's end; any other root in the
            # step past it is moved onto it
            roots = [[min(r, tau_end) for r in rs] for rs in roots]
            roots[j_stop][-1] = tau_end
    duration = time.perf_counter() - start
    log.info(f"""\n
        Ray solver (diffrax) result: {diffrax.RESULTS[result] or 'reached tau_max'}
        Ray solver took {duration} s (with the compile on a first call)
        Steps: {num_steps}, of which rejected: {num_rejected}
        Number of ray evolution evaluations: {nfev}
        Terminal event at step {k_end} of {num_accepted}, tau = {tau_end}
        Last step solved again: {resolve}
    """)

    # A terminal event on the saved steps decides, whatever stopped diffrax
    if k_end is None:
        if result == diffrax.RESULTS.successful:
            raise RuntimeError(STATUS_0_MESSAGE)
        # max_steps, the smallest step, a non-finite state, or a stop that
        # SciPy's rule doesn't confirm on the saved steps
        raise RuntimeError(
            f"{STATUS_MINUS_1_MESSAGE} (diffrax: "
            f"{_failure(result, max_steps).rstrip('.')}, at tau = {ts[-1]:.6g} "
            f"after {num_steps} steps)"
        )

    if tail is None:
        dense = DenseOutput(interpolation)
        # The step ends up to the stop, then the stop. A terminal root at the
        # start of its step (ts[k_end - 1]) appears twice. That is harmless:
        # ray_tracing uses t only in `_tau_short_of_first_harmonic`, which
        # skips t >= tau_end
        t = np.append(ts[:k_end], tau_end)
    else:
        dense = DenseOutput(interpolation, tail=(t_start, tail))
        # The step ends up to the start of the last step, then the re-solve's,
        # the last of which is tau_end
        t = np.concatenate([ts[:k_end], resolve["t"]])
    return {
        "status": 1,
        "nfev": nfev,
        "duration": duration,
        "t": t,
        "stop": stop_name,
        "last_step_resolved": resolve,
        "t_events": {name: np.asarray(roots[j], float) for j, name in enumerate(names)},
        "y_events": {
            name: np.array([dense(t) for t in roots[j]], float).reshape(
                len(roots[j]), y0.size
            )
            for j, name in enumerate(names)
        },
        "sol": dense,
        "result": result,
        "num_steps": num_steps,
        "num_accepted_steps": num_accepted,
        "num_rejected_steps": num_rejected,
    }


def ray_solve_diffrax(
    q_initial,
    K_initial,
    poloidal_flux_enter: float,
    hamiltonian,
    rtol: float,
    atol: float,
    tau_max: float,
    event_names: Sequence[str],
    upper_hybrid_side: Optional[float],
    upper_hybrid_margin: float,
    max_steps: int = MAX_STEPS,
) -> Dict[str, Any]:
    """The ray solve of `scotty.ray_solver.ray_tracing` for the events
    ``event_names`` (those of `make_solver_events`, without ``reach_K_min``),
    with diffrax: see `solve_with_events` for the returns. ``hamiltonian`` must
    have been made with ``derivative_method="jax"``"""
    jx = getattr(hamiltonian, "_jax", None)
    if jx is None:
        raise ValueError(
            "solver_method='diffrax' needs a Hamiltonian made with "
            "derivative_method='jax'"
        )
    event_names = tuple(event_names)
    unknown = sorted(set(event_names) - set(EVENT_NAMES))
    if unknown:
        raise ValueError(f"No diffrax version of the events {unknown}")
    field = hamiltonian.field
    box = [
        np.min(field.R_coord),
        np.max(field.R_coord),
        np.min(field.Z_coord),
        np.max(field.Z_coord),
    ]
    args = {
        "ham": jx.params,
        "psi_enter": jnp.asarray(float(poloidal_flux_enter)),
        "box": jnp.asarray(np.array(box, dtype=float)),
        "upper_hybrid_side": jnp.asarray(
            1.0 if upper_hybrid_side is None else float(upper_hybrid_side)
        ),
        "upper_hybrid_margin": jnp.asarray(float(upper_hybrid_margin)),
    }
    y0 = np.concatenate([np.asarray(q_initial, float), np.asarray(K_initial, float)])
    # Past the edge the profiles are continued only if the ray starts inside and
    # stops at the edge or before it, and not for the X-mode above the upper
    # hybrid layer. The continued density is negative. Where the refractive index
    # falls as the density rises, it bends the ray outwards. For the X-mode below
    # the first harmonic the index rises with density near the edge, so the ray
    # would be bent back in, and its exit missed if it turned within a step. That
    # is above the upper hybrid layer; the rest of that side is left out as a
    # precaution. The upper hybrid event keeps a ray on the side it starts on
    args["continue_profiles"] = jnp.asarray(
        "leave_plasma" in event_names
        and upper_hybrid_side != 1
        and float(poloidal_flux_enter) <= float(jx.params["psi_enter"])
        and float(field.polflux(*y0[:3])) <= float(poloidal_flux_enter) + START_MARGIN
    )
    log.info("Starting the ray solver (diffrax)")
    return solve_with_events(
        _ray_rhs,
        _event_values,
        jx.static,
        args,
        y0,
        event_names,
        [DIRECTIONS[name] for name in event_names],
        [TERMINAL[name] for name in event_names],
        rtol,
        atol,
        tau_max,
        max_steps=max_steps,
        condition_indices=[EVENT_NAMES.index(name) for name in event_names],
        resolve_last_step=RESOLVE_LAST_STEP,
    )
