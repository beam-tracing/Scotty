# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
r"""The beam solve (`scotty.beam_solver.beam_tracing`) with the ODE solver of
`diffrax <https://docs.kidger.site/diffrax/>`_, compiled by JAX, instead of
SciPy's ``solve_ivp``.

This is optional, and is used with ``beam_me_up(..., derivative_method="jax",
solver_method="diffrax")``. It needs the packages jax and diffrax, which
Scotty's extra ``jax`` installs (``pip install scotty-beam-tracing[jax]``,
on Python 3.11 or later).

The equations, the packed state (q, K and the real and imaginary parts of the
upper triangle of Psi: 18 reals) and the tolerances are those of the SciPy
solve: the method is Dormand--Prince 5(4), as RK45, and ``atol`` applies to q
as given and to K and Psi scaled by ``|K|`` and ``max|Psi|`` at the initial
point. diffrax takes one scalar ``atol``, so the state is divided by those
scales before the solve, which is the same thing exactly. The step-size
controllers differ in a few rules (see `_PID`), so the two solvers take
different steps, and agree to within their tolerances rather than to rounding.

The whole solve, right-hand side included, is one compiled function. It is
module-level, and the field, profiles, tolerances and output points are its
arguments, so it compiles once per kind of set-up (as
`scotty.jax_hamiltonian`), and the output points are padded to the next power
of two so that rays with nearby ``len_tau`` share compiled code. The first
solve of a process includes the compile (seconds); later ones do not.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Tuple

import numpy as np

try:
    import diffrax
except ImportError as error:  # pragma: no cover - exercised without diffrax
    raise ImportError(
        "solver_method='diffrax' needs the optional package diffrax, which "
        "Scotty's extra 'jax' installs on Python 3.11 or later "
        "(pip install scotty-beam-tracing[jax]); "
        "Scotty's default, solver_method='scipy', does not"
    ) from error

# Imported before any array is made: it switches on JAX's 64-bit mode
from scotty.jax_hamiltonian import _both, _padded_size  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from scotty.beam_solver import (
    pack_beam_parameters,
    unpack_beam_parameters,
)  # noqa: E402

log = logging.getLogger(__name__)

_I, _J = np.triu_indices(3)

# A guard against a solve that never ends, not a limit any run should meet:
# SciPy has none, and the longest beam solves we have seen took about 12,000 steps
MAX_STEPS = 10**6

# Step-size controller: (pcoeff, icoeff) of `diffrax.PIDController`. (0, 1) is
# the I controller, the same rule as RK45's. Both use the RMS error norm over
# atol + rtol max(|y0|, |y1|), a safety factor of 0.9 and step-change limits
# of 0.2 and 10; diffrax does not shrink the step after an accepted step, nor
# hold it after a rejected one, as RK45 does. The first step differs: SciPy
# uses Hairer's estimate, while diffrax 0.7.2 starts at 0.01 here, because
# diffeqsolve wraps the term before the controller sees it and the estimate is
# made only for a bare ODETerm. The first step is error-controlled either way.
# The default is a PI controller (0.4, 0.3): at the same rtol it is closer to
# RK45's accuracy than the I controller (0, 1), at up to 63 % more steps than
# RK45, which are cheap here
_PID = (0.4, 0.3)


def _beam_rhs(t, y, p, static):
    """The right-hand side of the beam equations (as
    `scotty.beam_solver.d_beam_parameters_d_tau`) for the packed state ``y``,
    with H's derivatives from `scotty.jax_hamiltonian`. In the 6x6 Hessian
    over (R, zeta, Z, K_R, K_zeta, K_Z), ``h[3:, :3]`` has K on the rows, as
    `scotty.hamiltonian.hessians`' ``gradK_grad_H``"""
    del t
    gradient, h = _both(y[:6], p, static)
    upper = y[6:12] + 1j * y[12:18]
    Psi = jnp.zeros((3, 3), jnp.complex128).at[_I, _J].set(upper).at[_J, _I].set(upper)
    Psi_gradK_grad_H = Psi @ h[3:, :3]
    dPsi = -Psi @ h[3:, 3:] @ Psi - Psi_gradK_grad_H - Psi_gradK_grad_H.T - h[:3, :3]
    return jnp.concatenate(
        [gradient[3:], -gradient[:3], dPsi[_I, _J].real, dPsi[_I, _J].imag]
    )


def _solve(rhs, static, max_steps, pid, z0, scale, t1, ts, rtol, atol, dtmin, args):
    """The compiled solve of dy/dt = rhs(t, y, args, static) for z = y / scale,
    from t = 0 to t1, saved at ts. ``rhs``, ``static``, ``max_steps`` and
    ``pid`` are static"""

    def term(t, z, a):
        return rhs(t, z * scale, a, static) / scale

    controller = diffrax.PIDController(
        rtol=rtol,
        atol=atol,
        pcoeff=pid[0],
        icoeff=pid[1],
        dtmin=dtmin,
        force_dtmin=False,
    )
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(term),
        diffrax.Dopri5(),
        t0=0.0,
        t1=t1,
        dt0=None,
        y0=z0,
        args=args,
        saveat=diffrax.SaveAt(ts=ts),
        stepsize_controller=controller,
        max_steps=max_steps,
        throw=False,
    )
    return (
        sol.ys * scale,
        sol.result,
        sol.stats["num_steps"],
        sol.stats["num_rejected_steps"],
    )


_jit_solve = jax.jit(_solve, static_argnums=(0, 1, 2, 3))


def _failure(result, max_steps):
    """What diffrax says of a failed solve. At the step limit it suggests
    raising ``max_steps``, which `beam_me_up` has no argument for"""
    if result == diffrax.RESULTS.max_steps_reached:
        return f"the solve took more than {max_steps} steps"
    return diffrax.RESULTS[result]


def integrate(
    rhs: Callable,
    static: Any,
    args: Any,
    y0: np.ndarray,
    scale: np.ndarray,
    t1: float,
    ts: np.ndarray,
    rtol: float,
    atol: float,
    max_steps: int = MAX_STEPS,
    pid: Tuple[float, float] | None = None,
) -> Tuple[int, int, float, np.ndarray, np.ndarray]:
    """Solve dy/dt = rhs(t, y, args, static) for the packed 18-real state from
    t = 0 to ``t1`` with output at ``ts``, with ``atol`` applying to y / scale.

    Returns the status (0), the number of right-hand-side evaluations, the
    time taken in s (with the compile on a first call), ``ts`` and y at ``ts``,
    of shape (N, 18). ``pid`` is the controller's (pcoeff, icoeff), by
    default the module's `_PID`. Raises a `RuntimeError` if the solve fails or there is
    nothing to solve, as `scotty.beam_solver.beam_tracing` does."""

    if not jax.config.jax_enable_x64:  # pragma: no cover - set on import
        raise RuntimeError("The diffrax beam solve needs JAX's 64-bit mode")
    ts = np.asarray(ts, dtype=float)
    t1 = float(t1)
    n = len(ts)
    # diffrax would report success with n copies of y0
    if n == 0 or t1 == 0.0:
        raise RuntimeError(
            f"The beam solver returned no output points (tau_leave = {t1}). "
            "The ray may have stopped at its first point"
        )
    size = _padded_size(n)
    ts_padded = np.concatenate([ts, np.full(size - n, t1)])
    # As SciPy's "step size is less than spacing between numbers"
    dtmin = 10 * float(np.spacing(t1))
    scale = np.asarray(scale, dtype=float)
    y0 = np.asarray(y0, dtype=float)

    start = time.perf_counter()
    ys, result, num_steps, num_rejected = jax.block_until_ready(
        _jit_solve(
            rhs,
            static,
            int(max_steps),
            tuple(float(c) for c in (_PID if pid is None else pid)),
            jnp.asarray(y0 / scale),
            jnp.asarray(scale),
            t1,
            jnp.asarray(ts_padded),
            float(rtol),
            float(atol),
            dtmin,
            args,
        )
    )
    duration = time.perf_counter() - start
    ys = np.asarray(ys)[:n]
    num_steps = int(num_steps)
    # Dopri5 is first-same-as-last: six new evaluations per step, accepted or
    # not, and seven on the first step. Each rejected try of the first step
    # also evaluates seven, one more than the six counted, so this is short by
    # one per such try (measured: by up to 4 in 218 steps; the test bounds it by the rejections)
    nfev = 6 * num_steps + 1

    log.info(f"""\n
        Beam solver (diffrax) result: {diffrax.RESULTS[result] or 'successful'}
        Beam solver took {duration} s (with the compile on a first call)
        Steps: {num_steps}, of which rejected: {int(num_rejected)}
        Number of beam evolution evaluations: {nfev}
    """)

    if result != diffrax.RESULTS.successful:
        # Points not reached are filled with inf
        reached = np.all(np.isfinite(ys), axis=1)
        points_reached = int(np.argmin(reached)) if not reached.all() else n
        if points_reached:
            tau_reached = ts[points_reached - 1]
            q_last, K_last = ys[points_reached - 1, :3], ys[points_reached - 1, 3:6]
        else:
            tau_reached, q_last, K_last = 0.0, y0[:3], y0[3:6]
        message = _failure(result, max_steps)
        raise RuntimeError(
            f"Beam solver failed at tau = {tau_reached:.6g} of {t1:.6g} "
            f"({points_reached} of {n} points), "
            f"last at q = {q_last}, K = {K_last}: "
            f"{message.rstrip('.')}. "
            "Check that (i) the beam does not leave the interpolation region; "
            "(ii) the interpolated density is not negative; and (iii) the "
            "Hamiltonian is finite along the beam (e.g. the mode's root near a "
            "cut-off or resonance)"
        )
    if not np.all(np.isfinite(ys)):
        # Not expected after a successful solve; a guard against a silent NaN
        # output (e.g. under EQX_ON_ERROR=nan)
        raise RuntimeError(
            "Beam solver reported success but its output is not finite at "
            f"{int(np.sum(~np.all(np.isfinite(ys), axis=1)))} of {n} points"
        )
    return 0, nfev, duration, ts, ys


def beam_tracing_diffrax(
    tau_leave,
    tau_points,
    q_initial,
    K_initial,
    Psi_3D_initial_labframe,
    hamiltonian,
    rtol,
    atol,
):
    """As `scotty.beam_solver.beam_tracing`, with diffrax: the same arguments
    and returns, but the solve ends at the last of ``tau_points`` rather than at
    ``tau_leave``. ``hamiltonian`` must have been made with
    ``derivative_method="jax"``"""
    jx = getattr(hamiltonian, "_jax", None)
    if jx is None:
        raise ValueError(
            "solver_method='diffrax' needs a Hamiltonian made with "
            "derivative_method='jax'"
        )
    y0 = pack_beam_parameters(
        np.asarray(q_initial, float),
        np.asarray(K_initial, float),
        np.asarray(Psi_3D_initial_labframe, complex),
    )
    # The per-block absolute tolerances of `beam_tracing`, as a scaling
    K_scale = max(np.linalg.norm(K_initial), 1.0)
    Psi_scale = max(np.max(np.abs(Psi_3D_initial_labframe)), 1.0)
    scale = np.concatenate([np.ones(3), np.full(3, K_scale), np.full(12, Psi_scale)])
    # End at the last output point, not at tau_leave: nothing uses the beam
    # beyond it, and a last step that crossed the plasma edge, where the density
    # has a kink, would have an error that the step-size control does not see.
    # The last output point is inside the edge because the diffrax ray solve
    # ends on it. SciPy's can end past it, so this would not do for
    # `scotty.beam_solver`. If there is no output point after 0, `integrate`
    # gets tau_leave, and deals with it as before
    tau_points = np.asarray(tau_points, dtype=float)
    tau_end = tau_points[-1] if np.any(tau_points > 0) else tau_leave
    log.info("Starting the beam solver (diffrax)")
    status, nfev, duration, tau, ys = integrate(
        _beam_rhs, jx.static, jx.params, y0, scale, tau_end, tau_points, rtol, atol
    )
    return (
        status,
        nfev,
        duration,
        tau,
        *unpack_beam_parameters(ys.T, transpose_flag=True),
    )
