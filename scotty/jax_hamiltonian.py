# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0
r"""Derivatives of the cold-plasma (Booker) Hamiltonian by automatic
differentiation, with `JAX <https://docs.jax.dev>`_, instead of finite
differences.

This is optional: Scotty runs without JAX, and this module is imported only
when a `scotty.hamiltonian.Hamiltonian` is made with
``derivative_method="jax"`` (``beam_me_up(..., derivative_method="jax")``).
Install JAX with Scotty's extra: ``pip install scotty-beam-tracing[jax]``.

Importing this module switches on JAX's 64-bit mode (``jax_enable_x64``) for
the whole process, since H's derivatives need double precision. Other JAX
code in the same process then also runs in 64 bits by default.

H is written again here in ``jax.numpy``, from the same knots and
coefficients as Scotty's own splines (nothing is refitted), so it is the same
function as `scotty.hamiltonian.Hamiltonian.__call__` up to rounding, and its
derivatives are the exact derivatives of that function (to rounding) rather
than finite-difference estimates of them. H itself is still evaluated by
Scotty; only the derivatives come from here.

Supported:

* fields: `scotty.geometry.InterpolatedField_Cylindrical`,
  `scotty.geometry.EFITField` and `scotty.geometry.CircularFluxSurfaceField`
* density and temperature profiles: `scotty.profile_fit.SmoothingSplineFit`,
  `LinearFit`, `QuadraticFit`, `TanhFit` and `PolynomialFit`

Anything else (Cartesian fields, profiles given as plain functions,
`StefanikovaFit`, a subclass that changes the field) raises
`NotImplementedError` when the Hamiltonian is made.

The derivatives are pointwise: where H has a kink (where the density
starts, at every knot of a linear spline, where a spline's data start or end
inside the plasma), its second derivatives hold a delta function that they never
contain, so a solve that crosses the kink misses the jump in Psi there.
`scotty.beam_me_up.beam_me_up` refuses ``launch_flag="vacuum_numerical"``,
whose solve crosses the start of the density, and any run whose beam crossed a
kink of the profiles inside the plasma. A `scotty.hamiltonian.Hamiltonian` used
directly is not checked.

The jitted functions are module-level, and the field, profiles, frequency
and mode are passed to them as arguments, not built into them, so they
compile once per kind of set-up (field class, profile classes, spline
degrees, array sizes) and are reused by every later ray in the same process.
Batches of N points are padded to the next power of two so that rays of
different lengths share compiled code. To keep compiled code between
processes too, set JAX's persistent cache, for example with the environment
variable ``JAX_COMPILATION_CACHE_DIR``.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy import constants

try:
    import jax
except ImportError as error:  # pragma: no cover - exercised without jax
    raise ImportError(
        "derivative_method='jax' needs the optional package jax, which "
        "Scotty's extra 'jax' installs (pip install scotty-beam-tracing[jax]); "
        "Scotty's default, derivative_method="
        "'finite-difference', does not"
    ) from error

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from scotty.geometry import (  # noqa: E402
    CircularFluxSurfaceField,
    EFITField,
    InterpolatedField_Cylindrical,
)
from scotty.profile_fit import (  # noqa: E402
    LinearFit,
    PolynomialFit,
    QuadraticFit,
    SmoothingSplineFit,
    TanhFit,
)

# Order of the variables of H here: v = (R, zeta, Z, K_R, K_zeta, K_Z)
_INDEX = {"R": 0, "zeta": 1, "Z": 2, "KR": 3, "Kzeta": 4, "KZ": 5}

FIRST_ORDER_NAMES = ["dH_dR", "dH_dzeta", "dH_dZ", "dH_dKR", "dH_dKzeta", "dH_dKZ"]
# In the order of `Hamiltonian.derivatives`
SECOND_ORDER_PAIRS = {
    "d2H_dR2": ("R", "R"),
    "d2H_dZ2": ("Z", "Z"),
    "d2H_dKR2": ("KR", "KR"),
    "d2H_dKzeta2": ("Kzeta", "Kzeta"),
    "d2H_dKZ2": ("KZ", "KZ"),
    "d2H_dR_dZ": ("R", "Z"),
    "d2H_dR_dKR": ("R", "KR"),
    "d2H_dR_dKzeta": ("R", "Kzeta"),
    "d2H_dR_dKZ": ("R", "KZ"),
    "d2H_dZ_dKR": ("Z", "KR"),
    "d2H_dZ_dKzeta": ("Z", "Kzeta"),
    "d2H_dZ_dKZ": ("Z", "KZ"),
    "d2H_dKR_dKZ": ("KR", "KZ"),
    "d2H_dKR_dKzeta": ("KR", "Kzeta"),
    "d2H_dKzeta_dKZ": ("Kzeta", "KZ"),
}


##################################################
#
# B-SPLINES (FITPACK's, evaluated in JAX)
#
##################################################


def _basis(t, k: int, x):
    """The knot interval i (``t[i] <= x < t[i+1]``, clamped to the spline's
    base interval, as FITPACK does) and the k+1 B-splines of degree k that are
    non-zero there, N_{i-k}..N_i, by the Cox-de Boor recursion"""
    n = t.shape[0] - k - 1
    i = jnp.clip(jnp.searchsorted(t, x, side="right") - 1, k, n - 1)
    N = [jnp.ones_like(x)]
    for d in range(1, k + 1):
        new = [jnp.zeros_like(x)] * (d + 1)
        for r in range(d):
            right = t[i + r + 1]
            left = t[i + r + 1 - d]
            w = N[r] / (right - left)
            new[r] = new[r] + (right - x) * w
            new[r + 1] = (x - left) * w
        N = new
    return i, jnp.stack(N)


def _spline2d_raw(p, degrees, x, y):
    """A tensor-product spline (`scipy.interpolate.RectBivariateSpline`) at
    (x, y), extrapolating the end polynomials"""
    tx, ty, C = p
    kx, ky = degrees
    ix, Nx = _basis(tx, kx, x)
    iy, Ny = _basis(ty, ky, y)
    block = jax.lax.dynamic_slice(C, (ix - kx, iy - ky), (kx + 1, ky + 1))
    return Nx @ block @ Ny


def _clip2d(p, degrees, x, y):
    tx, ty, _ = p
    kx, ky = degrees
    nx = tx.shape[0] - kx - 1
    ny = ty.shape[0] - ky - 1
    return jnp.clip(x, tx[kx], tx[nx]), jnp.clip(y, ty[ky], ty[ny])


def _hold2d(p, degrees, x, y):
    """(x, y) moved onto the spline's knot box, as FITPACK does, with the
    derivatives of (x, y) inside the box, its edges included, and zero
    beyond (`jnp.clip` alone would give half of them on the edge itself)"""
    xc, yc = _clip2d(p, degrees, x, y)
    x = jnp.where(xc == x, x, jax.lax.stop_gradient(xc))
    y = jnp.where(yc == y, y, jax.lax.stop_gradient(yc))
    return x, y


def _spline2d(p, degrees, x, y):
    """`RectBivariateSpline.__call__`: FITPACK's ``bispeu`` moves points
    outside the knot box onto its edge, so the spline holds its edge values.
    As in `_spline1d`, the derivative is the spline's inside the box, its
    edges included, and zero beyond (`_hold2d`)."""
    x, y = _hold2d(p, degrees, x, y)
    return _spline2d_raw(p, degrees, x, y)


def _spline2d_gradient(p, degrees, x, y):
    """(d/dx, d/dy) as `RectBivariateSpline.partial_derivative` gives them:
    the derivatives of the spline, evaluated at the point moved onto the
    knot box (so not zero outside it, but constant there: their own
    derivatives are zero beyond the box, by `_hold2d`, as in `_spline2d`)"""
    x, y = _hold2d(p, degrees, x, y)
    return jax.grad(_spline2d_raw, argnums=(2, 3))(p, degrees, x, y)


def _spline1d(p, k: int, x, hold: bool):
    """`scipy.interpolate.UnivariateSpline`, with ``ext=3`` (hold the end
    values) if ``hold``, else ``ext=0`` (extrapolate).

    With ``hold``, the derivative is the spline's on the data range, its
    ends included, and zero beyond. (`jnp.clip` would give half the
    spline's derivative at the ends themselves; a profile's data often end
    at its zero point, where the ray enters the plasma.)"""
    t, c = p
    if hold:
        lo, hi = t[k], t[t.shape[0] - k - 1]
        x = jnp.where(
            (x >= lo) & (x <= hi), x, jax.lax.stop_gradient(jnp.clip(x, lo, hi))
        )
    i, N = _basis(t, k, x)
    return N @ jax.lax.dynamic_slice(c, (i - k,), (k + 1,))


def _rect_spline_params(spline) -> Tuple[Tuple[Any, ...], Tuple[int, int]]:
    tx, ty, c = spline.tck
    kx, ky = spline.degrees
    C = np.asarray(c, dtype=float).reshape(len(tx) - kx - 1, len(ty) - ky - 1)
    return (np.asarray(tx, dtype=float), np.asarray(ty, dtype=float), C), (
        int(kx),
        int(ky),
    )


def _univariate_params(spline) -> Tuple[Tuple[Any, ...], int, int]:
    t, c, k = spline._eval_args
    return (
        (np.asarray(t, dtype=float), np.asarray(c, dtype=float)),
        int(k),
        int(spline.ext),
    )


##################################################
#
# FIELDS AND PROFILES -> (static structure, parameters)
#
##################################################


def _field_spec(field) -> Tuple[tuple, Dict[str, Any]]:
    """The static description of ``field`` (hashable, decides what is
    compiled) and its parameters (arrays and floats, passed at run time)"""
    kind = type(field)
    if kind is InterpolatedField_Cylindrical:
        params, statics = {}, []
        for name in ("B_R", "B_T", "B_Z", "polflux"):
            p, degrees = _rect_spline_params(getattr(field, f"_spline_{name}"))
            params[name] = p
            statics.append(degrees)
        return ("interpolated", tuple(statics)), params
    if kind is EFITField:
        p_psi, degrees = _rect_spline_params(field._spline_polflux)
        p_f, k_f, ext_f = _univariate_params(field._interp_rBphi)
        if ext_f not in (0, 3):
            raise NotImplementedError(
                f"derivative_method='jax': rBphi spline with ext={ext_f}"
            )
        return ("efit", degrees, k_f, ext_f == 3), {
            "polflux": p_psi,
            "rBphi": p_f,
            "gradient": float(field.poloidal_flux_gradient),
        }
    if kind is CircularFluxSurfaceField:
        return ("circular",), {
            "B_T_axis": float(field.B_T_axis),
            "R_axis": float(field.R_axis),
            "a": float(field.minor_radius_a),
            "B_p_a": float(field.B_p_a),
        }
    raise NotImplementedError(
        f"derivative_method='jax' does not support the field {kind.__name__}: "
        "use InterpolatedField_Cylindrical, EFITField or "
        "CircularFluxSurfaceField, or derivative_method='finite-difference'"
    )


def _profile_spec(profile) -> Tuple[tuple, Dict[str, Any]]:
    if profile is None:
        return ("none",), {}
    kind = type(profile)
    if kind not in (
        SmoothingSplineFit,
        LinearFit,
        QuadraticFit,
        TanhFit,
        PolynomialFit,
    ):
        raise NotImplementedError(
            f"derivative_method='jax' does not support the profile "
            f"{getattr(kind, '__name__', kind)}: use SmoothingSplineFit, LinearFit, "
            "QuadraticFit, TanhFit or PolynomialFit, or "
            "derivative_method='finite-difference'"
        )
    psi_0 = {"psi_0": float(profile.poloidal_flux_zero_profile)}
    if kind is SmoothingSplineFit:
        p, k, ext = _univariate_params(profile.spline)
        if ext not in (0, 3):
            raise NotImplementedError(
                f"derivative_method='jax': profile spline with ext={ext}"
            )
        return ("spline", k, ext == 3), {**psi_0, "spline": p}
    if kind is LinearFit:
        return ("linear",), {**psi_0, "ne_0": float(profile.ne_0)}
    if kind is QuadraticFit:
        return ("quadratic",), {**psi_0, "ne_0": float(profile.ne_0)}
    if kind is TanhFit:
        return ("tanh",), {
            **psi_0,
            "ne_0": float(profile.ne_0),
            "ne_1": float(profile.ne_1),
        }
    coefficients = np.asarray(profile.coefficients, dtype=float)
    return ("polynomial", len(coefficients)), {**psi_0, "coefficients": coefficients}


def _field_RZ(static, p, R, Z):
    """(B_R, B_T, B_Z) and the normalised poloidal flux at (R, Z)"""
    kind = static[0]
    if kind == "interpolated":
        degrees = dict(zip(("B_R", "B_T", "B_Z", "polflux"), static[1]))
        B = [_spline2d(p[n], degrees[n], R, Z) for n in ("B_R", "B_T", "B_Z")]
        psi = _spline2d(p["polflux"], degrees["polflux"], R, Z)
        return B, psi
    if kind == "efit":
        _, degrees, k_f, hold_f = static
        psi = _spline2d(p["polflux"], degrees, R, Z)
        dpsi_dR, dpsi_dZ = _spline2d_gradient(p["polflux"], degrees, R, Z)
        B_R = -dpsi_dZ * p["gradient"] / R
        B_Z = dpsi_dR * p["gradient"] / R
        B_T = _spline1d(p["rBphi"], k_f, psi, hold_f) / R
        return [B_R, B_T, B_Z], psi
    # "circular"
    R_axis, a, B_p_a = p["R_axis"], p["a"], p["B_p_a"]
    B_R = B_p_a * R_axis * Z / (R * a)
    B_T = p["B_T_axis"] * (R_axis / R)
    B_Z = -B_p_a * R_axis * (R - R_axis) / (R * a)
    psi = ((R - R_axis) ** 2 + Z**2) / a**2
    return [B_R, B_T, B_Z], psi


# Half-width of the band about the plasma entry's poloidal flux, relative to
# it, where `_profile` takes its derivatives from the plasma side
_EDGE_BAND = 1e-9


def _profile(static, p, psi, psi_enter):
    """`scotty.profile_fit.ProfileFit.__call__`: the fit, zero beyond the
    zero point psi_0, and clipped at zero.

    The value is exactly Scotty's. The derivatives are the fit's wherever it
    is used and positive, and zero elsewhere, except within `_EDGE_BAND` of
    psi_enter, the poloidal flux where the ray enters the plasma, where they
    are the fit's at or inside psi_enter (the plasma side) whatever rounding
    gives. The entry is where the density starts (`poloidal_flux_enter`): a
    kink of the profile, at psi_0 or, for a `SmoothingSplineFit` whose data
    end inside psi_0, at the data end, beyond which the spline is held
    constant. There Scotty's finite differences step into the plasma
    (``auto_delta_sign``), while the exact derivative of the clipped or held
    form would take the vacuum side whenever psi rounds onto or beyond the
    kink, or the fit to zero or below. That swapped the sides between
    launches one ulp apart, and the ray's first steps from the entry with
    them (seen on a spherical-tokamak ray at rtol 1e-4); at a data end it gave the vacuum side
    at the entry itself. Within the band beyond psi_enter the fit's
    derivatives are taken at psi_enter."""
    kind = static[0]
    psi_0 = p["psi_0"]

    def fit(x):
        if kind == "spline":
            return _spline1d(p["spline"], static[1], x, static[2])
        if kind == "linear":
            return p["ne_0"] - (p["ne_0"] / psi_0) * x
        if kind == "quadratic":
            return p["ne_0"] * (1 - (x / psi_0) ** 2)
        if kind == "tanh":
            return p["ne_0"] * jnp.tanh(p["ne_1"] * (x - psi_0))
        # "polynomial", by Horner's rule as np.polyval
        coefficients = p["coefficients"]
        value = jnp.zeros_like(x)
        for j in range(static[1]):
            value = value * x + coefficients[j]
        return value

    value = fit(psi)
    inside = psi <= psi_0
    clipped = jnp.where(inside, jnp.maximum(value, 0.0), 0.0)
    at_edge = jnp.abs(psi - psi_enter) <= _EDGE_BAND * jnp.maximum(
        1.0, jnp.abs(psi_enter)
    )
    # psi_enter in value, with psi's derivatives, where psi is in the band
    # beyond psi_enter
    psi_plasma = jnp.where(
        at_edge & (psi > psi_enter),
        psi_enter + (psi - jax.lax.stop_gradient(psi)),
        psi,
    )
    differentiated = jnp.where((inside & (value > 0)) | at_edge, fit(psi_plasma), 0.0)
    # Value of `clipped`, derivatives of `differentiated`
    return differentiated + jax.lax.stop_gradient(clipped - differentiated)


##################################################
#
# THE HAMILTONIAN
#
##################################################


def _H(v, p, static, profile=_profile):
    """Scotty's cold-plasma H at v = (R, zeta, Z, K_R, K_zeta, K_Z): the
    same steps as `Hamiltonian.__call__` and `scotty.fun_general`'s Booker
    functions. ``profile`` evaluates the density and the temperature, with
    the arguments of `_profile` (`scotty.jax_ray_solver` gives its own)"""
    field_static, density_static, temperature_static = static
    R, _, Z, K_R, K_zeta, K_Z = v
    B, psi = _field_RZ(field_static, p["field"], R, Z)
    n_e = profile(density_static, p["density"], psi, p["psi_enter"])
    m_e = constants.m_e
    if temperature_static[0] != "none":
        # `find_electron_mass`: Mazzucato's relativistic correction
        T_e = profile(temperature_static, p["temperature"], psi, p["psi_enter"])
        m_e = (1 + T_e * 4.892 * 10 ** (-3)) * constants.m_e
    omega = p["omega"]

    B_vec = jnp.stack(B)
    B_magnitude = jnp.sqrt(B_vec @ B_vec)
    b_hat = B_vec / B_magnitude
    K_vec = jnp.stack([K_R, K_zeta / R, K_Z])
    K_magnitude = jnp.sqrt(K_vec @ K_vec)
    sin_theta_m_sq = (b_hat @ (K_vec / K_magnitude)) ** 2

    # X is Omega_pe^2 / Omega^2 (the squared ratio of the plasma frequency to
    # the beam's), computed from n_e directly rather than as the square of
    # Scotty's Omega_pe / Omega, whose sqrt has an infinite derivative where
    # n_e = 0 (outside the plasma); Y is Omega_ce / Omega (the ratio of the
    # electron cyclotron frequency to the beam's)
    X = constants.e**2 * (n_e * 1e19) / (constants.epsilon_0 * m_e * omega**2)
    Y = constants.e * B_magnitude / (m_e * omega)
    eps_para = 1 - X
    eps_perp = 1 - X / (1 - Y**2)
    eps_g = -X * Y / (1 - Y**2)
    alpha = eps_para * sin_theta_m_sq + eps_perp * (1 - sin_theta_m_sq)
    beta = -eps_perp * eps_para * (1 + sin_theta_m_sq) - (
        eps_perp**2 - eps_g**2
    ) * (1 - sin_theta_m_sq)
    gamma = eps_para * (eps_perp**2 - eps_g**2)
    cos_theta_m_sq = 1 - sin_theta_m_sq
    # The discriminant of `find_Booker_root`,
    #   (eps_perp^2 - eps_g^2 - eps_para eps_perp)^2 cos^4 + 4 eps_para^2 eps_g^2 sin^2,
    # with eps_perp^2 - eps_g^2 - eps_para eps_perp = -X Y^2 / (1 - Y^2) and
    # eps_g = -X Y / (1 - Y^2), is X^2 Y^2 / (1 - Y^2)^2 times the bracket below.
    # Taking the factor X (= Omega_pe^2 / Omega^2) out of the sqrt gives the
    # same function, but one whose derivatives stay finite as
    # Omega_pe^2 / Omega^2 -> 0: sqrt(disc) itself has an infinite derivative
    # there, and its second derivative by autodiff is a difference of two
    # Omega^2 / Omega_pe^2 terms, which cancel badly at the plasma edge
    sqrt_disc = (
        p["mode"]
        * X
        * Y
        / jnp.abs(1 - Y**2)
        * jnp.sqrt(Y**2 * cos_theta_m_sq**2 + 4 * eps_para**2 * sin_theta_m_sq)
    )
    # `find_Booker_root`: the form whose denominator can't cancel. In vacuum
    # (Omega_pe = 0) both forms give the root -1 for either mode
    stable = p["mode"] * beta > 0
    denominator_1 = jnp.where(stable, beta + sqrt_disc, 1.0)
    denominator_2 = jnp.where(stable, 1.0, 2 * alpha)
    root = jnp.where(
        stable, 2 * gamma / denominator_1, (beta - sqrt_disc) / denominator_2
    )
    return (K_magnitude / p["wavenumber"]) ** 2 + root


def _first(v, p, static):
    return jax.grad(_H)(v, p, static)


def _both(v, p, static):
    gradient = jax.grad(_H)
    return gradient(v, p, static), jax.jacfwd(gradient)(v, p, static)


_jit_H = jax.jit(_H, static_argnums=2)
_jit_first = jax.jit(_first, static_argnums=2)
_jit_both = jax.jit(_both, static_argnums=2)
_jit_first_batch = jax.jit(jax.vmap(_first, in_axes=(0, None, None)), static_argnums=2)
_jit_both_batch = jax.jit(jax.vmap(_both, in_axes=(0, None, None)), static_argnums=2)


def _check_64_bit() -> None:
    """Raise a `RuntimeError` if JAX's 64-bit mode, switched on when this
    module was imported, has been switched off since: the derivatives would
    silently be in single precision"""
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "derivative_method='jax' needs JAX's 64-bit mode (jax_enable_x64), "
            "which scotty.jax_hamiltonian switched on but other code in this "
            "process has switched off since"
        )


def _padded_size(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def _poloidal_flux_enter(hamiltonian) -> float:
    """Where the ray enters the plasma, about which `_profile` takes the
    plasma side: the Hamiltonian's ``poloidal_flux_enter`` (set by
    `scotty.beam_me_up.beam_me_up`), or if that is ``None``, the density's
    zero point, or the end of its data if they end inside it, as
    `scotty.checks.Parameters.set_poloidal_flux_enter` starts from"""
    given = getattr(hamiltonian, "poloidal_flux_enter", None)
    if given is not None:
        return float(given)
    density = hamiltonian.density
    psi_enter = float(density.poloidal_flux_zero_profile)
    data_end = getattr(density, "poloidal_flux_data_end", None)
    if data_end is not None and data_end < psi_enter:
        psi_enter = float(data_end)
    return psi_enter


class JaxDerivatives:
    """The derivatives of one `scotty.hamiltonian.Hamiltonian` by JAX.

    Parameters
    ----------
    hamiltonian : scotty.hamiltonian.Hamiltonian
        Cylindrical, with a supported field and profiles (see the module)
    """

    def __init__(self, hamiltonian):
        _check_64_bit()  # The parameters below would be in single precision
        field_static, field_params = _field_spec(hamiltonian.field)
        density_static, density_params = _profile_spec(hamiltonian.density)
        temperature_static, temperature_params = _profile_spec(hamiltonian.temperature)
        self.static = (field_static, density_static, temperature_static)
        self.params = jax.tree_util.tree_map(
            jnp.asarray,
            {
                "field": field_params,
                "density": density_params,
                "temperature": temperature_params,
                "omega": float(hamiltonian.angular_frequency),
                "wavenumber": float(hamiltonian.wavenumber),
                "mode": float(hamiltonian.mode_flag),
                "psi_enter": _poloidal_flux_enter(hamiltonian),
            },
        )

    def H(self, q, K) -> np.ndarray:
        """H at one point, from the JAX version (for checks)"""
        _check_64_bit()
        v = np.concatenate([np.asarray(q, float), np.asarray(K, float)])
        return np.asarray(_jit_H(jnp.asarray(v), self.params, self.static))

    def derivatives(self, q, K, second_order: bool = False) -> Dict[str, Any]:
        """As `scotty.hamiltonian.Hamiltonian.derivatives`: the same keys in
        the same order, scalars for one point and (N,) arrays for N"""
        _check_64_bit()
        q = np.asarray(q, dtype=float)
        K = np.asarray(K, dtype=float)
        if q.shape != K.shape or q.ndim not in (1, 2) or q.shape[0] != 3:
            raise ValueError(
                f"q and K must both be (3,) or (3, N), but got {q.shape} and {K.shape}"
            )
        single = q.ndim == 1
        if single:
            v = jnp.asarray(np.concatenate([q, K]))
            out = (_jit_both if second_order else _jit_first)(
                v, self.params, self.static
            )
        else:
            n = q.shape[1]
            V = np.concatenate([q, K]).T  # (N, 6)
            size = _padded_size(n)
            if size > n:
                V = np.concatenate([V, np.repeat(V[:1], size - n, axis=0)])
            out = (_jit_both_batch if second_order else _jit_first_batch)(
                jnp.asarray(V), self.params, self.static
            )
        if second_order:
            gradient, hessian = (np.asarray(a) for a in out)
        else:
            gradient, hessian = np.asarray(out), None
        if not single:
            gradient = gradient[:n]
            hessian = None if hessian is None else hessian[:n]

        def pick(array, *indices):
            value = array[(..., *indices)]
            return value[()] if single else value

        dH: Dict[str, Any] = {
            name: pick(gradient, _INDEX[name[len("dH_d") :]])
            for name in FIRST_ORDER_NAMES
        }
        # H doesn't depend on zeta, so this is 0 already; make it the same
        # zeros as the finite-difference version
        dH["dH_dzeta"] = np.zeros_like(dH["dH_dR"])
        if second_order:
            for name, (a, b) in SECOND_ORDER_PAIRS.items():
                dH[name] = pick(hessian, _INDEX[a], _INDEX[b])
        return dH
