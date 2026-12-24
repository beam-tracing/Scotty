# -*- coding: utf-8 -*-
# Copyright 2018 - 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

"""Doppler backscattering (DBS): the filter functions and the backscattered
wavenumbers along the beam, stored in the output group ``diagnostics/dbs``.
Moved from `scotty.analysis`"""

import logging
from typing import Optional, Tuple

import numpy as np
from scipy import constants as const
import xarray as xr

from scotty.antenna.gaussian import find_waist
from scotty.checks import VALID_FIELDS
from scotty.data_io import CARTESIAN_VECTOR_COMPONENTS
from scotty.fun_general import (
    dot,
    make_unit_vector_from_cross_product,
)
from scotty.hamiltonian import Hamiltonian
from scotty.launch import POLARISATION_PROBE_DENSITY, _mode_polarisations
from scotty.profile_fit import ProfileFitLike

log = logging.getLogger(__name__)


def plasma_trapezoid_terms(y, x, psi, psi_enter):
    """The trapezoid terms of the integral of ``y`` over ``x``, counting only
    the plasma, psi <= ``psi_enter`` (no turbulence in vacuum). A step with
    one end outside counts from the edge, found by interpolating psi linearly
    across the step (psi is smooth there, unlike n_e, which is clipped at 0
    outside and may be flat at the edge), with ``y`` interpolated linearly
    to the edge. The integral then stays second order and continuous as
    points cross the edge (a mask of whole steps would make it first order
    and jump as a point crosses). The edge is the one the ray solve stops at
    (tau_leave). Returns one term per step"""
    y_a, y_b, p_a, p_b = y[:-1], y[1:], psi[:-1], psi[1:]
    dx = x[1:] - x[:-1]
    in_a, in_b = p_a <= psi_enter, p_b <= psi_enter
    crossing = in_a != in_b
    dp = np.where(crossing, p_b - p_a, 1.0)
    # Where along the step (0 at a, 1 at b) psi reaches psi_enter
    t = np.clip(np.where(crossing, (psi_enter - p_a) / dp, 0.0), 0.0, 1.0)
    y_edge = y_a + t * (y_b - y_a)
    whole = 0.5 * (y_a + y_b) * dx
    enter = 0.5 * (y_edge + y_b) * (1 - t) * dx
    leave = 0.5 * (y_a + y_edge) * t * dx
    return np.where(
        in_a & in_b,
        whole,
        np.where(in_b & ~in_a, enter, np.where(in_a & ~in_b, leave, 0.0)),
    )


def integral_along_ray(integrand, path_length, psi, psi_enter, end_dl):
    """The integral of ``integrand`` over ``path_length`` along the ray,
    counting only the plasma (`plasma_trapezoid_terms`), plus the end slab of
    length ``end_dl`` beyond the last point when that point is inside the
    plasma (psi <= ``psi_enter``). Over the slab the integrand is
    extrapolated linearly in the path length from the last two points, and
    clamped at 0 (the filter functions and spectra are not negative)."""
    integrand = np.asarray(integrand)
    result = float(
        np.sum(plasma_trapezoid_terms(integrand, path_length, psi, psi_enter))
    )
    if end_dl > 0 and len(integrand) > 1 and psi[-1] <= psi_enter:
        slope = (integrand[-1] - integrand[-2]) / (path_length[-1] - path_length[-2])
        at_leave = max(integrand[-1] + slope * end_dl, 0.0)
        result = result + 0.5 * (integrand[-1] + at_leave) * end_dl
    return result


def _zero_density_polarisation(analysis, e_hat, angular_frequency, inside):
    """`e_hat` with its points at or below `POLARISATION_PROBE_DENSITY`
    replaced by the zero-density limit of the beam's mode, if they are inside the
    plasma (``inside``) or next to a point that is: the integrals use no others.

    At zero density the O- and X-modes are degenerate, so the eigenvector in
    `analysis` there (for example at the last output point, where the beam
    leaves the plasma) is any vector transverse to K. Each root's
    polarisation still tends to a distinct limit (`_mode_polarisations`);
    take the one nearest, in |e1* . e2|, the polarisation at the nearest point
    above the probe density (the beam's own mode). If there is no such point,
    `e_hat` is returned unchanged.
    """
    n_e = np.asarray(analysis["electron_density"][()])
    used = inside.copy()
    used[1:] |= inside[:-1]
    used[:-1] |= inside[1:]
    low = np.flatnonzero(used & (n_e <= POLARISATION_PROBE_DENSITY))
    high = np.flatnonzero(n_e > POLARISATION_PROBE_DENSITY)
    if low.size == 0 or high.size == 0:
        return e_hat
    B_magnitude = np.asarray(analysis["B_magnitude"][()])
    theta_m = np.asarray(analysis["theta_m"][()])
    temperature = analysis.get("electron_temperature")
    e_hat = e_hat.copy()
    for i in low:
        j = high[np.argmin(np.abs(high - i))]
        limits = _mode_polarisations(
            angular_frequency,
            float(B_magnitude[i]),
            float(theta_m[i]),
            float(n_e[i]),
            None if temperature is None else float(temperature[()][i]),
        )
        e_hat[i] = max(limits.values(), key=lambda e: abs(np.vdot(e_hat[j], e)))
    return e_hat


def field_line_pieces(
    Psi_xx,
    Psi_xy,
    Psi_yy,
    Psi_xg,
    Psi_yg,
    Psi_gg,
    sin_theta,
    b_hat_dot_grad_bhat_dot_K,
    y_hat_dot_grad_bhat_dot_K,
    K_magnitude,
):
    r"""The beam and mismatch pieces from the beam's curvature matrix in the
    plane of b_hat and y_hat, rather than the plane perpendicular to the ray (x_hat
    and y_hat), which `M_xx`, `M_xy` and `M_yy` use.

    The turbulence is constant along the magnetic field, so the backscattered power
    is that of the beam's E^2 summed along each field line. With
    b_hat = -(cos(theta) x_hat + sin(theta) g_hat), the matrix needed is

        M_bb = b_hat . Psi . b_hat + b_hat . grad(b_hat) . K
        M_by = b_hat . Psi . y_hat + y_hat . grad(b_hat) . K
        M_yy = Psi_yy

    where Psi is the 3D matrix, so its components along the ray enter. At each
    point where theta = 0, the beam piece and the tolerance are those of the plane
    perpendicular to the ray; M_by has the opposite sign to M_xy, as b_hat = -x_hat.

    Returns M_bb, M_by, the beam piece without the factor
    beam_waist det(Im(Psi_w)) / sqrt(2), and the mismatch tolerance. The tolerance goes
    with sin(theta_m), not theta_m: the mismatch piece is
    exp(-2 sin(theta_m)^2 / delta_theta_m^2)."""
    cos_theta = np.sqrt(1 - sin_theta**2)
    M_bb = (
        cos_theta**2 * Psi_xx
        + 2 * sin_theta * cos_theta * Psi_xg
        + sin_theta**2 * Psi_gg
        + b_hat_dot_grad_bhat_dot_K
    )
    M_by = -cos_theta * Psi_xy - sin_theta * Psi_yg + y_hat_dot_grad_bhat_dot_K
    # Im(M_yy^-1) and the rest, written without the determinant
    width_y = np.imag(Psi_yy - M_by**2 / M_bb)
    beam_piece = cos_theta / (np.abs(M_bb) * np.sqrt(width_y))
    delta_theta_m = (
        1
        / np.sqrt(-np.imag(1 / M_bb) - np.imag(M_by / M_bb) ** 2 / width_y)
        / K_magnitude
    )
    return M_bb, M_by, beam_piece, delta_theta_m


def dbs_analysis(
    inputs: xr.Dataset,
    solver_output: xr.Dataset,
    analysis: xr.Dataset,
    hamiltonian: Hamiltonian,
    hamiltonian_other: Hamiltonian,
    field: VALID_FIELDS,
    density_fit: ProfileFitLike,
    temperature_fit: Optional[ProfileFitLike],
) -> Tuple[dict, dict]:
    r"""The Doppler backscattering analysis of a traced beam: the
    backscattered wavenumbers, the mismatch, the filter functions
    (``filterfun_*``) and the localisation along the beam, from the inputs,
    the solver output and the beam analysis (`scotty.analysis.basic_analysis`).

    Returns the variables and the coordinates of the output group
    ``diagnostics/dbs``, as two dicts for an `xarray.Dataset`. Some of the
    variables belong to the ``beam`` group (`scotty.data_io.BEAM_FROM_DBS`), and
    `scotty.data_io.to_output_tree` puts them there."""
    log.info(f"""\n
    ##################################################
    #
    # DOPPLER BACKSCATTERING ANALYSIS ROUTINE
    #
    ##################################################
    """)

    log.debug(f"Performing analysis on ray-tracing results")

    cart = bool(inputs["geometry"] == "cartesian")
    btf = not bool(inputs["ray_tracing_flag"])
    tau = np.array(solver_output["tau"][()])
    len_tau = len(tau)
    beam_path_length = np.array(analysis["beam_path_length"][()])
    dbs_analysis_dict = {}

    # The output points stop one step short of tau_leave, where the ray stops, so
    # a trapezoid over them converges only at first order in the step if the
    # integrand is still large there. Each integral along the ray therefore adds
    # the end slab from tau[-1] to tau_leave, of length |g| dtau with |g| at the
    # last point, if the ray left the plasma there. Not at a resonance, where
    # the integrand is not bounded
    end_slab_dl = 0.0
    if bool(solver_output["left_plasma"][()]):
        end_slab_dtau = float(solver_output["tau_leave"][()]) - tau[-1]
        end_slab_dl = float(np.array(analysis["g_magnitude"][()])[-1]) * end_slab_dtau

    # No turbulence in vacuum: the integrals count only the plasma, psi <=
    # poloidal_flux_enter, from the edge. `in_plasma` marks the points inside;
    # it is not the integrals' weights (a step across the edge counts in part)
    psi_path = np.asarray(analysis["polflux"][()])
    psi_enter = float(inputs["poloidal_flux_enter"][()])
    inside = psi_path <= psi_enter
    dbs_analysis_dict["in_plasma"] = (["tau"], inside)

    def integral_dl(integrand):
        return integral_along_ray(
            integrand, beam_path_length, psi_path, psi_enter, end_slab_dl
        )

    ##################################################
    log.debug("Find cos(theta) and d(theta)/d(tau)")
    ##################################################

    y_hat_cart = np.array(analysis["y_hat_cartesian"][()])  # (N,3)
    g_hat_cart = np.array(analysis["g_hat_cartesian"][()])  # (N,3)
    x_hat_cart = np.array(analysis["x_hat_cartesian"][()])  # (N,3)
    b_hat_cart = np.array(analysis["b_hat_cartesian"][()])  # (N,3)
    k_perp1_hat = make_unit_vector_from_cross_product(y_hat_cart, b_hat_cart)
    sin_theta = -dot(x_hat_cart, k_perp1_hat)
    theta = np.sign(sin_theta) * np.arcsin(np.abs(sin_theta))
    cos_theta = np.cos(theta)

    dbs_analysis_dict.update(
        {
            "k_perp1_hat": (["tau", "col_cart"], k_perp1_hat),
            "sin_theta": (["tau"], sin_theta),
            "cos_theta": (["tau"], cos_theta),
            "theta": (["tau"], theta),  # in radians
            "d_theta_d_tau": (["tau"], np.gradient(theta, tau)),
        }
    )

    ##################################################
    log.debug("Find k_perp_bs components")
    ##################################################

    theta_m = np.array(analysis["theta_m"][()])  # (N,)
    dpolflux_dX = np.array(analysis["dpolflux_dX"][()])  # (N,)
    dpolflux_dY = np.array(analysis["dpolflux_dY"][()])  # (N,)
    dpolflux_dZ = np.array(analysis["dpolflux_dZ"][()])  # (N,)
    K_magnitude = np.array(solver_output["K_output_magnitude"][()])  # (N,)
    normal_vec = np.stack((dpolflux_dX, dpolflux_dY, dpolflux_dZ), axis=1)  # (N,3)
    normal_magnitude = np.linalg.norm(normal_vec, axis=1)  # (N,)
    normal_hat = normal_vec / normal_magnitude[:, np.newaxis]  # (N,3)
    binormal_hat = make_unit_vector_from_cross_product(b_hat_cart, normal_hat)  # (N,3)
    k_perp1_bs = -2 * K_magnitude * np.cos(theta + theta_m) / cos_theta  # (N,)
    # normal_hat and binormal_hat span the plane perpendicular to b_hat, which
    # contains k_perp1_hat, so these add in quadrature to k_perp1_bs; tested in
    # tests/test_analysis_outputs.py
    k_perp1_bs_normal = k_perp1_bs * dot(k_perp1_hat, normal_hat)
    k_perp1_bs_binormal = k_perp1_bs * dot(k_perp1_hat, binormal_hat)

    dbs_analysis_dict.update(
        {
            "normal_hat": (["tau", "col_cart"], normal_hat),
            "binormal_hat": (["tau", "col_cart"], binormal_hat),
            "k_perp1_bs": (["tau"], k_perp1_bs),
            "k_perp1_bs_normal": (["tau"], k_perp1_bs_normal),
            "k_perp1_bs_binormal": (["tau"], k_perp1_bs_binormal),
        }
    )

    ##################################################
    log.debug("Find grad_bhat stuff")
    ##################################################

    grad_bhat = np.array(analysis["grad_bhat_cartesian"][()])  # (N,3,3)
    xhat_dot_grad_bhat_dot_xhat = dot(x_hat_cart, dot(grad_bhat, x_hat_cart))
    xhat_dot_grad_bhat_dot_yhat = dot(x_hat_cart, dot(grad_bhat, y_hat_cart))
    xhat_dot_grad_bhat_dot_ghat = dot(x_hat_cart, dot(grad_bhat, g_hat_cart))
    yhat_dot_grad_bhat_dot_xhat = dot(y_hat_cart, dot(grad_bhat, x_hat_cart))
    yhat_dot_grad_bhat_dot_yhat = dot(y_hat_cart, dot(grad_bhat, y_hat_cart))
    yhat_dot_grad_bhat_dot_ghat = dot(y_hat_cart, dot(grad_bhat, g_hat_cart))

    dbs_analysis_dict.update(
        {
            "xhat_dot_grad_bhat_dot_xhat": (["tau"], xhat_dot_grad_bhat_dot_xhat),
            "xhat_dot_grad_bhat_dot_yhat": (["tau"], xhat_dot_grad_bhat_dot_yhat),
            "xhat_dot_grad_bhat_dot_ghat": (["tau"], xhat_dot_grad_bhat_dot_ghat),
            "yhat_dot_grad_bhat_dot_xhat": (["tau"], yhat_dot_grad_bhat_dot_xhat),
            "yhat_dot_grad_bhat_dot_yhat": (["tau"], yhat_dot_grad_bhat_dot_yhat),
            "yhat_dot_grad_bhat_dot_ghat": (["tau"], yhat_dot_grad_bhat_dot_ghat),
        }
    )

    if btf:
        ##################################################
        log.debug("Find wavenumber resolution and mismatch attenuation")
        ##################################################

        Psi_xx = np.array(analysis["Psi_xx"][()])
        Psi_xy = np.array(analysis["Psi_xy"][()])
        Psi_yy = np.array(analysis["Psi_yy"][()])
        M_xx = Psi_xx + (k_perp1_bs / 2) * xhat_dot_grad_bhat_dot_ghat
        M_xy = Psi_xy + (k_perp1_bs / 2) * yhat_dot_grad_bhat_dot_ghat
        M_yy = Psi_yy
        det_M_w = M_xx * M_yy - M_xy**2
        M_w_inv_xx = M_yy / det_M_w
        M_w_inv_xy = -M_xy / det_M_w
        M_w_inv_yy = M_xx / det_M_w
        delta_k_perp2 = 2 * np.sqrt(-1 / np.imag(M_w_inv_yy))
        # The k_perp2 that is backscattered, where the exponent of the k_perp2
        # integrand, -2 Im(M_xy^-1) K theta_m k_perp2 + Im(M_yy^-1) k_perp2^2 / 2,
        # peaks; zero at zero mismatch. It's along u2 = b_hat x g_hat / |b_hat x
        # g_hat|, which is y_hat, as k_perp1 is along k_perp1_hat (u1)
        k_perp2_bs = (
            2 * K_magnitude * theta_m * np.imag(M_w_inv_xy) / np.imag(M_w_inv_yy)
        )
        k_perp2_bs_normal = k_perp2_bs * dot(y_hat_cart, normal_hat)
        k_perp2_bs_binormal = k_perp2_bs * dot(y_hat_cart, binormal_hat)

        dbs_analysis_dict.update(
            {
                "M_xx": (["tau"], M_xx),
                "M_xy": (["tau"], M_xy),
                "M_yy": (["tau"], M_yy),
                "det_M_w": (["tau"], det_M_w),
                "M_w_inv_xx": (["tau"], M_w_inv_xx),
                "M_w_inv_xy": (["tau"], M_w_inv_xy),
                "M_w_inv_yy": (["tau"], M_w_inv_yy),
                "delta_k_perp2": (["tau"], delta_k_perp2),
                "k_perp2_bs": (["tau"], k_perp2_bs),
                "k_perp2_bs_normal": (["tau"], k_perp2_bs_normal),
                "k_perp2_bs_binormal": (["tau"], k_perp2_bs_binormal),
            }
        )

    else:
        log.debug(
            "No beam-tracing results; skipping wavenumber resolution and mismatch attenuation"
        )

    ##################################################
    log.debug(f"Finding the polarisation piece (filterfun_p)")
    ##################################################

    zero = np.zeros(len_tau, dtype=np.float64)
    e_hat = np.array(analysis["e_hat"][()])
    w_launch = hamiltonian.angular_frequency
    e_hat = _zero_density_polarisation(analysis, e_hat, w_launch, inside)
    e_hat_conj = np.conjugate(e_hat)

    # filterfun_p = (Omega^2 epsilon_0 m_e / e^2)^2 |e* . (epsilon - 1) . e|^2 / n_e^2.
    # epsilon - 1 is (Omega_pe^2 / Omega^2) times a tensor C that depends on
    # Omega_ce / Omega but not on n_e (with the same relativistic m_e in
    # Omega_pe and Omega_ce). The prefactor cancels Omega_pe^2 / Omega^2
    # exactly, so filterfun_p = |e* . C . e|^2, finite as n_e -> 0 (where the
    # beam leaves the plasma). Computing it from C avoids dividing one small
    # number by another, and gives the right value at n_e = 0
    omega_ce_ratio = np.array(analysis["normalised_omega_ce"][()])  # Omega_ce / Omega
    one_minus_ratio2 = 1 - omega_ce_ratio**2
    C_11 = -1 / one_minus_ratio2
    C_12 = -omega_ce_ratio / one_minus_ratio2  # epsilon_12 / (Omega_pe^2 / Omega^2)
    C_bb = -np.ones_like(omega_ce_ratio)
    C = np.block(
        [
            [[C_11], [1j * C_12], [zero]],
            [[-1j * C_12], [C_11], [zero]],
            [[zero], [zero], [C_bb]],
        ]
    ).T
    filterfun_p = np.abs(dot(e_hat_conj, dot(C, e_hat))) ** 2

    dbs_analysis_dict.update(
        {
            # 0 outside the plasma. The integrals take it unmasked, for the steps across
            # the edge
            "filterfun_p": (["tau"], np.where(inside, filterfun_p, 0.0)),
            "int_filterfun_p_dl": ([], integral_dl(filterfun_p)),
        }
    )

    ##################################################
    log.debug(f"Finding the ray piece (filterfun_r)")
    ##################################################

    g_magnitude_Cardano = np.array(analysis["g_magnitude_Cardano"][()])
    filterfun_r = (2 * const.c / w_launch) ** 2 / g_magnitude_Cardano**2
    # needed by filterfun_b and delta_ne_sq; delta_ne_sq is also computed for ray tracing only
    launch_wavenumber = hamiltonian.wavenumber

    dbs_analysis_dict.update(
        {
            "filterfun_r": (["tau"], filterfun_r),
            "int_filterfun_r_dl": ([], integral_dl(filterfun_r)),
        }
    )

    if btf:
        ##################################################
        log.debug(f"Finding the beam piece (filterfun_b)")
        ##################################################

        det_Im_Psi_w = np.imag(Psi_xx) * np.imag(Psi_yy) - np.imag(Psi_xy) ** 2
        if str(inputs["launch_flag"].values) == "plasma":
            # filterfun_b is normalised by the waist of the beam the antenna
            # launches; a plasma launch has no antenna beam
            log.warning(
                "`launch_flag` = 'plasma': there is no launched beam, so "
                "`beam_waist`, and with it filterfun_b and filterfun_all, are NaN"
            )
            beam_waist = np.nan
        else:
            launch_beam_width = float(inputs["launch_beam_width"][()])
            launch_beam_curv = float(inputs["launch_beam_curvature"][()])
            beam_waist = find_waist(
                launch_beam_width, launch_wavenumber, launch_beam_curv
            )
        filterfun_b = (beam_waist * det_Im_Psi_w) / (
            np.sqrt(2) * np.abs(det_M_w) * np.sqrt(-np.imag(M_w_inv_yy))
        )

        dbs_analysis_dict.update(
            {
                "det_Im_Psi_w": (["tau"], det_Im_Psi_w),
                "beam_waist": beam_waist,
                "filterfun_b": (["tau"], filterfun_b),
                "int_filterfun_b_dl": ([], integral_dl(filterfun_b)),
            }
        )

    else:
        log.debug("No beam-tracing results; skipping beam piece (filterfun_b)")

    if btf:
        ##################################################
        log.debug(f"Finding the mismatch piece (filterfun_m)")
        ##################################################

        delta_theta_m = (
            np.sqrt(
                np.imag(M_w_inv_yy)
                / (
                    (np.imag(M_w_inv_xy)) ** 2
                    - np.imag(M_w_inv_xx) * np.imag(M_w_inv_yy)
                )
            )
            / K_magnitude
        )
        filterfun_m = np.exp(-2 * (theta_m / delta_theta_m) ** 2)

        dbs_analysis_dict.update(
            {
                "delta_theta_m": (["tau"], delta_theta_m),
                "filterfun_m": (["tau"], filterfun_m),
                "int_filterfun_m_dl": ([], integral_dl(filterfun_m)),
            }
        )

        ##################################################
        log.debug("Finding the beam and mismatch pieces along the field lines (*_bhat)")
        ##################################################

        # The same pieces in the plane of b_hat and y_hat (`field_line_pieces`).
        # They differ from those above at finite mismatch, most near the cut-off
        K_cart = np.array(solver_output["K_output_cartesian"][()])  # (N,3)
        grad_bhat_dot_K = dot(grad_bhat, K_cart)
        M_bb, M_by, beam_piece_bhat, delta_theta_m_bhat = field_line_pieces(
            Psi_xx,
            Psi_xy,
            Psi_yy,
            np.array(analysis["Psi_xg"][()]),
            np.array(analysis["Psi_yg"][()]),
            np.array(analysis["Psi_gg"][()]),
            sin_theta,
            dot(b_hat_cart, grad_bhat_dot_K),
            dot(y_hat_cart, grad_bhat_dot_K),
            K_magnitude,
        )
        filterfun_b_bhat = beam_waist * det_Im_Psi_w / np.sqrt(2) * beam_piece_bhat
        filterfun_m_bhat = np.exp(-2 * (np.sin(theta_m) / delta_theta_m_bhat) ** 2)

        dbs_analysis_dict.update(
            {
                "M_bb": (["tau"], M_bb),
                "M_by": (["tau"], M_by),
                "delta_theta_m_bhat": (["tau"], delta_theta_m_bhat),
                "filterfun_b_bhat": (["tau"], filterfun_b_bhat),
                "filterfun_m_bhat": (["tau"], filterfun_m_bhat),
            }
        )

    else:
        log.debug("No beam-tracing results; skipping mismatch piece (filterfun_m)")

    ##################################################
    log.debug(f"Finding the model turbulence spectrum (delta_ne_sq)")
    ##################################################

    # Not a filter function: a model of the spectral density of the density
    # fluctuations at the backscattered k_perp1, a power law normalised to 1 at
    # k_perp1 = -2 K0. It multiplies the filter function in the integrand of the
    # backscattered power

    spectrum_power_laws = ["-10/3", "-13/3"]
    delta_ne_sq = {
        f"delta_ne_sq_{power}": np.array(
            (k_perp1_bs / (-2 * launch_wavenumber)) ** eval(power)
        )
        for power in spectrum_power_laws
    }

    dbs_analysis_dict.update(
        {
            "spectrum_power_laws": spectrum_power_laws,
            **{f"{k}": (["tau"], v) for k, v in delta_ne_sq.items()},
            **{f"int_{k}_dl": ([], integral_dl(v)) for k, v in delta_ne_sq.items()},
        }
    )

    if btf:
        ##################################################
        log.debug(
            "Finding the filter function (filterfun_p * filterfun_r * filterfun_b * filterfun_m)"
        )
        ##################################################

        # Without the turbulence spectrum, which is not part of the filter
        # function: the backscattered power is the integral of filterfun_all
        # times delta_ne_sq along the ray
        filterfun_all = filterfun_p * filterfun_r * filterfun_b * filterfun_m

        dbs_analysis_dict.update(
            {
                "filterfun_all": (["tau"], np.where(inside, filterfun_all, 0.0)),
                "int_filterfun_all_dl": (
                    [],
                    integral_dl(filterfun_all),
                ),
            }
        )

        filterfun_all_bhat = (
            filterfun_p * filterfun_r * filterfun_b_bhat * filterfun_m_bhat
        )
        dbs_analysis_dict.update(
            {
                "filterfun_all_bhat": (
                    ["tau"],
                    np.where(inside, filterfun_all_bhat, 0.0),
                ),
                "int_filterfun_all_bhat_dl": ([], integral_dl(filterfun_all_bhat)),
            }
        )

    else:
        log.debug(
            "No beam-tracing results; skipping the filter function (filterfun_p * filterfun_r * filterfun_b * filterfun_m)"
        )

    dbs_analysis_coords = {
        "tau": np.array(solver_output["tau"][()]),
        "beam_path_length": (["tau"], beam_path_length),
        "beam_path_length_wrt_cutoff": (
            ["tau"],
            np.array(analysis["beam_path_length_wrt_cutoff"][()]),
        ),
        "row_cart": CARTESIAN_VECTOR_COMPONENTS,
        "col_cart": CARTESIAN_VECTOR_COMPONENTS,
    }

    # netCDF complains if keys contian '/' so
    # iterate along the keys and replace those with '_'
    def _replace_slash_with_underscore(d: dict) -> dict:
        return {k.replace("/", "_"): v for k, v in d.items()}

    dbs_analysis_dict_clean = _replace_slash_with_underscore(dbs_analysis_dict)

    return dbs_analysis_dict_clean, dbs_analysis_coords
