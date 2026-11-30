# Copyright 2023 - 2023, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

import logging
import numpy as np
from scipy import constants
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar, root_scalar
from scotty.antenna.gaussian import circular_gaussian_Psi_w
from scotty.boundary_conditions import (
    apply_boundary_conditions,
    check_density_at_entry,
)
from scotty.checks import (
    VALID_FIELDS,
    VALID_LAUNCH_FLAGS,
    VALID_LAUNCH_MODE_FLAGS,
    VALID_PSI_BC_FLAGS,
)
from scotty.fun_general import (
    find_K_labframe_cart_to_cyl,
    find_K_magnitude,
    find_q_labframe_cart_to_cyl,
    find_q_labframe_cyl_to_cart,
    find_Psi_3D_labframe_cart_to_cyl,
    launch_direction_cartesian,
    ray_line,
    poloidal_flux_difference_along_ray_line,
    make_array_3x3,
    find_inverse_2D,
    find_Booker_discriminant,
    find_Booker_root,
    find_Booker_terms,
    find_epsilon_terms,
    find_H_Cardano_eigh,
)
from scotty.geometry import MagneticField_Cylindrical
from scotty.hamiltonian import DielectricTensor, Hamiltonian
from scotty.logger import arr2str
from scotty.typing import FloatArray, ComplexFloatArray
from typing import cast, Optional, Tuple, Union, List, Literal

log = logging.getLogger(__name__)


def max_search_distance(field: VALID_FIELDS, q_launch_cartesian: FloatArray) -> float:
    r"""Length of launch line that reaches every point of the field's domain.

    For a cylindrical field with grid R <= R_max, Z_min <= Z <= Z_max, any point
    of the domain is within :math:`R_l + R_{max}` of the launch point
    horizontally (triangle inequality through the axis, whatever the toroidal
    angles), and within :math:`\max(|Z_{min} - Z_l|, |Z_{max} - Z_l|)`
    vertically. For a Cartesian field it is the distance to the farthest
    corner of the grid's box. This holds for inboard, outboard, off-midplane
    and toroidally steered launches alike. v3 bounded the search the same
    way; v4 had used max(q_launch_cartesian), which is not a length.
    """
    X_l, Y_l, Z_l = q_launch_cartesian
    if isinstance(field, MagneticField_Cylindrical):
        R_coord = getattr(field, "R_coord", None)
        Z_coord = getattr(field, "Z_coord", None)
        if R_coord is not None and Z_coord is not None:
            horizontal = np.hypot(X_l, Y_l) + np.max(R_coord)
            vertical = max(abs(np.min(Z_coord) - Z_l), abs(np.max(Z_coord) - Z_l))
            return float(np.hypot(horizontal, vertical))
    else:
        coords = [getattr(field, f"{k}_coord", None) for k in "XYZ"]
        if all(c is not None for c in coords):
            extents = [(np.min(c), np.max(c)) for c in coords]
            corners = np.array(np.meshgrid(*extents)).reshape(3, -1).T
            distances = np.linalg.norm(corners - q_launch_cartesian, axis=1)
            return float(np.max(distances))

    distance = max(2 * float(np.linalg.norm(q_launch_cartesian)), 1.0)
    log.warning(
        f"{type(field).__name__} has no grid coordinates, so the plasma entry "
        f"search along the launch line uses {distance:.3f} m"
    )
    return distance


def find_plasma_entry_position(
    poloidal_launch_angle_deg_Torbeam: float,
    toroidal_launch_angle_deg_Torbeam: float,
    q_launch: FloatArray,
    launch_flag: VALID_LAUNCH_FLAGS,
    field: VALID_FIELDS,
    poloidal_flux_enter: float,
    boundary_adjust: float = 1e-6,
) -> FloatArray:
    r"""Returns the plasma entry position in cartesian or cylindrical: where
    the launch line first reaches `poloidal_flux_enter` (for a vacuum launch),
    or `q_launch` (for `launch_flag` = "plasma", after checking that it is
    inside the plasma).

    The launch angles are in the TORBEAM convention, measured from the local
    R at the antenna (`launch_direction_cartesian`), so the antenna can be at
    any zeta.

    Raises a `RuntimeError` if the launch line does not reach
    `poloidal_flux_enter` (naming its closest point), or starts inside the
    plasma, or enters the field's domain inside it."""

    log.info(f"Finding plasma entry position")

    # If launch_flag is "plasma", we are already in the plasma
    # so take this as the entry position, after checking it is inside
    if launch_flag == "plasma":
        log.debug(
            f"`launch_flag` = {launch_flag}, so skipping plasma entry position calculations"
        )
        poloidal_flux_launch = float(field.polflux(*q_launch))
        if not poloidal_flux_launch <= poloidal_flux_enter:
            raise ValueError(
                f"`launch_flag` = 'plasma', but `launch_position` = {q_launch} is "
                f"outside the plasma (poloidal flux {poloidal_flux_launch:.6g} > "
                f"`poloidal_flux_enter` = {poloidal_flux_enter}). Use "
                "`launch_flag` = 'vacuum_analytic' or 'vacuum_numerical' to launch "
                "from outside the plasma"
            )
        return q_launch

    # The following calculations will be performed in cartesian and
    # then depending on the geometry we convert accordingly. The following
    # code is equivalent to finding the part of the ray that first enters
    # the plasma and is going deeper. We do this entirely in cartesian
    # coordinates, and then depending on the geometry we convert accordingly.

    if isinstance(field, MagneticField_Cylindrical):
        cart = False
        q_launch_cartesian = find_q_labframe_cyl_to_cart(q_launch)
    else:  # isinstance(field, MagneticField_Cartesian):
        cart = True
        q_launch_cartesian = q_launch
    max_dist = max_search_distance(field, np.asarray(q_launch_cartesian, dtype=float))

    # Defining some wrapper functions for ease
    def _ray_line_wrapper(distance):
        return ray_line(*q_launch_cartesian, distance, poloidal_launch_angle_deg_Torbeam, toroidal_launch_angle_deg_Torbeam)  # type: ignore

    def _poloidal_flux_difference_along_ray_line_wrapper(distance):
        return poloidal_flux_difference_along_ray_line(*q_launch_cartesian, distance, poloidal_launch_angle_deg_Torbeam, toroidal_launch_angle_deg_Torbeam, field.polflux_cartesian, poloidal_flux_enter)  # type: ignore

    # Search the launch line up to the far side of the field's domain
    # (max_search_distance), in sections of 0.01 m, with at least 100 steps

    num_points = int(max(max_dist / 0.01, 100))
    distance_arr = np.linspace(0, max_dist, num_points)

    # We then launch a ray along this line, which is parametrised by the distance along it,
    # calculate the poloidal flux coordinates along this line, filter out
    # the `NaN`s, find the index of the minimum poloidal flux value, and
    # then create a refined array by re-selecting the start and end distances.
    # If the entire array is `NaN`s, then raise error

    X_arr, Y_arr, Z_arr = ray_line(*q_launch_cartesian, distance_arr, poloidal_launch_angle_deg_Torbeam, toroidal_launch_angle_deg_Torbeam)  # type: ignore
    poloidal_flux_arr = field.polflux_cartesian(X_arr, Y_arr, Z_arr)

    if np.isnan(poloidal_flux_arr).all():
        raise RuntimeError(
            "The ray does not intersect the plasma. Check the launch position and the "
            "launch angles: with both angles zero, the beam is launched "
            "horizontally towards the axis"
        )

    def _does_not_intersect(distance):
        """The "does not intersect" error, naming the point of the launch
        line at `distance`, which should be its closest approach"""
        q_closest_approach_cartesian = _ray_line_wrapper(distance)
        q_closest_approach_cylindrical = find_q_labframe_cart_to_cyl(
            q_closest_approach_cartesian
        )
        _str = (
            f"[X,Y,Z] = {arr2str(q_closest_approach_cartesian)}"
            if cart
            else f"[R,zeta,Z] = {arr2str(q_closest_approach_cylindrical)}"
        )
        return RuntimeError(
            f"The ray does not intersect the plasma. Closest point is at {_str}, "
            f"distance in poloidal flux to boundary = "
            f"{_poloidal_flux_difference_along_ray_line_wrapper(distance)}"
        )

    start_idx = np.where(~np.isnan(poloidal_flux_arr))[0][0]
    stop_idx = np.nanargmin(poloidal_flux_arr)

    # A line that starts inside the plasma, or enters the field's domain
    # there, has no vacuum part to search: say so (the refined search below
    # would find no crossing, or a crossing on the way out). A line that
    # starts exactly on `poloidal_flux_enter` enters there if it goes on into
    # the plasma, and otherwise misses it (below)

    if poloidal_flux_arr[start_idx] < poloidal_flux_enter:
        _q = _ray_line_wrapper(distance_arr[start_idx])
        _str = (
            f"[X,Y,Z] = {arr2str(_q)}"
            if cart
            else f"[R,zeta,Z] = {arr2str(find_q_labframe_cart_to_cyl(_q))}"
        )
        raise RuntimeError(
            f"The launch line starts inside the plasma: at {_str}, where it starts "
            f"or enters the field's domain, the poloidal flux is "
            f"{poloidal_flux_arr[start_idx]:.6g} < `poloidal_flux_enter` = "
            f"{poloidal_flux_enter}. Move the antenna out of the plasma, or use "
            "`launch_flag` = 'plasma' to launch from inside it. If the antenna is "
            "outside the field's grid, the grid may not reach "
            "`poloidal_flux_enter` along this line: use a larger grid or a smaller "
            "`poloidal_flux_enter`"
        )

    # If no sample reaches `poloidal_flux_enter`, refine the smallest flux
    # between the samples next to the smallest sample. If it still stays above
    # `poloidal_flux_enter`, the line misses the plasma. This includes a line
    # whose flux is smallest at its first sample (`stop_idx == start_idx`, for
    # example from an antenna inside the field's domain, running away from the
    # plasma), for which the refined distances below would all be equal, which
    # `CubicSpline` rejects. If the refined flux does reach it, the line just
    # grazes the plasma, and the search goes on up to that point. (A crossing
    # between two samples elsewhere on the line, away from the smallest
    # sample, would still be missed.)
    if poloidal_flux_arr[stop_idx] > poloidal_flux_enter:
        lower = distance_arr[max(stop_idx - 1, start_idx)]
        upper = distance_arr[min(stop_idx + 1, num_points - 1)]
        minimum = minimize_scalar(
            _poloidal_flux_difference_along_ray_line_wrapper,
            bounds=(lower, upper),
            method="bounded",
        )
        if np.isfinite(minimum.fun) and minimum.fun <= 0:
            stop_distance_grazing = minimum.x
        else:
            closest = (
                minimum.x
                if np.isfinite(minimum.fun)
                and minimum.fun <= poloidal_flux_arr[stop_idx] - poloidal_flux_enter
                else distance_arr[stop_idx]
            )
            raise _does_not_intersect(closest)
    else:
        stop_distance_grazing = None

    if poloidal_flux_arr[start_idx] == poloidal_flux_enter:
        # The line starts on the boundary. If no sample goes below
        # `poloidal_flux_enter`, it only touches the plasma there (for example
        # from an antenna on the boundary pointing away): it misses. Otherwise
        # the entry is its first point
        if poloidal_flux_arr[stop_idx] >= poloidal_flux_enter:
            raise _does_not_intersect(distance_arr[start_idx])
        boundary_tau = distance_arr[start_idx]
    else:
        start_distance = distance_arr[start_idx]
        stop_distance = (
            distance_arr[stop_idx]
            if stop_distance_grazing is None
            else stop_distance_grazing
        )

        # With the distances of the start and end points, we now create a
        # refined array, get the corresponding poloidal flux values, and
        # feed it into a cubic spline to find the roots (the distances
        # where the poloidal flux is `poloidal_flux_enter`)

        distance_arr_refined = np.linspace(start_distance, stop_distance, num_points)
        poloidal_flux_arr_refined = field.polflux_cartesian(*ray_line(*q_launch_cartesian, distance_arr_refined, poloidal_launch_angle_deg_Torbeam, toroidal_launch_angle_deg_Torbeam))  # type: ignore

        if np.isnan(poloidal_flux_arr_refined).all():
            log.warning(
                f"NaNs should not occur in the refined search along the launch line"
            )

        spline = CubicSpline(
            distance_arr_refined,
            poloidal_flux_arr_refined - poloidal_flux_enter,
            extrapolate=False,
        )
        spline_roots = np.array(spline.roots())

        # If there are no roots, then the ray never actually enters the
        # plasma, and we should abort. We also get an idea of where the
        # closest encounter the ray line makes with the plasma is

        if len(spline_roots) == 0:
            minimum = minimize_scalar(_poloidal_flux_difference_along_ray_line_wrapper)
            raise _does_not_intersect(minimum.x)

        # The entry is the first crossing along the line, i.e. the smallest spline
        # root. Refine it on the actual flux, bracketed by the neighbouring
        # samples, so that the result does not depend on the sampling grid

        root = np.min(spline_roots)
        i = int(np.clip(np.searchsorted(distance_arr_refined, root), 1, num_points - 1))
        bracket = (distance_arr_refined[i - 1], distance_arr_refined[i])
        f_bracket = [
            _poloidal_flux_difference_along_ray_line_wrapper(t) for t in bracket
        ]
        if np.all(np.isfinite(f_bracket)) and f_bracket[0] * f_bracket[1] < 0:
            boundary = root_scalar(
                _poloidal_flux_difference_along_ray_line_wrapper,
                bracket=bracket,
                method="brentq",
                xtol=1e-12,
            )
        else:  # the spline's root lies between two samples on the same side
            boundary = root_scalar(
                _poloidal_flux_difference_along_ray_line_wrapper,
                x0=root,
                x1=root + 1e-3,
            )
        if not boundary.converged:
            raise RuntimeError(
                f"Unable to find plasma boundary. Root finding failed with `{boundary.flag}`"
            )
        boundary_tau = boundary.root

    # Rounding can leave the root just outside the plasma. Step in by the
    # smallest amount that lands inside (doubling from 1e-12 m, at most
    # `boundary_adjust`), so the beam starts where the density is still
    # zero to rounding and the vacuum K satisfies H = 0

    step = 0.0
    q_initial_cartesian = _ray_line_wrapper(boundary_tau)
    while field.polflux_cartesian(*q_initial_cartesian) > poloidal_flux_enter:
        step = 1e-12 if step == 0.0 else 2 * step
        if step > boundary_adjust:
            raise RuntimeError(
                f"Plasma entry point still outside the plasma after stepping "
                f"`boundary_adjust` = {boundary_adjust} m along the launch line"
            )
        q_initial_cartesian = _ray_line_wrapper(boundary_tau + step)
    if step > 0:
        log.debug(
            f"Stepped {step:.1e} m into the plasma to the entry point [X,Y,Z] = {arr2str(q_initial_cartesian)}"
        )

    # Final conversions back to the proper geometry
    log.debug(
        f"Plasma entry position, `q_initial_cartesian`, is [X,Y,Z] = {arr2str(q_initial_cartesian)}"
    )
    return (
        q_initial_cartesian
        if cart
        else find_q_labframe_cart_to_cyl(q_initial_cartesian)
    )


def find_auto_delta_signs(
    auto_delta_sign: bool,
    q_initial: FloatArray,
    deltas: FloatArray,
    field: VALID_FIELDS,
) -> FloatArray:
    r"""The spatial finite-difference steps, with their signs set so that
    each forward difference points down the poloidal flux, into the plasma, at
    ``q_initial`` (with their sizes unchanged). If ``auto_delta_sign`` is
    False, the steps are returned as given."""
    # Now, we also perform auto_delta_sign checks (if the user specifies)
    # If the user does not want to flip the signs, just return them
    # Otherwise, check which geometry is being used and check the signs
    if not auto_delta_sign:
        return deltas

    log.info(f"Setting delta signs")
    deltas = np.asarray(deltas, dtype=float)

    def _check_delta_and_log(derivative, delta_name, delta_value):
        # Point the step down the poloidal flux gradient, i.e. into the plasma,
        # whatever the sign the user gave: the step's sign alone must not decide
        # it, or an inward (negative) step would be flipped outward
        gradient = derivative(*q_initial, delta_value)
        if gradient != 0:
            new_value = -np.sign(gradient) * abs(delta_value)
            if new_value != delta_value:
                log.debug(
                    f"Switching `{delta_name}` from `{delta_value}` to `{new_value}`"
                )
            delta_value = new_value
        return delta_value

    if isinstance(field, MagneticField_Cylindrical):
        delta_R, delta_Z = deltas
        delta_R = _check_delta_and_log(field.d_polflux_dR, "delta_R", delta_R)
        delta_Z = _check_delta_and_log(field.d_polflux_dZ, "delta_Z", delta_Z)
        deltas = np.array([delta_R, delta_Z])

    else:  # isinstance(field, MagneticField_Cartesian):
        delta_X, delta_Y, delta_Z = deltas
        delta_X = _check_delta_and_log(field.d_polflux_dX, "delta_X", delta_X)
        delta_Y = _check_delta_and_log(field.d_polflux_dY, "delta_Y", delta_Y)
        delta_Z = _check_delta_and_log(field.d_polflux_dZ, "delta_Z", delta_Z)
        deltas = np.array([delta_X, delta_Y, delta_Z])

    return deltas


def _check_dispersion_relation(
    hamiltonians: List[Hamiltonian],
    q_initial: FloatArray,
    K_initial: FloatArray,
    context: str,
    tol_H_error: float = 1e-3,
    tol_H_warning: float = 1e-5,
) -> None:
    r"""Check that `K_initial` at `q_initial` satisfies the dispersion relation
    of at least one of `hamiltonians` (|H| close to 0). Raises above
    `tol_H_error`, warns above `tol_H_warning`."""
    H_values = {
        hamiltonian.mode_flag: float(np.abs(hamiltonian(q_initial, K_initial)))
        for hamiltonian in hamiltonians
    }
    closest_mode_flag = min(H_values, key=H_values.get)
    H_min = H_values[closest_mode_flag]
    _values = ", ".join(
        f"|H| = {H:.3e} for `mode_flag` = {m}" for m, H in H_values.items()
    )

    if H_min > tol_H_error:
        raise ValueError(
            f"{context}: K does not satisfy the dispersion relation ({_values}; "
            f"closest is `mode_flag` = {closest_mode_flag}, tolerance {tol_H_error}). "
            f"Check the magnitude and direction of K"
        )
    if H_min > tol_H_warning:
        log.warning(
            f"{context}: K only approximately satisfies the dispersion relation ({_values})"
        )


# Density (10^19 m^-3) below which a mode's polarisation is taken as its
# zero-density limit, since at exactly zero density the O- and X-modes are
# degenerate (any polarisation transverse to K is allowed)
POLARISATION_PROBE_DENSITY = 1e-6


def _mode_polarisations(
    launch_angular_freq: float,
    B_magnitude: float,
    theta_m: float,
    electron_density: float,
    temperature: Optional[float] = None,
    n_probe: float = POLARISATION_PROBE_DENSITY,
) -> dict:
    r"""Polarisation of each Booker root, `mode_flag` = +1 and -1, for a K
    along `theta_m`. Returns `{mode_flag: e_hat}`, `e_hat` in the (u1, u2, b)
    basis.

    For each root, N^2 solves its Booker quadratic, and e_hat is the
    eigenvector of D whose eigenvalue vanishes at that N^2. As n_e -> 0 both
    roots tend to N = 1, where D is degenerate in the plane transverse to K.
    Their polarisations still tend to distinct limits, the eigenvectors of
    the susceptibility projected onto that plane (degenerate perturbation
    theory), which depend on |B| and theta_m but not n_e. So below `n_probe`
    the density is replaced by `n_probe`, which gives those limits.

    If either root does not propagate at this density (N^2 <= 0, e.g. past
    its cut-off), the two are compared in their zero-density limits instead.
    """
    K0 = launch_angular_freq / constants.c
    sin_theta_m_sq = np.sin(theta_m) ** 2

    def polarisations_at(n_e: float) -> Optional[dict]:
        alpha, beta, gamma = find_Booker_terms(
            launch_angular_freq, B_magnitude, sin_theta_m_sq, n_e, temperature
        )
        discriminant = find_Booker_discriminant(
            launch_angular_freq, B_magnitude, sin_theta_m_sq, n_e, temperature
        )
        epsilon_terms = find_epsilon_terms(
            launch_angular_freq, B_magnitude, n_e, temperature
        )
        result = {}
        for mode_flag in (1, -1):
            # The root of H_Booker = N^2 + find_Booker_root(...)
            N_sq = -find_Booker_root(alpha, beta, gamma, discriminant, mode_flag)
            if not (np.isfinite(N_sq) and N_sq > 0):
                return None
            eigvals, eigvecs = find_H_Cardano_eigh(
                launch_angular_freq, np.sqrt(N_sq) * K0, *epsilon_terms, theta_m
            )
            result[mode_flag] = eigvecs[:, int(np.argmin(np.abs(eigvals)))]
        return result

    polarisations = polarisations_at(max(float(electron_density), n_probe))
    if polarisations is None:
        log.debug(
            f"A root does not propagate at n_e = {electron_density} (e19), so "
            "the O- and X-mode polarisations are compared at zero density"
        )
        polarisations = cast(dict, polarisations_at(n_probe))
    return polarisations


def _O_mode_flag(polarisations: dict, min_difference: float = 0.05) -> int:
    r"""The `mode_flag` (+1 or -1) of the O-mode: the root more polarised
    along b (for perpendicular propagation, exactly E parallel to B). Raises
    if the two are too alike to tell apart, as for K nearly along B, where
    both are circularly polarised transverse to b."""
    e_b = {mode_flag: abs(e_hat[-1]) for mode_flag, e_hat in polarisations.items()}
    if abs(e_b[1] - e_b[-1]) < min_difference:
        raise ValueError(
            f"The O- and X-mode polarisations are too alike to tell apart "
            f"(|e_b| = {e_b[1]:.3f} for `mode_flag` = 1, {e_b[-1]:.3f} for -1), as "
            "when K is nearly along B. Give `mode_flag` = 1 or -1"
        )
    return 1 if e_b[1] > e_b[-1] else -1


def _theta_m(q: FloatArray, K: FloatArray, field: VALID_FIELDS, cart: bool) -> float:
    r"""Angle between K and the plane perpendicular to B: sin(theta_m) =
    b_hat . K_hat (in cylindrical, K_zeta is the toroidal mode number)"""
    K_magnitude = find_K_magnitude(cart, *K, q[0])  # type: ignore
    K_hat = K / (K_magnitude * np.array([1, 1 if cart else q[0], 1]))
    return float(np.arcsin(np.dot(field.unitvector(*q), K_hat)))


def _mode_name(mode_flag: int, O_mode_flag: Optional[int]) -> str:
    """ "O" or "X", or "O or X" if the two polarisations are too alike to label."""
    if O_mode_flag is None:
        return "O or X"
    return "O" if mode_flag == O_mode_flag else "X"


def find_O_mode_flag(
    q: FloatArray,
    K: FloatArray,
    field: VALID_FIELDS,
    launch_angular_freq: float,
    density_fit,
    temperature_fit=None,
) -> int:
    r"""The `mode_flag` (+1 or -1) whose Booker root is the O-mode for a K
    along `K` at `q` (in the field's coordinates), judged by polarisation.
    Works at zero density too, from the polarisations' zero-density limits."""
    cart = not isinstance(field, MagneticField_Cylindrical)
    poloidal_flux = field.polflux(*q)
    polarisations = _mode_polarisations(
        launch_angular_freq,
        float(field.magnitude(*q)),
        _theta_m(q, K, field, cart),
        float(density_fit(poloidal_flux)),
        float(temperature_fit(poloidal_flux)) if temperature_fit else None,
    )
    return _O_mode_flag(polarisations)


def _plasma_terms_at(
    q_initial: FloatArray,
    q_initial_cartesian: FloatArray,
    field: VALID_FIELDS,
    launch_angular_freq: float,
    density_fit,
    temperature_fit,
) -> Tuple[FloatArray, Tuple[float, float, float], float, float, Optional[float]]:
    r"""Returns `b_hat`, the dielectric terms `(epsilon_para, epsilon_perp,
    epsilon_g)` (as used by `_mode_solution`), |B|, n_e and T_e at
    `q_initial`"""
    poloidal_flux = field.polflux(*q_initial)
    electron_density = density_fit(poloidal_flux)
    electron_temperature = temperature_fit(poloidal_flux) if temperature_fit else None

    B_magnitude = field.magnitude(*q_initial)
    b_hat = field.unitvector(*q_initial)
    epsilon = DielectricTensor(
        launch_angular_freq, B_magnitude, electron_density, electron_temperature
    )

    log.debug(f"""
        ##################################################
        #
        # Calculated values at [X,Y,Z] = {arr2str(q_initial_cartesian)}:
        #   - poloidal flux = {poloidal_flux}
        #   - n_e = {electron_density} (e19)
        #   - T_e = {electron_temperature}
        #   - |B| = {B_magnitude}
        #   - b_hat = {arr2str(b_hat)}
        #   - epsilon_11 = {epsilon.e_11}
        #   - epsilon_12 = {epsilon.e_12}
        #   - epsilon_bb = {epsilon.e_bb}
        #
        ##################################################
        """)

    epsilon_terms = find_epsilon_terms(
        launch_angular_freq=launch_angular_freq,
        B_total=B_magnitude,
        electron_density=electron_density,
        temperature=electron_temperature,
    )
    return (
        b_hat,
        epsilon_terms,
        float(B_magnitude),
        float(electron_density),
        None if electron_temperature is None else float(electron_temperature),
    )


def _mode_solution(
    hamiltonian: Hamiltonian,
    K_initial: FloatArray,
    Psi_3D_initial_labframe: Optional[ComplexFloatArray],
    q_initial: FloatArray,
    cart: bool,
    b_hat: FloatArray,
    epsilon_terms: Tuple[float, float, float],
    launch_angular_freq: float,
    polarisations: dict,
    tol_H: float,
) -> dict:
    r"""For one Hamiltonian, given K and Psi where the solvers start, find the
    root of the dispersion tensor D (mode index, in the ascending order of
    `find_H_Cardano_eigh`) that is the traced mode there, and its eigenvector.

    The root is the one whose eigenvector is the traced mode's polarisation,
    `polarisations[hamiltonian.mode_flag]` (from `_mode_polarisations`). |H|
    alone cannot choose: at (near-)zero density, e.g. at the plasma edge, two
    roots vanish together (N = 1), see beam-tracing/Scotty#185"""
    epsilon_para, epsilon_perp, epsilon_g = epsilon_terms

    K_magnitude_initial = find_K_magnitude(cart, *K_initial, q_initial[0])  # type: ignore
    K_hat_initial = K_initial / (
        K_magnitude_initial * np.array([1, 1 if cart else q_initial[0], 1])
    )
    theta_m = np.arcsin(np.dot(b_hat, K_hat_initial))

    H_Cardanos, e_hats = find_H_Cardano_eigh(
        launch_angular_freq=launch_angular_freq,
        K_magnitude=K_magnitude_initial,
        epsilon_para=epsilon_para,
        epsilon_perp=epsilon_perp,
        epsilon_g=epsilon_g,
        theta_m=theta_m,
    )

    overlaps = np.abs(np.conj(e_hats).T @ polarisations[hamiltonian.mode_flag])
    mode_index = int(np.argmax(overlaps))
    H_Cardano = H_Cardanos[mode_index]
    e_hat = e_hats[:, mode_index]
    if np.abs(H_Cardano) > tol_H:
        log.warning(
            f"The root of the dispersion tensor with the polarisation of `mode_flag` = "
            f"{hamiltonian.mode_flag:+d} has |H| = {np.abs(H_Cardano):.3e} where the "
            f"solvers start (tolerance {tol_H}). The three roots have |H| = "
            f"{np.abs(H_Cardanos)}"
        )

    log.debug(f"""
        ##################################################
        #
        # Calculated values for Hamiltonian with `{hamiltonian.mode_flag:+d}`:
        #   - K_initial_{"cartesian" if cart else "cylindrical"} = {arr2str(K_initial)}
        #
        #   - Psi_3D_initial_labframe_{"cartesian" if cart else "cylindrical"} =
        #        [{Psi_3D_initial_labframe if Psi_3D_initial_labframe is None else arr2str(Psi_3D_initial_labframe[0])},
        #         {Psi_3D_initial_labframe if Psi_3D_initial_labframe is None else arr2str(Psi_3D_initial_labframe[1])},
        #         {Psi_3D_initial_labframe if Psi_3D_initial_labframe is None else arr2str(Psi_3D_initial_labframe[2])}]
        #
        #   - theta_m (in radians) = {theta_m}
        #   - theta_m (in degrees) = {np.rad2deg(theta_m)}
        #
        #   - H[0] = {H_Cardanos[0]}
        #   - e_hat[0] = {arr2str(e_hats[:, 0])}
        #
        #   - H[1] = {H_Cardanos[1]}
        #   - e_hat[1] = {arr2str(e_hats[:, 1])}
        #
        #   - H[2] = {H_Cardanos[2]}
        #   - e_hat[2] = {arr2str(e_hats[:, 2])}
        #
        #   - mode_index = {mode_index}
        #   - selected H = {H_Cardano}
        #   - selected e_hat = {arr2str(e_hat)}
        #
        ##################################################
        """)

    return {
        "K_initial": K_initial,
        "Psi_3D_initial": Psi_3D_initial_labframe,
        "H_Cardano_initial": H_Cardano,
        "e_hat_initial": e_hat,
        "mode_flag": hamiltonian.mode_flag,
        "mode_index": mode_index,
    }


def _mode_from_K(
    hamiltonian_pos1: Optional[Hamiltonian],
    hamiltonian_neg1: Optional[Hamiltonian],
    K_initial: FloatArray,
    Psi_3D_initial_labframe: Optional[ComplexFloatArray],
    mode_flag_launch: VALID_LAUNCH_MODE_FLAGS,
    q_initial: FloatArray,
    O_mode_flag: Optional[int],
    tol_H_error: float = 1e-3,
    **mode_kwargs,
) -> dict:
    r"""The mode solution when K is given rather than solved for (a plasma
    launch, or `Psi_BC_flag` = None): the mode is the Hamiltonian whose
    dispersion relation K satisfies, and `O_mode_flag` (from the two roots'
    polarisations, see `_O_mode_flag`) says whether it is O or X. Raises if
    `mode_flag_launch` asks for a different mode.

    Where K satisfies both (zero density, e.g. at the plasma edge), K cannot
    tell the modes apart, but their polarisations still can: "O" or "X" then
    picks `O_mode_flag` or the other root, and 1 or -1 is used as given."""
    hamiltonians = {
        mode_flag: hamiltonian
        for mode_flag, hamiltonian in ((1, hamiltonian_pos1), (-1, hamiltonian_neg1))
        if hamiltonian is not None
    }
    H_values = {
        mode_flag: float(np.abs(hamiltonian(q_initial, K_initial)))
        for mode_flag, hamiltonian in hamiltonians.items()
    }
    _values = ", ".join(
        f"|H| = {H:.3e} for `mode_flag` = {m}" for m, H in H_values.items()
    )
    satisfied = [m for m, H in H_values.items() if H <= tol_H_error]

    if len(satisfied) == 2:
        if mode_flag_launch in [1, -1]:
            mode_flag_found = mode_flag_launch
        else:
            mode_flag_found = O_mode_flag if mode_flag_launch == "O" else -O_mode_flag
    else:
        mode_flag_found = min(H_values, key=H_values.get)
        if mode_flag_launch in [1, -1] and mode_flag_launch != mode_flag_found:
            raise ValueError(
                f"`mode_flag` = {mode_flag_launch}, but K satisfies the dispersion "
                f"relation of `mode_flag` = {mode_flag_found} ({_values})"
            )

    soln = _mode_solution(
        hamiltonian=hamiltonians[mode_flag_found],
        K_initial=K_initial,
        Psi_3D_initial_labframe=Psi_3D_initial_labframe,
        q_initial=q_initial,
        **mode_kwargs,
    )

    mode_name = _mode_name(mode_flag_found, O_mode_flag)
    if mode_flag_launch in ["O", "X"] and mode_flag_launch != mode_name:
        raise ValueError(
            f"`mode_flag` = {mode_flag_launch!r}, but K is the {mode_name}-mode "
            f"(`mode_flag` = {mode_flag_found}, from the polarisations of the "
            "two roots)"
        )

    log.debug(
        f"K satisfies `mode_flag` = {mode_flag_found} ({_values}), the {mode_name}-mode"
    )
    return soln


def find_plasma_entry_parameters(
    ray_tracing_flag: bool,
    launch_flag: VALID_LAUNCH_FLAGS,
    Psi_BC_flag: VALID_PSI_BC_FLAGS,
    mode_flag_launch: VALID_LAUNCH_MODE_FLAGS,
    poloidal_launch_angle_deg_Torbeam: float,
    toroidal_launch_angle_deg_Torbeam: float,
    q_launch: FloatArray,
    q_initial: FloatArray,
    launch_beam_width: float,
    launch_beam_curvature: float,
    field: VALID_FIELDS,
    K_plasmaLaunch_cartesian: Optional[FloatArray] = None,
    Psi_3D_plasmaLaunch_labframe_cartesian: Optional[FloatArray] = None,
    hamiltonian_pos1: Optional[Hamiltonian] = None,
    hamiltonian_neg1: Optional[Hamiltonian] = None,
    tol_H: float = 1e-3,
) -> Tuple[
    FloatArray,
    FloatArray,
    Optional[ComplexFloatArray],
    Optional[ComplexFloatArray],
    ComplexFloatArray,
    Optional[float],
    ComplexFloatArray,
    Literal[1, -1],
    int,
]:
    r"""Returns `(K_launch, K_initial, Psi_3D_launch_labframe,
    Psi_3D_entry_labframe, Psi_3D_initial_labframe,
    distance_from_launch_to_entry, e_hat_initial,
    mode_flag_initial, mode_index)`"""

    log.info(f"Finding plasma entry parameters")

    log.debug(f"""
        ##################################################
        #
        # Finding plasma entry parameters with:
        #   - launch_flag = {launch_flag}
        #   - Psi_BC_flag = {Psi_BC_flag}
        #   - mode_flag (at launch, from user) = {mode_flag_launch}
        #
        ##################################################
        """)

    # The following calculations will be performed in cartesian and
    # then depending on the geometry we convert accordingly. The following
    # code is equivalent to finding the part of the ray that first enters
    # the plasma and is going deeper. We do this entirely in cartesian
    # coordinates, and then depending on the geometry we convert accordingly.
    if isinstance(field, MagneticField_Cylindrical):
        cart = False
        q_launch_cartesian = find_q_labframe_cyl_to_cart(q_launch)
        q_initial_cartesian = find_q_labframe_cyl_to_cart(q_initial)
    else:  # isinstance(field, MagneticField_Cartesian):
        cart = True
        q_launch_cartesian = q_launch
        q_initial_cartesian = q_initial

    # A numerical vacuum launch starts the solvers at the antenna, so it has no
    # entry point: its entry quantities are NaN
    numerical_vacuum = launch_flag == "vacuum_numerical"
    if numerical_vacuum:
        # The solvers then start at the antenna, so the field must be defined
        # there. An `InterpolatedField_Cartesian` is NaN outside its grid (the
        # cylindrical interpolated fields clamp to the edge of theirs instead)
        undefined = [
            name
            for name, value in (
                ("the poloidal flux", field.polflux(*q_initial)),
                ("|B|", field.magnitude(*q_initial)),
            )
            if not np.all(np.isfinite(value))
        ]
        if undefined:
            raise ValueError(
                "`launch_flag` = 'vacuum_numerical' starts the solvers at the "
                "antenna, so the field must be defined there, but "
                f"{' and '.join(undefined)} "
                f"{'are' if len(undefined) > 1 else 'is'} not finite at "
                f"`launch_position` = {np.asarray(q_initial).tolist()}. An "
                "`InterpolatedField_Cartesian` is NaN outside its grid: if the "
                "antenna is outside the field's grid, extend the grid to the "
                "antenna, or use `launch_flag` = 'vacuum_analytic'"
            )
    distance_from_launch_to_entry = (
        np.nan
        if numerical_vacuum
        else cast(float, np.linalg.norm(q_launch_cartesian - q_initial_cartesian))
    )

    # Launch frequency, wavenumber and profiles, shared by both Hamiltonians
    if hamiltonian_pos1 is not None:
        launch_angular_freq = hamiltonian_pos1.angular_frequency
        K0 = hamiltonian_pos1.wavenumber
        density_fit = hamiltonian_pos1.density
        temperature_fit = hamiltonian_pos1.temperature

    elif hamiltonian_neg1 is not None:
        launch_angular_freq = hamiltonian_neg1.angular_frequency
        K0 = hamiltonian_neg1.wavenumber
        density_fit = hamiltonian_neg1.density
        temperature_fit = hamiltonian_neg1.temperature

    else:
        raise ValueError(
            f"At least one of `hamiltonian_pos1` and `hamiltonian_neg1` must be provided to find the plasma entry parameters"
        )

    K0 = cast(float, K0)  # to stop the typechecker from complaining

    hamiltonians = [h for h in (hamiltonian_pos1, hamiltonian_neg1) if h is not None]

    # If `launch_flag` = "plasma", we start propagation from inside the
    # plasma, with the user's K and Psi (given in Cartesian coordinates):
    # there is no vacuum propagation and no boundary condition, and the
    # launch, entry and initial values are the same
    if launch_flag == "plasma":
        log.debug(
            f"`launch_flag` = {launch_flag}. Launching directly from inside the plasma"
        )
        if K_plasmaLaunch_cartesian is None:
            raise ValueError(
                "`plasmaLaunch_K_cartesian` must be given if `launch_flag` = 'plasma'"
            )
        K_plasma_cartesian = np.asarray(K_plasmaLaunch_cartesian, dtype=float)
        K_launch = (
            K_plasma_cartesian
            if cart
            else find_K_labframe_cart_to_cyl(K_plasma_cartesian, q_launch_cartesian)
        )

        if ray_tracing_flag:
            Psi_3D_launch_labframe = None
        else:
            if Psi_3D_plasmaLaunch_labframe_cartesian is None:
                raise ValueError(
                    "`plasmaLaunch_Psi_3D_lab_cartesian` must be given if "
                    "`launch_flag` = 'plasma'"
                )
            Psi_plasma_cartesian = np.asarray(
                Psi_3D_plasmaLaunch_labframe_cartesian, dtype=complex
            )
            Psi_3D_launch_labframe = (
                Psi_plasma_cartesian
                if cart
                else find_Psi_3D_labframe_cart_to_cyl(
                    Psi_plasma_cartesian, K_plasma_cartesian, q_launch_cartesian
                )
            )
        Psi_3D_entry_labframe = Psi_3D_launch_labframe

        _check_dispersion_relation(
            hamiltonians,
            q_initial,
            K_launch,
            "Plasma launch (`launch_flag` = 'plasma')",
        )

        def initial_K_and_Psi(hamiltonian):
            return K_launch, Psi_3D_launch_labframe

    # Otherwise, we start propagation from vacuum, so we need to
    # calculate the K and Psi at launch, propagate them to the plasma
    # boundary, and apply the boundary conditions there
    else:
        log.debug(
            f"`launch_flag` = {launch_flag}. Launching from outside the plasma boundary"
        )
        # The angles are measured from the local R at the antenna, at
        # toroidal angle zeta_launch (`launch_direction_cartesian`)
        zeta_launch = np.arctan2(q_launch_cartesian[1], q_launch_cartesian[0])
        poloidal_launch_angle = np.deg2rad(poloidal_launch_angle_deg_Torbeam)
        toroidal_launch_angle = (
            np.deg2rad(toroidal_launch_angle_deg_Torbeam) + zeta_launch
        )

        # Find K_launch, returned in the field's coordinates like K_initial.
        # In cylindrical, K_zeta is the toroidal mode number, q_R times the
        # toroidal component of the Cartesian K at the launch position
        K_launch_cartesian = K0 * launch_direction_cartesian(
            q_launch_cartesian[0],
            q_launch_cartesian[1],
            poloidal_launch_angle_deg_Torbeam,
            toroidal_launch_angle_deg_Torbeam,
        )
        K_launch = (
            K_launch_cartesian
            if cart
            else find_K_labframe_cart_to_cyl(K_launch_cartesian, q_launch_cartesian)
        )

        if ray_tracing_flag:
            Psi_3D_launch_labframe = None
            Psi_3D_entry_labframe = None
            Psi_3D_entry_labframe_cartesian = None
        else:
            # Finding Psi_w_launch_beamframe_cartesian and Psi_3D_launch_beamframe_cartesian
            # First row/column is y-direction; second is x-direction; third is g-direction (beamframe)
            # Not to be confused with X-, Y-, Z-directions (labframe)
            Psi_w_launch_beamframe_cartesian = circular_gaussian_Psi_w(
                K0, launch_beam_width, launch_beam_curvature
            )
            Psi_3D_launch_beamframe_cartesian = make_array_3x3(
                Psi_w_launch_beamframe_cartesian
            )

            # Setting up the rotation matrices, so that we can convert
            # Psi_3D_launch_beamframe_cartesian into Psi_3D_launch_labframe_cartesian
            # (toroidal_launch_angle includes zeta_launch, so the beam frame
            # turns with the antenna)
            poloidal_rotation_angle = poloidal_launch_angle + np.pi / 2
            toroidal_rotation_angle = toroidal_launch_angle
            sin_pol, cos_pol = np.sin(poloidal_rotation_angle), np.cos(
                poloidal_rotation_angle
            )
            sin_tor, cos_tor = np.sin(toroidal_rotation_angle), np.cos(
                toroidal_rotation_angle
            )
            poloidal_rotation_matrix = np.array(
                [[cos_pol, 0, sin_pol], [0, 1, 0], [-sin_pol, 0, cos_pol]]
            )
            toroidal_rotation_matrix = np.array(
                [[cos_tor, sin_tor, 0], [-sin_tor, cos_tor, 0], [0, 0, 1]]
            )
            rotation_matrix = np.matmul(
                poloidal_rotation_matrix, toroidal_rotation_matrix
            )
            rotation_matrix_inverse = np.transpose(rotation_matrix)

            # Finding Psi_3D_launch_labframe_cartesian using:
            # Psi_labframe = R^-1 * Psi_beamframe * R, where
            #    R is the rotation matrix to convert a vector from beamframe to labframe
            Psi_3D_launch_labframe_cartesian = np.matmul(
                rotation_matrix_inverse,
                np.matmul(Psi_3D_launch_beamframe_cartesian, rotation_matrix),
            )
            Psi_3D_launch_labframe = (
                Psi_3D_launch_labframe_cartesian
                if cart
                else find_Psi_3D_labframe_cart_to_cyl(
                    Psi_3D_launch_labframe_cartesian,
                    K_launch_cartesian,
                    q_launch_cartesian,
                )
            )

        if numerical_vacuum:
            # The solvers start at the antenna, so the beam is not propagated
            # to the plasma boundary here
            Psi_3D_entry_labframe = (
                None
                if ray_tracing_flag
                else np.full((3, 3), np.nan + 1j * np.nan, dtype=complex)
            )
        elif not ray_tracing_flag:
            # Now we propagate the beam until it reaches the plasma boundary,
            # and then apply either the continuous or discontinuous or no
            # boundary conditions to find K_entry and Psi_entry when the
            # beam enters the plasma
            Psi_w_inverse_launch_beamframe_cartesian = find_inverse_2D(
                Psi_w_launch_beamframe_cartesian
            )
            Psi_w_inverse_entry_beamframe_cartesian = (
                distance_from_launch_to_entry / K0 * np.eye(2)
                + Psi_w_inverse_launch_beamframe_cartesian
            )

            # 'Psi_3D_entry' is still in vacuum, so the components of Psi in the
            # beam frame along g are all zero (since grad_H = 0)
            Psi_3D_entry_beamframe_cartesian = make_array_3x3(
                find_inverse_2D(Psi_w_inverse_entry_beamframe_cartesian)
            )
            Psi_3D_entry_labframe_cartesian = np.matmul(
                rotation_matrix_inverse,
                np.matmul(Psi_3D_entry_beamframe_cartesian, rotation_matrix),
            )
            Psi_3D_entry_labframe = (
                Psi_3D_entry_labframe_cartesian
                if cart
                else find_Psi_3D_labframe_cart_to_cyl(
                    Psi_3D_entry_labframe_cartesian,
                    K_launch_cartesian,
                    q_initial_cartesian,
                )
            )

        # A numerical vacuum launch starts the solvers at the antenna, with the
        # launched K and Psi, and integrates through the plasma boundary: no
        # boundary conditions, and no assumption about the density there
        if numerical_vacuum:
            log.debug(
                "`launch_flag` = 'vacuum_numerical'. Starting the solvers at the "
                "antenna, with no boundary conditions"
            )
            _check_dispersion_relation(
                hamiltonians,
                q_initial,
                K_launch,
                "Vacuum launch with `launch_flag` = 'vacuum_numerical'",
            )

            def initial_K_and_Psi(hamiltonian):
                return K_launch, Psi_3D_launch_labframe

        # If `Psi_BC_flag` is None, then we assume that the electron density
        # profile is both continuous and differentiable at the plasma boundary,
        # so K and Psi carry straight over from vacuum: K_initial is the vacuum
        # K (in the field's coordinates at the entry point), and Psi_initial is
        # Psi_entry. Check that assumption holds for the density profile
        elif Psi_BC_flag is None:
            log.debug(f"`Psi_BC_flag` = {Psi_BC_flag}. No boundary conditions applied")
            check_density_at_entry(
                density_fit, field.polflux_cartesian(*q_initial_cartesian), Psi_BC_flag
            )

            K_entry = (
                K_launch_cartesian
                if cart
                else find_K_labframe_cart_to_cyl(
                    K_launch_cartesian, q_initial_cartesian
                )
            )
            _check_dispersion_relation(
                hamiltonians,
                q_initial,
                K_entry,
                "Vacuum launch with `Psi_BC_flag` = None",
            )

            def initial_K_and_Psi(hamiltonian):
                return K_entry, Psi_3D_entry_labframe

        # If `Psi_BC_flag` = "continuous" or "discontinuous", then we assume
        # that the electron density is not differentiable at the plasma boundary,
        # so we apply the appropriate boundary condition calculations. Here, we use
        # K_entry and Psi_entry (without boundary conditions) and get K_initial and
        # Psi_initial (with boundary conditions) which are later fed into the
        # `solve_ivp` as the initial values. We solve this for mode_flags = +1 and -1,
        # then later we check to see which set of K_initial and Psi_initial
        # corresponds to O or X mode
        else:
            log.debug(
                f"`Psi_BC_flag` = {Psi_BC_flag}. Applying {Psi_BC_flag} boundary conditions to find K and Psi"
            )
            check_density_at_entry(
                density_fit,
                field.polflux_cartesian(*q_initial_cartesian),
                Psi_BC_flag,
            )

            def initial_K_and_Psi(hamiltonian):
                return apply_boundary_conditions(
                    ray_tracing_flag=ray_tracing_flag,
                    Psi_BC_flag=Psi_BC_flag,
                    q_vacuum_entry_cartesian=q_initial_cartesian,
                    K_vacuum_entry_cartesian=K_launch_cartesian,
                    Psi_3D_vacuum_entry_labframe=Psi_3D_entry_labframe,
                    field=field,
                    hamiltonian=hamiltonian,
                )

    # The plasma quantities at the initial point, which both roots need.
    # Which root is the O-mode is decided below from the two roots'
    # polarisations (`_mode_polarisations`, `_O_mode_flag`): the O-mode is the
    # root more polarised along b. A `mode_flag` of 1 or -1 is traced as given;
    # "O" or "X" picks the root with that label
    b_hat, epsilon_terms, B_magnitude, electron_density, electron_temperature = (
        _plasma_terms_at(
            q_initial,
            q_initial_cartesian,
            field,
            launch_angular_freq,
            density_fit,
            temperature_fit,
        )
    )

    mode_kwargs = dict(
        q_initial=q_initial,
        cart=cart,
        b_hat=b_hat,
        epsilon_terms=epsilon_terms,
        launch_angular_freq=launch_angular_freq,
        tol_H=tol_H,
    )

    # Which root (`mode_flag` +1 or -1) is the O-mode, from the two roots'
    # polarisations along K where the solvers start. This works at zero
    # density too, where K cannot tell the modes apart, from the
    # polarisations' zero-density limits. For a vacuum launch, the vacuum K
    # at the entry is used (the boundary conditions change it little)
    no_boundary_conditions = (
        launch_flag in ["plasma", "vacuum_numerical"] or Psi_BC_flag is None
    )
    if no_boundary_conditions:
        K_given, Psi_given = initial_K_and_Psi(None)
        K_for_polarisation = K_given
    else:
        K_for_polarisation = (
            K_launch_cartesian
            if cart
            else find_K_labframe_cart_to_cyl(K_launch_cartesian, q_initial_cartesian)
        )
    polarisations = _mode_polarisations(
        launch_angular_freq,
        B_magnitude,
        _theta_m(q_initial, K_for_polarisation, field, cart),
        electron_density,
        electron_temperature,
    )
    mode_kwargs["polarisations"] = polarisations
    try:
        O_mode_flag = _O_mode_flag(polarisations)
    except ValueError:
        # Only "O" or "X" needs the label: 1 or -1 says which root to trace
        if mode_flag_launch not in [1, -1]:
            raise
        O_mode_flag = None
    log.debug(f"The O-mode is `mode_flag` = {O_mode_flag}")

    # Without boundary conditions (a plasma or numerical vacuum launch, or
    # `Psi_BC_flag` = None), K is given rather than solved for each mode, so the mode is the
    # one whose dispersion relation K satisfies
    if no_boundary_conditions:
        toreturn = _mode_from_K(
            hamiltonian_pos1=hamiltonian_pos1,
            hamiltonian_neg1=hamiltonian_neg1,
            K_initial=K_given,
            Psi_3D_initial_labframe=Psi_given,
            mode_flag_launch=mode_flag_launch,
            O_mode_flag=O_mode_flag,
            **mode_kwargs,
        )

    # With boundary conditions, "O" or "X" is first turned into its root, and
    # the boundary conditions are applied for that root only
    else:
        if mode_flag_launch in [1, -1]:
            mode_flag = mode_flag_launch
        else:
            mode_flag = O_mode_flag if mode_flag_launch == "O" else -O_mode_flag
        hamiltonian = hamiltonian_pos1 if mode_flag == 1 else hamiltonian_neg1
        if hamiltonian is None:
            raise ValueError(
                f"`mode_flag` = {mode_flag_launch!r} needs the Hamiltonian with "
                f"`mode_flag` = {mode_flag}, which was not given"
            )
        log.debug(
            f"`mode_flag_launch` is {mode_flag_launch}. Finding the initial K and Psi for the Hamiltonian with `mode_flag` = {mode_flag}"
        )
        K_initial_mode, Psi_3D_initial_labframe_mode = initial_K_and_Psi(hamiltonian)
        toreturn = _mode_solution(
            hamiltonian=hamiltonian,
            K_initial=K_initial_mode,
            Psi_3D_initial_labframe=Psi_3D_initial_labframe_mode,
            **mode_kwargs,
        )

    # The traced root's own polarisation. At (near-)zero density, the eigenvector
    # of D is any transverse vector, and at low density the two roots can be too
    # close for `H` to choose between them
    toreturn["e_hat_initial"] = polarisations[toreturn["mode_flag"]]

    log.debug(
        f"Starting the solvers in the {_mode_name(toreturn['mode_flag'], O_mode_flag)}-mode, `mode_flag` = {toreturn['mode_flag']}"
    )

    (
        K_initial,
        Psi_3D_initial_labframe,
        H_Cardano_initial,
        e_hat_initial,
        mode_flag_initial,
        mode_index,
    ) = toreturn.values()

    return (
        K_launch,
        K_initial,
        Psi_3D_launch_labframe,
        Psi_3D_entry_labframe,
        Psi_3D_initial_labframe,
        distance_from_launch_to_entry,
        e_hat_initial,
        mode_flag_initial,
        mode_index,
    )
