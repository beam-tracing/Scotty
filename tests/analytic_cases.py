"""Analytic run cases shared by several test files.

Each case returns the keyword arguments of `scotty.beam_me_up.beam_me_up` for a
run with no machine data: an analytic field and an analytic density profile.
The tests that use a case say what they check it against; a case says only
what it is and why it was chosen.

Cases are written out in full rather than taken from a preset of `init_bruv`,
so that a change to a preset can't change a test's answer.
"""

import numpy as np

from scotty.profile_fit import QuadraticFit


def circular_case(output_path, **overrides):
    """O-mode beam at 55 GHz launched from vacuum into circular flux surfaces
    (``find_B_method="analytical"``: B_T = B_T_axis R_axis / R,
    psi_pol = (r / a)^2, B_p = B_p_a (r / a) R_axis / R) with
    n_e = 4 (1 - psi_pol) in 10^19 m^-3.

    The launch is 6 degrees poloidal and 0 toroidal, with W = 4 cm and a
    converging launch curvature of -1/4 m^-1: the settings of the
    ``"DBS_synthetic"`` preset when this was written. Pass
    ``toroidal_launch_angle_Torbeam``, ``B_T_axis`` and the rest as
    ``overrides`` to change them.
    """
    kwargs = {
        "poloidal_launch_angle_Torbeam": 6.0,
        "toroidal_launch_angle_Torbeam": 0.0,
        "launch_freq_GHz": 55.0,
        "mode_flag": "O",
        "launch_beam_width": 0.04,
        "launch_beam_curvature": -1 / 4.0,
        # q_R, q_zeta, q_Z; q_zeta = 0 at launch by definition
        "launch_position": np.array([2.587, 0.0, -0.0157]),
        "density_fit_method": QuadraticFit(1.0, 4.0),
        "find_B_method": "analytical",
        "geometry": "cylindrical",
        "launch_flag": "vacuum_analytic",
        "Psi_BC_flag": "continuous",
        "B_T_axis": 1.0,
        "B_p_a": 0.1,
        "R_axis": 1.5,
        "minor_radius_a": 0.5,
        "relativistic_flag": False,
        "temperature_fit_method": None,
        "figure_flag": False,
        "console_log_level": "WARNING",
        "output_path": output_path,
    }
    kwargs.update(overrides)
    return kwargs


def steered_circular_case(output_path, B_T_sign, toroidal_deg, **overrides):
    """``circular_case`` with the beam steered toroidally by ``toroidal_deg``
    degrees and ``B_T_axis = B_T_sign * 1.0`` T (``B_T_sign`` is +1 or -1).

    Why: with the 0 degree toroidal launch of ``circular_case``, K_zeta = 0
    along the whole ray (the field is axisymmetric, so R k_zeta is conserved),
    and then B_T never enters sin theta_m = K_hat . b_hat: an error in the sign
    of B_T, or in the toroidal component of K, can't show, because the
    toroidal component of K_hat that would multiply the toroidal component of
    b_hat is zero. Steering the beam toroidally gives
    K_zeta != 0, so that the toroidal parts of K_hat and b_hat both enter
    sin theta_m.

    A small angle is enough: at 0.5 degrees |theta_m| at the cut-off is a few
    degrees, far outside the tolerances of the tests that use this case (see
    ``test_mismatch_and_field_sign.py``). Pass ``B_p_a`` and the rest as
    ``overrides``.
    """
    if B_T_sign not in (1, -1):
        raise ValueError(f"B_T_sign must be +1 or -1, not {B_T_sign}")
    steered = {
        "toroidal_launch_angle_Torbeam": float(toroidal_deg),
        "B_T_axis": B_T_sign * 1.0,
    }
    steered.update(overrides)
    return circular_case(output_path, **steered)


def linear_layer_case(output_path, launch_deg, **overrides):
    """O-mode beam in the 2D linear layer of ``tests/test_linear_layer.py``:
    Cartesian geometry, a uniform field B = -B_0 Z_hat with
    Omega_ce / Omega = 0.3, and Omega_pe^2 / Omega^2 = X / L for X > 0 (vacuum
    for X < 0), with K_0 = 2200 m^-1 and K_0 L = 1600. The beam is launched
    with ``launch_flag="plasma"`` at Scotty's tau = 1e-3 after the plasma edge,
    on the ray that enters at (0, 0, 0) with
    K = K_0 (cos a_0, sin a_0, 0), a_0 = `launch_deg` in degrees. The beam is
    circular at the edge, with width W_0 = 22 / K_0 and flat wavefronts
    (R_y = infinity), and Psi at the launch point from the analytic solution.

    On this ray K stays perpendicular to B, H = K^2 / K_0^2 - 1 + X / L and
    dK/dtau = -X_hat / L: the ray is a parabola in the X-Y plane, with its
    turning point at Scotty's tau = K_0 L cos(a_0) - 1e-3 from the launch.

    Copied, not imported, from ``tests/test_linear_layer.py``: the
    parameters, the field (``linear_layer_field``), the launch point and
    wavevector (``analytic_ray``), the launch Psi (``edge_Psi``,
    ``analytic_Psi_in_plane`` and ``analytic_Psi_ZZ``, here with
    R_y = infinity) and the numerics of ``run_linear_layer`` (the solver
    tolerances, the 1e-3 m spatial steps, len_tau = 200, and harmonics set to
    "raise"), except the deprecated ``poloidal_flux_zero_density``: the zero
    point is the first argument of ``LinearFit``. Pass ``overrides`` to change
    any of them.
    """
    from scipy import constants

    from scotty.geometry import InterpolatedField_Cartesian
    from scotty.profile_fit import LinearFit

    K0 = 2200.0  # m^-1
    launch_freq_GHz = K0 * constants.c / (2 * np.pi) / 1e9
    omega = 2 * np.pi * launch_freq_GHz * 1e9
    L = 1600 / K0
    W0 = 22 / K0
    tau_launch = 1e-3
    # O-mode cut-off density at omega, in 10^19 m^-3
    n_cutoff = constants.epsilon_0 * constants.m_e * omega**2 / constants.e**2 / 1e19
    B0 = 0.3 * omega * constants.m_e / constants.e  # Omega_ce / Omega = 0.3

    a0 = np.deg2rad(launch_deg)
    c, s = np.cos(a0), np.sin(a0)

    # The ray at tau_launch from the edge (analytic_ray)
    K_X = K0 * c - tau_launch / L
    q_launch = np.array([L * (c**2 - (K_X / K0) ** 2), 2 * s * tau_launch / K0, 0.0])
    K_launch = np.array([K_X, K0 * s, 0.0])

    # Psi at the edge (edge_Psi, R_y = infinity), normalised Psi' = Psi L / K0
    Psi_yy_edge = 2j / W0**2
    Psi_yy_n = Psi_yy_edge * L / K0
    Psi_YY_n = c**2 * (Psi_yy_n + s**2 / (2 * c))
    t = s / c
    Psi_edge = (
        np.array(
            [
                [Psi_YY_n * t**2 - 1 / (2 * c), -Psi_YY_n * t, 0],
                [-Psi_YY_n * t, Psi_YY_n, 0],
                [0, 0, Psi_yy_n],
            ],
            dtype=complex,
        )
        * K0
        / L
    )
    # Psi^-1(tau) = Psi^-1(0) + 2 tau / K0^2 in the plane (analytic_Psi_in_plane);
    # Psi_ZZ with the magnetised O-mode's d^2 H / dK_Z^2 (analytic_Psi_ZZ)
    Psi_launch = np.linalg.inv(
        np.linalg.inv(Psi_edge) + 2 * tau_launch / K0**2 * np.eye(3)
    )
    integral = (
        tau_launch * s**2 + K0 * L * (c**3 - (c - tau_launch / (K0 * L)) ** 3) / 3
    )
    Psi_launch[2, 2] = 1 / (1 / Psi_yy_edge + 2 * integral / K0**2)

    # The field (linear_layer_field): psi = 1 - X / L on a grid covering the ray
    X = np.linspace(-0.1 * L, 1.1 * L, 13)
    Y = np.linspace(-0.1 * L, 2 * L * np.sin(2 * a0) + 0.1 * L, 13)
    Z = np.linspace(-0.1 * L, 0.1 * L, 7)
    X_grid, _, _ = np.meshgrid(X, Y, Z, indexing="ij")
    zero = np.zeros_like(X_grid)
    field = InterpolatedField_Cartesian(X, Y, Z, zero, zero, zero - B0, 1 - X_grid / L)

    kwargs = {
        "geometry": "cartesian",
        "poloidal_launch_angle_Torbeam": 0.0,
        "toroidal_launch_angle_Torbeam": 0.0,
        "launch_freq_GHz": launch_freq_GHz,
        "launch_beam_width": W0,
        "launch_beam_curvature": 0.0,
        "launch_position": q_launch,
        "mode_flag": "O",
        "launch_flag": "plasma",
        "Psi_BC_flag": None,
        "plasmaLaunch_K_cartesian": K_launch,
        "plasmaLaunch_Psi_3D_lab_cartesian": Psi_launch,
        "find_B_method": field,
        "density_fit_method": LinearFit(1.0, n_cutoff),
        "first_harmonic_flag": "raise",
        "second_harmonic_flag": "raise",
        "delta_X": 1e-3,
        "delta_Y": 1e-3,
        "delta_Z": 1e-3,
        "len_tau": 200,
        "rtol": 3e-8,
        "atol": 1e-11,
        "figure_flag": False,
        "console_log_level": "WARNING",
        "output_path": output_path,
    }
    kwargs.update(overrides)
    return kwargs
