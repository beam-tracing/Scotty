# -*- coding: utf-8 -*-
# Copyright 2018 - 2023, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

"""
The entry point of Scotty: `beam_me_up` traces the ray, propagates the beam
and analyses the result, saving everything to one output file.

How a run works
~~~~~~~~~~~~~~~

- ``geometry`` is ``"cylindrical"`` (axisymmetric fields; :math:`K_\\zeta` is
  conserved, and :math:`K^2 = K_R^2 + (K_\\zeta / R)^2 + K_Z^2`) or
  ``"cartesian"`` (general 3D fields).
- ``launch_flag="vacuum_analytic"`` launches the beam in vacuum, propagates
  it analytically (as a Gaussian beam in vacuum) to the plasma boundary and
  applies the boundary condition there; the solvers start at the boundary.
  ``Psi_BC_flag`` is ``"continuous"`` (density continuous at the edge, but
  not its gradient), ``"discontinuous"`` (density jumps at the edge), or
  ``None`` (density continuous and flat at the edge, so :math:`K` and
  :math:`\\Psi` carry straight over from vacuum; this is checked, and an
  error suggests ``"continuous"`` if the profile is not zero with zero
  gradient where the beam enters). This is v3's
  ``vacuumLaunch_flag=True`` with ``vacuum_propagation_flag=True``.
- ``launch_flag="vacuum_numerical"`` launches the beam in vacuum and starts
  the solvers at the antenna, so the beam is integrated numerically through
  the vacuum, across the plasma boundary and into the plasma. There is no
  boundary condition (``Psi_BC_flag`` must be ``None``), and the quantities
  at the plasma entry (``Psi_3D_entry_labframe_*``,
  ``distance_from_launch_to_entry``) are NaN. This is v3's
  ``vacuumLaunch_flag=True`` with ``vacuum_propagation_flag=False``. It
  refuses ``derivative_method="jax"`` (the jump in Psi at the plasma entry).
  For special cases only: see ``launch_flag`` in `beam_me_up`.
- ``launch_flag="plasma"`` starts the beam at ``launch_position``, which must
  be inside the plasma, with ``plasmaLaunch_K_cartesian`` (the wavevector,
  Cartesian lab-frame components :math:`K_X, K_Y, K_Z` in m⁻¹) and
  ``plasmaLaunch_Psi_3D_lab_cartesian`` (the 3×3 complex :math:`\\Psi` in the
  Cartesian lab frame, in m⁻²; not used with ``ray_tracing_flag``). There is
  no vacuum propagation or boundary condition, so the launch angles,
  ``launch_beam_width`` and ``launch_beam_curvature`` are ignored, and
  ``Psi_BC_flag`` has no effect. :math:`K` must satisfy the dispersion
  relation of the mode asked for (``mode_flag`` 1, -1, ``"O"`` or ``"X"``).
  With no launched beam, ``beam_waist``, ``filterfun_b`` and ``filterfun_all`` are NaN.
- Positions along the way: *launch* is where the beam starts in vacuum;
  *entry* is at the plasma boundary, before the boundary conditions
  (``Psi_BC_flag``) are applied; *initial* is at the plasma boundary after
  the boundary conditions, where the solvers start. For
  ``launch_flag="vacuum_numerical"`` the solvers start at the antenna, and
  for ``launch_flag="plasma"`` at ``launch_position`` (e.g. ``q_launch``,
  ``Psi_3D_entry_labframe``, ``q_initial``).
- ``mode_flag`` picks a root of the Booker quadratic: 1 or -1 directly, or
  ``"O"`` / ``"X"``. The O-mode is the root more polarised along
  :math:`\\hat{b}` (for perpendicular propagation, :math:`E \\parallel B`);
  which of 1 and -1 that is depends on the plasma and :math:`K`. This also
  works at zero density (e.g. at the plasma edge), where both roots have
  :math:`N = 1`, from their polarisations' zero-density limits. It fails
  only for :math:`K` nearly along :math:`B`, where both modes are circularly
  polarised; give 1 or -1 there. The upper hybrid resonance stops the X-mode
  (with ``upper_hybrid_flag="stop"``, the default), whichever ``mode_flag``
  it was launched with.
- ``ray_tracing_flag=True`` traces only the ray, with no beam.
- Scripts written for Scotty v3 can be converted with `scotty.compat`.

Output
~~~~~~

An `xarray.DataTree` with the groups ``inputs``, ``solver``, ``beam`` and
``diagnostics/dbs``, saved as ``scotty_output<suffix>.h5``.

Coordinates
~~~~~~~~~~~

- ``X, Y, Z`` - Lab Cartesian coordinates
- ``R, zeta, Z`` - Lab cylindrical coordinates
- ``x, y, g`` - Beam coordinates
- ``u1, u2, b`` - Field-aligned coordinates

Abbreviations
~~~~~~~~~~~~~

- ``bs`` - backscattered
- ``filterfun`` - filter function (``filterfun_b``, ``filterfun_p``, ``filterfun_r``,
  ``filterfun_m``)
- ``delta_ne_sq`` - model turbulence spectrum, the spectral density of the
  density fluctuations at the backscattered wavenumber
- ``ne`` - equilibrium electron density
- ``dt`` - datatree (stores data)

Angles
~~~~~~

- ``theta`` - angle between g and u1, small when mismatch is small
- ``theta_m`` - mismatch angle, angle between u1 and K

Units
~~~~~

- SI units
- Distance in m
- Angles in rad
- Temperature in keV
- Electron cyclotron frequency positive
"""

import datetime
import logging
import numpy as np
import pathlib
from scotty.analysis import basic_analysis
from scotty.diagnostics.dbs import dbs_analysis
from scotty.beam_solver import beam_tracing
from scotty.checks import (
    VALID_GEOMETRIES,
    VALID_LAUNCH_FLAGS,
    VALID_LAUNCH_MODE_FLAGS,
    VALID_PSI_BC_FLAGS,
    VALID_RESONANCE_FLAGS,
    LaunchBeamArgument,
    Parameters,
)
from scotty.data_io import (
    dict_to_dataset,
    inputs_to_dicts,
    solver_output_to_dicts,
    to_output_tree,
    write_output_tree,
)
from scotty.derivatives import clear_derivative_cache
from scotty.geometry import (
    MagneticField_Cylindrical,
    MagneticField_Cartesian,
    create_magnetic_geometry,
)
from scotty.hamiltonian import initialise_hamiltonians, assign_hamiltonians
from scotty.launch import (
    find_plasma_entry_position,
    find_auto_delta_signs,
    find_O_mode_flag,
    find_plasma_entry_parameters,
)
from scotty.logger import config_logger, arr2str
from scotty.profile_fit import ProfileFitLike, make_fit
from scotty.ray_solver import ray_tracing
from scotty.typing import FloatArray, PathLike
from scotty._commit_version import software_version as __version__
from typing import Optional, Sequence, Tuple, Union
import uuid
import xarray as xr


def beam_me_up(
    # Main parameters
    geometry: VALID_GEOMETRIES,
    poloidal_launch_angle_Torbeam: float,
    toroidal_launch_angle_Torbeam: float,
    launch_freq_GHz: float,
    launch_beam_width: LaunchBeamArgument,
    launch_beam_curvature: LaunchBeamArgument,
    launch_position: FloatArray,
    mode_flag: VALID_LAUNCH_MODE_FLAGS,
    # Solver settings and finite-difference parameters
    launch_flag: VALID_LAUNCH_FLAGS,
    Psi_BC_flag: VALID_PSI_BC_FLAGS,
    # Sources of the magnetic field and the density: no defaults, so that a
    # run never falls back on a file the user didn't ask for
    find_B_method: Union[str, MagneticField_Cylindrical, MagneticField_Cartesian],
    density_fit_method: Union[str, ProfileFitLike],
    relativistic_flag: bool = False,  # includes relativistic corrections to electron mass when set to True
    first_harmonic_flag: VALID_RESONANCE_FLAGS = "stop",  # at the fundamental: "stop" (1e-3 short of it) or "raise"
    second_harmonic_flag: VALID_RESONANCE_FLAGS = "stop",  # at the second cyclotron harmonic: "stop", "raise" or "pass"
    upper_hybrid_flag: VALID_RESONANCE_FLAGS = "stop",  # at the upper hybrid layer (X-mode only): "stop" (1e-2 short of it) or "raise"
    auto_delta_sign: bool = True,  # For flipping signs to maintain forward difference
    derivative_method: str = "finite-difference",  # or "jax": exact derivatives of H (optional JAX)
    solver_method: str = "scipy",  # or "diffrax" (with derivative_method="jax"): the compiled ray and beam solves
    delta_X: float = 1e-5,  # in m, as the other spatial steps
    delta_Y: float = 1e-5,
    delta_R: float = 1e-5,
    delta_Z: float = 1e-5,
    delta_K_X: float = 1e-1,  # in m^-1, as the other wavevector steps
    delta_K_Y: float = 1e-1,
    delta_K_R: float = 1e-1,
    delta_K_zeta: float = 1e-1,  # a step in the toroidal mode number
    delta_K_Z: float = 1e-1,
    len_tau: int = 4002,
    rtol: float = 1e-4,  # for solve_ivp of the ray/beam solvers
    atol: float = 1e-7,  # for solve_ivp of the ray/beam solvers
    poloidal_flux_enter: Optional[float] = None,  # None: where the density starts
    poloidal_flux_zero_density: Optional[
        float
    ] = None,  # Deprecated: when polflux > this, Scotty sets density = 0
    poloidal_flux_zero_temperature: Optional[
        float
    ] = None,  # Deprecated: temperature analogue of poloidal_flux_zero_density
    # Data input and output arguments: the paths of the files themselves
    magnetic_data_path: Optional[PathLike] = None,
    ne_data_path: Optional[PathLike] = None,
    Te_data_path: Optional[PathLike] = None,
    output_path: PathLike = pathlib.Path("."),
    output_filename_suffix: str = "",
    # Interpolation settings
    density_fit_parameters: Optional[Sequence] = None,
    temperature_fit_method: Optional[Union[str, ProfileFitLike]] = None,
    temperature_fit_parameters: Optional[Sequence] = None,
    interp_order_magnetic: Union[str, int] = 5,
    interp_smoothing_magnetic: float = 0,
    interp_order_ne: Union[str, int] = 5,
    interp_smoothing_ne: float = 0,
    interp_order_Te: Union[str, int] = 5,
    interp_smoothing_Te: float = 0,
    # Logging flags
    console_log_level: Union[
        str, int
    ] = "INFO",  # For returning log messages on console
    file_log_level: Optional[
        Union[str, int]
    ] = None,  # For returning log messages on a log file
    # Plotting flags
    figure_flag: bool = False,
    # Analysis flags
    analysis_flag: bool = True,
    dbs_analysis_flag: bool = True,
    # Additional flags
    ray_tracing_flag: bool = False,
    return_dt_field: bool = False,  # Also return the field object
    write_output: bool = True,
    # Keeping the extra kwargs for parsing later
    **kwargs,
) -> Union[
    xr.DataTree, Tuple[xr.DataTree, MagneticField_Cylindrical | MagneticField_Cartesian]
]:
    r"""Trace a beam through a plasma and compute its DBS filter function.

    Launches a Gaussian beam, traces its central ray and propagates the beam
    (its :math:`\Psi`) along it, then analyses the result, returning it as an
    `xarray.DataTree` and saving it to
    ``output_path / f"scotty_output{output_filename_suffix}.h5"``.

    Scripts written for Scotty v3 use arguments that v4 renamed or removed
    (e.g. ``vacuumLaunch_flag``, ``vacuum_propagation_flag``), and miss the
    required ``geometry``, ``launch_flag`` and ``Psi_BC_flag``. Convert them
    with ``beam_me_up(**scotty.compat.from_v3_kwargs(kwargs))``.

    Parameters
    ----------
    geometry : {"cylindrical", "cartesian"}
        Coordinates of the field and of the solvers: ``"cylindrical"``
        :math:`(R, \zeta, Z)` for axisymmetric fields, or ``"cartesian"``
        :math:`(X, Y, Z)` for general 3D fields. Outputs are given in both.
    poloidal_launch_angle_Torbeam : float
        Poloidal launch angle in degrees, in the TORBEAM convention
    toroidal_launch_angle_Torbeam : float
        Toroidal launch angle in degrees, in the TORBEAM convention. Both
        angles are measured from the local :math:`R` direction at the antenna,
        so they mean the same for an antenna at any :math:`\zeta`
    launch_freq_GHz : float
        Beam frequency in GHz
    launch_beam_width : float
        Beam width :math:`W` at the antenna, in m. A 2-tuple or 3-tuple is
        reserved for elliptical and astigmatic beams, and raises
        ``NotImplementedError`` for now
    launch_beam_curvature : float
        Curvature of the beam's wavefronts at the antenna, :math:`1/R_c`, in
        m⁻¹ (negative for a converging beam). A 2-tuple or 3-tuple is reserved,
        as for ``launch_beam_width``
    launch_position : array_like, shape (3,)
        Antenna position: :math:`(R, \zeta, Z)` for ``geometry="cylindrical"``,
        :math:`(X, Y, Z)` for ``"cartesian"``. For
        ``launch_flag="plasma"``, where the solvers start, inside the plasma
    mode_flag : {1, -1, "O", "X"}
        Which root of the Booker quadratic to trace: 1 or -1 directly, or
        ``"O"`` / ``"X"``, decided from the two roots' polarisations where the
        solvers start (see the module notes). ``"O"`` and ``"X"`` raise where
        the polarisations are too alike to tell apart (:math:`K` nearly along
        :math:`B`)
    launch_flag : {"vacuum_analytic", "vacuum_numerical", "plasma"}
        How the beam reaches the plasma:

        - ``"vacuum_analytic"``: launched at the antenna, propagated
          analytically through the vacuum to the plasma boundary
          (``poloidal_flux_enter``), where ``Psi_BC_flag`` is applied; the
          solvers start there. v3's ``vacuumLaunch_flag=True``,
          ``vacuum_propagation_flag=True``.
        - ``"vacuum_numerical"``: launched at the antenna, where the solvers
          start; the beam is integrated numerically through the vacuum and
          into the plasma, with no boundary conditions. The plasma-entry
          quantities are saved as NaN. v3's ``vacuumLaunch_flag=True``,
          ``vacuum_propagation_flag=False``. Not with
          ``derivative_method="jax"``, which misses the jump in Psi at the
          density's kink where the beam enters (see ``derivative_method``).

          For special cases only: the density and its gradient must be
          continuous all along the beam, including where the density starts
          (zero, with zero gradient). **Do not use it otherwise**, e.g. for a
          density that starts with a slope or a jump. Psi must then jump where
          the density starts (and K too, if the density jumps), and the solvers
          can step over that point without noticing: Psi, the beam widths and
          the DBS results (and the ray, if the density jumps) are wrong or NaN,
          often with no error raised, and the warning that Psi . g differs from
          dK/dtau may not appear. Tightening ``rtol`` does not make it safe. Use
          ``"vacuum_analytic"`` with ``Psi_BC_flag="continuous"`` (a slope) or
          ``"discontinuous"`` (a jump) instead. A kink or a jump further in can
          be missed with any launch: smooth the profile there.
        - ``"plasma"``: the solvers start at ``launch_position``, inside the
          plasma, with ``plasmaLaunch_K_cartesian`` and
          ``plasmaLaunch_Psi_3D_lab_cartesian``. v3's
          ``vacuumLaunch_flag=False``.
    Psi_BC_flag : {"continuous", "discontinuous", None}
        Boundary conditions for :math:`K` and :math:`\Psi` at the plasma
        boundary, used with ``launch_flag="vacuum_analytic"`` only:

        - ``"continuous"``: the density is continuous at the boundary, but
          its gradient is not.
        - ``"discontinuous"``: the density jumps at the boundary.
        - ``None``: no boundary conditions. :math:`K` and :math:`\Psi`
          carry straight over from vacuum, which needs the density to be zero
          with zero gradient at the boundary; this is checked.

        Must be ``None`` for ``launch_flag="vacuum_numerical"`` (there is no
        boundary step), and has no effect for ``"plasma"``. Booleans (v3's
        deprecated values) raise a `ValueError`.
    relativistic_flag : bool, default False
        Include the relativistic correction to the electron mass, from the
        temperature profile
    first_harmonic_flag : {"stop", "raise"}, default "stop"
        What the ray does at the first harmonic of the electron cyclotron
        resonance (the fundamental), :math:`\omega_{ce} = \omega`:

        - ``"stop"``: the ray stops, and the output ends 1e-3 short of the
          layer, in :math:`\omega_{ce} / \omega`. Closer, :math:`K` isn't
          resolved and can jump off the dispersion relation;
        - ``"raise"``: a ``RuntimeError`` is raised.

        ``"pass"`` is refused: the cold-plasma Hamiltonian is singular at the
        first harmonic, so the ray can't be traced past it (#169). A ray that
        starts on it raises whatever the flag
    second_harmonic_flag : {"stop", "raise", "pass"}, default "stop"
        What the ray does at the second harmonic of the electron cyclotron
        resonance, :math:`2 \omega_{ce} = \omega`: ``"stop"`` ends the ray
        and the output there, ``"raise"`` raises a ``RuntimeError``, and
        ``"pass"`` carries on through it (the cold-plasma Hamiltonian is
        regular there). A ray that starts on it raises unless the flag is
        ``"pass"``
    upper_hybrid_flag : {"stop", "raise"}, default "stop"
        What the X-mode does at the upper hybrid resonance,
        :math:`\omega_{UH} = \omega`. It applies to the X-mode only (whichever
        ``mode_flag`` that is), and is ignored for the O-mode. The X-mode's
        refractive index goes to infinity at the layer, and the ray only
        approaches it asymptotically, so:

        - ``"stop"``: the ray stops, and the output ends, 1e-2 short of the
          layer, in :math:`\omega_{UH} / \omega`. Closer, the output points
          are off the dispersion relation, and with :math:`K` perpendicular to
          :math:`B` the solver stalls;
        - ``"raise"``: a ``RuntimeError`` is raised there.

        ``"pass"`` is refused, as the ray can't be traced through the layer. An
        X-mode ray that starts within 1e-2 of the layer raises whatever the
        flag

        With a temperature profile (``relativistic_flag``), the three layers
        include the relativistic mass correction. They replace
        ``resonance_flag``, which now raises; v3's ``resonance_flag`` ``True``
        and ``False`` are converted by `scotty.compat.from_v3_kwargs`
    auto_delta_sign : bool, default True
        Flip the signs of the spatial steps so that the forward differences
        point into the plasma at the plasma entry point
    derivative_method : {"finite-difference", "jax"}, default "finite-difference"
        How the derivatives of H are found: by finite differences with the
        steps below, or exactly, by automatic differentiation with the
        optional package JAX (``pip install scotty-beam-tracing[jax]``; cylindrical
        geometry only). With "jax" the steps below still set the finite
        differences of the field (b-hat and the poloidal flux, in the
        analysis, and the poloidal flux's derivatives in the boundary
        conditions) and,
        through ``auto_delta_sign``, which side of the entry those take;
        only H's own derivatives are exact. Within 1e-9 (relative, in
        poloidal flux) of ``poloidal_flux_enter``, where the density starts
        with a kink (at its zero point, or where a spline's data end), the
        profiles' derivatives are the plasma side's, which matches the
        finite differences at the entry point; the discontinuous boundary
        condition uses them there too. Importing JAX switches on its 64-bit
        mode for the whole process. See `scotty.jax_hamiltonian`.

        Exact normal incidence is not supported with "jax", in O-mode or
        X-mode. This is where the wavevector is along the gradient of the
        poloidal flux at the cut-off, so that ``|K| -> 0`` there: launch
        angles of zero give it only if the beam is also launched towards the
        magnetic axis (at its height, for circular flux surfaces).
        ``Psi_RR`` has a pole at the cut-off and the beam solve stops there
        with a ``RuntimeError`` at every tolerance. Finite differences may
        get past it, but their result then depends on ``delta_K_zeta`` (an
        error proportional to the ray's H residual over the step) and fails
        at other spatial steps. A small tilt of the launch gets the solve
        past the cut-off, but close to normal incidence the beam focuses
        there, and the filter function's integral has to be converged in
        ``rtol`` and ``len_tau`` with either method. On the DBS_synthetic
        preset launched at the axis' height, 0.01 degrees off, the integral
        ``int_filterfun_all_dl`` came out anywhere between 3 and 29 as they
        were tightened; 0.3 degrees off, it stayed within 2 %.

        ``launch_flag="vacuum_numerical"`` is refused with "jax". Its solve
        crosses the point where the density starts, which is a kink in
        most profiles (a jump in some), so Psi jumps there; JAX's
        pointwise derivatives miss the jump, and Psi, the beam widths and
        the DBS results beyond the entry would be wrong. Launch at the
        plasma edge instead (``"vacuum_analytic"`` with
        ``Psi_BC_flag="continuous"`` or ``"discontinuous"``); finite
        differences are not a way round it: see ``launch_flag``. Ray-tracing
        runs are refused with it too, though only Psi is affected where the
        density starts at a kink.

        For the same reason, a run with "jax" is refused, once its beam is
        solved, if the beam crossed a kink inside the plasma, in the density
        or in the temperature of a relativistic run. A ``SmoothingSplineFit``
        has one at every knot if its order is 1, and where its data start
        or end inside the plasma, unless they are flat there. Any profile has
        one where it reaches zero inside ``poloidal_flux_enter``, or is clipped
        there because it would be negative, unless it does so smoothly. Change
        the profile rather than the derivative method: finite differences see a
        kink only if the solver evaluates them within a step of it (1e-5 m),
        so at the default ``rtol`` they can give the same wrong result as "jax".
        Ray-tracing runs are not refused, since the ray needs only first
        derivatives
    solver_method : {"scipy", "diffrax"}, default "scipy"
        The ODE solver of the ray solve (q and K from the launch until the
        ray leaves the plasma or reaches a resonance) and of the beam solve
        (q, K and Psi up to there): SciPy's ``solve_ivp`` (RK45), or the same
        method (Dormand-Prince 5(4)) from the optional package diffrax,
        compiled with H's derivatives by JAX (``derivative_method="jax"``
        only; installed by the extra ``jax`` on Python 3.11 or later). The
        tolerances mean the same in both; the step-size rules differ
        slightly, so the two agree to within the tolerances, not to
        rounding, except on the last few output points (below). The first
        diffrax solve of a process includes a compile of a few seconds. See
        `scotty.jax_ray_solver` and `scotty.jax_beam_solver`.

        The events that stop the ray (leaving the plasma, the LCFS or the
        grid, and the resonances) are found with SciPy's rules in both, so
        the ray stops at the same event, at a ``tau`` that agrees to about
        ten times ``rtol`` for smooth profiles. Where the ray leaves the plasma, diffrax's last
        step of the ray is solved again to end on the edge.

        A last step of the beam solve that crosses the plasma edge, where the
        density has a kink, has an error that neither solver's step-size
        control sees, so the last few output points can be off the dispersion
        relation by more than the tolerance. With SciPy, the beam solve goes on
        to the ``tau`` where the ray stops, and the ray solve can place that
        past the edge, and the last output points with it. With diffrax, the ray
        solve ends on the edge, and the beam solve ends at the last output
        point, one output spacing before. For DBS_synthetic's X-mode beam
        steered 10 degrees toroidally, ``|H_Booker|`` on the last point at the
        default rtol, 1e-4, is 4.5e-4 with SciPy (it is above rtol on 7 of the
        4002 points) and 1.8e-9 with diffrax. At rtol 1e-3 it is 2.9e-3 and
        5.0e-9.

        The last points can still be off with diffrax when rtol is loose and the
        output spacing small: the intermediate evaluations of a long last step
        are less accurate than its end and can lie past the edge, and so can an
        output point if the ray's end is off by more than the spacing. This was
        seen at rtol 1e-2 and 1e-3, but not at the default rtol
    delta_X, delta_Y, delta_R, delta_Z : float, default 1e-5
        Spatial finite-difference steps, in m: ``delta_X`` and ``delta_Y`` for
        ``geometry="cartesian"``, ``delta_R`` for ``"cylindrical"``,
        ``delta_Z`` for both. v3's default was 1e-4
    delta_K_X, delta_K_Y, delta_K_R, delta_K_zeta, delta_K_Z : float, default 0.1
        Wavevector finite-difference steps, in m⁻¹ (``delta_K_zeta`` is a
        step in the toroidal mode number)
    len_tau : int, default 4002
        Number of points along the ray in the output, or one fewer if the
        ray stops at a resonance layer (see :ref:`output`). The filter
        function is integrated on these points. Where the beam focuses
        sharply at the cut-off, its peak can be narrower than their spacing
        if there are far fewer of them. v3's default was 102
    rtol, atol : float, default 1e-4, 1e-7
        Relative and absolute tolerances of the ray and beam solvers
        (`scipy.integrate.solve_ivp`). Use tighter ones (e.g. 1e-6, 1e-9) for
        anything read close to the cut-off, where :math:`\Psi` is steep, and
        when :math:`K` at the cut-off is below about a tenth of its vacuum
        value. v3's defaults were 1e-3, 1e-6. In the beam solver, ``atol``
        applies to :math:`q` as given, and to :math:`K` and :math:`\Psi` scaled
        by :math:`|K|` and :math:`\max|\Psi|` at the initial point (the first
        point in the plasma)
    poloidal_flux_enter : float, optional
        Normalised poloidal flux of the plasma boundary: where the beam
        enters the plasma, and where the ray is stopped when it leaves.
        ``None`` (the default) is where the density starts, going in from
        its zero point, so that the boundary condition is applied there: at a
        density that jumps there, ``"discontinuous"``; at a kink (zero density
        with a finite gradient), ``"continuous"`` or ``"discontinuous"``; at a
        density that starts with zero gradient, any of them. The beam must not
        cross the start of the density, or any other zero of it, inside the
        plasma, where no boundary condition is applied: this is checked. The
        simplest choice, which needs no knowledge of the edge, is
        ``"discontinuous"`` with ``poloidal_flux_enter`` slightly inside where
        the density starts (0.01 inside, say): the thin layer left outside is
        treated as vacuum, which changes little where the edge density is
        small.

        .. versionchanged:: 4.0.0
           The default was 1.0
    poloidal_flux_zero_density : float, optional
        At and above this normalised poloidal flux, the electron density is
        zero. Must be at least ``poloidal_flux_enter``. ``None`` (the default)
        uses the zero point of ``density_fit_method`` when that is a profile
        object (such as `scotty.profile_fit.QuadraticFit`). For density data
        (``"smoothing-spline-file"`` or ``"smoothing-spline"``) it is where the
        data end, or the first point outside their peak that is at most 1e-3
        of it, if that is beyond 1.0. Otherwise it is 1.0.
        If it is given with a profile object, it must agree with the
        profile's zero point.

        .. versionchanged:: 4.1.0
           Density data were dropped beyond 1.0 by default. To drop them still,
           give ``SmoothingSplineFit.from_dat_file(1.0, "ne.dat")``, with the
           order and the smoothing after the name if they aren't 5 and 0

        .. deprecated:: 4.0.0
           Give the zero point to the profile object instead (the first
           argument of the fits in `scotty.profile_fit`). It will be removed
           after Scotty 4.x
    poloidal_flux_zero_temperature : float, optional
        Temperature analogue of ``poloidal_flux_zero_density``; ``None`` (the
        default) uses the zero point of ``temperature_fit_method`` when that is
        a profile object, and ``poloidal_flux_zero_density`` otherwise. If
        given, must be at least ``poloidal_flux_enter``.

        .. deprecated:: 4.0.0
           As ``poloidal_flux_zero_density``
    magnetic_data_path : str or pathlib.Path, optional
        Path of the magnetic field file, for ``find_B_method`` ``"torbeam"``
        (a TORBEAM topfile) or ``"omfit"`` (its OMFIT JSON form). A full path,
        or a path relative to the current folder
    ne_data_path : str or pathlib.Path, optional
        Path of the electron density file, for ``density_fit_method``
        ``"smoothing-spline-file"`` (format: see
        `scotty.profile_fit.SmoothingSplineFit.from_dat_file`)
    Te_data_path : str or pathlib.Path, optional
        Path of the electron temperature file, for ``temperature_fit_method``
        ``"smoothing-spline-file"`` in a relativistic run
    output_path : str or pathlib.Path, default "."
        Directory for the output file (and the log file); created if it does
        not exist
    output_filename_suffix : str, default ""
        Suffix of the output file name, ``scotty_output{suffix}.h5``
    find_B_method : str or MagneticField_Cylindrical or MagneticField_Cartesian
        Required. Source of the magnetic field: a field object, the name of a
        file format (``"torbeam"`` or ``"omfit"``, which read
        ``magnetic_data_path``), or ``"analytical"`` (circular flux surfaces,
        which needs ``B_T_axis``, ``R_axis``, ``minor_radius_a`` and
        ``B_p_a``). The file formats work only in cylindrical geometry.

        Other files are read by constructors in `scotty.geometry`, which take
        the file and, for a file with several times, the time:
        `scotty.geometry.EFITField.from_MAST_saved`,
        `scotty.geometry.EFITField.from_MAST_U_saved` and
        `scotty.geometry.EFITField.from_EFITpp` (B from the poloidal flux),
        and `scotty.geometry.InterpolatedField_Cylindrical.from_npz` (B from
        saved grids of B). For example, ``find_B_method =
        EFITField.from_MAST_saved("29908_equilibrium_data.npz", 0.24)``.
        The output's inputs record the file, as ``magnetic_data_path``, and
        the time the constructor took (the nearest in the file), as
        ``magnetic_data_time``.

        .. versionchanged:: 4.0.0
           ``"test"``, ``"test_notime"``, ``"UDA_saved"`` and ``"EFITpp"``
           are removed, with ``shot`` and ``equil_time``; they raise an
           error that names the constructor that replaces each
    density_fit_method : str or callable
        Required. Electron density profile (in 10¹⁹ m⁻³) as a function of the
        normalised poloidal flux: a callable (e.g. a
        `scotty.profile_fit.ProfileFit`), or the name of a fit, with
        ``density_fit_parameters``:

        - ``"smoothing-spline-file"``: no parameters. Scotty reads the file
          ``ne_data_path`` and fits a spline with ``interp_order_ne`` and
          ``interp_smoothing_ne``
        - ``"smoothing-spline"``: ``[psi, n_e, order, smoothing]``, the data
          as two arrays
        - ``"quadratic"``, ``"linear"``, ``"tanh"``, ``"poly3"`` (or
          ``"polynomial"``) and ``"stefanikova"``: the arguments of
          `scotty.profile_fit.QuadraticFit`, `scotty.profile_fit.LinearFit`,
          `scotty.profile_fit.TanhFit`, `scotty.profile_fit.PolynomialFit`
          and `scotty.profile_fit.StefanikovaFit` after the zero point; for
          example ``"quadratic"`` with ``[4.0]``

        A named fit has its zero point at 1.0, unless the deprecated
        ``poloidal_flux_zero_density`` is given. The two splines are zero
        where their data end instead, if that is further out. For another zero
        point, give a profile object, for example ``QuadraticFit(1.05, 4.0)``
    density_fit_parameters : sequence, optional
        Parameters of the named density fit (see ``density_fit_method``).
        Not used with a callable, and not allowed with
        ``"smoothing-spline-file"``
    temperature_fit_method : str or callable, optional
        Electron temperature profile (in keV), as ``density_fit_method``;
        ``"smoothing-spline-file"`` reads the file ``Te_data_path``, with
        ``interp_order_Te`` and ``interp_smoothing_Te``. Used only with
        ``relativistic_flag``, and required with it
    temperature_fit_parameters : sequence, optional
        Parameters of the named temperature fit, as ``density_fit_parameters``
    interp_order_magnetic, interp_order_ne, interp_order_Te : int or str, default 5
        Order of the splines of the magnetic field and poloidal flux (from
        ``magnetic_data_path``), of the density (from ``ne_data_path``) and
        of the temperature (from ``Te_data_path``): 1, 3, 5 or ``"linear"``,
        ``"cubic"``, ``"quintic"``
    interp_smoothing_magnetic, interp_smoothing_ne, interp_smoothing_Te : float, default 0
        Smoothing factor of the same splines (``s`` of the SciPy splines); 0
        for none, so that the spline goes through every data point. The
        magnetic one is used only in cylindrical geometry
    console_log_level : str or int, default "INFO"
        Level of the log messages printed to the console
    file_log_level : str or int, optional
        Level of the log messages written to a log file in ``output_path``;
        ``None`` for no log file
    figure_flag : bool, default False
        Stored in the output's inputs. v4 does not make figures here yet, so
        ``True`` only logs a warning; see `scotty.plotting`. Separate flags for
        separate figures may come later
    analysis_flag : bool, default True
        Analyse the beam (the output's ``beam`` group: widths, curvatures,
        the dielectric tensor, the path lengths, ...). ``False`` saves only
        the inputs and the solver output
    dbs_analysis_flag : bool, default True
        Also analyse for Doppler backscattering: the ``diagnostics/dbs``
        group, and the variables of ``beam`` that the DBS analysis computes
        (`scotty.data_io.BEAM_FROM_DBS`, which include some properties of the
        beam itself, such as ``beam_waist``, ``theta`` and ``normal_hat``).
        Needs ``analysis_flag``
    ray_tracing_flag : bool, default False
        Trace only the ray, with no beam (v3's ``quick_run``; see
        `scotty.compat.quick_cutoff`)
    return_dt_field : bool, default False
        Also return the magnetic field object
    write_output : bool, default True
        Write the output file. ``False`` writes no file and only returns the
        output, for example for scans that keep their results in memory. The
        output itself is the same either way (its ``date_created`` aside).
        ``output_path`` is still made if it is missing, and is where a log
        file goes. Not recorded in the ``inputs`` group
    **kwargs
        ``B_T_axis``, ``R_axis``, ``minor_radius_a`` and ``B_p_a`` for
        ``find_B_method="analytical"``; ``plasmaLaunch_K_cartesian`` (shape
        (3,), m⁻¹) and ``plasmaLaunch_Psi_3D_lab_cartesian`` (shape (3, 3),
        m⁻², complex), both in Cartesian lab-frame components, for
        ``launch_flag="plasma"``; and ``create_magnetic_geometry``, a dict of
        extra arguments for the field. Other keyword arguments are ignored,
        with a warning that suggests the closest argument name. The arguments
        removed in 4.0.0 (``interp_order``, ``interp_smoothing``,
        ``input_filename_suffix``, ``shot``, ``equil_time``) raise an error
        that names what replaces them.

    Returns
    -------
    xarray.DataTree, or tuple of (xarray.DataTree, field)
        The output, with the groups ``inputs``, ``solver``, ``beam`` and
        ``diagnostics/dbs``, and the field if ``return_dt_field``
    """

    # Start from an empty derivative cache: entries from an earlier run in the
    # same process (e.g. one that raised) would otherwise stay in memory
    clear_derivative_cache()

    ##################################################
    #
    # INITIALISATION ROUTINE
    #
    ##################################################
    params = Parameters(
        # Main parameters
        geometry=geometry,
        poloidal_launch_angle_Torbeam=poloidal_launch_angle_Torbeam,
        toroidal_launch_angle_Torbeam=toroidal_launch_angle_Torbeam,
        launch_freq_GHz=launch_freq_GHz,
        launch_beam_width=launch_beam_width,
        launch_beam_curvature=launch_beam_curvature,
        q_launch=launch_position,
        mode_flag_launch=mode_flag,
        # Solver settings and finite-difference parameters
        launch_flag=launch_flag,
        Psi_BC_flag=Psi_BC_flag,
        relativistic_flag=relativistic_flag,
        first_harmonic_flag=first_harmonic_flag,
        second_harmonic_flag=second_harmonic_flag,
        upper_hybrid_flag=upper_hybrid_flag,
        auto_delta_sign=auto_delta_sign,
        derivative_method=derivative_method,
        solver_method=solver_method,
        deltas_cylindrical=np.array(
            [delta_R, delta_Z, delta_K_R, delta_K_zeta, delta_K_Z], dtype=float
        ),
        deltas_cartesian=np.array(
            [delta_X, delta_Y, delta_Z, delta_K_X, delta_K_Y, delta_K_Z], dtype=float
        ),
        len_tau=len_tau,
        rtol=rtol,
        atol=atol,
        poloidal_flux_enter=poloidal_flux_enter,
        poloidal_flux_zero_density=poloidal_flux_zero_density,
        poloidal_flux_zero_temperature=poloidal_flux_zero_temperature,
        # Data input and output arguments
        magnetic_data_path=magnetic_data_path,
        ne_data_path=ne_data_path,
        Te_data_path=Te_data_path,
        output_path=output_path,
        output_filename_suffix=output_filename_suffix,
        # Interpolation settings
        find_B_method=find_B_method,
        density_fit_method=density_fit_method,
        density_fit_parameters=density_fit_parameters,
        temperature_fit_method=temperature_fit_method,
        temperature_fit_parameters=temperature_fit_parameters,
        interp_order_magnetic=interp_order_magnetic,
        interp_smoothing_magnetic=interp_smoothing_magnetic,
        interp_order_ne=interp_order_ne,
        interp_smoothing_ne=interp_smoothing_ne,
        interp_order_Te=interp_order_Te,
        interp_smoothing_Te=interp_smoothing_Te,
        # Plotting flags
        figure_flag=figure_flag,
        # Analysis flags
        analysis_flag=analysis_flag,
        dbs_analysis_flag=dbs_analysis_flag,
        # Additional flags
        ray_tracing_flag=ray_tracing_flag,
        # return_dt_field = return_dt_field,
        # Extra kwargs for parsing
        **kwargs,
    )

    # Setting up the logger
    config_logger(
        console_log_level,
        file_log_level,
        params.output_path,
        params.output_filename_suffix,
    )
    log = logging.getLogger(__name__)
    log.debug(f"Saved and validated launch parameters")
    log.debug(f"Initialised logger")
    if figure_flag:
        log.warning(
            "figure_flag=True makes no figures in v4: use scotty.plotting instead"
        )

    log.info(f"""\n
    ##################################################
    #
    # STARTING ROUTINE
    #
    ##################################################
    #
    # Beam trace me up, Scotty!
    # Version {__version__}
    # Run ID: {uuid.uuid4()}
    #
    ##################################################
    #
    # Starting run for:
    #   - Geometry = {params.geometry}
    #   - Pol. launch angle = {params.poloidal_launch_angle_deg_Torbeam} deg
    #   - Tor. launch angle = {params.toroidal_launch_angle_deg_Torbeam} deg
    #   - Launch frequency = {params.launch_frequency_GHz} GHz
    #   - Launch beam width = {params.launch_beam_width} m
    #   - Launch beam curvature = {params.launch_beam_curvature} m^-1
    #   - Launch position {"[R,zeta,Z]" if params.geometry == "cylindrical" else "[X,Y,Z]"} = {arr2str(params.q_launch)}
    #   - Mode flag = {params.mode_flag_launch}
    #
    #   - find_B_method = {params.find_B_method}
    #   - launch_flag = {params.launch_flag}
    #   - Psi_BC_flag = {params.Psi_BC_flag}
    #   - relativistic flag = {params.relativistic_flag}
    #   - figure flag = {params.figure_flag}
    #   - analysis flag = {params.analysis_flag}
    #   - DBS analysis flag = {params.dbs_analysis_flag}
    #
    ##################################################
    """)

    log.debug(f"Setting experimental profiles for density")
    params.set_experimental_profiles()

    # Using the electron density data, create a spline fit as a
    # function of poloidal flux, i.e.:
    # density_fit(poloidal_flux) = electron_density
    density_fit = make_fit(
        method=params.density_fit_method,
        poloidal_flux_zero_density=params.poloidal_flux_zero_density,
        parameters=params.density_fit_parameters,
    )
    params.set_poloidal_flux_enter(density_fit)
    params.log_density_data_end(density_fit)

    # Using the temperature data, create a fit as a function of poloidal
    # flux, i.e. temperature_fit(poloidal_flux) = temperature. Only used for
    # relativistic corrections, as in v3 (beam-tracing/Scotty#151)
    if params.relativistic_flag:
        temperature_fit = make_fit(
            method=params.temperature_fit_method,
            poloidal_flux_zero_density=params.poloidal_flux_zero_temperature,
            parameters=params.temperature_fit_parameters,
            quantity="temperature",
        )
    else:
        temperature_fit = None

    # Analytical field parameters can be passed directly to beam_me_up (as in
    # v3) or nested in `create_magnetic_geometry`; the nested ones take priority
    field_kwargs = {
        key: value
        for key, value in {
            "B_T_axis": params.B_T_axis,
            "R_axis": params.R_axis,
            "minor_radius_a": params.minor_radius_a,
            "B_p_a": params.B_p_a,
        }.items()
        if value is not None
    }
    field_kwargs.update(kwargs.get("create_magnetic_geometry", {}))

    # If the user has already pre-loaded a field, use it
    # Otherwise, create a new one from the specified data pathway
    field = create_magnetic_geometry(
        geometry=params.geometry,
        find_B_method=find_B_method,  # not from params because we only store the string/name, but find_B_method is probably already a MagField class
        interp_order_str=params.interp_order_magnetic_str,
        interp_order_int=params.interp_order_magnetic,
        interp_smoothing=params.interp_smoothing_magnetic,
        magnetic_data_path=params.magnetic_data_path,
        **field_kwargs,
    )

    log.info(f"""\n
    ##################################################
    #
    # LAUNCH ROUTINE
    #
    ##################################################
    """)

    if params.launch_flag == "plasma":
        log.warning(
            "`launch_flag` = 'plasma': the beam starts at `launch_position` with "
            "`plasmaLaunch_K_cartesian` and `plasmaLaunch_Psi_3D_lab_cartesian`, so "
            "the launch angles, `launch_beam_width` and `launch_beam_curvature` are "
            "not used"
        )

    if params.launch_flag == "vacuum_numerical":
        log.info(
            "`launch_flag` = 'vacuum_numerical': the solvers start at the antenna and "
            "integrate through the vacuum into the plasma, with no boundary conditions"
        )

    def _entry_position():
        return find_plasma_entry_position(
            poloidal_launch_angle_deg_Torbeam=params.poloidal_launch_angle_deg_Torbeam,
            toroidal_launch_angle_deg_Torbeam=params.toroidal_launch_angle_deg_Torbeam,
            q_launch=params.q_launch,
            launch_flag=params.launch_flag,
            field=field,
            poloidal_flux_enter=params.poloidal_flux_enter,
            boundary_adjust=1e-6,
        )

    # Where the solvers start: the plasma entry position (or the launch
    # position, inside the plasma, for a plasma launch), or the antenna for a
    # numerical vacuum launch. The delta signs are set at the entry position
    # in every case, as in v3, so that the forward differences point into the
    # plasma where the beam crosses its boundary; a numerical vacuum launch
    # looks for the entry only for this, as v3 did
    if params.launch_flag == "vacuum_numerical":
        params.q_initial = params.q_launch
        q_delta_signs = _entry_position() if params.auto_delta_sign else params.q_launch
    else:
        params.q_initial = _entry_position()
        q_delta_signs = params.q_initial

    # Setting the delta signs
    spatial_deltas = find_auto_delta_signs(
        auto_delta_sign=params.auto_delta_sign,
        q_initial=q_delta_signs,
        deltas=params.deltas[:-3],
        field=field,
    )

    if params.geometry == "cylindrical":
        params.delta_R, params.delta_Z = spatial_deltas
    elif params.geometry == "cartesian":
        params.delta_X, params.delta_Y, params.delta_Z = spatial_deltas
    # The Hamiltonians below take their spacings from `params.deltas`, so
    # update its spatial part as well
    params.deltas = np.concatenate([spatial_deltas, params.deltas[-3:]])

    # Initialises the Hamiltonian H for `mode_flag`s +1 and -1
    (
        hamiltonian_pos1,
        hamiltonian_neg1,
    ) = initialise_hamiltonians(
        launch_angular_freq=params.launch_angular_frequency,
        deltas=params.deltas,
        field=field,
        density_fit=density_fit,
        temperature_fit=temperature_fit,
        derivative_method=params.derivative_method,
        poloidal_flux_enter=params.poloidal_flux_enter,
    )

    # Calculating the plasma entry parameters
    (
        params.K_launch,
        params.K_initial,
        params.Psi_3D_launch_labframe,
        params.Psi_3D_entry_labframe,
        params.Psi_3D_initial_labframe,
        params.distance_from_launch_to_entry,
        params.e_hat_initial,
        params.mode_flag_initial,
        params.mode_index,
    ) = find_plasma_entry_parameters(
        ray_tracing_flag=params.ray_tracing_flag,
        launch_flag=params.launch_flag,
        Psi_BC_flag=params.Psi_BC_flag,
        mode_flag_launch=params.mode_flag_launch,
        poloidal_launch_angle_deg_Torbeam=params.poloidal_launch_angle_deg_Torbeam,
        toroidal_launch_angle_deg_Torbeam=params.toroidal_launch_angle_deg_Torbeam,
        q_launch=params.q_launch,
        q_initial=params.q_initial,
        launch_beam_width=params.launch_beam_width,
        launch_beam_curvature=params.launch_beam_curvature,
        field=field,
        K_plasmaLaunch_cartesian=params.K_plasmaLaunch_cartesian,
        Psi_3D_plasmaLaunch_labframe_cartesian=params.Psi_3D_plasmaLaunch_labframe_cartesian,
        hamiltonian_pos1=hamiltonian_pos1,
        hamiltonian_neg1=hamiltonian_neg1,
        tol_H=1e-2,
    )

    # Assigning the correct Hamiltonian
    (
        hamiltonian,
        hamiltonian_other,
    ) = assign_hamiltonians(
        mode_flag_initial=params.mode_flag_initial,
        hamiltonian_pos1=hamiltonian_pos1,
        hamiltonian_neg1=hamiltonian_neg1,
        q_initial=params.q_initial,
        K_initial=params.K_initial,
        tol_H=1e-5,
    )

    # Whether the traced root is the X-mode, from the two roots'
    # polarisations where the solvers start, for the upper hybrid resonance
    try:
        X_mode = params.mode_flag_initial != find_O_mode_flag(
            params.q_initial,
            params.K_initial,
            field,
            params.launch_angular_frequency,
            density_fit,
            temperature_fit,
        )
    except ValueError as error:
        # K nearly along B: the roots' polarisations are too alike to label
        X_mode = params.mode_flag_initial == -1
        log.warning(
            f"{error}. For the upper hybrid resonance, taking `mode_flag` = -1 as "
            f"the X-mode, so this is the {'X' if X_mode else 'O'}-mode"
        )
    log.info(
        f"Tracing the {'X' if X_mode else 'O'}-mode (`mode_flag` = {params.mode_flag_initial})"
    )

    log.info(f"""\n
    ##################################################
    #
    # RAY TRACING ROUTINE
    #
    ##################################################
    """)

    (
        ray_status,
        ray_nfev,
        ray_duration,
        tau_points,
        params.tau_leave,
        params.left_plasma,
        q_K_output,
    ) = ray_tracing(
        q_initial=params.q_initial,
        K_initial=params.K_initial,
        poloidal_flux_enter=params.poloidal_flux_enter,
        hamiltonian=hamiltonian,
        ray_tracing_flag=params.ray_tracing_flag,
        rtol=params.rtol,
        atol=params.atol,
        len_tau=params.len_tau,
        first_harmonic_flag=params.first_harmonic_flag,
        second_harmonic_flag=params.second_harmonic_flag,
        upper_hybrid_flag=params.upper_hybrid_flag,
        X_mode=X_mode,
        solver_method=params.solver_method,
        # tau_max = 1e5,
    )

    if q_K_output is not None:  # params.ray_tracing_flag
        params.solver_status = ray_status
        params.solver_nfev = ray_nfev
        params.solver_duration = ray_duration
        params.tau_output = tau_points
        params.q_output = q_K_output[:3].T  # (N, 3)
        params.K_output = q_K_output[3:].T  # (N, 3)
        params.Psi_3D_output_labframe = None
    else:  # the beam solver needs only the tau points and where the ray stops
        log.info(f"""\n
    ##################################################
    #
    # BEAM TRACING ROUTINE
    #
    ##################################################
    """)

        if params.solver_method == "diffrax":
            # Imported here so that Scotty runs without diffrax installed
            from scotty.jax_beam_solver import beam_tracing_diffrax as beam_solver
        else:
            beam_solver = beam_tracing
        (
            params.solver_status,
            params.solver_nfev,
            params.solver_duration,
            params.tau_output,  # (N,)
            params.q_output,  # (N, 3)
            params.K_output,  # (N, 3)
            params.Psi_3D_output_labframe,  # (N, 3, 3)
        ) = beam_solver(
            tau_leave=params.tau_leave,
            tau_points=tau_points,
            q_initial=params.q_initial,
            K_initial=params.K_initial,
            Psi_3D_initial_labframe=params.Psi_3D_initial_labframe,
            hamiltonian=hamiltonian,
            rtol=params.rtol,
            atol=params.atol,
        )
        params.refuse_jax_kink_crossings(density_fit, temperature_fit, field)

    # Coordinate conversions for later
    params.coordinate_conversions()

    # Once the ray/beam-tracing is complete, save the data from params
    # as xarray datasets
    inputs_ds = dict_to_dataset(*inputs_to_dicts(params, field))
    solver_output_ds = dict_to_dataset(*solver_output_to_dicts(params))

    # Then do basic analysis (i.e. no DBS) and also DBS analysis, if asked
    # for, and convert both to xarray datasets
    analysis_ds = None
    dbs_analysis_ds = None
    if params.analysis_flag:
        analysis_ds = dict_to_dataset(
            *basic_analysis(
                inputs=inputs_ds,
                solver_output=solver_output_ds,
                hamiltonian=hamiltonian,
                hamiltonian_other=hamiltonian_other,
                field=field,
                density_fit=density_fit,
                temperature_fit=temperature_fit,
            )
        )

    if params.dbs_analysis_flag:
        dbs_analysis_ds = dict_to_dataset(
            *dbs_analysis(
                inputs=inputs_ds,
                solver_output=solver_output_ds,
                analysis=analysis_ds,
                hamiltonian=hamiltonian,
                hamiltonian_other=hamiltonian_other,
                field=field,
                density_fit=density_fit,
                temperature_fit=temperature_fit,
            )
        )

    dt = to_output_tree(inputs_ds, solver_output_ds, analysis_ds, dbs_analysis_ds)
    dt.attrs = {
        "title": output_filename_suffix,
        "software_name": "scotty-beam-tracing",
        "software_version": __version__,
        "date_created": str(datetime.datetime.now()),
        # "id": str(run_id),
    }
    if write_output:
        write_output_tree(
            dt, params.output_path / f"scotty_output{output_filename_suffix}.h5"
        )
    clear_derivative_cache()

    if return_dt_field:
        return dt, field
    else:
        return dt
