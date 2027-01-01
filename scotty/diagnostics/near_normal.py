# Copyright 2023, Valerian Hall-Chen and Scotty contributors
# SPDX-License-Identifier: GPL-3.0

"""Can the backscattered power of beam tracing be trusted near normal incidence?

Close to normal incidence the wavenumber K at the cut-off is small, and beam
tracing leaves out part of the signal: eq. (180) of Hall-Chen, Parra and
Hillesheim, PPCF 64, 095002 (2022) counts only turbulence that meets the Bragg
condition at each point of the ray, while a real beam also scatters from
smaller wavenumbers, where a falling spectrum has more power. What sets the
error is not the angle alone but K W, W / R_ray and the curvature of the
wavefront (W is the beam's width and R_ray the ray's radius of curvature), so the
power of a beam well away from normal incidence can be off too. The warning is for
beams very near normal incidence, by K / K_0 at the cut-off (K_0 is the wavenumber in
vacuum). K / K_0 is the sine of the angle of incidence only for a beam that turns
back; one that crosses the plasma can have a small K too, where it is deepest. The
estimate for other beams is logged as information.
`describe_cutoff` gives the numbers that set the error, and `find_power_ratio`
estimates the error in the power from a slab. The estimate says how far to
trust the power. It is not a correction to a measured power, as it depends on
the turbulence spectrum, and on where that is cut off at low wavenumber.

The estimate is relative to eq. (180), which averages the turbulence spectrum
over k_perp,2. The integral of ``filterfun_all`` times ``delta_ne_sq`` in
Scotty's output takes the spectrum at k_perp,2 = 0 instead, as eq. (196) does,
so it is a different, larger power."""

from typing import NamedTuple, Optional, Tuple

import numpy as np

# The power law of the turbulence spectrum, in k_perp, and where it is cut off at
# low wavenumber, as a fraction of 2K at the cut-off
SPECTRUM_POWER = -13 / 3
SPECTRUM_CUT = 0.2

# Warn where K / K_0 at the cut-off is below this. In a slab, K / K_0 is the sine of
# the angle of incidence, so this is 2.9 degrees
K_OVER_K0_LIMIT = 0.05

# The estimate is given only inside these limits. They are those of the full-wave
# calculations it was compared with, except that larger K W is let through
MIN_WIDTH_OVER_RAY_RADIUS = 0.09
MAX_WIDTH_OVER_RAY_RADIUS = 0.38
MIN_K_TIMES_WIDTH = 1.0
MAX_WAVEFRONT_FACTOR = 4.0
# The beams compared had these at the cut-off. Outside them the estimate is given, and
# called an extrapolation
TESTED_K_OVER_K0 = (0.20, 0.39)
TESTED_K_TIMES_WIDTH = (1.0, 7.0)
# The beams tested in three dimensions were at least this much wider along B
# than across it
MIN_WIDTH_RATIO = 3.5


class CutoffBeam(NamedTuple):
    """The beam at its cut-off, as `find_power_ratio` needs it"""

    K_over_K0: float
    """K over the wavenumber in vacuum: 0 at normal incidence, and the sine of the
    angle of incidence in a slab"""
    K_times_width: float
    """K W"""
    width_over_ray_radius: float
    """W over the radius of curvature of the ray"""
    wavefront_factor: float
    """1 for a flat wavefront; grows as the wavefront curves"""
    width_ratio: float
    """The width along B over W"""

    @property
    def gets_an_estimate(self) -> bool:
        """Whether the estimate is given (`find_power_ratio`)"""
        return (
            MIN_WIDTH_OVER_RAY_RADIUS
            <= self.width_over_ray_radius
            <= MAX_WIDTH_OVER_RAY_RADIUS
            and self.K_times_width >= MIN_K_TIMES_WIDTH
            and self.wavefront_factor <= MAX_WAVEFRONT_FACTOR
        )

    @property
    def is_extrapolated(self) -> bool:
        """Whether K / K_0 or K W is outside the full-wave comparison"""
        return not (
            TESTED_K_OVER_K0[0] <= self.K_over_K0 <= TESTED_K_OVER_K0[1]
            and TESTED_K_TIMES_WIDTH[0] <= self.K_times_width <= TESTED_K_TIMES_WIDTH[1]
        )


def describe_cutoff(
    K: float,
    K_vacuum: float,
    ray_curvature: float,
    M_xx: complex,
    M_xy: complex,
    M_yy: complex,
) -> CutoffBeam:
    """The beam at its cut-off. The turbulence hardly varies along B (x), so the
    beam counts as summed along it: its width W (the 1/e half-width of the field)
    and wavefront factor are those of M_yy - M_xy^2 / M_xx"""
    M_S = M_yy - M_xy**2 / M_xx
    width = np.sqrt(2 / np.imag(M_S))
    return CutoffBeam(
        K_over_K0=float(K / K_vacuum),
        K_times_width=float(K * width),
        width_over_ray_radius=float(width * ray_curvature),
        wavefront_factor=float(np.hypot(1.0, width**2 * np.real(M_S) / 2)),
        width_ratio=float(np.sqrt(2 / np.imag(M_xx)) / width),
    )


def _powers_in_slab(
    K_times_width: float,
    width_over_ray_radius: float,
    wavefront_factor: float,
    t_edge: float,
) -> Tuple[float, float]:
    """The backscattered power in a slab whose permittivity falls linearly with
    depth: exact, and by eq. (180), each up to its own constant. Lengths are in
    units of 1/K at the cut-off. `t_edge` is K_x / K where the ray enters the
    slab, with x along the density gradient"""
    K_times_radius = K_times_width / width_over_ray_radius
    spread = 2 / (K_times_width * width_over_ray_radius)
    phase = spread * np.sqrt(max(wavefront_factor**2 - 1, 0))

    def spectrum(k):
        return np.where(
            k > 2 * SPECTRUM_CUT, np.maximum(k, 1e-9) ** SPECTRUM_POWER, 0.0
        )

    # The exact power, from the exact field in the slab. X and Y are half the
    # turbulence wavenumber along the density gradient, close together near zero, and
    # across it. Where the Bragg condition is met, X = K_x / K, so
    # both powers below count the same stretch of the ray
    u = np.linspace(-np.arcsinh(t_edge), np.arcsinh(t_edge), 1601)
    X, dX = np.sinh(u), np.cosh(u) * (u[1] - u[0])
    Y = 1 + np.linspace(-6, 6, 161) * width_over_ray_radius / 2**1.5
    Y = Y[:, np.newaxis]
    response = np.exp(-4 * ((Y - 1) / width_over_ray_radius) ** 2) / np.sqrt(
        (X * spread) ** 2 + (X**2 - Y**2 + phase * X) ** 2
    )
    exact = np.sum(response * spectrum(2 * np.hypot(X, Y)) * dX)
    exact *= Y[1, 0] - Y[0, 0]

    # Eq. (180) along the ray, where t = K_x / K, with the spread of wavenumbers
    # across the ray
    t, dt = X, dX
    c = t + phase + 1j * spread
    det = t * c - 1
    psi = -(c + 2 * t + t**3) / (1 + t**2) / det / K_times_radius
    weight = np.sqrt(2 / psi.imag) / np.abs(det) ** 2 * np.sqrt(1 + t**2) * dt
    k_spread = np.sqrt(1 / np.imag(-1 / psi))
    q = np.linspace(-9, 9, 241)[:, np.newaxis]
    gaussian = np.exp(-(q**2) / 2)
    k = np.hypot(2 * np.sqrt(1 + t**2), k_spread * q)
    mean_spectrum = np.sum(gaussian * spectrum(k), axis=0) / np.sum(gaussian)
    return float(exact), float(np.sum(mean_spectrum * weight))


def find_power_ratio(beam: CutoffBeam) -> Optional[float]:
    """The estimated full-wave backscattered power over that of eq. (180), for a
    turbulence spectrum k_perp^(-13/3) cut off below 0.2 x 2K; None where W / R_ray,
    K W or the wavefront factor is outside the limits above. Inside them it is also
    given for beams unlike those it was tested on (`is_extrapolated`, O-mode, a
    mismatch)"""
    if not beam.gets_an_estimate:
        return None
    return _slab_power_ratio(beam)


def _slab_power_ratio(beam: CutoffBeam) -> float:
    """`find_power_ratio` without the check of the range"""
    sine = min(beam.K_over_K0, 1.0)
    exact, eq180 = _powers_in_slab(
        beam.K_times_width,
        beam.width_over_ray_radius,
        max(beam.wavefront_factor, 1.0),
        # K_x^2 = K_0^2 - K^2 at the slab's edge
        t_edge=max(np.sqrt(1 - sine**2) / sine, 0.1),
    )
    return (exact / (beam.width_over_ray_radius * np.sqrt(np.pi) / 2)) / (
        eq180 / beam.K_times_width
    )


def near_normal_incidence_message(
    beam: CutoffBeam, ratio: Optional[float]
) -> Tuple[bool, str]:
    """Whether to warn, and the text for the log"""
    numbers = (
        f"K / K_0 = {beam.K_over_K0:.4f} at the cut-off, where K is smallest (for a beam "
        "that turns back, 0 is normal incidence; K_0 is the wavenumber in vacuum), "
        f"with K W = {beam.K_times_width:.3g}, "
        f"W / R_ray = {beam.width_over_ray_radius:.2f} and a wavefront factor of "
        f"{beam.wavefront_factor:.2f} (W is the beam's width, R_ray the ray's radius of "
        "curvature; the factor is 1 for a flat wavefront)"
    )
    warn = beam.K_over_K0 < K_OVER_K0_LIMIT
    if ratio is None:
        estimate = (
            "No estimate of the error in the backscattered power is given: it is "
            f"given only for W / R_ray of {MIN_WIDTH_OVER_RAY_RADIUS} to "
            f"{MAX_WIDTH_OVER_RAY_RADIUS}, K W of "
            f"{MIN_K_TIMES_WIDTH:g} or more and wavefront factors up to "
            f"{MAX_WAVEFRONT_FACTOR:g}"
        )
    else:
        estimate = (
            f"In a slab, a full-wave calculation would give about {ratio:.2f} times the "
            "backscattered power of beam tracing's eq. (180) (Hall-Chen 2022), for a "
            "turbulence spectrum k_perp^(-13/3) with nothing below "
            f"{2 * SPECTRUM_CUT:g} K. Eq. (180) averages the spectrum over "
            "k_perp,2; the integral of `filterfun_all` times `delta_ne_sq_-13_3` doesn't, "
            "and is larger. "
        )
        if beam.width_ratio < MIN_WIDTH_RATIO:
            estimate += (
                "This beam isn't much wider along B than across it. For beams a "
                "third to three times as wide along B, the slab in three dimensions "
                "gave up to 31 % more than this estimate. "
            )
        estimate += (
            "The estimate was good to about 10 % where it was compared with full waves: "
            "K / K_0 of {:.2f} to {:.2f} and K W of {:g} to {:g}, in X-mode, mostly in two "
            "dimensions, with no mismatch. "
        ).format(*TESTED_K_OVER_K0, *TESTED_K_TIMES_WIDTH)
        if beam.is_extrapolated:
            estimate += "This beam is outside that range, so it is an extrapolation. "
        estimate += "Don't use it to correct a measured power"
    if warn:
        numbers = (
            "The backscattered power may be wrong: K is very small at the cut-off. If "
            "the beam turns back there, it is near normal incidence, where beam "
            f"tracing leaves out part of the signal. {numbers}"
        )
    return warn, f"{numbers}. {estimate}"
