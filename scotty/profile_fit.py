# Copyright 2023 - 2023, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

from __future__ import annotations
import logging
import os
import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.optimize import bisect
from scotty.typing import PathLike, ArrayLike
from typing import Callable, Optional, List, Dict, Tuple, Union, Sequence
from warnings import warn

log = logging.getLogger(__name__)

ProfileFitLike = Callable[[ArrayLike], ArrayLike]
"""A callable that can parameterise density/temperature in 1D"""


class ProfileFit:
    """Base class for parameterisation of density/temperature profiles.

    Subclasses should implement ``_fit_impl`` which takes a 1D array
    of the poloidal flux and returns the density or temperature at those points. This
    base class will handle setting the profile to zero beyond its zero
    point, and clipping it at zero: a negative density or temperature
    has no meaning, and a negative density makes the plasma frequency
    NaN. A warning is logged the first time a profile is clipped.

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        The zero point: the profile is zero beyond this normalised poloidal
        flux. The plasma itself starts at ``poloidal_flux_enter``
        of `scotty.beam_me_up.beam_me_up`, by default where the density
        starts
    """

    def __init__(self, poloidal_flux_zero_profile: float):
        self.poloidal_flux_zero_profile = poloidal_flux_zero_profile
        self._warned_negative = False

    def __call__(self, poloidal_flux: ArrayLike) -> ArrayLike:
        """Returns the profile at ``poloidal_flux`` points: zero beyond the
        zero point, and clipped at zero."""

        poloidal_flux = np.asarray(poloidal_flux, dtype=float)
        profile = np.asarray(self._fit_impl(poloidal_flux), dtype=float)
        # Zero beyond the zero point
        is_inside = poloidal_flux <= self.poloidal_flux_zero_profile
        profile = is_inside * profile
        is_negative = profile < 0
        if np.any(is_negative):
            if not getattr(self, "_warned_negative", False):
                log.warning(
                    f"{self!r} is negative at poloidal flux "
                    f"{np.asarray(poloidal_flux)[is_negative].min():.6g} "
                    f"(value {profile[is_negative].min():.3g}); clipping it at zero. "
                    "Warned only once for this profile"
                )
                self._warned_negative = True
            profile = np.where(is_negative, 0.0, profile)
        return profile

    def _fit_impl(self, poloidal_flux: ArrayLike) -> ArrayLike:
        raise NotImplementedError


class LinearFit(ProfileFit):
    r"""Linear fit

    .. math::

        n_e(\psi) = n_{e0} \left(1 - \frac{\psi}{\psi_0}\right)

    so that the profile is zero at :math:`\psi_0`. Currently implemented as
    a test profile for temperature.

    For the sake of convenience, the variable ne_0 is named for electron
    density but the class works for electron temperature as well.

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        Poloidal flux where profile goes to zero (:math:`\psi_0` above)
    ne_0 : float
        Profile value at magnetic axis (:math:`n_{e0}` above)
    psi_0 : float, optional
        If passed, this must be the same as ``poloidal_flux_zero_profile``

        .. deprecated:: 2.4.0
           ``psi_0`` can be safely dropped
    """

    def __init__(
        self,
        poloidal_flux_zero_profile: float,
        ne_0: float,  # Core temperature/density
        psi_0: Optional[float] = None,
    ):
        super().__init__(poloidal_flux_zero_profile)
        self.ne_0 = ne_0

        if psi_0 is not None:
            warn(
                "'psi_0' argument to `LinearFit` is deprecated and can be removed",
                DeprecationWarning,
            )
            if psi_0 != poloidal_flux_zero_profile:
                raise ValueError(
                    f"LinearFit: 'psi_0' ({psi_0}) doesn't agree with "
                    f"'poloidal_flux_zero_(density or temperature)' ({poloidal_flux_zero_profile})"
                )

    def _fit_impl(self, poloidal_flux: ArrayLike) -> ArrayLike:
        poloidal_flux = np.asarray(poloidal_flux, dtype=float)
        return self.ne_0 - (
            (self.ne_0 / self.poloidal_flux_zero_profile) * poloidal_flux
        )

    def __repr__(self):
        return f"LinearFit({self.poloidal_flux_zero_profile}, core_val={self.ne_0})"


class QuadraticFit(ProfileFit):
    r"""Quadratic fit

    Given the density on the magnetic axis, :math:`n_{e0}`, and the
    poloidal flux where the density goes to zero, :math:`\psi_0`, the
    density is given by:

    .. math::

        n_e(\psi) = n_{e0} \left[1 - \left(\frac{\psi}{\psi_0}\right)^2\right]

    so that the profile is zero at :math:`\psi_0`.

    .. versionchanged:: 4.0.0
       Before 4.0.0 (and in v3) the profile was
       :math:`n_{e0} (1 - \psi^2/\psi_0)`, which is zero at :math:`\sqrt{\psi_0}`
       and negative between :math:`\sqrt{\psi_0}` and :math:`\psi_0`. Results with
       :math:`\psi_0 \ne 1` change.

    For the sake of convenience, the variable ne_0 is named for electron
    density but the class works for electron temperature as well.

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        Poloidal flux where profile goes to zero (:math:`\psi_0` above)
    ne_0 : float
        Profile value at magnetic axis (e.g. for density, :math:`n_{e0} \equiv n_e(\psi = 0)`)
    psi_0 : float, optional
        If passed, this must be the same as ``poloidal_flux_zero_profile``

        .. deprecated:: 2.4.0
           ``psi_0`` can be safely dropped
    """

    def __init__(
        self,
        poloidal_flux_zero_profile: float,
        ne_0: float,
        psi_0: Optional[float] = None,
    ):
        super().__init__(poloidal_flux_zero_profile)
        self.ne_0 = ne_0

        if psi_0 is not None:
            warn(
                "'psi_0' argument to `QuadraticFit` is deprecated and can be removed",
                DeprecationWarning,
            )
            if psi_0 != poloidal_flux_zero_profile:
                raise ValueError(
                    f"QuadraticFit: 'psi_0' ({psi_0}) doesn't agree with "
                    f"'poloidal_flux_zero_profile' ({poloidal_flux_zero_profile})"
                )

    def _fit_impl(self, poloidal_flux: ArrayLike) -> ArrayLike:
        poloidal_flux = np.asarray(poloidal_flux, dtype=float)
        return self.ne_0 * (1 - (poloidal_flux / self.poloidal_flux_zero_profile) ** 2)

    def __repr__(self):
        return f"QuadraticFit({self.poloidal_flux_zero_profile}, core_val={self.ne_0})"


class TanhFit(ProfileFit):
    r"""Fit using :math:`\tanh`:

    .. math::

        n_e(\psi) = n_{e0} \tanh\left(n_{e1} (\psi - \psi_0)\right)

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        Poloidal flux where profile goes to zero (:math:`\psi_0` above)
    ne_0 : float
        Asymptotic magnitude of the profile (:math:`n_{e0} \ge |n_e(\psi = 0)|`)
    ne_1 : float
        Second fitting parameter. It must be negative for the profile to be
        positive inside :math:`\psi_0` (with a positive ``ne_0``)
    psi_0 : float, optional
        If passed, this must be the same as ``poloidal_flux_zero_profile``

        .. deprecated:: 2.4.0
           ``psi_0`` can be safely dropped

    """

    def __init__(
        self,
        poloidal_flux_zero_profile: float,
        ne_0: float,
        ne_1: float,
        psi_0: Optional[float] = None,
    ):
        super().__init__(poloidal_flux_zero_profile)
        self.ne_0 = ne_0
        self.ne_1 = ne_1

        if psi_0 is not None:
            warn(
                "'psi_0' argument to `TanhFit` is deprecated and can be removed",
                DeprecationWarning,
            )
            if psi_0 != poloidal_flux_zero_profile:
                raise ValueError(
                    f"TanhFit: 'psi_0' ({psi_0}) doesn't agree with "
                    f"'poloidal_flux_zero_profile' ({poloidal_flux_zero_profile})"
                )

    def _fit_impl(self, poloidal_flux: ArrayLike) -> ArrayLike:
        poloidal_flux = np.asarray(poloidal_flux, dtype=float)
        return self.ne_0 * np.tanh(
            self.ne_1 * (poloidal_flux - self.poloidal_flux_zero_profile)
        )

    def __repr__(self):
        return f"TanhFit({self.poloidal_flux_zero_profile}, ne_0={self.ne_0}, ne_1={self.ne_1})"


class PolynomialFit(ProfileFit):
    r"""Fit using a :math:`m`-th order polynomial:

    .. math::

        n_e(\psi) = \sum_{i=0}^{m} a_i \psi^{m-i}

    where :math:`m+1` is the number of coefficients, given from the
    highest degree (:math:`a_0`) to the constant term (:math:`a_m`), as
    in `numpy.polyval`

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        Poloidal flux beyond which the profile is zero. The polynomial does
        not have to be zero there: if it is not, the profile jumps to zero
    *coefficients : float
        The polynomial coefficients, as separate arguments, from the highest
        degree to the constant term
    """

    def __init__(self, poloidal_flux_zero_profile: float, *coefficients):
        super().__init__(poloidal_flux_zero_profile)
        self.coefficients = coefficients

    def _fit_impl(self, poloidal_flux: ArrayLike) -> ArrayLike:
        poloidal_flux = np.asarray(poloidal_flux, dtype=float)
        return np.polyval(self.coefficients, poloidal_flux)

    def __repr__(self):
        return f"PolynomialFit({self.poloidal_flux_zero_profile}, {', '.join(str(c) for c in self.coefficients)})"


class StefanikovaFit(ProfileFit):
    r"""Fit according to Stefanikova et al (2016) [1]_

    .. math::

        F_\mathrm{ped}(r, b) &= \frac{b_\mathrm{height} - b_\mathrm{SOL}}{2}
            \left[
                \mathrm{mtanh}\left(
                    \frac{b_\mathrm{pos} - r}{2 b_\mathrm{width}}, b_\mathrm{slope}
                \right) + 1
            \right] + b_\mathrm{SOL} \\
        \mathrm{mtanh}(x, b_\mathrm{slope}) &=
            \frac{(1+b_\mathrm{slope}x)e^x - e^{-x}}{e^x+e^{-x}} \\
        F_\mathrm{full}(r, a, b) &= F_\mathrm{ped}(r, b)
            + \left[ a_\mathrm{height} - F_\mathrm{ped}(r, b) \right]
            \cdot \exp\left(-(\frac{r}{a_\mathrm{width}})^{a_\mathrm{exp}}\right)

    In Scotty the variable :math:`r` is the poloidal flux :math:`\psi`, not
    a radius as in the paper.

    .. versionchanged:: 4.0.0
       Before 4.0.0 (and in v3) the code computed
       :math:`\exp(-\psi/a_\mathrm{width})^{a_\mathrm{exp}} = \exp(-a_\mathrm{exp}\psi/a_\mathrm{width})`
       instead of the formula above. Results with this profile change.

    Adapted from code by Simon Freethy

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        Poloidal flux beyond which the profile is zero
    a_height : float
        Profile value on the magnetic axis, :math:`F_\mathrm{full}(0)`
    a_width : float
        Width, in :math:`\psi`, of the core term
    a_exp : float
        Exponent of the core term
    b_height : float
        Height of the pedestal
    b_SOL : float
        Value outside the pedestal, in the scrape-off layer
    b_width : float
        Half the width, in :math:`\psi`, of the pedestal
    b_slope : float
        Slope of the top of the pedestal
    b_pos : float
        Position of the pedestal, in :math:`\psi`

    .. rubric:: Footnotes

    .. [1] https://doi.org/10.1063/1.4961554
    """

    def __init__(
        self,
        poloidal_flux_zero_profile: float,
        a_height: float,
        a_width: float,
        a_exp: float,
        b_height: float,
        b_SOL: float,
        b_width: float,
        b_slope: float,
        b_pos: float,
    ):
        super().__init__(poloidal_flux_zero_profile)
        self.a_height = a_height
        self.a_width = a_width
        self.a_exp = a_exp
        self.b_height = b_height
        self.b_SOL = b_SOL
        self.b_width = b_width
        self.b_slope = b_slope
        self.b_pos = b_pos

    def _mtanh(self, x):
        e_x = np.exp(x)
        e_mx = np.exp(-x)
        return ((1 + self.b_slope * x) * e_x - e_mx) / (e_x + e_mx)

    def _f_ped(self, r):
        mth = self._mtanh((self.b_pos - r) / (2 * self.b_width))
        return (self.b_height - self.b_SOL) / 2 * (mth + 1) + self.b_SOL

    def _fit_impl(self, poloidal_flux: ArrayLike) -> ArrayLike:
        poloidal_flux = np.asarray(poloidal_flux, dtype=float)
        fp = self._f_ped(poloidal_flux)
        return fp + (self.a_height - fp) * np.exp(
            -((poloidal_flux / self.a_width) ** self.a_exp)
        )

    def __repr__(self):
        return (
            f"StefanikovaFit({self.poloidal_flux_zero_profile}, "
            f"a_height={self.a_height}, "
            f"a_width={self.a_width}, "
            f"a_exp={self.a_exp}, "
            f"b_height={self.b_height}, "
            f"b_SOL={self.b_SOL}, "
            f"b_width={self.b_width}, "
            f"b_slope={self.b_slope}, "
            f"b_pos={self.b_pos})"
        )


class SmoothingSplineFit(ProfileFit):
    r"""1D smoothing spline using `scipy.interpolate.UnivariateSpline`

    Past the ends of its data the spline holds the end values (``ext=3``)
    rather than extrapolating, which could give negative densities. Between
    the end of the data, ``poloidal_flux_data_end``, and a larger zero point,
    the profile is that last value, with a kink where the data end (unless
    they end flat): Scotty starts the plasma there at the latest, and checks
    that the beam doesn't cross it inside the plasma. Only this class records
    where its data end; a spline of your own, passed as a function, isn't
    checked for this. Inside the start of its data the profile is the first
    value, again with a kink unless the data start flat.

    .. versionchanged:: 4.0.0
       ``smoothing`` defaults to 0, so that the spline goes through the
       data (it was SciPy's default, the number of points), and the
       spline no longer extrapolates past its data.

    Parameters
    ----------
    poloidal_flux_zero_profile : float
        Poloidal flux beyond which the profile is zero
    poloidal_flux : ArrayLike
        The normalised poloidal flux of the data points, increasing
    fitting_data : ArrayLike
        The density (in :math:`10^{19} \mathrm{m}^{-3}`) or temperature (in
        keV) at those points
    order : int, default 5
        Order of the spline, from 1 to 5
    smoothing : float, default 0
        Smoothing factor (``s`` of `scipy.interpolate.UnivariateSpline`); 0
        for none, so that the spline goes through every data point
    """

    def __init__(
        self,
        poloidal_flux_zero_profile: float,
        poloidal_flux: ArrayLike,
        fitting_data: ArrayLike,
        order: int = 5,
        smoothing: Optional[float] = 0.0,
    ):
        super().__init__(poloidal_flux_zero_profile)
        self.poloidal_flux_data_start = float(np.min(poloidal_flux))
        self.poloidal_flux_data_end = float(np.max(poloidal_flux))
        self.spline = UnivariateSpline(
            poloidal_flux,
            fitting_data,
            w=None,
            bbox=[None, None],
            k=order,
            s=smoothing,
            ext=3,
            check_finite=False,
        )

    @classmethod
    def from_dat_file(
        cls,
        poloidal_flux_zero_profile: float,
        filename: PathLike,
        order: int = 5,
        smoothing: Optional[float] = 0.0,
    ) -> SmoothingSplineFit:
        r"""Create a `SmoothingSplineFit` using parameters from text
        file.

        The file holds the electron density (in :math:`10^{19}
        \mathrm{m}^{-3}`) or temperature (in keV) as a function of
        :math:`\sqrt{\psi}`.

        The file holds numbers only: it can't have a text header. The
        first number (the number of points, on the first line) is skipped,
        so a first line with two numbers shifts the columns. The rest of
        the file is expected to be in two columns: the first should contain
        the radial coordinate (:math:`\sqrt{\psi}`), the second the electron
        density/temperature. The columns should be separated by whitespace.

        ``filename`` is used as given: a full path, or a path relative to
        the current folder.

        .. code-block:: text

            101
            0.00000000e+00 4.00000000e+00
            1.00000000e-02 3.99960000e+00
            2.00000000e-02 3.99840000e+00
            ...

        """

        poloidal_flux_array, fitting_array = read_dat_file(filename)

        return cls(
            poloidal_flux_zero_profile,
            poloidal_flux_array,
            fitting_array,
            order,
            smoothing,
        )

    def _fit_impl(self, poloidal_flux):
        return self.spline(poloidal_flux)


def read_dat_file(filename: PathLike) -> Tuple[np.ndarray, np.ndarray]:
    """The poloidal fluxes and the values in a profile file (its format:
    `SmoothingSplineFit.from_dat_file`)"""
    data = np.fromfile(filename, dtype=float, sep="   ")
    # The file holds sqrt(psi), which makes it easier to benchmark with Torbeam
    return data[1::2] ** 2, data[2::2]


def find_density_data_end(poloidal_flux: ArrayLike, density: ArrayLike) -> float:
    """The poloidal flux where measured density data end: the last point, or the
    first one outside the largest density where the density is at most 1e-3 of the
    largest (or zero, or negative). (Beyond that, a file is padded, or holds noise
    about zero, and the positive parts would look like plasma. So would those of
    a spline through a row of zeros, which oscillates.)"""
    poloidal_flux, density = np.asarray(poloidal_flux), np.asarray(density)
    peak = int(np.argmax(density))
    low = np.flatnonzero(density[peak:] <= 1e-3 * density[peak])
    return float(poloidal_flux[peak + low[0]] if len(low) else np.max(poloidal_flux))


##################################################


def find_kinks(fit: ProfileFit) -> List[float]:
    """The poloidal fluxes, in increasing order, where a profile has a kink (its
    gradient jumps) or a jump. These can be its zero point, where it is clipped at
    zero further in, and, for a `SmoothingSplineFit`, where its data start and
    end. A spline of order 1 has one at every knot"""
    zero_point = float(fit.poloidal_flux_zero_profile)
    grid = np.linspace(0.0, zero_point, 2001)
    largest = np.max(fit(grid))

    def above_zero(psi):
        return np.where(fit(psi) > 1e-10 * largest, 1, -1)

    places = {zero_point}
    for k in np.flatnonzero(np.diff(above_zero(grid))):
        clipped = bisect(above_zero, grid[k], grid[k + 1])
        if clipped < zero_point * (1 - 1e-4):
            places.add(clipped)
    knots = set()
    if isinstance(fit, SmoothingSplineFit):
        places |= {fit.poloidal_flux_data_start, fit.poloidal_flux_data_end}
        if fit.spline._eval_args[2] == 1:
            knots = set(map(float, fit.spline.get_knots()[1:-1]))

    def gradient_jumps(psi):
        """Whether the one-sided gradients at ``psi`` differ"""
        h = 1e-4 * psi
        value = fit(psi)
        outside, inside = (
            (-3 * value + 4 * fit(psi + step) - fit(psi + 2 * step)) / (2 * step)
            for step in (h, -h)
        )
        return abs(outside - inside) * psi > 1e-3 * largest

    return sorted(knots | {psi for psi in places if psi > 0 and gradient_jumps(psi)})


PROFILE_FIT_METHODS: Dict[str, Union[type, Callable]] = {
    "smoothing-spline": SmoothingSplineFit,
    "smoothing-spline-file": SmoothingSplineFit.from_dat_file,
    "stefanikova": StefanikovaFit,
    "poly3": PolynomialFit,
    "polynomial": PolynomialFit,
    "tanh": TanhFit,
    "quadratic": QuadraticFit,
    "linear": LinearFit,
}


def _is_path(value) -> bool:
    """True for a file path: a `str` or a `os.PathLike` such as `pathlib.Path`"""
    return isinstance(value, (str, os.PathLike))


def _guess_profile_fit_method(
    parameters: Sequence, filename: Optional[PathLike]
) -> str:
    if filename is not None or (len(parameters) > 0 and _is_path(parameters[0])):
        log.info(f"Loading ne(psi) from input file")
        return "smoothing-spline-file"

    FIT_LENGTH_MAPPINGS = {
        8: ("Stefanikova", "stefanikova"),
        4: ("order_3_polynomial", "polynomial"),
        3: ("constant*tanh", "tanh"),
        2: ("quadratic profile", "quadratic"),
    }

    try:
        name, fit_method = FIT_LENGTH_MAPPINGS[len(parameters)]
        log.info(f"Using {name} for ne(psi)e")
        return fit_method
    except KeyError:
        raise ValueError(
            "Couldn't match length of 'parameters' to known fit parameterisation. "
            "Try explicitly providing fit method"
        )


def profile_fit(
    method: Optional[str],
    poloidal_flux_zero_profile: float,
    parameters: Sequence,
    filename: Optional[PathLike] = None,
) -> ProfileFit:
    """Create a density/temperature profile parameterisation

    Parameters
    ----------
    method : str or None
        Name of the fit, one of `PROFILE_FIT_METHODS`. ``None`` is deprecated:
        the fit is then guessed from the parameters, with a
        `DeprecationWarning`
    poloidal_flux_zero_profile : float
        Poloidal flux label where density/temperature goes to zero
    parameters : sequence
        List of parameters passed to profile fit: the arguments of the fit
        class after ``poloidal_flux_zero_profile``. For
        ``"smoothing-spline-file"``, ``[path, order, smoothing]``, where the
        path is used as given (a full path, or a path relative to the
        current folder)
    filename : str or pathlib.Path, optional
        Used only when ``method`` is None: a file name means
        ``"smoothing-spline-file"``

    Returns
    -------
    ProfileFit
        The profile, a callable of the normalised poloidal flux
    """

    if method is None:
        method = _guess_profile_fit_method(parameters, filename)
        warn(
            "Creating a density fit without specifying a method is deprecated. "
            f"Guessing method '{method}' from parameters.\n"
            f"\tPass `density_fit_method='{method}'` to `beam_me_up` to suppress this warning",
            DeprecationWarning,
        )

    if method == "smoothing-spline-file" and (
        len(parameters) == 0 or not _is_path(parameters[0])
    ):
        got = repr(parameters[0]) if len(parameters) > 0 else "no parameters"
        raise TypeError(
            f"For '{method}', the first parameter must be the path of the file "
            f"(a str or pathlib.Path), but got {got}"
        )

    try:
        fit_method = PROFILE_FIT_METHODS[method]
    except KeyError:
        raise ValueError(
            f"Unknown density fitting method '{method}'. "
            f"Expected one of {PROFILE_FIT_METHODS.keys()}"
        )

    return fit_method(poloidal_flux_zero_profile, *parameters)


def make_fit(
    method: Optional[Union[str, ProfileFitLike]],
    poloidal_flux_zero_density: float,
    parameters: Optional[Sequence],
    quantity: str = "density",
) -> ProfileFitLike:
    """Profile fit for the electron density or temperature (``quantity``):
    ``method`` itself if it is a callable, else the fit it names, made with
    `profile_fit`. ``poloidal_flux_zero_density`` is the flux beyond which the
    profile is zero, for whichever quantity it is. `beam_me_up` gives
    ``"smoothing-spline-file"`` its parameters, ``[path, order, smoothing]``,
    from ``ne_data_path``, ``interp_order_ne`` and ``interp_smoothing_ne`` (or
    those of the temperature)"""

    log.debug(f"Making {quantity} fit profile")

    if callable(method):
        return method

    if not isinstance(method, (str, type(None))):
        raise TypeError(
            f"Unexpected method type. Expected callable, str, or None, but got '{type(method)}'"
        )

    if parameters is None:
        raise ValueError(
            f"Passing `{quantity}_fit_method` ({method}) as string or None requires a list or array of parameters"
        )

    return profile_fit(method, poloidal_flux_zero_density, parameters)
