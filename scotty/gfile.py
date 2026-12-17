# -*- coding: utf-8 -*-
# Copyright 2026, Valerian Hall-Chen and the Scotty contributors
# SPDX-License-Identifier: GPL-3.0

r"""Read a G-EQDSK file (a gfile) and write the magnetic input of a run from
it: a TORBEAM topfile (``find_B_method="torbeam"``) or its OMFIT JSON form
(``find_B_method="omfit"``). It can also remap a density file from
:math:`\rho_{tor}` onto :math:`\sqrt{\psi_N}`, the label Scotty reads it on.

From the command line::

    scotty-gfile g123456.01000 topfile
    scotty-gfile g123456.01000 topfile --resample 129 129
    scotty-gfile g123456.01000 field.json --format json \
        --ne-from-rhotor ne_rhotor.dat ne.dat

What is written, on the gfile's own :math:`(R, Z)` grid, or with
``--resample`` on a uniform grid over the same box:

- the normalised poloidal flux :math:`\psi_N = (\psi - \psi_{axis}) /
  (\psi_{bdry} - \psi_{axis})`, so :math:`\psi_N = 1` on the boundary.
  Scotty doesn't read the topfile header, so the flux must be normalised;
- :math:`B_R = -(s/R) \partial\psi/\partial Z` and :math:`B_Z = (s/R)
  \partial\psi/\partial R`, with :math:`\psi` the gfile's flux (per radian)
  differentiated through one bicubic spline. :math:`s = +1` is the formula
  of `scotty.geometry.EFITField`. By default (``bpol_sign="ampere"``),
  :math:`s` is chosen so that the poloidal field circulates around the
  plasma current as Ampère's law says, in right-handed :math:`(R, \phi, Z)`
  with the gfile's current and toroidal field signs taken along
  :math:`\phi` (as in EFIT's own files). Then :math:`B_Z` on the outboard
  midplane has the sign of :math:`-I_p`. ``bpol_sign="efitfield"`` takes
  :math:`s = +1` whatever the current: the poloidal-field formula of
  `scotty.geometry.EFITField` (see beam-tracing/Scotty#209). Its
  :math:`B_T` outside the plasma still differs, since here it is
  :math:`F(1)/R`;
- :math:`B_T = F(\psi_N)/R`, with :math:`F` the gfile's ``fpol`` (a cubic
  spline on its uniform :math:`\psi_N` grid) inside the plasma, and
  :math:`F(1)` everywhere else, including private-flux and coil regions
  where :math:`\psi_N < 1`. Inside the plasma means inside the gfile's
  boundary (``rbbbs``, ``zbbbs``), or, in a file with no boundary, inside
  the closed contour :math:`\psi_N = 0.999` around the magnetic axis (see
  `plasma_mask`).

TORBEAM builds limit the size of the grid they read: ``--resample`` writes
on a smaller grid.
:math:`\psi`, :math:`B_R` and :math:`B_Z` on the new grid come from the
same bicubic spline of the gfile's flux, so the field stays consistent with
:math:`\psi_N`. The topfile holds :math:`\psi_N`, which rises from 0 on the
axis; Scotty reads it as it is, but whether a given TORBEAM build accepts a
flux that rises outward hasn't been checked.

The reader needs only numpy and scipy. It finds the numbers with a regular
expression, so it doesn't depend on fixed 16-character fields or on what
follows the limiter. It takes the grid size from the last two words of the
first line, as EFIT writes it.

The flux is assumed to be in Wb/rad with :math:`(R, \phi, Z)`
right-handed, as in COCOS 1, 3, 5 and 7; a gfile with the flux in Wb
(COCOS 11 to 18) would give :math:`B_R` and :math:`B_Z` :math:`2\pi` times
too large.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import contourpy
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

from scotty.torbeam import Torbeam
from scotty.typing import ArrayLike, FloatArray, PathLike

# A float, with its exponent after E or D, or (as Fortran writes exponents
# of three digits) a sign and three digits straight after the mantissa.
# Fixed-point fields written with no space between them ("1.0-1234.5")
# would be misread, but gfiles are written in E format.
_FLOAT = re.compile(r"([-+]?\d*\.\d+)(?:[eEdD]([-+]?\d+)|([-+]\d{3}))?")

# With no boundary in the gfile, the plasma is inside the first closed
# contour of psi_N around the axis at these levels
_NO_BOUNDARY_LEVELS = (0.999, 0.995, 0.99, 0.98, 0.95, 0.9)

_HEADER_KEYS = (
    "rdim",
    "zdim",
    "rcentr",
    "rleft",
    "zmid",
    "rmaxis",
    "zmaxis",
    "simag",
    "sibry",
    "bcentr",
    "current",
    "simag2",
    "_x1",
    "rmaxis2",
    "_x2",
    "zmaxis2",
    "_x3",
    "sibry2",
    "_x4",
    "_x5",
)


def _floats(lines: Sequence[str]) -> List[float]:
    """Every floating-point number in ``lines``, Fortran ``D`` exponents and
    three-digit exponents with no letter (``1.0-100``) included"""
    return [
        float(f"{mantissa}e{exp_letter or exp_bare or 0}")
        for line in lines
        for mantissa, exp_letter, exp_bare in _FLOAT.findall(line)
    ]


def read_gfile(path: PathLike) -> Dict[str, Any]:
    r"""Read a G-EQDSK file

    Parameters
    ----------
    path : str or pathlib.Path
        The gfile

    Returns
    -------
    dict
        The gfile's quantities under their EQDSK names: the scalars
        (``rdim``, ``zdim``, ``rcentr``, ``rleft``, ``zmid``, ``rmaxis``,
        ``zmaxis``, ``simag``, ``sibry``, ``bcentr``, ``current``), the
        profiles on the uniform :math:`\psi_N` grid (``fpol``, ``pres``,
        ``ffprim``, ``pprime``, ``qpsi``), ``psirz`` indexed ``[iZ, iR]``,
        and, if the file has them, the boundary (``rbbbs``, ``zbbbs``) and
        limiter (``rlim``, ``zlim``). Also ``nw`` and ``nh`` (the grid
        size), ``R`` and ``Z`` (the grid), ``header`` (the first line) and
        ``path``.
    """
    lines = pathlib.Path(path).read_text(errors="replace").splitlines()
    head = lines[0]
    nw, nh = (int(v) for v in head.split()[-2:])

    # The numbers up to the end of qpsi: 20 scalars, 5 profiles of nw and
    # psirz, five to a line, each block starting on a new line
    def n_block_lines(n: int) -> int:
        return (n + 4) // 5

    n_lines = 4 + 4 * n_block_lines(nw) + n_block_lines(nw * nh) + n_block_lines(nw)
    values = _floats(lines[1 : 1 + n_lines])
    n_expected = 20 + 5 * nw + nw * nh
    if len(values) != n_expected:
        raise ValueError(
            f"{path}: read {len(values)} numbers up to the end of qpsi, "
            f"expected {n_expected}"
        )

    g: Dict[str, Any] = dict(path=str(path), header=head.rstrip(), nw=nw, nh=nh)
    g.update(zip(_HEADER_KEYS, values[:20]))
    start = 20
    for key in ("fpol", "pres", "ffprim", "pprime"):
        g[key] = np.array(values[start : start + nw])
        start += nw
    g["psirz"] = np.array(values[start : start + nw * nh]).reshape(nh, nw)
    start += nw * nh
    g["qpsi"] = np.array(values[start : start + nw])

    # Boundary and limiter: optional, since some codes write neither
    rest = lines[1 + n_lines :]
    if rest and rest[0].split():
        n_bdry, n_lim = (int(v) for v in rest[0].split()[:2])
        tail = _floats(rest[1:])
        if len(tail) < 2 * (n_bdry + n_lim):
            raise ValueError(
                f"{path}: read {len(tail)} numbers for the boundary and "
                f"limiter, expected {2 * (n_bdry + n_lim)}"
            )
        g["rbbbs"] = np.array(tail[: 2 * n_bdry : 2])
        g["zbbbs"] = np.array(tail[1 : 2 * n_bdry : 2])
        g["rlim"] = np.array(tail[2 * n_bdry : 2 * n_bdry + 2 * n_lim : 2])
        g["zlim"] = np.array(tail[2 * n_bdry + 1 : 2 * n_bdry + 2 * n_lim : 2])

    g["R"] = g["rleft"] + np.linspace(0, g["rdim"], nw)
    g["Z"] = g["zmid"] - g["zdim"] / 2 + np.linspace(0, g["zdim"], nh)
    return g


def _in_polygon(
    px: FloatArray, py: FloatArray, x: FloatArray, y: FloatArray
) -> np.ndarray:
    """Whether the points ``(px, py)`` are inside the closed polygon
    ``(x, y)``, by ray casting"""
    inside = np.zeros(px.shape, bool)
    for xa, ya, xb, yb in zip(x, y, np.roll(x, 1), np.roll(y, 1)):
        if ya == yb:
            continue
        crosses = (ya > py) != (yb > py)
        x_cross = xa + (py - ya) * (xb - xa) / (yb - ya)
        inside ^= crosses & (px < x_cross)
    return inside


def plasma_mask(
    g: Dict[str, Any],
    psiN: FloatArray,
    R: Optional[FloatArray] = None,
    Z: Optional[FloatArray] = None,
) -> np.ndarray:
    """Whether each grid point is inside the plasma, indexed ``[iR, iZ]``

    Inside the gfile's boundary (``rbbbs``, ``zbbbs``), or, if it has none,
    inside the closed contour of ``psiN`` just below 1 (0.999, or lower if
    that one isn't closed) that encloses the magnetic axis (``rmaxis``,
    ``zmaxis``). Two things keep the private-flux region and coils out. The
    level is below 1, so the contour stays inside the separatrix, whose
    X-point has ``psiN`` close to 1. A contour at a level above the
    X-point's runs through it, and where the region beyond reaches the
    edge of the grid, as it does below a divertor, it ends there: it isn't
    closed and isn't taken.

    Parameters
    ----------
    g : dict
        From `read_gfile`
    psiN : (N_R, N_Z) FloatArray
        The normalised flux on the grid, used only when the gfile has no
        boundary
    R, Z : FloatArray, optional
        The grid; by default the gfile's

    Raises
    ------
    ValueError
        If the gfile has no boundary and no closed contour of ``psiN``
        between 0.9 and 0.999 encloses the axis
    """
    R = g["R"] if R is None else R
    Z = g["Z"] if Z is None else Z
    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    if "rbbbs" in g and len(g["rbbbs"]) > 2:
        return _in_polygon(RR, ZZ, g["rbbbs"], g["zbbbs"])
    r_axis, z_axis = np.array([g["rmaxis"]]), np.array([g["zmaxis"]])
    contours = contourpy.contour_generator(R, Z, psiN.T)
    for level in _NO_BOUNDARY_LEVELS:
        for line in contours.lines(level):
            closed = len(line) > 3 and np.allclose(line[0], line[-1])
            if closed and _in_polygon(r_axis, z_axis, line[:, 0], line[:, 1])[0]:
                return _in_polygon(RR, ZZ, line[:, 0], line[:, 1])
    raise ValueError(
        f"{g['path']}: the gfile has no boundary, and no closed contour of "
        f"psi_N at {_NO_BOUNDARY_LEVELS} encloses the axis "
        f"({g['rmaxis']:.4g}, {g['zmaxis']:.4g})"
    )


def resampled_grid(
    g: Dict[str, Any], nR: Optional[int] = None, nZ: Optional[int] = None
) -> Tuple[FloatArray, FloatArray]:
    """A uniform grid of ``nR`` by ``nZ`` points over the gfile's own box,
    end points included; ``None`` keeps the gfile's grid on that axis"""
    R = g["R"] if nR is None else np.linspace(g["R"][0], g["R"][-1], int(nR))
    Z = g["Z"] if nZ is None else np.linspace(g["Z"][0], g["Z"][-1], int(nZ))
    if len(R) < 4 or len(Z) < 4:
        raise ValueError(
            f"Resampled grid {len(R)} x {len(Z)}: a cubic spline needs at "
            "least 4 points on each axis"
        )
    return R, Z


def field_on_grid(
    g: Dict[str, Any],
    bpol_sign: str = "ampere",
    nR: Optional[int] = None,
    nZ: Optional[int] = None,
) -> Dict[str, Any]:
    r"""The normalised flux and the field of a gfile on a grid

    Parameters
    ----------
    g : dict
        From `read_gfile`
    bpol_sign : {"ampere", "efitfield"}
        The sign of the poloidal field (see the module's description):
        ``"ampere"`` as Ampère's law gives from the gfile's current, or
        ``"efitfield"``, :math:`s = +1`, the poloidal-field formula of
        `scotty.geometry.EFITField`
    nR, nZ : int, optional
        Resample onto a uniform grid of ``nR`` by ``nZ`` points over the
        gfile's box (at least 4 each). The flux and its derivatives come
        from the bicubic spline of ``psirz`` on the gfile's grid, and the
        plasma mask is taken on the new grid. By default, the gfile's grid

    Returns
    -------
    dict
        ``R``, ``Z`` (the grid) and ``psiN``, ``B_R``, ``B_T``, ``B_Z``,
        each indexed ``[iR, iZ]``, the field in T; and ``meta``, a dict of
        what was assumed (the sign ``s``, the current, the flux range, the
        grids)

    Raises
    ------
    ValueError
        If the flux's radial derivative outboard of the axis doesn't have
        the sign of :math:`\psi_{bdry} - \psi_{axis}`, so that the header
        and ``psirz`` disagree
    """
    if bpol_sign not in ("ampere", "efitfield"):
        raise ValueError(
            f"bpol_sign must be 'ampere' or 'efitfield', not {bpol_sign!r}"
        )
    if g["sibry"] == g["simag"]:
        raise ValueError(f"{g['path']}: psi_bdry = psi_axis, so psi_N is undefined")
    if bpol_sign == "ampere" and g["current"] == 0:
        raise ValueError(
            f"{g['path']}: the gfile's current is 0, so Ampère's law gives no "
            "sign for B_pol; use bpol_sign='efitfield' (s = +1)"
        )
    spline = RectBivariateSpline(g["R"], g["Z"], g["psirz"].T, kx=3, ky=3)
    R, Z = resampled_grid(g, nR, nZ)
    psi = spline(R, Z)
    dpsi_dR, dpsi_dZ = spline(R, Z, dx=1), spline(R, Z, dy=1)
    RR = R[:, None]
    psiN = (psi - g["simag"]) / (g["sibry"] - g["simag"])

    # Ampere's law: in right-handed (R, phi, Z), a current along +phi gives
    # B_Z < 0 just outboard of the axis. With s = +1, B_Z = dpsi/dR / R, and
    # outboard of the axis dpsi/dR has the sign of psi_bdry - psi_axis.
    # Check that against the derivative halfway from the axis to the boundary
    s_ampere = -np.sign(g["current"]) * np.sign(g["sibry"] - g["simag"])
    R_out = g["rbbbs"].max() if len(g.get("rbbbs", [])) > 2 else R[-1]
    dpsi_dR_out = float(spline(0.5 * (g["rmaxis"] + R_out), g["zmaxis"], dx=1)[0, 0])
    if np.sign(dpsi_dR_out) != np.sign(g["sibry"] - g["simag"]):
        raise ValueError(
            f"{g['path']}: dpsi/dR outboard of the axis ({dpsi_dR_out:.3g}) "
            "doesn't have the sign of psi_bdry - psi_axis "
            f"({g['sibry'] - g['simag']:.3g}); check the gfile"
        )
    s = s_ampere if bpol_sign == "ampere" else 1.0

    B_R = -s * dpsi_dZ / RR
    B_Z = s * dpsi_dR / RR
    # F(psi_N) only inside the plasma, and F(1) elsewhere: psi_N < 1 doesn't
    # by itself mean inside (private flux, coils)
    inside = plasma_mask(g, psiN, R, Z)
    psiN_profile = np.linspace(0, 1, g["nw"])
    F = np.where(
        inside & (psiN <= 1),
        CubicSpline(psiN_profile, g["fpol"])(np.clip(psiN, 0, 1)),
        g["fpol"][-1],
    )
    B_T = F / RR
    meta = dict(
        bpol_sign=bpol_sign,
        s=float(s),
        s_ampere=float(s_ampere),
        Ip=g["current"],
        bcentr=g["bcentr"],
        fpol_axis=float(g["fpol"][0]),
        psi_axis=g["simag"],
        psi_bdry=g["sibry"],
        psiN_min=float(psiN.min()),
        psiN_max=float(psiN.max()),
        n_outside_plasma_psiN_lt_1=int(np.sum(~inside & (psiN < 1))),
        grid=f"{len(R)} x {len(Z)}",
        gfile_grid=f"{g['nw']} x {g['nh']}",
        resampled=bool(nR is not None or nZ is not None),
    )
    return dict(R=R, Z=Z, psiN=psiN, B_R=B_R, B_T=B_T, B_Z=B_Z, meta=meta)


def write_topfile(field: Dict[str, Any], path: PathLike) -> None:
    r"""Write the output of `field_on_grid` as a TORBEAM topfile, with
    `scotty.torbeam.Torbeam.write`

    The flux written is :math:`\psi_N`, so the topfile's separatrix flux
    is 1. Scotty reads it with ``find_B_method="torbeam"``. The topfile
    has no room for what was assumed (the sign of :math:`B_{pol}`, the
    source gfile): `write_json` records it, and the command prints it.

    Parameters
    ----------
    field : dict
        From `field_on_grid`
    path : str or pathlib.Path
        The topfile to write
    """
    Torbeam(
        field["R"],
        field["Z"],
        field["B_R"],
        field["B_T"],
        field["B_Z"],
        field["psiN"],
    ).write(path)


def write_json(field: Dict[str, Any], g: Dict[str, Any], path: PathLike) -> None:
    """Write the output of `field_on_grid` as OMFIT-style JSON

    The file holds ``R``, ``Z``, and ``Br``, ``Bt``, ``Bz`` and
    ``pol_flux`` (:math:`\\psi_N`) flattened with :math:`R` fastest, as
    ``find_B_method="omfit"`` reads them. ``source`` and ``conventions``
    (the ``meta`` of `field_on_grid`) record where it came from.

    Parameters
    ----------
    field : dict
        From `field_on_grid`
    g : dict
        From `read_gfile`, for the gfile's name
    path : str or pathlib.Path
        The JSON file to write
    """

    def flatten(array: FloatArray) -> List[float]:
        return np.transpose(array).ravel().tolist()

    data = {
        "R": field["R"].tolist(),
        "Z": field["Z"].tolist(),
        "Br": flatten(field["B_R"]),
        "Bt": flatten(field["B_T"]),
        "Bz": flatten(field["B_Z"]),
        "pol_flux": flatten(field["psiN"]),
        "source": pathlib.Path(g["path"]).name,
        "made_by": "scotty.gfile",
        "conventions": field["meta"],
    }
    pathlib.Path(path).write_text(json.dumps(data))


def _rhotor2_spline(qpsi: FloatArray):
    """The antiderivative of a cubic spline of ``qpsi`` on its uniform grid,
    and its value at :math:`\\psi_N = 1`"""
    x = np.linspace(0.0, 1.0, len(qpsi))
    Q = CubicSpline(x, qpsi).antiderivative()
    return Q, float(Q(1.0))


def rhotor2_of_psiN(
    psiN: ArrayLike, qpsi: ArrayLike, method: str = "linear"
) -> FloatArray:
    r""":math:`\rho_{tor}^2` as a function of :math:`\psi_N`, by OMFIT's rule
    or from a cubic spline of ``qpsi``

    With ``method="linear"`` (the default), :math:`\rho_{tor}^2` is the
    running trapezoid integral of ``qpsi`` over
    its uniform :math:`\psi_N` grid from 0 to 1, normalised to 1 at
    :math:`\psi_N = 1` and linearly interpolated. Beyond :math:`\psi_N = 1`
    it carries on along the last segment, and below :math:`\psi_N = 0` it is
    0. This is the label of OMFIT's topfiles: on one gfile it gives the
    :math:`\rho_{tor}^2` of OMFIT's topfile to 5e-10 inside the last closed
    flux surface and 2e-9 outside it.

    It is OMFIT's label, not exactly the toroidal flux: on a coarse gfile
    the trapezoid rule overestimates the last cell, where q rises steeply.
    On four 65-point gfiles its :math:`\Phi(1)` is 0.7 to 1.4 % above the
    area integral of :math:`B_T`, so :math:`\rho_{tor}^2` is low by about
    as much inside the plasma (0.14 % on one 129-point gfile, 0.04 % on one
    513-point gfile). For a density file on a :math:`\rho_{tor}` from
    another code, this shifts the profile by that much.

    Its slope jumps at the nodes of ``qpsi`` (every 1/64 in :math:`\psi_N`
    on a 65-point gfile), by :math:`(q_{i+1} - q_{i-1}) / 2` over the
    trapezoid total, so a density given on :math:`\rho_{tor}` and remapped
    with it has a kink there wherever q changes. A beam responds to the
    second derivative of the density, so these kinks show up in its width
    and curvature. With ``method="spline"``, :math:`\rho_{tor}^2` is
    instead the integral of a cubic spline (not-a-knot) through ``qpsi``,
    normalised to 1 at :math:`\psi_N = 1`: inside the last closed flux
    surface its first three derivatives are continuous. Beyond
    :math:`\psi_N = 1` it carries on along its tangent there (so at
    :math:`\psi_N = 1` only its slope is continuous), and below
    :math:`\psi_N = 0` it is 0. At the nodes the two methods differ by the
    difference between the two quadratures, mostly through the
    normalisation, from the last cell, where ``qpsi`` rises steeply; the
    spline does not resolve that rise either.

    Parameters
    ----------
    psiN : ArrayLike
        Normalised poloidal flux
    qpsi : ArrayLike
        The safety factor on a uniform :math:`\psi_N` grid from 0 to 1, as in
        a gfile. Its sign doesn't matter.
    method : str
        ``"linear"`` (the default, OMFIT's rule) or ``"spline"``

    Returns
    -------
    FloatArray
        :math:`\rho_{tor}^2`, the shape of ``psiN``
    """
    qpsi = np.asarray(qpsi, float)
    psiN = np.asarray(psiN, float)
    if method == "spline":
        Q, Q1 = _rhotor2_spline(qpsi)
        slope = qpsi[-1] / Q1  # the spline passes through qpsi[-1]
        return np.where(
            psiN <= 1.0,
            Q(np.clip(psiN, 0.0, 1.0)) / Q1,
            1.0 + slope * (psiN - 1.0),
        )
    if method != "linear":
        raise ValueError(f"method must be 'linear' or 'spline', not {method!r}")
    x = np.linspace(0.0, 1.0, len(qpsi))
    cumulative = np.concatenate(
        [[0.0], np.cumsum(0.5 * (qpsi[1:] + qpsi[:-1]) * np.diff(x))]
    )
    rhotor2 = cumulative / cumulative[-1]
    slope = (rhotor2[-1] - rhotor2[-2]) / (x[-1] - x[-2])
    return np.where(
        psiN <= 1.0,
        np.interp(np.clip(psiN, 0.0, 1.0), x, rhotor2),
        1.0 + slope * (psiN - 1.0),
    )


def psiN_of_rhotor2(
    rhotor2: ArrayLike, qpsi: ArrayLike, method: str = "linear"
) -> FloatArray:
    r"""The inverse of `rhotor2_of_psiN`, for :math:`\rho_{tor}^2 \ge 0`

    With ``method="linear"`` it is exact, since both are piecewise linear.
    With ``method="spline"`` it is found, inside :math:`\psi_N \le 1`, by
    Newton's method within the cell of the ``qpsi`` grid that holds the
    answer, with bisection whenever Newton would leave the cell, until
    :math:`\rho_{tor}^2` is matched to 1e-15, Newton no longer moves
    :math:`\psi_N`, or the bracket has narrowed to 1e-15. The error in
    :math:`\psi_N` is then about 1e-15 divided by the slope of
    :math:`\rho_{tor}^2`, ``qpsi`` over its integral: about 1e-15 for a
    tokamak's q.

    Parameters
    ----------
    rhotor2 : ArrayLike
        :math:`\rho_{tor}^2`, 0 or above
    qpsi : ArrayLike
        As in `rhotor2_of_psiN`
    method : str
        As in `rhotor2_of_psiN`

    Returns
    -------
    FloatArray
        :math:`\psi_N`, the shape of ``rhotor2``

    Raises
    ------
    ValueError
        If ``qpsi`` (or, with ``method="spline"``, its spline) changes sign
        or is zero, so that :math:`\rho_{tor}^2` isn't monotonic in
        :math:`\psi_N`
    RuntimeError
        If the spline inverse has not converged after 100 steps (bisection
        alone would take at most 50; in tests it takes at most about 40)
    """
    qpsi = np.asarray(qpsi, float)
    x = np.linspace(0.0, 1.0, len(qpsi))
    rhotor2_nodes = rhotor2_of_psiN(x, qpsi)
    if np.any(np.diff(rhotor2_nodes) <= 0):
        raise ValueError(
            "qpsi changes sign or is zero: rho_tor^2 isn't monotonic in psi_N"
        )
    slope = (rhotor2_nodes[-1] - rhotor2_nodes[-2]) / (x[-1] - x[-2])
    rhotor2 = np.asarray(rhotor2, float)
    linear = np.where(
        rhotor2 <= 1.0,
        np.interp(rhotor2, rhotor2_nodes, x),
        1.0 + (rhotor2 - 1.0) / slope,
    )
    if method == "linear":
        return linear
    if method != "spline":
        raise ValueError(f"method must be 'linear' or 'spline', not {method!r}")

    q = CubicSpline(x, qpsi)
    if len(q.roots(extrapolate=False)) > 0:
        raise ValueError(
            "the spline of qpsi changes sign or is zero: rho_tor^2 isn't "
            "monotonic in psi_N"
        )
    Q, Q1 = _rhotor2_spline(qpsi)
    # rho_tor^2 is increasing, so each target lies in one cell of the qpsi
    # grid, between the spline label's values at its ends. Newton's method
    # inside that bracket, with a bisection step whenever Newton would leave
    # it, cannot cycle and converges in a few steps.
    target = np.atleast_1d(np.clip(rhotor2, 0.0, 1.0))
    spline_nodes = Q(x) / Q1
    cell = np.searchsorted(spline_nodes, target, side="right") - 1
    cell = np.clip(cell, 0, len(x) - 2)
    lo, hi = x[cell], x[cell + 1]
    psiN = lo + (hi - lo) * np.clip(
        (target - spline_nodes[cell])
        / (spline_nodes[cell + 1] - spline_nodes[cell]),
        0.0,
        1.0,
    )
    # Each point stops, keeping its psiN, once its residual is at rounding
    # level, Newton no longer moves it, or its bracket has closed (or the
    # target is NaN); only the others move on
    active = np.ones(target.shape, bool)
    for _ in range(100):
        residual = Q(psiN) / Q1 - target
        lo = np.where(active & (residual < 0), psiN, lo)
        hi = np.where(active & (residual > 0), psiN, hi)
        newton = psiN - residual / (q(psiN) / Q1)
        outside = (newton < lo) | (newton > hi)
        new = np.where(outside, 0.5 * (lo + hi), newton)
        active &= ~(
            np.isnan(residual)
            | (np.abs(residual) <= 1e-15)
            | (new == psiN)
            | (hi - lo <= 1e-15)
        )
        if not np.any(active):
            break
        psiN = np.where(active, new, psiN)
    else:
        raise RuntimeError("psiN_of_rhotor2: the spline inverse did not converge")
    psiN = psiN.reshape(np.shape(rhotor2))
    return np.where(
        rhotor2 <= 1.0, psiN, 1.0 + (rhotor2 - 1.0) * Q1 / qpsi[-1]
    )


def remap_ne_from_rhotor(
    ne_in: PathLike,
    ne_out: PathLike,
    g: Dict[str, Any],
    n_points: int = 1001,
    rhotor_method: str = "linear",
) -> Dict[str, Any]:
    r"""Remap a density file from :math:`\rho_{tor}` onto
    :math:`\sqrt{\psi_N}`, with the gfile's ``qpsi``

    Scotty reads the density file (``density_fit_method =
    "smoothing-spline-file"``) on :math:`\sqrt{\psi_N}`, the label of the
    field that `field_on_grid` gives. A file on :math:`\rho_{tor}`, such as
    OMFIT's, is remapped with `rhotor2_of_psiN`, by its ``method``
    ``rhotor_method``. The result is only as good as the gfile's ``qpsi``.
    With the default, ``"linear"``, the remapped density has a kink at every
    node of ``qpsi``; ``"spline"`` gives a smooth :math:`\rho_{tor}(\psi_N)`
    (see `rhotor2_of_psiN`).

    Both files have the number of points on the first line, then two
    columns: the label and the density. The output has ``n_points`` points,
    uniform in :math:`\sqrt{\psi_N}` from 0 out to the flux surface of the
    last :math:`\rho_{tor}` of ``ne_in``. The density is interpolated
    linearly in :math:`\rho_{tor}`, and held at its end value below the
    first :math:`\rho_{tor}` of ``ne_in``.

    The launch inputs ``poloidal_flux_enter`` and
    ``poloidal_flux_zero_density`` of a run with the new file are in
    :math:`\psi_N`, not :math:`\rho_{tor}^2`.

    Parameters
    ----------
    ne_in : str or pathlib.Path
        The density file on :math:`\rho_{tor}`
    ne_out : str or pathlib.Path
        Where to write the density file on :math:`\sqrt{\psi_N}`
    g : dict
        From `read_gfile`
    n_points : int
        The number of points in ``ne_out``
    rhotor_method : str
        ``"linear"`` (the default) or ``"spline"``: the ``method`` of
        `rhotor2_of_psiN`

    Returns
    -------
    dict
        The files, and the last :math:`\rho_{tor}` of ``ne_in``
        (``rhotor_max``) with its :math:`\psi_N` (``psiN_max``) and
        :math:`\sqrt{\psi_N}` (``sqrt_psiN_max``), and ``rhotor_method``
    """
    with open(ne_in) as f:
        first = f.readline().split()
    data = np.loadtxt(ne_in, skiprows=1, ndmin=2)
    if len(first) != 1 or not first[0].isdigit() or int(first[0]) != len(data):
        raise ValueError(
            f"{ne_in}: the first line must be the number of points "
            f"({len(data)} rows follow)"
        )
    rho, ne = data[:, 0], data[:, 1]
    if np.any(np.diff(rho) <= 0) or rho[0] < 0:
        raise ValueError(f"{ne_in}: rho_tor must start at 0 or above and increase")
    psiN_max = float(psiN_of_rhotor2(rho[-1] ** 2, g["qpsi"], rhotor_method))
    sqrt_psiN = np.linspace(0.0, np.sqrt(psiN_max), n_points)
    rhotor = np.sqrt(rhotor2_of_psiN(sqrt_psiN**2, g["qpsi"], rhotor_method))
    ne_new = np.interp(rhotor, rho, ne)
    with open(ne_out, "w", newline="\n") as f:
        f.write(f"{n_points}\n")
        for label, value in zip(sqrt_psiN, ne_new):
            f.write(f"{label:.8e} {value:.8e}\n")
    return dict(
        ne_in=str(ne_in),
        ne_out=str(ne_out),
        rhotor_max=float(rho[-1]),
        psiN_max=psiN_max,
        sqrt_psiN_max=float(np.sqrt(psiN_max)),
        rhotor_method=rhotor_method,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """The ``scotty-gfile`` command: convert a gfile, and print what was
    assumed as JSON"""
    parser = argparse.ArgumentParser(
        prog="scotty-gfile",
        description="Convert a G-EQDSK file into Scotty's magnetic input: a "
        "TORBEAM topfile or the OMFIT-style JSON",
    )
    parser.add_argument("gfile", help="the G-EQDSK file")
    parser.add_argument("out", help="the topfile or JSON file to write")
    parser.add_argument("--format", choices=["topfile", "json"], default="topfile")
    parser.add_argument(
        "--bpol-sign",
        choices=["ampere", "efitfield"],
        default="ampere",
        help="the sign of the poloidal field: from Ampère's law and the "
        "gfile's current (default), or as scotty.geometry.EFITField takes it",
    )
    parser.add_argument(
        "--resample",
        nargs=2,
        type=int,
        metavar=("NR", "NZ"),
        help="write on a uniform NR x NZ grid over the gfile's box (TORBEAM "
        "builds limit the grid size)",
    )
    parser.add_argument(
        "--ne-from-rhotor",
        nargs=2,
        metavar=("NE_IN", "NE_OUT"),
        help="also remap the density file NE_IN, on rho_tor, onto sqrt(psi_N) "
        "with the gfile's qpsi, into NE_OUT",
    )
    parser.add_argument(
        "--rhotor-method",
        choices=["linear", "spline"],
        default="linear",
        help="for --ne-from-rhotor: rho_tor(psi_N) from the trapezoid rule, "
        "linearly interpolated, as OMFIT does (default; kinks the density at "
        "every qpsi node), or from the integral of a cubic spline of qpsi "
        "(smooth)",
    )
    args = parser.parse_args(argv)

    g = read_gfile(args.gfile)
    nR, nZ = args.resample if args.resample else (None, None)
    field = field_on_grid(g, args.bpol_sign, nR, nZ)
    if args.format == "topfile":
        write_topfile(field, args.out)
    else:
        write_json(field, g, args.out)
    meta = dict(field["meta"])
    if args.ne_from_rhotor:
        meta["ne_remap"] = remap_ne_from_rhotor(
            *args.ne_from_rhotor, g, rhotor_method=args.rhotor_method
        )
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
