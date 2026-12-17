"""Tests of `scotty.gfile` on an analytic gfile with a non-square grid

psi = c ((R - R0)^2 + (Z / kappa)^2) on nw = 33 by nh = 49 points, rising outward
(c > 0), with I_p > 0 and F < 0, linear in psi_N. The bicubic spline reproduces a
quadratic psi exactly, so the expected field is known in closed form. Ampère's law
(I_p along +phi, psi rising outward, so s = -1) gives B_R = 2 c Z / (kappa^2 R) and
B_Z = -2 c (R - R0) / R; B_T = F(psi_N) / R inside the boundary and F(1) / R outside
it. The files are read back with Scotty's own reader, ``get_profile_data``, as
``find_B_method="torbeam"`` and ``"omfit"`` use it.

One test compares the flux label with a topfile that OMFIT wrote, in its JSON form, on
the nodes of a real gfile. No such data is in the repository: to run it, set the
environment variables ``SCOTTY_GFILE_TEST_GFILE`` to the gfile and
``SCOTTY_GFILE_TEST_OMFIT_TOPFILE`` to the topfile; otherwise it is skipped.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import RectBivariateSpline

from scotty.geometry import get_profile_data
from scotty import gfile
from scotty.gfile import (
    _floats,
    field_on_grid,
    main,
    psiN_of_rhotor2,
    read_gfile,
    remap_ne_from_rhotor,
    rhotor2_of_psiN,
    write_json,
    write_topfile,
)
from scotty.profile_fit import SmoothingSplineFit
from scotty.torbeam import Torbeam

R0, KAPPA, C, A_MINOR = 1.7, 1.6, 0.8, 0.5  # psi_bdry = C A_MINOR^2
NW, NH = 33, 49
F_AX, F_BD = -6.0, -5.0  # F linear in psi_N


def _block(values):
    values = list(np.ravel(values))
    return "".join(
        "".join(f"{v:16.9E}" for v in values[i : i + 5]) + "\n"
        for i in range(0, len(values), 5)
    )


def write_analytic_gfile(
    path,
    ip=1.0e6,
    c=C,
    bdry_scale=1.0,
    rmaxis=R0,
    sibry_sign=1.0,
    z0=0.0,
    boundary=True,
    island=False,
    xpoint=False,
    d_exponents=False,
):
    """Write the analytic gfile

    ``bdry_scale < 1`` puts the boundary polygon inside the psi_N = 1 contour
    (psi_N < 1 outside the plasma); ``c < 0`` makes psi fall outward; ``rmaxis``
    is written to the header as given; ``sibry_sign = -1`` makes the header
    inconsistent with psirz; ``z0`` moves the plasma (psi and the boundary) up by
    z0 in a box still centred on Z = 0. ``boundary=False`` writes "0 0" for the
    boundary and limiter counts, and ``island=True`` adds a Gaussian dip in psi
    near (1.15, -1.0), far outside the plasma and not connected to it, where
    psi_N < 1. ``xpoint=True`` adds a Gaussian coil well below the plasma, at
    (R0, -1.1), whose flux falls below the axis value (psi_N = -0.19 at its
    node), with an X-point between it and the plasma: psi_N is 1.000 at the
    saddle and 0.9995 at the grid node next to it (Z = -0.85), so psi_N < 1
    joins the plasma and the well. ``d_exponents=True`` writes the numbers with
    Fortran ``D`` exponents.
    """
    rleft, rdim, zdim = 1.0, 1.4, 2.4
    R = rleft + np.linspace(0, rdim, NW)
    Z = -zdim / 2 + np.linspace(0, zdim, NH)
    psirz = c * ((R[None, :] - R0) ** 2 + ((Z[:, None] - z0) / KAPPA) ** 2)
    if island:
        dip = np.exp(-((R[None, :] - 1.15) ** 2 + (Z[:, None] + 1.0) ** 2) / 0.15**2)
        psirz -= 2.7 * c * A_MINOR**2 * dip
    if xpoint:
        well = np.exp(-((R[None, :] - R0) ** 2 + (Z[:, None] + 1.1) ** 2) / 0.15**2)
        psirz -= 2.0812718632 * c * A_MINOR**2 * well
    sibry = sibry_sign * c * A_MINOR**2
    x = np.linspace(0, 1, NW)
    fpol = F_AX + (F_BD - F_AX) * x
    theta = np.linspace(0, 2 * np.pi, 201)
    rb = R0 + bdry_scale * A_MINOR * np.cos(theta)
    zb = z0 + bdry_scale * KAPPA * A_MINOR * np.sin(theta)
    head = [rdim, zdim, R0, rleft, 0.0, rmaxis, z0, 0.0, sibry, fpol[0] / R0]
    head += [ip, 0.0, 0.0, R0, 0.0, 0.0, 0.0, sibry, 0.0, 0.0]
    body = _block(head)
    for array in (fpol, np.zeros(NW), np.zeros(NW), np.zeros(NW), psirz, np.ones(NW)):
        body += _block(array)
    if boundary:
        body += f"{len(rb)} 0\n" + _block(np.c_[rb, zb].ravel())
    else:
        body += "0 0\n"
    if d_exponents:
        body = body.replace("E", "D")
    Path(path).write_text(f"  ANALYTIC TEST          0  {NW}  {NH}\n" + body)


def expected(R, Z, psiN_inside):
    B_R = 2 * C * Z / (KAPPA**2 * R)
    B_Z = -2 * C * (R - R0) / R
    F = F_AX + (F_BD - F_AX) * psiN_inside if psiN_inside is not None else F_BD
    return B_R, F / R, B_Z


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    folder = tmp_path_factory.mktemp("g")
    write_analytic_gfile(folder / "g_analytic")
    g = read_gfile(folder / "g_analytic")
    field = field_on_grid(g, "ampere")
    write_topfile(field, folder / "topfile")
    write_json(field, g, folder / "field.json")
    return g, field, folder


def test_reader_shapes(converted):
    g, field, _ = converted
    assert g["psirz"].shape == (NH, NW)
    assert field["B_R"].shape == (NW, NH)
    assert field["meta"]["s"] == -1.0


@pytest.mark.parametrize(
    "R,Z,inside",
    [
        (2.0, 0.3, True),
        (1.5, -0.4, True),
        (2.1, 0.0, True),
        (2.35, 0.6, False),
        (1.1, -1.0, False),
    ],
)
def test_field_through_scotty_readers(converted, R, Z, inside):
    _, _, folder = converted
    psiN = ((R - R0) ** 2 + (Z / KAPPA) ** 2) / A_MINOR**2
    assert (psiN < 1) == inside
    B_R, B_T, B_Z = expected(R, Z, psiN if inside else None)

    grids = []
    for method, name in (("torbeam", "topfile"), ("omfit", "field.json")):
        R_grid, _, Z_grid, *arrays = get_profile_data(
            method, "cylindrical", folder / name
        )
        grids.append((R_grid, Z_grid, arrays))
    for R_grid, Z_grid, arrays in grids:
        got = [float(RectBivariateSpline(R_grid, Z_grid, a).ev(R, Z)) for a in arrays]
        assert got[0] == pytest.approx(B_R, abs=1e-6)
        assert got[2] == pytest.approx(B_Z, abs=1e-6)
        assert got[3] == pytest.approx(psiN, abs=1e-6)
        if inside:
            # B_T is linear in psi_N inside, so the bicubic spline of the grid
            # values is near-exact there
            assert got[1] == pytest.approx(B_T, rel=1e-3)


def test_B_T_outside_boundary_is_F1(converted):
    _, field, _ = converted
    RR, _ = np.meshgrid(field["R"], field["Z"], indexing="ij")
    outside = field["psiN"] > 1.05
    assert np.allclose(field["B_T"][outside] * RR[outside], F_BD)
    inside = field["psiN"] < 0.95
    assert np.allclose(
        field["B_T"][inside] * RR[inside],
        F_AX + (F_BD - F_AX) * field["psiN"][inside],
        atol=1e-9,
    )


def test_ampere_sign_flips_with_current(tmp_path):
    write_analytic_gfile(tmp_path / "g_neg", ip=-1.0e6)
    field = field_on_grid(read_gfile(tmp_path / "g_neg"), "ampere")
    assert field["meta"]["s"] == 1.0
    iR, iZ = int(np.argmin(abs(field["R"] - 2.0))), NH // 2
    assert field["B_Z"][iR, iZ] > 0  # current along -phi: B_Z > 0 outboard


def test_efitfield_sign_ignores_current(tmp_path):
    """``bpol_sign="efitfield"`` takes s = +1 whatever the current"""
    for ip in (1.0e6, -1.0e6):
        write_analytic_gfile(tmp_path / "g", ip=ip)
        g = read_gfile(tmp_path / "g")
        efit, ampere = field_on_grid(g, "efitfield"), field_on_grid(g, "ampere")
        assert efit["meta"]["s"] == 1.0
        assert np.allclose(efit["B_Z"], ampere["meta"]["s"] * ampere["B_Z"])
        assert np.allclose(efit["B_R"], ampere["meta"]["s"] * ampere["B_R"])


def test_unknown_bpol_sign_raises(converted):
    with pytest.raises(ValueError):
        field_on_grid(converted[0], "cocos")


def test_B_T_masked_outside_boundary_polygon(tmp_path):
    """psi_N < 1 between the boundary polygon (0.8 of the psi_N = 1 contour) and
    the contour: B_T = F(1)/R there"""
    write_analytic_gfile(tmp_path / "g", bdry_scale=0.8)
    field = field_on_grid(read_gfile(tmp_path / "g"), "ampere")
    RR, ZZ = np.meshgrid(field["R"], field["Z"], indexing="ij")
    rho2 = ((RR - R0) ** 2 + (ZZ / KAPPA) ** 2) / A_MINOR**2
    ring = (rho2 > 0.8**2 * 1.05) & (field["psiN"] < 1)
    assert ring.sum() > 10
    assert field["meta"]["n_outside_plasma_psiN_lt_1"] >= ring.sum()
    assert np.allclose(field["B_T"][ring] * RR[ring], F_BD)
    core = rho2 < 0.8**2 * 0.95
    assert np.allclose(
        field["B_T"][core] * RR[core],
        F_AX + (F_BD - F_AX) * field["psiN"][core],
        atol=1e-9,
    )


@pytest.mark.parametrize("ip", [1.0e6, -1.0e6])
def test_psi_falling_outward_and_wrong_rmaxis(tmp_path, ip):
    """psi falls outward (c < 0) and the header's rmaxis is 0.15 m off: the
    Ampère sign must still hold"""
    write_analytic_gfile(tmp_path / "g", ip=ip, c=-C, rmaxis=R0 + 0.15)
    field = field_on_grid(read_gfile(tmp_path / "g"), "ampere")
    # s = -sign(Ip) sign(psi_bdry - psi_axis), and psi_bdry < psi_axis
    assert field["meta"]["s"] == np.sign(ip)
    iR, iZ = int(np.argmin(abs(field["R"] - 2.0))), NH // 2
    R = field["R"][iR]
    # Current along +phi: B_Z < 0 outboard
    assert np.sign(field["B_Z"][iR, iZ]) == -np.sign(ip)
    assert field["B_Z"][iR, iZ] == pytest.approx(
        -np.sign(ip) * 2 * C * (R - R0) / R, rel=1e-6
    )


def test_header_inconsistent_with_psirz_raises(tmp_path):
    write_analytic_gfile(tmp_path / "g", sibry_sign=-1.0)
    with pytest.raises(ValueError):
        field_on_grid(read_gfile(tmp_path / "g"), "ampere")


@pytest.mark.parametrize("nR,nZ", [(20, 71), (150, 150)])
def test_resample_exact_for_quadratic_psi(tmp_path, nR, nZ):
    """On a new nR x nZ grid over the same box, psi_N, B_R and B_Z equal the
    closed forms at every grid point (the bicubic spline of a quadratic psi is
    exact), B_T follows the mask on the new grid, and the topfile reads back
    through `Torbeam.from_file` with the new shape"""
    write_analytic_gfile(tmp_path / "g", bdry_scale=0.8)
    g = read_gfile(tmp_path / "g")
    field = field_on_grid(g, "ampere", nR, nZ)
    assert field["B_R"].shape == (nR, nZ)
    assert field["meta"]["grid"] == f"{nR} x {nZ}" and field["meta"]["resampled"]
    assert field["R"][0] == g["R"][0] and field["R"][-1] == pytest.approx(g["R"][-1])
    assert field["Z"][0] == g["Z"][0] and field["Z"][-1] == pytest.approx(g["Z"][-1])

    RR, ZZ = np.meshgrid(field["R"], field["Z"], indexing="ij")
    rho2 = ((RR - R0) ** 2 + (ZZ / KAPPA) ** 2) / A_MINOR**2
    assert np.allclose(field["psiN"], rho2, atol=1e-10)
    assert np.allclose(field["B_R"], 2 * C * ZZ / (KAPPA**2 * RR), atol=1e-10)
    assert np.allclose(field["B_Z"], -2 * C * (RR - R0) / RR, atol=1e-10)
    core = rho2 < 0.8**2 * 0.95
    ring = (rho2 > 0.8**2 * 1.05) & (rho2 < 1)
    assert ring.sum() > 10
    assert field["meta"]["n_outside_plasma_psiN_lt_1"] >= ring.sum()
    assert np.allclose(field["B_T"][ring] * RR[ring], F_BD)
    assert np.allclose(
        field["B_T"][core] * RR[core], F_AX + (F_BD - F_AX) * rho2[core], atol=1e-9
    )

    write_topfile(field, tmp_path / "topfile")
    topfile = Torbeam.from_file(tmp_path / "topfile")
    assert topfile.B_Z.shape == (nR, nZ)
    assert np.allclose(topfile.B_Z, field["B_Z"], rtol=1e-9, atol=1e-12)
    assert np.allclose(topfile.R_grid, field["R"], rtol=0, atol=1e-8)
    assert np.allclose(topfile.Z_grid, field["Z"], rtol=0, atol=1e-8)


@pytest.mark.parametrize("grid", [None, (31, 57)])
def test_off_midplane_plasma(tmp_path, grid):
    """The plasma 0.3 m above the box's centre: a grid, mask or field reversed in
    Z would put the plasma below. B_R, psi_N and the B_T mask must follow the
    plasma, on the gfile's grid and resampled"""
    z0 = 0.3
    write_analytic_gfile(tmp_path / "g", bdry_scale=0.8, z0=z0)
    field = field_on_grid(read_gfile(tmp_path / "g"), "ampere", *(grid or (None, None)))
    RR, ZZ = np.meshgrid(field["R"], field["Z"], indexing="ij")
    rho2 = ((RR - R0) ** 2 + ((ZZ - z0) / KAPPA) ** 2) / A_MINOR**2
    assert np.allclose(field["psiN"], rho2, atol=1e-10)
    assert np.allclose(field["B_R"], 2 * C * (ZZ - z0) / (KAPPA**2 * RR), atol=1e-10)
    core = rho2 < 0.8**2 * 0.95
    ring = (rho2 > 0.8**2 * 1.05) & (rho2 < 1)
    assert ring.sum() > 10
    assert np.allclose(field["B_T"][ring] * RR[ring], F_BD)
    assert np.allclose(
        field["B_T"][core] * RR[core], F_AX + (F_BD - F_AX) * rho2[core], atol=1e-9
    )
    # The plasma reflected in Z, outside the real boundary
    mirror = ((RR - R0) ** 2 + ((ZZ + z0) / KAPPA) ** 2) / A_MINOR**2 < 0.8**2 * 0.95
    below = mirror & (rho2 > 0.8**2 * 1.05)
    assert below.sum() > 10
    assert np.allclose(field["B_T"][below] * RR[below], F_BD)


def test_resample_to_own_grid_is_identity(converted):
    g, field, _ = converted
    resampled = field_on_grid(g, "ampere", g["nw"], g["nh"])
    for key in ("psiN", "B_R", "B_T", "B_Z"):
        assert np.allclose(resampled[key], field[key], rtol=0, atol=1e-12)


def test_resample_too_small_raises(converted):
    with pytest.raises(ValueError):
        field_on_grid(converted[0], "ampere", 3, 40)


def test_rhotor2_linear_q():
    """q = 1 + psi_N: the trapezoid rule is exact, so rho_tor^2 = (x + x^2 / 2) /
    1.5 at the nodes; past the last closed flux surface the last segment carries
    on; the inverse undoes it"""
    x = np.linspace(0, 1, 65)
    q = 1 + x
    assert np.allclose(rhotor2_of_psiN(x, q), (x + x**2 / 2) / 1.5, rtol=0, atol=1e-14)
    slope = (1 - (x[-2] + x[-2] ** 2 / 2) / 1.5) / (x[-1] - x[-2])
    assert np.isclose(rhotor2_of_psiN(1.2, q), 1 + 0.2 * slope, rtol=0, atol=1e-13)
    assert rhotor2_of_psiN(-0.1, q) == 0.0
    psiN = np.linspace(0, 1.3, 157)
    assert np.allclose(
        psiN_of_rhotor2(rhotor2_of_psiN(psiN, q), q), psiN, rtol=0, atol=1e-13
    )


def test_rhotor2_mixed_sign_q_raises():
    with pytest.raises(ValueError):
        psiN_of_rhotor2(0.5, np.array([1.0, -1.0, -2.0, 1.0]))


def test_rhotor2_negative_q_same_label():
    """A gfile with qpsi < 0 throughout (reversed field or current) gives the same
    label, since it is normalised"""
    x = np.linspace(0, 1, 65)
    q, psiN = 1 + 3 * x**2, np.linspace(0, 1.4, 99)
    assert np.array_equal(rhotor2_of_psiN(psiN, -q), rhotor2_of_psiN(psiN, q))
    assert np.allclose(
        psiN_of_rhotor2(0.7, -q), psiN_of_rhotor2(0.7, q), rtol=0, atol=1e-15
    )


def test_rhotor2_default_is_linear():
    """The default method is "linear", OMFIT's trapezoid rule, and its values
    are pinned: those below are from the code before the option was added
    (beam-tracing/Scotty 26cff73), so old results reproduce bit for bit. A
    polynomial q, so that the pins don't depend on a platform's sin or exp"""
    x = np.linspace(0, 1, 65)
    q, psiN = 1 + 3 * x**2 - 2 * x**3, np.linspace(-0.1, 1.3, 301)
    assert np.array_equal(rhotor2_of_psiN(psiN, q), rhotor2_of_psiN(psiN, q, "linear"))
    r2 = np.linspace(0, 1.4, 99)
    assert np.array_equal(psiN_of_rhotor2(r2, q), psiN_of_rhotor2(r2, q, "linear"))
    pinned_rhotor2 = [
        0.002000724792480469,
        0.1757965087890625,
        0.3958536783854167,
        0.700543581644694,
        0.9986669082641602,
        1.2666183471679686,
    ]
    pinned_psiN = [0.1470182619307321, 0.6870588774622244, 1.2250407769657359]
    psiN_pins = np.array([0.003, 0.25, 0.5, 0.77, 0.999, 1.2])
    assert rhotor2_of_psiN(psiN_pins, q).tolist() == pinned_rhotor2
    assert psiN_of_rhotor2(np.array([0.1, 0.6, 1.3]), q).tolist() == pinned_psiN
    with pytest.raises(ValueError):
        rhotor2_of_psiN(psiN, q, "cubic")
    with pytest.raises(ValueError):
        psiN_of_rhotor2(r2, q, "cubic")


def test_rhotor2_spline_quadratic_q():
    """q = 1 + 3 psi_N^2: the not-a-knot spline reproduces it, so the spline
    label is exact, rho_tor^2 = (x + x^3) / 2. At the nodes the two methods
    differ by the trapezoid rule's error, in the running integral and in the
    normalisation Q(1): about h^2 (x - x^3) / 8, zero at both ends"""
    x = np.linspace(0, 1, 65)
    q, h = 1 + 3 * x**2, x[1]
    psiN = np.linspace(0, 1, 1001)
    spline = rhotor2_of_psiN(psiN, q, "spline")
    assert np.allclose(spline, (psiN + psiN**3) / 2, rtol=0, atol=1e-14)
    difference = rhotor2_of_psiN(x, q) - rhotor2_of_psiN(x, q, "spline")
    # Trapezoid sum = exact integral + h^2 / 12 (q'(x) - q'(0)), exactly for a
    # quadratic q: x + x^3 + h^2 x / 2, and 2 + h^2 / 2 at psi_N = 1
    trapezoid_error = (x + x**3 + h**2 / 2 * x) / (2 + h**2 / 2) - (x + x**3) / 2
    assert np.allclose(difference, trapezoid_error, rtol=0, atol=1e-14)
    assert np.max(np.abs(difference)) > 1e-5  # so the check above means something


def test_rhotor2_spline_continuous_slope():
    """The spline label's slope is continuous at the interior nodes, where the
    linear label's jumps by about h q' / Q(1), and at psi_N = 1"""
    x = np.linspace(0, 1, 65)
    q = 1 + 3 * x**2 + np.sin(5 * x)
    nodes = np.concatenate([x[1:-1], [1.0]])
    d = 1e-6

    def slope_jump(method):
        at, right, left = (
            rhotor2_of_psiN(nodes + shift, q, method) for shift in (0, d, -d)
        )
        return np.abs((right - at) / d - (at - left) / d)

    # O(d q' / Q(1)) from the one-sided differences, against h q' / Q(1)
    assert np.max(slope_jump("spline")) < 1e-4
    assert np.max(slope_jump("linear")) > 100 * np.max(slope_jump("spline"))


def test_rhotor2_spline_inverse_and_outside():
    """The inverse undoes the spline label inside and outside the last closed flux
    surface; outside, the label carries on along its tangent; below 0 it is 0"""
    x = np.linspace(0, 1, 65)
    q = 1 + 3 * x**2 + np.sin(5 * x)
    psiN = np.linspace(0, 1.3, 157)
    rhotor2 = rhotor2_of_psiN(psiN, q, "spline")
    assert np.allclose(psiN_of_rhotor2(rhotor2, q, "spline"), psiN, rtol=0, atol=1e-13)
    assert rhotor2_of_psiN(-0.1, q, "spline") == 0.0
    assert float(psiN_of_rhotor2(0.0, q, "spline")) == 0.0
    assert float(psiN_of_rhotor2(1.0, q, "spline")) == pytest.approx(1.0, abs=1e-14)
    # A scalar in, a scalar out
    assert np.ndim(psiN_of_rhotor2(0.3, q, "spline")) == 0


def test_rhotor2_spline_negative_q_same_label():
    """qpsi < 0 throughout gives the same label as -qpsi"""
    x = np.linspace(0, 1, 65)
    q, psiN = 1 + 3 * x**2, np.linspace(0, 1.4, 99)
    assert np.allclose(
        rhotor2_of_psiN(psiN, -q, "spline"),
        rhotor2_of_psiN(psiN, q, "spline"),
        rtol=0,
        atol=1e-15,
    )
    assert np.allclose(
        psiN_of_rhotor2(0.7, -q, "spline"),
        psiN_of_rhotor2(0.7, q, "spline"),
        rtol=0,
        atol=1e-14,
    )
    with pytest.raises(ValueError):
        psiN_of_rhotor2(0.5, np.array([1.0, 0.5, -0.5, -1.0, 1.0]), "spline")
    # All samples positive, every trapezoid positive, but the spline through
    # them, 4.455 (x - 1/2)^2 - 0.11375, dips below zero
    with pytest.raises(ValueError):
        psiN_of_rhotor2(0.5, np.array([1.0, 0.01, 0.01, 1.0]), "spline")


def test_rhotor2_spline_inverse_no_cycling():
    """q = [0.001, 1.001, 0.001, 1.001, 0.001]: the spline is 0.001 + t (t - 2)^2
    with t = 4 psi_N on [0, 1/2], mirrored on [1/2, 1]. Newton's method from
    the linear inverse, clipped to [0, 1], cycles between 0 and 1 for
    rho_tor^2 = 0.49; the inverse must find the root, checked against
    bisection on the closed-form integral"""
    eps = 0.001
    q = np.array([eps, 1 + eps, eps, 1 + eps, eps])
    total = 2 / 3 + eps

    def integral(s):  # of the spline from 0, for s <= 1/2
        t = 4 * s
        return eps * s + (t**4 / 4 - 4 * t**3 / 3 + 2 * t**2) / 4

    for target in (0.05, 0.3, 0.49):
        lo, hi = 0.0, 0.5
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if integral(mid) < target * total else (lo, mid)
        assert float(psiN_of_rhotor2(target, q, "spline")) == pytest.approx(
            lo, abs=1e-13
        )


def test_rhotor2_spline_inverse_one_value_at_a_time():
    """One value at a time, the inverse agrees with a bracketing root finder
    on a steep q (once Newton has converged, a step that rounds onto the end of
    its bracket must not be taken for a bisection); a NaN passes through"""
    from scipy.optimize import brentq

    x = np.linspace(0, 1, 33)
    q = 2 - np.log(1.001 - x)
    rhotor2 = float(rhotor2_of_psiN(0.9822, q, "spline"))
    assert float(psiN_of_rhotor2(rhotor2, q, "spline")) == pytest.approx(
        0.9822, abs=1e-13
    )
    for target in np.random.default_rng(3).random(200):
        reference = brentq(
            lambda s: float(rhotor2_of_psiN(s, q, "spline")) - target,
            0.0,
            1.0,
            xtol=1e-16,
        )
        assert float(psiN_of_rhotor2(target, q, "spline")) == pytest.approx(
            reference, abs=1e-14
        )
    result = psiN_of_rhotor2(np.array([0.3, np.nan]), q, "spline")
    assert np.isfinite(result[0]) and np.isnan(result[1])


def test_rhotor2_spline_steep_edge_q():
    """q rising steeply at the last closed flux surface, as in a diverted
    plasma: q = 2 - ln(1.002 - psi_N), from 2 on axis to 8.2 at psi_N = 1. The
    spline label is monotonic, closer to the exact integral than the trapezoid
    rule (both errors are mostly in the normalisation, from the last cell:
    9e-4 against 1.9e-3), and differs from it at the nodes by less than 1.5
    times the trapezoid rule's largest error there"""
    eps = 0.002
    x = np.linspace(0, 1, 65)

    def q_of(s):
        return 2 - np.log(1 + eps - s)

    def Q_of(s):  # the exact integral of q from 0
        u0, u = 1 + eps, 1 + eps - s
        return 2 * s + (u * np.log(u) - u) - (u0 * np.log(u0) - u0)

    q = q_of(x)
    psiN = np.linspace(0, 1, 4001)
    exact = Q_of(psiN) / Q_of(1.0)
    spline = rhotor2_of_psiN(psiN, q, "spline")
    linear = rhotor2_of_psiN(psiN, q)
    assert np.all(np.diff(spline) > 0)
    spline_error = np.max(np.abs(spline - exact))
    linear_error = np.max(np.abs(linear - exact))
    assert spline_error < linear_error / 2
    nodes_difference = np.abs(rhotor2_of_psiN(x, q) - rhotor2_of_psiN(x, q, "spline"))
    linear_nodes_error = np.abs(rhotor2_of_psiN(x, q) - Q_of(x) / Q_of(1.0))
    assert np.max(nodes_difference) < 1.5 * np.max(linear_nodes_error)
    assert np.allclose(
        psiN_of_rhotor2(spline, q, "spline"), psiN, rtol=0, atol=1e-12
    )


def test_remap_ne_spline_is_smooth(tmp_path):
    """With rhotor_method="spline" the remapped density has no kinks at the qpsi
    nodes, which the default puts there. The density is linear in rho_tor, so
    that its own (linear) interpolation adds no kinks: n_e = 5 - 2 rho_tor"""
    x = np.linspace(0, 1, 65)
    g = {"qpsi": 1 + 3 * x**2}
    rho = np.linspace(0, 1, 11)
    np.savetxt(
        tmp_path / "ne_rhotor.dat",
        np.c_[rho, 5 - 2 * rho],
        header=str(len(rho)),
        comments="",
    )
    jumps = {}
    for method in ("linear", "spline"):
        info = remap_ne_from_rhotor(
            tmp_path / "ne_rhotor.dat",
            tmp_path / f"ne_{method}.dat",
            g,
            n_points=501,
            rhotor_method=method,
        )
        assert info["rhotor_method"] == method
        sqrt_psiN, ne = np.loadtxt(tmp_path / f"ne_{method}.dat", skiprows=1).T
        second = np.diff(ne, 2) / np.diff(sqrt_psiN)[0] ** 2
        # The change of the second derivative from one point to the next: a
        # kink in n_e makes it O(slope jump / step)
        jumps[method] = np.max(np.abs(np.diff(second)))
    # The spline label is exact here (rho_tor^2 = (x + x^3) / 2), so n_e is
    # smooth, up to the 9 figures written; each of the linear label's kinks
    # changes the slope of n_e by about h q' / Q(1) ~ 0.05
    assert jumps["spline"] < 0.5
    assert jumps["linear"] > 10


def test_remap_ne_no_count_line_raises(tmp_path):
    np.savetxt(tmp_path / "ne.dat", np.c_[np.linspace(0, 1, 11), np.ones(11)])
    g = {"qpsi": np.ones(65)}
    with pytest.raises(ValueError):
        remap_ne_from_rhotor(tmp_path / "ne.dat", tmp_path / "out.dat", g)


def test_remap_ne_unit_q(converted, tmp_path):
    """The analytic gfile has qpsi = 1, so rho_tor = sqrt(psi_N), inside and out:
    the remap only resamples. The output reads in Scotty's own density reader"""
    g, _, _ = converted
    rho = np.linspace(0, 1.2, 121)
    ne = 5 * (1 - (rho / 1.2) ** 2)
    np.savetxt(
        tmp_path / "ne_rhotor.dat", np.c_[rho, ne], header=str(len(rho)), comments=""
    )
    info = remap_ne_from_rhotor(
        tmp_path / "ne_rhotor.dat", tmp_path / "ne_sqrtpsi.dat", g, n_points=301
    )
    assert np.isclose(info["sqrt_psiN_max"], 1.2, rtol=0, atol=1e-13)
    data = np.loadtxt(tmp_path / "ne_sqrtpsi.dat", skiprows=1)
    assert data.shape == (301, 2)
    # Written to 9 significant figures
    assert np.allclose(data[:, 1], np.interp(data[:, 0], rho, ne), rtol=0, atol=1e-7)
    fit = SmoothingSplineFit.from_dat_file(1.44, tmp_path / "ne_sqrtpsi.dat")
    assert np.isclose(float(fit(0.25)), 5 * (1 - 0.25 / 1.44), rtol=1e-3)


def test_remap_ne_linear_q(tmp_path):
    """q = 1 + psi_N, so rho_tor^2 = (psi_N + psi_N^2 / 2) / 1.5 inside: the
    remap must use qpsi, and map rho_tor to psi_N and not the other way round.
    The density is linear in rho_tor out to rho_tor = 1.1, beyond the last
    closed flux surface"""
    x = np.linspace(0, 1, 65)
    g = {"qpsi": 1 + x}
    rho = np.linspace(0, 1.1, 111)
    np.savetxt(
        tmp_path / "ne_rhotor.dat",
        np.c_[rho, 5 - 2 * rho],
        header=str(len(rho)),
        comments="",
    )
    info = remap_ne_from_rhotor(
        tmp_path / "ne_rhotor.dat", tmp_path / "ne_sqrtpsi.dat", g, n_points=401
    )
    slope = (1 - (x[-2] + x[-2] ** 2 / 2) / 1.5) / (x[-1] - x[-2])
    assert info["psiN_max"] == pytest.approx(1 + (1.1**2 - 1) / slope, abs=1e-12)
    sqrt_psiN, ne = np.loadtxt(tmp_path / "ne_sqrtpsi.dat", skiprows=1).T
    psiN = sqrt_psiN**2
    inside = psiN <= 1
    rhotor2 = ((5 - ne) / 2) ** 2
    # rho_tor^2 is exact at the 65 nodes and linear between them, so it is
    # within (1/64)^2 / 8 / 1.5 = 2e-5 of the closed form; a label ignoring
    # qpsi (rho_tor^2 = psi_N) misses by up to 0.08
    exact = (psiN[inside] + psiN[inside] ** 2 / 2) / 1.5
    assert np.allclose(rhotor2[inside], exact, rtol=0, atol=2.5e-5)
    assert (~inside).sum() > 10
    assert np.allclose(
        rhotor2[~inside], 1 + slope * (psiN[~inside] - 1), rtol=0, atol=1e-7
    )


def test_no_boundary_mask_from_flux(tmp_path):
    """A gfile with no boundary ("0 0"), and an island of psi_N < 1 far outside
    the plasma: B_T = F(psi_N) / R only inside the closed psi_N contour around
    the axis, and F(1) / R on the island"""
    write_analytic_gfile(tmp_path / "g", boundary=False, island=True)
    g = read_gfile(tmp_path / "g")
    assert len(g["rbbbs"]) == 0
    field = field_on_grid(g, "ampere")
    RR, ZZ = np.meshgrid(field["R"], field["Z"], indexing="ij")
    rho2 = ((RR - R0) ** 2 + (ZZ / KAPPA) ** 2) / A_MINOR**2
    assert np.unravel_index(np.argmin(field["psiN"]), RR.shape) == (
        np.argmin(abs(field["R"] - R0)),
        NH // 2,
    )
    island = (field["psiN"] < 1) & (rho2 > 1.2)
    assert island.sum() >= 3
    # also counts nodes on the psi_N = 1 contour, outside the 0.999 contour
    assert field["meta"]["n_outside_plasma_psiN_lt_1"] >= island.sum()
    assert np.allclose(field["B_T"][island] * RR[island], F_BD)
    core = rho2 < 0.9
    assert np.allclose(
        field["B_T"][core] * RR[core],
        F_AX + (F_BD - F_AX) * field["psiN"][core],
        atol=1e-9,
    )


@pytest.mark.parametrize("first_level", [None, 1.0])
def test_no_boundary_x_point_and_coil(tmp_path, monkeypatch, first_level):
    """A gfile with no boundary, an X-point below the plasma and a coil well
    beyond it whose flux is below the axis value: B_T = F(psi_N) / R only in
    the plasma above the X-point, and F(1) / R in the well. With a first
    level of 1.0, above the X-point's 0.9995, the contour runs through the
    X-point to the grid edge, and only its not being closed keeps it out"""
    if first_level is not None:
        monkeypatch.setattr(
            gfile, "_NO_BOUNDARY_LEVELS", (first_level,) + gfile._NO_BOUNDARY_LEVELS
        )
    write_analytic_gfile(tmp_path / "g", boundary=False, xpoint=True)
    field = field_on_grid(read_gfile(tmp_path / "g"), "ampere")
    psiN = field["psiN"]
    RR, ZZ = np.meshgrid(field["R"], field["Z"], indexing="ij")
    iR = np.argmin(abs(field["R"] - R0))
    # The case to catch: the flux minimum is in the well, and psi_N < 1 runs
    # from the axis through the X-point into the well
    assert psiN.min() < -0.1 and ZZ.flat[np.argmin(psiN)] < -1
    column = (field["Z"] > -1.1) & (field["Z"] < 0)
    assert np.all(psiN[iR, column] < 1)
    assert 0.999 < psiN[iR, np.argmin(abs(field["Z"] + 0.85))] < 1
    well = (psiN < 1) & (ZZ < -0.87)
    assert well.sum() >= 10
    assert np.allclose(field["B_T"][well] * RR[well], F_BD)
    core = ((RR - R0) ** 2 + (ZZ / KAPPA) ** 2) / A_MINOR**2 < 0.8
    assert np.allclose(
        field["B_T"][core] * RR[core],
        F_AX + (F_BD - F_AX) * psiN[core],
        atol=1e-9,
    )


def test_no_boundary_no_closed_contour(tmp_path):
    """No boundary, and no closed contour of psi_N near 1 around the axis
    (the header's axis is outside the plasma): an error, not a guess"""
    write_analytic_gfile(tmp_path / "g", boundary=False, rmaxis=2.35)
    with pytest.raises(ValueError, match="no closed contour"):
        field_on_grid(read_gfile(tmp_path / "g"), "ampere")


def test_zero_current_and_flat_flux(tmp_path):
    """I_p = 0 gives no sign for "ampere"; psi_bdry = psi_axis no psi_N"""
    write_analytic_gfile(tmp_path / "g", ip=0.0)
    g = read_gfile(tmp_path / "g")
    with pytest.raises(ValueError, match="current is 0"):
        field_on_grid(g, "ampere")
    assert field_on_grid(g, "efitfield")["meta"]["s"] == 1.0
    g["sibry"] = g["simag"]
    with pytest.raises(ValueError, match="undefined"):
        field_on_grid(g, "efitfield")


def test_limiter_and_trailing_text(tmp_path):
    """The limiter after the boundary is read, text after it is ignored, and
    a boundary block shorter than its count is an error"""
    write_analytic_gfile(tmp_path / "g")
    text = (tmp_path / "g").read_text()
    head, _, tail = text.partition("201 0\n")
    rlim = [1.05, 2.35, 2.35, 1.05, 1.05]
    zlim = [-1.15, -1.15, 1.15, 1.15, -1.15]
    limiter = _block(np.c_[rlim, zlim].ravel())
    (tmp_path / "g_lim").write_text(
        head + "201 5\n" + tail + limiter + "   kvtor rvtor\n 1 2.5 3\n"
    )
    g = read_gfile(tmp_path / "g_lim")
    assert len(g["rbbbs"]) == 201
    assert np.allclose(g["rlim"], rlim) and np.allclose(g["zlim"], zlim)
    (tmp_path / "g_short").write_text(head + "201 0\n" + tail[: len(tail) // 2])
    with pytest.raises(ValueError, match="boundary and limiter"):
        read_gfile(tmp_path / "g_short")


def test_fortran_d_exponents(converted, tmp_path):
    """Numbers written as 1.0D+00 read as 1.0E+00"""
    write_analytic_gfile(tmp_path / "g", d_exponents=True)
    assert "D+" in (tmp_path / "g").read_text()
    g, g_e = read_gfile(tmp_path / "g"), converted[0]
    for key in ("psirz", "fpol", "qpsi", "rbbbs", "zbbbs"):
        assert np.array_equal(g[key], g_e[key])
    assert g["current"] == g_e["current"] and g["sibry"] == g_e["sibry"]


def test_three_digit_exponents():
    """Fortran drops the E of a three-digit exponent (0.1-100), also when the
    next number follows with no space"""
    line = " 0.123456789-100-0.500000000E+00 0.25D+01 1.5+101 2.0"
    assert _floats([line]) == [0.123456789e-100, -0.5, 2.5, 1.5e101, 2.0]


def test_command_line(converted, tmp_path, capsys):
    """``scotty-gfile`` writes the files that the functions write, and prints
    what was assumed"""
    g, field, _ = converted
    rho = np.linspace(0, 1.2, 121)
    np.savetxt(
        tmp_path / "ne_rhotor.dat",
        np.c_[rho, 1 - rho**2 / 1.44],
        header=str(len(rho)),
        comments="",
    )
    main([g["path"], str(tmp_path / "topfile")])
    meta = json.loads(capsys.readouterr().out)
    assert meta["s"] == -1.0 and not meta["resampled"]
    assert np.allclose(Torbeam.from_file(tmp_path / "topfile").B_Z, field["B_Z"])

    main(
        [
            g["path"],
            str(tmp_path / "field.json"),
            "--format",
            "json",
            "--bpol-sign",
            "efitfield",
            "--resample",
            "20",
            "30",
            "--ne-from-rhotor",
            str(tmp_path / "ne_rhotor.dat"),
            str(tmp_path / "ne.dat"),
        ]
    )
    meta = json.loads(capsys.readouterr().out)
    assert meta["s"] == 1.0 and meta["grid"] == "20 x 30"
    assert meta["ne_remap"]["sqrt_psiN_max"] == pytest.approx(1.2)
    data = json.loads((tmp_path / "field.json").read_text())
    assert len(data["R"]) == 20 and len(data["Bz"]) == 20 * 30
    assert (tmp_path / "ne.dat").exists()


def _data_file(variable):
    path = os.environ.get(variable)
    return Path(path) if path and Path(path).is_file() else None


DATA_GFILE = _data_file("SCOTTY_GFILE_TEST_GFILE")
DATA_OMFIT_TOPFILE = _data_file("SCOTTY_GFILE_TEST_OMFIT_TOPFILE")


@pytest.mark.skipif(
    DATA_GFILE is None or DATA_OMFIT_TOPFILE is None,
    reason="no data: set SCOTTY_GFILE_TEST_GFILE and SCOTTY_GFILE_TEST_OMFIT_TOPFILE",
)
def test_rhotor2_matches_omfit_topfile():
    """The flux label against OMFIT's own: the pol_flux (rho_tor^2) of an OMFIT
    topfile at its nodes, which must be the gfile's (to 1e-8 m),
    with psi_N there straight from psirz. Other rules miss by 1.7e-3 (linear in
    rho_tor) to 1.3 (a slope outside the last closed flux surface continuous in
    its derivative)"""
    g = read_gfile(DATA_GFILE)
    data = json.loads(DATA_OMFIT_TOPFILE.read_text())
    assert np.allclose(data["R"], g["R"], atol=1e-8)
    assert np.allclose(data["Z"], g["Z"], atol=1e-8)
    psiN = (g["psirz"] - g["simag"]) / (g["sibry"] - g["simag"])
    error = abs(rhotor2_of_psiN(psiN, g["qpsi"]) - np.array(data["pol_flux"]))
    # 4.7e-10 and 2.2e-9 on the gfile this test was written with
    assert error[psiN <= 1].max() < 2e-9 and error.max() < 1e-8
