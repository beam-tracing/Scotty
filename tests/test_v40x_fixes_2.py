"""Tests for more small fixes after 4.0.0, from issue #205: the Q band horn of
``"DBS_NSTX_MAST"`` (B18), a numerical vacuum launch from outside the field's
grid (B13), `plot_3d_flux_surfaces` with the field's own grid, the flux
along a straight line that crosses the field's grid, and the plasma entry
search on a launch line that misses the plasma"""

import re
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import constants

import scotty.plotting
from scotty.beam_me_up import beam_me_up
from scotty.fun_general import poloidal_flux_along_ray_line, ray_line
from scotty.geometry import CircularFluxSurfaceField, InterpolatedField_Cartesian
from scotty.init_bruv import launch_beam_DBS_NSTX_MAST_horn_and_lens
from scotty.launch import find_plasma_entry_position

# A slab on a Cartesian grid: B along Y, poloidal flux X / L, defined (not
# NaN) only for 0.02 <= X <= 0.5 m
FREQ_GHZ = 55.0
L = 0.14
N_CUTOFF_19 = (
    constants.epsilon_0
    * constants.m_e
    * (2 * np.pi * FREQ_GHZ * 1e9) ** 2
    / constants.e**2
    / 1e19
)
X_GRID = np.linspace(0.02, 0.5, 25)
Y_GRID = np.linspace(-1.0, 1.0, 21)
Z_GRID = np.linspace(-1.0, 1.0, 21)


@pytest.fixture(scope="module")
def slab_on_a_grid():
    XX, _, _ = np.meshgrid(X_GRID, Y_GRID, Z_GRID, indexing="ij")
    zero = np.zeros_like(XX)
    return InterpolatedField_Cartesian(
        X_GRID, Y_GRID, Z_GRID, zero, zero + 1.0, zero, XX / L, interp_order="cubic"
    )


# ------------------------------------------ B18: the Q band horn of MAST


def test_q_band_horn_and_lens_is_not_implemented():
    """The Q band horn (up to 52.5 GHz) is asymmetric and returns a width and a
    curvature for each plane; multiplying the list gave a TypeError"""
    for freq_GHz in (40.0, 52.5):
        with pytest.raises(NotImplementedError, match="#192"):
            launch_beam_DBS_NSTX_MAST_horn_and_lens(freq_GHz)
    # the V band horn is symmetric and still works
    for freq_GHz in (52.6, 60.0):
        width, curvature = launch_beam_DBS_NSTX_MAST_horn_and_lens(freq_GHz)
        assert np.isfinite(width) and np.isfinite(curvature)


# ------------------------- B13: numerical vacuum launch outside the grid


def _launch_slab(field, X_launch, tmp_path):
    Y_launch = 0.2
    return beam_me_up(
        geometry="cartesian",
        launch_freq_GHz=FREQ_GHZ,
        mode_flag=1,
        launch_beam_width=0.03,
        launch_beam_curvature=-2.0,
        launch_flag="vacuum_numerical",
        Psi_BC_flag=None,
        find_B_method=field,
        density_fit_method=lambda psi: N_CUTOFF_19
        * np.where(np.asarray(psi) < 1, 2.0 * (1 - np.asarray(psi)), 0.0),
        poloidal_flux_enter=1.0,
        len_tau=50,
        output_path=f"{tmp_path}/",
        figure_flag=False,
        launch_position=np.array([X_launch, Y_launch, 0.0]),
        poloidal_launch_angle_Torbeam=10.0,
        toroidal_launch_angle_Torbeam=-np.rad2deg(np.arctan2(Y_launch, X_launch)),
        delta_X=-1e-4,
        delta_Y=1e-4,
        delta_Z=1e-4,
        console_log_level="ERROR",
    )


def test_numerical_vacuum_launch_from_outside_the_grid_says_so(
    slab_on_a_grid, tmp_path
):
    """The field is NaN at an antenna outside the grid, so no mode was found
    there and `_O_mode_flag` raised `AttributeError: 'NoneType' object has no
    attribute 'items'`"""
    with pytest.raises(ValueError, match="are not finite at `launch_position`"):
        _launch_slab(slab_on_a_grid, 0.7, tmp_path)


def test_numerical_vacuum_launch_from_inside_the_grid_runs(slab_on_a_grid, tmp_path):
    """The check leaves a valid launch alone: the antenna inside the grid, in
    vacuum (psi > 1 there, so the density is zero)"""
    _launch_slab(slab_on_a_grid, 0.45, tmp_path)


# ------------------------------ plot_3d_flux_surfaces on the field's grid


class FakeFigure:
    def __init__(self):
        self.traces = []
        self.layout = {}

    def add_trace(self, trace):
        self.traces.append(trace)

    def update_layout(self, **kwargs):
        self.layout.update(kwargs)


def test_plot_3d_flux_surfaces_on_the_fields_own_grid(monkeypatch):
    """With None limits it took the field's grid, then crashed on `None[:2]`
    when it set the axis ranges. plotly is stubbed out"""
    monkeypatch.setattr(scotty.plotting, "pgo", SimpleNamespace(Isosurface=dict))
    field = CircularFluxSurfaceField(
        B_T_axis=1.0, R_axis=1.5, minor_radius_a=0.5, B_p_a=0.1
    )
    fig = scotty.plotting.plot_3d_flux_surfaces(
        field, xlims=None, ylims=None, zlims=None, existing_fig=FakeFigure()
    )
    scene = fig.layout["scene"]
    assert scene["xaxis"]["range"] == [field.R_coord.min(), field.R_coord.max()]
    assert scene["yaxis"]["range"] == [-0.5, 0.5]
    assert scene["zaxis"]["range"] == [field.Z_coord.min(), field.Z_coord.max()]
    assert fig.layout["title"] == "Flux surfaces"
    assert fig.traces[0]["x"].size > 0


# ------------------------ the flux along a line that crosses the grid


def test_poloidal_flux_along_a_line_through_the_grid(slab_on_a_grid):
    """The line runs along -X from X = 0.7 m to X = -0.3 m, so it enters the
    grid at X = 0.5 m and leaves it at X = 0.02 m. Inside, the flux is X / L;
    outside, before the entry and past the exit alike, every point gets the
    first value inside, as the docstring says. No Scotty code calls it with
    an array: the entry-point search samples the flux itself"""
    launch = (0.7, 0.0, 0.0)
    distances = np.linspace(0.0, 1.0, 101)
    X, Y, Z = ray_line(*launch, distances, 0.0, 0.0)
    assert_allclose(X, 0.7 - distances, atol=1e-12)
    assert_allclose(Y, 0.0, atol=1e-12)
    assert_allclose(Z, 0.0, atol=1e-12)

    flux = poloidal_flux_along_ray_line(
        *launch, distances, 0.0, 0.0, slab_on_a_grid.polflux
    )
    inside = (X >= X_GRID[0]) & (X <= X_GRID[-1])
    assert inside.any() and not inside.all()
    assert_allclose(flux[inside], X[inside] / L, rtol=1e-6)
    first_inside = X[inside][0] / L
    assert_allclose(flux[~inside], first_inside, rtol=1e-6)


# ------------------- the entry search on a line that misses the plasma


@pytest.fixture(scope="module")
def circular_field():
    # Flux 1 at R = 2.0 m on the midplane; 2.4 m is outside the plasma but
    # inside the field's domain
    return CircularFluxSurfaceField(
        B_T_axis=1.0, R_axis=1.5, minor_radius_a=0.5, B_p_a=0.1
    )


@pytest.mark.parametrize("toroidal_deg", [90.0, 120.0, 180.0])
def test_entry_search_on_a_line_running_away_from_the_plasma(
    circular_field, toroidal_deg
):
    """From an antenna at R = 2.4 m, these lines run away from the plasma, so
    the flux on them is smallest at the antenna. The search raised
    `CubicSpline`'s "`x` must be strictly increasing sequence" `ValueError`;
    it must say that the line does not intersect the plasma, with the antenna
    as the closest point"""
    with pytest.raises(RuntimeError, match="does not intersect the plasma") as error:
        find_plasma_entry_position(
            0.0,
            toroidal_deg,
            np.array([2.4, 0.0, 0.0]),
            "vacuum_analytic",
            circular_field,
            1.0,
        )
    assert "[R,zeta,Z] = [2.4, 0. , 0. ]" in str(error.value)


def _numbers_in(message, after):
    """The numbers in `message` after the text `after`"""
    tail = message.split(after, 1)[1]
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e[-+]?\d+)?", tail)]


def test_entry_search_on_a_line_passing_the_plasma(circular_field):
    """A line that passes over the plasma raises the same error, at its
    closest approach to the axis: 0.9 cos 60 deg = 0.45 m from the antenna
    along the line, at R = 2.175 m, Z = 0.390 m, which is 0.9 sin 60 deg =
    0.779 m from the axis, where the flux is (0.779 / 0.5)^2 = 2.43"""
    with pytest.raises(RuntimeError, match="does not intersect the plasma") as error:
        find_plasma_entry_position(
            -60.0,
            0.0,
            np.array([2.4, 0.0, 0.0]),
            "vacuum_analytic",
            circular_field,
            1.0,
        )
    point = _numbers_in(str(error.value), "[R,zeta,Z] =")[:3]
    assert_allclose(point, [2.175, 0.0, 0.45 * np.sqrt(3) / 2], atol=1e-6)
    (distance,) = _numbers_in(str(error.value), "boundary =")
    assert_allclose(distance, 1.43, rtol=1e-9)


@pytest.mark.parametrize(
    "D, r_min", [(0.9, 0.49999), (1.0, 0.499999), (1.1, 0.4999), (0.8, 0.49999999)]
)
def test_entry_search_on_a_line_grazing_the_plasma(circular_field, D, r_min):
    """A line from an antenna D from the axis that passes r_min from the axis,
    just inside the boundary at 0.5 m, enters the plasma at the exact
    crossing, which can lie between the 1 cm samples of the search (for
    D = 1.0 m, r_min = 0.499999 m, the search said the line does not
    intersect the plasma)"""
    entry = find_plasma_entry_position(
        -np.degrees(np.arcsin(r_min / D)),
        0.0,
        np.array([1.5 + D, 0.0, 0.0]),
        "vacuum_analytic",
        circular_field,
        1.0,
    )
    # Along the line, the distance from the antenna to the closest approach
    # is sqrt(D^2 - r_min^2), and the crossing is sqrt(0.5^2 - r_min^2)
    # before it
    distance = np.sqrt(D**2 - r_min**2) - np.sqrt(0.5**2 - r_min**2)
    direction = np.array([-np.sqrt(D**2 - r_min**2), r_min]) / D
    R, Z = np.array([1.5 + D, 0.0]) + distance * direction
    assert_allclose(entry, [R, 0.0, Z], atol=1e-6)


@pytest.mark.parametrize("poloidal_deg", [0.0, -30.0])
@pytest.mark.parametrize("toroidal_deg", [0.0, 180.0])
def test_entry_search_from_the_boundary(circular_field, poloidal_deg, toroidal_deg):
    """An antenna exactly on `poloidal_flux_enter` (R = 2.0 m, flux 1) enters
    the plasma where it is when it points into it (toroidal 0), and misses it
    when it points away (toroidal 180)"""
    args = (
        poloidal_deg,
        toroidal_deg,
        np.array([2.0, 0.0, 0.0]),
        "vacuum_analytic",
        circular_field,
        1.0,
    )
    if toroidal_deg == 0.0:
        assert_allclose(find_plasma_entry_position(*args), [2.0, 0.0, 0.0], atol=1e-12)
    else:
        with pytest.raises(RuntimeError, match="does not intersect the plasma"):
            find_plasma_entry_position(*args)


@pytest.mark.parametrize("toroidal_deg", [0.0, 180.0])
def test_entry_search_from_inside_the_plasma(circular_field, toroidal_deg):
    """An antenna at R = 1.9 m (flux 0.64) is inside the plasma, whichever
    way it points: the search says so"""
    with pytest.raises(RuntimeError, match="starts inside the plasma"):
        find_plasma_entry_position(
            0.0,
            toroidal_deg,
            np.array([1.9, 0.0, 0.0]),
            "vacuum_analytic",
            circular_field,
            1.0,
        )


def test_entry_search_entering_the_grid_inside_the_plasma(slab_on_a_grid):
    """From X = 0.01 m, outside the slab's grid, along +X, the line enters the
    grid at X = 0.02 m, where the flux is 0.143, inside the plasma"""
    with pytest.raises(RuntimeError, match="starts inside the plasma"):
        find_plasma_entry_position(
            0.0,
            180.0,
            np.array([0.01, 0.0, 0.0]),
            "vacuum_analytic",
            slab_on_a_grid,
            1.0,
        )


def test_entry_search_missing_at_the_far_edge_of_the_grid(slab_on_a_grid):
    """From X = 0.6 m along -X, with `poloidal_flux_enter` = 0.1, the flux is
    smallest (0.143) where the line leaves the grid at X = 0.02 m: the
    closest point is there, not NaN"""
    with pytest.raises(RuntimeError, match="does not intersect the plasma") as error:
        find_plasma_entry_position(
            0.0,
            0.0,
            np.array([0.6, 0.0, 0.0]),
            "vacuum_analytic",
            slab_on_a_grid,
            0.1,
        )
    point = _numbers_in(str(error.value), "[X,Y,Z] =")[:3]
    assert_allclose(point, [0.02, 0.0, 0.0], atol=1e-5)
    (distance,) = _numbers_in(str(error.value), "boundary =")
    assert_allclose(distance, 0.02 / L - 0.1, atol=1e-4)


def test_entry_search_still_finds_the_entry(circular_field):
    """The same antenna, pointed at the axis, enters at R = 2.0 m"""
    entry = find_plasma_entry_position(
        0.0, 0.0, np.array([2.4, 0.0, 0.0]), "vacuum_analytic", circular_field, 1.0
    )
    assert_allclose(entry, [2.0, 0.0, 0.0], atol=1e-9)


def test_entry_search_on_a_slab_from_inside_its_grid(slab_on_a_grid):
    """In the slab, an antenna at X = 0.3 m (flux 2.14) inside the grid,
    pointed along +X, sees the flux rise from the antenna"""
    with pytest.raises(RuntimeError, match="does not intersect the plasma"):
        find_plasma_entry_position(
            0.0,
            180.0,
            np.array([0.3, 0.0, 0.0]),
            "vacuum_analytic",
            slab_on_a_grid,
            1.0,
        )
