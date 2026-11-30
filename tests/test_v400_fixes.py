"""Tests for the fixes made between 4.0.0rc1 and 4.0.0: the four points of
issue #204. Each test fails on master a227f45 (12 commits after 4.0.0rc1),
except the H = +0.5 case, which checks that the old warning still comes.
The field-file warnings (time slice far from `equil_time`, deprecated
`delta_R`/`delta_Z`) are tested in tests/test_field_files.py"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

import scotty.plotting
from scotty.fun_general import poloidal_flux_along_ray_line, ray_line
from scotty.geometry import CircularFluxSurfaceField
from scotty.hamiltonian import assign_hamiltonians

FIELD = CircularFluxSurfaceField(
    B_T_axis=1.0, R_axis=1.5, minor_radius_a=0.5, B_p_a=0.1
)


# ------------------------------------------- #204: flux along the ray line


def test_poloidal_flux_along_ray_line_takes_an_array_of_distances():
    """`ray_line` returns (3, N); the flux took its columns as X, Y, Z"""
    launch = (1.9, 0.1, 0.05)
    angles = (4.0, 2.0)  # poloidal, toroidal, TORBEAM convention, degrees
    distances = np.array([0.0, 0.1, 0.2, 0.3])
    flux = poloidal_flux_along_ray_line(
        *launch, distances, *angles, FIELD.polflux_cartesian
    )
    one_by_one = [
        poloidal_flux_along_ray_line(*launch, d, *angles, FIELD.polflux_cartesian)
        for d in distances
    ]
    assert flux.shape == distances.shape
    assert_allclose(flux, one_by_one, rtol=1e-12)
    # and the points are the ones `ray_line` gives
    X, Y, Z = ray_line(*launch, distances, *angles)
    assert_allclose(flux, FIELD.polflux_cartesian(X, Y, Z), rtol=1e-12)


def test_ray_line_distance_is_in_metres_and_named():
    """The argument is the distance along the line, so the points are that
    far from the launch position; it is passed as `distance_along_line`"""
    launch = np.array([1.9, 0.1, 0.05])
    points = ray_line(
        *launch,
        distance_along_line=np.array([0.3, 0.7]),
        poloidal_launch_angle_deg_Torbeam=4.0,
        toroidal_launch_angle_deg_Torbeam=2.0,
    )
    assert_allclose(
        np.linalg.norm(points.T - launch, axis=1), [0.3, 0.7], rtol=1e-12
    )


# ------------------------------------------ #204: Hamiltonian assignment


def constant(value):
    return lambda q, K: value


@pytest.mark.parametrize("H_val", [-0.5, 0.5])
def test_assign_hamiltonians_warns_for_a_large_H_of_either_sign(caplog, H_val):
    q, K = np.zeros(3), np.zeros(3)
    with caplog.at_level(logging.WARNING, logger="scotty.hamiltonian"):
        assign_hamiltonians(1, constant(H_val), constant(1e-9), q, K)
    assert "may not be selected correctly" in caplog.text


def test_assign_hamiltonians_is_quiet_when_H_other_is_larger(caplog):
    """|H| = 0.5 is below |H_other| = 1: the other mode is further from its
    dispersion relation, so the mode is right. rc1 compared signed values
    (0.5 > -1) and warned"""
    q, K = np.zeros(3), np.zeros(3)
    with caplog.at_level(logging.WARNING, logger="scotty.hamiltonian"):
        H, H_other = assign_hamiltonians(-1, constant(-1.0), constant(0.5), q, K)
    assert caplog.text == ""
    assert H(q, K) == 0.5 and H_other(q, K) == -1.0


# ------------------------------------- #204: 3D flux surfaces, cylindrical


class FakeFigure:
    def __init__(self):
        self.traces = []

    def add_trace(self, trace):
        self.traces.append(trace)

    def update_layout(self, **kwargs):
        pass


@pytest.mark.parametrize("use_rho", [False, True])
def test_plot_3d_flux_surfaces_of_a_cylindrical_field(monkeypatch, use_rho):
    """It called `field.poloidal_flux`, which no cylindrical field has. plotly
    is stubbed out, so that the test checks the flux given to it"""
    monkeypatch.setattr(scotty.plotting, "pgo", SimpleNamespace(Isosurface=dict))
    fig = scotty.plotting.plot_3d_flux_surfaces(
        FIELD,
        xlims=(1.0, 2.0, 11),
        ylims=(-0.2, 0.2, 5),
        zlims=(-0.4, 0.4, 9),
        existing_fig=FakeFigure(),
        use_rho=use_rho,
    )
    (trace,) = fig.traces
    x, y, z = trace["x"], trace["y"], trace["z"]
    expected = FIELD.polflux(np.sqrt(x**2 + y**2), 0, z)
    expected = np.sqrt(expected) if use_rho else expected
    assert x.size > 0
    assert_allclose(trace["value"], expected, rtol=1e-12)
