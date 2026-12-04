"""Convergence of the localisation pieces loc_b and loc_m and of Psi.

loc_b (``filterfun_b``, the beam piece) and loc_m (``filterfun_m``, the mismatch
piece) depend on Psi, the beam solver's most delicate output. These tests pin
how the three converge in the solver tolerances, and how little they depend on
the finite-difference steps, so that a change to the solver or the derivatives
that makes them worse fails here. They do not check values against a reference
file: the golden tests do that.

The case is the DBS_synthetic preset, O-mode, steered toroidally by 10 degrees
so that the mismatch matters. A size is max |a - ref| / max |ref| along the
beam, on a common grid of beam path length (Psi: over all components, real and
imaginary parts, scaled by the largest). Measured 2026-12-04 against rtol 1e-6:
at the default rtol 1e-4, loc_b 2.5e-4, loc_m 6.5e-4, Psi 4.7e-4; these are 48
to 49 times smaller than at rtol 1e-3; steps 10 times coarser in q and 4 times
in K move the three by 1.3e-5 to 3.2e-5.

The diffrax solves (JAX derivatives, ``solver_method="diffrax"``) have their
own bounds, on their errors rather than on the ratio of the loose to the default (the ratio measures the step
controller, and the PI controller's loose run is the more accurate). Measured
2026-11-30 against their own rtol 1e-6: at the default rtol, loc_b 1.5e-4,
loc_m 5.8e-5, Psi 2.9e-4; at rtol 1e-3, 9.8e-4, 3.0e-3 and 5.7e-3; and their
reference is within 3.6e-5 of SciPy's.
"""

from scotty.beam_me_up import beam_me_up
from scotty.init_bruv import get_parameters_for_Scotty

import numpy as np
import pytest

# (rtol, atol). The reference is the tightest: 1e-6 is close enough to 1e-7 for
# these bounds and faster
TOLERANCES = {
    "loose": (1e-3, 1e-6),
    "default": (1e-4, 1e-7),
    "reference": (1e-6, 1e-9),
}
# v3's default spatial steps (10 times v4's), and 4 times the default wavevector
# steps (0.1 in both v3 and v4)
COARSE_FD = dict(
    delta_R=-1e-4, delta_Z=1e-4, delta_K_R=0.4, delta_K_zeta=0.4, delta_K_Z=0.4
)


def _run(folder, **overrides):
    kwargs_dict = get_parameters_for_Scotty("DBS_synthetic")
    kwargs_dict.update(
        toroidal_launch_angle_Torbeam=10.0,
        mode_flag=1,
        figure_flag=False,
        output_path=folder,
    )
    kwargs_dict.update(overrides)
    output = beam_me_up(**kwargs_dict)
    dbs = output["diagnostics/dbs"]
    return {
        "length": dbs["beam_path_length"].values,
        "loc_b": dbs["filterfun_b"].values,
        "loc_m": dbs["filterfun_m"].values,
        "Psi": output["solver"]["Psi_3D_output_labframe_cartesian"].values,
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    result = {
        name: _run(tmp_path_factory.mktemp(name), rtol=rtol, atol=atol)
        for name, (rtol, atol) in TOLERANCES.items()
    }
    rtol, atol = TOLERANCES["reference"]
    result["coarse_fd"] = _run(
        tmp_path_factory.mktemp("coarse_fd"), rtol=rtol, atol=atol, **COARSE_FD
    )
    return result


def _size(run, reference, name):
    """max |run - reference| / max |reference| of one quantity, on the overlap
    of the two beam paths"""
    start = max(run["length"][0], reference["length"][0])
    end = min(run["length"][-1], reference["length"][-1])
    grid = np.linspace(start, end, 2001)

    def on_grid(r):
        values = r[name].reshape(len(r["length"]), -1)
        return np.stack(
            [
                np.interp(grid, r["length"], part(values[:, j]))
                for j in range(values.shape[1])
                for part in (np.real, np.imag)
            ]
        )

    a, b = on_grid(run), on_grid(reference)
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_default_tolerance_is_converged(runs, name):
    """At the default rtol, loc_b, loc_m and Psi are within 2e-3 of the
    reference (measured 2.5e-4 to 6.5e-4)"""
    assert _size(runs["default"], runs["reference"], name) < 2e-3


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_tightening_the_tolerance_converges(runs, name):
    """Tightening rtol from 1e-3 to 1e-4 shrinks the difference from the
    reference by more than 10 (measured 48 to 49). A solver that stops
    converging, or noise above the step error, fails this"""
    loose = _size(runs["loose"], runs["reference"], name)
    default = _size(runs["default"], runs["reference"], name)
    assert default < loose / 10


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_insensitive_to_finite_difference_steps(runs, name):
    """With the solver converged, coarser finite-difference steps move loc_b,
    loc_m and Psi by under 3e-4 (measured up to 3.2e-5), far below the solver
    error at the default rtol"""
    assert _size(runs["coarse_fd"], runs["reference"], name) < 3e-4


DIFFRAX = dict(derivative_method="jax", solver_method="diffrax")


@pytest.fixture(scope="module")
def diffrax_runs(tmp_path_factory, runs):
    pytest.importorskip("jax")
    pytest.importorskip("diffrax")
    result = {
        name: _run(
            tmp_path_factory.mktemp(f"diffrax_{name}"), rtol=rtol, atol=atol, **DIFFRAX
        )
        for name, (rtol, atol) in TOLERANCES.items()
    }
    result["scipy_reference"] = runs["reference"]
    return result


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_diffrax_default_tolerance_is_converged(diffrax_runs, name):
    """The diffrax solves at the default rtol are within 2e-3 of their own
    reference (measured 5.8e-5 to 2.9e-4), as the SciPy solves are"""
    assert _size(diffrax_runs["default"], diffrax_runs["reference"], name) < 2e-3


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_diffrax_loose_tolerance_error_bounded(diffrax_runs, name):
    """The diffrax solves at rtol 1e-3 are within 2e-2 of their own reference
    (measured 9.8e-4 to 5.7e-3). This catches only an error grown well above
    the measured one; `test_diffrax_tightening_shrinks_the_error` checks that
    the error falls with rtol"""
    assert _size(diffrax_runs["loose"], diffrax_runs["reference"], name) < 2e-2


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_diffrax_tightening_shrinks_the_error(diffrax_runs, name):
    """Tightening rtol from 1e-3 to 1e-4 shrinks the diffrax solves' error by
    more than 2 (measured 6.5 for loc_b, 52 for loc_m, 20 for Psi). The bound
    is weak on purpose, since the ratio measures the step controller: it only
    fails a controller that ignores rtol"""
    loose = _size(diffrax_runs["loose"], diffrax_runs["reference"], name)
    default = _size(diffrax_runs["default"], diffrax_runs["reference"], name)
    assert default < loose / 2


@pytest.mark.parametrize("name", ["loc_b", "loc_m", "Psi"])
def test_diffrax_reference_matches_scipy(diffrax_runs, name):
    """Converged, the diffrax solves with JAX derivatives and the SciPy solves
    with finite differences agree to under 3e-4 (measured 1.5e-5 to 3.6e-5),
    the bound on the finite-difference steps' effect above"""
    assert (
        _size(diffrax_runs["reference"], diffrax_runs["scipy_reference"], name) < 3e-4
    )
