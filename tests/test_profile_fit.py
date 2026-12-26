import numpy as np
import pytest
from scotty.profile_fit import (
    QuadraticFit,
    TanhFit,
    PolynomialFit,
    StefanikovaFit,
    SmoothingSplineFit,
    find_kinks,
    profile_fit,
)

# Parameters for profile fits
CENTRAL_DENSITY = 2.0
LCFS = 1.0


@pytest.fixture(scope="module")
def ne_dat(tmp_path_factory):
    filename = tmp_path_factory.getbasetemp() / "ne.dat"
    rho = np.linspace(0, 1, 11)
    density = rho**2

    with open(filename, "w") as f:
        f.write(f"{len(rho)}\n")
        np.savetxt(f, np.column_stack((rho, density)), fmt="%.7e")

    return rho, density, filename


@pytest.mark.parametrize(
    "fit",
    [
        pytest.param(QuadraticFit(LCFS, CENTRAL_DENSITY), id="QuadraticFit"),
        pytest.param(TanhFit(LCFS, CENTRAL_DENSITY, -CENTRAL_DENSITY), id="TanhFit"),
        pytest.param(
            PolynomialFit(LCFS, -3.1, 3.3, -1.55, CENTRAL_DENSITY), id="PolynomialFit"
        ),
        pytest.param(
            StefanikovaFit(LCFS, CENTRAL_DENSITY, 1.0, 1.2, 1.0, 1.1, 0.8, 0.3, 0.9),
            id="StefanikovaFit",
        ),
        pytest.param(
            SmoothingSplineFit(
                LCFS, np.linspace(0, 1, 10), np.linspace(CENTRAL_DENSITY, 0.0, 10)
            ),
            id="SmoothingSplineFit",
        ),
    ],
)
def test_profile_fit(fit):
    # Not all fitting functions capture the density on the axis very well
    assert np.isclose(fit(0), CENTRAL_DENSITY, atol=0.1), "Axis"
    assert fit(LCFS + 0.1) == 0.0, "Outside"

    density = fit(np.linspace(0, LCFS, 10))
    assert np.all(density[:-1] > density[1:]), "Monotonically decreasing"


def test_spline_fit_from_file(ne_dat):
    rho, density, filename = ne_dat
    fit = SmoothingSplineFit.from_dat_file(1.0, filename)
    assert np.allclose(density, fit(rho**2))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_make_profile_fit(ne_dat):
    fit = profile_fit("quadratic", LCFS, [CENTRAL_DENSITY])
    assert isinstance(fit, QuadraticFit)

    fit = profile_fit(None, LCFS, [CENTRAL_DENSITY, LCFS])
    assert isinstance(fit, QuadraticFit)

    _, _, filename = ne_dat
    fit = profile_fit(None, LCFS, [filename, 5, 0], filename=filename)
    assert isinstance(fit, SmoothingSplineFit)


def test_polynomial_fit_repr():
    # The coefficients are numbers, so repr must convert them to strings
    fit = PolynomialFit(1.0, -4.0, 2.0, 3.5)
    assert repr(fit) == "PolynomialFit(1.0, -4.0, 2.0, 3.5)"


def _parabola(psi):
    return 4.0 * (1.0 - psi**2)


def _bump(psi):
    """Flat at 0.5 and at 1"""
    return 3.0 * (1.0 - psi) ** 2 * (4.0 * psi - 1.0)


def _spline(start, end, order=3, values=_parabola, points=41):
    psi = np.linspace(start, end, points)
    return SmoothingSplineFit(1.0, psi, values(psi), order)


@pytest.mark.parametrize(
    "fit, kinks",
    [
        (QuadraticFit(1.0, 4.0), [1.0]),
        # 4 (1 - psi), clipped at zero from 1 to the zero point, 1.2
        (PolynomialFit(1.2, -4.0, 4.0), [1.0]),
        # 4 (1 - psi)^3 starts smoothly
        (PolynomialFit(1.2, -4.0, 12.0, -12.0, 4.0), []),
        (PolynomialFit(1.0, 0.0), []),
        # 40 (psi - 0.5) (psi - 0.7), clipped at zero between the two
        (PolynomialFit(1.0, 40.0, -48.0, 14.0), [0.5, 0.7, 1.0]),
        # Held at its end value to the zero point, where it jumps to zero
        (_spline(0.0, 0.9), [0.9, 1.0]),
        (_spline(0.5, 1.0), [0.5, 1.0]),
        (_spline(0.5, 1.0, values=_bump), []),
        (_spline(0.0, 1.0, order=2), [1.0]),
        (_spline(0.0, 1.0, order=1, points=5), [0.25, 0.5, 0.75, 1.0]),
        # So many knots that the gradient hardly jumps at each
        (_spline(0.0, 1.0, order=1, points=10001), np.linspace(0.0, 1.0, 10001)[1:]),
    ],
    ids=[
        "quadratic",
        "clipped",
        "smooth-start",
        "zero",
        "clipped-band",
        "data-end",
        "data-start",
        "flat-data-ends",
        "order-2",
        "order-1",
        "order-1-fine",
    ],
)
def test_find_kinks(fit, kinks):
    with np.errstate(divide="raise", invalid="raise"):
        found = find_kinks(fit)
    # Where a profile is clipped is found to the threshold for "zero", 1e-10
    np.testing.assert_allclose(found, kinks, atol=1e-8)
