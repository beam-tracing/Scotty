r"""The ray curvature :math:`\boldsymbol{\kappa}` (``analysis.py``) and the
backscattered wavenumber :math:`k_{\perp,1}` (``diagnostics/dbs.py``), each
against an answer that does not come from Scotty.

Equation numbers are those of V. H. Hall-Chen, F. I. Parra and J. C.
Hillesheim, "Beam model of Doppler backscattering", Plasma Phys. Control.
Fusion 64, 095002 (2022), checked against the PDF.

The ray curvature, against the linear layer
-------------------------------------------

Eq. (112) defines :math:`\boldsymbol{\kappa} = g^{-1} d\hat{\mathbf{g}}/d\tau`
(:math:`= d\hat{\mathbf{g}}/dl`, appendix A). In a vacuum
:math:`\boldsymbol{\kappa} = 0`, which would hide a wrong normalisation, so the
test uses the 2D linear layer (``linear_layer_case`` in ``analytic_cases.py``),
where the ray is a parabola. There, for the O-mode with
:math:`\mathbf{K} \perp \mathbf{B}`,
:math:`H = K^2 / K_0^2 - 1 + X / L`, so

.. math::
    \mathbf{g} = \frac{d\mathbf{q}}{d\tau} = \frac{2 \mathbf{K}}{K_0^2},
    \qquad
    \frac{d\mathbf{K}}{d\tau} = -\frac{\hat{\mathbf{X}}}{L},

and :math:`\hat{\mathbf{g}} = \hat{\mathbf{K}}`, :math:`g = 2 K / K_0^2`.
Differentiating a unit vector,
:math:`d\hat{\mathbf{g}}/d\tau = g^{-1} (\mathbb{1} - \hat{\mathbf{g}}
\hat{\mathbf{g}}) \cdot d\mathbf{g}/d\tau`, and
:math:`d\mathbf{g}/d\tau = -2 \hat{\mathbf{X}} / (K_0^2 L)`, so

.. math::
    \boldsymbol{\kappa} = \frac{1}{g^2} (\mathbb{1} - \hat{\mathbf{g}}
    \hat{\mathbf{g}}) \cdot \frac{d\mathbf{g}}{d\tau}
    = -\frac{K_0^2}{2 L K^2} (\mathbb{1} - \hat{\mathbf{g}} \hat{\mathbf{g}})
    \cdot \hat{\mathbf{X}},

pointing to lower density. At the turning point :math:`\mathbf{K} = K_Y
\hat{\mathbf{Y}}`, and :math:`|\boldsymbol{\kappa}| = K_0^2 / (2 L K_Y^2)`.
The test evaluates this with the analytic
:math:`\mathbf{K}(\tau) = \mathbf{K}(0) - \tau \hat{\mathbf{X}} / L` at
Scotty's output :math:`\tau` and compares it with Scotty's
``ray_curvature_kappa``, and checks :math:`\boldsymbol{\kappa} \cdot
\hat{\mathbf{g}} = 0`.

Tolerance. Scotty takes :math:`d\hat{\mathbf{g}}/d\tau` with ``np.gradient``
on the output grid (step :math:`h`). Near the turning point
:math:`\tau_t`, the direction of :math:`\mathbf{K}` turns on the scale
:math:`L K_Y`; with :math:`u = (\tau - \tau_t) / (L K_Y)` its angle :math:`\phi`
has :math:`d\phi/du = 1 / (1 + u^2)`. The central difference is wrong by
:math:`(h^2/6)\, d^3\hat{\mathbf{g}}/d\tau^3`, whose part normal to
:math:`\hat{\mathbf{g}}` is :math:`\phi''' - \phi'^3` and whose part along
:math:`\hat{\mathbf{g}}` is :math:`-3 \phi' \phi''`. Relative to
:math:`|\boldsymbol{\kappa}|` the error is then at most
:math:`h_u^2 / 2` (at :math:`u = 0`), with :math:`h_u = h / (L K_Y)`, and the
part along :math:`\hat{\mathbf{g}}` at most :math:`0.33\, h_u^2`. At the two
end points ``np.gradient`` is one-sided, wrong by
:math:`(h/2)\, d^2\hat{\mathbf{g}}/d\tau^2`, a relative error
:math:`(h_u / 2) \sqrt{4 u^2 + 1} / (1 + u^2)` at :math:`u = \cot a_0` (the
edge). The tolerances
are twice these leading-order estimates (the extra point Scotty adds at the
cut-off makes the steps there uneven, and the next order is not included);
for :math:`a_0 = 10°`, :math:`h_u = 0.057`, so the interior tolerance is
:math:`3.2 \times 10^{-3}` and the end-point one :math:`2.0 \times 10^{-2}`.
The ray itself is exact to :math:`2 \times 10^{-11}` (``test_linear_layer.py``),
far below these.

:math:`k_{\perp,1}`, against the Bragg condition
------------------------------------------------

Scotty computes :math:`k_{\perp,1} = -2 K \cos(\theta + \theta_m) / \cos\theta`.
The independent answer is the Bragg condition, eq. (148),
:math:`k_{\perp,1} \cos\theta = -2 K_g`, with :math:`K_g = \mathbf{K} \cdot
\hat{\mathbf{g}}` (appendix A, after (A.11): :math:`\mathbf{K} = K_g
\hat{\mathbf{g}} + \mathbf{K}_w`). The test takes :math:`\mathbf{K}` and
:math:`\hat{\mathbf{g}}` from the saved vectors, and computes
:math:`\cos\theta = \hat{\mathbf{g}} \cdot \hat{\mathbf{u}}_1` itself, eqs.
(104) and (107), with :math:`\hat{\mathbf{u}}_1 = (\hat{\mathbf{b}} \times
\hat{\mathbf{g}}) \times \hat{\mathbf{b}} / |\ldots|` from the saved
:math:`\hat{\mathbf{b}}`. None of Scotty's saved angles is used, so the test
checks the whole of (148), Scotty's ``/ cos_theta`` included; with Scotty's
own ``cos_theta`` that factor would cancel. The tolerance, :math:`10^{-12}`
of :math:`2 \max K`, is round-off in the products and the
``arcsin``/``cos`` of Scotty's angles.

At :math:`\theta = \theta_m = 0` the formula is :math:`-2K` and cannot see a
wrong angle, so the case is ``steered_circular_case`` (``circular_case``
steered 3° toroidally, B_T_axis = +1 T as in ``circular_case``), where both
angles are nonzero. The test computes :math:`\theta` ((106)-(108)) and
:math:`\theta_m` ((109)) itself, checks (142),
:math:`K_g = K \cos(\theta + \theta_m)`, with them (so the angles follow the
paper's signs, figure 6), and asserts that the two errors Scotty's formula
could hide, :math:`\cos(\theta - \theta_m)` for :math:`\cos(\theta +
\theta_m)` and the ``/ cos_theta`` dropped, change :math:`k_{\perp,1}
\cos\theta` by at least :math:`10^4` times the tolerance on this ray.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest

from scotty.beam_me_up import beam_me_up

from analytic_cases import linear_layer_case, steered_circular_case

##################################################
# The ray curvature in the linear layer
##################################################

# The linear layer of linear_layer_case (its docstring): K0 = 2200 m^-1,
# K0 L = 1600
K0 = 2200.0
L = 1600 / K0
LAUNCH_DEG = 10.0


def analytic_kappa(K):
    """kappa = -K0^2 / (2 L K^2) (1 - g_hat g_hat) . X_hat, for K of shape
    (N, 3), with g_hat = K_hat (module notes)"""
    K_squared = np.sum(K**2, axis=1)
    g_hat = K / np.sqrt(K_squared)[:, None]
    X_hat = np.array([1.0, 0.0, 0.0])
    perpendicular = X_hat[None] - g_hat * g_hat[:, :1]  # (1 - g_hat g_hat) . X_hat
    return -(K0**2) / (2 * L * K_squared)[:, None] * perpendicular


def analytic_K(tau, K_launch):
    """K(tau) = K(0) - tau X_hat / L, tau counted from the launch"""
    K = np.tile(np.asarray(K_launch, dtype=float), (len(tau), 1))
    K[:, 0] -= tau / L
    return K


@pytest.fixture(scope="module")
def layer(tmp_path_factory):
    kwargs = linear_layer_case(str(tmp_path_factory.mktemp("layer")) + "/", LAUNCH_DEG)
    dt = beam_me_up(**kwargs)
    return {
        "kwargs": kwargs,
        "tau": dt["solver"]["tau"].values,
        "K": dt["solver"]["K_output_cartesian"].values,
        "kappa": dt["beam"]["ray_curvature_kappa"].values,
        "g_hat": dt["beam"]["g_hat_cartesian"].values,
    }


def test_analytic_kappa_is_the_derivative_of_g_hat():
    """The closed form against a fine central difference of g_hat = K_hat of
    the analytic ray, divided by g = 2 K / K0^2, and its value at the turning
    point. With a step of 1e-2 in tau (h_u = 3.6e-5 in units of L K_Y) the
    truncation (~h_u^2 / 2 = 6e-10, relative) and the round-off
    (~1e-16 / h_u = 3e-12) are both below 1e-8"""
    a0 = np.deg2rad(LAUNCH_DEG)
    K_edge = K0 * np.array([np.cos(a0), np.sin(a0), 0.0])
    tau = np.linspace(0, 2 * K0 * L * np.cos(a0), 41)
    step = 1e-2

    def g_hat(t):
        K = analytic_K(t, K_edge)
        return K / np.linalg.norm(K, axis=1)[:, None]

    K = analytic_K(tau, K_edge)
    g = 2 * np.linalg.norm(K, axis=1) / K0**2
    difference = (g_hat(tau + step) - g_hat(tau - step)) / (2 * step) / g[:, None]
    expected = analytic_kappa(K)
    assert_allclose(difference, expected, rtol=0, atol=1e-8 * np.abs(expected).max())

    # The turning point, K = K_Y Y_hat: kappa = -K0^2 / (2 L K_Y^2) X_hat
    K_Y = K0 * np.sin(a0)
    turning = analytic_kappa(np.array([[0.0, K_Y, 0.0]]))[0]
    assert_allclose(turning, [-(K0**2) / (2 * L * K_Y**2), 0, 0], rtol=1e-14)


def curvature_tolerances(tau):
    """(interior, end points): twice the leading-order error of np.gradient,
    relative to |kappa| (module notes)"""
    a0 = np.deg2rad(LAUNCH_DEG)
    # The output step, in units of L K_Y. The grid is uniform except at the
    # cut-off point Scotty inserts, so the median spacing is the uniform step
    h_u = np.median(np.diff(tau)) / (L * K0 * np.sin(a0))
    u_edge = 1 / np.tan(a0)
    end = (h_u / 2) * np.sqrt(4 * u_edge**2 + 1) / (1 + u_edge**2)
    return 2 * h_u**2 / 2, 2 * end


def test_ray_curvature_kappa_in_linear_layer(layer):
    """Scotty's kappa against the closed form, point by point, relative to
    |kappa| there; the two end points with their own (one-sided) tolerance"""
    K_launch = layer["kwargs"]["plasmaLaunch_K_cartesian"]
    # The case is the documented layer: H = K^2 / K0^2 - 1 + X / L = 0 at launch
    q_launch = layer["kwargs"]["launch_position"]
    assert abs(np.sum(K_launch**2) / K0**2 - 1 + q_launch[0] / L) < 1e-12
    # Scotty's ray is the analytic one (2e-11 in test_linear_layer.py)
    expected_K = analytic_K(layer["tau"], K_launch)
    assert_allclose(layer["K"], expected_K, rtol=0, atol=1e-9 * K0)

    expected = analytic_kappa(expected_K)
    kappa = layer["kappa"]
    error = np.linalg.norm(kappa - expected, axis=1) / np.linalg.norm(expected, axis=1)
    interior, ends = curvature_tolerances(layer["tau"])
    assert error[1:-1].max() < interior, (error[1:-1].max(), interior)
    assert error[[0, -1]].max() < ends, (error[[0, -1]], ends)
    # Towards lower density
    assert np.all(kappa[:, 0] < 0)


def test_ray_curvature_perpendicular_to_g_hat(layer):
    """kappa . g_hat = 0 (g_hat is a unit vector), to the order of the
    finite difference, relative to |kappa|"""
    kappa, g_hat = layer["kappa"], layer["g_hat"]
    ratio = np.abs(np.einsum("ti,ti->t", kappa, g_hat)) / np.linalg.norm(kappa, axis=1)
    interior, ends = curvature_tolerances(layer["tau"])
    assert ratio[1:-1].max() < interior, ratio[1:-1].max()
    assert ratio[[0, -1]].max() < ends, ratio[[0, -1]]


##################################################
# k_perp,1 and the Bragg condition
##################################################

TOROIDAL_DEG = 3.0
TOL_BRAGG = 1e-12  # of 2 max|K|: round-off


def unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


@pytest.fixture(scope="module")
def steered(tmp_path_factory):
    kwargs = steered_circular_case(
        str(tmp_path_factory.mktemp("steered")) + "/", +1, TOROIDAL_DEG
    )
    dt = beam_me_up(**kwargs)
    K = dt["solver"]["K_output_cartesian"].values
    g_hat = dt["beam"]["g_hat_cartesian"].values
    b_hat = dt["beam"]["b_hat_cartesian"].values
    # The paper's angles, from the saved b_hat, g_hat and K alone
    u1_hat = unit(np.cross(np.cross(b_hat, g_hat), b_hat))  # (104)
    y_hat = unit(np.cross(b_hat, g_hat))  # (105)
    x_hat = unit(np.cross(y_hat, g_hat))  # (106)
    cos_theta = np.einsum("ti,ti->t", g_hat, u1_hat)  # (107)
    sin_theta = -np.einsum("ti,ti->t", x_hat, u1_hat)  # (108)
    K_magnitude = np.linalg.norm(K, axis=1)
    sin_theta_m = np.einsum("ti,ti->t", K, b_hat) / K_magnitude  # (109)
    return {
        "K": K,
        "K_magnitude": K_magnitude,
        "K_g": np.einsum("ti,ti->t", K, g_hat),
        "theta": np.arctan2(sin_theta, cos_theta),
        "cos_theta": cos_theta,
        "theta_m": np.arcsin(sin_theta_m),
        "k_perp1": dt["diagnostics/dbs"]["k_perp1_bs"].values,
    }


def test_steered_case_sees_the_angles(steered):
    """K_g = K cos(theta + theta_m), (142), with the angles computed here (K is
    in the plane of b_hat and g_hat for any cold-plasma mode, since
    g = dH/dK lies in the span of K and b_hat); and theta,
    theta_m are large enough that cos(theta - theta_m), or dropping
    / cos(theta), would change k_perp,1 cos(theta) by >= 1e4 * TOL_BRAGG"""
    s = steered
    K, theta, theta_m = s["K_magnitude"], s["theta"], s["theta_m"]
    scale = 2 * K.max()
    assert_allclose(
        2 * s["K_g"], 2 * K * np.cos(theta + theta_m), rtol=0, atol=TOL_BRAGG * scale
    )
    assert np.abs(theta).max() > np.deg2rad(1.0)
    assert np.abs(theta_m).max() > np.deg2rad(3.0)
    plant_sign = np.abs(2 * K * (np.cos(theta + theta_m) - np.cos(theta - theta_m)))
    plant_cos = np.abs(2 * K * np.cos(theta + theta_m) * (1 - s["cos_theta"]))
    assert plant_sign.max() / scale > 1e4 * TOL_BRAGG
    assert plant_cos.max() / scale > 1e4 * TOL_BRAGG


def test_k_perp1_bragg_condition(steered):
    """k_perp,1 cos(theta) = -2 K . g_hat, eq. (148), at every point, with
    cos(theta) = g_hat . u1_hat computed here, (104) and (107)"""
    s = steered
    assert_allclose(
        s["k_perp1"] * s["cos_theta"],
        -2 * s["K_g"],
        rtol=0,
        atol=TOL_BRAGG * 2 * s["K_magnitude"].max(),
    )
