"""Tests of the normalised frequencies and the relativistic electron mass in
`scotty.fun_general`, each against an answer worked independently of Scotty.

Notation: Ω is the launch (probe) angular frequency; Ω_pe and Ω_ce are the
electron plasma and cyclotron angular frequencies; Ω_L, Ω_R and Ω_UH are the
left-hand cut-off, right-hand cut-off and upper hybrid angular frequencies.
Scotty returns each of these divided by Ω. n_e is in 10^19 m^-3 and T_e in keV
in Scotty's arguments.

Item 1, `find_normalised_plasma_ang_freq` (Ω_pe/Ω):
  - test_plasma_freq_is_one_at_O_mode_cutoff_density: at the cut-off density
    n_c = ε₀ m_e Ω²/e², worked by hand, Ω_pe²/Ω² = 1 (at 30 and 72.5 GHz).
  - test_plasma_freq_matches_NRL_formulary: f_pe = 8.98 √(n_e [m^-3]) Hz
    (NRL Plasma Formulary, 3 significant figures), e.g. 28.4 GHz at 10^19 m^-3.
  - test_plasma_freq_squared_is_linear_in_density_and_inverse_Omega_squared:
    Ω_pe²/Ω² ∝ n_e (including n_e = 0) and ∝ 1/Ω².
Item 2, `find_normalised_angular_freqs` ([Ω_pe, Ω_ce, Ω_L, Ω_R, Ω_UH] / Ω):
  - test_cyclotron_freq_is_one_at_resonance_and_matches_NRL: Ω_ce/Ω = 1 at
    f = eB/(2π m_e) worked by hand; f_ce = 28.0 GHz/T (NRL, 3 figures).
  - test_cutoffs_zero_Stix_R_L_S: Stix's R(Ω_R) = 0, L(Ω_L) = 0 and
    S(Ω_UH) = 0, with Ω_UH² = Ω_pe² + Ω_ce² (Stix, Waves in Plasmas, 1992,
    §1-2 eqs. (19)-(21); §1-5 eq. (44) for the cut-offs R = 0 and L = 0, and
    eq. (45), tan²θ = -P/S, for S = 0 at θ = π/2; electrons only, Stix's
    signed Ω_e = -Ω_ce). Equivalently Mazzucato 1992 eq. (1),
    Ω_pe²/Ω² + α Ω_ce/Ω = 1 with α = +1 (R) and -1 (L). Ω_pe and Ω_ce are
    computed here from constants, with the relativistic mass of item 3 when
    a temperature is passed. The cut-offs are not compared with a
    relativistic dispersion relation: Scotty's correction only raises the
    electron mass in the cold-plasma formulas, without the finite-Larmor-radius
    terms of a relativistic dielectric tensor, so its cut-offs differ from the
    relativistic ones by a known limit of the model, not a bug.
  - test_cutoff_ordering: Ω_L < Ω_pe and Ω_R > Ω_UH > max(Ω_pe, Ω_ce) for
    n_e > 0; at n_e = 0, Ω_L = 0 and Ω_R = Ω_UH = Ω_ce.
Item 3, `find_electron_mass`:
  - test_mass_matches_first_order_expansion_of_Mazzucato_eq_2: the expansion
    m (1 + 5/(2μ)) = m (1 + 2.5 T_e/(m c²)) of Mazzucato 1992 (Phys. Fluids B
    4, 3460) eq. (2), m_e = m (1 + 5/μ)^{1/2}, μ = m c²/T_e, with m c² from
    scipy.constants.
  - test_mass_expansion_vs_exact_Mazzucato_eq_2_is_known_limit: the
    expansion against the exact eq. (2), as a documented limit only: they
    agree to 10^-6 at 0.1 keV; at 20 keV the expansion is above the exact
    form by about 0.40 % (asserted between 0.3 % and 0.5 %). This is the
    model's known approximation, not an error.
  - test_mass_without_temperature_is_rest_mass: temperature=None and T_e = 0
    both give scipy.constants.m_e exactly.
  - test_mass_enters_frequencies: with a temperature, Ω_pe/Ω scales as
    m_e^{-1/2} and Ω_ce/Ω as m_e^{-1}, with m_e from the expansion above.

No Scotty run and no machine data: every test is a closed form.
"""

import numpy as np
import pytest
from scipy import constants

from scotty.fun_general import (
    find_electron_mass,
    find_normalised_angular_freqs,
    find_normalised_gyro_ang_freq,
    find_normalised_plasma_ang_freq,
)

# Rest energy m c² in keV, from scipy.constants (510.999 keV)
MC2_KEV = constants.m_e * constants.c**2 / constants.e / 1e3


def two_pi_f(f_hz):
    return 2 * np.pi * f_hz


def mass_first_order(T_e_keV):
    """m (1 + 2.5 T_e/(m c²)): first-order expansion of Mazzucato eq. (2)."""
    return constants.m_e * (1 + 2.5 * np.asarray(T_e_keV, dtype=float) / MC2_KEV)


def mass_exact(T_e_keV):
    """m (1 + 5/μ)^{1/2}, μ = m c²/T_e: Mazzucato 1992 eq. (2)."""
    return constants.m_e * np.sqrt(1 + 5 * np.asarray(T_e_keV, dtype=float) / MC2_KEV)


def Omega_pe_by_hand(n_e_m3, m_e):
    """Ω_pe = (n_e e²/(ε₀ m_e))^{1/2}, n_e in m^-3."""
    return np.sqrt(n_e_m3 * constants.e**2 / (constants.epsilon_0 * m_e))


def Omega_ce_by_hand(B, m_e):
    """Ω_ce = e B/m_e (unsigned)."""
    return constants.e * B / m_e


# --------------------------------------------------------------------------
# Item 1: Ω_pe/Ω
# --------------------------------------------------------------------------


@pytest.mark.parametrize("f_GHz", [30.0, 72.5])
def test_plasma_freq_is_one_at_O_mode_cutoff_density(f_GHz):
    """At n_c = ε₀ m_e Ω²/e², Ω_pe²/Ω² = 1.

    Tolerance 1e-13: round-off of a handful of floating-point operations.
    Catches a wrong unit factor (10**20 for 10**19 gives Ω_pe²/Ω² = 10). It
    can't see a dropped square root (1 either way); the NRL and scaling tests
    below catch that.
    """
    Omega = two_pi_f(f_GHz * 1e9)
    n_c_m3 = constants.epsilon_0 * constants.m_e * Omega**2 / constants.e**2
    Omega_pe_over_Omega = find_normalised_plasma_ang_freq(Omega, n_c_m3 / 1e19)
    assert Omega_pe_over_Omega**2 == pytest.approx(1.0, rel=1e-13, abs=0)


@pytest.mark.parametrize("n_e_m3", [1e17, 1e19, 3.7e19, 1e21])
def test_plasma_freq_matches_NRL_formulary(n_e_m3):
    """f_pe = 8.98 × 10³ √(n_e [cm^-3]) Hz = 8.98 √(n_e [m^-3]) Hz.

    The formulary gives 8.98 to 3 significant figures, so the coefficient
    f_pe/√n_e from Scotty must lie within half a unit of the last figure,
    0.005, of 8.98 (the exact value is 8.9787). At n_e = 10^19 m^-3 this is
    f_pe = 28.4 GHz. Catches 10**20 for 10**19 (coefficient ×√10 = 28.4) and
    a dropped square root (the coefficient then varies as √n_e and is far
    from 8.98 at every density here).
    """
    Omega = two_pi_f(50e9)  # any launch frequency; it cancels
    Omega_pe_over_Omega = find_normalised_plasma_ang_freq(Omega, n_e_m3 / 1e19)
    f_pe = Omega_pe_over_Omega * Omega / (2 * np.pi)
    assert f_pe / np.sqrt(n_e_m3) == pytest.approx(8.98, abs=0.005)
    if n_e_m3 == 1e19:
        assert f_pe / 1e9 == pytest.approx(28.4, abs=0.05)


def test_plasma_freq_squared_is_linear_in_density_and_inverse_Omega_squared():
    """Ω_pe²/Ω² = n_e e²/(ε₀ m_e Ω²): linear in n_e, through 0, and in 1/Ω².

    Checked as Ω_pe²/Ω² · Ω²/n_e being the same constant e²/(ε₀ m_e) × 10^19
    (computed here from constants) across an array of densities and of
    launch frequencies; tolerance 1e-13 for round-off. n_e = 0 must give 0
    exactly. Catches a dropped square root (the product then varies as n_e
    and as 1/Ω²) and 10**20 for 10**19 (constant 10× too large).
    """
    n_e = np.array([0.0, 0.01, 0.3, 1.0, 4.0, 25.0])  # 10^19 m^-3
    expected_constant = constants.e**2 * 1e19 / (constants.epsilon_0 * constants.m_e)
    for f_GHz in (20.0, 55.0, 140.0):
        Omega = two_pi_f(f_GHz * 1e9)
        Omega_pe_over_Omega = find_normalised_plasma_ang_freq(Omega, n_e)
        assert Omega_pe_over_Omega[0] == 0.0
        product = Omega_pe_over_Omega[1:] ** 2 * Omega**2 / n_e[1:]
        np.testing.assert_allclose(product, expected_constant, rtol=1e-13, atol=0)


# --------------------------------------------------------------------------
# Item 2: Ω_ce/Ω and the cut-offs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("B", [0.5, 1.0, 2.4])
def test_cyclotron_freq_is_one_at_resonance_and_matches_NRL(B):
    """Ω_ce/Ω = 1 at f = eB/(2π m_e); and f_ce = 28.0 GHz/T (NRL).

    The first to 1e-13 (round-off). The second to half a unit of the
    formulary's third figure, 0.05 GHz/T (exact 27.992 GHz/T).
    """
    f_res = constants.e * B / (2 * np.pi * constants.m_e)
    Omega = two_pi_f(f_res)
    Omega_ce_over_Omega = find_normalised_angular_freqs(Omega, B, 1.0)[1]
    assert Omega_ce_over_Omega == pytest.approx(1.0, rel=1e-13, abs=0)

    Omega = two_pi_f(60e9)
    Omega_ce_over_Omega = find_normalised_angular_freqs(Omega, B, 1.0)[1]
    f_ce_per_tesla = Omega_ce_over_Omega * Omega / (2 * np.pi) / B
    assert f_ce_per_tesla / 1e9 == pytest.approx(28.0, abs=0.05)


# (launch frequency in GHz, |B| in T, n_e in 10^19 m^-3, T_e in keV or None)
CUTOFF_CASES = [
    (55.0, 1.0, 1.0, None),
    (72.5, 2.5, 4.0, None),
    (30.0, 0.5, 0.2, None),
    (140.0, 5.0, 10.0, None),
    (55.0, 1.0, 1.0, 5.0),
    (90.0, 2.0, 3.0, 15.0),
    (72.5, 2.5, np.array([0.05, 0.5, 2.0, 8.0]), np.array([0.1, 1.0, 8.0, 20.0])),
]


def _cutoff_case(f_GHz, B, n_e, T_e):
    """Scotty's normalised frequencies, and Ω, Ω_pe and Ω_ce worked by hand."""
    Omega = two_pi_f(f_GHz * 1e9)
    m_e = constants.m_e if T_e is None else mass_first_order(T_e)
    Omega_pe = Omega_pe_by_hand(np.asarray(n_e) * 1e19, m_e)
    Omega_ce = Omega_ce_by_hand(B, m_e)
    scotty_freqs = find_normalised_angular_freqs(Omega, B, n_e, T_e)
    return Omega, Omega_pe, Omega_ce, scotty_freqs


@pytest.mark.parametrize("f_GHz, B, n_e, T_e", CUTOFF_CASES)
def test_cutoffs_zero_Stix_R_L_S(f_GHz, B, n_e, T_e):
    """Stix's R, L and S vanish at Scotty's Ω_R, Ω_L and Ω_UH.

    With Ω' = Ω × (Scotty's normalised frequency):
      R(Ω') = 1 - Ω_pe²/(Ω'(Ω' - Ω_ce)) = 0 at Ω' = Ω_R,
      L(Ω') = 1 - Ω_pe²/(Ω'(Ω' + Ω_ce)) = 0 at Ω' = Ω_L,
      S(Ω') = 1 - Ω_pe²/(Ω'² - Ω_ce²)   = 0 at Ω' = Ω_UH,
    and Ω_UH² = Ω_pe² + Ω_ce², with Ω_pe and Ω_ce from constants (and from
    the first-order relativistic mass when T_e is given).

    Tolerances: R, L, S are differences of order-one numbers, so 1e-10 abs
    allows round-off with a margin, including the cancellation in Scotty's
    Ω_L = (-Ω_ce + √(Ω_ce² + 4Ω_pe²))/2 when Ω_pe ≪ Ω_ce (the smallest
    Ω_L/Ω_ce here is about 0.01, so the relative round-off is ~1e-14).
    When T_e is given, Scotty's mass factor uses 4.892e-3 rounded from
    2.5/(m c²) = 4.8924e-3: a relative difference in m_e of up to 1e-5
    (item 3), so Ω_pe² and Ω_ce move by up to 1e-5 relative and R, L, S by
    about as much; the tolerance is then 3e-5. The errors this would catch (Ω_ce sign
    swapped between Ω_L and Ω_R, or 2 for the 4 under the root) move R, L
    by order one.
    """
    Omega, Omega_pe, Omega_ce, scotty_freqs = _cutoff_case(f_GHz, B, n_e, T_e)
    _, _, w_L, w_R, w_UH = scotty_freqs
    Omega_L, Omega_R, Omega_UH = Omega * w_L, Omega * w_R, Omega * w_UH
    tol = 1e-10 if T_e is None else 3e-5

    R = 1 - Omega_pe**2 / (Omega_R * (Omega_R - Omega_ce))
    L = 1 - Omega_pe**2 / (Omega_L * (Omega_L + Omega_ce))
    S = 1 - Omega_pe**2 / (Omega_UH**2 - Omega_ce**2)
    np.testing.assert_allclose(R, 0, atol=tol, err_msg="Stix R(Ω_R) != 0")
    np.testing.assert_allclose(L, 0, atol=tol, err_msg="Stix L(Ω_L) != 0")
    np.testing.assert_allclose(S, 0, atol=tol, err_msg="Stix S(Ω_UH) != 0")
    np.testing.assert_allclose(
        Omega_UH**2 / (Omega_pe**2 + Omega_ce**2), 1, rtol=max(tol, 1e-13)
    )


@pytest.mark.parametrize("f_GHz, B, n_e, T_e", CUTOFF_CASES)
def test_cutoff_ordering(f_GHz, B, n_e, T_e):
    """For n_e > 0: Ω_L < Ω_pe and Ω_R > Ω_UH > max(Ω_pe, Ω_ce).

    These follow from the cold-plasma cut-offs and need no tolerance: the
    inequalities are strict, and the smallest gap here (Ω_UH above Ω_ce at
    n_e = 0.05, B = 2.5 T, 72.5 GHz) is 0.4 %, far above round-off.
    """
    _, _, _, (w_pe, w_ce, w_L, w_R, w_UH) = _cutoff_case(f_GHz, B, n_e, T_e)
    assert np.all(w_L < w_pe)
    assert np.all(w_R > w_UH)
    assert np.all(w_UH > np.maximum(w_pe, w_ce))
    assert np.all(w_L > 0)


def test_cutoffs_at_zero_density():
    """At n_e = 0: Ω_pe = 0, Ω_L = 0 and Ω_R = Ω_UH = Ω_ce (exactly up to
    round-off, 1e-14)."""
    w_pe, w_ce, w_L, w_R, w_UH = find_normalised_angular_freqs(two_pi_f(55e9), 1.5, 0.0)
    assert w_pe == 0.0
    assert w_L == pytest.approx(0.0, abs=1e-14)
    assert w_R == pytest.approx(w_ce, rel=1e-14)
    assert w_UH == pytest.approx(w_ce, rel=1e-14)


# --------------------------------------------------------------------------
# Item 3: the relativistic mass
# --------------------------------------------------------------------------

TEMPERATURES_KEV = np.array([0.0, 0.1, 1.0, 5.0, 10.0, 20.0])


def test_mass_matches_first_order_expansion_of_Mazzucato_eq_2():
    """m_e = m (1 + 2.5 T_e/(m c²)), the first-order expansion of Mazzucato
    eq. (2), with m c² = 510.999 keV from scipy.constants.

    Scotty writes the coefficient 2.5/(m c²) = 4.892378e-3 keV^-1 rounded to
    4.892e-3, i.e. to 4 significant figures: the rounding error is at most
    half a unit of the last figure, 5e-7 keV^-1, so the factor
    m_e/m may differ by at most 5e-7 × T_e (1e-5 at 20 keV; the actual
    difference is 3.8e-7 × T_e). Using 2.0 for 2.5 (3.914e-3) changes the
    factor by 2e-2 at 20 keV.
    """
    factor_scotty = find_electron_mass(TEMPERATURES_KEV) / constants.m_e
    factor_expected = mass_first_order(TEMPERATURES_KEV) / constants.m_e
    rounding_bound = 5e-7 * TEMPERATURES_KEV + 1e-15
    assert np.all(np.abs(factor_scotty - factor_expected) <= rounding_bound)
    # scalar input gives the same
    assert find_electron_mass(20.0) / constants.m_e == pytest.approx(
        1 + 2.5 * 20.0 / MC2_KEV, abs=1e-5
    )


def test_mass_expansion_vs_exact_Mazzucato_eq_2_is_known_limit():
    """A documented limit, not a test of correctness against the exact form.

    Mazzucato's eq. (2), m_e = m (1 + 5/μ)^{1/2} with μ = m c²/T_e, is what
    Scotty expands to first order in 1/μ. The expansion drops +(5/μ)²/8 and
    higher terms, so it lies above the exact form by about
    (5/μ)²/8 ≈ 0.40 % at 20 keV (5/μ = 0.196). That is the model's known
    approximation, not an error in Scotty. At 0.1 keV the two agree to
    1.2e-7, inside 1e-6.
    """
    excess_0p1 = find_electron_mass(0.1) / mass_exact(0.1) - 1
    assert abs(excess_0p1) < 1e-6
    excess_20 = find_electron_mass(20.0) / mass_exact(20.0) - 1
    assert 3e-3 < excess_20 < 5e-3


def test_mass_without_temperature_is_rest_mass():
    """temperature=None, and T_e = 0, give scipy.constants.m_e exactly."""
    assert find_electron_mass() == constants.m_e
    assert find_electron_mass(None) == constants.m_e
    assert find_electron_mass(0.0) == constants.m_e
    np.testing.assert_array_equal(
        find_electron_mass(np.zeros(3)), np.full(3, constants.m_e)
    )


@pytest.mark.parametrize("T_e", [1.0, 10.0, 20.0])
def test_mass_enters_frequencies(T_e):
    """With a temperature, Ω_pe/Ω ∝ m_e^{-1/2} and Ω_ce/Ω ∝ m_e^{-1}, both
    through `find_normalised_angular_freqs` and the two single functions.

    The ratio to the T_e = None value is compared with (m/m_e)^{1/2} and
    m/m_e, m_e from the first-order expansion computed here. Tolerance 1e-5
    relative: the rounding of 4.892e-3 (see above) at up to 20 keV. Catches a
    temperature not passed on to `find_electron_mass` in either function
    (ratio 1 instead of 1/1.098 at 20 keV, 1/1.0049 at 1 keV).
    """
    Omega, B, n_e = two_pi_f(72.5e9), 2.0, 3.0
    mass_ratio = constants.m_e / mass_first_order(T_e)

    cold = find_normalised_angular_freqs(Omega, B, n_e)
    hot = find_normalised_angular_freqs(Omega, B, n_e, T_e)
    assert hot[0] / cold[0] == pytest.approx(np.sqrt(mass_ratio), rel=1e-5)
    assert hot[1] / cold[1] == pytest.approx(mass_ratio, rel=1e-5)

    assert find_normalised_plasma_ang_freq(Omega, n_e, T_e) / (
        find_normalised_plasma_ang_freq(Omega, n_e)
    ) == pytest.approx(np.sqrt(mass_ratio), rel=1e-5)
    assert find_normalised_gyro_ang_freq(Omega, B, T_e) / (
        find_normalised_gyro_ang_freq(Omega, B)
    ) == pytest.approx(mass_ratio, rel=1e-5)
