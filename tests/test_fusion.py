"""Tests for the fusion performance model.

The reactivity and geometry are checked against published values, because a
0-D performance model that is quietly wrong would produce confident, plausible,
useless numbers -- the most dangerous failure mode this project has.
"""

import numpy as np
import pytest

from qfb.fusion import (
    E_ALPHA_MEV,
    E_DT_TOTAL_MEV,
    bremsstrahlung_power_density,
    confinement_time_ipb98,
    dt_reactivity,
    evaluate_performance,
    fusion_power_density,
    plasma_volume,
)
from qfb.physics import PlasmaShape

TEST_TOKAMAK = PlasmaShape(R0=1.2665, a=0.4237, kappa=1.3613, delta=0.2701)
ITER_LIKE = PlasmaShape(R0=6.2, a=2.0, kappa=1.7, delta=0.33)


class TestReactivity:
    @pytest.mark.parametrize(
        "T_keV,expected",
        [(10.0, 1.1e-22), (20.0, 4.2e-22), (64.0, 8.7e-22)],
    )
    def test_matches_published_values(self, T_keV, expected):
        """Bosch-Hale against literature D-T reactivities, within 10%."""
        assert float(dt_reactivity(T_keV)) == pytest.approx(expected, rel=0.10)

    def test_peaks_near_64_keV(self):
        temps = np.linspace(5, 100, 400)
        peak = temps[int(np.argmax(dt_reactivity(temps)))]
        assert 55 < peak < 75, f"D-T reactivity should peak near 64 keV, got {peak}"

    def test_rises_steeply_through_reactor_range(self):
        # Roughly quadratic in T between 5 and 15 keV -- why reactors run hot.
        assert float(dt_reactivity(15)) > 5 * float(dt_reactivity(5))

    def test_monotonic_below_peak(self):
        temps = np.linspace(2, 50, 60)
        rates = dt_reactivity(temps)
        assert np.all(np.diff(rates) > 0)


class TestGeometry:
    def test_iter_volume_matches_reality(self):
        # ITER's plasma volume is about 840 m^3.
        assert plasma_volume(ITER_LIKE) == pytest.approx(840, rel=0.05)

    def test_volume_formula(self):
        v = plasma_volume(TEST_TOKAMAK)
        expected = 2 * np.pi**2 * 1.2665 * 0.4237**2 * 1.3613
        assert v == pytest.approx(expected, rel=1e-9)

    def test_invalid_shape_has_zero_volume(self):
        assert plasma_volume(PlasmaShape(np.nan, np.nan, np.nan, np.nan, valid=False)) == 0.0


class TestPowerDensities:
    def test_fusion_power_scales_as_density_squared(self):
        p1 = fusion_power_density(1e20, 15.0)
        p2 = fusion_power_density(2e20, 15.0)
        assert p2 / p1 == pytest.approx(4.0, rel=1e-6)

    def test_bremsstrahlung_scales_as_sqrt_temperature(self):
        b1 = bremsstrahlung_power_density(1e20, 4.0)
        b2 = bremsstrahlung_power_density(1e20, 16.0)
        assert b2 / b1 == pytest.approx(2.0, rel=1e-6)

    def test_alpha_fraction_is_one_fifth(self):
        # 3.52 of 17.59 MeV stays with the alpha particle.
        assert E_ALPHA_MEV / E_DT_TOTAL_MEV == pytest.approx(0.2, abs=0.005)


class TestConfinementScaling:
    def test_larger_machine_confines_better(self):
        small = confinement_time_ipb98(TEST_TOKAMAK, 1.0, 5.0, 10.0, 20.0)
        big = confinement_time_ipb98(ITER_LIKE, 1.0, 5.0, 10.0, 20.0)
        assert big > small

    def test_higher_current_confines_better(self):
        low = confinement_time_ipb98(ITER_LIKE, 5.0, 5.3, 10.0, 50.0)
        high = confinement_time_ipb98(ITER_LIKE, 15.0, 5.3, 10.0, 50.0)
        assert high > low

    def test_more_heating_degrades_confinement(self):
        """P^-0.69: power degradation, one of the hardest facts in the field."""
        assert confinement_time_ipb98(ITER_LIKE, 15, 5.3, 10, 100) < confinement_time_ipb98(
            ITER_LIKE, 15, 5.3, 10, 50
        )


class TestPerformanceVerdicts:
    def test_small_machine_has_no_steady_state(self):
        """Our TestTokamak cannot hold a reactor-grade plasma.

        The power balance runs away rather than converging, and that runaway is
        the physical answer -- so tau_E and Q must not be reported as numbers.
        """
        p = evaluate_performance(TEST_TOKAMAK, 1e20, 15.0, 0.2, 1.579)
        assert p.converged is False
        assert p.breakeven is False and p.ignited is False
        assert "NO STEADY STATE" in p.report()

    def test_iter_scale_reaches_breakeven(self):
        p = evaluate_performance(ITER_LIKE, 1.0e20, 15.0, 15.0, 5.3)
        assert p.converged and p.breakeven and p.Q > 1.0

    def test_reported_fusion_power_is_reactor_scale(self):
        p = evaluate_performance(ITER_LIKE, 1.0e20, 15.0, 15.0, 5.3)
        assert 100 < p.P_fusion_MW < 5000

    def test_cold_plasma_produces_negligible_power(self):
        cold = evaluate_performance(ITER_LIKE, 1e20, 1.0, 15.0, 5.3)
        hot = evaluate_performance(ITER_LIKE, 1e20, 15.0, 15.0, 5.3)
        assert cold.P_fusion_MW < 0.01 * hot.P_fusion_MW

    def test_zero_volume_is_handled(self):
        invalid = PlasmaShape(np.nan, np.nan, np.nan, np.nan, valid=False)
        p = evaluate_performance(invalid, 1e20, 15.0, 15.0, 5.3)
        assert p.P_fusion_MW == 0.0 and not p.breakeven
