"""Tests for the long-pulse physics models.

These check that the models reproduce the qualitative facts that make
long-pulse operation hard, since a model that got these backwards would be
worse than no model at all.
"""

import numpy as np
import pytest

from qfb.longpulse import (
    DIVERTOR_LIMIT_MW_M2,
    ELM_LIMIT_MJ_M2,
    MACHINES,
    bootstrap_fraction,
    bootstrap_is_extrapolated,
    current_drive_power,
    divertor_load,
    elm_load,
    impurity_radiation,
    plasma_resistance,
    poloidal_beta,
    pulse_length,
    scrape_off_layer_width,
    tungsten_cooling_rate,
)

ITER = MACHINES["ITER"]
EAST = MACHINES["EAST"]


class TestMachineDefinitions:
    def test_all_machines_have_valid_geometry(self):
        for key, m in MACHINES.items():
            assert m.shape.valid, key
            assert m.volume > 0 and m.aspect_ratio > 1

    def test_iter_volume_is_realistic(self):
        assert ITER.volume == pytest.approx(840, rel=0.05)

    def test_deuterium_machines_are_labelled(self):
        """EAST, KSTAR and WEST run deuterium and produce negligible fusion power."""
        for key in ("EAST", "KSTAR", "WEST"):
            assert MACHINES[key].fuel == "D-D"


class TestCurrentDrive:
    def test_bootstrap_rises_with_pressure(self):
        low = bootstrap_fraction(ITER, 5e19, 5.0)
        high = bootstrap_fraction(ITER, 1e20, 15.0)
        assert high > low

    def test_bootstrap_favours_tight_aspect_ratio(self):
        """f_bs ~ sqrt(eps): compact machines self-drive more current."""
        assert bootstrap_fraction(EAST, 5e19, 5.0) > bootstrap_fraction(ITER, 5e19, 5.0)

    def test_bootstrap_never_exceeds_unity(self):
        assert bootstrap_fraction(EAST, 1e21, 30.0) <= 1.0

    def test_validity_flag_trips_at_high_beta_p(self):
        assert bootstrap_is_extrapolated(EAST, 1e20, 15.0) is True
        assert bootstrap_is_extrapolated(ITER, 1e19, 2.0) is False

    def test_resistance_falls_with_temperature(self):
        """eta ~ T^-1.5: hot plasmas burn volt-seconds slowly."""
        assert plasma_resistance(ITER, 15.0) < plasma_resistance(ITER, 3.0)

    def test_current_drive_power_rises_with_density(self):
        """gamma_CD ~ 1/n: current drive is hardest where fusion works best."""
        assert current_drive_power(ITER, 2e20, 0.4) > current_drive_power(ITER, 1e20, 0.4)

    def test_no_driven_current_costs_no_power(self):
        assert current_drive_power(ITER, 1e20, 0.0) == 0.0


class TestPulseLength:
    def test_inductive_pulse_is_finite(self):
        p = pulse_length(ITER, 5e19, 5.0, driven_fraction=0.0)
        assert not p.steady_state and 0 < p.pulse_length_s < 1e5
        assert "flux" in p.limiting_factor

    def test_non_inductive_current_gives_steady_state(self):
        """The whole point: drive all the current and flux stops limiting."""
        p = pulse_length(ITER, 5e19, 5.0, driven_fraction=1.0)
        assert p.steady_state and np.isinf(p.pulse_length_s)
        assert "divertor" in p.limiting_factor

    def test_more_current_drive_lengthens_the_pulse(self):
        short = pulse_length(ITER, 5e19, 5.0, driven_fraction=0.0)
        long = pulse_length(ITER, 5e19, 5.0, driven_fraction=0.4)
        assert long.pulse_length_s > short.pulse_length_s

    def test_larger_flux_swing_lengthens_the_pulse(self):
        import copy

        big = copy.deepcopy(ITER)
        big.flux_swing_Wb *= 2
        assert (
            pulse_length(big, 5e19, 5.0).pulse_length_s
            > pulse_length(ITER, 5e19, 5.0).pulse_length_s
        )

    def test_startup_flux_is_charged_before_flat_top(self):
        p = pulse_length(ITER, 5e19, 5.0)
        assert p.flux_startup_Wb > 0
        assert p.flux_startup_Wb < p.flux_available_Wb


class TestDivertor:
    def test_lambda_q_is_millimetric(self):
        """The Eich scaling gives a strip of order a millimetre wide."""
        lam_mm = scrape_off_layer_width(ITER) * 1000
        assert 0.1 < lam_mm < 5.0

    def test_lambda_q_shrinks_as_plasma_current_rises(self):
        """The heat channel narrows on bigger machines, rather than widening.

        lambda_q ~ B_pol^-1.19, and B_pol rises with plasma current, so ITER at
        15 MA has a *narrower* strip than EAST at 1 MA -- roughly 4-5x narrower.
        A reactor therefore drives far more power through less area, which is
        why divertor exhaust gets harder with scale instead of easier. This
        test previously asserted the widths were comparable; the model was
        right and that expectation was wrong.
        """
        ratio = scrape_off_layer_width(ITER) / scrape_off_layer_width(EAST)
        assert ratio < 0.5, f"expected ITER's channel to be narrower, got {ratio:.3f}"
        assert MACHINES["ITER"].poloidal_field() > MACHINES["EAST"].poloidal_field()

    def test_reactor_exhaust_exceeds_material_limits(self):
        """The documented showstopper: unmitigated reactor exhaust melts tungsten."""
        d = divertor_load(ITER, 473.0, 321.0, radiative_fraction=0.5)
        assert not d.within_limit
        assert d.q_peak_MW_m2 > DIVERTOR_LIMIT_MW_M2

    def test_radiation_reduces_the_load(self):
        low = divertor_load(ITER, 473, 321, radiative_fraction=0.2)
        high = divertor_load(ITER, 473, 321, radiative_fraction=0.9)
        assert high.q_peak_MW_m2 < low.q_peak_MW_m2

    def test_required_radiative_fraction_is_severe(self):
        d = divertor_load(ITER, 473.0, 321.0)
        assert d.required_radiative_fraction > 0.8


class TestImpurities:
    def test_tungsten_radiates_across_reactor_temperatures(self):
        """Tungsten never fully strips, so it keeps radiating -- unlike low-Z."""
        for T in (1.0, 5.0, 15.0):
            assert tungsten_cooling_rate(T) > 1e-32

    def test_radiated_power_scales_with_concentration(self):
        a = impurity_radiation(ITER, 1e20, 15.0, 1e-5, 700.0)
        b = impurity_radiation(ITER, 1e20, 15.0, 1e-4, 700.0)
        assert b.P_radiated_MW == pytest.approx(10 * a.P_radiated_MW, rel=1e-6)

    def test_enough_tungsten_causes_collapse(self):
        assert impurity_radiation(ITER, 1e20, 15.0, 1e-2, 700.0).collapse

    def test_trace_tungsten_is_sustainable(self):
        assert not impurity_radiation(ITER, 1e20, 15.0, 1e-6, 700.0).collapse

    def test_dilution_scales_with_charge_state(self):
        s = impurity_radiation(ITER, 1e20, 15.0, 1e-4, 700.0, Z_tungsten=50)
        assert s.fuel_dilution == pytest.approx(50 * 1e-4)


class TestELMs:
    def test_unmitigated_reactor_elms_damage_the_divertor(self):
        """ITER-scale Type-I ELMs need mitigation; this is well established."""
        e = elm_load(ITER, 600.0, 400.0, wetted_area_m2=2.0)
        assert not e.within_limit
        assert e.mitigation_factor_required > 5

    def test_energy_per_elm_scales_with_stored_energy(self):
        small = elm_load(ITER, 100.0, 400.0, wetted_area_m2=2.0)
        big = elm_load(ITER, 600.0, 400.0, wetted_area_m2=2.0)
        assert big.energy_per_elm_MJ > small.energy_per_elm_MJ

    def test_smaller_elms_are_more_frequent(self):
        """Fixed power through smaller bursts means more of them."""
        big = elm_load(ITER, 600.0, 400.0, elm_energy_fraction=0.2, wetted_area_m2=2.0)
        small = elm_load(ITER, 600.0, 400.0, elm_energy_fraction=0.02, wetted_area_m2=2.0)
        assert small.frequency_Hz > big.frequency_Hz

    def test_tiny_elms_are_tolerable(self):
        e = elm_load(ITER, 600.0, 400.0, elm_energy_fraction=0.001, wetted_area_m2=20.0)
        assert e.energy_density_MJ_m2 < ELM_LIMIT_MJ_M2
