"""Tests for the plasma safety governor.

Two things are checked: that the physics formulas are right, and that the
governor is genuinely non-blocking by default. The second matters as much as
the first -- the governor is a diagnostic that annotates candidates, and it
must never silently constrain an optimizer's search.
"""

import numpy as np
import pytest

from qfb.physics import PlasmaShape
from qfb.safety import (
    FusionSafetyGovernor,
    SafetyLevel,
    TokamakLimits,
    ZoneStatus,
    cylindrical_q,
    greenwald_density,
    normalized_beta,
    q95,
)

NOMINAL = PlasmaShape(R0=1.2665, a=0.4237, kappa=1.3613, delta=0.2701)
BT = 1.5791
IP = 2.0e5


class TestPlasmaPhysicsFormulas:
    def test_cylindrical_q_matches_hand_calculation(self):
        # q_cyl = 2*pi*a^2*B / (mu0 * R0 * Ip)
        mu0 = 4e-7 * np.pi
        expected = 2 * np.pi * NOMINAL.a**2 * BT / (mu0 * NOMINAL.R0 * IP)
        assert cylindrical_q(NOMINAL, BT, IP) == pytest.approx(expected, rel=1e-9)

    def test_shaping_raises_q95_above_cylindrical(self):
        # Elongation and triangularity both increase q95 -- a main reason
        # tokamaks are shaped at all.
        assert q95(NOMINAL, BT, IP) > cylindrical_q(NOMINAL, BT, IP)

    def test_elongation_increases_q95(self):
        round_plasma = PlasmaShape(R0=1.27, a=0.42, kappa=1.0, delta=0.0)
        tall_plasma = PlasmaShape(R0=1.27, a=0.42, kappa=2.0, delta=0.0)
        assert q95(tall_plasma, BT, IP) > q95(round_plasma, BT, IP)

    def test_higher_current_lowers_q95(self):
        # q ~ 1/Ip: raising plasma current pushes toward the kink limit.
        assert q95(NOMINAL, BT, 4e5) < q95(NOMINAL, BT, 2e5)

    def test_greenwald_scales_with_current_over_area(self):
        # n_G = Ip[MA] / (pi a^2)
        assert greenwald_density(NOMINAL, IP) == pytest.approx(
            (IP / 1e6) / (np.pi * NOMINAL.a**2), rel=1e-9
        )
        assert greenwald_density(NOMINAL, 4e5) > greenwald_density(NOMINAL, 2e5)

    def test_beta_n_rises_with_pressure(self):
        assert normalized_beta(NOMINAL, BT, IP, 600.0) > normalized_beta(NOMINAL, BT, IP, 300.0)

    def test_degenerate_shape_gives_zero_not_crash(self):
        degenerate = PlasmaShape(R0=0.0, a=0.0, kappa=0.0, delta=0.0)
        assert cylindrical_q(degenerate, BT, IP) == 0.0
        assert greenwald_density(degenerate, IP) == 0.0

    def test_nominal_equilibrium_is_well_inside_limits(self):
        """Sanity check on the actual benchmark equilibrium."""
        assert q95(NOMINAL, BT, IP) > 2.0
        assert normalized_beta(NOMINAL, BT, IP, 300.0) < 3.0


class TestGovernorIsNonBlocking:
    """Default mode must annotate without ever rejecting a candidate."""

    @pytest.fixture
    def wild(self):
        return PlasmaShape(R0=1.27, a=0.42, kappa=3.5, delta=0.27)

    def test_extreme_candidate_is_not_blocked(self, wild):
        gov = FusionSafetyGovernor()  # diagnostic by default
        state = gov.vet(
            np.array([9e5, 9e5, -9e5, -9e5]), wild, BT, IP,
            pressure_avg=3e4, line_averaged_density=5.0,
        )
        assert state.safe is True, "default governor must never block a candidate"

    def test_extreme_candidate_is_still_flagged(self, wild):
        gov = FusionSafetyGovernor()
        state = gov.vet(
            np.array([9e5, 9e5, -9e5, -9e5]), wild, BT, IP,
            pressure_avg=3e4, line_averaged_density=5.0,
        )
        assert state.overall_level == SafetyLevel.EMERGENCY
        assert len(state.violations) >= 4
        kinds = " ".join(v.description for v in state.violations)
        assert "elongation" in kinds and "beta_N" in kinds and "Greenwald" in kinds

    def test_enforce_mode_does_block(self, wild):
        gov = FusionSafetyGovernor(enforce=True)
        state = gov.vet(np.array([9e5] * 4), wild, BT, IP, pressure_avg=3e4)
        assert state.safe is False

    def test_nominal_equilibrium_is_clean(self):
        gov = FusionSafetyGovernor(enforce=True)
        state = gov.vet(
            np.array([1.5e5, 6.2e4, -9.9e4, -5.7e4]), NOMINAL, BT, IP,
            pressure_avg=300.0, line_averaged_density=0.2,
        )
        assert state.safe and state.overall_level == SafetyLevel.NOMINAL


class TestZoneBehaviour:
    def test_nonconverged_equilibrium_is_emergency(self):
        gov = FusionSafetyGovernor()
        invalid = PlasmaShape(np.nan, np.nan, np.nan, np.nan, valid=False)
        state = gov.vet(np.array([1e5] * 4), invalid, BT, IP)
        assert state.overall_level == SafetyLevel.EMERGENCY
        assert any("not confined" in v.description for v in state.violations)

    def test_coil_current_limit_flags_each_offending_coil(self):
        gov = FusionSafetyGovernor()
        state = gov.vet(np.array([9e5, 1e4, -9e5, 1e4]), NOMINAL, BT, IP)
        zone1 = [v for v in state.violations if v.zone == 1]
        assert len(zone1) == 2

    def test_q95_below_kink_limit_is_emergency(self):
        # Very high plasma current drives q95 under 2.
        gov = FusionSafetyGovernor()
        state = gov.vet(np.array([1e5] * 4), NOMINAL, BT, 5e6)
        assert any("kink limit" in v.description for v in state.violations)
        assert state.overall_level == SafetyLevel.EMERGENCY

    def test_violations_record_measured_and_limit(self):
        gov = FusionSafetyGovernor()
        state = gov.vet(np.array([9e5] * 4), NOMINAL, BT, IP)
        v = state.violations[0]
        assert v.measured_value is not None and v.limit_value is not None
        assert v.action_taken != ""

    def test_custom_limits_are_respected(self):
        gov = FusionSafetyGovernor(limits=TokamakLimits(max_coil_current=1e4))
        state = gov.vet(np.array([2e4] * 4), NOMINAL, BT, IP)
        assert len(state.violations) >= 4

    def test_rejection_rate_tracks_history(self):
        gov = FusionSafetyGovernor(enforce=True)
        gov.vet(np.array([1.5e5, 6.2e4, -9.9e4, -5.7e4]), NOMINAL, BT, IP, pressure_avg=300.0)
        gov.vet(np.array([9e5] * 4), NOMINAL, BT, IP, pressure_avg=300.0)
        assert gov.rejection_rate == pytest.approx(0.5)
