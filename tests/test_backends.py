"""Tests for backend equivalence and fault-tolerance estimation.

Backend agreement is a correctness gate, not a nicety: if two simulators
disagree on the same circuit, one is wrong, and any benchmark number built on
it is meaningless.
"""

import numpy as np
import pytest

from qfb.backends import CircuitSpec, CirqBackend, PennyLaneBackend, available_backends, cross_check
from qfb.noise import (
    SURFACE_CODE_THRESHOLD,
    estimate_resources,
    logical_error_rate,
    physical_qubits,
    required_distance,
    zero_noise_extrapolation,
)

import os

# Path to the quantum_os package, if present. Override with QFB_QUANTUM_OS_PATH;
# these tests skip when it is not available, so the suite passes anywhere.
QUANTUM_OS_PATH = os.environ.get(
    "QFB_QUANTUM_OS_PATH",
    os.path.expanduser("~/Advanced-State-Of-The-Art-Quantum-Supercomputer"),
)


class TestCircuitSpec:
    def test_rejects_unknown_gate(self):
        with pytest.raises(ValueError, match="unsupported gate"):
            CircuitSpec(2).add("toffoli", (0, 1))

    def test_rejects_out_of_range_qubit(self):
        with pytest.raises(ValueError, match="outside"):
            CircuitSpec(2).h(5)

    def test_hardware_efficient_gate_count(self):
        n, layers = 4, 3
        spec = CircuitSpec(n).hardware_efficient(np.zeros(n * layers), layers=layers)
        # Per layer: n rotations + (n-1) CNOTs.
        assert len(spec.gates) == layers * (n + (n - 1))


class TestBackendEquivalence:
    @pytest.fixture(scope="class")
    def backends(self):
        b = available_backends()
        if len(b) < 2:
            pytest.skip("need at least two backends to compare")
        return b

    def test_bell_state_matches_theory(self, backends):
        spec = CircuitSpec(2).h(0).cnot(0, 1)
        for name, backend in backends.items():
            probs = backend.probabilities(spec)
            assert np.allclose(probs, [0.5, 0, 0, 0.5], atol=1e-6), f"{name} got {probs}"

    def test_backends_agree_on_parametrized_circuit(self, backends):
        spec = CircuitSpec(3).hardware_efficient(np.linspace(0.1, 2.0, 6), layers=2)
        results = [b.probabilities(spec) for b in backends.values()]
        for other in results[1:]:
            assert np.allclose(results[0], other, atol=1e-6)

    def test_probabilities_normalized(self, backends):
        spec = CircuitSpec(3).hardware_efficient(np.linspace(0.3, 1.9, 6), layers=2)
        for name, backend in backends.items():
            assert backend.probabilities(spec).sum() == pytest.approx(1.0, abs=1e-6)

    def test_cross_check_reports_agreement(self, backends):
        assert cross_check(backends)["agree"] is True


class TestQuantumOSIntegration:
    """The quantum_os backends cannot execute universal circuits on their own --
    convert_from_universal raises NotImplementedError. The adapter supplies that
    conversion, so these confirm the integration actually works."""

    @pytest.fixture(scope="class")
    def qos(self):
        import os

        if not os.path.isdir(QUANTUM_OS_PATH):
            pytest.skip("quantum_os repository not present")
        backends = available_backends(QUANTUM_OS_PATH)
        backend = backends.get("quantum_os:cirq")
        if backend is None:
            pytest.skip("quantum_os backend unavailable")
        return backend

    def test_executes_bell_state(self, qos):
        probs = qos.probabilities(CircuitSpec(2).h(0).cnot(0, 1))
        assert np.allclose(probs, [0.5, 0, 0, 0.5], atol=1e-6)

    def test_agrees_with_pennylane(self, qos):
        spec = CircuitSpec(3).hardware_efficient(np.linspace(0.2, 1.6, 6), layers=2)
        assert np.allclose(qos.probabilities(spec), PennyLaneBackend().probabilities(spec), atol=1e-6)


class TestSurfaceCodeEstimation:
    def test_error_rate_falls_with_distance(self):
        p = 1e-3
        rates = [logical_error_rate(d, p) for d in (3, 5, 7, 9)]
        assert all(a > b for a, b in zip(rates, rates[1:])), rates

    def test_above_threshold_is_uncorrectable(self):
        assert logical_error_rate(5, SURFACE_CODE_THRESHOLD * 2) == 1.0
        assert required_distance(1e-9, SURFACE_CODE_THRESHOLD * 2) is None

    def test_rejects_even_or_small_distance(self):
        for d in (2, 4, 1):
            with pytest.raises(ValueError):
                logical_error_rate(d, 1e-3)

    def test_lower_target_needs_higher_distance(self):
        p = 1e-3
        assert required_distance(1e-4, p) <= required_distance(1e-12, p)

    def test_physical_qubit_count_scales_quadratically(self):
        # Rotated surface code: ~2d^2 - 1 physical qubits per logical qubit.
        assert physical_qubits(1, 5) == 2 * 25 - 1
        assert physical_qubits(4, 5) == 4 * (2 * 25 - 1)

    def test_noisier_hardware_costs_more(self):
        noisy = estimate_resources(12, 69, p_phys=3e-3, success_probability=0.5)
        clean = estimate_resources(12, 69, p_phys=1e-4, success_probability=0.5)
        assert noisy.feasible and clean.feasible
        assert noisy.physical_qubits >= clean.physical_qubits


class TestZeroNoiseExtrapolation:
    def test_recovers_linear_zero_noise_value(self):
        # A noiseless value of 1.0 decaying linearly in the noise scale.
        assert zero_noise_extrapolation(lambda s: 1.0 - 0.1 * s, (1.0, 2.0, 3.0)) == pytest.approx(1.0, abs=1e-9)

    def test_recovers_quadratic_zero_noise_value(self):
        f = lambda s: 0.8 - 0.05 * s + 0.01 * s**2
        assert zero_noise_extrapolation(f, (1.0, 2.0, 3.0)) == pytest.approx(0.8, abs=1e-9)

    def test_requires_two_scales(self):
        with pytest.raises(ValueError):
            zero_noise_extrapolation(lambda s: 1.0, (1.0,))
