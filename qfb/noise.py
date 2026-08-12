"""Noise models, error mitigation, and fault-tolerance resource estimation.

Why this module exists, given that the benchmark runs noiseless:

The quantum optimizers here are evaluated on a perfect simulator with exact
probabilities -- the zero-noise, infinite-shot limit. That is deliberate, and it
has a consequence worth stating plainly:

    Perfect error correction's ceiling IS the noiseless case. If a quantum
    method loses at the noiseless limit, no amount of error correction can
    rescue it, because QEC only ever closes the gap between noisy hardware and
    that limit.

So this module does not try to improve the quantum optimizers. It answers two
different and more useful questions:

  1. How fast do these methods degrade under realistic hardware noise? That
     quantifies the distance between the idealized benchmark and a real device.
  2. What hardware would be required to run them fault-tolerantly at all?

The surface-code scaling law is adapted from
`quantum_os/error_correction/surface_codes.py`, whose analytical formula is
correct. (Its `decode_syndrome` advertises minimum-weight perfect matching but
implements a syndrome count, so it is not used here.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .backends import CircuitSpec

# Surface-code constants. Threshold ~1% is the standard circuit-level figure;
# the prefactor is the usual order-unity scaling constant.
SURFACE_CODE_THRESHOLD = 0.01
LOGICAL_ERROR_PREFACTOR = 0.1

# Representative physical two-qubit gate error rates on current hardware.
HARDWARE_ERROR_RATES = {
    "google-willow-2024": 3e-3,
    "ibm-heron-2024": 2e-3,
    "optimistic-future": 1e-4,
}


def logical_error_rate(distance: int, p_phys: float) -> float:
    """Surface-code logical error rate per logical operation.

        p_L ~ A * (p_phys / p_th) ** floor((d + 1) / 2)

    The exponent is the number of physical faults that must coincide to cause
    an undetected logical error. Above threshold the code stops helping, so the
    rate saturates at 1.
    """
    if distance < 3 or distance % 2 == 0:
        raise ValueError("surface-code distance must be an odd integer >= 3")
    if p_phys >= SURFACE_CODE_THRESHOLD:
        return 1.0
    exponent = (distance + 1) // 2
    return LOGICAL_ERROR_PREFACTOR * (p_phys / SURFACE_CODE_THRESHOLD) ** exponent


def required_distance(target_logical_error: float, p_phys: float, max_distance: int = 101) -> int | None:
    """Smallest odd distance meeting a target logical error rate."""
    if p_phys >= SURFACE_CODE_THRESHOLD:
        return None  # below threshold the code cannot help at any distance
    for d in range(3, max_distance + 1, 2):
        if logical_error_rate(d, p_phys) <= target_logical_error:
            return d
    return None


def physical_qubits(n_logical: int, distance: int) -> int:
    """Physical qubits for `n_logical` logical qubits in a rotated surface code.

    A rotated surface code of distance d uses d**2 data qubits and d**2 - 1
    ancillas, so roughly 2*d**2 physical qubits per logical qubit.
    """
    return int(n_logical * (2 * distance**2 - 1))


@dataclass
class ResourceEstimate:
    """Fault-tolerance requirements for one circuit on one hardware assumption."""

    circuit_qubits: int
    circuit_gates: int
    p_phys: float
    hardware: str
    distance: int | None
    physical_qubits: int | None
    logical_error: float | None
    feasible: bool

    def report(self) -> str:
        if not self.feasible:
            return (
                f"  {self.hardware:<22} p={self.p_phys:.0e}  "
                f"NOT CORRECTABLE (at or above the ~1% threshold)"
            )
        return (
            f"  {self.hardware:<22} p={self.p_phys:.0e}  d={self.distance:<3} "
            f"physical qubits={self.physical_qubits:>9,}  p_L={self.logical_error:.2e}"
        )


def estimate_resources(
    n_qubits: int,
    n_gates: int,
    p_phys: float,
    hardware: str = "custom",
    success_probability: float = 0.5,
) -> ResourceEstimate:
    """Estimate fault-tolerant cost of running a circuit to a target success rate.

    The whole circuit must succeed, so the per-operation logical error budget is
    divided across all gates.
    """
    target = (1.0 - success_probability) / max(n_gates, 1)
    d = required_distance(target, p_phys)
    if d is None:
        return ResourceEstimate(n_qubits, n_gates, p_phys, hardware, None, None, None, False)
    return ResourceEstimate(
        circuit_qubits=n_qubits,
        circuit_gates=n_gates,
        p_phys=p_phys,
        hardware=hardware,
        distance=d,
        physical_qubits=physical_qubits(n_qubits, d),
        logical_error=logical_error_rate(d, p_phys),
        feasible=True,
    )


def estimate_for_spec(spec: CircuitSpec, **kwargs) -> ResourceEstimate:
    return estimate_resources(spec.num_qubits, len(spec.gates), **kwargs)


class NoisyBackend:
    """Depolarizing-noise simulation via PennyLane's density-matrix device.

    Used to measure how quickly the quantum optimizers degrade on realistic
    hardware, which is the honest counterpart to the noiseless headline result.
    """

    def __init__(self, p_gate: float = 1e-3):
        self.p_gate = p_gate
        self.name = f"pennylane:default.mixed(p={p_gate:g})"
        try:
            import pennylane as qml

            self._qml = qml
        except Exception as exc:
            self._qml = None
            self._error = str(exc)

    def is_available(self) -> bool:
        return self._qml is not None

    def probabilities(self, spec: CircuitSpec) -> np.ndarray:
        qml = self._qml
        if qml is None:
            raise RuntimeError(f"PennyLane unavailable: {self._error}")
        dev = qml.device("default.mixed", wires=spec.num_qubits)

        @qml.qnode(dev)
        def circuit():
            for name, qubits, params in spec.gates:
                if name == "h": qml.Hadamard(wires=qubits[0])
                elif name == "x": qml.PauliX(wires=qubits[0])
                elif name == "y": qml.PauliY(wires=qubits[0])
                elif name == "z": qml.PauliZ(wires=qubits[0])
                elif name == "rx": qml.RX(params[0], wires=qubits[0])
                elif name == "ry": qml.RY(params[0], wires=qubits[0])
                elif name == "rz": qml.RZ(params[0], wires=qubits[0])
                elif name == "cnot": qml.CNOT(wires=list(qubits))
                elif name == "cz": qml.CZ(wires=list(qubits))
                # Depolarizing noise follows every gate, on each qubit it touched.
                for q in qubits:
                    qml.DepolarizingChannel(self.p_gate, wires=q)
            return qml.probs(wires=range(spec.num_qubits))

        return np.asarray(circuit(), dtype=float)


def zero_noise_extrapolation(
    observable_fn,
    scale_factors: tuple[float, ...] = (1.0, 2.0, 3.0),
    order: int | None = None,
) -> float:
    """Richardson extrapolation of an observable to the zero-noise limit.

    `observable_fn(scale)` must return the observable with noise amplified by
    `scale`. Fitting a polynomial in the noise scale and evaluating at zero
    estimates the noise-free value.

    This is error *mitigation*, not correction: it reduces bias in an expectation
    value at the cost of variance, and it does not restore lost quantum
    information. It cannot exceed the noiseless result -- which is precisely why
    it cannot change this benchmark's verdict.
    """
    scales = np.asarray(scale_factors, dtype=float)
    if scales.size < 2:
        raise ValueError("zero-noise extrapolation needs at least two scale factors")
    values = np.array([float(observable_fn(s)) for s in scales])
    deg = order if order is not None else scales.size - 1
    coeffs = np.polyfit(scales, values, deg)
    return float(np.polyval(coeffs, 0.0))


def hardware_report(spec: CircuitSpec, success_probability: float = 0.5) -> str:
    """Fault-tolerance requirements for a circuit across hardware assumptions."""
    lines = [
        f"circuit: {spec.num_qubits} qubits, {len(spec.gates)} gates",
        f"target end-to-end success probability: {success_probability:.0%}",
        "",
    ]
    for name, p in HARDWARE_ERROR_RATES.items():
        est = estimate_for_spec(
            spec, p_phys=p, hardware=name, success_probability=success_probability
        )
        lines.append(est.report())
    return "\n".join(lines)
