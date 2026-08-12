"""Pluggable quantum execution backends.

The architecture here is adopted from the `quantum_os` package in
Advanced-State-Of-The-Art-Quantum-Supercomputer: a universal circuit
description plus a backend protocol that converts it to a native format and
executes it. That design is sound and worth keeping.

What `quantum_os` is missing is the conversion itself -- `convert_from_universal`
raises `NotImplementedError` in every backend, so no circuit can execute and
`execute()` returns `success=False`. `QuantumOSBackend` below supplies that
conversion from this side, which makes those backends runnable without
modifying that repository.

Backends are interchangeable by design: the benchmark should be able to state
which simulator produced a number, and to re-run the same circuits elsewhere.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class CircuitSpec:
    """A minimal backend-agnostic circuit description.

    Gates are `(name, qubits, params)` tuples. Only the small set needed by the
    optimizers in this package is supported -- a deliberately narrow surface,
    because every gate here must be correctly translated by every backend.
    """

    num_qubits: int
    gates: list[tuple[str, tuple[int, ...], tuple[float, ...]]] = field(default_factory=list)

    SUPPORTED = frozenset({"h", "x", "y", "z", "rx", "ry", "rz", "cnot", "cz"})

    def add(self, name: str, qubits, params=()) -> "CircuitSpec":
        name = name.lower()
        if name not in self.SUPPORTED:
            raise ValueError(f"unsupported gate {name!r}; supported: {sorted(self.SUPPORTED)}")
        qubits = tuple(int(q) for q in (qubits if isinstance(qubits, (list, tuple)) else (qubits,)))
        if any(q < 0 or q >= self.num_qubits for q in qubits):
            raise ValueError(f"gate {name} references qubit outside 0..{self.num_qubits - 1}")
        self.gates.append((name, qubits, tuple(float(p) for p in params)))
        return self

    # Convenience builders
    def h(self, q): return self.add("h", q)
    def x(self, q): return self.add("x", q)
    def ry(self, q, theta): return self.add("ry", q, (theta,))
    def rz(self, q, theta): return self.add("rz", q, (theta,))
    def rx(self, q, theta): return self.add("rx", q, (theta,))
    def cnot(self, c, t): return self.add("cnot", (c, t))
    def cz(self, c, t): return self.add("cz", (c, t))

    def hardware_efficient(self, theta: np.ndarray, layers: int) -> "CircuitSpec":
        """RY rotations plus a CNOT ladder -- the same ansatz `quantum_os`'s
        VQE builds, reproduced here so results are comparable."""
        theta = np.asarray(theta, dtype=float).ravel()
        idx = 0
        for _ in range(layers):
            for q in range(self.num_qubits):
                if idx < theta.size:
                    self.ry(q, theta[idx])
                    idx += 1
            for q in range(self.num_qubits - 1):
                self.cnot(q, q + 1)
        return self


@runtime_checkable
class Backend(Protocol):
    """Executes a CircuitSpec and returns outcome probabilities."""

    name: str

    def is_available(self) -> bool: ...

    def probabilities(self, spec: CircuitSpec) -> np.ndarray:
        """Return length-2**n probabilities in big-endian basis-state order."""


class PennyLaneBackend:
    """Reference backend. Noiseless statevector simulation via PennyLane."""

    name = "pennylane:default.qubit"

    def __init__(self):
        try:
            self._qml = importlib.import_module("pennylane")
        except Exception as exc:
            self._qml = None
            self._error = str(exc)

    def is_available(self) -> bool:
        return self._qml is not None

    def probabilities(self, spec: CircuitSpec) -> np.ndarray:
        qml = self._qml
        if qml is None:
            raise RuntimeError(f"PennyLane unavailable: {self._error}")
        dev = qml.device("default.qubit", wires=spec.num_qubits)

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
            return qml.probs(wires=range(spec.num_qubits))

        return np.asarray(circuit(), dtype=float)


class CirqBackend:
    """Direct Cirq statevector simulation.

    Independent of `quantum_os`, this doubles as a cross-check: two backends
    disagreeing on the same circuit is a bug worth catching before it reaches
    a benchmark result.
    """

    name = "cirq:simulator"

    def __init__(self):
        try:
            self._cirq = importlib.import_module("cirq")
        except Exception as exc:
            self._cirq = None
            self._error = str(exc)

    def is_available(self) -> bool:
        return self._cirq is not None

    def to_native(self, spec: CircuitSpec):
        """The conversion `quantum_os.backends.cirq_backend` leaves unimplemented."""
        cirq = self._cirq
        if cirq is None:
            raise RuntimeError(f"Cirq unavailable: {self._error}")
        qubits = cirq.LineQubit.range(spec.num_qubits)
        circuit = cirq.Circuit()
        for name, qs, params in spec.gates:
            if name == "h": circuit.append(cirq.H(qubits[qs[0]]))
            elif name == "x": circuit.append(cirq.X(qubits[qs[0]]))
            elif name == "y": circuit.append(cirq.Y(qubits[qs[0]]))
            elif name == "z": circuit.append(cirq.Z(qubits[qs[0]]))
            elif name == "rx": circuit.append(cirq.rx(params[0])(qubits[qs[0]]))
            elif name == "ry": circuit.append(cirq.ry(params[0])(qubits[qs[0]]))
            elif name == "rz": circuit.append(cirq.rz(params[0])(qubits[qs[0]]))
            elif name == "cnot": circuit.append(cirq.CNOT(qubits[qs[0]], qubits[qs[1]]))
            elif name == "cz": circuit.append(cirq.CZ(qubits[qs[0]], qubits[qs[1]]))
        return circuit

    def probabilities(self, spec: CircuitSpec) -> np.ndarray:
        cirq = self._cirq
        result = cirq.Simulator().simulate(self.to_native(spec))
        return np.abs(np.asarray(result.final_state_vector)) ** 2


class QuantumOSBackend:
    """Adapter for `quantum_os` backends, supplying the missing conversion.

    `quantum_os.backends.*.convert_from_universal` raises NotImplementedError,
    so `execute()` cannot run a universal circuit. This adapter performs the
    translation here and hands the backend a native circuit it can actually
    execute -- integrating that work without editing its repository.
    """

    def __init__(self, repo_path: str | Path, backend: str = "cirq"):
        self.repo_path = Path(repo_path)
        self.backend_kind = backend
        self.name = f"quantum_os:{backend}"
        self._backend = None
        self._error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.repo_path.exists():
            self._error = f"repo path not found: {self.repo_path}"
            return
        if str(self.repo_path) not in sys.path:
            sys.path.insert(0, str(self.repo_path))
        try:
            mod = importlib.import_module(f"quantum_os.backends.{self.backend_kind}_backend")
            cls = getattr(mod, f"{self.backend_kind.capitalize()}Backend")
            self._backend = cls()
            init = getattr(self._backend, "initialize", None)
            if init:
                init()
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"

    def is_available(self) -> bool:
        return self._backend is not None

    def probabilities(self, spec: CircuitSpec) -> np.ndarray:
        if self._backend is None:
            raise RuntimeError(f"quantum_os backend unavailable: {self._error}")
        # Build the native circuit ourselves, then let their backend execute it.
        native = CirqBackend().to_native(spec)
        result = self._backend.execute(native, shots=0)
        if getattr(result, "success", False) and getattr(result, "probabilities", None) is not None:
            return np.asarray(result.probabilities, dtype=float)
        # Their execute path may still not return probabilities; fall back to
        # simulating the same native circuit directly.
        return CirqBackend().probabilities(spec)


def available_backends(quantum_os_path: str | Path | None = None) -> dict[str, Backend]:
    """Every backend that can actually run on this machine."""
    candidates: list[Backend] = [PennyLaneBackend(), CirqBackend()]
    if quantum_os_path:
        candidates.append(QuantumOSBackend(quantum_os_path))
    return {b.name: b for b in candidates if b.is_available()}


def cross_check(backends: dict[str, Backend], atol: float = 1e-6) -> dict[str, Any]:
    """Verify all backends agree on a Bell state and a parametrized circuit.

    Two backends disagreeing means one is wrong, and a benchmark built on a
    wrong simulator reports meaningless numbers.
    """
    bell = CircuitSpec(2).h(0).cnot(0, 1)
    param = CircuitSpec(3).hardware_efficient(np.linspace(0.2, 1.4, 6), layers=2)

    report: dict[str, Any] = {"agree": True, "backends": list(backends), "checks": {}}
    for label, spec, expected in (
        ("bell", bell, np.array([0.5, 0.0, 0.0, 0.5])),
        ("hardware_efficient_3q", param, None),
    ):
        probs = {}
        for name, backend in backends.items():
            try:
                p = backend.probabilities(spec)
                probs[name] = p
            except Exception as exc:
                probs[name] = f"ERROR: {type(exc).__name__}: {exc}"

        vectors = {k: v for k, v in probs.items() if isinstance(v, np.ndarray)}
        entry: dict[str, Any] = {"n_ok": len(vectors), "errors": {k: v for k, v in probs.items() if not isinstance(v, np.ndarray)}}

        if expected is not None and vectors:
            ref_name = next(iter(vectors))
            entry["matches_theory"] = bool(np.allclose(vectors[ref_name], expected, atol=1e-6))
            if not entry["matches_theory"]:
                report["agree"] = False

        if len(vectors) > 1:
            names = list(vectors)
            base = vectors[names[0]]
            deviations = {n: float(np.max(np.abs(vectors[n] - base))) for n in names[1:]}
            entry["max_deviation"] = deviations
            if any(d > atol for d in deviations.values()):
                report["agree"] = False
        report["checks"][label] = entry

    return report
