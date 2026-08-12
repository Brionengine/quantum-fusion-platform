"""Quantum and hybrid quantum-classical optimizers, built on PennyLane.

Two approaches are implemented, both under the same evaluation budget as the
classical baselines:

1. `VariationalQuantumSearch` -- a variational circuit reparametrizes the search
   space. Circuit parameters theta produce Pauli-Z expectations in [-1, 1],
   which map to coil currents. An outer gradient-free optimizer searches theta.

2. `QuantumBornSampler` -- a quantum circuit Born machine used as an estimation
   -of-distribution algorithm. The circuit defines a distribution over
   bitstrings; bitstrings decode to coil currents; the best points form an
   elite set, and theta is updated by gradient descent to raise the probability
   of the elites. This is the stronger and more defensible of the two.

A deliberate methodological choice: both run on a noiseless simulator and
`QuantumBornSampler` samples from exact circuit probabilities rather than
finite shots. That is the infinite-shot, zero-noise limit -- strictly better
than any real quantum hardware can do today. The intent is to give quantum
methods every possible advantage, so that a loss under these conditions is a
strong result rather than an artifact of noise or shot budget.

PRE-REGISTERED PREDICTION (recorded before running the benchmark):
    Both quantum methods will lose to CMA-ES and to differential evolution on
    the coil-shaping problem, and `VariationalQuantumSearch` will struggle to
    beat random search. The reason is structural, not incidental: the circuit
    has far more parameters than the 4-dimensional problem it is steering, so
    the reparametrization inflates the search space rather than shrinking it.
    Recording this in advance keeps the benchmark honest -- a prediction that
    can fail is worth more than one written after seeing results.
"""

from __future__ import annotations

import numpy as np

from .optimizers import Optimizer
from .problems import BudgetExhausted, Problem

try:  # pragma: no cover - import guard
    import pennylane as qml
    from pennylane import numpy as pnp

    PENNYLANE_AVAILABLE = True
    PENNYLANE_ERROR = None
except Exception as exc:  # pragma: no cover
    qml = None
    pnp = None
    PENNYLANE_AVAILABLE = False
    PENNYLANE_ERROR = str(exc)


def _require_pennylane() -> None:
    if not PENNYLANE_AVAILABLE:
        raise RuntimeError(f"PennyLane is not available: {PENNYLANE_ERROR}")


class VariationalQuantumSearch(Optimizer):
    """Search coil currents through a variational circuit's Z-expectations.

    The circuit maps theta -> <Z_0..Z_{d-1}> -> x, and an outer derivative-free
    optimizer searches theta. Because the objective is a black-box physics
    solve, no gradient flows from the objective back into the circuit, so the
    outer loop must be gradient-free.

    This has no proven advantage over searching x directly. It is included
    because it is the approach most often proposed, and measuring it is the
    point of the exercise.
    """

    name = "vqc-search"

    def __init__(self, n_layers: int = 2, outer: str = "cma-es"):
        _require_pennylane()
        self.n_layers = n_layers
        self.outer = outer

    def _build(self, dim: int):
        n_wires = max(dim, 2)
        dev = qml.device("default.qubit", wires=n_wires)

        @qml.qnode(dev)
        def circuit(theta):
            qml.StronglyEntanglingLayers(theta, wires=range(n_wires))
            return [qml.expval(qml.PauliZ(w)) for w in range(dim)]

        shape = qml.StronglyEntanglingLayers.shape(n_layers=self.n_layers, n_wires=n_wires)
        return circuit, shape

    def _run(self, problem: Problem, budget: int, rng: np.random.Generator) -> None:
        circuit, shape = self._build(problem.dim)
        n_theta = int(np.prod(shape))

        def theta_objective(flat_theta: np.ndarray) -> float:
            z = np.array(circuit(np.asarray(flat_theta).reshape(shape)), dtype=float)
            return problem.objective(problem.tanh_to_bounds(z))

        if self.outer == "cma-es":
            import cma

            es = cma.CMAEvolutionStrategy(
                list(rng.uniform(0, 2 * np.pi, n_theta)),
                1.0,
                {"maxfevals": budget, "verbose": -9, "seed": int(rng.integers(1, 2**31))},
            )
            while not es.stop() and problem.n_evals < budget:
                sols = es.ask()
                es.tell(sols, [theta_objective(np.asarray(s)) for s in sols])
        else:
            from scipy.optimize import minimize

            while problem.n_evals < budget:
                minimize(
                    theta_objective,
                    rng.uniform(0, 2 * np.pi, n_theta),
                    method="COBYLA",
                    options={"maxiter": budget - problem.n_evals},
                )


class QuantumBornSampler(Optimizer):
    """Quantum circuit Born machine as an estimation-of-distribution optimizer.

    Each problem dimension is binary-encoded into `bits_per_dim` qubits, so the
    circuit's output distribution over bitstrings is a distribution over
    candidate coil-current vectors. Each round:

        1. sample candidate bitstrings from the circuit's exact distribution
        2. evaluate the true objective on each (this is the budgeted cost)
        3. take the best fraction as an elite set
        4. gradient-step theta to raise the log-probability of the elites

    Step 4 is differentiable through the circuit via PennyLane's autograd
    interface, so the quantum parameters get a genuine gradient signal -- the
    objective itself never needs to be differentiable.
    """

    name = "qcbm-eda"

    def __init__(
        self,
        bits_per_dim: int = 3,
        n_layers: int = 3,
        samples_per_round: int = 16,
        elite_frac: float = 0.25,
        lr: float = 0.15,
    ):
        _require_pennylane()
        self.bits_per_dim = bits_per_dim
        self.n_layers = n_layers
        self.samples_per_round = samples_per_round
        self.elite_frac = elite_frac
        self.lr = lr

    def _decode(self, indices: np.ndarray, dim: int) -> np.ndarray:
        """Map basis-state indices to points in the unit cube.

        The index's bits are split into `dim` groups of `bits_per_dim`; each
        group is read as an unsigned integer and rescaled to [0, 1].
        """
        k = self.bits_per_dim
        n_wires = dim * k
        bits = ((indices[:, None] >> np.arange(n_wires - 1, -1, -1)[None, :]) & 1).astype(float)
        groups = bits.reshape(len(indices), dim, k)
        weights = 2.0 ** np.arange(k - 1, -1, -1)
        return (groups @ weights) / (2**k - 1)

    def _run(self, problem: Problem, budget: int, rng: np.random.Generator) -> None:
        dim = problem.dim
        k = self.bits_per_dim
        n_wires = dim * k
        dev = qml.device("default.qubit", wires=n_wires)

        @qml.qnode(dev, interface="autograd")
        def probs_circuit(theta):
            qml.StronglyEntanglingLayers(theta, wires=range(n_wires))
            return qml.probs(wires=range(n_wires))

        shape = qml.StronglyEntanglingLayers.shape(n_layers=self.n_layers, n_wires=n_wires)
        theta = pnp.array(rng.uniform(0, 2 * np.pi, shape), requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=self.lr)
        n_elite = max(1, int(self.elite_frac * self.samples_per_round))

        while problem.n_evals < budget:
            probs = np.asarray(probs_circuit(theta), dtype=float)
            probs = np.clip(probs, 0.0, None)
            total = probs.sum()
            if not np.isfinite(total) or total <= 0:
                break
            probs /= total

            n_draw = min(self.samples_per_round, budget - problem.n_evals)
            if n_draw <= 0:
                break
            idx = rng.choice(len(probs), size=n_draw, replace=True, p=probs)

            unit = self._decode(idx, dim)
            try:
                values = np.array([problem.objective(problem.unit_to_bounds(u)) for u in unit])
            except BudgetExhausted:
                break

            elite_idx = idx[np.argsort(values)[:n_elite]]

            def loss(t, elite=elite_idx):
                p = probs_circuit(t)
                return -pnp.mean(pnp.log(p[elite] + 1e-12))

            theta = opt.step(loss, theta)


QUANTUM_OPTIMIZERS = {
    "vqc-search": VariationalQuantumSearch,
    "qcbm-eda": QuantumBornSampler,
}
