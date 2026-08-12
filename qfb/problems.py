"""Optimization problems, with a strict evaluation budget.

The benchmark's fairness rests entirely on one rule: every optimizer gets the
same number of objective evaluations. Problems count their own evaluations so
an optimizer cannot quietly buy a better score with more physics solves.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class BudgetExhausted(Exception):
    """Raised when an optimizer exceeds its evaluation budget."""


@dataclass
class EvalRecord:
    """One objective evaluation, in call order."""

    n: int
    x: np.ndarray
    fx: float
    t: float


class Problem(ABC):
    """A continuous minimization problem with counted evaluations.

    Subclasses implement `_objective`. Everything else -- counting, budget
    enforcement, history, best-so-far tracking -- is handled here so that all
    problems are measured identically.
    """

    name: str = "problem"

    def __init__(self, dim: int, bounds: np.ndarray):
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (dim, 2):
            raise ValueError(f"bounds must have shape ({dim}, 2), got {bounds.shape}")
        if np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError("every lower bound must be strictly below its upper bound")
        self.dim = dim
        self.bounds = bounds
        self.reset()

    def reset(self) -> None:
        """Clear counters and history before a run."""
        self.n_evals = 0
        self.budget: int | None = None
        self.history: list[EvalRecord] = []
        self.best_x: np.ndarray | None = None
        self.best_fx = np.inf
        self._t0 = time.perf_counter()

    def set_budget(self, budget: int | None) -> None:
        self.budget = budget

    @abstractmethod
    def _objective(self, x: np.ndarray) -> float:
        """Compute the raw objective. Lower is better."""

    def objective(self, x: np.ndarray) -> float:
        """Evaluate, counting the call against the budget.

        Out-of-bounds points are clipped rather than rejected: optimizers differ
        in how they respect box constraints, and clipping keeps the comparison
        about search quality instead of constraint bookkeeping.
        """
        if self.budget is not None and self.n_evals >= self.budget:
            raise BudgetExhausted(f"{self.name}: exhausted budget of {self.budget} evals")

        x = np.clip(np.asarray(x, dtype=float).ravel(), self.bounds[:, 0], self.bounds[:, 1])
        fx = float(self._objective(x))
        if not np.isfinite(fx):
            # A failed physics solve is a bad point, not a crash. Penalize and move on.
            fx = 1e6

        self.n_evals += 1
        self.history.append(EvalRecord(self.n_evals, x.copy(), fx, time.perf_counter() - self._t0))
        if fx < self.best_fx:
            self.best_fx = fx
            self.best_x = x.copy()
        return fx

    def unit_to_bounds(self, u: np.ndarray) -> np.ndarray:
        """Map a point from the unit cube [0,1]^d into the problem's box."""
        u = np.clip(np.asarray(u, dtype=float).ravel(), 0.0, 1.0)
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        return lo + u * (hi - lo)

    def tanh_to_bounds(self, z: np.ndarray) -> np.ndarray:
        """Map [-1,1]^d (e.g. Pauli-Z expectations) into the problem's box."""
        z = np.clip(np.asarray(z, dtype=float).ravel(), -1.0, 1.0)
        return self.unit_to_bounds(0.5 * (z + 1.0))

    def random_x(self, rng: np.random.Generator) -> np.ndarray:
        return self.unit_to_bounds(rng.random(self.dim))

    def best_curve(self) -> np.ndarray:
        """Best-so-far objective after each evaluation -- the convergence trace."""
        if not self.history:
            return np.array([])
        return np.minimum.accumulate([r.fx for r in self.history])


class AnalyticProblem(Problem):
    """Fast synthetic surrogates for scaling studies.

    Real Grad-Shafranov solves cost ~0.1-1s each, which makes large sweeps
    expensive. These stand in when the question is about optimizer scaling
    rather than plasma physics. They are NOT plasma models -- results here say
    nothing about fusion, only about search behaviour in a given dimension.
    """

    def __init__(self, dim: int = 6, kind: str = "rastrigin", shift_frac: float = 0.35, seed: int = 0):
        self.kind = kind
        self.name = f"analytic:{kind}:d{dim}"
        span = {"rastrigin": 5.12, "rosenbrock": 2.048, "sphere": 5.0, "ackley": 32.768}[kind]

        # The textbook optima all sit at (or near) the origin, which is the
        # centre of a symmetric box. Any optimizer biased toward the box centre
        # then scores well for free -- and a variational circuit is exactly such
        # an optimizer, since <Z> = 0 maps to the centre. Shifting the optimum
        # off-centre removes that artifact. Without this, the quantum methods
        # post misleadingly good numbers on every analytic problem.
        rng = np.random.default_rng(seed + hash(kind) % 1000)
        self.shift = rng.uniform(-shift_frac, shift_frac, dim) * span

        super().__init__(dim, np.tile([-span, span], (dim, 1)))

    def optimum(self) -> np.ndarray:
        """Location of the global minimum (all these problems have f* = 0 there)."""
        if self.kind == "rosenbrock":
            return self.shift + 1.0
        return self.shift.copy()

    def distance_to_optimum(self, x: np.ndarray | None) -> float:
        if x is None:
            return np.inf
        scale = np.linalg.norm(self.bounds[:, 1] - self.bounds[:, 0])
        return float(np.linalg.norm(np.asarray(x) - self.optimum()) / scale)

    def _objective(self, x: np.ndarray) -> float:
        z = x - self.shift
        if self.kind == "sphere":
            return float(np.sum(z**2))
        if self.kind == "rastrigin":
            return float(10 * z.size + np.sum(z**2 - 10 * np.cos(2 * np.pi * z)))
        if self.kind == "rosenbrock":
            return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (1 - z[:-1]) ** 2))
        if self.kind == "ackley":
            d = z.size
            return float(
                -20 * np.exp(-0.2 * np.sqrt(np.sum(z**2) / d))
                - np.exp(np.sum(np.cos(2 * np.pi * z)) / d)
                + 20
                + np.e
            )
        raise ValueError(f"unknown analytic problem: {self.kind}")
