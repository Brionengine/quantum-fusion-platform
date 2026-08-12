"""Classical optimizer baselines.

Every optimizer receives the same budget of objective evaluations. That is the
whole basis of the comparison: an optimizer that converges in fewer physics
solves is genuinely better, and one that only wins by spending more evaluations
has not won at all.

`RandomSearch` is the baseline that matters most. Any method -- quantum
included -- that cannot beat uniform random sampling under an equal budget has
demonstrated nothing.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from .problems import BudgetExhausted, Problem


@dataclass
class OptimizeResult:
    """Outcome of one optimizer run on one problem."""

    optimizer: str
    problem: str
    x: np.ndarray | None
    fx: float
    n_evals: int
    wall_time: float
    seed: int
    curve: np.ndarray = field(default_factory=lambda: np.array([]))
    note: str = ""

    def summary(self) -> str:
        return (
            f"{self.optimizer:<24} {self.problem:<28} "
            f"f*={self.fx:>12.6g}  evals={self.n_evals:>5}  {self.wall_time:>7.2f}s"
        )


class Optimizer(ABC):
    """Base class. Subclasses implement `_run`; budget handling lives here."""

    name: str = "optimizer"

    def minimize(self, problem: Problem, budget: int, seed: int = 0) -> OptimizeResult:
        problem.reset()
        problem.set_budget(budget)
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        note = ""
        try:
            self._run(problem, budget, rng)
        except BudgetExhausted:
            # Expected: the optimizer ran out of evaluations mid-iteration.
            note = "budget exhausted"
        except Exception as exc:  # a broken optimizer should not kill the sweep
            note = f"error: {type(exc).__name__}: {exc}"[:160]
        wall = time.perf_counter() - t0

        return OptimizeResult(
            optimizer=self.name,
            problem=problem.name,
            x=problem.best_x,
            fx=problem.best_fx,
            n_evals=problem.n_evals,
            wall_time=wall,
            seed=seed,
            curve=problem.best_curve(),
            note=note,
        )

    @abstractmethod
    def _run(self, problem: Problem, budget: int, rng: np.random.Generator) -> None:
        """Consume the budget searching. Best-point tracking is automatic."""


class RandomSearch(Optimizer):
    """Uniform sampling of the box. The baseline every method must beat."""

    name = "random-search"

    def _run(self, problem, budget, rng):
        for _ in range(budget):
            problem.objective(problem.random_x(rng))


class LatinHypercube(Optimizer):
    """Stratified sampling -- a stronger, still trivially cheap baseline."""

    name = "latin-hypercube"

    def _run(self, problem, budget, rng):
        d = problem.dim
        # One stratified permutation per dimension gives even 1-D coverage.
        grid = np.stack([rng.permutation(budget) for _ in range(d)], axis=1)
        u = (grid + rng.random((budget, d))) / budget
        for row in u:
            problem.objective(problem.unit_to_bounds(row))


class NelderMead(Optimizer):
    """Simplex local search with random restarts once it converges."""

    name = "nelder-mead"

    def _run(self, problem, budget, rng):
        from scipy.optimize import minimize

        while problem.n_evals < budget:
            x0 = problem.random_x(rng)
            remaining = budget - problem.n_evals
            minimize(
                problem.objective,
                x0,
                method="Nelder-Mead",
                bounds=problem.bounds,
                options={"maxfev": remaining, "xatol": 1e-8, "fatol": 1e-10},
            )


class Powell(Optimizer):
    """Derivative-free line-search along conjugate directions, with restarts."""

    name = "powell"

    def _run(self, problem, budget, rng):
        from scipy.optimize import minimize

        while problem.n_evals < budget:
            x0 = problem.random_x(rng)
            minimize(
                problem.objective,
                x0,
                method="Powell",
                bounds=problem.bounds,
                options={"maxfev": budget - problem.n_evals},
            )


class DifferentialEvolution(Optimizer):
    """Population-based global search. Strong general-purpose classical method."""

    name = "differential-evolution"

    def __init__(self, popsize: int = 8):
        self.popsize = popsize

    def _run(self, problem, budget, rng):
        from scipy.optimize import differential_evolution

        # maxiter is per-generation; cap it so the eval budget binds first.
        maxiter = max(1, budget // (self.popsize * problem.dim) + 1)
        differential_evolution(
            problem.objective,
            bounds=[tuple(b) for b in problem.bounds],
            maxiter=maxiter,
            popsize=self.popsize,
            seed=int(rng.integers(2**31)),
            polish=False,
            init="sobol",
        )


class CMAES(Optimizer):
    """Covariance Matrix Adaptation -- the standard strong baseline for
    black-box continuous optimization in moderate dimension."""

    name = "cma-es"

    def __init__(self, sigma0_frac: float = 0.25):
        self.sigma0_frac = sigma0_frac

    def _run(self, problem, budget, rng):
        import cma

        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
        # CMA-ES works best on a normalized space, so search the unit cube.
        x0 = rng.random(problem.dim)
        es = cma.CMAEvolutionStrategy(
            list(x0),
            self.sigma0_frac,
            {
                "bounds": [0, 1],
                "maxfevals": budget,
                "verbose": -9,
                "seed": int(rng.integers(1, 2**31)),
            },
        )
        while not es.stop() and problem.n_evals < budget:
            solutions = es.ask()
            values = [problem.objective(problem.unit_to_bounds(np.asarray(s))) for s in solutions]
            es.tell(solutions, values)


CLASSICAL_OPTIMIZERS = {
    "random-search": RandomSearch,
    "latin-hypercube": LatinHypercube,
    "nelder-mead": NelderMead,
    "powell": Powell,
    "differential-evolution": DifferentialEvolution,
    "cma-es": CMAES,
}
