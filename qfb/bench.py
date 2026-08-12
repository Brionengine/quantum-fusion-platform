"""Benchmark harness: run optimizers against problems under equal budgets.

Design rules that keep results trustworthy:
  * every optimizer gets the identical evaluation budget on a given problem
  * every optimizer is run over the same set of seeds
  * results report the spread across seeds, not just the best run
  * where a problem knows its own optimum, distance-to-optimum is reported

The last rule matters most. A single lucky seed proves nothing, and reporting
only the best run across seeds is the most common way benchmarks mislead.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .optimizers import CLASSICAL_OPTIMIZERS, OptimizeResult, Optimizer
from .problems import Problem


@dataclass
class AggregateResult:
    """One optimizer's performance on one problem, across seeds."""

    optimizer: str
    problem: str
    n_seeds: int
    budget: int
    fx_median: float
    fx_mean: float
    fx_best: float
    fx_worst: float
    fx_stdev: float
    evals_mean: float
    wall_mean: float
    dist_median: float | None = None
    notes: list[str] = field(default_factory=list)

    def row(self) -> str:
        dist = f"{self.dist_median:>9.4f}" if self.dist_median is not None else f"{'-':>9}"
        return (
            f"{self.optimizer:<24} {self.fx_median:>11.5g} {self.fx_best:>11.5g} "
            f"{self.fx_worst:>11.5g} {dist} {self.evals_mean:>7.0f} {self.wall_mean:>8.1f}s"
        )


class Benchmark:
    """Runs a set of optimizers over a set of problems and aggregates results."""

    def __init__(self, budget: int = 120, seeds: tuple[int, ...] = (0, 1, 2)):
        self.budget = budget
        self.seeds = seeds
        self.raw: list[OptimizeResult] = []
        self.aggregates: list[AggregateResult] = []

    def run(
        self,
        problem_factory,
        optimizers: dict[str, Optimizer],
        label: str | None = None,
        verbose: bool = True,
    ) -> list[AggregateResult]:
        """Run every optimizer on the problem across all seeds.

        `problem_factory` is a zero-argument callable returning a fresh Problem.
        A factory rather than an instance keeps runs independent -- shared state
        between optimizers would quietly contaminate the comparison.
        """
        aggregates = []
        probe = problem_factory()
        problem_name = label or probe.name
        knows_optimum = hasattr(probe, "distance_to_optimum")

        if verbose:
            print(f"\n{'=' * 92}")
            print(f"PROBLEM: {problem_name}   |   budget={self.budget} evals/run   |   seeds={list(self.seeds)}")
            if hasattr(probe, "describe"):
                print(probe.describe())
            print(f"{'=' * 92}")
            print(
                f"{'optimizer':<24} {'f median':>11} {'f best':>11} "
                f"{'f worst':>11} {'dist':>9} {'evals':>7} {'wall':>9}"
            )
            print("-" * 92)

        for opt_name, optimizer in optimizers.items():
            fxs, dists, evals, walls, notes = [], [], [], [], []
            for seed in self.seeds:
                problem = problem_factory()
                result = optimizer.minimize(problem, self.budget, seed=seed)
                self.raw.append(result)
                fxs.append(result.fx)
                evals.append(result.n_evals)
                walls.append(result.wall_time)
                if result.note:
                    notes.append(f"seed{seed}: {result.note}")
                if knows_optimum:
                    dists.append(problem.distance_to_optimum(result.x))

            agg = AggregateResult(
                optimizer=opt_name,
                problem=problem_name,
                n_seeds=len(self.seeds),
                budget=self.budget,
                fx_median=float(statistics.median(fxs)),
                fx_mean=float(statistics.fmean(fxs)),
                fx_best=float(min(fxs)),
                fx_worst=float(max(fxs)),
                fx_stdev=float(statistics.stdev(fxs)) if len(fxs) > 1 else 0.0,
                evals_mean=float(statistics.fmean(evals)),
                wall_mean=float(statistics.fmean(walls)),
                dist_median=float(statistics.median(dists)) if dists else None,
                notes=[n for n in notes if "budget exhausted" not in n],
            )
            aggregates.append(agg)
            self.aggregates.append(agg)
            if verbose:
                print(agg.row())

        if verbose:
            self._verdict(aggregates)
        return aggregates

    @staticmethod
    def _verdict(aggregates: list[AggregateResult]) -> None:
        """Print the comparison that the whole benchmark exists to produce."""
        if not aggregates:
            return
        ranked = sorted(aggregates, key=lambda a: a.fx_median)
        print("-" * 92)
        print(f"  ranking by median objective: {' > '.join(a.optimizer for a in ranked)}")

        quantum = [a for a in aggregates if a.optimizer in ("vqc-search", "qcbm-eda")]
        classical = [a for a in aggregates if a.optimizer not in ("vqc-search", "qcbm-eda")]
        if quantum and classical:
            best_q = min(quantum, key=lambda a: a.fx_median)
            best_c = min(classical, key=lambda a: a.fx_median)
            baseline = next((a for a in classical if a.optimizer == "random-search"), None)

            print(f"  best quantum  : {best_q.optimizer} -> {best_q.fx_median:.5g}")
            print(f"  best classical: {best_c.optimizer} -> {best_c.fx_median:.5g}")
            if best_q.fx_median <= best_c.fx_median:
                print("  VERDICT: quantum matched or beat the best classical method.")
            elif best_c.fx_median > 0:
                factor = best_q.fx_median / best_c.fx_median
                # Ratios go astronomical when the classical method nails the
                # optimum; scientific notation keeps the line readable.
                shown = f"{factor:.2f}" if factor < 1e4 else f"{factor:.2e}"
                print(f"  VERDICT: classical wins by {shown}x on median objective.")
            else:
                print(
                    "  VERDICT: classical wins -- it reached the exact optimum "
                    "while the best quantum method did not."
                )
            if baseline is not None:
                if best_q.fx_median > baseline.fx_median:
                    print("           the best quantum method also lost to RANDOM SEARCH.")
                else:
                    print("           the best quantum method did at least beat random search.")

        for agg in aggregates:
            for note in agg.notes:
                print(f"  ! {agg.optimizer}: {note}")

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "budget": self.budget,
            "seeds": list(self.seeds),
            "aggregates": [asdict(a) for a in self.aggregates],
            "runs": [
                {
                    "optimizer": r.optimizer,
                    "problem": r.problem,
                    "fx": r.fx,
                    "n_evals": r.n_evals,
                    "wall_time": r.wall_time,
                    "seed": r.seed,
                    "x": r.x.tolist() if r.x is not None else None,
                    "note": r.note,
                }
                for r in self.raw
            ],
        }
        path.write_text(json.dumps(payload, indent=2))
        return path


def default_optimizers(include_quantum: bool = True) -> dict[str, Optimizer]:
    """Instantiate the standard optimizer lineup."""
    opts: dict[str, Optimizer] = {name: cls() for name, cls in CLASSICAL_OPTIMIZERS.items()}

    try:
        from .novel import NOVEL_OPTIMIZERS

        for name, cls in NOVEL_OPTIMIZERS.items():
            if name == "quantum-kernel-bo" and not include_quantum:
                continue
            try:
                opts[name] = cls()
            except Exception as exc:
                print(f"  ({name} unavailable: {exc})")
    except Exception as exc:
        print(f"  (novel optimizers unavailable: {exc})")

    if include_quantum:
        try:
            from .quantum import QUANTUM_OPTIMIZERS

            for name, cls in QUANTUM_OPTIMIZERS.items():
                opts[name] = cls()
        except Exception as exc:
            print(f"  (quantum optimizers unavailable: {exc})")
    return opts
