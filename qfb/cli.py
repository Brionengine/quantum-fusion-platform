"""Command-line interface for quantum-fusion-bench."""

from __future__ import annotations

import argparse
import sys
import warnings

warnings.filterwarnings("ignore")


def _parse_seeds(text: str) -> tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def cmd_describe(args) -> int:
    """Print the reference equilibrium and target shape."""
    from .coil_problem import CoilShapingProblem

    problem = CoilShapingProblem(box_frac=args.box_frac, maxits=args.maxits)
    print(problem.describe())
    print(f"  solver failures so far: {problem.solver.n_failures}/{problem.solver.n_solves}")
    return 0


def cmd_bench(args) -> int:
    """Run the benchmark."""
    from .bench import Benchmark, default_optimizers

    optimizers = default_optimizers(include_quantum=not args.no_quantum)
    if args.only:
        keep = set(args.only.split(","))
        optimizers = {k: v for k, v in optimizers.items() if k in keep}
        if not optimizers:
            print(f"no optimizers matched --only {args.only}", file=sys.stderr)
            return 2

    bench = Benchmark(budget=args.budget, seeds=_parse_seeds(args.seeds))

    if args.problem == "coil":
        from .coil_problem import CoilShapingProblem

        def factory():
            return CoilShapingProblem(box_frac=args.box_frac, maxits=args.maxits)

    else:
        from .problems import AnalyticProblem

        def factory():
            return AnalyticProblem(dim=args.dim, kind=args.problem)

    bench.run(factory, optimizers)

    if args.out:
        path = bench.save(args.out)
        print(f"\nresults written to {path}")
    return 0


def cmd_smoke(args) -> int:
    """Fast end-to-end check that every component runs."""
    from .bench import Benchmark, default_optimizers
    from .problems import AnalyticProblem

    print("smoke test: analytic problem, tiny budget, all optimizers")
    bench = Benchmark(budget=40, seeds=(0,))
    bench.run(lambda: AnalyticProblem(dim=4, kind="sphere"), default_optimizers())
    print("\nsmoke test passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qfb",
        description="Benchmark classical vs quantum optimizers on tokamak plasma shaping.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench", help="run the benchmark")
    p_bench.add_argument(
        "--problem",
        default="coil",
        choices=["coil", "sphere", "rastrigin", "rosenbrock", "ackley"],
        help="'coil' is the real Grad-Shafranov problem; the rest are fast analytic surrogates",
    )
    p_bench.add_argument("--budget", type=int, default=120, help="objective evaluations per run")
    p_bench.add_argument("--seeds", default="0,1,2", help="comma-separated seeds")
    p_bench.add_argument("--dim", type=int, default=6, help="dimension for analytic problems")
    p_bench.add_argument("--box-frac", type=float, default=0.05, help="search box as fraction of I0")
    p_bench.add_argument("--maxits", type=int, default=25, help="Picard iteration cap per solve")
    p_bench.add_argument("--no-quantum", action="store_true", help="skip quantum optimizers")
    p_bench.add_argument("--only", help="comma-separated optimizer names to run")
    p_bench.add_argument("--out", help="write results JSON here")
    p_bench.set_defaults(func=cmd_bench)

    p_desc = sub.add_parser("describe", help="show the reference equilibrium and target")
    p_desc.add_argument("--box-frac", type=float, default=0.05)
    p_desc.add_argument("--maxits", type=int, default=25)
    p_desc.set_defaults(func=cmd_describe)

    p_smoke = sub.add_parser("smoke", help="fast end-to-end sanity check")
    p_smoke.set_defaults(func=cmd_smoke)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
