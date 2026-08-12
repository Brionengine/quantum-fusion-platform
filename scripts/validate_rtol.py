"""Check that the looser Picard tolerance does not corrupt the objective.

Tuning showed rtol=3e-3 lifts convergence from 4/20 to 20/20 and cuts solve
time to ~0.3s. But a looser tolerance means less-converged equilibria and
therefore noisier shape parameters. That is only acceptable if the resulting
objective noise is small compared with the objective's own spread across the
search box.

If solver noise rivalled the signal, the benchmark would be ranking optimizers
on numerical noise and every result it produced would be meaningless.

The quantity measured is the one that actually matters: not shape-parameter
error in the abstract, but how much the *objective value* moves when the
tolerance is tightened 10x at identical coil currents.
"""

import numpy as np

from qfb.coil_problem import CoilShapingProblem

LOOSE = 3e-3
TIGHT = 3e-4
N_SAMPLES = 18


def main():
    # Both problems share a target; only the solver tolerance differs.
    loose = CoilShapingProblem(box_frac=0.05, seed=0)
    tight = CoilShapingProblem(box_frac=0.05, seed=0)
    tight.solver.rtol = TIGHT
    tight.solver.maxits = 150
    # Compare against the same target so objective values are commensurable.
    tight.target_shape = loose.target_shape
    tight.I_target = loose.I_target

    rng = np.random.default_rng(23)
    pairs = []
    for _ in range(N_SAMPLES):
        x = loose.random_x(rng)
        f_loose = loose.objective(x)
        f_tight = tight.objective(x)
        # Keep only points that converged under both tolerances.
        if f_loose < 10.0 and f_tight < 10.0:
            pairs.append((f_loose, f_tight))

    if len(pairs) < 3:
        print(f"only {len(pairs)} points converged at both tolerances -- inconclusive")
        return

    arr = np.array(pairs)
    f_loose, f_tight = arr[:, 0], arr[:, 1]
    noise = np.abs(f_loose - f_tight)
    spread = f_tight.max() - f_tight.min()

    print(f"paired converged samples: {len(pairs)}")
    print(f"objective range (tight)  : {f_tight.min():.5f} .. {f_tight.max():.5f}")
    print(f"objective spread (signal): {spread:.5f}")
    print(f"|f_loose - f_tight|      : median {np.median(noise):.5f}  p95 {np.percentile(noise, 95):.5f}")

    snr = spread / np.median(noise) if np.median(noise) > 0 else np.inf
    print(f"\nsignal-to-noise ratio    : {snr:.1f}x")

    # Does the tolerance change how points rank against each other? Ranking is
    # what an optimizer actually consumes, so a preserved order matters more
    # than agreement in absolute value.
    order_loose = np.argsort(f_loose)
    order_tight = np.argsort(f_tight)
    concordant = np.mean(order_loose == order_tight)
    rank_corr = np.corrcoef(
        np.argsort(np.argsort(f_loose)), np.argsort(np.argsort(f_tight))
    )[0, 1]
    print(f"rank correlation         : {rank_corr:.4f}  (exact order match {concordant:.0%})")

    print()
    if snr > 10 and rank_corr > 0.95:
        print("VERDICT: rtol=3e-3 is SAFE. Signal dominates solver noise and ranking is preserved.")
    elif snr > 4 and rank_corr > 0.85:
        print("VERDICT: USABLE but report solver noise alongside benchmark results.")
    else:
        print("VERDICT: NOT SAFE -- solver noise rivals the signal. Use the tighter tolerance.")


if __name__ == "__main__":
    main()
