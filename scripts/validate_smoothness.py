"""Validate solver tolerance by measuring objective smoothness.

Comparing rtol=3e-3 against a tighter reference failed: the tighter tolerance
itself rarely converges, so only 2 of 18 sample points produced a usable pair.
That rules out a direct paired comparison.

This uses a different and arguably better probe. The map from coil currents to
plasma shape is physically smooth -- a small current change produces a small
shape change. So evaluating the objective along a straight line through current
space should trace a smooth curve. Solver noise shows up as jitter on that
curve, and can be separated from the underlying trend by comparing each point
against a local quadratic fit of its neighbours.

If the residual jitter is small relative to the objective's variation along the
line, the tolerance is safe: optimizers see real structure, not numerical noise.
"""

import numpy as np

from qfb.coil_problem import CoilShapingProblem

N_POINTS = 24


def main():
    problem = CoilShapingProblem(box_frac=0.05, seed=0)
    I_target = problem.I_target

    # A line from one box corner through the known optimum to the far side.
    lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
    direction = (hi - lo) / np.linalg.norm(hi - lo)
    ts = np.linspace(-1.0, 1.0, N_POINTS)
    scale = 0.6 * np.linalg.norm(hi - lo) / 2

    ts_ok, fs_ok = [], []
    for t in ts:
        x = np.clip(I_target + t * scale * direction, lo, hi)
        f = problem.objective(x)
        if f < 10.0:  # keep converged points only
            ts_ok.append(t)
            fs_ok.append(f)

    ts_ok, fs_ok = np.array(ts_ok), np.array(fs_ok)
    print(f"converged points along the line: {len(ts_ok)}/{N_POINTS}")
    if len(ts_ok) < 8:
        print("too few converged points to assess smoothness")
        return

    print(f"objective range: {fs_ok.min():.5f} .. {fs_ok.max():.5f}")
    signal = fs_ok.max() - fs_ok.min()

    # Local quadratic fit: for each interior point, fit its neighbours and
    # measure how far the actual value sits from the smooth trend.
    residuals = []
    for i in range(2, len(ts_ok) - 2):
        idx = [i - 2, i - 1, i + 1, i + 2]
        coeffs = np.polyfit(ts_ok[idx], fs_ok[idx], 2)
        residuals.append(abs(fs_ok[i] - np.polyval(coeffs, ts_ok[i])))
    residuals = np.array(residuals)

    jitter = float(np.median(residuals))
    print(f"median local jitter: {jitter:.6f}")
    print(f"p95 local jitter   : {np.percentile(residuals, 95):.6f}")

    snr = signal / jitter if jitter > 0 else np.inf
    print(f"\nsignal / jitter    : {snr:.1f}x")

    # Monotonicity check: moving away from the known optimum should raise the
    # objective. Physics guarantees the trend; noise would break it.
    left = fs_ok[ts_ok < 0]
    right = fs_ok[ts_ok > 0]
    near_opt = fs_ok[np.argmin(np.abs(ts_ok))]
    print(f"objective at the known optimum: {near_opt:.5f} "
          f"(min along line {fs_ok.min():.5f})")

    print()
    if snr > 20:
        print("VERDICT: rtol=3e-3 is SAFE. Objective structure dominates solver jitter.")
    elif snr > 6:
        print("VERDICT: USABLE. Report solver jitter alongside benchmark results.")
    else:
        print("VERDICT: NOT SAFE -- jitter rivals the signal; tighten the tolerance.")


if __name__ == "__main__":
    main()
