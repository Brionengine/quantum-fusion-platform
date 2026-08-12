"""Check that a looser Picard tolerance does not corrupt the objective.

Tuning showed rtol=3e-3 lifts convergence from 4/20 to 20/20 -- but a looser
tolerance means less-converged equilibria, and therefore noisier shape
parameters. That is only acceptable if the shape error it introduces is small
compared with the shape differences the optimizer is trying to resolve.

If solver noise is comparable to the signal, the benchmark would be measuring
numerical noise and any ranking it produced would be meaningless. This script
decides that question before the tolerance is adopted.
"""

import copy
import warnings

import freegs
import numpy as np

from qfb.physics import _extract_boundary, shape_from_boundary

warnings.simplefilter("ignore")

LOOSE = 3e-3
TIGHT = 1e-4


def reference():
    m = freegs.machine.TestTokamak()
    eq = freegs.Equilibrium(tokamak=m, Rmin=0.1, Rmax=2.0, Zmin=-1.0, Zmax=1.0, nx=65, ny=65)
    p = freegs.jtor.ConstrainPaxisIp(eq, 1e3, 2e5, 2.0)
    con = freegs.control.constrain(xpoints=[(1.1, -0.6), (1.1, 0.8)], isoflux=[(1.1, -0.6, 1.1, 0.6)])
    freegs.solve(eq, p, con)
    return eq, np.array([c.current for _, c in m.coils])


def solve_at(eq0, I, rtol, maxits):
    eq = copy.deepcopy(eq0)
    for (lab, _), v in zip(eq.tokamak.coils, I):
        eq.tokamak[lab].current = float(v)
    prof = freegs.jtor.ConstrainPaxisIp(eq, 1e3, 2e5, 2.0)
    try:
        freegs.solve(eq, prof, show=False, maxits=maxits, blend=0.5, rtol=rtol)
        return shape_from_boundary(_extract_boundary(eq))
    except Exception:
        return None


def main():
    eq0, I0 = reference()
    rng = np.random.default_rng(17)

    rows, signal = [], []
    base = solve_at(eq0, I0, LOOSE, 60)

    for _ in range(25):
        I = I0 * (1 + rng.uniform(-0.04, 0.04, I0.size))
        s_loose = solve_at(eq0, I, LOOSE, 60)
        s_tight = solve_at(eq0, I, TIGHT, 300)
        if not (s_loose and s_loose.valid and s_tight and s_tight.valid):
            continue
        # Solver noise: disagreement between tolerances at the same currents.
        noise = np.abs(
            (s_loose.as_vector() - s_tight.as_vector()) / np.abs(s_tight.as_vector())
        )
        rows.append(noise)
        if base and base.valid:
            # Signal: how far this point's shape sits from the reference shape.
            signal.append(
                np.abs((s_tight.as_vector() - base.as_vector()) / np.abs(base.as_vector()))
            )

    if not rows:
        print("no points converged at BOTH tolerances -- cannot validate")
        return

    noise = np.array(rows)
    sig = np.array(signal) if signal else None
    names = ["R0", "a", "kappa", "delta"]

    print(f"paired samples: {len(rows)}\n")
    print(f"{'param':>7} {'noise median':>14} {'noise p95':>12} {'signal median':>15} {'SNR':>8}")
    print("-" * 62)
    for i, nm in enumerate(names):
        n_med = float(np.median(noise[:, i]))
        n_p95 = float(np.percentile(noise[:, i], 95))
        if sig is not None:
            s_med = float(np.median(sig[:, i]))
            snr = s_med / n_med if n_med > 0 else float("inf")
            print(f"{nm:>7} {n_med:>14.2e} {n_p95:>12.2e} {s_med:>15.2e} {snr:>8.1f}")
        else:
            print(f"{nm:>7} {n_med:>14.2e} {n_p95:>12.2e}")

    if sig is not None:
        snrs = [
            float(np.median(sig[:, i])) / float(np.median(noise[:, i]))
            for i in range(4)
            if np.median(noise[:, i]) > 0
        ]
        worst = min(snrs)
        print(f"\nworst signal-to-noise ratio across shape params: {worst:.1f}")
        if worst > 10:
            print("VERDICT: rtol=3e-3 is safe -- signal dominates solver noise by >10x.")
        elif worst > 3:
            print("VERDICT: usable but marginal; report solver noise alongside results.")
        else:
            print("VERDICT: NOT SAFE -- solver noise rivals the signal. Keep the tight tolerance.")


if __name__ == "__main__":
    main()
