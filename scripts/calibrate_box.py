"""Calibrate the coil-current search box.

The benchmark is only meaningful if a decent fraction of candidate points yield
a converged equilibrium. Too wide a box and the landscape is mostly penalty;
too narrow and the problem is trivial. This scans perturbation width against
convergence rate and solve time to pick a defensible default.
"""

import copy
import time
import warnings

import freegs
import numpy as np

from qfb.physics import _extract_boundary, shape_from_boundary

warnings.simplefilter("ignore")

MAXITS = 25  # fail fast: non-convergence should be cheap


def reference():
    m = freegs.machine.TestTokamak()
    eq = freegs.Equilibrium(tokamak=m, Rmin=0.1, Rmax=2.0, Zmin=-1.0, Zmax=1.0, nx=65, ny=65)
    p = freegs.jtor.ConstrainPaxisIp(eq, 1e3, 2e5, 2.0)
    con = freegs.control.constrain(xpoints=[(1.1, -0.6), (1.1, 0.8)], isoflux=[(1.1, -0.6, 1.1, 0.6)])
    freegs.solve(eq, p, con)
    I0 = np.array([c.current for _, c in m.coils])
    return eq, I0


def trial(eq0, I):
    eq = copy.deepcopy(eq0)
    for (lab, _), v in zip(eq.tokamak.coils, I):
        eq.tokamak[lab].current = float(v)
    prof = freegs.jtor.ConstrainPaxisIp(eq, 1e3, 2e5, 2.0)
    t = time.perf_counter()
    try:
        freegs.solve(eq, prof, show=False, maxits=MAXITS)
        s = shape_from_boundary(_extract_boundary(eq))
    except Exception:
        s = None
    return s, time.perf_counter() - t


def main():
    eq0, I0 = reference()
    s0 = shape_from_boundary(_extract_boundary(eq0))
    print(f"reference I0 = {np.round(I0, 1)}")
    print(f"reference shape: kappa={s0.kappa:.4f} delta={s0.delta:+.4f} a={s0.a:.4f}\n")
    print(f"{'frac':>6} {'conv':>8} {'t_ok':>7} {'t_fail':>7}  {'kappa range':>22}")
    print("-" * 60)

    rng = np.random.default_rng(7)
    N = 24
    for frac in (0.02, 0.04, 0.06, 0.08, 0.12):
        ok, t_ok, t_fail, kap = 0, [], [], []
        for _ in range(N):
            I = I0 * (1 + rng.uniform(-frac, frac, I0.size))
            s, dt = trial(eq0, I)
            if s is not None and s.valid:
                ok += 1
                t_ok.append(dt)
                kap.append(s.kappa)
            else:
                t_fail.append(dt)
        krange = f"{min(kap):.3f}-{max(kap):.3f}" if kap else "n/a"
        print(
            f"{frac:>6.2f} {ok}/{N:<6} {np.mean(t_ok) if t_ok else 0:>6.2f}s "
            f"{np.mean(t_fail) if t_fail else 0:>6.2f}s  {krange:>22}"
        )


if __name__ == "__main__":
    main()
