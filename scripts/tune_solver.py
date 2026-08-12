"""Tune the Picard solve for convergence rate.

At 42% convergence the objective landscape is mostly penalty plateau, which
makes for a weak benchmark. Two levers are worth testing:

  blend  -- under-relaxation of the Picard fixed-point iteration. Standard
            remedy for oscillating fixed-point solvers.
  maxits -- more iterations, at the cost of slower failures.

Also tested: constraining the up/down coil pairs to move together. Elongated
tokamak plasmas are genuinely vertically unstable, so independent up/down
perturbations can drive a vertical displacement event rather than a new
equilibrium -- a physics failure, not a numerical one.
"""

import copy
import time
import warnings

import freegs
import numpy as np

from qfb.physics import _extract_boundary, shape_from_boundary

warnings.simplefilter("ignore")


def reference(nx=65, ny=65):
    m = freegs.machine.TestTokamak()
    eq = freegs.Equilibrium(tokamak=m, Rmin=0.1, Rmax=2.0, Zmin=-1.0, Zmax=1.0, nx=nx, ny=ny)
    p = freegs.jtor.ConstrainPaxisIp(eq, 1e3, 2e5, 2.0)
    con = freegs.control.constrain(xpoints=[(1.1, -0.6), (1.1, 0.8)], isoflux=[(1.1, -0.6, 1.1, 0.6)])
    freegs.solve(eq, p, con)
    return eq, np.array([c.current for _, c in m.coils])


def trial(eq0, I, maxits, blend, rtol):
    eq = copy.deepcopy(eq0)
    for (lab, _), v in zip(eq.tokamak.coils, I):
        eq.tokamak[lab].current = float(v)
    prof = freegs.jtor.ConstrainPaxisIp(eq, 1e3, 2e5, 2.0)
    t = time.perf_counter()
    try:
        freegs.solve(eq, prof, show=False, maxits=maxits, blend=blend, rtol=rtol)
        s = shape_from_boundary(_extract_boundary(eq))
    except Exception:
        s = None
    return s, time.perf_counter() - t


def perturb(I0, frac, rng, paired):
    """Perturb coil currents, optionally keeping up/down pairs symmetric.

    TestTokamak coil order is [P1L, P1U, P2L, P2U], so pairing means indices
    (0,1) share a perturbation and (2,3) share another -- preserving up/down
    symmetry and suppressing the vertically unstable mode.
    """
    if not paired:
        return I0 * (1 + rng.uniform(-frac, frac, I0.size))
    d1, d2 = rng.uniform(-frac, frac, 2)
    return I0 * (1 + np.array([d1, d1, d2, d2]))


def main():
    eq0, I0 = reference()
    N = 20
    print(f"I0 = {np.round(I0, 1)}   ({N} trials per config)\n")
    print(f"{'paired':>7} {'frac':>5} {'maxits':>7} {'blend':>6} {'rtol':>7} {'conv':>8} {'t_ok':>7}")
    print("-" * 60)

    configs = [
        (False, 0.04, 25, 0.0, 1e-3),   # current default, for reference
        (False, 0.04, 60, 0.0, 1e-3),   # more iterations
        (False, 0.04, 60, 0.5, 1e-3),   # under-relaxation
        (False, 0.04, 60, 0.5, 3e-3),   # + looser tolerance
        (True, 0.04, 60, 0.5, 1e-3),    # symmetric pairs
        (True, 0.08, 60, 0.5, 1e-3),    # symmetric pairs, wider box
        (True, 0.15, 60, 0.5, 1e-3),    # symmetric pairs, much wider box
    ]

    for paired, frac, maxits, blend, rtol in configs:
        rng = np.random.default_rng(3)
        ok, t_ok = 0, []
        for _ in range(N):
            s, dt = trial(eq0, perturb(I0, frac, rng, paired), maxits, blend, rtol)
            if s is not None and s.valid:
                ok += 1
                t_ok.append(dt)
        print(
            f"{str(paired):>7} {frac:>5.2f} {maxits:>7} {blend:>6.1f} {rtol:>7.0e} "
            f"{ok}/{N:<6} {np.mean(t_ok) if t_ok else 0:>6.2f}s"
        )


if __name__ == "__main__":
    main()
