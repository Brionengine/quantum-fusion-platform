# quantum-fusion-bench

A benchmark that asks a falsifiable question: **do quantum optimizers help with
real tokamak plasma-shaping problems?**

It runs classical and quantum optimizers against genuine free-boundary
Grad-Shafranov equilibrium solves, under an identical budget of physics
evaluations, and reports which wins.

## What this is, and what it is not

This project does **not** claim that quantum computing will unlock fusion
energy. It is built on the opposite premise: that claim is untested, widely
repeated, and worth measuring properly.

Fusion's binding constraints are tritium breeding, neutron-tolerant materials,
divertor heat exhaust, HTS magnet manufacturing, and capital. None of those are
compute-limited. What *is* genuinely useful is better optimization and control
of plasma equilibria, and there the track record is real:

- DeepMind and EPFL's Swiss Plasma Center controlled plasma shape on the **TCV**
  tokamak with deep reinforcement learning (*Nature*, 2022).
- PPPL/Princeton predicted and avoided tearing-mode instabilities on **DIII-D**
  around 300 ms ahead (*Nature*, 2024).

So the honest question is not "will quantum unlock fusion" but "does a quantum
optimizer beat CMA-ES on a plasma-shaping problem, given the same number of
equilibrium solves." This measures that.

## The pre-registered prediction

Recorded in `qfb/quantum.py` **before** the first benchmark was run:

> Both quantum methods will lose to CMA-ES and differential evolution on the
> coil-shaping problem, and `VariationalQuantumSearch` will struggle to beat
> random search. The circuit carries far more parameters than the
> 4-dimensional problem it steers, so the reparametrization inflates the search
> space rather than shrinking it.

A prediction that can fail is worth more than one written after seeing results.

## The physics

The problem is **PF coil-current shaping**: given a target plasma boundary,
find the poloidal field coil currents that produce it. Elongation and
triangularity set confinement quality and stability limits, so this is what a
tokamak's PF system exists to do.

Each evaluation is a real free-boundary Grad-Shafranov solve via
[FreeGS](https://github.com/freegs-plasma/freegs) on a 65×65 grid, returning a
separatrix from which shape parameters are computed:

```
R0    = (Rmax + Rmin) / 2          major radius
a     = (Rmax - Rmin) / 2          minor radius
kappa = (Zmax - Zmin) / 2a         elongation
delta = (R0 - R_at_extreme_Z) / a  triangularity
```

Two findings from building this shaped the design, and both are physics rather
than bugs:

1. **Arbitrary coil currents do not confine a plasma.** Cold forward solves
   from a blank flux map essentially always fail — the Picard iteration does not
   converge. The benchmark therefore warm-starts every solve from a converged
   reference equilibrium found by inverse solve, and searches a bounded
   neighbourhood of that operating point. This is also how real shape control
   works. Warm-starting turned a ~5 s failure into a ~0.3 s success.

2. **The forward problem is numerically fragile.** Even at ±2% current
   perturbation only ~42% of candidate points converge. Non-convergence is
   scored as a penalty rather than raised as an error, because a candidate that
   destroys the plasma is a legitimately bad point.

## Methodology

The comparison rests on rules that are enforced in code and covered by tests:

- **Equal budget.** Every optimizer gets the same number of objective
  evaluations. `Problem` counts its own calls and raises `BudgetExhausted`, so
  an optimizer cannot quietly buy a better score. Tested for every optimizer.
- **Multiple seeds.** Results report median, best, worst and spread. Reporting
  only the best run across seeds is the most common way benchmarks mislead.
- **Known optimum.** The target shape is generated from a known current vector
  inside the search box, so the global optimum has `f* = 0` at a known
  location. Distance-to-optimum is reported alongside objective value.
- **Random search is included.** Any method that cannot beat uniform sampling
  under an equal budget has demonstrated nothing.
- **Quantum gets the benefit of the doubt.** Quantum optimizers run on a
  noiseless simulator, and `qcbm-eda` samples from *exact* circuit
  probabilities rather than finite shots — the infinite-shot, zero-noise limit,
  strictly better than any hardware available today. A loss under these
  conditions is a strong result.

### One artifact worth knowing about

An early run had `vqc-search` scoring **0.073** on the sphere function versus
random search's 6.0 — an apparent quantum win. It was an artifact. The textbook
optima sit at the origin, which is the centre of a symmetric box, and a
variational circuit outputs `<Z> = 0` by default, which maps exactly there. The
circuit was *born sitting on the answer*.

Shifting the optimum off-centre changed the score to **2.62** — a 36×
degradation from removing an unearned advantage. `AnalyticProblem` now shifts
every optimum, and `tests/test_core.py::TestNoCentreBias` locks that in.

## Optimizers

**Classical** — `random-search`, `latin-hypercube`, `nelder-mead`, `powell`,
`differential-evolution`, `cma-es`

**Quantum** (PennyLane)

- `vqc-search` — a variational circuit reparametrizes the search space;
  `theta → <Z> → coil currents`, with a gradient-free outer loop. Included
  because it is the approach most often proposed.
- `qcbm-eda` — a quantum circuit Born machine as an estimation-of-distribution
  algorithm. The circuit's distribution over bitstrings decodes to candidate
  currents; the best form an elite set, and `theta` is gradient-stepped to raise
  their probability. The stronger of the two, since the objective never needs
  to be differentiable.

## Install

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -e ".[quantum,plasma,dev]"
```

FreeGS pulls in `shapely`, `astropy` and friends. On Debian/Kali, PEP 668 blocks
system-wide `pip`, hence the venv.

## Use

```bash
qfb smoke                                    # fast end-to-end check
qfb describe                                 # reference equilibrium + target shape
qfb bench --problem coil --budget 120        # the real benchmark
qfb bench --problem rastrigin --dim 6        # fast analytic surrogate
qfb bench --problem coil --no-quantum        # classical only
qfb bench --problem coil --out results.json
```

```bash
.venv/bin/python -m pytest tests/ -q
```

## Status

Working: physics core, six classical optimizers, two quantum optimizers,
budget-enforced harness, 25 passing tests.

Analytic problems are *not* plasma models. Results there describe search
behaviour in a given dimension and say nothing about fusion.

## License

MIT
