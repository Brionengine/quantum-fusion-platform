"""quantum-fusion-bench: honest benchmarking of classical vs quantum optimizers
on real tokamak plasma-shaping problems.

The premise is deliberately falsifiable. Quantum optimizers are one backend
among several, measured against strong classical baselines under an identical
budget of Grad-Shafranov solves. If quantum methods help, this measures by how
much. If they do not, this shows that clearly too -- which is the more likely
outcome and still a useful result.
"""

__version__ = "0.1.0"

from .problems import AnalyticProblem, BudgetExhausted, Problem
from .physics import FREEGS_AVAILABLE, PlasmaShape, TokamakEquilibrium, shape_from_boundary

__all__ = [
    "AnalyticProblem",
    "BudgetExhausted",
    "Problem",
    "PlasmaShape",
    "TokamakEquilibrium",
    "shape_from_boundary",
    "FREEGS_AVAILABLE",
    "__version__",
]
