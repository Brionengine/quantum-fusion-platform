"""Tests for the benchmark's integrity guarantees.

These focus on the properties that make results trustworthy -- budget
enforcement, shape-metric correctness, and the absence of centre bias -- rather
than on exercising every code path. If these pass, a reported result means what
it claims to mean.
"""

import numpy as np
import pytest

from qfb.optimizers import CLASSICAL_OPTIMIZERS, RandomSearch
from qfb.physics import FREEGS_AVAILABLE, PlasmaShape, shape_from_boundary
from qfb.problems import AnalyticProblem, BudgetExhausted, Problem


def ellipse_boundary(R0=1.5, a=0.4, kappa=1.8, delta=0.0, n=200):
    """Analytic 'Miller-like' plasma boundary with known shape parameters."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = R0 + a * np.cos(t + delta * np.sin(t))
    Z = kappa * a * np.sin(t)
    return np.column_stack([R, Z])


class TestShapeMetrics:
    def test_recovers_known_ellipse(self):
        s = shape_from_boundary(ellipse_boundary(R0=1.5, a=0.4, kappa=1.8))
        assert s.valid
        assert s.R0 == pytest.approx(1.5, abs=1e-3)
        assert s.a == pytest.approx(0.4, abs=1e-3)
        assert s.kappa == pytest.approx(1.8, abs=1e-2)
        assert s.delta == pytest.approx(0.0, abs=1e-2)

    def test_positive_triangularity_is_positive(self):
        # A D-shaped plasma: extreme-Z points shifted inboard of R0.
        s = shape_from_boundary(ellipse_boundary(delta=0.4))
        assert s.valid and s.delta > 0.1

    @pytest.mark.parametrize(
        "bad",
        [
            np.zeros((3, 2)),                       # too few points
            np.full((50, 2), np.nan),               # non-finite
            np.column_stack([np.ones(50), np.linspace(-1, 1, 50)]),  # zero width
        ],
    )
    def test_rejects_degenerate_boundaries(self, bad):
        assert not shape_from_boundary(bad).valid

    def test_squeezes_trailing_singleton_axis(self):
        # FreeGS 0.8.x returns (N, 2, 1); the metric must still work.
        rz = ellipse_boundary()[:, :, None]
        assert shape_from_boundary(np.squeeze(rz)).valid


class TestBudgetEnforcement:
    """The benchmark is only fair if the budget is actually binding."""

    def test_counter_increments(self):
        p = AnalyticProblem(dim=3, kind="sphere")
        for i in range(5):
            p.objective(np.zeros(3))
            assert p.n_evals == i + 1

    def test_raises_past_budget(self):
        p = AnalyticProblem(dim=3, kind="sphere")
        p.set_budget(4)
        for _ in range(4):
            p.objective(np.zeros(3))
        with pytest.raises(BudgetExhausted):
            p.objective(np.zeros(3))

    @pytest.mark.parametrize("name", list(CLASSICAL_OPTIMIZERS))
    def test_no_optimizer_exceeds_budget(self, name):
        """Every optimizer must respect the budget -- this is the fairness test."""
        budget = 37  # deliberately not a round number
        opt = CLASSICAL_OPTIMIZERS[name]()
        result = opt.minimize(AnalyticProblem(dim=4, kind="sphere"), budget, seed=0)
        assert result.n_evals <= budget, f"{name} used {result.n_evals} > {budget}"

    def test_clips_out_of_bounds(self):
        p = AnalyticProblem(dim=2, kind="sphere")
        p.objective(np.array([1e9, -1e9]))
        assert np.all(p.history[0].x >= p.bounds[:, 0])
        assert np.all(p.history[0].x <= p.bounds[:, 1])

    def test_nonfinite_objective_is_penalized_not_raised(self):
        class Nan(Problem):
            name = "nan"

            def _objective(self, x):
                return np.nan

        p = Nan(2, np.array([[0.0, 1.0], [0.0, 1.0]]))
        assert np.isfinite(p.objective(np.array([0.5, 0.5])))


class TestNoCentreBias:
    """Analytic optima must not sit at the box centre.

    A variational circuit outputs <Z> = 0 by default, which maps to the centre
    of the box. If the optimum lived there, quantum methods would score well
    for free -- an artifact that showed up in a real run of this benchmark.
    """

    @pytest.mark.parametrize("kind", ["sphere", "rastrigin", "ackley", "rosenbrock"])
    def test_optimum_is_off_centre(self, kind):
        p = AnalyticProblem(dim=4, kind=kind)
        centre = p.bounds.mean(axis=1)
        span = np.linalg.norm(p.bounds[:, 1] - p.bounds[:, 0])
        assert np.linalg.norm(p.optimum() - centre) / span > 0.01

    def test_objective_is_zero_at_optimum(self):
        for kind in ("sphere", "rastrigin", "ackley", "rosenbrock"):
            p = AnalyticProblem(dim=4, kind=kind)
            assert p.objective(p.optimum()) == pytest.approx(0.0, abs=1e-8)

    def test_centre_is_not_optimal(self):
        p = AnalyticProblem(dim=4, kind="sphere")
        assert p.objective(p.bounds.mean(axis=1)) > 1e-3


class TestReproducibility:
    def test_same_seed_same_result(self):
        a = RandomSearch().minimize(AnalyticProblem(dim=4, kind="sphere"), 50, seed=11)
        b = RandomSearch().minimize(AnalyticProblem(dim=4, kind="sphere"), 50, seed=11)
        assert a.fx == b.fx

    def test_different_seed_differs(self):
        a = RandomSearch().minimize(AnalyticProblem(dim=4, kind="sphere"), 50, seed=1)
        b = RandomSearch().minimize(AnalyticProblem(dim=4, kind="sphere"), 50, seed=2)
        assert a.fx != b.fx


@pytest.mark.skipif(not FREEGS_AVAILABLE, reason="FreeGS not installed")
class TestPhysics:
    def test_invalid_shape_scores_penalty_not_crash(self):
        from qfb.coil_problem import NONCONVERGENCE_PENALTY, CoilShapingProblem

        assert NONCONVERGENCE_PENALTY > 1.0
        bad = PlasmaShape(np.nan, np.nan, np.nan, np.nan, valid=False)
        # shape_error must handle an invalid shape without raising.
        problem = CoilShapingProblem.__new__(CoilShapingProblem)
        problem.weights = {"kappa": 1.0}
        problem.target_shape = PlasmaShape(1.0, 0.4, 1.4, 0.3)
        assert problem.shape_error(bad) == NONCONVERGENCE_PENALTY


@pytest.mark.skipif(not FREEGS_AVAILABLE, reason="FreeGS not installed")
class TestCoilTargetIsOffCentre:
    """The coil target must not sit near the box centre.

    The box centre is I0, and a variational circuit's default <Z> = 0 maps
    exactly there. A centred target hands quantum optimizers a free head start.
    This artifact was caught in a real benchmark run: vqc-search posted the best
    distance-to-optimum of any optimizer while ranking only fourth on objective.
    """

    def test_target_is_far_from_box_centre(self):
        from qfb.coil_problem import CoilShapingProblem

        p = CoilShapingProblem(box_frac=0.05, seed=0)
        # Every coordinate should sit well away from the centre.
        assert p.centre_offset_ratio() > 0.5, p.centre_offset_ratio()

    def test_target_stays_inside_box(self):
        from qfb.coil_problem import CoilShapingProblem

        p = CoilShapingProblem(box_frac=0.05, seed=0)
        assert np.all(p.I_target >= p.bounds[:, 0])
        assert np.all(p.I_target <= p.bounds[:, 1])

    def test_optimum_has_zero_objective(self):
        from qfb.coil_problem import CoilShapingProblem

        p = CoilShapingProblem(box_frac=0.05, seed=0)
        assert p.objective(p.I_target) == pytest.approx(0.0, abs=1e-9)
