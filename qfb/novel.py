"""Novel optimizers for the plasma-shaping problem.

Three methods, motivated directly by what the 6-seed benchmark showed:

`vqc-search` won the median while having the *worst* best-case, and its spread
was remarkably tight (0.00097 to 0.00138). `nelder-mead` was the reverse: a
best run of 5.7e-05, seventeen times better than anything the circuit reached,
but a worst run of 0.024. Consistency and capability were split across
different methods, and nothing combined them.

  1. `ResponseMatrixOptimizer` -- physics-informed Gauss-Newton. Estimates the
     shape response matrix and solves for the correction directly instead of
     searching for it. This is what a real tokamak plasma control system does.

  2. `TrustRegionBO` -- trust-region Bayesian optimization, the standard
     approach when each evaluation is expensive. At ~1 s per Grad-Shafranov
     solve, spending compute to choose the next point is obviously worthwhile.

  3. `QuantumKernelBO` -- the same loop with a quantum kernel in the surrogate.
     This is a live research direction and a fair test: identical algorithm,
     identical budget, only the kernel differs, so any difference is
     attributable to the kernel rather than to the optimizer around it.

PRE-REGISTERED PREDICTION (recorded before running any of these):
    ResponseMatrixOptimizer will beat every method in the benchmark by a wide
    margin -- likely one to two orders of magnitude on median objective -- and
    will do it in roughly 15-25 evaluations rather than 80. The shape response
    to small coil-current changes is close to linear, so a Gauss-Newton step
    computes the correction that every other method is reduced to searching
    for blindly.

    If that holds, the lesson is not that one optimizer is better. It is that
    exploiting the structure of the physics beats generic search, quantum or
    classical, by a margin no choice of search algorithm closes. That would
    make it the most useful result this benchmark produces.
"""

from __future__ import annotations

import numpy as np

from .optimizers import Optimizer
from .problems import BudgetExhausted, Problem


class ResponseMatrixOptimizer(Optimizer):
    """Gauss-Newton on the plasma shape response matrix.

    Real tokamak shape control precomputes a response matrix -- the Jacobian of
    shape parameters with respect to coil currents -- and closes a feedback loop
    on it. Small current changes produce nearly linear shape changes, so the
    correction is computable rather than searchable.

    Each iteration:
        1. evaluate the residual vector at the current point      (1 eval)
        2. estimate the Jacobian by forward differences           (dim evals)
        3. solve the damped least-squares system for a step
        4. accept it if it improves, otherwise shrink the trust radius

    Damping (Levenberg-Marquardt) matters because the response matrix is
    ill-conditioned: several coil combinations produce nearly the same shape
    change, which is the same non-injectivity that let `vqc-search` score well
    while sitting far from the true optimum.
    """

    name = "response-matrix"

    def __init__(self, fd_step: float = 2e-3, damping: float = 1e-3, trust_radius: float = 0.5):
        self.fd_step = fd_step          # finite-difference step, fraction of box half-width
        self.damping = damping          # Levenberg-Marquardt regularization
        self.trust_radius = trust_radius

    def _residual(self, problem: Problem, x: np.ndarray) -> np.ndarray:
        if hasattr(problem, "residual_vector"):
            return np.asarray(problem.residual_vector(x), dtype=float)
        # Fall back to the scalar objective as a 1-vector so the method still
        # runs on problems that expose no structure.
        return np.array([problem.objective(x)])

    @staticmethod
    def _is_dead(r: np.ndarray) -> bool:
        """True when the equilibrium failed to converge at this point.

        A non-converged point carries no gradient information: every residual
        is the penalty constant, so the Jacobian comes back identically zero,
        the Gauss-Newton step is zero, and the method would otherwise spend its
        whole budget shrinking a trust region around a dead point. Detecting
        this and resampling immediately is what makes the optimizer usable.
        """
        return bool(np.all(np.abs(r) >= 1.0))

    def _find_live_start(
        self, problem: Problem, budget: int, rng: np.random.Generator, max_tries: int = 12
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Sample until an evaluation converges, so the Jacobian is meaningful."""
        for _ in range(max_tries):
            if problem.n_evals >= budget:
                return None, None
            x = problem.random_x(rng)
            r = self._residual(problem, x)
            if not self._is_dead(r):
                return x, r
        return None, None

    def _run(self, problem: Problem, budget: int, rng: np.random.Generator) -> None:
        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
        half_width = 0.5 * (hi - lo)
        radius = self.trust_radius

        x, r = self._find_live_start(problem, budget, rng)
        if x is None:
            return

        first = True
        while problem.n_evals < budget:
            if not first:
                r = self._residual(problem, x)
            first = False

            # Drifted into a non-converged region: restart rather than stall.
            if self._is_dead(r):
                x, r = self._find_live_start(problem, budget, rng)
                if x is None:
                    return
                radius = self.trust_radius

            cost = float(np.linalg.norm(r))

            # Jacobian by forward differences: dim evaluations.
            if problem.n_evals + problem.dim >= budget:
                break
            J = np.zeros((r.size, problem.dim))
            for j in range(problem.dim):
                step = self.fd_step * half_width[j]
                x_pert = np.clip(x.copy(), lo, hi)
                x_pert[j] = np.clip(x_pert[j] + step, lo[j], hi[j])
                actual = x_pert[j] - x[j]
                if abs(actual) < 1e-12:
                    continue
                J[:, j] = (self._residual(problem, x_pert) - r) / actual

            # Damped least squares: (J'J + lambda I) dx = -J'r
            JtJ = J.T @ J
            scale = np.trace(JtJ) / max(problem.dim, 1)
            lam = self.damping * (scale if scale > 0 else 1.0)
            try:
                dx = np.linalg.solve(JtJ + lam * np.eye(problem.dim), -J.T @ r)
            except np.linalg.LinAlgError:
                dx = -J.T @ r

            # Restrict the step to the trust region, measured in box widths.
            rel = np.max(np.abs(dx) / half_width) if np.all(half_width > 0) else 0.0
            if rel > radius and rel > 0:
                dx *= radius / rel

            improved = False
            for shrink in (1.0, 0.5, 0.25):
                if problem.n_evals >= budget:
                    break
                candidate = np.clip(x + shrink * dx, lo, hi)
                r_new = self._residual(problem, candidate)
                if float(np.linalg.norm(r_new)) < cost:
                    x = candidate
                    radius = min(radius * 1.5, self.trust_radius)
                    improved = True
                    break

            if not improved:
                radius *= 0.4
                if radius < 1e-4:
                    # Converged or stuck: restart elsewhere with the remaining budget.
                    x = problem.random_x(rng)
                    radius = self.trust_radius


class _GPSurrogate:
    """Minimal Gaussian-process regressor with a pluggable kernel.

    Written directly rather than pulled from scikit-learn so that the classical
    and quantum variants share one code path and differ only in the kernel --
    otherwise a measured difference could come from the surrounding machinery
    instead of the kernel itself.
    """

    def __init__(self, kernel, noise: float = 1e-6):
        self.kernel = kernel
        self.noise = noise
        self.X: np.ndarray | None = None
        self.y: np.ndarray | None = None
        self._alpha = None
        self._K = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_GPSurrogate":
        self.X = np.atleast_2d(X)
        self.y = np.asarray(y, dtype=float).ravel()
        self._y_mean = float(self.y.mean())
        self._y_std = float(self.y.std()) or 1.0
        y_norm = (self.y - self._y_mean) / self._y_std

        K = self.kernel(self.X, self.X) + self.noise * np.eye(len(self.X))
        try:
            self._L = np.linalg.cholesky(K)
            self._alpha = np.linalg.solve(self._L.T, np.linalg.solve(self._L, y_norm))
        except np.linalg.LinAlgError:
            self._L = None
            self._alpha = np.linalg.pinv(K) @ y_norm
        self._K = K
        return self

    def predict(self, Xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = np.atleast_2d(Xs)
        Ks = self.kernel(Xs, self.X)
        mu = Ks @ self._alpha * self._y_std + self._y_mean

        if self._L is not None:
            v = np.linalg.solve(self._L, Ks.T)
            var = np.diag(self.kernel(Xs, Xs)) - np.sum(v**2, axis=0)
        else:
            var = np.diag(self.kernel(Xs, Xs)) - np.sum((Ks @ np.linalg.pinv(self._K)) * Ks, axis=1)
        sigma = np.sqrt(np.clip(var, 1e-12, None)) * self._y_std
        return mu, sigma


def rbf_kernel(length_scale: float = 0.3, variance: float = 1.0):
    """Squared-exponential kernel on the unit cube."""

    def k(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        A, B = np.atleast_2d(A), np.atleast_2d(B)
        d2 = np.sum(A**2, 1)[:, None] + np.sum(B**2, 1)[None, :] - 2 * A @ B.T
        return variance * np.exp(-0.5 * np.clip(d2, 0, None) / length_scale**2)

    return k


class TrustRegionBO(Optimizer):
    """Trust-region Bayesian optimization with expected improvement.

    Each Grad-Shafranov solve costs about a second, which makes it clearly worth
    spending computation to choose the next point well. The trust region keeps
    the surrogate local, where a stationary kernel is a defensible model of a
    physically smooth response.
    """

    name = "trust-region-bo"

    def __init__(self, n_init: int = 12, length_scale: float = 0.3, radius: float = 0.35):
        self.n_init = n_init
        self.length_scale = length_scale
        self.radius0 = radius

    def _make_kernel(self):
        return rbf_kernel(self.length_scale)

    @staticmethod
    def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float) -> np.ndarray:
        from scipy.stats import norm

        sigma = np.clip(sigma, 1e-12, None)
        z = (best - mu) / sigma
        return (best - mu) * norm.cdf(z) + sigma * norm.pdf(z)

    def _run(self, problem: Problem, budget: int, rng: np.random.Generator) -> None:
        lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
        to_unit = lambda x: (x - lo) / (hi - lo)

        n_init = min(self.n_init, budget)
        U = rng.random((n_init, problem.dim))
        y = []
        for u in U:
            y.append(problem.objective(problem.unit_to_bounds(u)))
        U, y = list(U), list(y)

        radius = self.radius0
        while problem.n_evals < budget:
            best_i = int(np.argmin(y))
            centre, best = U[best_i], y[best_i]

            gp = _GPSurrogate(self._make_kernel()).fit(np.array(U), np.array(y))

            # Candidates drawn inside the trust region around the incumbent.
            n_cand = 256
            cands = np.clip(
                centre + rng.uniform(-radius, radius, (n_cand, problem.dim)), 0.0, 1.0
            )
            mu, sigma = gp.predict(cands)
            pick = cands[int(np.argmax(self._expected_improvement(mu, sigma, best)))]

            try:
                value = problem.objective(problem.unit_to_bounds(pick))
            except BudgetExhausted:
                break
            U.append(pick)
            y.append(value)

            # Standard trust-region bookkeeping.
            if value < best:
                radius = min(radius * 1.3, 1.0)
            else:
                radius *= 0.75
                if radius < 0.02:
                    radius = self.radius0


class QuantumKernelBO(TrustRegionBO):
    """Trust-region BO with a quantum-kernel surrogate.

    The kernel is the fidelity between data-encoded quantum states,
    k(x, x') = |<phi(x)|phi(x')>|^2, computed on a noiseless simulator. Only
    the kernel differs from `TrustRegionBO`; the acquisition, trust region and
    budget are identical, so any measured difference is attributable to the
    kernel and not to the loop around it.

    Quantum kernels have no proven advantage for this class of problem, and
    published comparisons frequently find them at or below a tuned RBF kernel.
    This measures it here rather than assuming either way.
    """

    name = "quantum-kernel-bo"

    def __init__(self, n_init: int = 12, radius: float = 0.35, n_layers: int = 2):
        super().__init__(n_init=n_init, radius=radius)
        self.n_layers = n_layers
        import pennylane as qml  # fail fast if unavailable

        self._qml = qml

    def _make_kernel(self):
        qml = self._qml

        def feature_map_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
            A, B = np.atleast_2d(A), np.atleast_2d(B)
            n_wires = A.shape[1]
            dev = qml.device("default.qubit", wires=n_wires)

            def encode(x):
                # Angle encoding with entanglement, repeated over layers. Scaling
                # the unit cube to [0, pi] uses the full Bloch rotation range.
                for _ in range(self.n_layers):
                    for w in range(n_wires):
                        qml.RY(np.pi * x[w], wires=w)
                    for w in range(n_wires - 1):
                        qml.CNOT(wires=[w, w + 1])

            @qml.qnode(dev)
            def overlap(x1, x2):
                encode(x1)
                qml.adjoint(encode)(x2)
                return qml.probs(wires=range(n_wires))

            K = np.zeros((len(A), len(B)))
            for i, a in enumerate(A):
                for j, b in enumerate(B):
                    # Fidelity is the probability of returning to |0...0>.
                    K[i, j] = float(overlap(a, b)[0])
            return K

        return feature_map_kernel


NOVEL_OPTIMIZERS = {
    "response-matrix": ResponseMatrixOptimizer,
    "trust-region-bo": TrustRegionBO,
    "quantum-kernel-bo": QuantumKernelBO,
}
