"""Grad-Shafranov equilibrium solving and plasma shape metrics.

This module wraps FreeGS (free-boundary Grad-Shafranov solver). FreeGS's API
surface has shifted across releases, so the adapter introspects what is
available and falls back to computing shape descriptors directly from the
separatrix contour -- which only needs an (R, Z) boundary array and is stable
across versions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

try:  # pragma: no cover - import guard
    import freegs

    FREEGS_AVAILABLE = True
    FREEGS_ERROR = None
except Exception as exc:  # pragma: no cover
    freegs = None
    FREEGS_AVAILABLE = False
    FREEGS_ERROR = str(exc)


@dataclass
class PlasmaShape:
    """Geometric descriptors of a plasma boundary.

    These are the standard tokamak shaping parameters: major radius R0, minor
    radius a, elongation kappa (vertical stretch) and triangularity delta
    (D-shape). Shaping directly controls confinement and stability limits, so
    hitting a target shape is a genuine control objective, not a toy one.
    """

    R0: float
    a: float
    kappa: float
    delta: float
    valid: bool = True

    def as_vector(self) -> np.ndarray:
        return np.array([self.R0, self.a, self.kappa, self.delta])


INVALID_SHAPE = PlasmaShape(np.nan, np.nan, np.nan, np.nan, valid=False)


def shape_from_boundary(rz: np.ndarray) -> PlasmaShape:
    """Derive shaping parameters from a closed separatrix contour.

    `rz` is an (N, 2) array of (R, Z) points. Definitions follow the usual
    geometric convention:
        R0    = (Rmax + Rmin) / 2
        a     = (Rmax - Rmin) / 2
        kappa = (Zmax - Zmin) / (2a)
        delta = mean upper/lower triangularity, (R0 - R_at_extreme_Z) / a
    """
    rz = np.asarray(rz, dtype=float)
    if rz.ndim != 2 or rz.shape[0] < 8 or rz.shape[1] != 2:
        return INVALID_SHAPE

    R, Z = rz[:, 0], rz[:, 1]
    if not np.all(np.isfinite(R)) or not np.all(np.isfinite(Z)):
        return INVALID_SHAPE

    Rmax, Rmin = float(R.max()), float(R.min())
    Zmax, Zmin = float(Z.max()), float(Z.min())

    R0 = 0.5 * (Rmax + Rmin)
    a = 0.5 * (Rmax - Rmin)
    if a <= 1e-6:
        return INVALID_SHAPE

    kappa = 0.5 * (Zmax - Zmin) / a
    # R at the highest and lowest points sets upper/lower triangularity.
    R_upper = float(R[np.argmax(Z)])
    R_lower = float(R[np.argmin(Z)])
    delta = 0.5 * ((R0 - R_upper) / a + (R0 - R_lower) / a)

    return PlasmaShape(R0=R0, a=a, kappa=kappa, delta=delta)


def _extract_boundary(eq) -> np.ndarray | None:
    """Pull the separatrix from a FreeGS Equilibrium, tolerating API drift.

    FreeGS 0.8.x returns (N, 2, 1) from `separatrix()` -- a trailing singleton
    axis -- so squeeze before validating. When no plasma is found the call
    raises on a None psi_bndry instead of returning empty, hence the try/except.
    """
    for attr, kwargs in (("separatrix", {"npoints": 180}), ("separatrix", {}), ("plasmaBoundary", {})):
        fn = getattr(eq, attr, None)
        if fn is None:
            continue
        try:
            rz = np.squeeze(np.asarray(fn(**kwargs), dtype=float))
        except Exception:
            continue
        if rz.ndim == 2 and rz.shape[0] >= 8 and rz.shape[1] >= 2:
            return rz[:, :2]
    return None


class TokamakEquilibrium:
    """A FreeGS free-boundary equilibrium parametrized by poloidal field currents.

    Set the PF coil currents, solve Grad-Shafranov, read back the resulting
    plasma shape. That map -- currents in, shape out -- is the function the
    optimizers are searching over.
    """

    def __init__(
        self,
        nx: int = 65,
        ny: int = 65,
        Rmin: float = 0.1,
        Rmax: float = 2.0,
        Zmin: float = -1.0,
        Zmax: float = 1.0,
        p_axis: float = 1e3,
        plasma_current: float = 2e5,
        Btor_R: float = 2.0,
    ):
        if not FREEGS_AVAILABLE:
            raise RuntimeError(f"FreeGS is not available: {FREEGS_ERROR}")
        self.grid = dict(nx=nx, ny=ny, Rmin=Rmin, Rmax=Rmax, Zmin=Zmin, Zmax=Zmax)
        self.p_axis = p_axis
        self.plasma_current = plasma_current
        self.Btor_R = Btor_R
        self._coil_labels: list[str] | None = None

    def _new_machine(self):
        return freegs.machine.TestTokamak()

    def coil_labels(self) -> list[str]:
        """Names of the controllable PF coils, in a stable order."""
        if self._coil_labels is None:
            machine = self._new_machine()
            self._coil_labels = [label for label, _ in machine.coils]
        return self._coil_labels

    @property
    def n_coils(self) -> int:
        return len(self.coil_labels())

    def reference_operating_point(
        self,
        xpoints: list[tuple[float, float]] | None = None,
        isoflux: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[np.ndarray, PlasmaShape]:
        """Find a valid equilibrium by inverse solve, returning its currents and shape.

        Arbitrary coil currents almost never produce a confined plasma -- the
        Picard iteration simply fails to converge. Real tokamak control operates
        around a reference equilibrium, so we locate one with FreeGS's
        shape-constrained inverse solver and let the optimizers search a
        bounded neighbourhood of it. That is both well-posed and physically
        faithful to how shape control actually works.
        """
        xpoints = xpoints or [(1.1, -0.6), (1.1, 0.8)]
        isoflux = isoflux or [(1.1, -0.6, 1.1, 0.6)]

        machine = self._new_machine()
        eq = freegs.Equilibrium(tokamak=machine, **self.grid)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profiles = freegs.jtor.ConstrainPaxisIp(
                eq, self.p_axis, self.plasma_current, self.Btor_R
            )
            control = freegs.control.constrain(xpoints=xpoints, isoflux=isoflux)
            freegs.solve(eq, profiles, control)

        currents = np.array([machine[label].current for label in self.coil_labels()], dtype=float)
        rz = _extract_boundary(eq)
        shape = shape_from_boundary(rz) if rz is not None else INVALID_SHAPE
        return currents, shape

    def warm_solver(
        self, maxits: int = 60, blend: float = 0.5, rtol: float = 3e-3
    ) -> "WarmStartSolver":
        """Build a solver that warm-starts every solve from a converged reference.

        Cold forward solves from a blank flux map almost always fail: FreeGS
        needs an initial psi that already contains a plasma. Starting from a
        converged reference equilibrium turns a ~5s failure into a ~0.3s
        success, which is what makes a multi-hundred-evaluation benchmark
        tractable at all.
        """
        eq0, I0, shape0 = self._reference_equilibrium()
        return WarmStartSolver(self, eq0, I0, shape0, maxits=maxits, blend=blend, rtol=rtol)

    def _reference_equilibrium(self, xpoints=None, isoflux=None):
        xpoints = xpoints or [(1.1, -0.6), (1.1, 0.8)]
        isoflux = isoflux or [(1.1, -0.6, 1.1, 0.6)]
        machine = self._new_machine()
        eq = freegs.Equilibrium(tokamak=machine, **self.grid)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            profiles = freegs.jtor.ConstrainPaxisIp(
                eq, self.p_axis, self.plasma_current, self.Btor_R
            )
            control = freegs.control.constrain(xpoints=xpoints, isoflux=isoflux)
            freegs.solve(eq, profiles, control)
        currents = np.array([machine[label].current for label in self.coil_labels()], dtype=float)
        rz = _extract_boundary(eq)
        return eq, currents, (shape_from_boundary(rz) if rz is not None else INVALID_SHAPE)

    def solve(self, currents: np.ndarray) -> PlasmaShape:
        """Solve GS for the given coil currents and return the plasma shape.

        Returns an invalid shape rather than raising when the solve diverges --
        non-convergence is a legitimate (bad) outcome for a candidate point, and
        the optimizer should see it as a penalty, not an exception.
        """
        currents = np.asarray(currents, dtype=float).ravel()
        labels = self.coil_labels()
        if currents.size != len(labels):
            raise ValueError(f"expected {len(labels)} currents, got {currents.size}")

        machine = self._new_machine()
        for label, value in zip(labels, currents):
            machine[label].current = float(value)

        eq = freegs.Equilibrium(tokamak=machine, **self.grid)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    profiles = freegs.jtor.ConstrainPaxisIp(
                        eq, self.p_axis, self.plasma_current, self.Btor_R
                    )
                except TypeError:
                    # Older FreeGS took no equilibrium argument.
                    profiles = freegs.jtor.ConstrainPaxisIp(
                        self.p_axis, self.plasma_current, self.Btor_R
                    )
                freegs.solve(eq, profiles, show=False)
        except Exception:
            return INVALID_SHAPE

        rz = _extract_boundary(eq)
        if rz is None:
            return INVALID_SHAPE
        return shape_from_boundary(rz)


class WarmStartSolver:
    """Forward Grad-Shafranov solves warm-started from a reference equilibrium.

    Holds one converged equilibrium and, for each candidate current vector,
    deep-copies it, overwrites the coil currents and re-solves from the existing
    flux map. Non-convergence returns an invalid shape rather than raising: a
    candidate that destroys the plasma is a legitimately bad point, and the
    optimizer should see a penalty, not a traceback.
    """

    def __init__(
        self,
        model: TokamakEquilibrium,
        eq0,
        I0: np.ndarray,
        shape0: PlasmaShape,
        maxits: int = 60,
        blend: float = 0.5,
        rtol: float = 3e-3,
    ):
        # Defaults come from scripts/tune_solver.py: under-relaxation (blend)
        # plus a looser tolerance lifted convergence from 4/20 to 20/20 and cut
        # solve time to ~0.3s. See scripts/validate_rtol.py for the check that
        # this tolerance does not swamp the shape signal with solver noise.
        self.model = model
        self._eq0 = eq0
        self.I0 = np.asarray(I0, dtype=float)
        self.shape0 = shape0
        self.maxits = maxits
        self.blend = blend
        self.rtol = rtol
        self.n_solves = 0
        self.n_failures = 0

    def solve(self, currents: np.ndarray) -> PlasmaShape:
        import copy

        currents = np.asarray(currents, dtype=float).ravel()
        if currents.size != self.I0.size:
            raise ValueError(f"expected {self.I0.size} currents, got {currents.size}")

        self.n_solves += 1
        eq = copy.deepcopy(self._eq0)
        for (label, _), value in zip(eq.tokamak.coils, currents):
            eq.tokamak[label].current = float(value)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                profiles = freegs.jtor.ConstrainPaxisIp(
                    eq, self.model.p_axis, self.model.plasma_current, self.model.Btor_R
                )
                freegs.solve(
                    eq, profiles, show=False, maxits=self.maxits, blend=self.blend, rtol=self.rtol
                )
            rz = _extract_boundary(eq)
            shape = shape_from_boundary(rz) if rz is not None else INVALID_SHAPE
        except Exception:
            shape = INVALID_SHAPE

        if not shape.valid:
            self.n_failures += 1
        return shape

    @property
    def failure_rate(self) -> float:
        return self.n_failures / self.n_solves if self.n_solves else 0.0
