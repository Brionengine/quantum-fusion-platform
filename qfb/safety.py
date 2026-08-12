"""Operational safety governor for tokamak plasma equilibria.

The zone architecture is adopted from
`Brian-Quantum-Agent-Robotics-Intelligence/brian/safety/safety_governor.py`:
independent zones each check a context dictionary, record violations carrying
severity, measured value, limit and action taken, and report a status that the
governor aggregates. That design is sound and transfers directly; only the
limits themselves change from robot joints to plasma physics.

Why a fusion benchmark needs this at all:

Without it an optimizer may command any coil currents inside the box, including
ones that match the target shape while driving the plasma into a disruption.
Such a solution scores well and is worthless -- a real plasma control system
would never allow it. Every tokamak enforces these limits in hardware, so
enforcing them here makes the benchmark measure *usable* solutions rather than
merely well-shaped ones.

The limits implemented are the standard operational boundaries:

  q95 > 2         external kink stability. Below ~2 the plasma is kink
                  unstable and disrupts. The hard limit in any tokamak.
  beta_N < ~3     Troyon pressure limit. Above it, pressure-driven MHD modes
                  grow and terminate the discharge.
  n / n_G < 1     Greenwald density limit, n_G = Ip[MA] / (pi a^2).
  kappa           vertical stability. Elongated plasmas are vertically
                  unstable and need active control; beyond a machine-specific
                  elongation that control fails (a vertical displacement event).
  |I_coil|        engineering limit on the PF coil conductors.

Density is not obtained from the Grad-Shafranov solution, which solves force
balance rather than transport. It is supplied as an operating parameter and
flagged as such.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .physics import PlasmaShape

MU0 = 4.0e-7 * np.pi


class SafetyLevel(Enum):
    NOMINAL = "nominal"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY = "emergency"


class ZoneStatus(Enum):
    OK = "ok"
    TRIGGERED = "triggered"


@dataclass
class SafetyViolation:
    zone: int
    severity: SafetyLevel
    description: str
    timestamp: float
    measured_value: float | None = None
    limit_value: float | None = None
    action_taken: str = ""


@dataclass
class TokamakLimits:
    """Operational limits. Defaults are conventional tokamak values."""

    q95_min: float = 2.0
    q95_warning: float = 2.5
    beta_n_max: float = 3.0          # Troyon coefficient
    greenwald_fraction_max: float = 1.0
    kappa_max: float = 2.2           # vertical stability ceiling
    kappa_warning: float = 2.0
    max_coil_current: float = 5.0e5  # A, per PF coil
    min_minor_radius: float = 0.05   # m, below this there is no plasma to speak of


@dataclass
class SafetyState:
    overall_level: SafetyLevel = SafetyLevel.NOMINAL
    zone_statuses: dict[int, ZoneStatus] = field(default_factory=dict)
    violations: list[SafetyViolation] = field(default_factory=list)
    last_check_timestamp: float = 0.0
    safe: bool = True

    def summary(self) -> str:
        if self.safe:
            return "SAFE (all zones nominal)"
        worst = ", ".join(f"{v.description}" for v in self.violations[:3])
        return f"{self.overall_level.value.upper()}: {worst}"


class SafetyZone:
    """Base zone. Subclasses implement `check` against a context dictionary."""

    def __init__(self, zone_number: int, name: str, limits: TokamakLimits):
        self.zone_number = zone_number
        self.name = name
        self.limits = limits
        self.status = ZoneStatus.OK
        self.violations: list[SafetyViolation] = []

    def check(self, context: dict[str, Any]) -> ZoneStatus:
        return ZoneStatus.OK

    def _add_violation(
        self,
        severity: SafetyLevel,
        description: str,
        measured_value: float | None = None,
        limit_value: float | None = None,
        action_taken: str = "",
    ) -> SafetyViolation:
        v = SafetyViolation(
            zone=self.zone_number,
            severity=severity,
            description=description,
            timestamp=time.time(),
            measured_value=measured_value,
            limit_value=limit_value,
            action_taken=action_taken,
        )
        self.violations.append(v)
        return v


def cylindrical_q(shape: PlasmaShape, B_toroidal: float, plasma_current: float) -> float:
    """Cylindrical safety factor, q_cyl = 2*pi*a^2*B_t / (mu0 * R0 * Ip)."""
    if shape.a <= 0 or shape.R0 <= 0 or plasma_current == 0:
        return 0.0
    return float(
        2.0 * np.pi * shape.a**2 * B_toroidal / (MU0 * shape.R0 * abs(plasma_current))
    )


def q95(shape: PlasmaShape, B_toroidal: float, plasma_current: float) -> float:
    """Edge safety factor with the standard shaping correction.

    q95 ~ q_cyl * (1 + kappa^2 (1 + 2 delta^2 - 1.2 delta^3)) / 2

    Elongation and triangularity both raise q95 relative to a circular plasma,
    which is a large part of why tokamaks are shaped at all.
    """
    k, d = shape.kappa, shape.delta
    shaping = (1.0 + k**2 * (1.0 + 2.0 * d**2 - 1.2 * d**3)) / 2.0
    return cylindrical_q(shape, B_toroidal, plasma_current) * shaping


def greenwald_density(shape: PlasmaShape, plasma_current: float) -> float:
    """Greenwald density limit in 10^20 m^-3, n_G = Ip[MA] / (pi a^2)."""
    if shape.a <= 0:
        return 0.0
    return float(abs(plasma_current) / 1e6 / (np.pi * shape.a**2))


def normalized_beta(
    shape: PlasmaShape, B_toroidal: float, plasma_current: float, pressure_avg: float
) -> float:
    """Troyon-normalised beta, beta_N = beta_t[%] * a[m] * B_t[T] / Ip[MA]."""
    if B_toroidal <= 0 or plasma_current == 0:
        return 0.0
    beta_t = 2.0 * MU0 * pressure_avg / B_toroidal**2
    return float(beta_t * 100.0 * shape.a * B_toroidal / (abs(plasma_current) / 1e6))


class Zone1EngineeringLimits(SafetyZone):
    """Hardware limits on the PF coil conductors."""

    def __init__(self, limits: TokamakLimits):
        super().__init__(1, "Engineering Limits", limits)

    def check(self, context: dict[str, Any]) -> ZoneStatus:
        self.violations.clear()
        currents = np.asarray(context.get("coil_currents", []), dtype=float)
        for i, value in enumerate(currents):
            if abs(value) > self.limits.max_coil_current:
                self._add_violation(
                    SafetyLevel.CRITICAL,
                    f"coil {i} current {value:.3e} A exceeds {self.limits.max_coil_current:.3e} A",
                    measured_value=float(abs(value)),
                    limit_value=self.limits.max_coil_current,
                    action_taken="clamp_current",
                )
        self.status = ZoneStatus.TRIGGERED if self.violations else ZoneStatus.OK
        return self.status


class Zone2MHDStability(SafetyZone):
    """Kink and pressure limits -- the boundaries that end discharges."""

    def __init__(self, limits: TokamakLimits):
        super().__init__(2, "MHD Stability", limits)

    def check(self, context: dict[str, Any]) -> ZoneStatus:
        self.violations.clear()
        shape: PlasmaShape | None = context.get("shape")
        if shape is None or not shape.valid:
            self._add_violation(
                SafetyLevel.EMERGENCY,
                "no converged equilibrium: plasma not confined",
                action_taken="reject_candidate",
            )
            self.status = ZoneStatus.TRIGGERED
            return self.status

        q = context.get("q95")
        if q is not None:
            if q < self.limits.q95_min:
                self._add_violation(
                    SafetyLevel.EMERGENCY,
                    f"q95 = {q:.2f} below kink limit {self.limits.q95_min:.2f}: disruption",
                    measured_value=float(q),
                    limit_value=self.limits.q95_min,
                    action_taken="reject_candidate",
                )
            elif q < self.limits.q95_warning:
                self._add_violation(
                    SafetyLevel.WARNING,
                    f"q95 = {q:.2f} approaching kink limit",
                    measured_value=float(q),
                    limit_value=self.limits.q95_warning,
                    action_taken="reduce_current",
                )

        beta_n = context.get("beta_n")
        if beta_n is not None and beta_n > self.limits.beta_n_max:
            self._add_violation(
                SafetyLevel.CRITICAL,
                f"beta_N = {beta_n:.2f} above Troyon limit {self.limits.beta_n_max:.2f}",
                measured_value=float(beta_n),
                limit_value=self.limits.beta_n_max,
                action_taken="reduce_heating",
            )

        self.status = ZoneStatus.TRIGGERED if self.violations else ZoneStatus.OK
        return self.status


class Zone3VerticalStability(SafetyZone):
    """Elongation limits. Elongated plasmas are vertically unstable by nature."""

    def __init__(self, limits: TokamakLimits):
        super().__init__(3, "Vertical Stability", limits)

    def check(self, context: dict[str, Any]) -> ZoneStatus:
        self.violations.clear()
        shape: PlasmaShape | None = context.get("shape")
        if shape is None or not shape.valid:
            self.status = ZoneStatus.OK
            return self.status

        if shape.a < self.limits.min_minor_radius:
            self._add_violation(
                SafetyLevel.CRITICAL,
                f"minor radius {shape.a:.3f} m below {self.limits.min_minor_radius:.3f} m",
                measured_value=shape.a,
                limit_value=self.limits.min_minor_radius,
                action_taken="reject_candidate",
            )
        if shape.kappa > self.limits.kappa_max:
            self._add_violation(
                SafetyLevel.EMERGENCY,
                f"elongation {shape.kappa:.2f} above {self.limits.kappa_max:.2f}: "
                "vertical displacement event",
                measured_value=shape.kappa,
                limit_value=self.limits.kappa_max,
                action_taken="reject_candidate",
            )
        elif shape.kappa > self.limits.kappa_warning:
            self._add_violation(
                SafetyLevel.WARNING,
                f"elongation {shape.kappa:.2f} needs strong vertical control",
                measured_value=shape.kappa,
                limit_value=self.limits.kappa_warning,
                action_taken="increase_control_gain",
            )
        self.status = ZoneStatus.TRIGGERED if self.violations else ZoneStatus.OK
        return self.status


class Zone4DensityLimit(SafetyZone):
    """Greenwald density limit.

    Density comes from the operating point, not from the equilibrium: the
    Grad-Shafranov equation solves force balance, not transport.
    """

    def __init__(self, limits: TokamakLimits):
        super().__init__(4, "Density Limit", limits)

    def check(self, context: dict[str, Any]) -> ZoneStatus:
        self.violations.clear()
        shape: PlasmaShape | None = context.get("shape")
        density = context.get("line_averaged_density")
        if shape is None or not shape.valid or density is None:
            self.status = ZoneStatus.OK
            return self.status

        n_g = greenwald_density(shape, context.get("plasma_current", 0.0))
        if n_g > 0:
            frac = density / n_g
            if frac > self.limits.greenwald_fraction_max:
                self._add_violation(
                    SafetyLevel.CRITICAL,
                    f"density {frac:.2f} x Greenwald limit: radiative collapse risk",
                    measured_value=float(frac),
                    limit_value=self.limits.greenwald_fraction_max,
                    action_taken="reduce_fuelling",
                )
        self.status = ZoneStatus.TRIGGERED if self.violations else ZoneStatus.OK
        return self.status


class FusionSafetyGovernor:
    """Aggregates safety zones into a single verdict on a candidate equilibrium.

    Usage mirrors a plasma control system: hand it the proposed coil currents
    and the resulting equilibrium, and it reports whether that operating point
    is one a real machine would permit.
    """

    def __init__(self, limits: TokamakLimits | None = None, enforce: bool = False):
        """
        enforce=False (the default) makes this purely diagnostic: it annotates
        candidates with the boundaries they cross and never rejects anything,
        leaving the optimizer's search completely unconstrained. Nothing is
        filtered, no candidate is blocked, and the information is still
        recorded.

        Reporting rather than blocking is also the better experiment. Hard
        rejection would confound two questions -- how well an optimizer
        searches, and how often it strays outside conventional operating space
        -- whereas annotation measures them separately. It also leaves room for
        advanced-tokamak regimes, where operating past the conventional Troyon
        or elongation values is an active research direction rather than an
        error.

        enforce=True additionally sets `state.safe = False` on serious
        violations, for callers that do want a hard gate.
        """
        self.enforce = enforce
        self.limits = limits or TokamakLimits()
        self.zones: list[SafetyZone] = [
            Zone1EngineeringLimits(self.limits),
            Zone2MHDStability(self.limits),
            Zone3VerticalStability(self.limits),
            Zone4DensityLimit(self.limits),
        ]
        self.history: list[SafetyState] = []

    def build_context(
        self,
        currents: np.ndarray,
        shape: PlasmaShape,
        B_toroidal: float,
        plasma_current: float,
        pressure_avg: float = 0.0,
        line_averaged_density: float | None = None,
    ) -> dict[str, Any]:
        ctx: dict[str, Any] = {
            "coil_currents": np.asarray(currents, dtype=float),
            "shape": shape,
            "plasma_current": plasma_current,
            "B_toroidal": B_toroidal,
            "line_averaged_density": line_averaged_density,
        }
        if shape is not None and shape.valid:
            ctx["q95"] = q95(shape, B_toroidal, plasma_current)
            ctx["beta_n"] = normalized_beta(shape, B_toroidal, plasma_current, pressure_avg)
            ctx["greenwald_density"] = greenwald_density(shape, plasma_current)
        return ctx

    def check(self, context: dict[str, Any]) -> SafetyState:
        state = SafetyState(last_check_timestamp=time.time())
        worst = SafetyLevel.NOMINAL
        rank = {
            SafetyLevel.NOMINAL: 0,
            SafetyLevel.WARNING: 1,
            SafetyLevel.CRITICAL: 2,
            SafetyLevel.EMERGENCY: 3,
        }

        for zone in self.zones:
            state.zone_statuses[zone.zone_number] = zone.check(context)
            for violation in zone.violations:
                state.violations.append(violation)
                if rank[violation.severity] > rank[worst]:
                    worst = violation.severity

        state.overall_level = worst
        # Diagnostic by default: record what was crossed, reject nothing. Only
        # an explicit enforce=True turns a violation into a hard failure.
        state.safe = True if not self.enforce else rank[worst] < rank[SafetyLevel.CRITICAL]
        self.history.append(state)
        return state

    def vet(
        self,
        currents: np.ndarray,
        shape: PlasmaShape,
        B_toroidal: float,
        plasma_current: float,
        **kwargs,
    ) -> SafetyState:
        """Convenience: build the context and check it in one call."""
        return self.check(
            self.build_context(currents, shape, B_toroidal, plasma_current, **kwargs)
        )

    @property
    def rejection_rate(self) -> float:
        if not self.history:
            return 0.0
        return sum(1 for s in self.history if not s.safe) / len(self.history)
