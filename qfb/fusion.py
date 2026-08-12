"""Fusion performance analysis: does a given design reach fusion conditions?

This is the bridge from equilibrium geometry to fusion physics. The
Grad-Shafranov solver answers "what shape is the plasma"; this answers "would a
plasma of that shape, at a given density and temperature, actually produce
fusion power, and how much."

What this module can and cannot do, stated plainly:

  CAN: predict whether a *design* reaches breakeven or ignition, from
       well-established physics -- Bosch-Hale reaction rates, the IPB98(y,2)
       confinement scaling, and a zero-dimensional power balance. This is how
       real reactor design studies are done (PROCESS, systems codes).

  CANNOT: produce fusion energy, or establish that a physical machine will
       work. A favourable number here is a statement about a design on paper.
       Every fusion device ever built has underperformed its 0-D prediction to
       some degree, because 0-D models omit transport, impurities, MHD limits,
       and engineering reality.

The zero-dimensional treatment is the standard first-cut tool, and its
limitations are exactly why it is a first cut: it assumes profiles rather than
solving transport, and it uses an empirical confinement scaling fitted to
existing machines, which is extrapolation when applied to larger ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .physics import PlasmaShape

# --- physical constants ---------------------------------------------------
E_DT_TOTAL_MEV = 17.59        # D + T -> alpha (3.52 MeV) + n (14.07 MeV)
E_ALPHA_MEV = 3.52            # the part that stays and heats the plasma
MEV_TO_J = 1.602176634e-13
KEV_TO_J = 1.602176634e-16

# Bosch-Hale (1992) parametrization of the D-T reaction rate, Table VII.
# Valid 0.2-100 keV; returns <sigma v> in m^3/s.
_BH_DT = dict(
    BG=34.3827,            # Gamow constant, keV^(1/2)
    MRC2=1124656.0,        # reduced mass energy, keV
    C1=1.17302e-9, C2=1.51361e-2, C3=7.51886e-2, C4=4.60643e-3,
    C5=1.35000e-2, C6=-1.06750e-4, C7=1.36600e-5,
)


def dt_reactivity(T_keV: float | np.ndarray) -> np.ndarray:
    """Maxwellian-averaged D-T reactivity <sigma v> in m^3/s.

    Bosch-Hale parametrization. Peaks near 64 keV, but reactors operate near
    10-20 keV because confinement and beta limits dominate above that.
    """
    T = np.asarray(T_keV, dtype=float)
    T = np.clip(T, 0.2, 100.0)  # parametrization validity range
    p = _BH_DT

    theta = T / (
        1.0
        - (T * (p["C2"] + T * (p["C4"] + T * p["C6"])))
        / (1.0 + T * (p["C3"] + T * (p["C5"] + T * p["C7"])))
    )
    xi = (p["BG"] ** 2 / (4.0 * theta)) ** (1.0 / 3.0)
    sigma_v_cm3 = p["C1"] * theta * np.sqrt(xi / (p["MRC2"] * T**3)) * np.exp(-3.0 * xi)
    return sigma_v_cm3 * 1e-6  # cm^3/s -> m^3/s


def plasma_volume(shape: PlasmaShape) -> float:
    """Plasma volume for an elongated torus, V = 2 pi^2 R0 a^2 kappa."""
    if not shape.valid:
        return 0.0
    return float(2.0 * np.pi**2 * shape.R0 * shape.a**2 * shape.kappa)


def fusion_power_density(n_e: float, T_keV: float) -> float:
    """D-T fusion power density in W/m^3 for a 50:50 fuel mix.

    With n_D = n_T = n_e/2, the reaction rate is n_D n_T <sigma v> =
    n_e^2 <sigma v> / 4.
    """
    rate = 0.25 * n_e**2 * float(dt_reactivity(T_keV))
    return rate * E_DT_TOTAL_MEV * MEV_TO_J


def bremsstrahlung_power_density(n_e: float, T_keV: float, Z_eff: float = 1.5) -> float:
    """Bremsstrahlung radiation loss in W/m^3.

    Unavoidable: accelerating charges radiate. This sets a hard lower bound on
    the temperature at which any fuel can ignite.
    """
    return 5.35e-37 * Z_eff * n_e**2 * np.sqrt(max(T_keV, 0.0))


def confinement_time_ipb98(
    shape: PlasmaShape,
    plasma_current_MA: float,
    B_toroidal: float,
    n_e19: float,
    P_heat_MW: float,
    isotope_mass: float = 2.5,
) -> float:
    """Energy confinement time from the IPB98(y,2) H-mode scaling, in seconds.

        tau_E = 0.0562 Ip^0.93 B^0.15 n19^0.41 P^-0.69 R^1.97 kappa^0.78
                eps^0.58 M^0.19

    This is an empirical fit to a multi-machine database, not a first-principles
    result. Applying it to machines larger than those in the database is
    extrapolation, and it is the single largest source of uncertainty in any
    reactor performance projection.
    """
    if not shape.valid or P_heat_MW <= 0 or shape.R0 <= 0:
        return 0.0
    eps = shape.a / shape.R0
    return float(
        0.0562
        * plasma_current_MA**0.93
        * B_toroidal**0.15
        * n_e19**0.41
        * P_heat_MW**-0.69
        * shape.R0**1.97
        * shape.kappa**0.78
        * eps**0.58
        * isotope_mass**0.19
    )


@dataclass
class FusionPerformance:
    """Zero-dimensional fusion performance of a design point."""

    n_e: float                    # m^-3
    T_keV: float
    volume: float                 # m^3
    P_fusion_MW: float
    P_alpha_MW: float
    P_brems_MW: float
    P_heat_MW: float              # external heating required
    tau_E: float                  # s
    Q: float                      # P_fusion / P_external
    triple_product: float         # n T tau_E, keV s m^-3
    lawson_ratio: float           # against the ignition threshold
    ignited: bool
    breakeven: bool
    converged: bool = True        # did the power balance reach a steady state?

    def report(self) -> str:
        if not self.converged:
            return (
                f"  n_e = {self.n_e:.3e} m^-3   T = {self.T_keV:.1f} keV   "
                f"V = {self.volume:.2f} m^3\n"
                f"  P_fusion = {self.P_fusion_MW:.4g} MW\n"
                f"  NO STEADY STATE: the power balance does not converge. Lower\n"
                f"  confinement demands more heating, which lowers confinement\n"
                f"  further. This design cannot hold a plasma at this n and T --\n"
                f"  the runaway is the physical answer, so tau_E and Q are not\n"
                f"  meaningful here and are omitted."
            )
        verdict = (
            "IGNITED" if self.ignited
            else "BREAKEVEN (Q>1)" if self.breakeven
            else "sub-breakeven"
        )
        return (
            f"  n_e = {self.n_e:.3e} m^-3   T = {self.T_keV:.1f} keV   "
            f"V = {self.volume:.2f} m^3\n"
            f"  P_fusion = {self.P_fusion_MW:.4g} MW   "
            f"P_alpha = {self.P_alpha_MW:.4g} MW   "
            f"P_brems = {self.P_brems_MW:.4g} MW\n"
            f"  tau_E = {self.tau_E:.4g} s   "
            f"n*T*tau = {self.triple_product:.3e} keV s m^-3\n"
            f"  Q = {self.Q:.4g}   Lawson ratio = {self.lawson_ratio:.4g}   -> {verdict}"
        )


# Ignition requires roughly n T tau_E > 3e21 keV s m^-3 for D-T near 15 keV.
LAWSON_IGNITION_TRIPLE_PRODUCT = 3.0e21


def evaluate_performance(
    shape: PlasmaShape,
    n_e: float,
    T_keV: float,
    plasma_current_MA: float,
    B_toroidal: float,
    Z_eff: float = 1.5,
    P_heat_guess_MW: float = 10.0,
) -> FusionPerformance:
    """Zero-dimensional fusion performance for one operating point.

    The heating power is solved self-consistently: confinement depends on
    heating power, which depends on the losses, which depend on confinement.
    A few fixed-point iterations settle it.
    """
    V = plasma_volume(shape)
    if V <= 0:
        return FusionPerformance(n_e, T_keV, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, False)

    P_fus_MW = fusion_power_density(n_e, T_keV) * V / 1e6
    P_alpha_MW = P_fus_MW * (E_ALPHA_MEV / E_DT_TOTAL_MEV)
    P_brems_MW = bremsstrahlung_power_density(n_e, T_keV, Z_eff) * V / 1e6

    # Stored thermal energy: W = 3 n T V (electrons plus ions).
    W_J = 3.0 * n_e * (T_keV * KEV_TO_J) * V
    n_e19 = n_e / 1e19

    P_heat = max(P_heat_guess_MW, 0.1)
    tau_E = 0.0
    converged = False
    # A design far from viable has no steady state at all: weaker confinement
    # demands more heating, which weakens confinement further. The iteration
    # then runs away, and the runaway is itself the physical answer. Detect it
    # rather than reporting the meaningless number it converges toward.
    RUNAWAY_POWER_MW = 1e5
    for _ in range(200):
        tau_E = confinement_time_ipb98(
            shape, plasma_current_MA, B_toroidal, n_e19, P_heat + P_alpha_MW
        )
        if tau_E <= 0:
            break
        # Steady state: transport losses plus radiation are met by alpha
        # heating plus external heating.
        P_loss_MW = W_J / tau_E / 1e6 + P_brems_MW
        P_required = max(P_loss_MW - P_alpha_MW, 0.0)
        P_new = 0.5 * P_heat + 0.5 * P_required  # damped, for stability

        if P_new > RUNAWAY_POWER_MW:
            converged = False
            break
        if abs(P_new - P_heat) <= 1e-4 * max(P_heat, 1e-9):
            P_heat = P_new
            converged = True
            break
        P_heat = P_new

    if not converged:
        return FusionPerformance(
            n_e=n_e, T_keV=T_keV, volume=V,
            P_fusion_MW=P_fus_MW, P_alpha_MW=P_alpha_MW, P_brems_MW=P_brems_MW,
            P_heat_MW=float("inf"), tau_E=0.0, Q=0.0,
            triple_product=0.0, lawson_ratio=0.0,
            ignited=False, breakeven=False, converged=False,
        )

    triple = n_e * T_keV * tau_E
    Q = P_fus_MW / P_heat if P_heat > 1e-9 else float("inf")

    return FusionPerformance(
        n_e=n_e,
        T_keV=T_keV,
        volume=V,
        P_fusion_MW=P_fus_MW,
        P_alpha_MW=P_alpha_MW,
        P_brems_MW=P_brems_MW,
        P_heat_MW=P_heat,
        tau_E=tau_E,
        Q=Q,
        triple_product=triple,
        lawson_ratio=triple / LAWSON_IGNITION_TRIPLE_PRODUCT,
        ignited=bool(P_alpha_MW >= (W_J / tau_E / 1e6 + P_brems_MW)) if tau_E > 0 else False,
        breakeven=bool(Q >= 1.0),
        converged=True,
    )


def scan_operating_space(
    shape: PlasmaShape,
    plasma_current_MA: float,
    B_toroidal: float,
    densities: np.ndarray | None = None,
    temperatures: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q over a density-temperature grid -- a POPCON plot in array form.

    Returns (densities, temperatures, Q) with Q indexed [density, temperature].
    """
    densities = densities if densities is not None else np.logspace(19, 21, 25)
    temperatures = temperatures if temperatures is not None else np.linspace(2, 40, 25)
    Q = np.zeros((len(densities), len(temperatures)))
    for i, n in enumerate(densities):
        for j, T in enumerate(temperatures):
            Q[i, j] = evaluate_performance(shape, n, T, plasma_current_MA, B_toroidal).Q
    return densities, temperatures, Q
