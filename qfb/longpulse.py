"""Long-pulse physics: what actually limits how long a tokamak can run.

The fusion performance model answers "would this design produce power." It says
nothing about *duration*, and duration is a separate problem with its own
binding constraints. This module implements the ones that matter:

  current drive     A tokamak's plasma current is normally driven inductively
                    by a transformer, and a transformer runs out of flux. Pulse
                    length is set by volt-second balance unless the current is
                    driven non-inductively. This is the single hardest limit on
                    pulse length and the reason steady-state operation is a
                    research programme in its own right.

  divertor          Exhaust power arrives on a very narrow strip. Steady-state
                    tungsten tolerates roughly 10 MW/m^2; above that it melts.

  impurities        High-Z impurities eroded from the wall accumulate in the
                    core, radiate strongly, and eventually cause radiative
                    collapse. Longer pulses accumulate more.

  ELMs              Edge-localised modes dump pedestal energy onto the divertor
                    in bursts. Tolerable per-event energy density is what
                    limits their acceptable size.

All of this is zero-dimensional: analytic scalings and volume averages, not
transport or MHD solutions. That is the standard first-cut tool for reactor
design, and its limitations are real -- these formulas are empirical fits or
reduced models, and the confinement and heat-flux scalings in particular are
extrapolations when applied beyond the machines they were fitted to.

NOT MODELLED, and not claimed: real-time control, plasma-wall interaction and
fuel retention, neoclassical tearing modes, RF coupling physics, magnet
thermal transients, or anything validated against experimental data. See the
README for the honest boundary of this package.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fusion import E_ALPHA_MEV, E_DT_TOTAL_MEV, plasma_volume
from .physics import PlasmaShape

MU0 = 4.0e-7 * np.pi
KEV_TO_J = 1.602176634e-16

# Steady-state heat flux a tungsten monoblock divertor can survive.
DIVERTOR_LIMIT_MW_M2 = 10.0
# Per-ELM energy density above which tungsten melts or ablates.
ELM_LIMIT_MJ_M2 = 0.5


# --------------------------------------------------------------------------
# Machine definitions
# --------------------------------------------------------------------------

@dataclass
class MachineDesign:
    """A tokamak design point. Values are approximate published parameters."""

    name: str
    shape: PlasmaShape
    B_toroidal: float          # T, on axis
    plasma_current_MA: float
    flux_swing_Wb: float       # available volt-seconds from the solenoid
    fuel: str = "D-D"          # deuterium machines produce negligible fusion power
    Z_eff: float = 1.8
    notes: str = ""

    @property
    def aspect_ratio(self) -> float:
        return self.shape.R0 / self.shape.a

    @property
    def epsilon(self) -> float:
        return self.shape.a / self.shape.R0

    @property
    def volume(self) -> float:
        return plasma_volume(self.shape)

    def poloidal_field(self) -> float:
        """Poloidal field at the plasma edge, B_pol = mu0 Ip / perimeter.

        The elongated perimeter uses the standard approximation
        2 pi a sqrt((1 + kappa^2) / 2).
        """
        perimeter = 2 * np.pi * self.shape.a * np.sqrt((1 + self.shape.kappa**2) / 2)
        return float(MU0 * self.plasma_current_MA * 1e6 / perimeter)


# Published approximate parameters. Flux swing values are order-of-magnitude
# where not publicly precise, and are flagged as such in `notes`.
MACHINES: dict[str, MachineDesign] = {
    "EAST": MachineDesign(
        "EAST (China)", PlasmaShape(1.85, 0.45, 1.9, 0.5), 3.5, 1.0, 10.0,
        fuel="D-D", notes="1066 s H-mode, Jan 2025. Deuterium; no tritium system.",
    ),
    "KSTAR": MachineDesign(
        "KSTAR (Korea)", PlasmaShape(1.80, 0.50, 2.0, 0.8), 3.5, 1.0, 10.0,
        fuel="D-D", notes="~100 s H-mode. Deuterium only.",
    ),
    "WEST": MachineDesign(
        "WEST (France)", PlasmaShape(2.50, 0.50, 1.7, 0.3), 3.7, 1.0, 12.0,
        fuel="D-D", notes="1337 s, Feb 2025. Tungsten wall, deuterium.",
    ),
    "JT-60SA": MachineDesign(
        "JT-60SA (Japan)", PlasmaShape(2.96, 1.18, 1.8, 0.5), 2.25, 5.5, 40.0,
        fuel="D-D", notes="Largest superconducting tokamak. Deuterium.",
    ),
    "ITER": MachineDesign(
        "ITER", PlasmaShape(6.20, 2.00, 1.7, 0.33), 5.3, 15.0, 277.0,
        fuel="D-T", notes="Q=10 target, 400 s burn. Flux swing ~277 Wb.",
    ),
    "SPARC": MachineDesign(
        "SPARC", PlasmaShape(1.85, 0.57, 1.97, 0.54), 12.2, 8.7, 35.0,
        fuel="D-T", notes="HTS high-field, ~10 s pulses by design.",
    ),
}


# --------------------------------------------------------------------------
# Current drive and pulse length
# --------------------------------------------------------------------------

def poloidal_beta(machine: MachineDesign, n_e: float, T_keV: float) -> float:
    """Poloidal beta, the ratio of plasma pressure to poloidal field pressure."""
    pressure = 2.0 * n_e * T_keV * KEV_TO_J  # electrons + ions
    B_pol = machine.poloidal_field()
    if B_pol <= 0:
        return 0.0
    return float(2.0 * MU0 * pressure / B_pol**2)


def bootstrap_fraction(
    machine: MachineDesign, n_e: float, T_keV: float, c_bs: float = 0.7
) -> float:
    """Self-driven bootstrap current fraction, f_bs = c_bs sqrt(eps) beta_p.

    The bootstrap current arises from pressure gradients in a toroidal plasma
    and costs nothing to drive. It is the reason steady-state tokamaks are
    conceivable at all: an economical reactor needs most of its current driven
    this way, since external current drive is expensive in recirculating power.

    VALIDITY: this linear form holds for moderate poloidal beta, roughly
    beta_p < 1.5. Above that it overestimates, and a result near 100% usually
    means the operating point is an aggressive advanced scenario rather than a
    routine one -- worth checking against the Troyon limit before believing.
    `bootstrap_is_extrapolated` reports when that line has been crossed.
    """
    beta_p = poloidal_beta(machine, n_e, T_keV)
    return float(np.clip(c_bs * np.sqrt(machine.epsilon) * beta_p, 0.0, 1.0))


BOOTSTRAP_BETA_P_VALIDITY = 1.5


def bootstrap_is_extrapolated(machine: MachineDesign, n_e: float, T_keV: float) -> bool:
    """True when poloidal beta is past the range where the scaling is trusted."""
    return poloidal_beta(machine, n_e, T_keV) > BOOTSTRAP_BETA_P_VALIDITY


def plasma_resistance(machine: MachineDesign, T_keV: float, neoclassical: float = 2.5) -> float:
    """Plasma resistance in ohms from neoclassical-corrected Spitzer resistivity.

    eta_Spitzer ~ 2.8e-8 Z_eff / T_keV^1.5 ohm m. Resistance falls steeply with
    temperature, which is why a hot plasma consumes volt-seconds slowly.
    """
    if T_keV <= 0 or machine.shape.a <= 0:
        return 0.0
    eta = 2.8e-8 * machine.Z_eff / T_keV**1.5 * neoclassical
    area = np.pi * machine.shape.a**2 * machine.shape.kappa
    return float(eta * 2 * np.pi * machine.shape.R0 / area)


def current_drive_power(
    machine: MachineDesign,
    n_e: float,
    driven_fraction: float,
    efficiency: float = 0.3,
) -> float:
    """External current-drive power in MW for a given driven current fraction.

    Uses the normalised efficiency gamma_CD = n_e[10^20] R0 I_CD / P_CD, in
    units of 10^20 A/W/m^2. Values around 0.2-0.4 are typical for ECCD and
    LHCD. Note the linear dependence on density: current drive gets harder in
    exactly the dense plasmas that fuse well.
    """
    if driven_fraction <= 0:
        return 0.0
    I_CD = driven_fraction * machine.plasma_current_MA * 1e6
    n20 = n_e / 1e20
    P_W = n20 * machine.shape.R0 * I_CD / max(efficiency, 1e-6)
    return float(P_W / 1e6)


@dataclass
class PulseLimit:
    """How long this machine can hold this plasma, and what stops it."""

    machine: str
    bootstrap_fraction: float
    driven_fraction: float
    non_inductive_fraction: float
    cd_power_MW: float
    loop_voltage: float
    flux_available_Wb: float
    flux_startup_Wb: float
    pulse_length_s: float          # inf when fully non-inductive
    steady_state: bool
    limiting_factor: str

    def report(self) -> str:
        duration = "STEADY STATE (flux no longer limits)" if self.steady_state else (
            f"{self.pulse_length_s:.1f} s"
        )
        return (
            f"  {self.machine}\n"
            f"    bootstrap {self.bootstrap_fraction:.0%} + driven "
            f"{self.driven_fraction:.0%} = {self.non_inductive_fraction:.0%} non-inductive\n"
            f"    current-drive power {self.cd_power_MW:.1f} MW   "
            f"loop voltage {self.loop_voltage:.4f} V\n"
            f"    flat-top duration: {duration}\n"
            f"    limited by: {self.limiting_factor}"
        )


def pulse_length(
    machine: MachineDesign,
    n_e: float,
    T_keV: float,
    driven_fraction: float = 0.0,
    cd_efficiency: float = 0.3,
    ejima: float = 0.45,
) -> PulseLimit:
    """Flat-top pulse length from volt-second balance.

    A transformer supplies a finite flux swing. Startup consumes part of it
    (the Ejima coefficient captures the resistive cost of ramping current),
    and the flat-top burns the rest at a rate set by the loop voltage. Only
    the inductively driven part of the current costs volt-seconds, so as the
    non-inductive fraction approaches unity the pulse length diverges -- which
    is precisely what "steady state" means.
    """
    f_bs = bootstrap_fraction(machine, n_e, T_keV)
    f_ni = float(np.clip(f_bs + driven_fraction, 0.0, 1.0))
    P_cd = current_drive_power(machine, n_e, driven_fraction, cd_efficiency)

    R_p = plasma_resistance(machine, T_keV)
    I_inductive = (1.0 - f_ni) * machine.plasma_current_MA * 1e6
    V_loop = I_inductive * R_p

    flux_startup = ejima * MU0 * machine.shape.R0 * machine.plasma_current_MA * 1e6
    flux_flat_top = machine.flux_swing_Wb - flux_startup

    if f_ni >= 0.999 or V_loop <= 1e-9:
        return PulseLimit(
            machine.name, f_bs, driven_fraction, f_ni, P_cd, 0.0,
            machine.flux_swing_Wb, flux_startup, float("inf"), True,
            "not flux-limited; now limited by divertor, impurities and magnet heating",
        )

    if flux_flat_top <= 0:
        return PulseLimit(
            machine.name, f_bs, driven_fraction, f_ni, P_cd, V_loop,
            machine.flux_swing_Wb, flux_startup, 0.0, False,
            "solenoid flux exhausted during startup",
        )

    t_flat = flux_flat_top / V_loop
    return PulseLimit(
        machine.name, f_bs, driven_fraction, f_ni, P_cd, V_loop,
        machine.flux_swing_Wb, flux_startup, float(t_flat), False,
        "transformer flux (inductive current drive)",
    )


# --------------------------------------------------------------------------
# Divertor heat exhaust
# --------------------------------------------------------------------------

def scrape_off_layer_width(machine: MachineDesign) -> float:
    """Heat-flux decay width in metres, from the Eich regression.

    lambda_q [mm] ~ 0.63 * B_pol^-1.19. The striking and worrying feature of
    this scaling is its independence from machine size: a reactor exhausts far
    more power through a strip no wider than a present-day machine's.
    """
    B_pol = machine.poloidal_field()
    if B_pol <= 0:
        return 1e-3
    return float(0.63 * B_pol**-1.19 / 1000.0)


@dataclass
class DivertorLoad:
    P_sol_MW: float
    lambda_q_mm: float
    wetted_area_m2: float
    q_peak_MW_m2: float
    within_limit: bool
    required_radiative_fraction: float

    def report(self) -> str:
        verdict = "OK" if self.within_limit else "EXCEEDS TUNGSTEN LIMIT"
        return (
            f"    P_SOL {self.P_sol_MW:.1f} MW   lambda_q {self.lambda_q_mm:.2f} mm   "
            f"wetted area {self.wetted_area_m2:.2f} m^2\n"
            f"    peak heat flux {self.q_peak_MW_m2:.1f} MW/m^2 "
            f"(limit {DIVERTOR_LIMIT_MW_M2:.0f}) -> {verdict}\n"
            f"    radiative fraction needed to comply: "
            f"{self.required_radiative_fraction:.0%}"
        )


def divertor_load(
    machine: MachineDesign,
    P_heat_MW: float,
    P_alpha_MW: float = 0.0,
    radiative_fraction: float = 0.5,
    flux_expansion: float = 5.0,
    tilt_angle_deg: float = 3.0,
) -> DivertorLoad:
    """Peak divertor heat flux, and the radiative fraction needed to survive.

    Power crossing the separatrix is spread over a narrow ring: its width is
    lambda_q, widened by magnetic flux expansion and by striking the target at
    a shallow angle. Even so, reactor-scale exhaust is a genuinely unsolved
    engineering problem, which is why the required radiative fraction here
    usually comes out uncomfortably close to one.
    """
    P_sol = max((P_heat_MW + P_alpha_MW) * (1.0 - radiative_fraction), 0.0)
    lam = scrape_off_layer_width(machine)
    tilt = np.sin(np.radians(max(tilt_angle_deg, 0.5)))
    area = 2 * np.pi * machine.shape.R0 * lam * flux_expansion / max(tilt, 1e-6)
    area = max(area, 1e-6)
    q_peak = P_sol / area

    P_total = P_heat_MW + P_alpha_MW
    if P_total > 0:
        max_allowed = DIVERTOR_LIMIT_MW_M2 * area
        required_frad = float(np.clip(1.0 - max_allowed / P_total, 0.0, 1.0))
    else:
        required_frad = 0.0

    return DivertorLoad(
        P_sol_MW=P_sol,
        lambda_q_mm=lam * 1000.0,
        wetted_area_m2=area,
        q_peak_MW_m2=float(q_peak),
        within_limit=bool(q_peak <= DIVERTOR_LIMIT_MW_M2),
        required_radiative_fraction=required_frad,
    )


# --------------------------------------------------------------------------
# Impurities and radiative collapse
# --------------------------------------------------------------------------

# Tungsten cooling rate, W m^3, coronal equilibrium, order of magnitude by
# temperature. Tungsten is never fully stripped at reactor temperatures, so it
# keeps radiating -- unlike low-Z impurities, which burn through.
_W_COOLING_RATE = {1.0: 3e-32, 3.0: 1e-31, 5.0: 1.2e-31, 10.0: 1e-31, 20.0: 8e-32}


def tungsten_cooling_rate(T_keV: float) -> float:
    temps = np.array(sorted(_W_COOLING_RATE))
    rates = np.array([_W_COOLING_RATE[t] for t in temps])
    return float(np.interp(np.clip(T_keV, temps[0], temps[-1]), temps, rates))


@dataclass
class ImpurityState:
    concentration: float
    P_radiated_MW: float
    fuel_dilution: float
    collapse: bool
    max_tolerable_concentration: float

    def report(self) -> str:
        verdict = "RADIATIVE COLLAPSE" if self.collapse else "sustainable"
        return (
            f"    tungsten concentration {self.concentration:.2e}   "
            f"radiated {self.P_radiated_MW:.1f} MW\n"
            f"    fuel dilution {self.fuel_dilution:.1%}   -> {verdict}\n"
            f"    maximum tolerable concentration: "
            f"{self.max_tolerable_concentration:.2e}"
        )


def impurity_radiation(
    machine: MachineDesign,
    n_e: float,
    T_keV: float,
    concentration: float,
    P_input_MW: float,
    Z_tungsten: int = 50,
) -> ImpurityState:
    """Core tungsten radiation, dilution, and the radiative-collapse condition.

    Tungsten is the leading candidate wall material because it survives heat,
    but it is also the worst radiator if it reaches the core. Tolerable
    concentrations are around 10^-5 -- ten parts per million -- which is what
    makes long-pulse impurity control so demanding.
    """
    V = machine.volume
    n_W = concentration * n_e
    P_rad = n_e * n_W * tungsten_cooling_rate(T_keV) * V / 1e6
    dilution = float(np.clip(concentration * Z_tungsten, 0.0, 1.0))

    L_z = tungsten_cooling_rate(T_keV)
    denom = n_e**2 * L_z * V / 1e6
    max_conc = float(P_input_MW / denom) if denom > 0 else 1.0

    return ImpurityState(
        concentration=concentration,
        P_radiated_MW=float(P_rad),
        fuel_dilution=dilution,
        collapse=bool(P_rad >= P_input_MW),
        max_tolerable_concentration=min(max_conc, 1.0),
    )


# --------------------------------------------------------------------------
# ELMs
# --------------------------------------------------------------------------

@dataclass
class ELMLoad:
    energy_per_elm_MJ: float
    frequency_Hz: float
    energy_density_MJ_m2: float
    within_limit: bool
    mitigation_factor_required: float

    def report(self) -> str:
        verdict = "OK" if self.within_limit else "DIVERTOR DAMAGE"
        return (
            f"    energy per ELM {self.energy_per_elm_MJ:.3f} MJ at "
            f"{self.frequency_Hz:.1f} Hz\n"
            f"    {self.energy_density_MJ_m2:.3f} MJ/m^2 per event "
            f"(limit {ELM_LIMIT_MJ_M2}) -> {verdict}\n"
            f"    mitigation factor required: "
            f"{self.mitigation_factor_required:.1f}x"
        )


def elm_load(
    machine: MachineDesign,
    stored_energy_MJ: float,
    P_sol_MW: float,
    pedestal_fraction: float = 0.3,
    elm_energy_fraction: float = 0.2,
    wetted_area_m2: float = 1.0,
) -> ELMLoad:
    """Per-ELM energy density on the divertor.

    A Type-I ELM expels a fraction of the pedestal energy in well under a
    millisecond. Uncontrolled ELMs in a reactor would erode the divertor
    quickly, so mitigation (resonant magnetic perturbations, pellet pacing) is
    mandatory rather than optional.
    """
    W_ped = stored_energy_MJ * pedestal_fraction
    dW = W_ped * elm_energy_fraction
    freq = P_sol_MW / dW if dW > 0 else 0.0
    density = dW / max(wetted_area_m2, 1e-6)
    return ELMLoad(
        energy_per_elm_MJ=float(dW),
        frequency_Hz=float(freq),
        energy_density_MJ_m2=float(density),
        within_limit=bool(density <= ELM_LIMIT_MJ_M2),
        mitigation_factor_required=float(max(density / ELM_LIMIT_MJ_M2, 1.0)),
    )
