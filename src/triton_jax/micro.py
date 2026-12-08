"""Simplified two-moment ice microphysics (ice only, UTLS).

Prognostic: qv (kg/kg), qi (kg/kg), ni (1/kg). Temperature and pressure come
from the host model; there is no latent-heat feedback (one-way coupling).

Processes (all pointwise, all differentiable):
  1. Homogeneous freezing of solution droplets, triggered smoothly above the
     Koop ice-saturation threshold. Number of new crystals follows a simple
     updraft scaling -- a placeholder for Kaercher & Lohmann (2002).
  2. Depositional growth / sublimation as exponential relaxation of qv toward
     ice saturation with the diffusional timescale of the crystal population.
  3. Number loss in proportion to mass lost by sublimation.
Heterogeneous nucleation (dust/soot, CAMS) is a stub for WP3.

Thresholds use smooth switches so that jax.grad gives useful gradients.
Every number in MicroParams is a JAX leaf, so it can be calibrated by
gradient descent.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

R_D = 287.05  # J/kg/K
EPS = 0.622  # Rd/Rv
RHO_ICE = 917.0  # kg/m3
G = 9.81  # m/s2

Q_MIN = 1e-12  # kg/kg, floor used to avoid division by zero
N_MIN = 1.0  # 1/kg


class MicroParams(NamedTuple):
    n_hom_ref: jnp.ndarray  # new crystals (1/kg) at w = w_ref
    w_ref: jnp.ndarray  # m/s
    n_hom_exponent: jnp.ndarray  # N_hom ~ (w/w_ref)**exponent
    switch_width: jnp.ndarray  # width of the smooth S_i threshold
    m_new_crystal: jnp.ndarray  # kg, initial mass of a freshly nucleated crystal
    deposition_coeff: jnp.ndarray  # multiplies the diffusional growth rate


def default_micro_params() -> MicroParams:
    f = lambda x: jnp.asarray(x, dtype=jnp.float32)
    return MicroParams(
        n_hom_ref=f(2.5e6),
        w_ref=f(0.1),
        n_hom_exponent=f(1.5),
        switch_width=f(0.01),
        m_new_crystal=f(1e-15),
        deposition_coeff=f(1.0),
    )


# --- thermodynamics -----------------------------------------------------------
def e_sat_ice(T):
    """Saturation vapour pressure over ice, Pa (Murphy & Koop 2005)."""
    return jnp.exp(9.550426 - 5723.265 / T + 3.53068 * jnp.log(T) - 0.00728332 * T)


def q_sat_ice(T, p):
    e = e_sat_ice(T)
    return EPS * e / (p - (1.0 - EPS) * e)


def rh_ice(qv, T, p):
    return qv / q_sat_ice(T, p)


def air_density(T, p):
    return p / (R_D * T)


def koop_threshold(T):
    """Ice saturation ratio for homogeneous freezing (fit to Koop et al. 2000)."""
    return 2.349 - T / 259.0


def vapour_diffusivity(T, p):
    return 2.11e-5 * (T / 273.15) ** 1.94 * (101325.0 / p)


def mean_radius(qi, ni):
    m = jnp.maximum(qi, Q_MIN) / jnp.maximum(ni, N_MIN)
    return (3.0 * m / (4.0 * jnp.pi * RHO_ICE)) ** (1.0 / 3.0)


# --- processes ----------------------------------------------------------------
def homogeneous_freezing(qv, qi, ni, T, p, w_eff, prm: MicroParams):
    s_i = rh_ice(qv, T, p)
    switch = jax.nn.sigmoid((s_i - koop_threshold(T)) / prm.switch_width)
    w_pos = jnp.maximum(w_eff, 0.0)
    n_hom = prm.n_hom_ref * (w_pos / prm.w_ref) ** prm.n_hom_exponent
    ni_new = jnp.maximum(ni, switch * n_hom)
    dq = jnp.minimum((ni_new - ni) * prm.m_new_crystal, jnp.maximum(qv, 0.0))
    return qv - dq, qi + dq, ni_new


def heterogeneous_nucleation(qv, qi, ni, T, p, aerosol, prm: MicroParams):
    """Stub for WP3: dust/soot immersion and deposition freezing from CAMS."""
    return qv, qi, ni


def deposition(qv, qi, ni, T, p, dt, prm: MicroParams):
    """Exponential relaxation of qv toward ice saturation."""
    rho = air_density(T, p)
    r = mean_radius(qi, ni)
    has_ice = ni > N_MIN
    inv_tau = (
        prm.deposition_coeff
        * 4.0
        * jnp.pi
        * vapour_diffusivity(T, p)
        * rho
        * jnp.maximum(ni, 0.0)
        * r
    )  # 1/s; TODO: add thermal-resistance (Fk) term
    excess = qv - q_sat_ice(T, p)
    dq = jnp.where(has_ice, excess * (1.0 - jnp.exp(-dt * inv_tau)), 0.0)
    dq = jnp.maximum(dq, -qi)  # cannot sublimate more ice than exists

    # Number loss proportional to fractional mass loss during sublimation.
    frac_left = jnp.where(dq < 0, (qi + dq) / jnp.maximum(qi, Q_MIN), 1.0)
    return qv - dq, qi + dq, ni * frac_left


def microphysics_step(qv, qi, ni, T, p, w_eff, dt, prm: MicroParams, aerosol=None):
    """Apply all ice processes for one time step. Pointwise on any shape."""
    qv, qi, ni = homogeneous_freezing(qv, qi, ni, T, p, w_eff, prm)
    qv, qi, ni = heterogeneous_nucleation(qv, qi, ni, T, p, aerosol, prm)
    qv, qi, ni = deposition(qv, qi, ni, T, p, dt, prm)
    ni = jnp.where(qi > Q_MIN, ni, 0.0)  # remove crystals with no mass
    return jnp.maximum(qv, 0.0), jnp.maximum(qi, 0.0), jnp.maximum(ni, 0.0)
