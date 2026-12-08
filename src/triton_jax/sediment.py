"""Ice sedimentation with mass- and number-weighted fall speeds.

Implicit first-order upwind in the vertical, swept top -> bottom with
lax.scan, so it is stable for any time step. Ice leaving the bottom level
leaves the domain.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from .grid import Grid
from .micro import G, air_density, mean_radius

# Placeholder power law v = A * D**B (D in m, v in m/s): ~0.15 m/s at 100 um.
FALL_A = 1.5e3
FALL_B = 1.0
NUMBER_TO_MASS_SPEED = 0.6  # number-weighted / mass-weighted fall speed


def fall_speeds(qi, ni, T, p):
    d = 2.0 * mean_radius(qi, ni)
    v_mass = FALL_A * d**FALL_B
    return v_mass, NUMBER_TO_MASS_SPEED * v_mass


def _implicit_column_sweep(q, omega_fall, dp, dt):
    """q, omega_fall: (nz, ny, nx); dp: (nz,). omega_fall in Pa/s (>0 down)."""

    def body(flux_in, inputs):
        q_k, w_k, dp_k = inputs
        q_new = (q_k + dt * flux_in / dp_k) / (1.0 + dt * w_k / dp_k)
        return w_k * q_new, q_new

    zero = jnp.zeros_like(q[0])
    _, q_out = lax.scan(body, zero, (q, omega_fall, dp))
    return q_out


def sediment(qi, ni, T, grid: Grid, dt: float):
    p = jnp.asarray(grid.p)[:, None, None]
    rho = air_density(T, p)
    v_m, v_n = fall_speeds(qi, ni, T, p)
    has_ice = qi > 1e-12
    w_m = jnp.where(has_ice, rho * G * v_m, 0.0)
    w_n = jnp.where(has_ice, rho * G * v_n, 0.0)
    return (
        _implicit_column_sweep(qi, w_m, grid.dp, dt),
        _implicit_column_sweep(ni, w_n, grid.dp, dt),
    )
