"""Model state and forcing containers (JAX pytrees)."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class State(NamedTuple):
    """Prognostic fields, each (nz, ny, nx)."""

    qv: jnp.ndarray  # water vapour mixing ratio, kg/kg
    qi: jnp.ndarray  # cloud ice mixing ratio, kg/kg
    ni: jnp.ndarray  # ice number mixing ratio, 1/kg


class Forcing(NamedTuple):
    """Host-model fields at one model time step, each (nz, ny, nx).

    Stacked along a leading time axis these become the `xs` of `lax.scan`.
    """

    u: jnp.ndarray  # zonal wind, m/s
    v: jnp.ndarray  # meridional wind, m/s
    omega: jnp.ndarray  # pressure velocity, Pa/s (positive = descending)
    T: jnp.ndarray  # temperature, K
    qv_host: jnp.ndarray  # host specific humidity, kg/kg
    source_mask: jnp.ndarray  # 0..1, where to trust/relax to host humidity


def zeros_like_state(shape) -> State:
    z = jnp.zeros(shape)
    return State(qv=z, qi=z, ni=z)
