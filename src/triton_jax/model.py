"""The TRITON time step and the scan-based model run."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import micro
from .advect import advect_tracers
from .grid import Grid
from .micro import MicroParams
from .relax import relax_to_host
from .sediment import sediment
from .state import Forcing, State


class ModelParams(NamedTuple):
    micro: MicroParams
    sigma_w: Callable[..., jnp.ndarray] | Any  # SigmaW module or constant fn
    relax_tau: jnp.ndarray = jnp.asarray(3600.0)


def step(state: State, f: Forcing, params: ModelParams, grid: Grid, dt: float) -> State:
    """One time step: host forcing -> advect -> sediment -> microphysics -> relax."""
    p = jnp.asarray(grid.p)[:, None, None] * jnp.ones_like(f.T)

    # 2. transport
    qv, qi, ni = advect_tracers((state.qv, state.qi, state.ni), f.u, f.v, f.omega, grid, dt)
    qv, qi, ni = (jnp.maximum(x, 0.0) for x in (qv, qi, ni))

    # 3. sedimentation
    qi, ni = sediment(qi, ni, f.T, grid, dt)

    # 4. microphysics, with resolved + (learned) sub-grid updraft
    w_resolved = -f.omega / (micro.air_density(f.T, p) * micro.G)
    w_eff = w_resolved + params.sigma_w(f.T, p, f.u, f.v, w_resolved)
    qv, qi, ni = micro.microphysics_step(qv, qi, ni, f.T, p, w_eff, dt, params.micro)

    # 5. relax vapour to host in source regions
    qv = relax_to_host(qv, f.qv_host, f.source_mask, dt, params.relax_tau)
    return State(qv=qv, qi=qi, ni=ni)


def diagnose(state: State, f: Forcing, grid: Grid) -> dict:
    p = jnp.asarray(grid.p)[:, None, None]
    return {"rhi": micro.rh_ice(state.qv, f.T, p), "qi": state.qi}


def run(
    state0: State,
    forcing: Forcing,
    params: ModelParams,
    grid: Grid,
    dt: float,
    checkpoint: bool = True,
):
    """Roll the model through every time slice of `forcing` with lax.scan.

    `forcing` holds arrays with a leading time axis (nt, nz, ny, nx).
    Returns (final_state, outputs) with outputs stacked along time.
    `checkpoint=True` recomputes each step on the backward pass instead of
    storing it, which keeps memory flat for long 4DVAR windows.
    """

    def body(state, f):
        new = step(state, f, params, grid, dt)
        return new, diagnose(new, f, grid)

    if checkpoint:
        body = jax.checkpoint(body)
    return jax.lax.scan(body, state0, forcing)
