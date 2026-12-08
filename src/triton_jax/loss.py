"""Observation operators, loss and gradients (4DVAR and training).

Observations are points (time index, k, j, i) with an observed RHi. The
observation operator here is nearest-gridpoint sampling of model RHi; a
learned observation operator (contrails, far-IR) would slot in here.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from .model import ModelParams, run
from .state import State


class Observations(NamedTuple):
    t: jnp.ndarray  # (nobs,) int, model step index
    k: jnp.ndarray  # (nobs,) int, level index
    j: jnp.ndarray  # (nobs,) int, latitude index
    i: jnp.ndarray  # (nobs,) int, longitude index
    rhi: jnp.ndarray  # (nobs,) observed ice relative humidity (fraction)
    sigma: jnp.ndarray  # (nobs,) observation error


def obs_operator(outputs, obs: Observations):
    return outputs["rhi"][obs.t, obs.k, obs.j, obs.i]


def loss_fn(state0: State, params: ModelParams, forcing, grid, dt, obs: Observations,
            background: State | None = None, bg_sigma: float = 1e-5):
    """Observation misfit (+ optional background term on initial qv)."""
    _, outputs = run(state0, forcing, params, grid, dt)
    j_obs = 0.5 * jnp.mean(((obs_operator(outputs, obs) - obs.rhi) / obs.sigma) ** 2)
    j_bg = 0.0
    if background is not None:
        j_bg = 0.5 * jnp.mean(((state0.qv - background.qv) / bg_sigma) ** 2)
    return j_obs + j_bg


def fourdvar_gradient(state0, params, forcing, grid, dt, obs, background=None):
    """dJ/d(initial state): the 4DVAR gradient, from autodiff."""
    return jax.value_and_grad(loss_fn)(state0, params, forcing, grid, dt, obs, background)


def param_gradient(state0, params, forcing, grid, dt, obs):
    """dJ/d(trainable params): microphysics constants and closure weights."""
    f = lambda prm: loss_fn(state0, prm, forcing, grid, dt, obs)
    return eqx.filter_value_and_grad(f)(params)
