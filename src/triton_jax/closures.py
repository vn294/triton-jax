"""Learned closures (the AI components of the hybrid model).

SigmaW predicts the sub-grid updraft standard deviation that drives
homogeneous nucleation, which ERA5's resolved vertical velocity badly
underestimates. It is a small pointwise MLP; its weights are trained by
differentiating through the full model run against observations.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


class SigmaW(eqx.Module):
    mlp: eqx.nn.MLP
    scale: float = eqx.field(static=True, default=0.5)  # m/s, output scale

    def __init__(self, key, width=32, depth=2):
        # Features: T, p, |V|, w_resolved (normalised in features()).
        self.mlp = eqx.nn.MLP(4, 1, width, depth, activation=jax.nn.gelu, key=key)

    def __call__(self, T, p, u, v, w):
        x = features(T, p, u, v, w)  # (..., 4)
        flat = x.reshape(-1, 4)
        out = jax.vmap(self.mlp)(flat)[:, 0]
        return self.scale * jax.nn.softplus(out).reshape(T.shape)


def features(T, p, u, v, w):
    return jnp.stack(
        [
            (T - 220.0) / 10.0,
            (p - 25000.0) / 10000.0,
            jnp.sqrt(u**2 + v**2) / 30.0,
            w / 0.1,
        ],
        axis=-1,
    )


def constant_sigma_w(value=0.2):
    """Physics-only baseline: a fixed sub-grid updraft (m/s)."""

    def f(T, p, u, v, w):
        return jnp.full_like(T, value)

    return f
