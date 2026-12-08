"""Finite-volume tracer transport on the lon-lat-pressure grid.

Scheme: MUSCL reconstruction with a minmod limiter, upwind fluxes at cell
faces, SSP-RK3 in time. Face velocities are averages of the host-model
cell-centre winds.

Host winds are not discretely non-divergent on our grid, so a pure flux
form does not keep a uniform mixing ratio uniform. With
``advective_form=True`` (the default) we subtract q * div(V) computed with
the *same* discrete operator, which keeps constants exactly constant while
still using the flux machinery. Set it to False when exact tracer-mass
conservation matters more (e.g. with mass-consistent winds).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from .grid import EARTH_RADIUS, Grid


def _minmod(a, b):
    return 0.5 * (jnp.sign(a) + jnp.sign(b)) * jnp.minimum(jnp.abs(a), jnp.abs(b))


def _pad(x, axis, width, periodic):
    pad = [(0, 0)] * x.ndim
    pad[axis] = (width, width)
    return jnp.pad(x, pad, mode="wrap" if periodic else "edge")


def _sl(x, start, stop, axis):
    return lax.slice_in_dim(x, start, stop, axis=axis)


def _face_flux(q, vel, axis, periodic):
    """Upwind flux at the n+1 faces along `axis` (vel * q_upwind)."""
    n = q.shape[axis]
    qp = _pad(q, axis, 2, periodic)  # length n+4
    d = jnp.diff(qp, axis=axis)  # length n+3
    s = _minmod(_sl(d, 0, n + 2, axis), _sl(d, 1, n + 3, axis))  # cells -1..n
    q_left = _sl(qp, 1, n + 2, axis) + 0.5 * _sl(s, 0, n + 1, axis)
    q_right = _sl(qp, 2, n + 3, axis) - 0.5 * _sl(s, 1, n + 2, axis)

    vp = _pad(vel, axis, 1, periodic)  # length n+2
    v_face = 0.5 * (_sl(vp, 0, n + 1, axis) + _sl(vp, 1, n + 2, axis))
    return v_face * jnp.where(v_face > 0, q_left, q_right)


def _flux_divergence(q, u, v, omega, grid: Grid):
    """-div(V q) on the sphere in pressure coordinates. Returns (nz, ny, nx)."""
    coslat = grid.coslat[None, :, None]
    coslat_f = grid.coslat_faces[None, :, None]
    dp = grid.dp[:, None, None]

    fx = _face_flux(q, u, axis=2, periodic=grid.periodic_x)
    fy = _face_flux(q, v, axis=1, periodic=False) * coslat_f
    fp = _face_flux(q, omega, axis=0, periodic=False)

    tend_x = -jnp.diff(fx, axis=2) / (EARTH_RADIUS * coslat * grid.dlon)
    tend_y = -jnp.diff(fy, axis=1) / (EARTH_RADIUS * coslat * grid.dlat)
    tend_p = -jnp.diff(fp, axis=0) / dp
    return tend_x + tend_y + tend_p


def tendency(q, u, v, omega, grid: Grid, advective_form: bool = True):
    t = _flux_divergence(q, u, v, omega, grid)
    if advective_form:
        # -V.grad(q) = -div(Vq) + q div(V); div(V) from the same operator.
        t = t - q * _flux_divergence(jnp.ones_like(q), u, v, omega, grid)
    return t


def ssprk3(q, u, v, omega, grid: Grid, dt: float, advective_form: bool = True):
    """One SSP-RK3 step of tracer advection."""

    def L(x):
        return tendency(x, u, v, omega, grid, advective_form)

    q1 = q + dt * L(q)
    q2 = 0.75 * q + 0.25 * (q1 + dt * L(q1))
    return q / 3.0 + 2.0 / 3.0 * (q2 + dt * L(q2))


def advect_tracers(tracers, u, v, omega, grid: Grid, dt: float, advective_form=True):
    """Advect every array in a pytree of tracers with the same winds."""
    return jax.tree_util.tree_map(
        lambda q: ssprk3(q, u, v, omega, grid, dt, advective_form), tracers
    )


def max_courant(u, v, omega, grid: Grid, dt: float) -> jnp.ndarray:
    """Largest Courant number; keep it below ~0.5 for this scheme."""
    dx = EARTH_RADIUS * grid.coslat[None, :, None] * grid.dlon
    dy = EARTH_RADIUS * grid.dlat
    dp = grid.dp[:, None, None]
    return jnp.max(jnp.abs(u) * dt / dx + jnp.abs(v) * dt / dy + jnp.abs(omega) * dt / dp)
