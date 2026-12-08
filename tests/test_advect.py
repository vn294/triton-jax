import jax.numpy as jnp
import numpy as np

from triton_jax.advect import ssprk3
from triton_jax.grid import Grid
from triton_jax.host import synthetic_jet


def periodic_grid():
    return Grid(lon=np.linspace(0, 357.5, 48), lat=np.linspace(-30, 30, 16),
                p=np.linspace(15000, 40000, 8), periodic_x=True)


def test_constant_preserved_with_divergent_winds():
    grid = periodic_grid()
    f = synthetic_jet(grid, 1)
    q = jnp.full(grid.shape, 3e-5)
    for _ in range(20):
        q = ssprk3(q, f.u[0], f.v[0], f.omega[0], grid, 300.0, advective_form=True)
    np.testing.assert_allclose(q, 3e-5, rtol=1e-5)


def test_flux_form_conserves_mass_in_zonal_flow():
    grid = periodic_grid()
    u = jnp.full(grid.shape, 30.0)
    z = jnp.zeros(grid.shape)
    lon = jnp.asarray(grid.lon)[None, None, :]
    q = jnp.exp(-(((lon - 180.0) / 20.0) ** 2)) * jnp.ones(grid.shape)
    coslat = grid.coslat[None, :, None]
    m0 = jnp.sum(q * coslat)
    q1 = q
    for _ in range(50):
        q1 = ssprk3(q1, u, z, z, grid, 600.0, advective_form=False)
    np.testing.assert_allclose(jnp.sum(q1 * coslat), m0, rtol=1e-5)
    assert float(q1.min()) > -1e-6  # limiter keeps it (nearly) positive
