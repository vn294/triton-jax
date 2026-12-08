import jax
import jax.numpy as jnp

from triton_jax import ModelParams, State, default_micro_params, regional_grid, run
from triton_jax.closures import SigmaW, constant_sigma_w
from triton_jax.host import synthetic_jet
from triton_jax.loss import Observations, fourdvar_gradient, param_gradient

GRID = regional_grid(nx=16, ny=8, nz=6)
DT = 300.0
NT = 12


def setup(sigma_w=None):
    f = synthetic_jet(GRID, NT)
    s0 = State(qv=f.qv_host[0], qi=jnp.zeros(GRID.shape), ni=jnp.zeros(GRID.shape))
    prm = ModelParams(micro=default_micro_params(), sigma_w=sigma_w or constant_sigma_w(0.2))
    n = 20
    obs = Observations(
        t=jnp.arange(n) % NT, k=jnp.full(n, 3), j=jnp.arange(n) % 8, i=jnp.arange(n) % 16,
        rhi=jnp.full(n, 1.2), sigma=jnp.full(n, 0.05),
    )
    return f, s0, prm, obs


def test_run_is_finite_and_makes_ice():
    f, s0, prm, _ = setup()
    final, out = run(s0, f, prm, GRID, DT)
    assert out["rhi"].shape == (NT, *GRID.shape)
    assert all(bool(jnp.isfinite(x).all()) for x in final)
    assert float(final.qi.max()) > 0.0
    assert float(final.qv.min()) >= 0.0


def test_fourdvar_gradient_is_finite_and_nonzero():
    f, s0, prm, obs = setup()
    J, g = fourdvar_gradient(s0, prm, f, GRID, DT, obs)
    assert bool(jnp.isfinite(J))
    assert bool(jnp.isfinite(g.qv).all()) and float(jnp.abs(g.qv).max()) > 0


def test_closure_weights_get_gradients():
    f, s0, prm, obs = setup(SigmaW(jax.random.PRNGKey(0)))
    J, g = param_gradient(s0, prm, f, GRID, DT, obs)
    leaves = jax.tree_util.tree_leaves(g.sigma_w)
    assert leaves and all(bool(jnp.isfinite(l).all()) for l in leaves)
    assert bool(jnp.isfinite(g.micro.n_hom_ref))
