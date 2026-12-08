"""Run TRITON on a synthetic jet and take gradients through the run.

    python examples/synthetic_run.py
"""

import time

import jax
import jax.numpy as jnp

from triton_jax import ModelParams, State, default_micro_params, regional_grid, run
from triton_jax.advect import max_courant
from triton_jax.closures import SigmaW, constant_sigma_w
from triton_jax.hosts import get_host
from triton_jax.loss import Observations, fourdvar_gradient, param_gradient

grid = regional_grid(nx=48, ny=20, nz=12)
dt = 300.0  # s
nt = 72  # 6 hours
forcing = get_host("synthetic", nt=nt).load(grid)  # swap for "era5"
print(f"max Courant number: {float(max_courant(forcing.u[0], forcing.v[0], forcing.omega[0], grid, dt)):.2f}")

state0 = State(qv=forcing.qv_host[0], qi=jnp.zeros(grid.shape), ni=jnp.zeros(grid.shape))
params = ModelParams(micro=default_micro_params(), sigma_w=constant_sigma_w(0.2))

t0 = time.time()
final, out = jax.jit(lambda s: run(s, forcing, params, grid, dt))(state0)
jax.block_until_ready(final)
print(f"6 h forward run (incl. compile): {time.time() - t0:.1f} s")
print(f"max RHi start/end: {float(out['rhi'][0].max()):.2f} / {float(out['rhi'][-1].max()):.2f}")
print(f"ice water path proxy (sum qi) at end: {float(final.qi.sum()):.3e}")

# Synthetic observations: pretend the truth is 10% moister than the model.
key = jax.random.PRNGKey(0)
nobs = 200
ks = jax.random.split(key, 4)
obs_t = jax.random.randint(ks[0], (nobs,), 0, nt)
obs_k = jax.random.randint(ks[1], (nobs,), 0, grid.shape[0])
obs_j = jax.random.randint(ks[2], (nobs,), 0, grid.shape[1])
obs_i = jax.random.randint(ks[3], (nobs,), 0, grid.shape[2])
obs = Observations(t=obs_t, k=obs_k, j=obs_j, i=obs_i,
                   rhi=1.1 * out["rhi"][obs_t, obs_k, obs_j, obs_i],
                   sigma=jnp.full((nobs,), 0.05))

# 4DVAR gradient with respect to the initial state.
J, g_state = fourdvar_gradient(state0, params, forcing, grid, dt, obs)
print(f"J = {float(J):.3f}; |dJ/dqv0| max = {float(jnp.abs(g_state.qv).max()):.3e}")

# Gradient with respect to the learned sigma_w closure's weights.
params_nn = params._replace(sigma_w=SigmaW(jax.random.PRNGKey(1)))
J_nn, g_params = param_gradient(state0, params_nn, forcing, grid, dt, obs)
leaves = jax.tree_util.tree_leaves(g_params.sigma_w)
print(f"J (NN closure) = {float(J_nn):.3f}; closure grad norm = "
      f"{float(sum(jnp.sum(l**2) for l in leaves) ** 0.5):.3e}")
