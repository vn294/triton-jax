# TRITON (JAX)

A differentiable "guest" model of upper-tropospheric humidity and ice cloud,
written in JAX. Host-model winds and temperature (ERA5 to start) drive tracer
transport and a simplified two-moment ice microphysics scheme. Because every
step is pure `jnp`, one `jax.grad` through the whole run gives:

- **4DVAR increments** for the initial humidity field,
- **calibration** of microphysics parameters against observations,
- **training** of learned closures (e.g. sub-grid updraft for nucleation).

Status: skeleton. Runs on synthetic forcing; the ERA5 adapter is written but
not yet tested against the live store.

## Structure

The time step mirrors the design board:

| Stage | Module | What it does |
|---|---|---|
| 1. Host forcing | `hosts.py`, `host.py` | Host adapters (ERA5, synthetic, ...), regridding, time interpolation |
| 2. Advection | `advect.py` | MUSCL + minmod, upwind fluxes, SSP-RK3 on lon-lat-p |
| 3. Sedimentation | `sediment.py` | Implicit upwind fall of qi and Ni |
| 4. Ice microphysics | `micro.py` | Homogeneous freezing, deposition/sublimation, Ni loss |
| 5. Source relaxation | `relax.py` | Nudge qv to host where the host is reliable |
| Learned closure | `closures.py` | Equinox MLP for sub-grid updraft (sigma_w) |
| Time loop | `model.py` | `step`, and `run` via `jax.lax.scan` + `jax.checkpoint` |
| Obs, loss, gradients | `loss.py` | Observation operator, 4DVAR and parameter gradients |

State is `(qv, qi, ni)` on `(nz, ny, nx)` arrays, pressure levels top to bottom.

## Host models

TRITON is host-agnostic: it only sees a `Forcing` (u, v, omega, T, host q,
source mask) on its own grid. Each host model gets an adapter in `hosts.py`:

```python
from triton_jax import get_host, regional_grid
grid = regional_grid()
forcing = get_host("era5").load(grid, "2024-01-10", "2024-01-12")  # hourly
```

To add a host (IFS forecasts, ICON, UM, NeuralGCM output, ...), subclass
`XarrayHost`, implement `open()` to return a Dataset with standard names
(`u, v, T, q`, and `omega` in Pa/s or `w` in m/s), and decorate it with
`@register_host("name")`. Pressure-level and model-level hosts are both
handled: give a 3-D `pressure` field for model levels and columns are
interpolated in log(p). The model core does not change.

## Quick start

```bash
pip install -e ".[dev]"            # CPU JAX; for GPU install the matching jax[cuda] first
pytest
python examples/parcel.py          # 0-D parcel: freezing and relaxation to ice saturation
python examples/synthetic_run.py   # 6 h run on a synthetic jet + gradients
```

## Known simplifications (to do)

- Homogeneous-freezing number is a power law in updraft, standing in for
  Kärcher & Lohmann (2002); heterogeneous nucleation is a stub (WP3, CAMS).
- Deposition has no thermal-resistance term; fall-speed law is a placeholder.
- Lateral inflow boundaries use zero-gradient ghost cells, not host humidity.
- The source-region mask is supplied, not yet computed from host divergence.
- No latent-heat feedback (one-way coupling, by design).
