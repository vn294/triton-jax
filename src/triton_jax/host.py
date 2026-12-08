"""Host-model forcing: synthetic test cases and an ERA5 loader.

The ERA5 loader reads the public ARCO-ERA5 Zarr store with xarray. It runs
outside the gradient: host fields are inputs, not control variables.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .grid import Grid
from .micro import q_sat_ice
from .state import Forcing

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ERA5_VARS = {
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "omega": "vertical_velocity",
    "T": "temperature",
    "qv_host": "specific_humidity",
}


def interp_in_time(hourly: Forcing, dt_host: float, dt: float) -> Forcing:
    """Linearly interpolate forcing with a leading time axis to the model step."""
    nt_host = hourly.u.shape[0]
    t_model = np.arange(0.0, (nt_host - 1) * dt_host, dt)
    idx = np.minimum((t_model // dt_host).astype(int), nt_host - 2)
    w = jnp.asarray((t_model - idx * dt_host) / dt_host)[:, None, None, None]

    def f(x):
        return (1 - w) * x[idx] + w * x[idx + 1]

    return Forcing(*(f(x) for x in hourly))


def synthetic_jet(grid: Grid, nt: int, rh_peak=1.4, jet_speed=40.0, w_amp=0.05) -> Forcing:
    """A westerly jet over a cold UTLS with a moist, supersaturated layer.

    Steady in time (repeated nt times). Useful for tests and first runs.
    """
    nz, ny, nx = grid.shape
    lat = jnp.asarray(grid.lat)[None, :, None]
    lon = jnp.asarray(grid.lon)[None, None, :]
    p = jnp.asarray(grid.p)[:, None, None]
    lat0 = float(np.mean(grid.lat))

    u = jet_speed * jnp.exp(-(((lat - lat0) / 8.0) ** 2)) * jnp.ones((nz, 1, 1))
    v = 5.0 * jnp.sin(jnp.deg2rad(4 * lon)) * jnp.ones((nz, ny, 1))
    T = 215.0 + 25.0 * (p - 20000.0) / 20000.0 + 0.0 * lat
    rho_g = p / (287.05 * T) * 9.81
    w = w_amp * jnp.sin(jnp.deg2rad(3 * lon)) * jnp.exp(-(((lat - lat0) / 6.0) ** 2))
    omega = -rho_g * w

    layer = jnp.exp(-(((p - 25000.0) / 4000.0) ** 2))
    rhi = 0.6 + (rh_peak - 0.6) * layer * jnp.exp(-(((lat - lat0) / 6.0) ** 2))
    qv = rhi * q_sat_ice(T, p)
    mask = jnp.zeros_like(T)

    one = Forcing(u=u, v=v, omega=omega, T=T, qv_host=qv, source_mask=mask)
    return Forcing(*(jnp.broadcast_to(x, (nt, nz, ny, nx)) for x in one))


def load_era5(grid: Grid, start: str, end: str, store: str = ARCO_ERA5):  # pragma: no cover
    """Read ERA5 for the grid's box and pressure levels, hourly.

    Returns a Forcing with a leading time axis. Needs network access, gcsfs and
    xarray/zarr. Untested here: check variable names and level units against
    the store before first use. ERA5 latitudes run north -> south; we flip.
    """
    import xarray as xr

    ds = xr.open_zarr(store, chunks=None, storage_options={"token": "anon"})
    levels_hpa = np.asarray(grid.p) / 100.0
    lon360 = np.mod(np.asarray(grid.lon), 360.0)
    sub = ds[list(ERA5_VARS.values())].sel(time=slice(start, end))
    sub = sub.interp(level=levels_hpa, latitude=np.asarray(grid.lat), longitude=lon360)
    arrays = {k: jnp.asarray(sub[v].transpose("time", "level", "latitude", "longitude").values)
              for k, v in ERA5_VARS.items()}
    arrays["source_mask"] = jnp.zeros_like(arrays["T"])  # TODO: divergence-based mask
    return Forcing(**arrays)
