"""Host-model adapters.

TRITON only ever sees a `Forcing` on its own grid. A host adapter turns one
host model's native output (ERA5, IFS forecasts, ICON, UM, NeuralGCM, ...)
into that `Forcing`. Adding a host means writing one adapter; the model core
does not change.

To add a host, subclass `XarrayHost` and implement `open()`, returning an
xarray Dataset in the *standard form* below. `XarrayHost.load()` then does
the regridding, vertical interpolation and unit handling for you.

Standard form
-------------
Coordinates: ``time``, ``lat`` (degrees), ``lon`` (degrees), and a vertical
coordinate ``level``.
Variables:
    u, v       m/s
    T          K
    q          kg/kg (specific humidity)
    omega      Pa/s     -- or ``w`` in m/s; converted with omega = -rho g w
Vertical coordinate, one of:
    * ``level`` holds pressure in Pa (pressure-level output, e.g. ERA5 PL), or
    * a variable ``pressure`` (Pa) with the same dims as T, for hybrid /
      height-based model levels (IFS ML, ICON, UM). Columns are interpolated
      to TRITON's pressure levels linearly in log(p).
Optional: ``source_mask`` (0..1). If absent, `source_mask()` is called.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

from .grid import Grid
from .micro import G, R_D
from .state import Forcing

# ----------------------------------------------------------------------------
# The interface
# ----------------------------------------------------------------------------


@runtime_checkable
class HostAdapter(Protocol):
    """Anything that can produce TRITON forcing for a grid and time window."""

    name: str

    def load(self, grid: Grid, start: str, end: str) -> Forcing:
        """Forcing with a leading time axis, on `grid`, from `start` to `end`.

        Times are host output times (e.g. hourly); use
        `triton_jax.host.interp_in_time` to get to the model time step.
        """
        ...


_REGISTRY: dict[str, Callable[..., HostAdapter]] = {}


def register_host(name: str):
    """Class decorator: make an adapter available as get_host(name)."""

    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def get_host(name: str, **kwargs) -> HostAdapter:
    try:
        return _REGISTRY[name](**kwargs)
    except KeyError:
        raise KeyError(f"unknown host {name!r}; available: {sorted(_REGISTRY)}") from None


def available_hosts() -> list[str]:
    return sorted(_REGISTRY)


# ----------------------------------------------------------------------------
# Shared machinery for xarray-readable hosts
# ----------------------------------------------------------------------------

_FIELDS = ("u", "v", "T", "q")


class XarrayHost(ABC):
    """Base class: implement `open()`, inherit regridding and conversion."""

    name = "xarray"

    @abstractmethod
    def open(self, grid: Grid, start: str, end: str):
        """Return an xarray.Dataset in the standard form (see module doc).

        Subset to roughly the grid's box and the time window here, so that
        nothing more than needed is read.
        """

    def source_mask(self, ds, grid: Grid) -> np.ndarray:
        """Where to relax qv to the host (0..1). Default: nowhere.

        TODO: water-vapour-divergence based mask (Driver et al. 2025b).
        """
        return np.zeros((ds.sizes["time"], *grid.shape))

    def load(self, grid: Grid, start: str, end: str) -> Forcing:
        ds = self.open(grid, start, end)
        return to_forcing(ds, grid, self.source_mask)


def to_forcing(ds, grid: Grid, mask_fn=None) -> Forcing:
    """Regrid a standard-form Dataset to `grid` and pack it as Forcing."""
    ds = _check_and_tidy(ds)

    # Horizontal: bilinear onto the TRITON grid (before vertical, to shrink data).
    ds = ds.interp(lat=np.asarray(grid.lat), lon=np.asarray(grid.lon))

    # Vertical: onto TRITON pressure levels.
    if "pressure" in ds:
        ds = _interp_model_levels(ds, np.asarray(grid.p))
    else:
        # linear in log(p), consistent with the model-level path
        ds = ds.assign_coords(level=np.log(ds["level"].values)).sortby("level")
        ds = ds.interp(level=np.log(np.asarray(grid.p)))
        ds = ds.assign_coords(level=np.asarray(grid.p))

    if "omega" not in ds:
        p = ds["level"]
        rho = p / (R_D * ds["T"])
        ds["omega"] = -rho * G * ds["w"]

    dims = ("time", "level", "lat", "lon")
    arrays = {k: np.asarray(ds[k].transpose(*dims).values) for k in ("u", "v", "omega", "T", "q")}
    bad = [k for k, a in arrays.items() if not np.isfinite(a).all()]
    if bad:
        raise ValueError(
            f"non-finite values in {bad} after regridding: is the grid inside the "
            "host's domain and vertical range?"
        )
    mask = mask_fn(ds, grid) if mask_fn is not None else np.zeros_like(arrays["T"])
    if "source_mask" in ds:
        mask = np.asarray(ds["source_mask"].transpose(*dims).values)

    return Forcing(
        u=jnp.asarray(arrays["u"]),
        v=jnp.asarray(arrays["v"]),
        omega=jnp.asarray(arrays["omega"]),
        T=jnp.asarray(arrays["T"]),
        qv_host=jnp.asarray(arrays["q"]),
        source_mask=jnp.asarray(mask),
    )


def _check_and_tidy(ds):
    missing = [k for k in _FIELDS if k not in ds]
    if "omega" not in ds and "w" not in ds:
        missing.append("omega or w")
    for c in ("time", "lat", "lon", "level"):
        if c not in ds.coords and c not in ds.dims:
            missing.append(f"coordinate {c}")
    if missing:
        raise ValueError(f"host dataset is not in standard form; missing {missing}")
    return ds.sortby("lat").sortby("lon")


def _interp_model_levels(ds, p_target: np.ndarray):
    """Interpolate every field column-by-column to p_target, linear in log p."""
    import xarray as xr

    logp_t = np.log(p_target)

    def column(values, pressure):
        order = np.argsort(pressure)
        return np.interp(logp_t, np.log(pressure[order]), values[order],
                         left=np.nan, right=np.nan)

    names = [k for k in ("u", "v", "T", "q", "omega", "w", "source_mask") if k in ds]
    out = {}
    for k in names:
        out[k] = xr.apply_ufunc(
            column, ds[k], ds["pressure"],
            input_core_dims=[["level"], ["level"]],
            output_core_dims=[["plev"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"output_sizes": {"plev": len(p_target)}},
        )
    res = xr.Dataset(out).assign_coords(plev=p_target)
    return res.rename(plev="level")


# ----------------------------------------------------------------------------
# Adapters
# ----------------------------------------------------------------------------

ARCO_ERA5 = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"


@register_host("era5")
class ERA5Host(XarrayHost):
    """ERA5 on pressure levels from the public ARCO-ERA5 Zarr store.

    Needs network access and the `era5` extras (zarr, gcsfs). Not yet tested
    against the live store: check names and units on first use.
    """

    VARS = {
        "u_component_of_wind": "u",
        "v_component_of_wind": "v",
        "vertical_velocity": "omega",
        "temperature": "T",
        "specific_humidity": "q",
    }

    def __init__(self, store: str = ARCO_ERA5, margin_deg: float = 1.0):
        self.store = store
        self.margin = margin_deg

    def open(self, grid: Grid, start: str, end: str):  # pragma: no cover (network)
        import xarray as xr

        ds = xr.open_zarr(self.store, chunks=None, storage_options={"token": "anon"})
        ds = ds[list(self.VARS)].rename(self.VARS)
        ds = ds.rename(latitude="lat", longitude="lon").sel(time=slice(start, end))
        # ERA5 longitudes are 0..360; move to -180..180 to match typical grids.
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180).sortby("lon")
        ds = ds.assign_coords(level=ds.level * 100.0)  # hPa -> Pa
        m = self.margin
        ds = ds.sel(
            lat=slice(grid.lat.max() + m, grid.lat.min() - m),  # ERA5 lat is N -> S
            lon=slice(grid.lon.min() - m, grid.lon.max() + m),
        )
        return ds.load()


@register_host("synthetic")
class SyntheticHost:
    """Analytic jet from `host.synthetic_jet`, for tests and first runs.

    `start`/`end` are ignored; `nt` sets the number of output times.
    """

    name = "synthetic"

    def __init__(self, nt: int = 24, **jet_kwargs):
        self.nt = nt
        self.kw = jet_kwargs

    def load(self, grid: Grid, start: str = "", end: str = "") -> Forcing:
        from .host import synthetic_jet

        return synthetic_jet(grid, self.nt, **self.kw)


# Template for the next host (IFS forecasts, ICON, UM, NeuralGCM output, ...):
#
# @register_host("icon")
# class ICONHost(XarrayHost):
#     def open(self, grid, start, end):
#         ds = xr.open_mfdataset(...)                     # native output
#         ds = <remap unstructured -> lat/lon>            # e.g. via CDO beforehand
#         return ds.rename(...)  # u, v, w (m/s), T, q, pressure (Pa) on model levels
