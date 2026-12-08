"""Regular longitude-latitude-pressure grid.

Arrays are laid out as (nz, ny, nx): pressure levels (top -> bottom, i.e.
increasing pressure), latitudes (south -> north), longitudes (west -> east).
All quantities live at cell centres; face values are derived where needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

EARTH_RADIUS = 6.371e6  # m


@dataclass(frozen=True)
class Grid:
    lon: np.ndarray  # (nx,) degrees, cell centres
    lat: np.ndarray  # (ny,) degrees, cell centres
    p: np.ndarray  # (nz,) Pa, cell centres, increasing downward
    periodic_x: bool = False  # True for a global (wrap-around) domain

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self.p), len(self.lat), len(self.lon))

    # --- spacings -------------------------------------------------------
    @property
    def dlon(self) -> float:
        return float(np.deg2rad(self.lon[1] - self.lon[0]))

    @property
    def dlat(self) -> float:
        return float(np.deg2rad(self.lat[1] - self.lat[0]))

    @property
    def dp(self) -> jnp.ndarray:
        """Layer thickness in Pa, shape (nz,). Edges halfway between centres."""
        p = np.asarray(self.p, dtype=float)
        edges = np.empty(len(p) + 1)
        edges[1:-1] = 0.5 * (p[1:] + p[:-1])
        edges[0] = p[0] - 0.5 * (p[1] - p[0])
        edges[-1] = p[-1] + 0.5 * (p[-1] - p[-2])
        return jnp.asarray(np.diff(edges))

    # --- metric terms ---------------------------------------------------
    @property
    def coslat(self) -> jnp.ndarray:
        """cos(latitude) at cell centres, shape (ny,)."""
        return jnp.cos(jnp.deg2rad(jnp.asarray(self.lat)))

    @property
    def coslat_faces(self) -> jnp.ndarray:
        """cos(latitude) at the ny+1 meridional faces."""
        lat = np.asarray(self.lat, dtype=float)
        d = lat[1] - lat[0]
        faces = np.concatenate([[lat[0] - d / 2], lat + d / 2])
        return jnp.cos(jnp.deg2rad(jnp.asarray(np.clip(faces, -90, 90))))


def regional_grid(
    lon_range=(-60.0, 0.0),
    lat_range=(40.0, 65.0),
    p_range=(15000.0, 40000.0),
    nx=60,
    ny=25,
    nz=16,
) -> Grid:
    """Convenience constructor: a North Atlantic UTLS box by default."""
    lon = np.linspace(*lon_range, nx)
    lat = np.linspace(*lat_range, ny)
    p = np.linspace(*p_range, nz)
    return Grid(lon=lon, lat=lat, p=p, periodic_x=False)
