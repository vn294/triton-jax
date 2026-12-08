import numpy as np
import pytest

xr = pytest.importorskip("xarray")

from triton_jax import regional_grid
from triton_jax.hosts import (
    HostAdapter,
    XarrayHost,
    available_hosts,
    get_host,
    register_host,
    to_forcing,
)

GRID = regional_grid(lon_range=(-20, 0), lat_range=(45, 55), p_range=(20000, 30000),
                     nx=6, ny=5, nz=4)
TIMES = np.array(["2025-01-01T00", "2025-01-01T01"], dtype="datetime64[ns]")
LAT = np.arange(60.0, 39.0, -1.0)  # north -> south, like ERA5
LON = np.arange(-30.0, 11.0, 1.0)


def field(fn, shape_dims, coords):
    return xr.DataArray(fn, dims=shape_dims, coords=coords)


def pressure_level_dataset():
    """Host on pressure levels; T is linear in log(p) so interpolation is exact."""
    level = np.array([15000.0, 20000.0, 25000.0, 30000.0, 35000.0])
    shape = (len(TIMES), len(level), len(LAT), len(LON))
    logp = np.log(level)[None, :, None, None] * np.ones(shape)
    coords = {"time": TIMES, "level": level, "lat": LAT, "lon": LON}
    dims = ("time", "level", "lat", "lon")
    return xr.Dataset({
        "u": (dims, np.full(shape, 20.0)),
        "v": (dims, np.full(shape, -5.0)),
        "omega": (dims, np.full(shape, -0.1)),
        "T": (dims, 200.0 + 10.0 * (logp - np.log(20000.0))),
        "q": (dims, np.full(shape, 5e-5)),
    }, coords=coords)


def model_level_dataset():
    """Host on model levels with a 3-D pressure field and w in m/s."""
    nlev = 8
    shape = (len(TIMES), nlev, len(LAT), len(LON))
    # pressure varies a little with latitude, as on terrain-following levels
    p1d = np.linspace(12000.0, 40000.0, nlev)
    pressure = p1d[None, :, None, None] * (1 + 0.01 * np.sin(np.deg2rad(LAT)))[None, None, :, None]
    pressure = pressure * np.ones(shape)
    coords = {"time": TIMES, "level": np.arange(nlev), "lat": LAT, "lon": LON}
    dims = ("time", "level", "lat", "lon")
    return xr.Dataset({
        "u": (dims, np.full(shape, 10.0)),
        "v": (dims, np.zeros(shape)),
        "w": (dims, np.full(shape, 0.05)),
        "T": (dims, 200.0 + 10.0 * np.log(pressure / 20000.0)),
        "q": (dims, np.full(shape, 4e-5)),
        "pressure": (dims, pressure),
    }, coords=coords)


def expected_T():
    return 200.0 + 10.0 * np.log(np.asarray(GRID.p) / 20000.0)


def test_pressure_level_host():
    f = to_forcing(pressure_level_dataset(), GRID)
    assert f.T.shape == (2, *GRID.shape)
    np.testing.assert_allclose(f.T[0, :, 2, 3], expected_T(), atol=1e-4)
    np.testing.assert_allclose(f.u, 20.0)


def test_model_level_host_with_w():
    f = to_forcing(model_level_dataset(), GRID)
    assert f.T.shape == (2, *GRID.shape)
    np.testing.assert_allclose(f.T[0, :, 2, 3], expected_T(), atol=1e-4)
    assert float(f.omega.max()) < 0  # rising air -> negative omega


def test_custom_adapter_registers_and_loads():
    @register_host("fake-ml")
    class FakeHost(XarrayHost):
        def open(self, grid, start, end):
            return model_level_dataset().sel(time=slice(start, end))

    assert "fake-ml" in available_hosts()
    host = get_host("fake-ml")
    assert isinstance(host, HostAdapter)
    f = host.load(GRID, "2025-01-01T00", "2025-01-01T00")
    assert f.u.shape == (1, *GRID.shape)


def test_synthetic_host_and_errors():
    f = get_host("synthetic", nt=3).load(GRID)
    assert f.T.shape == (3, *GRID.shape)
    with pytest.raises(KeyError):
        get_host("nope")
    with pytest.raises(ValueError, match="standard form"):
        to_forcing(pressure_level_dataset().drop_vars("q"), GRID)
    far = regional_grid(lon_range=(100, 120), lat_range=(45, 55), nx=4, ny=4, nz=3,
                        p_range=(20000, 30000))
    with pytest.raises(ValueError, match="non-finite"):
        to_forcing(pressure_level_dataset(), far)
