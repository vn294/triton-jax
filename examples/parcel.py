"""0-D parcel test of the ice microphysics.

A parcel rises adiabatically at constant updraft w from ice saturation.
It should supersaturate, freeze homogeneously near the Koop threshold, then
relax back toward ice saturation as the crystals grow. Faster updrafts should
make more crystals.

    python examples/parcel.py
"""

import jax
import jax.numpy as jnp

from triton_jax import micro

CP = 1004.0


def parcel(w, T0=220.0, p0=30000.0, dt=5.0, n_steps=1440):
    prm = micro.default_micro_params()
    qv0 = micro.q_sat_ice(T0, p0)

    def body(carry, _):
        T, p, qv, qi, ni = carry
        rho = micro.air_density(T, p)
        T = T - micro.G / CP * w * dt
        p = p - rho * micro.G * w * dt
        qv, qi, ni = micro.microphysics_step(qv, qi, ni, T, p, w, dt, prm)
        return (T, p, qv, qi, ni), (micro.rh_ice(qv, T, p), ni)

    init = tuple(jnp.asarray(x) for x in (T0, p0, qv0, 0.0, 0.0))
    _, (rhi, ni) = jax.lax.scan(body, init, None, length=n_steps)
    return rhi, ni


if __name__ == "__main__":
    for w in (0.05, 0.1, 0.5):
        rhi, ni = parcel(w)
        print(f"w = {w:4.2f} m/s: peak RHi = {float(rhi.max()):.3f}, "
              f"final RHi = {float(rhi[-1]):.3f}, Ni = {float(ni[-1]):.3g} /kg")
