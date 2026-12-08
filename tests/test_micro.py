import jax.numpy as jnp
import numpy as np

from triton_jax import micro


def test_e_sat_ice_reference_value():
    # Murphy & Koop (2005): ~ 611.15 Pa at the triple point
    np.testing.assert_allclose(micro.e_sat_ice(273.16), 611.15, rtol=2e-3)


def test_deposition_relaxes_to_saturation_and_conserves_water():
    prm = micro.default_micro_params()
    T, p = jnp.asarray(220.0), jnp.asarray(25000.0)
    qs = micro.q_sat_ice(T, p)
    qv, qi, ni = 1.3 * qs, jnp.asarray(1e-6), jnp.asarray(1e5)
    total = qv + qi
    # tau ~ 40 min for N = 1e5 /kg, so integrate ~8 h
    for _ in range(300):
        qv, qi, ni = micro.deposition(qv, qi, ni, T, p, 100.0, prm)
    np.testing.assert_allclose(qv / qs, 1.0, atol=1e-3)
    np.testing.assert_allclose(qv + qi, total, rtol=1e-5)


def test_homogeneous_freezing_triggers_only_above_threshold():
    prm = micro.default_micro_params()
    T, p = jnp.asarray(215.0), jnp.asarray(25000.0)
    qs = micro.q_sat_ice(T, p)
    s_crit = micro.koop_threshold(T)
    w = jnp.asarray(0.1)
    _, _, ni_below = micro.homogeneous_freezing(0.9 * s_crit * qs, 0.0, 0.0, T, p, w, prm)
    _, _, ni_above = micro.homogeneous_freezing(1.1 * s_crit * qs, 0.0, 0.0, T, p, w, prm)
    assert float(ni_below) < 1.0
    np.testing.assert_allclose(ni_above, prm.n_hom_ref, rtol=1e-2)
