"""Relaxation of vapour toward the host model where the host is trusted.

The mask marks "source" regions (e.g. strong water-vapour divergence, after
Driver et al. 2025b) where host humidity is most accurate. Computing that mask
from host fields is a TODO; for now it is supplied in the Forcing.
"""

from __future__ import annotations

import jax.numpy as jnp


def relax_to_host(qv, qv_host, mask, dt, tau=3600.0):
    weight = mask * (1.0 - jnp.exp(-dt / tau))
    return qv + weight * (qv_host - qv)
