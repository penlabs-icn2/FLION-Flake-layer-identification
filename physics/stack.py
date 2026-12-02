# physics/stack.py
"""Multilayer thin‑film optics at normal incidence."""

import numpy as np
from physics.materials import Material


def r_interface(n1, k1, n2, k2):
    """Complex amplitude reflection coefficient at normal incidence."""
    n1c = n1 - 1j * k1
    n2c = n2 - 1j * k2
    return (n1c - n2c) / (n1c + n2c)


def beta_phase(d_nm, n, k, wl_nm):
    """Phase thickness beta = 2π n~ d / λ (normal incidence)."""
    ntilde = n - 1j * k
    return 2 * np.pi * ntilde * d_nm / wl_nm


class Layer:
    """A physical layer in a thin‑film stack."""
    def __init__(self, material: Material, d_nm: float, name=None):
        self.material = material
        self.d_nm = float(d_nm)
        self.name = name or getattr(material, "name", "layer")


class Stack:
    """
    Generic multilayer stack for normal incidence.
    Layers are ordered top → bottom. The last layer is the
    semi‑infinite substrate (set d_nm = 0).
    """
    def __init__(self, layers_top_to_bottom):
        if len(layers_top_to_bottom) < 2:
            raise ValueError("Stack requires at least incident medium + substrate.")
        self.layers = list(layers_top_to_bottom)

    def r_total(self, wl_nm):
        """Complex total reflection coefficient (from top)."""
        wl_nm = np.asarray(wl_nm, float)

        # Evaluate n,k for each layer at given wavelengths
        n_list = []
        k_list = []
        for layer in self.layers:
            n, k = layer.material.nk(wl_nm)
            n_list.append(n)
            k_list.append(k)

        # Recursion from bottom interface upward
        r_eff = 0.0 + 0.0j
        for i in reversed(range(len(self.layers) - 1)):
            r_i = r_interface(n_list[i], k_list[i], n_list[i + 1], k_list[i + 1])

            d_below = self.layers[i + 1].d_nm
            if d_below > 0:
                beta = beta_phase(d_below, n_list[i + 1], k_list[i + 1], wl_nm)
                phase = np.exp(-2j * beta)
                r_eff = (r_i + r_eff * phase) / (1 + r_i * r_eff * phase)
            else:
                r_eff = r_i

        return r_eff

    def reflectance(self, wl_nm):
        """R(λ) = |r_total|^2."""
        r = self.r_total(wl_nm)
        return np.abs(r) ** 2