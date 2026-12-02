# physics/flake_optics.py
"""Convenience wrappers for building flake stacks and computing contrast."""

from physics.stack import Stack


def contrast_percent(R_sub, R_flake):
    """Fractional contrast C = (R_sub - R_flake) / R_sub * 100."""
    return (R_sub - R_flake) / R_sub * 100.0


def contrast_michelson_percent(R_sub, R_flake, eps=1e-12):
    """Bounded contrast (Michelson‑like) in [-100, 100]%."""
    return (R_flake - R_sub) / (R_flake + R_sub + eps) * 100.0


class FlakeOptics:
    """
    Reflectance of a flake for a given number of layers.
    Supports in-plane anisotropy by averaging the reflectances
    from two separate stack builders (alpha / beta).
    """
    def __init__(self, stack_builder_alpha, stack_builder_beta=None, name="flake"):
        """
        stack_builder_alpha(N) → Stack for alpha direction.
        stack_builder_beta (optional) → Stack for beta direction.
        """
        self.stack_builder_alpha = stack_builder_alpha
        self.stack_builder_beta = stack_builder_beta
        self.name = name

    def reflectance(self, wl_nm, N_layers: int):
        R_a = self.stack_builder_alpha(N_layers).reflectance(wl_nm)
        if self.stack_builder_beta is None:
            return R_a
        R_b = self.stack_builder_beta(N_layers).reflectance(wl_nm)
        return 0.5 * (R_a + R_b)


class ContrastModel:
    """
    Combines a substrate stack and a flake optics object
    to compute contrast vs wavelength and layer number.
    """
    def __init__(self, substrate_stack: Stack, flake_optics: FlakeOptics,
                 contrast_fn=contrast_percent):
        self.substrate_stack = substrate_stack
        self.flake_optics = flake_optics
        self.contrast_fn = contrast_fn

    def substrate_reflectance(self, wl_nm):
        return self.substrate_stack.reflectance(wl_nm)

    def contrast(self, wl_nm, N_layers: int):
        R_sub = self.substrate_reflectance(wl_nm)
        R_flk = self.flake_optics.reflectance(wl_nm, N_layers)
        return self.contrast_fn(R_sub, R_flk)

    def contrast_vs_layers(self, wl_nm, N_list):
        R_sub = self.substrate_reflectance(wl_nm)
        out = {}
        for N in N_list:
            R_flk = self.flake_optics.reflectance(wl_nm, int(N))
            out[int(N)] = self.contrast_fn(R_sub, R_flk)
        return out