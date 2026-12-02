# physics/factory.py
import copy
import yaml
import numpy as np
from physics.materials import (
    ConstantMaterial, CSVMaterialSeparateNK, LayerDependentMaterial, InterpolatedBulkMaterial
)
from physics.stack import Layer, Stack
from physics.flake_optics import FlakeOptics
from camera.illuminant import load_illuminant
from camera.colour import make_colour_converter


def load_config(config_path="config/default.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def build_optics(config):
    """Build substrate stack, flake optics, and wavelength grid."""
    # Wavelength grid
    wl = np.linspace(config["wl"]["start"], config["wl"]["stop"],
                     config["wl"]["steps"])

    # Substrate materials
    sio2_cfg = config["substrate"]["material_SiO2"]
    si_cfg   = config["substrate"]["material_Si"]
    sio2 = CSVMaterialSeparateNK(
        sio2_cfg["n_csv"], sio2_cfg["k_csv"],
        wl_col=sio2_cfg.get("wl_col", "wl"), wl_unit=sio2_cfg.get("wl_unit", "um"), name="SiO2"
    )
    si = CSVMaterialSeparateNK(
        si_cfg["n_csv"], si_cfg["k_csv"],
        wl_col=si_cfg.get("wl_col", "wl"), wl_unit=si_cfg.get("wl_unit", "um"), name="Si"
    )
    air = ConstantMaterial(1.0, 0.0, name="air")

    d_sio2 = config["substrate"]["d_sio2_nm"]
    substrate_stack = Stack([Layer(air, 0), Layer(sio2, d_sio2), Layer(si, 0)])

    # Flake material from its own YAML (config/materials/)
    material_cfg_path = config["flake"]["material_config"]
    with open(material_cfg_path, "r") as f:
        material_cfg = yaml.safe_load(f)

    flake_optics = build_flake_optics_from_config(
        material_cfg, sio2=sio2, si=si, air=air, d_sio2=d_sio2
    )

    return wl, substrate_stack, flake_optics

def build_camera(config, wl):
    cam_cfg = config['camera']
    illum_cfg = config['illuminant']
    illuminant = load_illuminant(wl, illum_cfg)

    sens_files = {
        'R': cam_cfg['red_sensitivity_csv'],
        'G': cam_cfg['green_sensitivity_csv'],
        'B': cam_cfg['blue_sensitivity_csv']
    }

    cal_mat = None
    if cam_cfg.get('calibration_matrix') is not None:
        cal_mat = np.array(cam_cfg['calibration_matrix'])

    # output_encoding / flare_k: calibrated on real per-layer contrasts.
    # Defaults: sRGB output, no flare.
    converter = make_colour_converter(wl, illuminant, sens_files,
                                      white_target=cam_cfg['white_balance_target'],
                                      calibration_matrix=cal_mat,
                                      output_encoding=cam_cfg.get('output_encoding', 'srgb'),
                                      flare_k=cam_cfg.get('flare_k', 1.0))
    return converter


def _with_contrast_correction(layer_to_RGB, corrections):
    """Per-layer contrast correction measured on real images:
    colour(L) = sub + (colour(L) - sub) * corrections[L]   (e.g. {1: 1.10})."""
    corrections = {int(k): float(v) for k, v in (corrections or {}).items()}
    if not corrections:
        return layer_to_RGB
    sub = np.array(layer_to_RGB(0), dtype=np.float32)

    def corrected(L):
        k = corrections.get(int(L), 1.0)
        if k == 1.0:
            return layer_to_RGB(L)
        col = sub + (np.array(layer_to_RGB(L), dtype=np.float32) - sub) * k
        return tuple(np.clip(np.round(col), 0, 255).astype(np.uint8))
    return corrected


def create_pipeline(config):
    wl, substrate_stack, flake_optics = build_optics(config)
    converter = build_camera(config, wl)
    converter.bind_flake(flake_optics)
    layer_to_RGB = _with_contrast_correction(converter.layer_to_RGB,
                                             config['flake'].get('layer_contrast_correction'))
    return layer_to_RGB, flake_optics, substrate_stack, wl


def create_converter(config):
    """The bound ColourConverter of create_pipeline (camera spectra, illuminant,
    exposure), without the per-layer contrast correction. For diagnostics."""
    wl, _, flake_optics = build_optics(config)
    converter = build_camera(config, wl)
    converter.bind_flake(flake_optics)
    return converter


def build_optics_variants(config, n_variants=12):
    """
    Build several independent (layer_to_RGB) colour LUTs, each with a randomly
    perturbed SiO2 thickness and illuminant colour temperature, to reflect
    realistic fabrication / lighting variability. This is a discrete
    approximation of continuous per-patch randomization: rebuilding the full
    spectral pipeline (CSV loads + integrals) on every single patch would be
    far too slow, so instead we precompute a handful of variants once, and
    the dataset generator randomly samples one per patch.

    Reads (and requires) these optional config keys, falling back to 0
    (no variation) if absent:
      substrate.d_sio2_variation_nm       -> ± range around d_sio2_nm
      illuminant.temperature_variation_K  -> ± range around temperature_K

    Returns
    -------
    list of callables: each layer_to_RGB(L) -> (R,G,B) tuple
    """
    d_sio2_base = config["substrate"]["d_sio2_nm"]
    d_sio2_var = config["substrate"].get("d_sio2_variation_nm", 0.0)

    illum_base = config["illuminant"]["temperature_K"]
    illum_var = config["illuminant"].get("temperature_variation_K", 0.0)

    variants = []
    for _ in range(n_variants):
        cfg_variant = copy.deepcopy(config)
        cfg_variant["substrate"]["d_sio2_nm"] = float(
            d_sio2_base + np.random.uniform(-d_sio2_var, d_sio2_var)
        )
        cfg_variant["illuminant"]["temperature_K"] = float(
            illum_base + np.random.uniform(-illum_var, illum_var)
        )

        layer_to_RGB, _, _, _ = create_pipeline(cfg_variant)
        variants.append(layer_to_RGB)

    return variants


def build_flake_optics_from_config(material_cfg, sio2, si, air, d_sio2):
    """
    Read a material YAML (config/materials/*.yaml) and return a FlakeOptics object.
    Supported formats:
      - interpolated_bulk (graphene, hBN): n,k blended from the monolayer to
        the bulk values as the layer number grows;
      - layer_dependent (MoS2, WS2): one n,k CSV pair per layer number, either
        as a block `layer_dependent: {N_list, nk_path_pattern, ...}` or as
        `layer_dependent: true` with those keys at the top level;
      - layer-independent n,k (WTe2): `nk_csv: {n, k}`, or with
        `anisotropic: true` two in-plane directions `nk_csv_alpha` / `nk_csv_beta`
        whose reflectances are averaged (unpolarized light).
    """
    name = material_cfg['name']
    d_mono = material_cfg['d_mono_nm']
    wl_col = material_cfg.get('wl_col', 'wl')
    wl_unit = material_cfg.get('wl_unit', 'um')

    def csv_material(n_csv, k_csv, label, cfg=None):
        cfg = cfg or {}
        return CSVMaterialSeparateNK(n_csv, k_csv, wl_col=cfg.get('wl_col', wl_col),
                                     n_col=cfg.get('n_col', material_cfg.get('n_col', 'n')),
                                     k_col=cfg.get('k_col', material_cfg.get('k_col', 'k')),
                                     wl_unit=cfg.get('wl_unit', wl_unit), name=label)

    def builder(material_for_N):
        def stack_builder(N):
            if N == 0:                  # substrate only, no flake material
                return Stack([Layer(air, 0), Layer(sio2, d_sio2), Layer(si, 0)])
            return Stack([Layer(air, 0), Layer(material_for_N(N), N * d_mono),
                          Layer(sio2, d_sio2), Layer(si, 0)])
        return stack_builder

    # --- Case 1: layer-dependent n,k (MoS2, WS2) ---
    ld = material_cfg.get('layer_dependent', False)
    if ld:
        ld_cfg = ld if isinstance(ld, dict) else material_cfg
        mats_by_N = {}
        for N in ld_cfg['N_list']:
            mats_by_N[N] = csv_material(ld_cfg['nk_path_pattern'].format(N=N, nk='n'),
                                        ld_cfg['nk_path_pattern'].format(N=N, nk='k'),
                                        f"{name}_{N}L", ld_cfg)
        ld_material = LayerDependentMaterial(mats_by_N, fallback=ld_cfg.get('fallback', 'nearest'),
                                             name=name)
        return FlakeOptics(builder(ld_material.for_N), name=name)

    # --- Case 2: interpolated bulk (graphene, hBN) ---
    if 'interpolated_bulk' in material_cfg:
        cfg = material_cfg['interpolated_bulk']
        mat_1L = csv_material(cfg['one_layer']['n_csv'], cfg['one_layer']['k_csv'],
                              f"{name}_1L", cfg['one_layer'])
        mat_bulk = csv_material(cfg['bulk']['n_csv'], cfg['bulk']['k_csv'],
                                f"{name}_bulk", cfg['bulk'])
        bulk_material = InterpolatedBulkMaterial(mat_1L, mat_bulk, N_bulk=cfg.get('N_bulk', 10), name=name)
        return FlakeOptics(builder(bulk_material.for_N), name=name)

    # --- Case 3: layer-independent n,k, optionally in-plane anisotropic (WTe2) ---
    if material_cfg.get('anisotropic', False):
        a, b = material_cfg['nk_csv_alpha'], material_cfg['nk_csv_beta']
        mat_a = csv_material(a['n'], a['k'], f"{name}_alpha")
        mat_b = csv_material(b['n'], b['k'], f"{name}_beta")
        return FlakeOptics(builder(lambda N: mat_a), builder(lambda N: mat_b), name=name)
    if 'nk_csv' in material_cfg:
        c = material_cfg['nk_csv']
        mat = csv_material(c['n'], c['k'], name)
        return FlakeOptics(builder(lambda N: mat), name=name)

    raise ValueError(f"Material config for '{name}' needs 'interpolated_bulk', 'layer_dependent', "
                     f"'nk_csv' or 'anisotropic' + 'nk_csv_alpha'/'nk_csv_beta'.")
