# synthetic_gen/generator.py
"""Synthetic flake patches.
"""
import os
import json
import datetime
import numpy as np
from PIL import Image, ImageDraw
from shapes.primitive_shapes import generate_shape_set
from synthetic_gen.render import draw_flake_on_canvas
from camera.normalize import normalize_to_substrate
from synthetic_gen.augmentations import (
    add_colour_balance_jitter, add_colour_cast, add_local_brightness, add_sensor_noise,
    add_vignette, apply_microscope_blur, add_gaussian_noise,
    add_dust_specks, add_pmma_residue,
    add_shot_noise, add_realistic_illumination, add_tilt_blur,
    add_thickness_gradient, add_crack, add_edge_darkening, add_fold_reflections,
    add_thickness_mottling, add_specular_edges, desaturate, add_brightness_variation,
    add_tape_residue,
)

# Colours are pre-computed for layer numbers 0 .. max_lut_layer(gen_cfg)
MAX_LAYER = 20

# Cache of colour LUTs keyed by (id(layer_to_RGB), size) (several optics variants).
_COLOR_LUT_CACHE = {}


def max_lut_layer(gen_cfg):
    """Largest layer count that can be rendered: two stacked bulk flakes."""
    return max(MAX_LAYER, 2 * int(gen_cfg.get('bulk_layer_range', [4, 18])[1]))


def _sample_photons(p, rng=np.random):
    """photons_per_pixel may be a number or [min, max] (log-uniform per patch)."""
    if isinstance(p, (list, tuple)):
        return float(np.exp(rng.uniform(np.log(p[0]), np.log(p[1]))))
    return float(p)


def _rasterize_polygon(poly, patch_size):
    """Boolean mask (patch_size x patch_size) of a polygon."""
    poly_img = Image.new('L', (patch_size, patch_size), 0)
    ImageDraw.Draw(poly_img).polygon(
        [(int(pt[0]), int(pt[1])) for pt in poly], fill=255
    )
    return np.array(poly_img).astype(bool)


def _filter_non_overlapping(new_shapes, patch_size, occupied):
    """Drop flakes overlapping `occupied`; updates `occupied` in place."""
    kept = []
    for s in new_shapes:
        pm = _rasterize_polygon(s['polygon'], patch_size)
        if (pm & occupied).any():
            continue
        occupied |= pm
        kept.append(s)
    return kept


def _draw_with_overlap(img, mask, shapes, patch_size, COLOR_LUT, count=None):
    """Overlap mode: layers add up where flakes overlap (a 1L flake on a 2L flake
    gives a 3L region with the 3L colour and label; >= 4 layers -> bulk label)."""
    shapes_sorted = sorted(shapes, key=lambda s: s['layer'], reverse=True)
    effective = np.zeros((patch_size, patch_size), dtype=np.int32)
    img_np = np.array(img)
    mask_np = np.array(mask)

    for s in shapes_sorted:
        L = s['layer']
        cls = s['class_label']
        poly_mask = _rasterize_polygon(s['polygon'], patch_size)
        if count is not None:
            count[poly_mask] += 1
        existing_overlap = poly_mask & (effective > 0)

        new_region = poly_mask & (effective == 0)
        if new_region.any():
            effective[new_region] = L
            img_np[new_region] = COLOR_LUT[L]
            mask_np[new_region] = cls

        if existing_overlap.any():
            valid = existing_overlap & (L <= effective)
            if valid.any():
                total_layers = np.clip(effective[valid] + L, 1, len(COLOR_LUT) - 1)
                effective[valid] = total_layers
                for total in np.unique(total_layers):
                    region = valid & (effective == total)
                    img_np[region] = COLOR_LUT[int(total)]
                    mask_np[region] = int(total) if int(total) <= 3 else 4

    return img_np, mask_np


def overlap_probability(gen_cfg):
    """Fraction of patches rendered in overlap mode.
    overlap_fraction (0..1) wins if set; otherwise allow_overlap (true -> 1, false -> 0).
    A mixed dataset (e.g. 0.5) lets an overlap fine-tune keep seeing isolated flakes."""
    f = gen_cfg.get('overlap_fraction', None)
    if f is None:
        return 1.0 if gen_cfg.get('allow_overlap', False) else 0.0
    return float(f)


def _force_overlaps(shapes, n_pairs):
    """Move n_pairs flakes so that each partially covers another flake.
    Without this, only ~40% of 'overlap' patches contain any overlap at all
    (~5% of flake pixels), which is a weak signal for an overlap fine-tune.
    Returns (shapes, set of indices involved in a forced pair)."""
    paired = set()
    if len(shapes) < 2 or n_pairs <= 0:
        return shapes, paired
    for _ in range(n_pairs):
        a, b = np.random.choice(len(shapes), 2, replace=False)
        paired.update((int(a), int(b)))
        pa = shapes[a]['polygon'].astype(np.float64)
        pb = shapes[b]['polygon'].astype(np.float64)
        ca, cb = pa.mean(0), pb.mean(0)
        r_b = np.sqrt(np.ptp(pb[:, 0]) * np.ptp(pb[:, 1]) / np.pi) + 1.0   # rough radius of b
        ang = np.random.uniform(0, 2 * np.pi)
        target = cb + np.random.uniform(0.3, 0.9) * r_b * np.array([np.cos(ang), np.sin(ang)])
        shapes[a] = {**shapes[a], 'polygon': np.round(pa + (target - ca)).astype(np.int32)}
    return shapes, paired


def _sample_shapes(patch_size, gen_cfg, overlap):
    max_flakes = gen_cfg.get('max_flakes_per_patch', 6)
    kw = dict(
        max_flakes=max_flakes,
        size_range=gen_cfg.get('size_range', (15, 50)),
        layer_distribution=gen_cfg.get('layer_distribution', None),
        aspect_ratio_range=(gen_cfg.get('aspect_ratio_range', [1.5, 3.0])
                            if gen_cfg.get('graphene_mode', False) else None),
        bulk_class=gen_cfg.get('bulk_class'),
        bulk_layer_range=gen_cfg.get('bulk_layer_range', [4, 18]),
        merge_thick_into_bulk=gen_cfg.get('merge_thick_into_bulk', False),
        bulk_thin_range=gen_cfg.get('bulk_thin_range'),          # e.g. [4, 7]
        bulk_thin_fraction=gen_cfg.get('bulk_thin_fraction'),    # e.g. 0.5
        size_sampling=gen_cfg.get('size_sampling', 'uniform'),   # 'uniform' | 'loguniform'
        edge_jitter=gen_cfg.get('edge_jitter', 0.12),            # 0.12 = old wavy edges
    )
    empty_prob = gen_cfg.get('empty_probability', 0.0)
    if empty_prob > 0 and np.random.rand() < empty_prob:
        return []
    if overlap:
        # Stacks turn thin flakes into thicker regions (1+1=2L, 2+2=bulk), so
        # overlap patches can draw from a thinner layer mix to keep the LABEL
        # distribution balanced (otherwise the fine-tune's class prior drifts thicker).
        if gen_cfg.get('overlap_layer_distribution'):
            kw = {**kw, 'layer_distribution': gen_cfg['overlap_layer_distribution']}
        shapes = generate_shape_set(patch_size, **kw)
        lo, hi = gen_cfg.get('overlap_pairs_per_patch', [0, 0])
        shapes, paired = _force_overlaps(shapes, np.random.randint(lo, hi + 1))
        if not gen_cfg.get('overlap_isolate_rest', False) or not paired:
            return shapes
        # Keep the forced pairs; every other flake must be isolated (like real
        # samples: a few stacks among many isolated flakes of all sizes).
        occupied = np.zeros((patch_size, patch_size), dtype=bool)
        kept = [shapes[i] for i in sorted(paired)]
        for s_ in kept:
            occupied |= _rasterize_polygon(s_['polygon'], patch_size)
        rest = [shapes[i] for i in range(len(shapes)) if i not in paired]
        kept += _filter_non_overlapping(rest, patch_size, occupied)
        for _ in range(gen_cfg.get('max_overlap_retries', 10)):
            if len(kept) >= max_flakes:
                break
            kept += _filter_non_overlapping(generate_shape_set(patch_size, **kw),
                                            patch_size, occupied)
        return kept[:max(max_flakes, len(paired))]

    shapes = []
    occupied = np.zeros((patch_size, patch_size), dtype=bool)
    for _ in range(gen_cfg.get('max_overlap_retries', 10)):
        if len(shapes) >= max_flakes:
            break
        shapes.extend(_filter_non_overlapping(generate_shape_set(patch_size, **kw),
                                              patch_size, occupied))
    return shapes


def _render_patch(patch_size, layer_to_RGB, config):
    """Scene + camera. Returns uint8 image (before normalization), mask, and the
    overlap map (bool, True where >= 2 flakes are stacked)."""
    gen_cfg = config.get('generator', {})
    img = Image.new('RGB', (patch_size, patch_size), layer_to_RGB(0))
    mask = Image.new('L', (patch_size, patch_size), 0)

    n_lut = max_lut_layer(gen_cfg)
    lut_key = (id(layer_to_RGB), n_lut)
    if lut_key not in _COLOR_LUT_CACHE:
        _COLOR_LUT_CACHE[lut_key] = np.array(
            [layer_to_RGB(l) for l in range(n_lut + 1)], dtype=np.uint8)
    COLOR_LUT = _COLOR_LUT_CACHE[lut_key]

    overlap = np.random.rand() < overlap_probability(gen_cfg)
    shapes = _sample_shapes(patch_size, gen_cfg, overlap)
    max_layer = max([s['layer'] for s in shapes], default=6)

    # ================= 1. SCENE =================
    count = np.zeros((patch_size, patch_size), dtype=np.int16)
    if overlap:
        img_np, mask_np = _draw_with_overlap(img, mask, shapes, patch_size, COLOR_LUT, count=count)
    else:
        for s in shapes:
            draw_flake_on_canvas(img, mask, s['polygon'], s['class_label'], layer_to_RGB(s['layer']))
        img_np, mask_np = np.array(img), np.array(mask)

    # Per-flake defects on each flake's whole polygon, INCLUDING the parts
    # covered by / covering other flakes, so overlap regions are not "cleaner"
    # than single flakes (that would be a shortcut for the network).
    for s in sorted(shapes, key=lambda s: s['layer'], reverse=True):
        fm = _rasterize_polygon(s['polygon'], patch_size) & (mask_np > 0)
        if not fm.any():
            continue
        L = s['layer']
        if gen_cfg.get('thickness_gradient', False):       # label noise, keep off
            img_np = add_thickness_gradient(img_np, fm, L, layer_to_RGB, max_layer,
                                            strength=gen_cfg.get('gradient_strength', 0.4))
        if gen_cfg.get('thickness_mottling', False):
            img_np = add_thickness_mottling(img_np, fm, L, layer_to_RGB, max_layer,
                                            noise_scale=gen_cfg.get('mottling_scale', 0.05))
        if gen_cfg.get('folds', False) and np.random.rand() < gen_cfg.get('fold_probability', 0.6):
            img_np = add_fold_reflections(img_np, fm, L, layer_to_RGB, max_layer,
                                          num_folds=gen_cfg.get('folds_per_flake', 2),
                                          intensity=gen_cfg.get('fold_intensity', 0.4))
        if gen_cfg.get('cracks', False) and np.random.rand() < gen_cfg.get('crack_probability', 0.15):
            img_np = add_crack(img_np, fm, L, gen_cfg.get('max_crack_length', 100))
        # Edge effects: separate keys now (the shared edge_thickness: 0.2 made both no-ops)
        if gen_cfg.get('edge_darkening', False):
            img_np = add_edge_darkening(img_np, fm, L,
                                        thickness=gen_cfg.get('edge_darkening_thickness', 1.5))
        if gen_cfg.get('specular_edges', False):
            img_np = add_specular_edges(img_np, fm, L,
                                        thickness=gen_cfg.get('specular_edge_thickness', 1.0),
                                        intensity=gen_cfg.get('specular_edge_intensity', 1.1))

    # Substrate / surface artefacts (label unchanged)
    if gen_cfg.get('dust', False):
        img_np = add_dust_specks(img_np, max_specks=gen_cfg.get('dust_max', 10))
    if gen_cfg.get('pmma', False):
        img_np = add_pmma_residue(img_np, max_blobs=gen_cfg.get('pmma_blobs', 2))
    # Exfoliation tape residue: cyan blobs / smears / patches,
    # weaker on flakes; labels unchanged. Ranges default to the measured ones.
    if gen_cfg.get('tape_residue', False) and np.random.rand() < gen_cfg.get('residue_probability', 0.6):
        img_np = add_tape_residue(
            img_np, mask_np,
            n_blobs=tuple(gen_cfg.get('residue_blobs', (1, 14))),
            blob_radius=tuple(gen_cfg.get('residue_blob_radius', (1.0, 7.0))),
            blob_core=tuple(gen_cfg.get('residue_blob_strength', (0.25, 0.6))),
            n_smears=tuple(gen_cfg.get('residue_smears', (2, 14))),
            smear_width=tuple(gen_cfg.get('residue_smear_width', (1, 2))),
            smear_strength=tuple(gen_cfg.get('residue_smear_strength', (0.06, 0.2))),
            patch_coverage=tuple(gen_cfg.get('residue_patch_coverage', (0.0, 0.10))),
            patch_strength=tuple(gen_cfg.get('residue_patch_strength', (0.05, 0.14))),
            on_flake_factor=gen_cfg.get('residue_on_flake_factor', 0.3),
        )

    # ================= 2. ILLUMINATION =================
    if gen_cfg.get('vignette_strength', 0) > 0:
        img_np = add_vignette(img_np, strength=gen_cfg['vignette_strength'])
    if gen_cfg.get('realistic_vignette', False):
        img_np = add_realistic_illumination(
            img_np,
            cos4_strength=gen_cfg.get('vignette_cos4_strength', 0.0),
            shading_strength=gen_cfg.get('vignette_shading_strength', 0.2))
    if gen_cfg.get('local_brightness', False):
        img_np = add_local_brightness(img_np, strength=gen_cfg.get('local_brightness_strength', 0.04))
    # Legacy global colour effects. Keep OFF with substrate_normalize: normalization
    # cancels them and (colour_cast) used to trigger the noise amplification.
    if gen_cfg.get('colour_cast', False):
        img_np = add_colour_cast(img_np, max_shift=gen_cfg.get('colour_cast_shift', 4))
    if gen_cfg.get('brightness_variation', False):
        img_np = add_brightness_variation(img_np, factor_range=gen_cfg.get('brightness_range', (0.7, 1.3)))
    if gen_cfg.get('colour_jitter', False):
        img_np = add_colour_balance_jitter(img_np, std=gen_cfg.get('jitter_std', 0.03))
    if gen_cfg.get('desaturate', False):
        img_np = desaturate(img_np, factor=gen_cfg.get('desaturation_factor', 0.5))

    # ================= 3. OPTICS (blur) =================
    if gen_cfg.get('blur_sigma', 0) > 0:
        img_np = apply_microscope_blur(img_np, sigma_range=(gen_cfg['blur_sigma'] * 0.8,
                                                            gen_cfg['blur_sigma'] * 1.2))
    if gen_cfg.get('tilt_blur', False):
        img_np = add_tilt_blur(img_np, max_sigma=gen_cfg.get('tilt_blur_max', 1.8),
                               min_sigma=gen_cfg.get('tilt_blur_min', 0.5))

    # ================= 4. SENSOR (noise, uint8) =================
    corr = gen_cfg.get('noise_channel_corr', 0.0)          # 0 = independent channels (old)
    if gen_cfg.get('shot_noise', False):
        img_np = add_shot_noise(img_np, channel_corr=corr, photons_per_pixel=_sample_photons(
            gen_cfg.get('photons_per_pixel', 500)))
    if gen_cfg.get('sensor_noise', False):
        img_np = add_sensor_noise(img_np, std=gen_cfg.get('sensor_noise_std', 1.2), channel_corr=corr)
    if gen_cfg.get('noise_std', 0) > 0:
        img_np = add_gaussian_noise(img_np, std_range=(gen_cfg['noise_std'] * 0.5,
                                                       gen_cfg['noise_std'] * 1.5))

    return img_np.astype(np.uint8), mask_np, count >= 2


def _patch_ok(img_np, mask_np, target_sub, gen_cfg):
    """Reject patches the network should never see: substrate far from target
    after normalization (estimator locked onto a flake) or many clipped pixels."""
    sub = mask_np == 0
    if sub.sum() >= 200:
        dev = np.abs(np.median(img_np[sub], axis=0) - target_sub).max()
        if dev > gen_cfg.get('max_sub_deviation', 6):
            return False, 'sub_dev'
    clipped = ((img_np == 0) | (img_np == 255)).any(-1).mean()
    if clipped > gen_cfg.get('max_clipped_fraction', 0.005):
        return False, 'clipped'
    return True, ''


def generate_patch(patch_size, layer_to_RGB, config, norm=None):
    """norm: target substrate RGB (np.array) to normalize to, or None.
    (For backward compatibility a (target_sub, M) tuple is also accepted; M is ignored.)
    Returns img, mask, overlap map (bool), info-dict."""
    gen_cfg = config.get('generator', {})
    if isinstance(norm, tuple):
        norm = norm[0]
    max_tries = gen_cfg.get('max_patch_retries', 5)
    info = {'rejected': {}}
    for attempt in range(max_tries):
        img_np, mask_np, ov_np = _render_patch(patch_size, layer_to_RGB, config)
        if norm is None:
            return img_np, mask_np, ov_np, info
        img_np, _ = normalize_to_substrate(img_np, norm, method=gen_cfg.get('substrate_estimate', 'mode'),
                                           verbose=False)
        ok, why = _patch_ok(img_np, mask_np, norm, gen_cfg)
        if ok:
            return img_np, mask_np, ov_np, info
        info['rejected'][why] = info['rejected'].get(why, 0) + 1
    info['kept_after_failures'] = True       # last attempt kept anyway (counted in the summary)
    return img_np, mask_np, ov_np, info


def _write_metadata(output_dir, config, config_path, target_sub, stats):
    meta = {
        'created': datetime.datetime.now().isoformat(timespec='seconds'),
        'config_path': config_path,
        'normalization': {
            'enabled': target_sub is not None,
            'space': 'linear_srgb_diagonal',
            'estimator': config['generator'].get('substrate_estimate', 'mode'),
            'target_sub': None if target_sub is None else [float(v) for v in target_sub],
        },
        'optics': {
            'd_sio2_nm': config['substrate']['d_sio2_nm'],
            'd_sio2_variation_nm': config['substrate'].get('d_sio2_variation_nm', 0.0),
            'temperature_K': config['illuminant']['temperature_K'],
            'temperature_variation_K': config['illuminant'].get('temperature_variation_K', 0.0),
            'n_optics_variants': config['generator'].get('n_optics_variants', 1),
            'calibration_matrix': config['camera'].get('calibration_matrix'),
            'output_encoding': config['camera'].get('output_encoding', 'srgb'),
            'flare_k': config['camera'].get('flare_k', 1.0),
            'layer_contrast_correction': config['flake'].get('layer_contrast_correction'),
            'material_config': config['flake'].get('material_config'),
        },
        'patch_size': config['generator']['patch_size'],
        'overlap_fraction': overlap_probability(config['generator']),
        'overlap_pairs_per_patch': config['generator'].get('overlap_pairs_per_patch', [0, 0]),
        'overlap_isolate_rest': config['generator'].get('overlap_isolate_rest', False),
        'size_range': config['generator'].get('size_range'),
        'size_sampling': config['generator'].get('size_sampling', 'uniform'),
        'layer_distribution': config['generator'].get('layer_distribution'),
        'overlap_layer_distribution': config['generator'].get('overlap_layer_distribution'),
        'bulk_sampling': {
            'bulk_layer_range': config['generator'].get('bulk_layer_range', [4, 18]),
            'bulk_thin_range': config['generator'].get('bulk_thin_range'),
            'bulk_thin_fraction': config['generator'].get('bulk_thin_fraction'),
        },
        'stats': stats,
    }
    with open(os.path.join(output_dir, 'dataset_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    try:
        import yaml
        with open(os.path.join(output_dir, 'config_used.yaml'), 'w') as f:
            yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    except Exception as e:
        print(f"[generate_dataset] could not write config_used.yaml: {e}")


_PALETTE = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]
_PALETTE += [0, 0, 0] * (256 - len(_PALETTE) // 3)
_WORKER_VARIANTS = None          # optics variants built once per worker process


def _write_patches(config, output_dir, indices, target_sub, variants):
    """Generate and save the patches with the given indices. Returns stats."""
    patch_size = config['generator']['patch_size']
    st = {'rejected': {}, 'forced': 0, 'ov_px': 0, 'flake_px': 0}
    for i in indices:
        layer_to_RGB = variants[np.random.randint(len(variants))]
        img_np, mask_np, ov_np, info = generate_patch(patch_size, layer_to_RGB, config, norm=target_sub)
        st['ov_px'] += int(ov_np.sum()); st['flake_px'] += int((mask_np > 0).sum())
        for k, v in info['rejected'].items():
            st['rejected'][k] = st['rejected'].get(k, 0) + v
        st['forced'] += int(info.get('kept_after_failures', False))
        Image.fromarray(img_np).save(f"{output_dir}/images/{i:05d}.png")
        mask_img = Image.fromarray(mask_np.astype(np.uint8), mode='P')
        mask_img.putpalette(_PALETTE)
        mask_img.save(f"{output_dir}/masks/{i:05d}.png")
        Image.fromarray((ov_np * 255).astype(np.uint8)).save(f"{output_dir}/masks_overlap/{i:05d}.png")
    return st


def _worker_init(config):
    """Pool initializer: each worker builds its own optics variants (the colour
    functions are closures and cannot be sent between processes)."""
    global _WORKER_VARIANTS
    np.random.seed((os.getpid() * 7919 + int(datetime.datetime.now().timestamp() * 1e6)) % 2**32)
    from physics.factory import build_optics_variants
    _WORKER_VARIANTS = build_optics_variants(config, n_variants=config['generator'].get('n_optics_variants', 12))


def _worker_chunk(args):
    config, output_dir, indices, target_sub, seed = args
    np.random.seed(seed)
    return _write_patches(config, output_dir, indices, target_sub, _WORKER_VARIANTS)


def generate_dataset(layer_to_RGB_variants, config, output_dir, n_patches=1000, config_path=None,
                     workers=None):
    """
    layer_to_RGB_variants : callable or list of callables (one picked per patch).
    config_path           : path of the YAML used (stored in dataset_meta.json).
    workers               : processes for generation (default generator.workers, 1 = serial).
                            With > 1 every worker builds its own optics variants, so
                            layer_to_RGB_variants is only used in serial mode.
    """
    from tqdm import tqdm

    os.makedirs(f"{output_dir}/images", exist_ok=True)
    os.makedirs(f"{output_dir}/masks", exist_ok=True)
    os.makedirs(f"{output_dir}/masks_overlap", exist_ok=True)

    print(f"[generate_dataset] overlap fraction = {overlap_probability(config['generator']):.2f}")

    variants = [layer_to_RGB_variants] if callable(layer_to_RGB_variants) else list(layer_to_RGB_variants or [])
    workers = int(workers if workers is not None else config['generator'].get('workers', 1) or 1)
    workers = max(1, min(workers, os.cpu_count() or 1, n_patches))
    if workers == 1 and not variants:
        raise ValueError("layer_to_RGB_variants is empty.")

    # Nominal target (no d / T perturbation) = the one inference uses
    target_sub = None
    if config['generator'].get('substrate_normalize', False):
        from physics.factory import create_pipeline
        target_sub = np.array(create_pipeline(config)[0](0), dtype=np.float32)
        print(f"[generate_dataset] substrate_normalize -> target {np.round(target_sub, 1)} (linear-sRGB gains)")

    if workers == 1:
        parts = [_write_patches(config, output_dir, tqdm(range(n_patches), desc="Generating patches"),
                                target_sub, variants)]
    else:
        import multiprocessing as mp
        n_chunks = min(n_patches, workers * 8)
        chunks = [list(c) for c in np.array_split(np.arange(n_patches), n_chunks) if len(c)]
        seeds = np.random.randint(0, 2**31 - 1, len(chunks))
        tasks = [(config, output_dir, c, target_sub, int(sd)) for c, sd in zip(chunks, seeds)]
        print(f"[generate_dataset] {workers} worker processes, {len(chunks)} chunks")
        with mp.get_context('spawn').Pool(workers, initializer=_worker_init, initargs=(config,)) as pool:
            parts = list(tqdm(pool.imap_unordered(_worker_chunk, tasks), total=len(tasks),
                              desc="Generating patches (chunks)"))

    rejected, forced, ov_px, flake_px = {}, 0, 0, 0
    for st in parts:
        for k, v in st['rejected'].items():
            rejected[k] = rejected.get(k, 0) + v
        forced += st['forced']; ov_px += st['ov_px']; flake_px += st['flake_px']

    stats = {'n_patches': n_patches, 'regenerated': rejected, 'kept_after_max_retries': forced,
             'overlap_pixel_fraction_of_flake_pixels': ov_px / max(flake_px, 1)}
    print(f"  overlap pixels: {100 * ov_px / max(flake_px, 1):.1f}% of flake pixels")
    print(f"Dataset of {n_patches} patches saved to {output_dir}")
    print(f"  regenerated patches: {rejected}  |  kept after max retries: {forced}")
    _write_metadata(output_dir, config, config_path, target_sub, stats)
