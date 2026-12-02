#!/usr/bin/env python3
"""Build a validation set from REAL microscope images with ground truth, in the
same format as the synthetic datasets, so training can report real-image IoU
every epoch (logged as "real/..." in W&B) and keep its own best_real checkpoint
(never used to pick the main 'best' checkpoint).

Each image is substrate-normalized EXACTLY like scripts/inference.py does
(camera/normalize.py, target = substrate colour of the config's nominal LUT),
then cut into patch_size x patch_size tiles (overlapping tiles that stay inside
the image; images smaller than a tile are padded with substrate colour / label 0).

Ground truth: colour masks with the inference palette (black, red, green, blue,
yellow = 0, 1L, 2L, 3L, bulk), named NNNN_mask.png or NNNN.png.

Tile masks use IGNORE (255) for pixels that must not be scored, so the
per-epoch score matches tools/confusion_matrix.py on the full images:
  * pixels within ignore_boundary px of a GT class boundary (same max/min
    filter as confusion_matrix.py --ignore-boundary);
  * pixels already inside an earlier (overlapping) tile -> every image pixel
    is counted exactly once;
  * padding of images smaller than a tile.

Standalone:
  python tools/make_real_val.py --images <dir> --gt <dir> --out <dir> [--config config/default.yaml]
run_pipeline.py calls build_real_val() automatically when experiment.real_val is set.
"""
import os
import sys
import json
import glob
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera.normalize import normalize_to_substrate

MASK_COLOURS = np.array([(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)], dtype=np.int32)
PALETTE = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0] + [0, 0, 0] * 251
PALETTE[255 * 3:256 * 3] = [128, 128, 128]          # IGNORE shows grey
IGNORE = 255
IMG_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def colour_mask_to_ids(mask_rgb):
    d = ((mask_rgb[..., None, :].astype(np.int32) - MASK_COLOURS[None, None]) ** 2).sum(-1)
    return d.argmin(-1).astype(np.uint8)


def find_gt(gt_dir, name):
    for cand in (f"{name}_mask.png", f"{name}.png"):
        p = os.path.join(gt_dir, cand)
        if os.path.exists(p):
            return p
    return None


def window_starts(size, patch):
    if size <= patch:
        return [0]
    starts = list(range(0, size - patch + 1, patch // 2))
    if starts[-1] + patch < size:
        starts.append(size - patch)
    return starts


def boundary_keep(gt, ignore_boundary):
    """True where a pixel is scored (identical to tools/confusion_matrix.py)."""
    if ignore_boundary <= 0:
        return np.ones(gt.shape, bool)
    from scipy.ndimage import maximum_filter, minimum_filter
    k = 2 * ignore_boundary + 1
    return maximum_filter(gt, size=k) == minimum_filter(gt, size=k)


def build_real_val(images_dir, gt_dir, out_dir, target_sub, patch_size=384, ids=None,
                   estimator='mode', ignore_boundary=2):
    """Returns the number of tiles written. target_sub: RGB the generator/inference use.
    ids: only these image ids (None = all with GT; an EMPTY list = none)."""
    target_sub = np.asarray(target_sub, dtype=np.float32)
    os.makedirs(os.path.join(out_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'masks'), exist_ok=True)
    paths = sorted(p for p in glob.glob(os.path.join(images_dir, '*')) if p.lower().endswith(IMG_EXT))
    n_tiles, used, skipped = 0, [], []
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        if ids is not None and name not in ids:
            continue
        gt_path = find_gt(gt_dir, name)
        if gt_path is None:
            skipped.append((name, 'no GT'))
            continue
        raw = np.array(Image.open(p).convert('RGB'))
        gt = colour_mask_to_ids(np.array(Image.open(gt_path).convert('RGB')))
        if gt.shape != raw.shape[:2]:
            skipped.append((name, f'GT {gt.shape} != image {raw.shape[:2]}'))
            continue
        img, sub = normalize_to_substrate(raw, target_sub, method=estimator, verbose=False)
        h, w = gt.shape
        scored = np.where(boundary_keep(gt, ignore_boundary), gt, IGNORE).astype(np.uint8)
        counted = np.zeros(gt.shape, bool)               # pixel already in an earlier tile
        for y in window_starts(h, patch_size):
            for x in window_starts(w, patch_size):
                ti = np.empty((patch_size, patch_size, 3), np.uint8)
                ti[...] = np.round(target_sub).astype(np.uint8)
                tm = np.full((patch_size, patch_size), IGNORE, np.uint8)     # padding: not scored
                crop_i = img[y:y + patch_size, x:x + patch_size]
                crop_m = np.where(counted[y:y + patch_size, x:x + patch_size], IGNORE,
                                  scored[y:y + patch_size, x:x + patch_size])
                counted[y:y + patch_size, x:x + patch_size] = True
                ti[:crop_i.shape[0], :crop_i.shape[1]] = crop_i
                tm[:crop_m.shape[0], :crop_m.shape[1]] = crop_m
                tile = f"{name}_{y:04d}_{x:04d}.png"
                Image.fromarray(ti).save(os.path.join(out_dir, 'images', tile))
                m = Image.fromarray(tm, mode='P')
                m.putpalette(PALETTE)
                m.save(os.path.join(out_dir, 'masks', tile))
                n_tiles += 1
        used.append({'image': name, 'substrate_estimate': [float(v) for v in sub],
                     'class_pixels': np.bincount(gt.ravel(), minlength=5).tolist()})
    with open(os.path.join(out_dir, 'dataset_meta.json'), 'w') as f:
        json.dump({'kind': 'real_validation', 'images_dir': images_dir, 'gt_dir': gt_dir,
                   'normalization': {'enabled': True, 'space': 'linear_srgb_diagonal',
                                     'estimator': estimator,
                                     'target_sub': [float(v) for v in target_sub]},
                   'patch_size': patch_size, 'n_tiles': n_tiles, 'images': used,
                   'ignore_label': IGNORE, 'ignore_boundary_px': ignore_boundary,
                   'skipped': skipped}, f, indent=2)
    print(f"[real_val] {len(used)} images -> {n_tiles} tiles in {out_dir} "
          f"(label {IGNORE} = not scored: {ignore_boundary} px GT boundary, tile overlap, padding)"
          + (f" | skipped: {skipped}" if skipped else ""))
    return n_tiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default='config/default.yaml')
    ap.add_argument('--ids', nargs='*', default=None, help='only these image ids (default: all with GT)')
    ap.add_argument('--ignore-boundary', type=int, default=2, help='px around GT boundaries not scored')
    args = ap.parse_args()
    from physics.factory import load_config, create_pipeline
    config = load_config(args.config)
    target = np.array(create_pipeline(config)[0](0), dtype=np.float32)
    patch = config['generator']['patch_size']
    print(f"target substrate {np.round(target, 1)}, patch {patch}")
    build_real_val(args.images, args.gt, args.out, target, patch, args.ids,
                   config['generator'].get('substrate_estimate', 'mode'), args.ignore_boundary)


if __name__ == '__main__':
    main()
