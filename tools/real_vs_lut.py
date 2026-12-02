#!/usr/bin/env python3
"""Calibration check: which SYNTHETIC layer count does each real, Raman-labelled
region actually look like?

For every connected GT region (eroded, >= min-px) of every image:
  * normalize the real image exactly like inference (camera/normalize.py);
  * take the region's median colour and the image's median substrate colour;
  * contrast = linear(region) / linear(substrate), per channel (log);
  * compare with the contrast of the config's colour LUT for L = 1 .. 20 layers
    and report the nearest layer and a fractional estimate (projection onto the
    segment between consecutive layers), e.g. "GT 1L looks like synthetic 1.4L";
  * margin = distance to the nearest WRONG class - distance to the correct class
    (> 0: colour alone identifies the class; < 0: ambiguous with this calibration).

If real 1L/2L/3L regions sit systematically between synthetic layers, the
network is working on the class boundary and small model changes flip whole
flakes. Fix the calibration (d_SiO2, T, M,
graphene n,k for 2-9L) before tuning the training.

Usage (repo root):
  python tools/real_vs_lut.py --images <real images> --gt <GT masks> [--config config/default.yaml] [--csv out.csv]
"""
import os
import sys
import csv
import glob
import argparse
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera.normalize import normalize_to_substrate, srgb_to_linear
from tools.make_real_val import colour_mask_to_ids, find_gt, IMG_EXT

NAMES = {1: '1L', 2: '2L', 3: '3L', 4: 'bulk'}
MAX_L = 20


def log_contrast(rgb, sub_rgb):
    return np.log(np.clip(srgb_to_linear(rgb), 1e-6, None) / np.clip(srgb_to_linear(sub_rgb), 1e-6, None))


def fractional_layer(v, lut_lc):
    """Nearest point on the polyline L=1..MAX_L (in log-contrast space)."""
    best = (np.inf, None)
    for L in range(1, MAX_L):
        a, b = lut_lc[L], lut_lc[L + 1]
        ab = b - a
        t = float(np.clip(np.dot(v - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1))
        d = float(np.linalg.norm(v - (a + t * ab)))
        if d < best[0]:
            best = (d, L + t)
    return best[1], best[0]


def class_of_layer(L):
    return int(L) if L < 4 else 4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--config', default='config/default.yaml')
    ap.add_argument('--erode', type=int, default=3)
    ap.add_argument('--min-px', type=int, default=30)
    ap.add_argument('--csv', default=None, help='write one row per region')
    args = ap.parse_args()

    from physics.factory import load_config, create_pipeline
    config = load_config(args.config)
    l2rgb = create_pipeline(config)[0]
    lut = {L: np.array(l2rgb(L), dtype=np.float64) for L in range(0, MAX_L + 1)}
    target = lut[0].astype(np.float32)
    lut_lc = {L: log_contrast(lut[L], lut[0]) for L in range(1, MAX_L + 1)}
    print(f"Config {args.config} | target substrate {np.round(target, 1)}")
    print("LUT (normalized sRGB):  " + "  ".join(f"{L}L {tuple(int(v) for v in lut[L])}" for L in range(0, 8)))

    rows = []
    paths = sorted(p for p in glob.glob(os.path.join(args.images, '*')) if p.lower().endswith(IMG_EXT))
    for p in paths:
        name = os.path.splitext(os.path.basename(p))[0]
        gt_path = find_gt(args.gt, name)
        if gt_path is None:
            continue
        raw = np.array(Image.open(p).convert('RGB'))
        gt = colour_mask_to_ids(np.array(Image.open(gt_path).convert('RGB')))
        if gt.shape != raw.shape[:2]:
            print(f"  !! {name}: GT/image size mismatch, skipped")
            continue
        img, _ = normalize_to_substrate(raw, target, verbose=False)
        sub_m = binary_erosion(gt == 0, iterations=args.erode)
        if sub_m.sum() < 100:
            print(f"  !! {name}: not enough substrate, skipped")
            continue
        sub_rgb = np.median(img[sub_m], axis=0)
        for c in (1, 2, 3, 4):
            lab, n = label(gt == c)
            for k in range(1, n + 1):
                reg = binary_erosion(lab == k, iterations=args.erode)
                if reg.sum() < args.min_px:
                    continue
                rgb = np.median(img[reg], axis=0)
                v = log_contrast(rgb, sub_rgb)
                Lf, dist = fractional_layer(v, lut_lc)
                d = {L: float(np.linalg.norm(v - lut_lc[L])) for L in range(1, MAX_L + 1)}
                correct = [L for L in d if class_of_layer(L) == c]
                wrong = [L for L in d if class_of_layer(L) != c]
                margin = min(d[L] for L in wrong) - min(d[L] for L in correct)
                nearest = min(d, key=d.get)
                rows.append({'image': name, 'gt_class': NAMES[c], 'area_px': int((lab == k).sum()),
                             'rgb_norm': [int(round(x)) for x in rgb], 'nearest_layer': nearest,
                             'fractional_layer': round(Lf, 2), 'dist_to_curve': round(dist, 4),
                             'margin': round(margin, 4),
                             'correct': class_of_layer(nearest) == c})

    if not rows:
        sys.exit("No regions found (check --images / --gt and file names).")
    print(f"\n{'image':>8} {'GT':>5} {'area':>7} {'looks like':>11} {'nearest':>8} {'margin':>8}  RGB (normalized)")
    for r in rows:
        flag = '' if r['correct'] else '   <-- WRONG CLASS'
        print(f"{r['image']:>8} {r['gt_class']:>5} {r['area_px']:>7} {r['fractional_layer']:>9.2f}L "
              f"{r['nearest_layer']:>7}L {r['margin']:>8.3f}  {r['rgb_norm']}{flag}")

    print("\nSummary per GT class (area-weighted):")
    for c in (1, 2, 3, 4):
        rs = [r for r in rows if r['gt_class'] == NAMES[c]]
        if not rs:
            continue
        w = np.array([r['area_px'] for r in rs], float)
        Lf = np.array([r['fractional_layer'] for r in rs])
        ok = np.array([r['correct'] for r in rs])
        mg = np.array([r['margin'] for r in rs])
        print(f"  {NAMES[c]:>4}: {len(rs):3d} regions | looks like {np.average(Lf, weights=w):5.2f}L "
              f"(min {Lf.min():.2f}, max {Lf.max():.2f}) | nearest class correct {100 * np.average(ok, weights=w):5.1f}% "
              f"| margin median {np.median(mg):+.3f}")
    print("\nReading it: GT 1L that 'looks like 1.4-1.6L' means real 1L contrast is well above the synthetic 1L "
          "one; the network sees it half-way to 2L. A systematic offset that grows with L points to d_SiO2 / "
          "graphene n,k for multilayers; one that is similar for all L points to M / illuminant.")

    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"Rows written to {args.csv}")


if __name__ == '__main__':
    main()
