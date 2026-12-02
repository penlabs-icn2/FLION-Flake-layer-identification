"""Measure per-layer optical contrast and pixel noise from image/mask pairs.

Run it on the synthetic set AND on a handful of annotated real images, then compare.
Contrast per channel: C = (I_substrate - I_flake) / I_substrate, measured per image,
using the flake interior only (edges eroded away) so blur/edge effects don't bias it.

Usage:
  python tools/measure_contrast.py --img DIR --mask DIR --out synth_contrast.csv
"""
import os, argparse, csv
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter

p = argparse.ArgumentParser()
p.add_argument('--img', required=True)
p.add_argument('--mask', required=True)
p.add_argument('--out', default='contrast.csv')
p.add_argument('--erode', type=int, default=2, help='pixels removed from region edges')
p.add_argument('--min-px', type=int, default=30)
a = p.parse_args()

rows = []
files = sorted(f for f in os.listdir(a.img) if f.lower().endswith('.png'))
for f in files:
    img = np.array(Image.open(os.path.join(a.img, f)).convert('RGB')).astype(np.float32)
    mask_img = Image.open(os.path.join(a.mask, f))
    if mask_img.mode == 'P':
        mask = np.array(mask_img)          # palette indices 0..4
    elif mask_img.mode == 'L':
        mask = np.array(mask_img)          # grayscale values 0..4
    elif mask_img.mode == 'RGB':
        rgb = np.array(mask_img)
        # Build the lookup from the palette your generator uses:
        palette = {
            (0,   0,   0):   0,   # substrate
            (255, 0,   0):   1,   # 1L
            (0,   255, 0):   2,   # 2L
            (0,   0,   255): 3,   # 3L
            (255, 255, 0):   4,   # bulk
        }
        mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for color, cls in palette.items():
            sel = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
            mask[sel] = cls
    else:
        raise ValueError(f"Unsupported mask mode: {mask_img.mode}")
    sub = binary_erosion(mask == 0, iterations=a.erode)
    if sub.sum() < a.min_px:
        continue
    sub_rgb = np.median(img[sub], axis=0)
    # pixel noise: residual after removing low-frequency structure, on substrate only
    resid = img - gaussian_filter(img, sigma=(3, 3, 0))
    noise = resid[sub].std(axis=0)
    for c in range(1, 5):
        reg = binary_erosion(mask == c, iterations=a.erode)
        if reg.sum() < a.min_px:
            continue
        fl = np.median(img[reg], axis=0)
        C = (sub_rgb - fl) / np.clip(sub_rgb, 1, None)
        rows.append([f, c, *sub_rgb, *C, *noise])

hdr = ['file', 'cls', 'subR', 'subG', 'subB', 'CR', 'CG', 'CB', 'noiseR', 'noiseG', 'noiseB']
with open(a.out, 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(rows)

R = np.array([r[1:] for r in rows], dtype=np.float32)
print(f"{len(files)} images, {len(rows)} flake regions measured -> {a.out}\n")
print("Substrate RGB median:", np.median(R[:, 1:4], axis=0).round(1),
      "| pixel noise std (R,G,B):", np.median(R[:, 7:10], axis=0).round(2))
print("\ncls   contrast R            contrast G            contrast B        (median [p10, p90])")
for c in range(1, 5):
    sel = R[R[:, 0] == c]
    if len(sel) == 0:
        continue
    s = []
    for k in (4, 5, 6):
        v = sel[:, k]
        s.append(f"{np.median(v):+.3f} [{np.percentile(v,10):+.3f},{np.percentile(v,90):+.3f}]")
    print(f" {c}  (n={len(sel):4d})  " + "  ".join(s))