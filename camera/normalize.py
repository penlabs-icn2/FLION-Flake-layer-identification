# camera/normalize.py
"""Substrate colour normalization shared by synthetic generation, inference and
calibration, so synthetic and real images go through exactly the same
transformation before reaching the network.

Diagonal (von Kries) gains in LINEAR sRGB: well conditioned, noise is amplified
at most by max(gain). (A correction in raw camera space, M . diag(g) . inv(M),
amplifies noise 8-20x for an ill-conditioned calibration matrix M.)"""

import numpy as np
from scipy.ndimage import uniform_filter


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin):
    lin = np.clip(lin, 0.0, None)
    out = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)   # round, not truncate


def estimate_substrate(img, method='mode', bin_size=4, smooth=5, n_peaks=3, border=8):
    """Substrate RGB.
    'mode'  : histogram of a lightly smoothed image (noise-robust). Among the
              n_peaks most populated, well separated histogram peaks, pick the one
              whose pixels cover most of the image border (the substrate surrounds
              flakes; a big uniform bulk flake rarely owns the border). Returns the
              median of the ORIGINAL pixels belonging to that peak.
    'median': median of the whole image."""
    if method == 'median':
        return np.median(img.reshape(-1, 3), axis=0)

    sm = uniform_filter(img.astype(np.float32), size=(smooth, smooth, 1)) if smooth > 1 else img.astype(np.float32)
    pix = sm.reshape(-1, 3)
    n_bins = 256 // bin_size
    bins = np.minimum(pix // bin_size, n_bins - 1).astype(np.int64)
    hist = np.zeros((n_bins,) * 3, dtype=np.float32)
    np.add.at(hist, (bins[:, 0], bins[:, 1], bins[:, 2]), 1)
    hist = uniform_filter(hist, size=3, mode='constant')

    h, w = img.shape[:2]
    ring = np.zeros((h, w), bool)
    ring[:border], ring[-border:], ring[:, :border], ring[:, -border:] = True, True, True, True
    ring = ring.ravel()

    candidates, work = [], hist.copy()
    for _ in range(n_peaks):
        if work.max() <= 0:
            break
        peak = np.array(np.unravel_index(work.argmax(), work.shape))
        near = np.all(np.abs(bins - peak) <= 1, axis=1)
        if near.sum() == 0:
            break
        candidates.append((ring[near].mean() * near.sum(), near))   # border coverage x size
        lo, hi = np.maximum(peak - 3, 0), peak + 4                    # suppress this peak
        work[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = 0
    best = max(candidates, key=lambda c: c[0])[1]
    return np.median(img.reshape(-1, 3)[best], axis=0)


def substrate_gains(current_sub, target_sub):
    return srgb_to_linear(target_sub) / np.clip(srgb_to_linear(current_sub), 1e-6, None)


def correct_substrate_color(image, current_sub, target_sub):
    g = substrate_gains(current_sub, target_sub)
    return linear_to_srgb(srgb_to_linear(image.astype(np.float32)) * g[None, None, :])


def normalize_to_substrate(img, target_sub, calibration_matrix=None, method='mode',
                           current_sub=None, max_gain=1.6, verbose=True):
    """Returns (normalized_image, estimated_substrate).
    calibration_matrix is accepted for backward compatibility and ignored (the
    correction does not go through inv(M)). Use substrate_gains() if you need
    the gains. Warns when the correction is large (gain outside [1/max_gain, max_gain])."""
    if current_sub is None:
        current_sub = estimate_substrate(img, method=method)
    g = substrate_gains(current_sub, target_sub)
    if verbose and (np.any(g > max_gain) or np.any(g < 1.0 / max_gain)):
        print(f"  [normalize] large substrate gains {np.round(g, 2)} "
              f"(sub {np.round(current_sub, 1)} -> target {np.round(target_sub, 1)})")
    return correct_substrate_color(img, current_sub, target_sub), current_sub
