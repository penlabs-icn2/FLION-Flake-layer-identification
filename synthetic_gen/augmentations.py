# synthetic_gen/augmentations.py
"""Augmentations for realistic microscope images (no opencv)."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, distance_transform_edt, zoom
from scipy.interpolate import splprep, splev


def _flake_mask(mask_label, layer):
    """Per-flake boolean mask. generator.py passes each flake's own polygon mask
    (bool array), so effects are applied to exactly that flake. An integer label
    map is also accepted (mask_label == layer); note that it does not match bulk
    flakes rendered with N > 4 layers and selects every flake of the same class."""
    mask_label = np.asarray(mask_label)
    if mask_label.dtype == bool:
        return mask_label
    return mask_label == layer

# ----------------------------------------------------------------------
# Basic image effects
# ----------------------------------------------------------------------
def add_vignette(image, strength=0.3):
    """Darken corners."""
    h, w = image.shape[:2]
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)
    mask = 1 - strength * (xx**2 + yy**2)
    mask = np.clip(mask, 0.5, 1.0)
    return (image.astype(float) * mask[..., None]).astype(np.uint8)

def apply_microscope_blur(image, sigma_range=(0.5, 1.5)):
    """Uniform Gaussian blur (PSF)."""
    sigma = np.random.uniform(*sigma_range)
    return gaussian_filter(image, sigma=(sigma, sigma, 0)).astype(np.uint8)

def add_gaussian_noise(image, std_range=(2, 5)):
    """Add Gaussian pixel noise."""
    std = np.random.uniform(*std_range)
    noise = np.random.normal(0, std, image.shape).astype(int)
    return np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)

def add_dust_specks(image, max_specks=10, size_range=(1, 3)):
    """Small dark/bright dots."""
    h, w = image.shape[:2]
    img = image.copy()
    for _ in range(np.random.randint(0, max_specks + 1)):
        cx, cy = np.random.randint(0, w), np.random.randint(0, h)
        radius = np.random.randint(*size_range)
        intensity = np.random.randint(0, 150) if np.random.rand() < 0.5 else np.random.randint(180, 255)
        color = np.array([intensity, intensity, intensity], dtype=img.dtype)
        y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
        mask = x**2 + y**2 <= radius**2
        y0 = max(cy - radius, 0)
        y1 = min(cy + radius + 1, h)
        x0 = max(cx - radius, 0)
        x1 = min(cx + radius + 1, w)
        if y1 <= y0 or x1 <= x0:
            continue
        region = img[y0:y1, x0:x1]
        mask_region = mask[y0 - (cy - radius):y1 - (cy - radius),
                           x0 - (cx - radius):x1 - (cx - radius)]
        region[mask_region] = color
    return img

def add_pmma_residue(image, max_blobs=2, alpha_range=(0.1, 0.3)):
    """Semi‑transparent irregular blobs (polymer)."""
    h, w = image.shape[:2]
    img = image.astype(float)
    for _ in range(np.random.randint(0, max_blobs + 1)):
        n_pts = np.random.randint(4, 8)
        angles = np.linspace(0, 2 * np.pi, n_pts) + np.random.normal(0, 0.3, n_pts)
        radii = np.random.uniform(10, 30, n_pts)
        cx, cy = np.random.randint(30, w - 30), np.random.randint(30, h - 30)
        pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for r, a in zip(radii, angles)]
        mask = Image.new('L', (w, h), 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon(pts, fill=255)
        mask_np = gaussian_filter(np.array(mask).astype(float), sigma=5)
        mask_np /= mask_np.max() or 1.0
        alpha = np.random.uniform(*alpha_range)
        residue_color = np.random.randint(180, 230)
        for c in range(3):
            img[:, :, c] = (img[:, :, c] * (1 - alpha * mask_np)
                            + residue_color * alpha * mask_np)
    return np.clip(img, 0, 255).astype(np.uint8)

# ----------------------------------------------------------------------
# Physically motivated image effects
# ----------------------------------------------------------------------
def _channel_noise(shape, channel_corr=0.0):
    """Unit-variance Gaussian noise whose R, G, B values are correlated with
    coefficient channel_corr. Real camera noise (after demosaicing) is mostly
    luminance noise: measured channel correlation ~0.8 on the microscope images,
    vs 0.0 for independent per-channel noise."""
    z = np.random.standard_normal(shape)
    if channel_corr > 0:
        common = np.random.standard_normal(shape[:2] + (1,))
        z = np.sqrt(channel_corr) * common + np.sqrt(1.0 - channel_corr) * z
    return z


def add_shot_noise(image, photons_per_pixel=500, channel_corr=0.0):
    """Shot noise (dominant in cameras): std = sqrt(signal * photons) / photons.
    channel_corr = 0 -> exact Poisson, independent channels (old behaviour);
    channel_corr > 0 -> Gaussian approximation with correlated channels."""
    if channel_corr <= 0:
        scaled = image.astype(float) / 255.0 * photons_per_pixel
        noisy = np.random.poisson(scaled).astype(float)
        return np.clip(noisy / photons_per_pixel * 255.0, 0, 255).astype(np.uint8)
    img = image.astype(np.float32)
    sigma = 255.0 * np.sqrt(np.clip(img, 0, None) / 255.0 / photons_per_pixel)
    out = img + sigma * _channel_noise(img.shape, channel_corr)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def add_realistic_illumination(image, cos4_strength=0.0, shading_strength=0.2):
    """
    Apply realistic illumination variation.
    
    cos4_strength : 0 = no vignette, 0.3 = moderate fall‑off
    shading_strength : strength of random low‑frequency pattern (0 = none)
    """
    h, w = image.shape[:2]
    x = np.linspace(-1, 1, w)
    y = np.linspace(-1, 1, h)
    xx, yy = np.meshgrid(x, y)

    # Cos⁴ optical vignette (optional)
    r = np.sqrt(xx**2 + yy**2)
    vignette = 1.0 - cos4_strength * (1.0 - np.cos(r * np.pi / 2.5) ** 4)
    vignette = np.clip(vignette, 0.3, 1.0)   # prevent total black corners

    # Random low‑frequency pattern
    if shading_strength > 0:
        rand_low = np.random.normal(0, 0.15, size=(8, 8))
        rand_low = gaussian_filter(rand_low, sigma=0.8)
        rand_low = zoom(rand_low, (h / 8.0, w / 8.0), order=1)
        rand_low = np.clip(rand_low, -0.25, 0.25)
    else:
        rand_low = np.zeros((h, w), dtype=np.float32)

    shading = vignette * (1 + rand_low * shading_strength)
    return (image.astype(float) * shading[..., None]).clip(0, 255).astype(np.uint8)

def add_tilt_blur(image, max_sigma=2.0, min_sigma=0.5):
    """Apply a uniform Gaussian blur with random sigma (simulate slight defocus)."""
    sigma = np.random.uniform(min_sigma, max_sigma)
    return gaussian_filter(image, (sigma, sigma, 0)).astype(np.uint8)

def add_thickness_gradient(image, mask_label, layer, layer_to_RGB, max_layer, strength=0.4):
    """
    Smooth colour shift inside a flake, simulating thickness variation.
    layer_to_RGB(L) returns (R,G,B).
    """
    target_layer = min(layer + 1, max_layer)
    target_color = np.array(layer_to_RGB(target_layer), dtype=float)

    h, w = image.shape[:2]
    flake_mask = _flake_mask(mask_label, layer)
    if not flake_mask.any():
        return image

    # Random gradient direction
    angle = np.random.uniform(0, 2 * np.pi)
    dx, dy = np.cos(angle), np.sin(angle)
    x, y = np.arange(w), np.arange(h)
    xx, yy = np.meshgrid(x, y)
    grad = xx * dx + yy * dy
    grad -= grad.min()
    grad /= grad.max() + 1e-8

    inner = grad * flake_mask
    inner[flake_mask] /= inner[flake_mask].max() + 1e-8
    inner[flake_mask] *= strength

    for c in range(3):
        image[flake_mask, c] = (image[flake_mask, c] * (1 - inner[flake_mask])
                                + target_color[c] * inner[flake_mask]).astype(np.uint8)
    return image

def add_crack(image, mask_label, layer, max_crack_length, min_flake_px=80):
    """
    Draw a dark, slightly curved line (crack) INSIDE the given flake.
    Control points are sampled inside the flake, the crack mask (0-1) is clipped
    to the flake, and blending is done in float and clipped once at the end.

    mask_label : bool mask of the flake (preferred) or integer label map.
    layer      : layer number (only used with an integer label map).
    """
    h, w = image.shape[:2]
    flake = _flake_mask(mask_label, layer)
    ys, xs = np.nonzero(flake)
    if len(xs) < min_flake_px:
        return image

    # Random control points inside the flake
    n_ctrl = np.random.randint(3, 6)
    idx = np.random.choice(len(xs), n_ctrl, replace=False)
    points = np.column_stack((xs[idx], ys[idx])).astype(float)
    order = np.argsort(points[:, 0] + 1e-3 * points[:, 1])      # avoid self-crossing splines
    points = points[order]

    try:
        tck, u = splprep([points[:, 0], points[:, 1]], s=0, k=min(3, n_ctrl - 1))
        u_new = np.linspace(0, 1, 100)
        smooth_pts = np.column_stack(splev(u_new, tck))
    except Exception:
        return image  # spline fitting failed (e.g., duplicate / collinear points)

    # ----- Length truncation -----
    seg_lengths = np.sqrt((np.diff(smooth_pts, axis=0) ** 2).sum(axis=1))
    cum_length = np.cumsum(seg_lengths)
    if cum_length[-1] > max_crack_length:
        smooth_pts = smooth_pts[:int(np.searchsorted(cum_length, max_crack_length)) + 1]
    if len(smooth_pts) < 2:
        return image

    # ----- Draw the crack on a temporary mask -----
    crack_img = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(crack_img)
    pts = [tuple(p) for p in smooth_pts]
    draw.line(pts, fill=255, width=2)

    crack_mask = gaussian_filter(np.asarray(crack_img, dtype=np.float32) / 255.0, sigma=0.7)
    crack_mask *= flake                                           # stay inside the flake
    alpha = (0.6 * crack_mask)[..., None]

    dark_color = np.random.uniform(30, 80)
    out = image.astype(np.float32) * (1.0 - alpha) + dark_color * alpha
    return np.clip(np.round(out), 0, 255).astype(np.uint8)

def add_edge_darkening(image, mask_label, layer, thickness=2):
    """Dark rims for thick flakes."""
    if layer < 4:
        return image
    flake_mask = _flake_mask(mask_label, layer).astype(np.uint8)
    dist = distance_transform_edt(flake_mask)
    border = (dist > 0) & (dist <= thickness)     # NOTE: thickness < 1 selects nothing
    if border.any():
        darken = 0.75
        image[border] = (image[border] * darken).astype(np.uint8)
    return image

def add_fold_reflections(image, mask_label, layer, layer_to_RGB, max_layer,
                         num_folds=2, intensity=0.4):
    """
    Draw bright/dark curved wrinkles inside a flake to simulate folds.

    Parameters
    ----------
    image : ndarray (H, W, 3) uint8
    mask_label : ndarray (H, W) int
    layer : int
    layer_to_RGB : callable  L -> (R,G,B)
    max_layer : int
    num_folds : int, max number of fold lines to attempt
    intensity : float, 0‑1, strength of the fold line (0 = invisible)
    """
    h, w = image.shape[:2]
    flake_mask = _flake_mask(mask_label, layer)
    if not flake_mask.any():
        return image

    # reference colour of the flake (for bright/dark contrast)
    base_color = np.array(layer_to_RGB(layer), dtype=np.float32)

    # Number of folds to draw (randomised)
    n_folds = np.random.randint(0, num_folds + 1)
    for _ in range(n_folds):
        # Random spline control points inside the flake
        n_pts = np.random.randint(3, 6)
        ys, xs = np.nonzero(flake_mask)
        if len(xs) < n_pts:
            continue
        idx = np.random.choice(len(xs), n_pts, replace=False)
        pts = np.column_stack((xs[idx], ys[idx])).astype(np.float32)

        try:
            tck, u = splprep([pts[:, 0], pts[:, 1]], s=0, k=2)
            u_new = np.linspace(0, 1, 100)
            x_smooth, y_smooth = splev(u_new, tck)
        except Exception:
            continue

        # Build a thick‑line mask for the fold
        fold_mask = np.zeros((h, w), dtype=np.float32)
        for i in range(len(x_smooth) - 1):
            line_img = Image.fromarray(np.zeros((h, w), dtype=np.uint8))
            draw = ImageDraw.Draw(line_img)
            draw.line([(x_smooth[i], y_smooth[i]), (x_smooth[i+1], y_smooth[i+1])],
                      fill=255, width=np.random.randint(1, 3))
            fold_mask += np.array(line_img).astype(np.float32)

        fold_mask = gaussian_filter(fold_mask, sigma=0.5)
        if fold_mask.max() > 0:
            fold_mask /= fold_mask.max()

        # Random bright (thinner) or dark (thicker) appearance
        bright = np.random.rand() < 0.5
        # Brightness multiplier relative to the base flake colour
        factor = np.random.uniform(1.3, 1.8) if bright else np.random.uniform(0.3, 0.7)
        fold_color = (base_color * factor).clip(0, 255)

        # Blend fold line into the image using alpha = intensity * fold_mask
        for c in range(3):
            image[..., c] = (
                image[..., c] * (1 - intensity * fold_mask) +
                fold_color[c] * intensity * fold_mask
            ).clip(0, 255).astype(np.uint8)

    return image

def add_thickness_mottling(image, mask_label, layer, layer_to_RGB, max_layer, noise_scale=0.05):
    """
    Add small-scale spatial noise to flake colour to simulate microscopic thickness variations.
    """
    from scipy.ndimage import zoom
    h, w = image.shape[:2]
    flake_mask = _flake_mask(mask_label, layer)
    if not flake_mask.any():
        return image

    # Generate low-resolution noise field and upsample
    noise_low = np.random.normal(0, 1, (8, 8))
    noise_field = gaussian_filter(noise_low, sigma=0.8)
    noise_field = zoom(noise_field, (h / 8.0, w / 8.0), order=1)
    # Scale noise to only affect within flake
    noise_in = noise_field * flake_mask

    # Normalize within flake and scale by noise_scale
    std_val = noise_in[flake_mask].std()
    if std_val > 1e-8:
        noise_in[flake_mask] = noise_in[flake_mask] / std_val * noise_scale
    else:
        noise_in[flake_mask] = 0.0

    # Apply as multiplicative factor to color (brightness variation)
    for c in range(3):
        image[:,:,c] = (image[:,:,c].astype(np.float32) * (1.0 + noise_in[:,:])).clip(0, 255).astype(np.uint8)
    return image

def add_specular_edges(image, mask_label, layer, thickness=2, intensity=1.3):
    """
    Brighten the immediate edge of a flake to simulate light reflection from thickness step.
    """
    h, w = image.shape[:2]
    flake_mask = _flake_mask(mask_label, layer).astype(np.uint8)
    if flake_mask.sum() == 0:
        return image

    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(flake_mask)
    edge_mask = (dist > 0) & (dist <= thickness)
    for c in range(3):
        image[edge_mask, c] = (image[edge_mask, c].astype(np.float32) * intensity).clip(0, 255).astype(np.uint8)
    return image

def desaturate(image, factor=0.7):
    """Reduce colour saturation by blending with luminance."""
    grey = image.mean(axis=2, keepdims=True)
    return (image * (1 - factor) + grey * factor).clip(0, 255).astype(np.uint8)

def add_colour_cast(image, max_shift=5):
    """
    Add a small random offset to each colour channel independently.
    Simulates slight white‑balance drift of the camera.
    """
    shift = np.random.randint(-max_shift, max_shift + 1, 3)
    return np.clip(image.astype(np.int32) + shift, 0, 255).astype(np.uint8)

def add_local_brightness(image, strength=0.05):
    """
    Multiply the image by a smooth random brightness field (1 ± strength).
    Mimics uneven Köhler illumination or small dust on optics.
    """
    h, w = image.shape[:2]
    # Generate a low‑resolution random field and upsample
    field = np.random.normal(1.0, strength, (8, 8))
    field = gaussian_filter(field, sigma=0.6)
    field = zoom(field, (h / 8, w / 8), order=1)
    return np.clip(image.astype(np.float32) * field[..., None], 0, 255).astype(np.uint8)

def add_sensor_noise(image, std=1.5, channel_corr=0.0):
    """
    Tiny Gaussian noise (std ~1‑2 grey levels) to mimic camera read‑out noise.
    Should be applied after Poisson shot noise for realism.
    """
    noise = std * _channel_noise(image.shape, channel_corr)
    return np.clip(np.round(image.astype(np.float32) + noise), 0, 255).astype(np.uint8)

def diagonal_white_balance(image, synth_sub, real_sub):
    """
    Scale each channel so that synth_sub becomes real_sub.
    Works in linear sRGB.
    """
    def srgb_to_linear(c):
        c = c / 255.0
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    def linear_to_srgb(lin):
        out = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1/2.4) - 0.055)
        return np.clip(out * 255, 0, 255).astype(np.uint8)

    synth_lin = srgb_to_linear(np.array(synth_sub, dtype=float))
    real_lin  = srgb_to_linear(np.array(real_sub, dtype=float))
    gains = real_lin / np.clip(synth_lin, 1e-6, None)

    img_lin = srgb_to_linear(image.astype(float))
    corrected = img_lin * gains[None, None, :]
    return linear_to_srgb(corrected)

def apply_linear_calibration(image, A):
    """Apply a 3×3 linear colour transform to an sRGB image."""
    def srgb_to_linear(c):
        c = c / 255.0
        return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    def linear_to_srgb(lin):
        out = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1/2.4) - 0.055)
        return np.clip(out * 255.0, 0, 255).astype(np.uint8)

    img_lin = srgb_to_linear(image.astype(np.float32))
    calibrated = np.dot(img_lin, A.T)   # apply to each pixel
    return linear_to_srgb(calibrated)

def add_brightness_variation(image, factor_range=(0.7, 1.3)):
    """
    Randomly scale the overall brightness.
    factor_range : (min, max) multiplicative factor.
    """
    factor = np.random.uniform(*factor_range)
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def add_colour_balance_jitter(image, std=0.05):
    """
    Multiply each channel by a small random factor to simulate white‑balance shifts.
    """
    factors = 1.0 + np.random.normal(0, std, 3)
    img = image.astype(np.float32)
    for c in range(3):
        img[:,:,c] = np.clip(img[:,:,c] * factors[c], 0, 255)
    return img.astype(np.uint8)


# ----------------------------------------------------------------------
# Fractal noise (used by the tape residue below)
# ----------------------------------------------------------------------
def fractal_noise(h, w, beta=1.0, rng=None):
    """
    Generate 1/f^beta (fractal) noise of shape (h, w), normalised to unit std.

    beta = 0.0  -> white noise (uncorrelated)
    beta = 1.0  -> pink noise (~typical surface roughness)
    beta = 2.0  -> brown noise (smooth, blobby)

    Returns a float32 array with zero mean and unit std.
    """
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.standard_normal((h, w)).astype(np.float32)

    F = np.fft.fft2(noise)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx**2 + fy**2)
    f[0, 0] = 1.0                                   # avoid div by zero
    F_filt = F / (f ** beta)
    F_filt[0, 0] = 0.0                              # remove DC
    noise = np.real(np.fft.ifft2(F_filt)).astype(np.float32)
    noise -= noise.mean()
    noise /= (noise.std() + 1e-8)
    return noise


# ----------------------------------------------------------------------
# Tape residue (exfoliation adhesive)
# ----------------------------------------------------------------------
def residue_colour_shift(t, coeffs=None):
    """Relative RGB change of the underlying pixel for residue strength t.

    Measured on a real image (relative to the substrate), t = drop in red:
        faint smear  t~0.1 : R -0.10, G ~0.00, B +0.08
        bright core  t~0.5 : R -0.47, G +0.23, B +0.29   (saturated cyan)
    Model:  dR = -t,  dG = gL*t + gQ*t^2,  dB = bL*t + bQ*t^2
    """
    c = {'gL': -0.25, 'gQ': 1.5, 'bL': 0.9, 'bQ': -0.65}
    if coeffs:
        c.update(coeffs)
    t = np.asarray(t, np.float32)
    return np.stack([-t, c['gL'] * t + c['gQ'] * t ** 2, c['bL'] * t + c['bQ'] * t ** 2], -1)


def _residue_blobs(h, w, rng, n, radius_range, core_range):
    """Compact residue: irregular elliptical cores with a soft halo."""
    t = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(n):
        r = rng.uniform(*radius_range)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, np.pi)
        ar = rng.uniform(1.0, 2.5)
        dx, dy = xx - cx, yy - cy
        u = (dx * np.cos(ang) + dy * np.sin(ang)) / (r * ar)
        v = (-dx * np.sin(ang) + dy * np.cos(ang)) / r
        d2 = u * u + v * v
        win = d2 < 25                                  # skip far pixels
        if not win.any():
            continue
        core = rng.uniform(*core_range)
        prof = core * np.exp(-d2[win] ** 1.5) + 0.12 * core * np.exp(-d2[win] / 4.0)
        t[win] = np.maximum(t[win], prof)
    return t


def _residue_smears(h, w, rng, n, width_range, strength_range):
    """Faint, thin, branching smears (stretched adhesive)."""
    canvas = Image.new('F', (w, h), 0.0)
    draw = ImageDraw.Draw(canvas)
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, 2 * np.pi)
        val = float(rng.uniform(*strength_range))
        stack = [(x, y, ang, int(rng.integers(15, 70)))]
        while stack:
            x, y, ang, steps = stack.pop()
            pts = [(x, y)]
            for _ in range(steps):
                ang += rng.normal(0, 0.12)
                step = rng.uniform(1.5, 3.5)
                x, y = x + step * np.cos(ang), y + step * np.sin(ang)
                pts.append((x, y))
                if rng.random() < 0.03 and len(stack) < 3:   # occasional branch
                    stack.append((x, y, ang + rng.choice([-1, 1]) * rng.uniform(0.4, 1.2),
                                  int(rng.integers(8, 30))))
            draw.line(pts, fill=val * rng.uniform(0.6, 1.0),
                      width=int(rng.integers(width_range[0], width_range[1] + 1)))
    t = np.array(canvas, np.float32)
    return gaussian_filter(t, rng.uniform(0.6, 1.5))


def _residue_patches(h, w, rng, coverage, strength_range):
    """Irregular translucent adhesive patches: thresholded, stretched fractal noise."""
    if coverage <= 0:
        return np.zeros((h, w), np.float32)
    from scipy.ndimage import rotate
    s = int(1.5 * max(h, w))
    stretch = rng.uniform(1.5, 4.0)
    n = fractal_noise(s, max(8, int(s / stretch)), beta=1.3, rng=rng)
    n = zoom(n, (1, s / n.shape[1]), order=1)[:s, :s]
    n = rotate(n, rng.uniform(0, 180), reshape=False, order=1, mode='reflect')
    y0, x0 = (s - h) // 2, (s - w) // 2
    n = n[y0:y0 + h, x0:x0 + w]
    thr = np.quantile(n, 1.0 - coverage)
    t = np.clip((n - thr) / 0.6, 0.0, 1.0) * rng.uniform(*strength_range)
    return gaussian_filter(t.astype(np.float32), 0.8)


def add_tape_residue(image, mask_label, rng=None,
                     n_blobs=(1, 14), blob_radius=(1.0, 7.0), blob_core=(0.25, 0.6),
                     n_smears=(2, 14), smear_width=(1, 2), smear_strength=(0.06, 0.2),
                     patch_coverage=(0.0, 0.10), patch_strength=(0.05, 0.14),
                     on_flake_factor=0.3, colour_jitter=0.15, coeffs=None,
                     return_strength=False):
    """
    Add exfoliation tape residue. Labels are NOT changed: residue on the
    substrate stays class 0 and residue on a flake keeps the flake's class.

    image           : (H, W, 3) uint8 (same encoding as the rest of the pipeline)
    mask_label      : (H, W) class mask, used only to attenuate residue on flakes
    n_blobs, n_smears : (min, max) number per patch
    blob_radius     : px; blob_core: peak strength t of compact blobs
    smear_strength  : peak t of the faint smears
    patch_coverage  : (min, max) area fraction of translucent patches per patch
    patch_strength  : t of those patches
    on_flake_factor : residue strength multiplier inside flakes (1 = same as substrate)
    colour_jitter   : relative per-patch jitter of the colour shift
    """
    rng = np.random.default_rng() if rng is None else rng
    h, w = image.shape[:2]
    t = np.maximum(
        _residue_blobs(h, w, rng, int(rng.integers(n_blobs[0], n_blobs[1] + 1)), blob_radius, blob_core),
        _residue_smears(h, w, rng, int(rng.integers(n_smears[0], n_smears[1] + 1)), smear_width, smear_strength))
    t = np.maximum(t, _residue_patches(h, w, rng, rng.uniform(*patch_coverage), patch_strength))
    # residue is lumpy: modulate with smooth noise
    t *= np.clip(1.0 + 0.3 * fractal_noise(h, w, beta=2.0, rng=rng), 0.4, 1.6)
    if on_flake_factor < 1.0:
        fl = gaussian_filter((mask_label > 0).astype(np.float32), 1.0)
        t *= 1.0 - (1.0 - on_flake_factor) * fl
    t = np.clip(t, 0.0, 0.6)
    shift = residue_colour_shift(t, coeffs) * (1.0 + colour_jitter * rng.uniform(-1, 1, 3))
    out = np.clip(np.round(image.astype(np.float32) * (1.0 + shift)), 0, 255).astype(np.uint8)
    return (out, t) if return_strength else out