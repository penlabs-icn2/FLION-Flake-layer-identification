# shapes/primitive_shapes.py
"""Realistic exfoliated flake shapes using straight‑edge polygons."""
import numpy as np

def random_flake_shape(center, size=40, irregularity=0.3, n_vertices=None,
                       aspect_ratio=None, edge_jitter=0.12):
    """
    Generate a flake contour with optional stretching.
    
    aspect_ratio : float or None
        If > 1, stretch the flake (see the note at the elongation step: the
        effective length/width ratio lies between 1 and aspect_ratio**2, and
        the flake also grows).
    edge_jitter : float
        Max perpendicular displacement of the points that subdivide each edge,
        as a fraction of `size`. 0.12 (function default) gives wavy, serrated
        edges; real exfoliated graphene has long straight (crystallographic)
        edges, so config/default.yaml uses 0.03.
    """
    if n_vertices is None:
        n_vertices = np.random.randint(4, 9)

    # Base polygon
    angles = np.sort(np.random.uniform(0, 2 * np.pi, n_vertices))
    base_radii = size * (1 + irregularity * np.random.uniform(-0.4, 0.4, n_vertices))
    x = center[0] + base_radii * np.cos(angles)
    y = center[1] + base_radii * np.sin(angles)

    # Subdivide edges with perturbations
    contour = []
    for i in range(n_vertices):
        j = (i + 1) % n_vertices
        n_sub = np.random.randint(2, 6)
        for k in range(n_sub):
            t = k / n_sub
            xi = x[i] + t * (x[j] - x[i])
            yi = y[i] + t * (y[j] - y[i])
            dx, dy = x[j] - x[i], y[j] - y[i]
            length = np.hypot(dx, dy)
            if length > 0:
                perp_x = -dy / length
                perp_y = dx / length
                disp = size * np.random.uniform(-edge_jitter, edge_jitter)
                xi += disp * perp_x
                yi += disp * perp_y
            contour.append([xi, yi])

    pts = np.array(contour)

    # --- Elongation (if requested) ---
    # Two stretches are applied in sequence: first by `aspect_ratio` along x,
    # then by `aspect_ratio` along a random direction u = (cosθ, sinθ). The
    # resulting length/width ratio depends on θ: a² when u is along x, 1 (a pure
    # scaling by a, i.e. a larger but not elongated flake) when u is along y. Kept
    # as is so that generated datasets match the ones used in the paper.
    if aspect_ratio is not None and aspect_ratio > 1.0:
        angle = np.random.uniform(0, np.pi)
        pts_centered = pts - np.array(center)
        pts_centered[:, 0] *= aspect_ratio
        ux, uy = np.cos(angle), np.sin(angle)
        a = aspect_ratio
        M = np.array([[1 + (a-1)*ux*ux, (a-1)*ux*uy],
                      [(a-1)*ux*uy,       1 + (a-1)*uy*uy]])
        pts_centered = pts_centered @ M.T
        pts = pts_centered + np.array(center)

    # Occasionally cut a corner off
    if np.random.rand() < 0.3 and len(pts) > 12:
        cut_len = np.random.randint(3, max(3, len(pts)//5) + 1)
        start = np.random.randint(0, len(pts) - cut_len)
        pts = np.delete(pts, range(start, start + cut_len), axis=0)

    if len(pts) > 0 and not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[0]])

    return np.clip(pts, 0, None).astype(np.int32)


def _sample_bulk_layers(bulk_layer_range, thin_range=None, thin_fraction=None):
    """Physical layer count of a bulk flake (see generate_shape_set)."""
    lo, hi = int(bulk_layer_range[0]), int(bulk_layer_range[1])
    if thin_range is None or thin_fraction is None:
        return int(np.random.randint(lo, hi + 1))
    t_lo, t_hi = max(lo, int(thin_range[0])), min(hi, int(thin_range[1]))
    if t_hi >= hi or np.random.rand() < thin_fraction:
        return int(np.random.randint(t_lo, t_hi + 1))
    return int(np.random.randint(t_hi + 1, hi + 1))


def generate_shape_set(patch_size, max_flakes=6, size_range=(15,50),
                       layer_distribution=None, aspect_ratio_range=None,
                       bulk_class=None, bulk_layer_range=None,
                       merge_thick_into_bulk=False,
                       bulk_thin_range=None, bulk_thin_fraction=None,
                       size_sampling='uniform', edge_jitter=0.12):
    """
    size_sampling : 'uniform' (default) or 'loguniform'. With a wide
        size_range (e.g. 15-100 px), log-uniform keeps as many small flakes as
        large ones instead of letting large flakes dominate every patch.
    bulk_thin_range, bulk_thin_fraction : oversample the thin end of the bulk
        class. With probability bulk_thin_fraction the physical
        layer count of a bulk flake is drawn uniformly from bulk_thin_range
        (e.g. [4, 7], the colours next to 3L); otherwise uniformly from the rest
        of bulk_layer_range (e.g. 8..18). None -> uniform over the whole
        bulk_layer_range (with 4-18, 4-7L is 4/15 ≈ 27% of bulk flakes).
    bulk_layer_range : tuple (min, max) or None
        When a flake is assigned to `bulk_class`, its *physical* layer count
        (used only for colour rendering) is sampled uniformly from this
        range, instead of a single fixed value. This reflects that real
        "+NL / bulk" flakes span a wide range of actual thicknesses, whose
        colours differ meaningfully near the low end of the range.
        Defaults to (4, 18) if not provided.
    """
    # Default distribution: 1-4 equal, plus bulk if requested
    if layer_distribution is None:
        layer_distribution = {1:1, 2:1, 3:1, 4:1}
        if bulk_class is not None:
            layer_distribution[bulk_class] = 1

    # Safety check
    if not isinstance(layer_distribution, dict):
        print("WARNING: layer_distribution is not a dict. Using balanced default.")
        layer_distribution = {1:1,2:1,3:1,4:1}
        if bulk_class is not None:
            layer_distribution[bulk_class] = 1

    if bulk_layer_range is None:
        bulk_layer_range = (4, 18)

    layers = list(layer_distribution.keys())
    probs = np.array([layer_distribution[k] for k in layers], dtype=float)
    if np.any(np.isnan(probs)) or np.any(np.isinf(probs)):
        probs = np.ones(len(layers)) / len(layers)
    else:
        probs /= probs.sum()

    if max_flakes <= 0:                 
        return []

    n_flakes = np.random.randint(1, max_flakes + 1)
    shapes = []

    for _ in range(n_flakes):
        cls = np.random.choice(layers, p=probs)
        # Determine physical layer number for colour
        if bulk_class is not None and cls == bulk_class:
            N_layers = _sample_bulk_layers(bulk_layer_range, bulk_thin_range, bulk_thin_fraction)
        else:
            N_layers = cls

        if merge_thick_into_bulk:
            # physical layers 4,5,6... → mask label 4 (bulk)
            mask_label = N_layers if N_layers < 4 else 4
            # if the distribution had a separate bulk class (e.g., 7), also map to 4
            if bulk_class is not None and cls == bulk_class:
                mask_label = 4
        else:
            mask_label = cls if bulk_class is None or cls != bulk_class else bulk_class

        # Aspect ratio
        if aspect_ratio_range is not None:
            ar = np.random.uniform(*aspect_ratio_range)
        else:
            ar = None

        # Allow flake centres to be anywhere, including outside the patch.
        cx = np.random.randint(-size_range[1], patch_size + size_range[1])
        cy = np.random.randint(-size_range[1], patch_size + size_range[1])
        poly = random_flake_shape(
            (cx, cy),
            size=(float(np.exp(np.random.uniform(np.log(size_range[0]), np.log(size_range[1]))))
                  if size_sampling == 'loguniform' else np.random.uniform(*size_range)),
            irregularity=np.random.uniform(0.1, 0.5),
            aspect_ratio=ar,
            edge_jitter=edge_jitter,
        )
        shapes.append({'polygon': poly, 'layer': N_layers, 'class_label': mask_label})
    return shapes