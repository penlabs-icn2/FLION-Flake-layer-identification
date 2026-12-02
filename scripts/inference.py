# scripts/inference.py
"""Run a trained 5-class segmentation model (U-Net or DeepLabV3+) on all images
inside a folder. Saves coloured masks (and optional confidence maps).

Usage (from the repo root):
  python scripts/inference.py --model <ckpt.pth> --input-dir <images> --output-dir <out> [--gt-dir <gt>]

Every image is first normalized to the substrate colour the model was trained
with (read from <ckpt>.pth.meta.json; --config is only a fallback).
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import glob
import numpy as np
from PIL import Image
import torch
import segmentation_models_pytorch as smp
import argparse
from scipy.ndimage import median_filter, binary_erosion

from physics.factory import create_pipeline, load_config
from camera.normalize import normalize_to_substrate, substrate_gains


def predict_full_image(model, img_input, device='cpu', patch_size=384, stride=128,
                       confidence_threshold=0.7, thin_conf=None, tta=True, pad_value=None):
    """pad_value: RGB (0-255) used to pad windows smaller than patch_size; None = reflect."""
    if isinstance(img_input, str):
        img = np.array(Image.open(img_input).convert('RGB')).astype(np.float32) / 255.0
    else:
        img = img_input.astype(np.float32) / 255.0

    h, w, _ = img.shape
    num_classes = model.classes if hasattr(model, 'classes') else 5

    prob_sum = np.zeros((h, w, num_classes), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)

    # Windows always inside the image (last one flush with the border); reflect
    # padding only if the image is smaller than the patch.
    def window_starts(size):
        starts = list(range(0, max(size - patch_size, 0) + 1, stride))
        if starts[-1] + patch_size < size:
            starts.append(size - patch_size)
        return starts

    transforms = [
        (lambda t: t, lambda t: t),
        (lambda t: torch.flip(t, [3]), lambda t: torch.flip(t, [3])),
        (lambda t: torch.flip(t, [2]), lambda t: torch.flip(t, [2])),
        (lambda t: torch.rot90(t, 1, [2, 3]), lambda t: torch.rot90(t, 3, [2, 3])),
    ] if tta else [(lambda t: t, lambda t: t)]

    for y in window_starts(h):
        for x in window_starts(w):
            sub_img = img[y:y+patch_size, x:x+patch_size]
            actual_h, actual_w = sub_img.shape[:2]
            pad_bottom, pad_right = patch_size - actual_h, patch_size - actual_w
            if pad_bottom > 0 or pad_right > 0:
                if pad_value is None:
                    sub_img = np.pad(sub_img, ((0, pad_bottom), (0, pad_right), (0, 0)), mode='reflect')
                else:
                    padded = np.empty((patch_size, patch_size, 3), dtype=np.float32)
                    padded[...] = np.asarray(pad_value, dtype=np.float32) / 255.0
                    padded[:actual_h, :actual_w] = sub_img
                    sub_img = padded

            inp = torch.from_numpy(sub_img).permute(2, 0, 1).unsqueeze(0).to(device)
            all_probs = []
            with torch.no_grad():
                for fwd, inv in transforms:
                    all_probs.append(inv(torch.softmax(model(fwd(inp)), dim=1)))
            probs = torch.stack(all_probs, dim=0).mean(dim=0)

            probs = probs[0, :, :actual_h, :actual_w].cpu().numpy().transpose(1, 2, 0)
            prob_sum[y:y+actual_h, x:x+actual_w] += probs
            weight[y:y+actual_h, x:x+actual_w] += 1.0

    prob_avg = prob_sum / weight[..., None]
    max_prob = prob_avg.max(axis=-1)
    pred = prob_avg.argmax(axis=-1)
    if confidence_threshold is not None:
        pred[max_prob < confidence_threshold] = 0
    if thin_conf is not None:
        for cls, req_prob in thin_conf.items():
            pred[(pred == cls) & (prob_avg[..., cls] < req_prob)] = 0
    return pred, prob_avg


MASK_COLOURS = np.array([(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)], dtype=np.int32)


def _hex_to_rgb(hex_colours):
    """['#F7F4EF', ...] -> np.uint8 array of shape (N, 3)."""
    return np.array(
        [tuple(int(h.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)) for h in hex_colours],
        dtype=np.uint8,
    )


# --pretty: substrate, 1L, 2L, 3L, bulk in the palette of the paper figures
PRETTY_COLOURS = _hex_to_rgb([
    "#F7F4EF",  # substrate
    "#9B1F8F",  # 1L
    "#00A676",  # 2L
    "#2B3FD6",  # 3L
    "#FFC300",  # bulk
])

def colourise_mask(mask, num_classes=5):
    palette = [0] * 768
    for i, (r, g, b) in enumerate(MASK_COLOURS.tolist()):
        palette[3*i:3*i+3] = [r, g, b]
    mask_img = Image.fromarray(mask.astype(np.uint8), mode='P')
    mask_img.putpalette(palette)
    return mask_img.convert('RGB')


def colour_mask_to_ids(mask_rgb):
    """RGB mask (colourise_mask palette) -> class ids (nearest colour)."""
    d = ((mask_rgb[..., None, :].astype(np.int32) - MASK_COLOURS[None, None]) ** 2).sum(-1)
    return d.argmin(-1)


def find_gt(gt_dir, name):
    for cand in (f"{name}_mask.png", f"{name}.png"):
        p = os.path.join(gt_dir, cand)
        if os.path.exists(p):
            return p
    return None


def load_model(path, device):
    state_dict = torch.load(path, map_location=device)
    if any(k.startswith('module.') for k in state_dict.keys()):
        print("Detected EMA-wrapped checkpoint – stripping 'module.' prefix.")
        state_dict = {k[7:] if k.startswith('module.') else k: v
                      for k, v in state_dict.items() if k != 'n_averaged'}
    if 'segmentation_head.0.weight' in state_dict:
        arch, num_classes = 'deeplabv3plus', state_dict['segmentation_head.0.weight'].shape[0]
    elif 'segmentation_head.weight' in state_dict:
        arch, num_classes = 'unet', state_dict['segmentation_head.weight'].shape[0]
    else:
        raise RuntimeError("Cannot determine model architecture from checkpoint.")
    print(f"Detected {num_classes} output classes. Architecture: {arch}")
    Net = smp.Unet if arch == 'unet' else smp.DeepLabV3Plus
    model = Net('efficientnet-b4', encoder_weights=None, classes=num_classes)
    model.load_state_dict(state_dict)
    return model.to(device).eval(), num_classes


def resolve_target(args):
    """Normalization target: model metadata first, config as fallback."""
    cfg_target = None
    if args.config:
        config = load_config(args.config)
        cfg_target = np.array(create_pipeline(config)[0](0), dtype=np.float32)

    meta_path = args.model + '.meta.json'
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        norm = meta.get('normalization', {})
        print(f"Model metadata: {meta_path}")
        print(f"  dataset config: {meta.get('config_path')} | normalization: {norm}")
        if norm.get('enabled') and norm.get('target_sub') is not None:
            t = np.array(norm['target_sub'], dtype=np.float32)
            if cfg_target is not None and np.abs(t - cfg_target).max() > 1:
                print(f"  !! config {args.config} gives target {np.round(cfg_target, 1)}, "
                      f"model was trained with {np.round(t, 1)} -> using the MODEL's target")
            return t, norm.get('estimator', 'mode')
        if not norm.get('enabled', True):
            print("  model was trained WITHOUT substrate normalization")
    else:
        print(f"[warn] no {os.path.basename(meta_path)} (old checkpoint) -> target from config {args.config}")
    return cfg_target, args.sub_estimate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True, help='folder with the real images')
    parser.add_argument('--output-dir', required=True, help='where the predicted masks are written')
    parser.add_argument('--model', required=True, help='checkpoint (.pth); <model>.meta.json is read if present')
    parser.add_argument('--config', default="config/default.yaml",
                        help='fallback for the normalization target when the model has no metadata')
    parser.add_argument('--norm', choices=['linear', 'none'], default='linear',
                        help="linear = linear-sRGB substrate normalization (same as generation); none = raw image")
    parser.add_argument('--patch-size', type=int, default=384)
    parser.add_argument('--scale', type=float, default=1.0,
                        help='resize the image by this factor before prediction (e.g. 0.5); '
                             'the mask is returned at the original size')
    parser.add_argument('--stride', type=int, default=96)
    parser.add_argument('--sub-estimate', choices=['mode', 'median'], default='mode')
    parser.add_argument('--refine-sub', action='store_true',
                        help='2nd pass: re-estimate the substrate from confidently predicted substrate pixels')
    parser.add_argument('--refine-conf', type=float, default=0.9,
                        help='min p(substrate) for a pixel to be used by --refine-sub')
    parser.add_argument('--gt-dir', default=None,
                        help='ground truth (NNNN_mask.png or NNNN.png, colourise_mask colours) for IoU')
    parser.add_argument('--median-filter', action='store_true')
    parser.add_argument('--min-area', type=int, default=0,
                        help='remove isolated predicted flakes smaller than this many px '
                             '(set to substrate; regions inside larger flakes are kept); 0 = off')
    parser.add_argument('--save-conf', action='store_true')
    parser.add_argument('--pretty', action='store_true',
                        help='also save <name>_layers.png in the purple palette of the figures '
                             '(the standard <name>_mask.png is still written, the metric tools read it)')
    parser.add_argument('--tta', dest='tta', action='store_true', default=True)
    parser.add_argument('--no-tta', dest='tta', action='store_false')
    parser.add_argument('--extensions', nargs='+', default=['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp'])
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, num_classes = load_model(args.model, device)

    target_sub, estimator = (None, None)
    if args.norm == 'linear':
        target_sub, estimator = resolve_target(args)
    if target_sub is not None:
        print(f"Normalization: linear-sRGB, target {np.round(target_sub, 1)}, estimator {estimator}")
    else:
        print("Normalization: none")
    if args.scale != 1.0:
        print(f"Scale: images resized by {args.scale} before prediction")

    thin_conf = {1: 0., 2: 0., 3: 0.}
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    image_paths = sorted({p for ext in args.extensions for p in glob.glob(os.path.join(args.input_dir, ext))})
    if not image_paths:
        print(f"No images found in: {args.input_dir}")
        sys.exit(0)
    print(f"Found {len(image_paths)} images.")

    def run(x):
        if args.scale != 1.0:
            from scipy.ndimage import zoom
            h0, w0 = x.shape[:2]
            hs, ws = max(1, round(h0 * args.scale)), max(1, round(w0 * args.scale))
            small = np.array(Image.fromarray(x).resize((ws, hs), Image.BILINEAR))
            pad = target_sub if target_sub is not None else np.median(x.reshape(-1, 3), axis=0)
            _, prob_s = predict_full_image(model, small, device=device, patch_size=args.patch_size,
                                           stride=args.stride, confidence_threshold=0.,
                                           thin_conf=None, tta=args.tta, pad_value=pad)
            prob = zoom(prob_s, (h0 / hs, w0 / ws, 1), order=1)[:h0, :w0]
            prob = prob / np.maximum(prob.sum(-1, keepdims=True), 1e-8)
            return prob.argmax(-1), prob
        return predict_full_image(model, x, device=device, patch_size=args.patch_size,
                                  stride=args.stride, confidence_threshold=0., thin_conf=thin_conf,
                                  tta=args.tta)

    for i, img_path in enumerate(image_paths, 1):
        name = os.path.splitext(os.path.basename(img_path))[0]
        print(f"[{i}/{len(image_paths)}] {os.path.basename(img_path)}")
        try:
            raw = np.array(Image.open(img_path).convert('RGB'))
            if target_sub is not None:
                img, current_sub = normalize_to_substrate(raw, target_sub, method=estimator)
                print(f"  substrate {np.round(current_sub, 1)} | gains "
                      f"{np.round(substrate_gains(current_sub, target_sub), 3)}")
            else:
                img = raw

            mask, prob_map = run(img)

            if args.refine_sub and target_sub is not None:
                sure_sub = (mask == 0) & (prob_map[..., 0] >= args.refine_conf)
                sure_sub = binary_erosion(sure_sub, iterations=3)
                if sure_sub.sum() > 100:
                    new_sub = np.median(raw[sure_sub], axis=0)
                    if np.abs(new_sub - current_sub).max() > 1:
                        print(f"  refined substrate: {np.round(new_sub, 1)} ({int(sure_sub.sum())} px)")
                        img, _ = normalize_to_substrate(raw, target_sub, current_sub=new_sub)
                        mask, prob_map = run(img)
                else:
                    print("  refine-sub: not enough confident substrate pixels, skipped")

            if args.median_filter:
                mask = median_filter(mask, size=3)
            if args.min_area > 0:
                # whole isolated flake blobs (any class) smaller than min_area -> substrate;
                # small regions INSIDE a larger flake (terraces, overlaps) are kept
                from scipy.ndimage import label as cc_label
                lab, n = cc_label(mask > 0)
                if n:
                    sizes = np.bincount(lab.ravel())
                    mask[(lab > 0) & (sizes[lab] < args.min_area)] = 0

            if args.gt_dir:
                gt_path = find_gt(args.gt_dir, name)
                if gt_path is None:
                    print("  (no ground truth)")
                else:
                    gt = colour_mask_to_ids(np.array(Image.open(gt_path).convert('RGB')))
                    if gt.shape != mask.shape:
                        print(f"  !! GT {gt.shape} != image {mask.shape}, skipped in metrics")
                    else:
                        np.add.at(confusion, (gt.ravel(), mask.ravel()), 1)

            colourise_mask(mask, num_classes).save(os.path.join(args.output_dir, f"{name}_mask.png"))
            if args.pretty:
                Image.fromarray(PRETTY_COLOURS[np.clip(mask, 0, len(PRETTY_COLOURS) - 1)]).save(
                    os.path.join(args.output_dir, f"{name}_layers.png"))
            if args.save_conf:
                Image.fromarray((prob_map.max(axis=-1) * 255).astype(np.uint8)).save(
                    os.path.join(args.output_dir, f"{name}_confidence.png"))
        except Exception as e:
            print(f"  !! Error processing {img_path}: {e}")
            continue

    print(f"\nDone. Masks saved in: {args.output_dir}")

    if args.gt_dir and confusion.sum() > 0:
        inter = np.diag(confusion).astype(np.float64)
        union = confusion.sum(0) + confusion.sum(1) - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
        print("\nIoU per class (0=substrate, 1-3=layers, 4=bulk):")
        for c in range(num_classes):
            print(f"  class {c}: {iou[c]:.3f}" if not np.isnan(iou[c]) else f"  class {c}: -")
        print(f"mIoU classes 1-3: {np.nanmean(iou[1:4]):.4f}")
        print(f"mIoU classes 1-{num_classes-1} (as in training): {np.nanmean(iou[1:]):.4f}")
        rows = confusion / np.maximum(confusion.sum(1, keepdims=True), 1)
        print("Confusion matrix, row-normalised % (rows = GT, cols = prediction):")
        print(np.round(100 * rows, 1))
        print("Raw counts:")
        print(confusion)
