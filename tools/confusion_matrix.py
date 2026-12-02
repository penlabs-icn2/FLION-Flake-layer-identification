# tools/confusion_matrix.py
"""
Pixel-wise confusion matrix between a folder of predicted masks and a folder
of ground-truth masks, matched by file name.

Mask formats accepted (both folders, detected per file):
  * index masks: 'L' or 'P' PNGs whose pixel values are the class ids 0..4
    (generator masks, palette ground truth)
  * colourised RGB masks as written by inference.py (colourise_mask):
        substrate (0,0,0)  1L (255,0,0)  2L (0,255,0)  3L (0,0,255)  bulk (255,255,0)
    Each pixel is assigned to the nearest palette colour.

Outputs (in --out):
  confusion_matrix_normalized.png / .svg   rows = true class, normalised per row (% , 1 decimal)
  confusion_matrix_counts.csv              raw pixel counts
  metrics.csv                              IoU, precision, recall per class + mIoU
  per_image.csv                            per image, per true class: pixels and
                                           fraction predicted as each class

Usage:
  python -m tools.confusion_matrix --pred "...\\infered_masks" --gt "...\\ground_truth_copy" --out "...\\cm_0928"
  # prediction files named differently, e.g. 0004_pred.png for 0004.png:
  python -m tools.confusion_matrix --pred ... --gt ... --pred-suffix _pred
  # ignore a 2 px band around every ground-truth boundary (edge vs interior errors):
  python -m tools.confusion_matrix --pred ... --gt ... --ignore-boundary 2

Analysis mode: the same analyses as the result folders of an experiment, picked by name.
--pred is the checkpoint folder or its masks folder; masks / masks_d4 are chosen per analysis,
the d4 ground truth is rotated / mirrored in memory, held-out ids come from results\\<stage>\\config.yaml.
  python -m tools.confusion_matrix --pred "...\\single\\best_loss\\masks" --gt "...\\ground_truth_300" --strict-size ^
      --analysis d4_boundary2 --out "...\\single\\best_loss\\confusion_d4_boundary2\\percentage"
  # several at once (one folder each under --out), or every confusion* folder already there:
  python -m tools.confusion_matrix --pred "...\\best_loss" --gt ... --analysis d4 d4_boundary2 --out "...\\percentage"
  python -m tools.confusion_matrix --pred "...\\best_loss" --gt ... --analysis all --out "...\\best_loss\\percentage"
  # names: confusion, boundary2, d4, d4_boundary2, heldout, heldout_boundary2, d4_heldout, d4_heldout_boundary2

Redraw mode (no masks needed): rewrite the .png/.svg of every confusion* folder
below one or more folders from its saved confusion_matrix_counts.csv, with the
current figure style. Covers confusion, confusion_boundary2, confusion_heldout*,
confusion_d4* (whose rotated ground truth is deleted after evaluation). CSVs untouched.
  python tools/confusion_matrix.py --redraw <exp_dir>          # one experiment
  python tools/confusion_matrix.py --redraw <remote_root>      # every experiment below it
  python tools/confusion_matrix.py --redraw <exp_dir> --dry-run
"""
import os
import re
import sys
import glob
import csv
import argparse
import numpy as np
from PIL import Image

# CLASS_NAMES go into the CSVs, which scripts/evaluate_experiment.py reads back by these exact
# names: keep them. PLOT_LABELS are only what the figure shows (change those freely).
CLASS_NAMES = ["Substrate", "1L", "2L", "3L", "Bulk"]
PLOT_LABELS = ["Subs.", "1L", "2L", "3L", "$\\geq$4L"]
PALETTE = np.array([(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)], dtype=np.int32)
EXTS = ('.png', '.tif', '.tiff', '.bmp')


# ----------------------------------------------------------------------
def load_mask(path, num_classes, transpose=None):
    """Return an (H, W) int array of class ids, whatever the file format.
    transpose: optional PIL transpose op name (D4 value), applied to the image first."""
    im = Image.open(path)
    if transpose:
        im = im.transpose(getattr(Image.Transpose, transpose))      # exact pixel moves
    if im.mode in ('L', 'P', 'I', 'I;16'):
        m = np.array(im).astype(np.int64)
        if m.max() >= num_classes:
            raise ValueError(f"{os.path.basename(path)}: index value {m.max()} >= {num_classes} classes")
        return m
    rgb = np.array(im.convert('RGB')).astype(np.int32)
    d = ((rgb[:, :, None, :] - PALETTE[None, None, :num_classes, :]) ** 2).sum(-1)
    m = d.argmin(-1)
    far = d.min(-1) > 3 * 60 ** 2          # > ~60 grey levels from every palette colour
    if far.mean() > 0.01:
        print(f"  WARNING {os.path.basename(path)}: {100 * far.mean():.1f}% of pixels are far "
              f"from the class palette (anti-aliased or not a colourised mask?)")
    return m


def index_folder(folder, suffix=''):
    """Map file stem (with optional suffix removed) -> path."""
    out = {}
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in EXTS:
            continue
        if suffix and stem.endswith(suffix):
            stem = stem[: -len(suffix)]
        out[stem] = os.path.join(folder, f)
    return out


def metrics_from_cm(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide='ignore', invalid='ignore'):
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
    return iou, prec, rec


# ----------------------------------------------------------------------
def setup_style(usetex=False, font_path=None):
    """Helvetica if installed (falls back to Arial / Nimbus Sans / DejaVu Sans).
    font_path: optional font file or folder of font files to register first."""
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    if font_path and os.path.exists(font_path):
        files = ([os.path.join(font_path, f) for f in os.listdir(font_path)
                  if f.lower().endswith(('.ttf', '.otf', '.ttc'))]
                 if os.path.isdir(font_path) else [font_path])
        for f in files:
            font_manager.fontManager.addfont(f)

    plt.rcParams.update({
        "text.usetex": False,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Helvetica Neue', 'Arial', 'Nimbus Sans', 'DejaVu Sans'],
        'mathtext.fontset': 'custom',
        'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold', 'mathtext.cal': 'sans',
        'svg.fonttype': 'none',             # keep text as text in the SVG
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight'
    })
    return plt


def _draw(cm_pct, class_names, norm_png_path, title, usetex):
    import matplotlib.colors as mcolors
    plt = setup_style(usetex)
    num_classes = len(class_names)

    # --- Custom orchid palette ---
    orchid_shades = [
        '#fdf2fa',   # almost white, slight orchid tint
        '#f9d8ef',   # very light orchid pink
        '#f0b3e2',   # pastel lilac
        '#e08ad2',   # medium pastel orchid
        '#c55fc0',   # strong orchid
        '#8e3b8e'    # deep dark orchid
    ]
    orchid_cmap = mcolors.LinearSegmentedColormap.from_list('orchid_cmap', orchid_shades, N=256)
    orchid_cmap.set_bad('#eeeeee')          # classes absent from the ground truth

    fig, ax = plt.subplots(figsize=(8, 6))
    try:
        im = ax.imshow(np.ma.masked_invalid(cm_pct), cmap=orchid_cmap,
                       interpolation='nearest', vmin=0, vmax=1)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('True', fontsize=12)
        ax.set_title(title, fontsize=14, pad=15)
        ax.set_xticks(range(num_classes))
        ax.set_yticks(range(num_classes))
        ax.set_xticklabels(class_names, rotation=0, ha='center', fontsize=10)
        ax.set_yticklabels(class_names, fontsize=10)

        thresh = np.nanmax(cm_pct) / 2.
        for i in range(num_classes):
            for j in range(num_classes):
                v = cm_pct[i, j]
                if np.isnan(v):
                    ax.text(j, i, '--', ha='center', va='center', color='grey')
                else:
                    ax.text(j, i, f'{100 * v:.1f}', ha='center', va='center',
                            color='white' if v > thresh else 'black')
        cb = plt.colorbar(im, ax=ax)
        cb.set_ticks([0, .2, .4, .6, .8, 1])
        cb.set_ticklabels(['0', '20', '40', '60', '80', '100'])
        plt.tight_layout()

        # PNG
        plt.savefig(norm_png_path, dpi=300, bbox_inches='tight')
        # SVG (archivo separado)
        norm_svg_path = os.path.splitext(norm_png_path)[0] + '.svg'
        plt.savefig(norm_svg_path, bbox_inches='tight')
    finally:
        plt.close(fig)
    print(f"Normalized confusion matrix PNG saved to {norm_png_path}")
    print(f"Normalized confusion matrix SVG saved to {norm_svg_path}")


def plot_normalized(cm, class_names, norm_png_path, title):
    rows = cm.sum(1, keepdims=True).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_pct = np.where(rows > 0, cm / rows, np.nan)     # rows = true class
    labels = [PLOT_LABELS[i] if i < len(PLOT_LABELS) else n for i, n in enumerate(class_names)]
    _draw(cm_pct, labels, norm_png_path, title, usetex=False)


# ---------------------------------------------------------------------- redraw mode
COUNTS_CSV = 'confusion_matrix_counts.csv'


def read_counts(path):
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    return rows[0][1:], np.array([[int(float(v)) for v in r[1:]] for r in rows[1:]], dtype=np.int64)


def _exp_name(exp_dir, stage):
    """Experiment name as evaluate_experiment.py used it (<name>_<stage>_deeplabv3_best.pth)."""
    for p in glob.glob(os.path.join(exp_dir, f'*_{stage}_deeplabv3_best*.pth')):
        m = re.match(rf'(.+)_{re.escape(stage)}_deeplabv3_best', os.path.basename(p))
        if m:
            return m.group(1)
    for p in glob.glob(os.path.join(exp_dir, f'training_log_*_{stage}.csv')):
        return os.path.basename(p)[len('training_log_'):-len(f'_{stage}.csv')]
    return os.path.basename(os.path.normpath(exp_dir))


def _redraw_title(cdir, forced_name=None):
    """Same titles as scripts/evaluate_experiment.py (results/<stage>/<ckpt>/<folder>)."""
    folder, ck_dir = os.path.basename(cdir), os.path.dirname(cdir)
    stage_dir = os.path.dirname(ck_dir)
    results = os.path.dirname(stage_dir)
    if os.path.basename(results) != 'results':
        return folder
    ck, stage = os.path.basename(ck_dir), os.path.basename(stage_dir)
    name = forced_name or _exp_name(os.path.dirname(results), stage)
    if not KIND_RE.match(folder):
        return f"{name} {stage} {ck} {folder}"
    return f"{name} {stage} {ck}" + kind_label(*parse_kind(folder))


def redraw(roots, forced_name=None, dry_run=False):
    found = sorted(d for r in roots for d, _, files in os.walk(r)
                   if COUNTS_CSV in files and os.path.basename(d).startswith('confusion'))
    if not found:
        raise SystemExit(f"No {COUNTS_CSV} found under {roots}")
    for cdir in found:
        title = _redraw_title(cdir, forced_name)
        print(f"{cdir}\n    -> {title}")
        if not dry_run:
            names, cm = read_counts(os.path.join(cdir, COUNTS_CSV))
            plot_normalized(cm, names or CLASS_NAMES, os.path.join(cdir, 'confusion_matrix_normalized.png'), title)
    print(f"\n{len(found)} confusion matrices {'found' if dry_run else 'redrawn'}")


# ---------------------------------------------------------------------- analysis types
# The same analyses scripts/evaluate_experiment.py writes, one folder each:
#   confusion[_boundaryN]            all real images
#   confusion_heldout[_boundaryN]    only the held-out images
#   confusion_d4[_boundaryN]         all images in their 8 rotations / mirrors (masks_d4)
#   confusion_d4_heldout[_boundaryN] held-out images in their 8 orientations
D4 = {'id': None, 'r90': 'ROTATE_90', 'r180': 'ROTATE_180', 'r270': 'ROTATE_270',
      'fh': 'FLIP_LEFT_RIGHT', 'fv': 'FLIP_TOP_BOTTOM', 'tr': 'TRANSPOSE', 'tv': 'TRANSVERSE'}
KIND_RE = re.compile(r'^(?:confusion)?_?(d4_heldout|heldout|d4)?_?(?:boundary(\d+))?$')


def parse_kind(kind):
    """'confusion_d4_boundary2' / 'd4_boundary2' / 'boundary2' / 'confusion' -> (d4, heldout, boundary px)."""
    m = KIND_RE.match(kind)
    if not m:
        raise SystemExit(f"Unknown analysis '{kind}'. Use e.g. confusion, boundary2, d4, d4_boundary2, "
                         f"heldout, heldout_boundary2, d4_heldout, d4_heldout_boundary2, or all")
    sub = m.group(1) or ''
    return 'd4' in sub, 'heldout' in sub, int(m.group(2) or 0)


def kind_folder(d4, heldout, b):
    return 'confusion' + ('_d4' if d4 else '') + ('_heldout' if heldout else '') + (f'_boundary{b}' if b else '')


def kind_label(d4, heldout, b):
    """Title suffix, same wording as scripts/evaluate_experiment.py."""
    return ((', held-out images' if heldout else '') + (', 8 orientations' if d4 else '')
            + (f' (boundary {b} px ignored)' if b else ''))


def heldout_from_config(ckpt_dir):
    """Held-out ids of the job, from results/<stage>/config.yaml (experiment.real_val)."""
    cfg_path = os.path.join(os.path.dirname(os.path.normpath(ckpt_dir)), 'config.yaml')
    if not os.path.exists(cfg_path):
        return None
    import yaml
    with open(cfg_path, encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    rv = (cfg.get('experiment') or {}).get('real_val') or {}
    if not rv or not rv.get('enabled', True):
        return None
    if rv.get('heldout_ids'):
        return [str(i) for i in rv['heldout_ids']]
    try:                                           # select_ids / select_fraction: same split as training
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from scripts.stages import split_real_ids, real_val_cfg
        r = real_val_cfg(cfg)
        return split_real_ids(r['images'], r['gt'], r)[1]
    except Exception as e:                         # e.g. network drive not mounted
        print(f"  could not rebuild the held-out split from {cfg_path}: {e}")
        return None


def default_title(ckpt_dir, d4, heldout, b):
    """'<name> <stage> <ckpt>' from .../<name>/<stage>/<ckpt> (local) or <name>/results/<stage>/<ckpt>."""
    if not ckpt_dir:
        return 'Confusion Matrix (Normalized)' + kind_label(d4, heldout, b)
    ck_dir = os.path.normpath(ckpt_dir)
    stage_dir = os.path.dirname(ck_dir)
    up = os.path.dirname(stage_dir)
    ck, stage = os.path.basename(ck_dir), os.path.basename(stage_dir)
    name = _exp_name(os.path.dirname(up), stage) if os.path.basename(up) == 'results' else os.path.basename(up)
    return f"{name} {stage} {ck}" + kind_label(d4, heldout, b)


def compute(pred_dir, gt_dir, out, title, pred_suffix='', gt_suffix='', ignore_boundary=0,
            d4=False, only_ids=None, strict_size=False):
    """Confusion matrix + CSVs + figure. d4: predictions are <stem>__<t> (masks_d4) and the
    ground truth <stem> is rotated / mirrored in memory the same way (no temporary files)."""
    nc = len(CLASS_NAMES)
    preds = index_folder(pred_dir, pred_suffix)
    gts = index_folder(gt_dir, gt_suffix)
    pairs = {}                                  # key -> (gt path, transpose op)
    for k in preds:
        if d4:
            if '__' not in k or k.rsplit('__', 1)[1] not in D4:
                continue
            base, t = k.rsplit('__', 1)
            op = D4[t]
        else:
            base, op = k, None
        if base in gts and (only_ids is None or base in only_ids):
            pairs[k] = (gts[base], op)
    if d4 and not pairs and preds:
        raise SystemExit(f"No <stem>__<orientation> predictions in {pred_dir}: d4 needs the masks_d4 folder.")
    if not pairs:
        raise SystemExit("No matching file names between the two folders (check --pred-suffix / --gt-suffix"
                         + (f" / held-out ids {sorted(only_ids)}" if only_ids is not None else '') + ").")
    bases = {k.rsplit('__', 1)[0] if d4 else k for k in pairs}
    wanted = set(gts) if only_ids is None else set(gts) & set(only_ids)
    missing = sorted(wanted - bases)
    if missing:
        print(f"  {len(missing)} ground-truth images have no prediction: {missing[:10]}")
    os.makedirs(out, exist_ok=True)

    cm = np.zeros((nc, nc), dtype=np.int64)
    per_image = []
    per_t = {}
    for key in sorted(pairs):
        gpath, op = pairs[key]
        gt = load_mask(gpath, nc, transpose=op)
        pr = load_mask(preds[key], nc)
        if pr.shape != gt.shape:
            if strict_size:
                raise SystemExit(f"ERROR {key}: prediction {pr.shape} and ground truth {gt.shape} differ in size. "
                                 f"Wrong ground-truth folder (e.g. full-size GT for cropped images)?")
            print(f"  WARNING {key}: prediction {pr.shape} resized to ground truth {gt.shape} (nearest). "
                  f"Only correct if both show the SAME field of view.")
            pr = np.array(Image.fromarray(pr.astype(np.uint8)).resize(gt.shape[::-1], Image.NEAREST))
        if ignore_boundary > 0:
            from scipy.ndimage import maximum_filter, minimum_filter
            k = 2 * ignore_boundary + 1
            keep = maximum_filter(gt, size=k) == minimum_filter(gt, size=k)
        else:
            keep = np.ones(gt.shape, bool)
        cm_i = np.bincount(gt[keep] * nc + pr[keep], minlength=nc * nc).reshape(nc, nc)
        cm += cm_i
        if d4:
            t = key.rsplit('__', 1)[1]
            per_t[t] = per_t.get(t, 0) + cm_i
        for c in range(nc):
            n = cm_i[c].sum()
            if n:
                per_image.append([key, CLASS_NAMES[c], int(n)] + list(np.round(cm_i[c] / n, 4)))

    print(f"{len(pairs)} image pairs compared ({len(bases)} images{' x orientations' if d4 else ''}), "
          f"{cm.sum():,} pixels\n")

    # ---- metrics ----
    iou, prec, rec = metrics_from_cm(cm)
    print(f"{'class':<10}{'pixels':>12}{'IoU':>8}{'Prec':>8}{'Recall':>8}")
    for c in range(nc):
        print(f"{CLASS_NAMES[c]:<10}{int(cm[c].sum()):>12,}{iou[c]:>8.3f}{prec[c]:>8.3f}{rec[c]:>8.3f}")
    miou_all = np.nanmean(iou[1:])
    miou_thin = np.nanmean(iou[1:4])
    print(f"\nmIoU classes 1-4: {miou_all:.3f}   |   mIoU classes 1-3 (few-layer): {miou_thin:.3f}")
    print("(classes with no ground-truth pixels are left out of the mean)")

    # ---- files ----
    with open(os.path.join(out, 'confusion_matrix_counts.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['true \\ predicted'] + CLASS_NAMES)
        for c in range(nc):
            w.writerow([CLASS_NAMES[c]] + cm[c].tolist())
    with open(os.path.join(out, 'metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 'gt_pixels', 'IoU', 'precision', 'recall'])
        for c in range(nc):
            w.writerow([CLASS_NAMES[c], int(cm[c].sum()), iou[c], prec[c], rec[c]])
        w.writerow(['mIoU_1-4', '', miou_all, '', ''])
        w.writerow(['mIoU_1-3', '', miou_thin, '', ''])
    with open(os.path.join(out, 'per_image.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'true_class', 'pixels'] + [f'pred_{n}' for n in CLASS_NAMES])
        w.writerows(per_image)
    if d4:                                          # same file as the queue evaluation
        with open(os.path.join(out, 'per_orientation.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['orientation', 'mIoU_1-3'])
            for t in D4:
                if t in per_t:
                    io = metrics_from_cm(per_t[t])[0]
                    present = [c for c in (1, 2, 3) if per_t[t][c].sum() > 0]
                    w.writerow([t, round(float(np.mean(io[present])), 4) if present else ''])

    plot_normalized(cm, CLASS_NAMES, os.path.join(out, 'confusion_matrix_normalized.png'), title)


def resolve_ckpt(pred):
    """--pred may be the checkpoint folder (…/best_loss) or its masks / masks_d4 folder."""
    p = os.path.normpath(pred)
    if os.path.basename(p) in ('masks', 'masks_d4'):
        return os.path.dirname(p)
    if os.path.isdir(os.path.join(p, 'masks')) or os.path.isdir(os.path.join(p, 'masks_d4')):
        return p
    return None


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', help='folder with predicted masks (or the checkpoint folder, e.g. ...\\best_loss)')
    ap.add_argument('--gt', help='folder with ground-truth masks')
    ap.add_argument('--analysis', nargs='+', metavar='KIND', default=None,
                    help="which analysis, named like the result folders: confusion, boundary2, d4, d4_boundary2, "
                         "heldout, heldout_boundary2, d4_heldout, d4_heldout_boundary2 (the 'confusion_' prefix "
                         "is optional); several at once; or 'all' = every confusion* folder already next to masks")
    ap.add_argument('--heldout', nargs='+', default=None, metavar='ID',
                    help="held-out image ids for the heldout analyses (default: from results/<stage>/config.yaml)")
    ap.add_argument('--redraw', nargs='+', metavar='DIR',
                    help='redraw mode: re-plot every confusion* folder below DIR(s) from its counts CSV')
    ap.add_argument('--name', default=None, help='redraw mode: experiment name for the titles (default: detected)')
    ap.add_argument('--dry-run', action='store_true', help='redraw / --analysis: only list what would be done')
    ap.add_argument('--out', default=None,
                    help='output folder (one analysis); with several analyses, the parent of one folder per '
                         'analysis. Default with --analysis: <checkpoint>\\<confusion_...>, else confusion_output')
    ap.add_argument('--pred-suffix', default='', help="suffix to strip from prediction names, e.g. '_pred'")
    ap.add_argument('--gt-suffix', default='')
    ap.add_argument('--title', default=None)
    ap.add_argument('--strict-size', action='store_true',
                    help='stop if a prediction and its ground truth differ in size (used by the queue evaluation)')
    ap.add_argument('--ignore-boundary', type=int, default=0,
                    help='exclude pixels within N px of any ground-truth class boundary '
                         '(separates edge/annotation errors from real misclassification)')
    a = ap.parse_args()
    if a.redraw:
        return redraw(a.redraw, a.name, a.dry_run)
    if not (a.pred and a.gt):
        ap.error('give --pred and --gt (compute from masks) or --redraw DIR (re-plot saved counts)')

    # ---- plain call, exactly as before (used by scripts/evaluate_experiment.py) ----
    if not a.analysis:
        return compute(a.pred, a.gt, a.out or 'confusion_output', a.title or 'Confusion Matrix (Normalized)',
                       a.pred_suffix, a.gt_suffix, a.ignore_boundary, strict_size=a.strict_size)

    # ---- --analysis: reproduce the result folders ----
    ckpt = resolve_ckpt(a.pred)
    if a.analysis == ['all']:
        if not ckpt:
            raise SystemExit("--analysis all needs --pred to be a checkpoint folder or its masks folder")
        kinds = sorted(d for d in os.listdir(ckpt)
                       if os.path.isdir(os.path.join(ckpt, d)) and d.startswith('confusion') and KIND_RE.match(d))
        if not kinds:
            raise SystemExit(f"No confusion* folders in {ckpt}")
    else:
        kinds = a.analysis
    jobs = [parse_kind(k) for k in kinds]
    held = None
    if any(h for _, h, _ in jobs):
        held = a.heldout or (heldout_from_config(ckpt) if ckpt else None)
        if not held:
            raise SystemExit("heldout analysis: give --heldout ID ... (no held-out list found in "
                             "results/<stage>/config.yaml)")
        print(f"held-out images: {held}")
    sfx = a.pred_suffix or ('_mask' if ckpt else '')
    for d4, heldout, b in jobs:
        folder = kind_folder(d4, heldout, b)
        if ckpt:
            pred = os.path.join(ckpt, 'masks_d4' if d4 else 'masks')
            if a.pred and os.path.normpath(a.pred) not in (ckpt, pred) and \
                    os.path.basename(os.path.normpath(a.pred)) not in ('masks', 'masks_d4'):
                pred = a.pred
        else:
            pred = a.pred
        if not os.path.isdir(pred):
            print(f"\n=== {folder}: SKIPPED, no {pred}")
            continue
        if a.out:
            out = a.out if len(jobs) == 1 else os.path.join(a.out, folder)
        else:
            out = os.path.join(ckpt, folder) if ckpt else os.path.join('confusion_output', folder)
        title = a.title or default_title(ckpt, d4, heldout, b)
        print(f"\n=== {folder}\n    pred  {pred}\n    out   {out}\n    title {title}")
        if a.dry_run:
            continue
        compute(pred, a.gt, out, title, sfx, a.gt_suffix, b, d4=d4,
                only_ids=set(held) if heldout else None, strict_size=a.strict_size)


if __name__ == '__main__':
    main()
