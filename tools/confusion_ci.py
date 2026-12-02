# tools/confusion_ci.py
"""
Bootstrap confidence intervals for every entry of the row-normalised confusion
matrices written by tools/confusion_matrix.py, plus IoU / precision / recall per
class and mIoU 1-3.

Why a bootstrap over IMAGES and not a binomial error on pixels: neighbouring
pixels are not independent (errors come as whole regions), so pixel-count
errors are far too small. The independent units are images (or flakes), so the
set of images is resampled with replacement; each resample is pooled and
row-normalised exactly like the figure of confusion_matrix.py.

  * D4 folders (keys <stem>__<orientation>): the 8 orientations of one image are
    resampled together (same rule as bootstrap_ci in scripts/evaluate_experiment.py).
  * --groups CSV (columns: image,group): several images of the same flake / chip
    are resampled together. Image names are the stems in per_image.csv.
  * Central values come from confusion_matrix_counts.csv (exact counts); the
    per-image matrices come from per_image.csv (fractions rounded to 4 decimals,
    negligible for the intervals).

Reads, in every confusion* folder found below the given folders:
    per_image.csv, confusion_matrix_counts.csv
Writes, in the same folder:
    confusion_matrix_ci.csv          true, predicted, percent, ci_low, ci_high, n_images_true_class
    metrics_ci.csv                   IoU / precision / recall per class + mIoU 1-3 (1-4), with 95 % CI
    confusion_matrix_normalized_ci.png / .svg   same figure, interval under each percentage

Usage:
  python tools/confusion_ci.py <exp_dir or confusion folder> [more ...] [--B 5000] [--groups flakes.csv]
  python tools/confusion_ci.py "...\\results\\single\\best_loss" --B 10000 --level 95
"""
import os
import sys
import csv
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import confusion_matrix as cmx                                  # noqa: E402  (same folder)

NAMES = cmx.CLASS_NAMES
NC = len(NAMES)


# ---------------------------------------------------------------------- inputs
def read_per_image(path):
    """per_image.csv -> {image key: NC x NC pixel-count matrix} (same as evaluate_experiment.per_image_cms)."""
    cms = {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            cm = cms.setdefault(r['image'], np.zeros((NC, NC)))
            c = NAMES.index(r['true_class'])
            cm[c] = float(r['pixels']) * np.array([float(r[f'pred_{n}']) for n in NAMES])
    return cms


def read_groups(path):
    if not path:
        return {}
    with open(path, newline='') as f:
        return {r['image'].strip(): r['group'].strip() for r in csv.DictReader(f)}


def cluster(cms, groups):
    """Sum per-image matrices into independent units: D4 copies of one image, then --groups."""
    units, members = {}, {}
    for k, cm in cms.items():
        stem = k.split('__')[0]
        g = groups.get(stem, stem)
        units[g] = units.get(g, 0) + cm
        members.setdefault(g, set()).add(stem)
    return units, members


# ---------------------------------------------------------------------- statistics
def row_norm(cm):
    rows = cm.sum(-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(rows > 0, cm / rows, np.nan)


def metrics(cm):
    """IoU, precision, recall per class + mIoU 1-3 / 1-4 (classes absent from the GT left out,
    as in confusion_matrix.py and evaluate_experiment.miou_13)."""
    iou, prec, rec = cmx.metrics_from_cm(cm)
    present = cm.sum(1) > 0
    iou = np.where(present, iou, np.nan)
    rec = np.where(present, rec, np.nan)
    m13 = [iou[c] for c in (1, 2, 3) if present[c]]
    m14 = [iou[c] for c in (1, 2, 3, 4) if present[c]]
    return iou, prec, rec, (np.mean(m13) if m13 else np.nan), (np.mean(m14) if m14 else np.nan)


def bootstrap(units, B, level, seed):
    M = np.stack(list(units.values()))                 # (U, NC, NC)
    U = len(M)
    rng = np.random.default_rng(seed)
    entries = np.empty((B, NC, NC))
    mets = np.empty((B, 3 * NC + 2))
    for b in range(B):
        cm = M[rng.integers(0, U, U)].sum(0)
        entries[b] = row_norm(cm)
        iou, prec, rec, m13, m14 = metrics(cm)
        mets[b] = np.concatenate([iou, prec, rec, [m13, m14]])
    a = (100 - level) / 2
    with np.errstate(all='ignore'), _quiet():
        e_lo, e_hi = np.nanpercentile(entries, [a, 100 - a], axis=0)
        m_lo, m_hi = np.nanpercentile(mets, [a, 100 - a], axis=0)
    missing = np.isnan(entries[:, :, 0]).mean(0)       # fraction of resamples without that true class
    return e_lo, e_hi, m_lo, m_hi, missing


class _quiet:
    """Silence 'All-NaN slice' warnings for classes that never appear."""
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter('ignore', RuntimeWarning)

    def __exit__(self, *exc):
        self._w.__exit__(*exc)


# ---------------------------------------------------------------------- figure
def draw(cm_pct, lo, hi, labels, png_path, title, level):
    """confusion_matrix._draw with the interval written under each percentage."""
    import matplotlib.colors as mcolors
    plt = cmx.setup_style(False)
    shades = ['#fdf2fa', '#f9d8ef', '#f0b3e2', '#e08ad2', '#c55fc0', '#8e3b8e']
    cmap = mcolors.LinearSegmentedColormap.from_list('orchid_cmap', shades, N=256)
    cmap.set_bad('#eeeeee')
    fig, ax = plt.subplots(figsize=(8, 6))
    try:
        im = ax.imshow(np.ma.masked_invalid(cm_pct), cmap=cmap, interpolation='nearest', vmin=0, vmax=1)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('True', fontsize=12)
        ax.set_title(title, fontsize=14, pad=15)
        ax.set_xticks(range(NC))
        ax.set_yticks(range(NC))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10)
        thresh = np.nanmax(cm_pct) / 2.
        for i in range(NC):
            for j in range(NC):
                v = cm_pct[i, j]
                if np.isnan(v):
                    ax.text(j, i, '--', ha='center', va='center', color='grey')
                    continue
                col = 'white' if v > thresh else 'black'
                ax.text(j, i - 0.1, f'{100 * v:.1f}', ha='center', va='center', color=col)
                if not np.isnan(lo[i, j]):
                    ax.text(j, i + 0.22, f'[{100 * lo[i, j]:.1f}, {100 * hi[i, j]:.1f}]',
                            ha='center', va='center', color=col, fontsize=7)
        cb = plt.colorbar(im, ax=ax)
        cb.set_ticks([0, .2, .4, .6, .8, 1])
        cb.set_ticklabels(['0', '20', '40', '60', '80', '100'])
        ax.text(1.0, -0.12, f'{level:g} % bootstrap intervals over images', transform=ax.transAxes,
                ha='right', va='top', fontsize=8, color='grey')
        plt.tight_layout()
        plt.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.savefig(os.path.splitext(png_path)[0] + '.svg', bbox_inches='tight')
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------- one folder
def process(cdir, B, level, seed, groups, figure=True):
    cms = read_per_image(os.path.join(cdir, 'per_image.csv'))
    units, members = cluster(cms, groups)
    names, cm = cmx.read_counts(os.path.join(cdir, cmx.COUNTS_CSV))
    if list(names) != NAMES:
        raise SystemExit(f"{cdir}: unexpected class names {names}")
    pooled = np.stack(list(units.values())).sum(0)
    if np.abs(pooled - cm).max() > 1e-3 * max(cm.sum(1).max(), 1) + 1:
        print(f"  WARNING {cdir}: per_image.csv does not add up to the counts CSV (stale files?)")

    pct = row_norm(cm.astype(float))
    e_lo, e_hi, m_lo, m_hi, missing = bootstrap(units, B, level, seed)
    n_units = [sum(1 for u in units.values() if u[c].sum() > 0) for c in range(NC)]

    with open(os.path.join(cdir, 'confusion_matrix_ci.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['true', 'predicted', 'percent', f'ci{level:g}_low', f'ci{level:g}_high',
                    'n_units_with_true_class', 'true_class_absent_in_resamples'])
        for i in range(NC):
            for j in range(NC):
                w.writerow([NAMES[i], NAMES[j]] + [_r(100 * x) for x in (pct[i, j], e_lo[i, j], e_hi[i, j])]
                           + [n_units[i], round(float(missing[i]), 4)])

    iou, prec, rec, m13, m14 = metrics(cm.astype(float))
    point = np.concatenate([iou, prec, rec, [m13, m14]])
    with open(os.path.join(cdir, 'metrics_ci.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'class', 'value', f'ci{level:g}_low', f'ci{level:g}_high', 'n_units_with_true_class'])
        for k, metric in enumerate(('IoU', 'precision', 'recall')):
            for c in range(NC):
                i = k * NC + c
                w.writerow([metric, NAMES[c], _r(point[i], 4), _r(m_lo[i], 4), _r(m_hi[i], 4), n_units[c]])
        w.writerow(['mIoU_1-3', '', _r(point[-2], 4), _r(m_lo[-2], 4), _r(m_hi[-2], 4), ''])
        w.writerow(['mIoU_1-4', '', _r(point[-1], 4), _r(m_lo[-1], 4), _r(m_hi[-1], 4), ''])

    n_img = len({k.split('__')[0] for k in cms})
    print(f"{cdir}\n  {len(cms)} masks, {n_img} images, {len(units)} independent units, B = {B}")
    print(f"  mIoU 1-3 = {point[-2]:.3f}  [{m_lo[-2]:.3f}, {m_hi[-2]:.3f}]")
    print('  recall   ' + '   '.join(f"{NAMES[c]} {100 * pct[c, c]:.1f} [{100 * e_lo[c, c]:.1f}, {100 * e_hi[c, c]:.1f}]"
                                     f" (n={n_units[c]})" for c in range(NC) if n_units[c]))
    few = [NAMES[c] for c in range(NC) if 0 < n_units[c] < 10]
    if few:
        print(f"  NOTE: {', '.join(few)} appear in < 10 independent units: intervals are rough "
              f"(percentile bootstrap undercovers with few clusters)")

    if figure:
        title = cmx._redraw_title(cdir)
        labels = [cmx.PLOT_LABELS[i] for i in range(NC)]
        draw(pct, e_lo, e_hi, labels, os.path.join(cdir, 'confusion_matrix_normalized_ci.png'), title, level)


def _r(x, nd=2):
    return '' if x is None or not np.isfinite(x) else round(float(x), nd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+', help='confusion folder(s), or any folder above them (searched recursively)')
    ap.add_argument('--B', type=int, default=5000, help='bootstrap resamples (default 5000)')
    ap.add_argument('--level', type=float, default=95, help='confidence level in %% (default 95)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--groups', default=None,
                    help='CSV with columns image,group: images of the same flake/chip resampled together')
    ap.add_argument('--no-figure', action='store_true')
    a = ap.parse_args()

    groups = read_groups(a.groups)
    found = sorted({d for r in a.dirs for d, _, files in os.walk(r)
                    if 'per_image.csv' in files and cmx.COUNTS_CSV in files
                    and os.path.basename(d).startswith('confusion')}
                   | {os.path.normpath(r) for r in a.dirs
                      if os.path.isfile(os.path.join(r, 'per_image.csv'))
                      and os.path.isfile(os.path.join(r, cmx.COUNTS_CSV))})
    if not found:
        raise SystemExit(f"No folder with per_image.csv + {cmx.COUNTS_CSV} under {a.dirs}")
    for cdir in found:
        process(cdir, a.B, a.level, a.seed, groups, figure=not a.no_figure)
        print()


if __name__ == '__main__':
    main()
