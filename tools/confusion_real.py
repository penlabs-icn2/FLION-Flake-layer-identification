#!/usr/bin/env python3
"""Animate the validation confusion matrix epoch by epoch (up to the best epoch).

Left panel : row-normalised confusion matrix (rows = ground truth, columns =
             prediction; each row sums to 100 %). Colour uses a square-root scale
             so 1-5 % errors stay visible next to ~95 % diagonals.
Right panel: IoU of 1L / 2L / 3L / bulk over the epochs; the current epoch is
             marked, later epochs are faded.

Sources
  W&B (what models/train_v6_deeplab.py logs as confusion/gtI_predJ every epoch):
    python tools/confusion_animation.py --run <entity>/<project>/<run_id>
    python tools/confusion_animation.py --run https://wandb.ai/<entity>/<project>/runs/<run_id>
    python tools/confusion_animation.py --project <entity>/<project> --name 1001-finetune
  Local files written by training (raw counts, no W&B needed):
    python tools/confusion_animation.py --npy-dir val_predictions_1001_finetune [--csv training_log_1001_finetune.csv]

Options
  --prefix       'confusion/' (default, main val set), 'overlap/confusion/',
                 'pretrain/confusion/', 'real/confusion/' ... (local: --npy-name overlap|pretrain|real)
  --until        best (default) | last | <epoch number>
  --fps 4        frames per second; the last frame is held ~2 s
  --out          output path; .gif (default) or .mp4 (needs ffmpeg)
  --final-style  real (default): <out>_final.png/.svg drawn exactly like the real-image
                 confusion matrices (tools/confusion_matrix.py); anim: last animation frame
  --final-only   only (re)write <out>_final.png/.svg, no GIF (for experiments already run)

Needs: matplotlib, numpy (+ wandb for --run / --project; `wandb login` once).
"""
import os
import re
import sys
import json
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib import animation                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm   # noqa: E402

NAMES = ['sub', '1L', '2L', '3L', 'bulk']
# Reference palette (dataviz skill): light surface, text inks, sequential blue ramp, categorical slots 1-4
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SEQ = ['#fcfcfb', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']
SERIES = {1: '#2a78d6', 2: '#eb6834', 3: '#1baf7a', 4: '#eda100'}
CMAP = LinearSegmentedColormap.from_list('seq_blue', SEQ)


# ----------------------------------------------------------------------------- data
def _parse_run_path(s):
    m = re.search(r'wandb\.ai/([^/]+)/([^/]+)/runs/([^/?#]+)', s)
    return f"{m.group(1)}/{m.group(2)}/{m.group(3)}" if m else s


def load_wandb(run_path=None, project=None, name=None, prefix='confusion/', n=5):
    import wandb
    api = wandb.Api()
    if run_path:
        run = api.run(_parse_run_path(run_path))
    else:
        runs = [r for r in api.runs(project, filters={"display_name": name})]
        if not runs:
            sys.exit(f"No run named '{name}' in {project}")
        run = sorted(runs, key=lambda r: r.created_at)[-1]
        print(f"Using run {run.path} ({run.name}, created {run.created_at})")
    keys = [f"{prefix}gt{i}_pred{j}" for i in range(n) for j in range(n)]
    iou_prefix = prefix[:-len('confusion/')] if prefix.endswith('confusion/') else ''
    epochs, mats, ious = [], [], []
    for row in run.scan_history():
        if keys[0] not in row or row.get(keys[0]) is None:
            continue
        ep = row.get('epoch', row.get('_step'))
        epochs.append(int(ep))
        mats.append(np.array([[row.get(f"{prefix}gt{i}_pred{j}", np.nan) or 0.0 for j in range(n)]
                              for i in range(n)], dtype=float))
        ious.append([row.get(f"{iou_prefix}IoU_{c}", np.nan) for c in range(1, n)])
    if not mats:
        sys.exit(f"No '{prefix}gtI_predJ' values in run {run.path}")
    summary = dict(run.summary)
    best = summary.get('best_epoch')
    title = f"{run.name}  ({run.group or run.project})"
    sel = None
    if best is None:   # older runs: best = max of val_mIoU_sel / val_mIoU
        for key in ('val_mIoU_sel', 'val_mIoU'):
            vals = {int(r.get('epoch', r.get('_step'))): r[key] for r in run.scan_history(keys=['epoch', key])
                    if r.get(key) is not None}
            if vals:
                best, sel = max(vals, key=vals.get), key
                break
    return _sort(epochs, mats, ious), best, title, sel


def load_npy(npy_dir, npy_name=None, csv_path=None, n=5):
    pat = f"confusion_{npy_name}_epoch*.npy" if npy_name else "confusion_epoch*.npy"
    files = sorted(glob.glob(os.path.join(npy_dir, pat)))
    if not files:
        sys.exit(f"No {pat} in {npy_dir}")
    epochs, mats = [], []
    for f in files:
        cm = np.load(f).astype(float)
        epochs.append(int(re.search(r'epoch(\d+)', os.path.basename(f)).group(1)))
        mats.append(cm / np.maximum(cm.sum(1, keepdims=True), 1))
    # IoU per class straight from the counts (same formula as training)
    ious = []
    for f in files:
        cm = np.load(f).astype(float)
        tp = np.diag(cm)
        den = cm.sum(0) + cm.sum(1) - tp
        ious.append([tp[c] / den[c] if den[c] > 0 else np.nan for c in range(1, n)])
    best, sel = None, None
    bj = os.path.join(npy_dir, 'best_epoch.json')
    if not npy_name and os.path.exists(bj):
        best = json.load(open(bj)).get('epoch')
    elif csv_path and os.path.exists(csv_path):
        import csv
        rows = list(csv.DictReader(open(csv_path)))
        key = next((k for k in ('selection_score', 'val_mIoU_sel', 'val_mIoU') if rows and k in rows[0]), None)
        if key:
            vals = {int(r['epoch']): float(r[key]) for r in rows if r.get(key) not in (None, '')}
            best, sel = max(vals, key=vals.get), key
    return _sort(epochs, mats, ious), best, os.path.basename(os.path.normpath(npy_dir)), sel


def _sort(epochs, mats, ious):
    order = np.argsort(epochs)
    return ([epochs[i] for i in order], [mats[i] for i in order],
            np.array([ious[i] for i in order], dtype=float))


# ----------------------------------------------------------------------------- drawing
def animate(data, best, title, until='best', fps=4, out='confusion.gif', hold_s=2.0, set_name='val',
            final_style='real', final_only=False):
    epochs, mats, ious = data
    if until == 'last' or best is None:
        stop = epochs[-1]
    elif until == 'best':
        stop = best
    else:
        stop = int(until)
    idx = [i for i, e in enumerate(epochs) if e <= stop]
    if not idx:
        sys.exit(f"No epochs <= {stop}")
    frames = idx + [idx[-1]] * max(0, int(round(hold_s * fps)) - 1)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
                         'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2})
    fig = plt.figure(figsize=(11, 4.9), facecolor=SURFACE)
    axm = fig.add_axes([0.05, 0.12, 0.36, 0.72])
    axc = fig.add_axes([0.415, 0.12, 0.012, 0.72])
    axl = fig.add_axes([0.53, 0.12, 0.44, 0.72])
    for a in (axm, axl):
        a.set_facecolor(SURFACE)
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)
    n = mats[0].shape[0]

    im = axm.imshow(mats[idx[0]], cmap=CMAP, norm=norm)
    axm.set_xticks(range(n), NAMES[:n])
    axm.set_yticks(range(n), NAMES[:n])
    axm.set_xlabel('Predicted')
    axm.set_ylabel('Ground truth')
    axm.tick_params(length=0)
    for sp in axm.spines.values():
        sp.set_visible(False)
    axm.set_xticks(np.arange(-.5, n), minor=True)
    axm.set_yticks(np.arange(-.5, n), minor=True)
    axm.grid(which='minor', color=SURFACE, linewidth=2)       # 2 px surface gap between cells
    axm.tick_params(which='minor', length=0)
    texts = [[axm.text(j, i, '', ha='center', va='center', fontsize=9) for j in range(n)] for i in range(n)]
    cb = fig.colorbar(im, cax=axc)
    cb.set_ticks([0, .01, .05, .2, .5, 1])
    cb.set_ticklabels(['0', '1%', '5%', '20%', '50%', '100%'])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, colors=INK2)

    ep_all = np.array(epochs, dtype=float)
    shown = np.array(idx)
    faded, solid, dots = {}, {}, {}
    for k, c in enumerate(range(1, n)):
        y = ious[:, k]
        faded[c], = axl.plot(ep_all[shown], y[shown], color=SERIES[c], alpha=0.18, lw=2)
        solid[c], = axl.plot([], [], color=SERIES[c], lw=2, label=NAMES[c])
        dots[c], = axl.plot([], [], 'o', color=SERIES[c], ms=7, mec=SURFACE, mew=2)
    vline = axl.axvline(ep_all[idx[0]], color=INK2, lw=1, ls=':')
    lo = np.nanmin(ious[shown]) if np.isfinite(ious[shown]).any() else 0
    axl.set_ylim(max(0, lo - 0.05), 1.0)
    axl.set_xlim(ep_all[idx[0]] - 0.5, ep_all[idx[-1]] + 0.5)
    axl.set_xlabel('Epoch')
    axl.set_ylabel('IoU')
    axl.grid(axis='y', color=GRID, lw=0.8)
    for s in ('top', 'right'):
        axl.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        axl.spines[s].set_color(GRID)
    leg = axl.legend(loc='lower right', frameon=False, ncol=1)

    fig.text(0.05, 0.94, title, fontsize=12, fontweight='bold', color=INK)
    sub = fig.text(0.05, 0.895, '', fontsize=10, color=INK2)

    def draw(fi):
        i = frames[fi]
        m = mats[i]
        im.set_data(m)
        for r in range(n):
            for c in range(n):
                v = 100 * m[r, c]
                t = texts[r][c]
                t.set_text(f"{v:.1f}")
                t.set_color('#ffffff' if norm(m[r, c]) > 0.55 else INK)
        upto = [j for j in idx if j <= i]
        for k, c in enumerate(range(1, n)):
            solid[c].set_data(ep_all[upto], ious[upto, k])
            dots[c].set_data([ep_all[i]], [ious[i, k]])
            leg.get_texts()[k].set_text(f"{NAMES[c]}  {ious[i, k]:.3f}" if np.isfinite(ious[i, k]) else NAMES[c])
        vline.set_xdata([ep_all[i], ep_all[i]])
        tag = '  (best)' if best is not None and epochs[i] == best else ''
        sub.set_text(f"{set_name} set, epoch {epochs[i]}{tag}  ·  rows = ground truth, each row sums to 100 %")
        return []

    anim = None if final_only else animation.FuncAnimation(fig, draw, frames=len(frames),
                                                             interval=1000 / fps, blit=False)
    if final_only:
        pass
    elif out.lower().endswith('.mp4'):
        if not animation.writers.is_available('ffmpeg'):
            sys.exit("ffmpeg not found: use a .gif output")
        anim.save(out, writer=animation.FFMpegWriter(fps=fps, bitrate=2400), dpi=110,
                  savefig_kwargs={'facecolor': SURFACE})
    else:
        anim.save(out, writer=animation.PillowWriter(fps=fps), dpi=90,
                  savefig_kwargs={'facecolor': SURFACE})
    # static image of the last shown epoch (for slides / reports)
    png = os.path.splitext(out)[0] + '_final.png'
    i = idx[-1]
    if final_style == 'anim':
        draw(len(frames) - 1)
        fig.savefig(png, dpi=150, facecolor=SURFACE)
        plt.close(fig)
    else:
        plt.close(fig)
        tag = ' (best)' if best is not None and epochs[i] == best else ''
        name = re.sub(r'^val_predictions_', '', title)
        save_final_real_style(mats[i], png, f"{name} {set_name}, epoch {epochs[i]}{tag}")
    print(f"Saved {'' if final_only else out + ' and '}{png} "
          f"({len(idx)} epochs: {epochs[idx[0]]}..{epochs[idx[-1]]})")


def save_final_real_style(m, png, title):
    """Final matrix drawn by tools/confusion_matrix.py's own _draw(): orchid colormap,
    linear 0-1 scale, fractions with 2 decimals, Substrate..Bulk labels, PNG + SVG.
    Same function as the real-image matrices, so both figures always match."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from confusion_matrix import _draw, CLASS_NAMES
    m = np.array(m, dtype=float)
    m[m.sum(1) == 0] = np.nan            # class absent from this set -> grey '--', as for real images
    matplotlib.rcdefaults()              # drop the animation's grey ink/fonts: start from the same defaults
    _draw(m, CLASS_NAMES[:m.shape[0]], png, title, usetex=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--run', help='entity/project/run_id or the run URL')
    src.add_argument('--project', help='entity/project (use with --name)')
    src.add_argument('--npy-dir', help='local val_predictions_* folder')
    ap.add_argument('--name', help='run display name, e.g. 1001-finetune (with --project)')
    ap.add_argument('--prefix', default='confusion/')
    ap.add_argument('--npy-name', default=None, help='local extra set: overlap | pretrain | real ...')
    ap.add_argument('--csv', default=None, help='training_log_*.csv, to find the best epoch of an extra set')
    ap.add_argument('--until', default='best', help="best | last | <epoch>")
    ap.add_argument('--fps', type=float, default=3)
    ap.add_argument('--out', default=None)
    ap.add_argument('--final-style', choices=('real', 'anim'), default='real',
                    help="*_final.png: 'real' = same figure as the real-image confusion matrices "
                         "(tools/confusion_matrix.py, also writes an .svg); 'anim' = last animation frame")
    ap.add_argument('--final-only', action='store_true',
                    help='only (re)write *_final.png, skip the GIF/MP4 (fast, for existing experiments)')
    args = ap.parse_args()

    if args.npy_dir:
        data, best, title, sel = load_npy(args.npy_dir, args.npy_name, args.csv)
        set_name = args.npy_name or 'val'
    else:
        if args.project and not args.name:
            sys.exit("--project needs --name")
        data, best, title, sel = load_wandb(args.run, args.project, args.name, args.prefix)
        set_name = args.prefix[:-len('confusion/')].rstrip('/') or 'val' if args.prefix.endswith('confusion/') \
            else args.prefix
    if best is not None:
        print(f"Best epoch: {best}" + (f" (max of {sel})" if sel else " (from the run)"))
    elif args.until == 'best':
        print("Best epoch unknown: animating until the last epoch")
    safe = re.sub(r'[^A-Za-z0-9_.-]+', '_', title.split()[0])
    out = args.out or f"confusion_{safe}_{set_name}.gif"
    animate(data, best, title, args.until, args.fps, out, set_name=set_name,
            final_style=args.final_style, final_only=args.final_only)


if __name__ == '__main__':
    main()
