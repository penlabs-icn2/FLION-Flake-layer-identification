#!/usr/bin/env python3
"""Evaluate a finished experiment: real-image inference, confusion matrices and
confusion animations, all in ONE organized folder.

Runs on the remote GPU machine right after training (remote_queue.py calls it),
but works on any machine that has the experiment folder:

    python scripts/evaluate_experiment.py --exp-dir <remote_root>\\<exp> --images <dir> --gt <dir>

Output (inside the experiment folder, also zipped as results_<exp>.zip for the PC):

    results\\
      summary.csv                 one row per stage x checkpoint x boundary setting
      eval_errors.txt             only if a step failed
      <stage>\\
        best\\masks\\NNNN_mask.png          inference on the real images
        best\\confusion\\                    confusion_matrix_normalized.png/.svg, metrics.csv, ...
        best\\confusion_boundary2\\          same, ignoring 2 px around GT boundaries
        best_loss\\...                       same for the best-validation-loss checkpoint
        best_real\\...                       same for the best-on-real-tiles checkpoint (real_val on)
        animation_val.gif                    validation confusion matrix, epoch by epoch
        animation_<set>.gif                  same for extra validation sets (pretrain, real, overlap)
        training_log.csv, config.yaml        copies, so the folder is self-contained

Steps call the existing tools (scripts/inference.py, tools/confusion_matrix.py,
tools/confusion_animation.py) with the code snapshot of the job, so the
results are exactly what you would get running them by hand.
"""
import os
import re
import sys
import csv
import glob
import json
import shlex
import shutil
import zipfile
import argparse
import datetime
import subprocess

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')


def ckpt_paths(exp_dir, name, stage, checkpoints=('best', 'best_loss', 'best_real')):
    """best -> <tag>_deeplabv3_best.pth; any other X -> <tag>_deeplabv3_best_X.pth
    (best_loss; best_real only when experiment.real_val was enabled)."""
    tag = f"{name}_{stage}"
    best = os.path.join(exp_dir, f"{tag}_deeplabv3_best.pth")
    stem = os.path.splitext(best)[0]
    out = {'best': best, 'best_loss': stem + '_best_loss.pth', 'best_real': stem + '_best_real.pth'}
    out.update({ck: stem + f'_{ck}.pth' for ck in checkpoints if ck not in out})
    return out


def expects_checkpoint(stage_cfg_path, ck):
    """True if the stage was trained with an extra_val save_best set named ck[5:] (best_real -> real)."""
    try:
        import yaml
        with open(stage_cfg_path, encoding='utf-8') as f:
            c = yaml.safe_load(f) or {}
    except Exception:
        return False
    return any(e.get('save_best') and f"best_{e.get('name')}" == ck
               for e in ((c.get('training') or {}).get('extra_val') or []))


def stages_of(exp_dir, name):
    """Stages that were trained in this experiment (from its resolved configs)."""
    out = []
    for p in sorted(glob.glob(os.path.join(exp_dir, 'config', f'{name}_*.yaml'))):
        s = os.path.basename(p)[len(name) + 1:-5]
        if os.path.exists(ckpt_paths(exp_dir, name, s)['best']):
            out.append(s)
    order = {'pretrain': 0, 'finetune': 1, 'single': 2}
    return sorted(out, key=lambda s: order.get(s, 9))


def run(cmd, errors, what):
    print(f"\n----- {what}\n$ {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=CODE).returncode
    if rc != 0:
        errors.append(f"{what}: exit code {rc}")
    return rc == 0


def gt_suffix(gt_dir):
    stems = [os.path.splitext(f)[0] for f in os.listdir(gt_dir) if f.lower().endswith(IMG_EXT)]
    return '_mask' if stems and all(s.endswith('_mask') for s in stems) else ''


# The 8 rotations / mirrors of a square (dihedral group D4), as PIL transpose ops.
D4 = {'id': None, 'r90': 'ROTATE_90', 'r180': 'ROTATE_180', 'r270': 'ROTATE_270',
      'fh': 'FLIP_LEFT_RIGHT', 'fv': 'FLIP_TOP_BOTTOM', 'tr': 'TRANSPOSE', 'tv': 'TRANSVERSE'}
NAMES = ('Substrate', '1L', '2L', '3L', 'Bulk')


def make_d4_set(images, gt, out_img, out_gt):
    """Every scored real image (and its ground truth) in its 8 orientations.
    Files: <stem>__<t>.png and <stem>__<t>_mask.png. Returns the number of images used."""
    from PIL import Image
    shutil.rmtree(out_img, ignore_errors=True)
    shutil.rmtree(out_gt, ignore_errors=True)
    os.makedirs(out_img)
    os.makedirs(out_gt)
    n = 0
    for f in sorted(os.listdir(images)):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in IMG_EXT:
            continue
        g = next((os.path.join(gt, c) for c in (f"{stem}_mask.png", f"{stem}.png")
                  if os.path.exists(os.path.join(gt, c))), None)
        if g is None:
            continue
        im, gm = Image.open(os.path.join(images, f)).convert('RGB'), Image.open(g).convert('RGB')
        for t, op in D4.items():
            tr = (lambda x: x) if op is None else (lambda x, o=getattr(Image.Transpose, op): x.transpose(o))
            tr(im).save(os.path.join(out_img, f"{stem}__{t}.png"))
            tr(gm).save(os.path.join(out_gt, f"{stem}__{t}_mask.png"))     # exact pixel moves, no interpolation
        n += 1
    return n


def per_image_cms(per_image_csv):
    """per_image.csv of tools/confusion_matrix.py -> {image: 5x5 pixel-count matrix}."""
    import numpy as np
    cms = {}
    with open(per_image_csv, newline='') as f:
        for r in csv.DictReader(f):
            cm = cms.setdefault(r['image'], np.zeros((5, 5)))
            c = NAMES.index(r['true_class'])
            cm[c] = float(r['pixels']) * np.array([float(r[f'pred_{n}']) for n in NAMES])
    return cms


def miou_13(cm):
    import numpy as np
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1) - tp
    ious = [tp[c] / den[c] for c in (1, 2, 3) if cm[c].sum() > 0]      # classes present in the GT
    return float(np.mean(ious)) if ious else float('nan')


def bootstrap_ci(cms, n_boot=2000, seed=0):
    """95 % interval of mIoU 1-3 when the set of real IMAGES is resampled with replacement:
    the uncertainty that comes from having only these images."""
    import numpy as np
    keys = list(cms)
    if len(keys) < 3:
        return '', ''
    rng = np.random.default_rng(seed)
    stack = np.stack([cms[k] for k in keys])
    vals = [miou_13(stack[rng.integers(0, len(keys), len(keys))].sum(0)) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def read_metrics(path):
    out = {}
    try:
        with open(path, newline='') as f:
            for r in csv.DictReader(f):
                out[r['class']] = r
    except OSError:
        pass
    return out


def evaluate(exp_dir, name, images, gt, stages=None, checkpoints=('best', 'best_loss', 'best_real'),
             boundaries=(0, 2), animation=True, inference_args='', zip_results=True,
             zip_checkpoints=False, augment_d4=True, heldout_ids=None):
    res = os.path.join(exp_dir, 'results')
    os.makedirs(res, exist_ok=True)
    errors, rows = [], []
    py = sys.executable
    stages = stages or stages_of(exp_dir, name)
    if not stages:
        errors.append(f"no trained stage found in {exp_dir}")
    have_real = bool(images and gt and os.path.isdir(images) and os.path.isdir(gt))
    if not have_real:
        errors.append(f"real images / ground truth not found ({images} | {gt}): inference skipped")
    print(f"=== evaluation of {name}: stages {stages}, checkpoints {list(checkpoints)}", flush=True)

    for stage in stages:
        sdir = os.path.join(res, stage)
        os.makedirs(sdir, exist_ok=True)
        tag = f"{name}_{stage}"
        cfg = os.path.join(exp_dir, 'config', f'{tag}.yaml')
        for src, dst in ((cfg, 'config.yaml'), (os.path.join(exp_dir, f'training_log_{tag}.csv'), 'training_log.csv')):
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(sdir, dst))

        # ---- inference + confusion matrices on the real images ----
        for ck, path in ckpt_paths(exp_dir, name, stage, checkpoints).items():
            if ck not in checkpoints:
                continue
            if not os.path.exists(path):
                if ck in ('best', 'best_loss') or expects_checkpoint(cfg, ck):
                    errors.append(f"[{stage}] checkpoint {os.path.basename(path)} missing")
                else:                                 # best_real exists only with real_val enabled
                    print(f"[{stage}] {ck}: not trained (experiment.real_val disabled for this job), skipped",
                          flush=True)
                continue
            if not have_real:
                continue
            cdir = os.path.join(sdir, ck)
            masks = os.path.join(cdir, 'masks')
            shutil.rmtree(masks, ignore_errors=True)
            ok = run([py, os.path.join('scripts', 'inference.py'), '--input-dir', images,
                      '--output-dir', masks, '--model', path, '--config', cfg] + shlex.split(inference_args),
                     errors, f"[{stage}/{ck}] inference")
            if not ok:
                continue
            for b in boundaries:
                out = os.path.join(cdir, 'confusion' if not b else f'confusion_boundary{b}')
                ok = run([py, os.path.join('tools', 'confusion_matrix.py'), '--pred', masks, '--gt', gt,
                          '--pred-suffix', '_mask', '--gt-suffix', gt_suffix(gt), '--out', out,
                          '--ignore-boundary', str(b), '--strict-size',
                          '--title', f"{name} {stage} {ck}" + (f" (boundary {b} px ignored)" if b else '')],
                         errors, f"[{stage}/{ck}] confusion matrix, boundary {b}")
                if ok:
                    m = read_metrics(os.path.join(out, 'metrics.csv'))
                    ts = {}
                    try:
                        with open(os.path.join(exp_dir, f'val_predictions_{tag}', 'training_summary.json')) as f:
                            ts = json.load(f)
                    except (OSError, ValueError):
                        pass
                    row = {'stage': stage, 'checkpoint': ck, 'ignore_boundary_px': b,
                           'best_epoch': ts.get('best_epoch', ''), 'epochs_run': ts.get('epochs_run', ''),
                           'epochs_planned': ts.get('epochs_planned', ''),
                           'val_synth_mIoU_1-3': ts.get('best_selection_score', ''),
                           'mIoU_1-3': m.get('mIoU_1-3', {}).get('IoU', ''),
                           'mIoU_1-4': m.get('mIoU_1-4', {}).get('IoU', '')}
                    for c in ('Substrate', '1L', '2L', '3L', 'Bulk'):
                        row[f'IoU_{c}'] = m.get(c, {}).get('IoU', '')
                        row[f'recall_{c}'] = m.get(c, {}).get('recall', '')
                    lo, hi = bootstrap_ci(per_image_cms(os.path.join(out, 'per_image.csv')))
                    row.update({'eval_set': 'original', 'mIoU_1-3_ci95_low': lo, 'mIoU_1-3_ci95_high': hi})
                    rows.append(row)

                    # ---- honest score: only the real images NEVER used to pick a checkpoint ----
                    if heldout_ids:
                        hdir = os.path.join(cdir, '_heldout_masks')
                        shutil.rmtree(hdir, ignore_errors=True)
                        os.makedirs(hdir)
                        for i in heldout_ids:
                            src = os.path.join(masks, f"{i}_mask.png")
                            if os.path.exists(src):
                                shutil.copy2(src, hdir)
                        outh = os.path.join(cdir, 'confusion_heldout' if not b else f'confusion_heldout_boundary{b}')
                        okh = run([py, os.path.join('tools', 'confusion_matrix.py'), '--pred', hdir, '--gt', gt,
                                   '--pred-suffix', '_mask', '--gt-suffix', gt_suffix(gt), '--out', outh,
                                   '--ignore-boundary', str(b), '--strict-size',
                                   '--title', f"{name} {stage} {ck}, held-out images"
                                   + (f" (boundary {b} px ignored)" if b else '')],
                                  errors, f"[{stage}/{ck}] confusion matrix held-out, boundary {b}")
                        shutil.rmtree(hdir, ignore_errors=True)
                        if okh:
                            mh = read_metrics(os.path.join(outh, 'metrics.csv'))
                            lo, hi = bootstrap_ci(per_image_cms(os.path.join(outh, 'per_image.csv')))
                            rh = {**row, 'eval_set': f'heldout ({len(heldout_ids)} images)',
                                  'mIoU_1-3': mh.get('mIoU_1-3', {}).get('IoU', ''),
                                  'mIoU_1-4': mh.get('mIoU_1-4', {}).get('IoU', ''),
                                  'mIoU_1-3_ci95_low': lo, 'mIoU_1-3_ci95_high': hi}
                            for c in ('Substrate', '1L', '2L', '3L', 'Bulk'):
                                rh[f'IoU_{c}'] = mh.get(c, {}).get('IoU', '')
                                rh[f'recall_{c}'] = mh.get(c, {}).get('recall', '')
                            rows.append(rh)

            # ---- extra: the same real images in their 8 rotations / mirrors ----
            if augment_d4:
                tmp_img, tmp_gt = os.path.join(cdir, '_d4_images'), os.path.join(cdir, '_d4_gt')
                n_img = make_d4_set(images, gt, tmp_img, tmp_gt)
                masks4 = os.path.join(cdir, 'masks_d4')
                shutil.rmtree(masks4, ignore_errors=True)
                ok = n_img and run([py, os.path.join('scripts', 'inference.py'), '--input-dir', tmp_img,
                                    '--output-dir', masks4, '--model', path, '--config', cfg]
                                   + shlex.split(inference_args), errors, f"[{stage}/{ck}] inference, 8 orientations")
                for b in (boundaries if ok else []):
                    out = os.path.join(cdir, 'confusion_d4' if not b else f'confusion_d4_boundary{b}')
                    if not run([py, os.path.join('tools', 'confusion_matrix.py'), '--pred', masks4, '--gt', tmp_gt,
                                '--pred-suffix', '_mask', '--gt-suffix', '_mask', '--out', out,
                                '--ignore-boundary', str(b), '--strict-size',
                                '--title', f"{name} {stage} {ck}, 8 orientations"
                                + (f" (boundary {b} px ignored)" if b else '')],
                               errors, f"[{stage}/{ck}] confusion matrix 8 orientations, boundary {b}"):
                        continue
                    import numpy as np
                    m = read_metrics(os.path.join(out, 'metrics.csv'))
                    cms = per_image_cms(os.path.join(out, 'per_image.csv'))
                    per_t = {t: miou_13(sum(cm for k, cm in cms.items() if k.endswith(f'__{t}'))) for t in D4}
                    with open(os.path.join(out, 'per_orientation.csv'), 'w', newline='') as f:
                        w = csv.writer(f)
                        w.writerow(['orientation', 'mIoU_1-3'])
                        w.writerows([[t, round(v, 4)] for t, v in per_t.items()])
                    v = np.array(list(per_t.values()))
                    by_image = {}                   # resample ORIGINAL images (their 8 copies together)
                    for k, cm in cms.items():
                        by_image[k.split('__')[0]] = by_image.get(k.split('__')[0], 0) + cm
                    lo, hi = bootstrap_ci(by_image)
                    row = {**rows[-1], 'ignore_boundary_px': b, 'eval_set': f'd4 ({n_img} images x 8)',
                           'mIoU_1-3': m.get('mIoU_1-3', {}).get('IoU', ''),
                           'mIoU_1-4': m.get('mIoU_1-4', {}).get('IoU', ''),
                           'mIoU_1-3_ci95_low': lo, 'mIoU_1-3_ci95_high': hi,
                           'mIoU_1-3_orientation_std': round(float(np.nanstd(v)), 4),
                           'mIoU_1-3_orientation_min': round(float(np.nanmin(v)), 4),
                           'mIoU_1-3_orientation_max': round(float(np.nanmax(v)), 4)}
                    for c in ('Substrate', '1L', '2L', '3L', 'Bulk'):
                        row[f'IoU_{c}'] = m.get(c, {}).get('IoU', '')
                        row[f'recall_{c}'] = m.get(c, {}).get('recall', '')
                    rows.append(row)
                shutil.rmtree(tmp_img, ignore_errors=True)
                shutil.rmtree(tmp_gt, ignore_errors=True)

        # ---- confusion animations of the validation sets (from training's .npy) ----
        vdir = os.path.join(exp_dir, f'val_predictions_{tag}')
        if animation and os.path.isdir(vdir):
            if glob.glob(os.path.join(vdir, 'confusion_epoch*.npy')):
                run([py, os.path.join('tools', 'confusion_animation.py'), '--npy-dir', vdir,
                     '--out', os.path.join(sdir, 'animation_val.gif')], errors, f"[{stage}] animation val")
            extra = sorted({re.match(r'confusion_(.+)_epoch\d+\.npy', os.path.basename(p)).group(1)
                            for p in glob.glob(os.path.join(vdir, 'confusion_*_epoch*.npy'))})
            log_csv = os.path.join(exp_dir, f'training_log_{tag}.csv')
            for e in extra:
                cmd = [py, os.path.join('tools', 'confusion_animation.py'), '--npy-dir', vdir,
                       '--npy-name', e, '--out', os.path.join(sdir, f'animation_{e}.gif')]
                if os.path.exists(log_csv):
                    cmd += ['--csv', log_csv]
                run(cmd, errors, f"[{stage}] animation {e}")
        elif animation:
            errors.append(f"[{stage}] no {os.path.basename(vdir)} folder: animation skipped")

    if rows:
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(os.path.join(res, 'summary.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print("\n=== summary (real images)")
        for r in rows:
            ci = (f" [95% {r.get('mIoU_1-3_ci95_low')}-{r.get('mIoU_1-3_ci95_high')}]"
                  if r.get('mIoU_1-3_ci95_low') not in ('', None) else '')
            sd = (f" orient. std {r['mIoU_1-3_orientation_std']}" if 'mIoU_1-3_orientation_std' in r else '')
            print(f"  {r['stage']:9s} {r['checkpoint']:9s} {r.get('eval_set', 'original'):20s} boundary "
                  f"{r['ignore_boundary_px']}: mIoU 1-3 {float(r['mIoU_1-3'] or 'nan'):.3f}{ci}{sd} | "
                  f"1L {float(r['IoU_1L'] or 'nan'):.3f} 2L {float(r['IoU_2L'] or 'nan'):.3f} "
                  f"3L {float(r['IoU_3L'] or 'nan'):.3f}")
    err_file = os.path.join(res, 'eval_errors.txt')
    if errors:
        with open(err_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(errors) + '\n')
        print("\n=== evaluation problems:\n  " + '\n  '.join(errors))
    elif os.path.exists(err_file):
        os.remove(err_file)
    with open(os.path.join(res, 'evaluated.json'), 'w') as f:
        json.dump({'when': datetime.datetime.now().isoformat(timespec='seconds'), 'stages': stages,
                   'checkpoints': list(checkpoints), 'errors': errors}, f, indent=2)

    if zip_results:
        zpath = os.path.join(exp_dir, f'results_{name}.zip')
        tmp = zpath + '.tmp'
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
            for dirpath, _, files in os.walk(res):
                for fn in files:
                    full = os.path.join(dirpath, fn)
                    z.write(full, os.path.relpath(full, exp_dir))
            if zip_checkpoints:
                for p in glob.glob(os.path.join(exp_dir, '*.pth')) + glob.glob(os.path.join(exp_dir, '*.pth.meta.json')):
                    z.write(p, os.path.join('checkpoints', os.path.basename(p)))
        os.replace(tmp, zpath)
        print(f"\nresults: {res}\nzip for the PC: {zpath}")
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp-dir', required=True)
    ap.add_argument('--name', default=None, help='experiment name (default: folder name)')
    ap.add_argument('--images', default=None, help='real images')
    ap.add_argument('--gt', default=None, help='ground-truth masks')
    ap.add_argument('--stages', nargs='*', default=None)
    ap.add_argument('--checkpoints', nargs='*', default=['best', 'best_loss', 'best_real'])
    ap.add_argument('--heldout', nargs='*', default=None, help='ids of held-out real images')
    ap.add_argument('--boundaries', nargs='*', type=int, default=[0, 2])
    ap.add_argument('--no-animation', action='store_true')
    ap.add_argument('--inference-args', default='')
    ap.add_argument('--zip-checkpoints', action='store_true')
    ap.add_argument('--no-d4', action='store_true', help='skip the 8-orientation evaluation')
    ap.add_argument('--manifest', default=None, help='queue manifest: settings taken from its "evaluation" block')
    a = ap.parse_args()
    name = a.name or os.path.basename(os.path.normpath(a.exp_dir))
    kw = dict(images=a.images, gt=a.gt, stages=a.stages, checkpoints=a.checkpoints,
              boundaries=a.boundaries, animation=not a.no_animation, inference_args=a.inference_args,
              zip_checkpoints=a.zip_checkpoints, augment_d4=not a.no_d4, heldout_ids=a.heldout)
    if a.manifest:
        with open(a.manifest, encoding='utf-8') as f:
            ev = (json.load(f).get('evaluation') or {})
        kw.update(images=ev.get('images_dir'), gt=ev.get('gt_dir'),
                  stages=ev.get('stages') if isinstance(ev.get('stages'), list) else None,
                  checkpoints=ev.get('checkpoints', kw['checkpoints']),
                  boundaries=ev.get('ignore_boundary', kw['boundaries']),
                  animation=ev.get('animation', True), inference_args=ev.get('inference_args', ''),
                  zip_checkpoints=ev.get('pull_checkpoints', False),
                  augment_d4=ev.get('augment_d4', True), heldout_ids=ev.get('heldout_ids'))
    errors = evaluate(a.exp_dir, name, **kw)
    sys.exit(1 if errors and not os.path.exists(os.path.join(a.exp_dir, 'results', 'summary.csv')) else 0)


if __name__ == '__main__':
    main()
