#!/usr/bin/env python3
"""Run a whole experiment on ONE machine: generate -> split -> train -> evaluate.

This is the reproducible path of the repository. It needs no SSH, no second
machine and no Windows: the same steps as the remote queue (scripts/remote_queue.py),
in the same folder layout, so every other tool works on its output.

Usage (from the repository root):
  python scripts/run_local.py                                  # config/default.yaml, stages in experiment.run
  python scripts/run_local.py --stages single                  # one-stage baseline
  python scripts/run_local.py --dry-run                        # print the plan, write the resolved configs
  python scripts/run_local.py --n-patches 400 --epochs 3       # quick smoke test (minutes on a GPU)
  python scripts/run_local.py --images data/real/images --gt data/real/ground_truth
  python scripts/run_local.py other.yaml --name my_run --workers 8

Output (experiment.local_root/<name>/, e.g. runs/demo/):
  config/<name>_<stage>.yaml                 resolved config of every stage (exactly what was run)
  synthetic_data_<name>_<stage>/             generated dataset (deleted if experiment.keep_data is false)
  real_val/                                  real tiles for per-epoch validation (experiment.real_val)
  <name>_<stage>_deeplabv3_best*.pth (+ .meta.json), training_log_<name>_<stage>.csv,
  val_predictions_<name>_<stage>/            checkpoints, logs and per-epoch confusion matrices
  results/                                   evaluation on the real images (scripts/evaluate_experiment.py)
  run_local.log                              everything printed by the steps

Weights & Biases: runs offline unless --wandb online is given (or WANDB_MODE is set).
Datasets and training are not seeded (as in the paper): every run draws new
synthetic images; results agree within the run-to-run spread.
"""
import os
import sys
import glob
import shutil
import argparse
import datetime
import subprocess

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from scripts.stages import (is_staged, stage_order, resolve_stage, names_for,  # noqa: E402
                            plan, real_val_cfg, split_real_ids)


def banner(text):
    print("=" * 70 + f"\n  {text}\n" + "=" * 70, flush=True)


def dataset_complete(ds, n_patches):
    if not os.path.exists(os.path.join(ds, 'dataset_meta.json')):
        return False
    n = sum(len(glob.glob(os.path.join(ds, d, '*.png'))) for d in ('images', os.path.join('val', 'images')))
    return n >= int(n_patches)


def run(cmd, cwd, env, log):
    print(f"$ {' '.join(cmd)}\n  (in {cwd})", flush=True)
    with open(log, 'a', encoding='utf-8') as lf:
        lf.write(f"\n### {datetime.datetime.now().isoformat(timespec='seconds')}  {' '.join(cmd)}\n")
        lf.flush()
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            lf.write(line)
        return p.wait()


def apply_quick_overrides(cfg, a):
    """--n-patches / --epochs / --batch-size: for quick tests."""
    gen, hp = cfg['generator'], cfg['training']['hyperparams']
    if a.n_patches:
        gen['n_patches'] = a.n_patches
    if a.epochs:
        hp['epochs'] = a.epochs
        hp['warmup_epochs'] = min(int(hp.get('warmup_epochs', 0)), max(a.epochs - 1, 0))
    if a.batch_size:
        hp['batch_size'] = a.batch_size
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', default=os.path.join('config', 'default.yaml'))
    ap.add_argument('--stages', nargs='+', default=None, help='default: experiment.run')
    ap.add_argument('--name', default=None, help='override experiment.name')
    ap.add_argument('--root', default=None, help='override experiment.local_root')
    ap.add_argument('--dry-run', action='store_true', help='only print the plan and write the resolved configs')
    ap.add_argument('--n-patches', type=int, default=None, help='patches per stage (quick tests)')
    ap.add_argument('--epochs', type=int, default=None, help='epochs per stage (quick tests)')
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--workers', type=int, default=None, help='generation processes (default generator.workers)')
    ap.add_argument('--images', default=None, help='real images for evaluation (default evaluation.images '
                                                    'or experiment.real_val.images)')
    ap.add_argument('--gt', default=None, help='ground-truth masks of --images')
    ap.add_argument('--no-eval', action='store_true', help='skip the evaluation on real images')
    ap.add_argument('--wandb', choices=['offline', 'online', 'disabled'], default=None,
                    help='W&B mode (default: $WANDB_MODE, else offline)')
    a = ap.parse_args()

    os.chdir(REPO)                     # config paths (n,k files, camera data) are relative to the repo
    with open(a.config, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    if not is_staged(config):
        sys.exit(f"{a.config} has no `experiment:` and `stages:` blocks (see config/default.yaml)")
    exp = config['experiment']
    if a.name:
        exp['name'] = a.name
    if a.root:
        exp['local_root'] = a.root
    name = str(exp['name'])
    exp_dir = os.path.abspath(os.path.join(exp['local_root'], name))
    order = stage_order(config, a.stages)
    for s in order:
        init = (config['stages'][s] or {}).get('init_from')
        if init in config['stages'] and init not in order and not os.path.exists(
                os.path.join(exp_dir, names_for(name, init)['ckpt'])):
            sys.exit(f"stage '{s}' starts from '{init}', which is not run now and has no checkpoint in {exp_dir}")

    banner(f"EXPERIMENT {name}: stages {order}  ->  {exp_dir}")
    # plan() names the datasets under local_root; run_local keeps them inside the experiment folder
    print(plan(config, order).replace(os.path.join(exp['local_root'], 'synthetic_data_'),
                                      os.path.join(exp_dir, 'synthetic_data_')) + "\n")

    cfg_dir = os.path.join(exp_dir, 'config')
    os.makedirs(cfg_dir, exist_ok=True)
    runs = []
    for s in order:
        cfg = apply_quick_overrides(resolve_stage(config, s), a)
        n = names_for(name, s)
        cfg['generator']['output_dir'] = os.path.join(exp_dir, n['dataset'])
        path = os.path.join(cfg_dir, n['config_file'])
        with open(path, 'w', encoding='utf-8') as f:
            f.write(f"# Resolved by scripts/run_local.py from {a.config} (experiment {name}, stage {s}).\n")
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        runs.append((s, cfg, path, n))
        print(f"config: {path}")
    if a.dry_run:
        print("\n--dry-run: nothing generated or trained.")
        return

    env = dict(os.environ, PYTHONUTF8='1')
    env['WANDB_MODE'] = a.wandb or os.environ.get('WANDB_MODE', 'offline')
    env['PYTHONPATH'] = REPO + os.pathsep + env.get('PYTHONPATH', '')
    log = os.path.join(exp_dir, 'run_local.log')
    py = sys.executable
    print(f"W&B mode: {env['WANDB_MODE']} | log: {log}")

    # ---- real validation tiles (optional, experiment.real_val) ----
    rv = real_val_cfg(config)
    if rv:
        banner(f"REAL VALIDATION TILES ({rv['images']})")
        import numpy as np
        from physics.factory import create_pipeline
        from tools.make_real_val import build_real_val
        target = np.array(create_pipeline(runs[0][1])[0](0), dtype=np.float32)
        sel_ids, held_ids = split_real_ids(rv['images'], rv['gt'], rv)
        print(f"{len(sel_ids)} images select best_real, {len(held_ids)} held out: {held_ids}")
        out = os.path.join(exp_dir, rv['remote_subdir'])
        shutil.rmtree(out, ignore_errors=True)
        if build_real_val(rv['images'], rv['gt'], out, target, runs[0][1]['generator']['patch_size'], sel_ids,
                          runs[0][1]['generator'].get('substrate_estimate', 'mode'), rv['ignore_boundary']) == 0:
            sys.exit("experiment.real_val: no tiles written (check images / gt paths and file names)")

    # ---- generate + train, stage by stage ----
    for s, cfg, path, n in runs:
        ds = os.path.join(exp_dir, n['dataset'])
        n_patches = cfg['generator']['n_patches']
        if dataset_complete(ds, n_patches):
            print(f"[{s}] dataset {ds} already complete, reused")
        else:
            banner(f"[{s}] GENERATING {n_patches} patches")
            shutil.rmtree(ds, ignore_errors=True)
            cmd = [py, os.path.join('scripts', 'generate_dataset.py'), path, '--out', ds, '--split', '--no-upload']
            if a.workers:
                cmd += ['--workers', str(a.workers)]
            if run(cmd, REPO, env, log) != 0:
                sys.exit(f"[{s}] generation failed (see {log})")
        banner(f"[{s}] TRAINING")
        cmd = [py, os.path.join(REPO, 'models', 'train_v6_deeplab.py'), '--config', os.path.relpath(path, exp_dir)]
        if run(cmd, exp_dir, env, log) != 0:
            sys.exit(f"[{s}] training failed (see {log})")

    if not exp.get('keep_data', True):
        for _, _, _, n in runs:
            shutil.rmtree(os.path.join(exp_dir, n['dataset']), ignore_errors=True)

    # ---- evaluation on the real images ----
    ev = config.get('evaluation') or {}
    images = a.images or ev.get('images') or (rv or {}).get('images') or (exp.get('real_val') or {}).get('images')
    gt = a.gt or ev.get('gt') or (rv or {}).get('gt') or (exp.get('real_val') or {}).get('gt')
    if a.no_eval or not ev.get('enabled', True):
        print("\nEvaluation skipped.")
    elif not (images and gt and os.path.isdir(images) and os.path.isdir(gt)):
        print(f"\nEvaluation skipped: real images / ground truth not found ({images} | {gt}).\n"
              f"Pass --images and --gt, or run later:\n"
              f"  python scripts/evaluate_experiment.py --exp-dir {exp_dir} --images <dir> --gt <dir>")
    else:
        banner("EVALUATION ON REAL IMAGES")
        cmd = [py, os.path.join('scripts', 'evaluate_experiment.py'), '--exp-dir', exp_dir, '--name', name,
               '--images', os.path.abspath(images), '--gt', os.path.abspath(gt),
               '--stages', *order]
        cks = ev.get('checkpoints')
        if cks:
            cmd += ['--checkpoints', *cks]
        if ev.get('ignore_boundary') is not None:
            cmd += ['--boundaries', *map(str, ev['ignore_boundary'])]
        held = (exp.get('real_val') or {}).get('heldout_ids')
        if held:
            cmd += ['--heldout', *map(str, held)]
        if not ev.get('animation', True):
            cmd.append('--no-animation')
        if ev.get('inference_args'):
            cmd += ['--inference-args', ev['inference_args']]
        run(cmd, REPO, env, log)
        print(f"\nResults: {os.path.join(exp_dir, 'results', 'summary.csv')}")
    print(f"\nDone: {exp_dir}")


if __name__ == '__main__':
    main()
