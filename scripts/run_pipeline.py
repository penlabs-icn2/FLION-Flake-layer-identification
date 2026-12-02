#!/usr/bin/env python3
"""
Full config-driven pipeline.

Usage (from the repo root):
  python scripts/run_pipeline.py                         # config/default.yaml, all stages in experiment.run
  python scripts/run_pipeline.py --dry-run               # only print the plan + write the resolved configs
  python scripts/run_pipeline.py --stages finetune       # only one stage (its init_from checkpoint must exist on the remote)
  python scripts/run_pipeline.py path/other.yaml
  python scripts/run_pipeline.py --no-launch             # data only (generate + split + upload)
  python scripts/run_pipeline.py --launch-only --detach  # train on data already uploaded, detached
  (scripts/run_queue.py uses the last two to queue several experiments)

--detach: the remote job is started outside the ssh session, so it keeps running
if your PC sleeps or the connection drops. Progress: status_<name>.txt and
training_<name>.log in the experiment's remote folder (run_queue.py --status reads them).

STAGED MODE (config has `experiment:` and `stages:` blocks, see scripts/stages.py):
  1. For every stage: resolve its config -> config/generated/<exp>_<stage>.yaml,
     generate its dataset (+ dataset_meta.json), split train/val, upload it.
  2. Upload the training script + all resolved configs and launch ONE remote job
     (run_<exp>.bat) that trains the stages in order. The fine-tune starts only
     if the pretrain finished without errors, from its best checkpoint.

LEGACY MODE (no `stages:` block): exactly the previous single-run behaviour.
"""
import sys
import os
import argparse
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics.factory import build_optics_variants
from synthetic_gen.generator import generate_dataset
from scripts.split_dataset import split_dataset
from scripts.remote_utils import upload_to_remote, launch_training, launch_chain
from scripts.stages import is_staged, stage_order, resolve_stage, names_for, plan, real_val_cfg

GENERATED_DIR = os.path.join("config", "generated")


def banner(text):
    print("=" * 60)
    print(f"  {text}")
    print("=" * 60)


def build_dataset(config, config_path, label=""):
    """Generate + split + upload one dataset described by `config`."""
    n_variants = config['generator'].get('n_optics_variants', 12)
    layer_to_RGB_variants = build_optics_variants(config, n_variants=n_variants)
    print(f"{label}{n_variants} optics variants: d_SiO2 {config['substrate']['d_sio2_nm']} "
          f"± {config['substrate'].get('d_sio2_variation_nm', 0)} nm, "
          f"T {config['illuminant']['temperature_K']} ± {config['illuminant'].get('temperature_variation_K', 0)} K")
    out_root = config['generator']['output_dir']
    generate_dataset(layer_to_RGB_variants, config, out_root, config['generator']['n_patches'],
                     config_path=config_path)

    split_cfg = config.get('split', {})
    if split_cfg.get('enabled', True):
        split_dataset(out_root, split_cfg.get('val_ratio', 0.2), split_cfg.get('random_seed', 42))
    else:
        print("⚠️  Split disabled.")
    upload_to_remote(config)


def build_and_upload_real_val(stage_cfg, rv):
    """Normalize + tile the real images once per experiment and upload them to
    <remote_base>\\<real_val.remote_subdir>. Same physics as every stage."""
    import copy
    import numpy as np
    from physics.factory import create_pipeline
    from tools.make_real_val import build_real_val
    from scripts.stages import split_real_ids
    target = np.array(create_pipeline(stage_cfg)[0](0), dtype=np.float32)
    sel_ids, held_ids = split_real_ids(rv['images'], rv['gt'], rv)
    print(f"[real_val] {len(sel_ids)} images select best_real, {len(held_ids)} held out")
    n = build_real_val(rv['images'], rv['gt'], rv['local_dir'], target,
                       stage_cfg['generator']['patch_size'], sel_ids,
                       stage_cfg['generator'].get('substrate_estimate', 'mode'), rv['ignore_boundary'])
    if n == 0:
        raise RuntimeError("experiment.real_val: no tiles written (check images / gt paths and names)")
    up = copy.deepcopy(stage_cfg)
    up['generator']['output_dir'] = rv['local_dir']
    up['remote']['dataset_subdir'] = rv['remote_subdir']
    up['remote']['clean_local_after_upload'] = False       # small: keep it locally
    upload_to_remote(up)
    print("✅ Real validation set ready.\n")


def run_legacy(config, config_path):
    banner("1/2  GENERATING + SPLITTING + UPLOADING DATASET")
    build_dataset(config, config_path)
    print("✅ Dataset ready.\n")
    banner("2/2  LAUNCHING TRAINING")
    launch_training(config, config_path)
    print("🏁 Pipeline finished.")


def run_staged(config, config_path, stages_arg, dry_run, launch=True, data=True, detach=False):
    """Returns the remote process id when launched with detach=True, else None."""
    exp_name = str(config['experiment']['name'])
    order = stage_order(config, stages_arg)
    all_stages = list(config['stages'].keys())

    banner(f"EXPERIMENT {exp_name}: stages {order}")
    print(plan(config, order))
    print()

    # A stage that starts from another stage which is NOT run now relies on
    # files left on the remote by an earlier run of the same experiment.
    for s in order:
        init = (config['stages'][s] or {}).get('init_from')
        if init in all_stages and init not in order:
            print(f"ℹ️  [{s}] starts from '{init}', which is not in this run: "
                  f"{names_for(exp_name, init)['ckpt']} must already exist on the remote.")
        if init in all_stages and init in order and order.index(init) > order.index(s):
            raise ValueError(f"Stage '{s}' starts from '{init}', which runs after it.")
        for ev in (config['stages'][s] or {}).get('extra_val') or []:
            if isinstance(ev, str) and ev not in order:
                print(f"ℹ️  [{s}] extra validation on '{ev}' needs its val set on the remote "
                      f"({names_for(exp_name, ev)['dataset']}).")

    os.makedirs(GENERATED_DIR, exist_ok=True)
    runs = []
    for s in order:
        cfg = resolve_stage(config, s)
        local_cfg = os.path.join(GENERATED_DIR, names_for(exp_name, s)['config_file'])
        with open(local_cfg, 'w') as f:
            f.write(f"# AUTO-GENERATED by scripts/run_pipeline.py from {config_path} "
                    f"(experiment {exp_name}, stage {s}). Edit {config_path}, not this file.\n")
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        runs.append((s, cfg, local_cfg))
        print(f"📝 {local_cfg}")

    if dry_run:
        print("\n--dry-run: nothing generated, uploaded or launched.")
        return

    if data:
        rv = real_val_cfg(config)
        if rv:
            banner(f"REAL VALIDATION SET  ({rv['images']})")
            build_and_upload_real_val(runs[0][1], rv)

        for i, (s, cfg, local_cfg) in enumerate(runs, 1):
            banner(f"DATA {i}/{len(runs)}  [{s}]")
            build_dataset(cfg, local_cfg, label=f"[{s}] ")
            print(f"✅ [{s}] dataset ready.\n")

    if not launch:
        print("--no-launch: data ready on the remote, training not started.")
        return None
    banner(f"TRAINING  {' -> '.join(order)}  (one remote job{', detached' if detach else ''})")
    pid = launch_chain(runs, exp_name, GENERATED_DIR, detach=detach)
    print("🏁 Pipeline finished.")
    return pid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', default="config/default.yaml")
    ap.add_argument('--stages', nargs='+', default=None,
                    help='stages to run (default: experiment.run, or all stages in file order)')
    ap.add_argument('--dry-run', action='store_true',
                    help='print the plan and write config/generated/*.yaml, nothing else')
    ap.add_argument('--no-launch', action='store_true', help='generate + upload data, do not train')
    ap.add_argument('--launch-only', action='store_true', help='train on data already on the remote')
    ap.add_argument('--detach', action='store_true',
                    help='start the remote job detached from ssh (survives disconnects)')
    args = ap.parse_args()
    for s in (sys.stdout, sys.stderr):   # piped stdout on Windows is cp1252: emojis crashed the queue
        try:
            s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    if args.no_launch and args.launch_only:
        sys.exit("--no-launch and --launch-only exclude each other")

    print(f"📄 Config: {args.config}\n")
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    if is_staged(config):
        run_staged(config, args.config, args.stages, args.dry_run,
                   launch=not args.no_launch, data=not args.launch_only, detach=args.detach)
    else:
        if args.stages or args.dry_run or args.no_launch or args.launch_only or args.detach:
            sys.exit("--stages / --dry-run / --no-launch / --launch-only / --detach need "
                     "`experiment:` and `stages:` blocks in the config.")
        run_legacy(config, args.config)


if __name__ == "__main__":
    main()
