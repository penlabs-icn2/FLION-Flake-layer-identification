# scripts/generate_dataset.py
"""Create a synthetic dataset only (no training).
Usage (from repo root):
  python scripts/generate_dataset.py                        # config/default.yaml
  python scripts/generate_dataset.py --stage finetune       # staged config: one stage's dataset
  python scripts/generate_dataset.py other.yaml
  python scripts/generate_dataset.py resolved.yaml --out data/run1 --split --no-upload --workers 6
With a staged config (`experiment:` + `stages:` blocks) --stage is required;
the dataset lands in the same folder run_pipeline would use for that stage.
The remote queue (scripts/remote_queue.py) uses the last form on the GPU machine."""
import os
import sys
import argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.factory import build_optics_variants, load_config
from synthetic_gen.generator import generate_dataset
from scripts.stages import is_staged, resolve_stage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config', nargs='?', default="config/default.yaml")
    ap.add_argument('--stage', default=None, help='stage name (staged configs only)')
    ap.add_argument('--out', default=None, help='output folder (default: generator.output_dir)')
    ap.add_argument('--split', action='store_true', help='also split train/val (split block of the config)')
    ap.add_argument('--no-upload', action='store_true', help='do not upload to the remote machine')
    ap.add_argument('--workers', type=int, default=None, help='generation processes (default generator.workers)')
    args = ap.parse_args()
    print(f"Config: {args.config}")
    config = load_config(args.config)
    if is_staged(config):
        if not args.stage:
            sys.exit(f"Staged config: pass --stage one of {list(config['stages'])}")
        config = resolve_stage(config, args.stage)
        print(f"Stage: {args.stage}")
    if args.out:
        config['generator']['output_dir'] = args.out

    workers = args.workers if args.workers is not None else config['generator'].get('workers', 1)
    n_variants = config['generator'].get('n_optics_variants', 12)
    layer_to_RGB_variants = build_optics_variants(config, n_variants=n_variants) if (workers or 1) <= 1 else None

    out_root = config['generator']['output_dir']
    n_patches = config['generator']['n_patches']
    generate_dataset(layer_to_RGB_variants, config, out_root, n_patches, config_path=args.config,
                     workers=workers)
    if args.split:
        from scripts.split_dataset import split_dataset
        sp = config.get('split', {})
        split_dataset(out_root, sp.get('val_ratio', 0.2), sp.get('random_seed', 42))
    if not args.no_upload:
        from scripts.remote_utils import upload_to_remote
        upload_to_remote(config)


if __name__ == "__main__":
    main()
