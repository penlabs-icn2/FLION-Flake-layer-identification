# scripts/split_dataset.py
"""
Split a synthetic dataset into training and validation sets.
Can be run on its own or imported by the pipeline.

Usage as a script:
  python scripts/split_dataset.py --config config/default.yaml
  python scripts/split_dataset.py --config config/default.yaml --src path/to/dataset
"""

import os
import shutil
import random
import argparse
import yaml
from tqdm import tqdm


def split_dataset(src_dir, val_ratio=0.2, seed=42):
    """
    Randomly move a fraction of the patches from src_dir/images (and
    src_dir/masks, src_dir/masks_overlap) to src_dir/val/images (val/masks, ...).
    The choice depends only on the file names and the seed.
    """
    img_dir = os.path.join(src_dir, "images")
    mask_dir = os.path.join(src_dir, "masks")
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image folder not found: {img_dir}")

    random.seed(seed)
    files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith('.png')])
    random.shuffle(files)
    val_count = max(1, int(val_ratio * len(files)))

    dst_img = os.path.join(src_dir, "val", "images")
    dst_mask = os.path.join(src_dir, "val", "masks")
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_mask, exist_ok=True)

    # Optional per-patch side folders (e.g. masks_overlap) move with their patch
    extra = [d for d in ("masks_overlap",) if os.path.isdir(os.path.join(src_dir, d))]
    for d in extra:
        os.makedirs(os.path.join(src_dir, "val", d), exist_ok=True)

    for f in tqdm(files[:val_count], desc="Moving to validation"):
        shutil.move(os.path.join(img_dir, f), os.path.join(dst_img, f))
        shutil.move(os.path.join(mask_dir, f), os.path.join(dst_mask, f))
        for d in extra:
            src = os.path.join(src_dir, d, f)
            if os.path.exists(src):
                shutil.move(src, os.path.join(src_dir, "val", d, f))

    print(f"{val_count} patches moved to validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split a dataset into train/val")
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--src", help="dataset root folder (overrides generator.output_dir)")
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    split_cfg = config.get('split', {})
    val_ratio = split_cfg.get('val_ratio', 0.2)
    seed = split_cfg.get('random_seed', 42)

    src_dir = args.src if args.src else config['generator']['output_dir']

    split_dataset(src_dir, val_ratio, seed)
