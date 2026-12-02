"""Fast checks of the physics, generator and config handling (CPU, no PyTorch).
Run from the repository root:  python -m pytest -q
"""
import copy
import os

import numpy as np
import pytest
from PIL import Image

from camera.normalize import normalize_to_substrate
from physics.factory import create_pipeline, load_config
from scripts.split_dataset import split_dataset
from scripts.stages import resolve_stage, stage_order
from synthetic_gen.generator import generate_dataset

CONFIG = "config/default.yaml"


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG)


def test_graphene_contrast_grows_with_layers(config):
    layer_to_RGB = create_pipeline(config)[0]
    sub = np.array(layer_to_RGB(0), float)
    green = [(sub[1] - layer_to_RGB(L)[1]) / sub[1] for L in (1, 2, 3)]
    assert 0.03 < green[0] < 0.12                  # a few percent per layer, in green
    assert green[0] < green[1] < green[2]


@pytest.mark.parametrize("material", ["graphene", "hbn", "mos2", "wte2"])
def test_every_material_config_loads(config, material):
    cfg = copy.deepcopy(config)
    cfg['flake']['material_config'] = f"config/materials/{material}.yaml"
    cfg['flake']['layer_contrast_correction'] = None
    layer_to_RGB = create_pipeline(cfg)[0]
    assert layer_to_RGB(1) != layer_to_RGB(0)


def test_substrate_normalization_hits_target():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal([120, 130, 140], 1.0, (64, 64, 3)), 0, 255).astype(np.uint8)
    target = np.array([162, 162, 169], np.float32)
    out, _ = normalize_to_substrate(img, target, verbose=False)
    assert np.abs(np.median(out.reshape(-1, 3), 0) - target).max() <= 1.5


@pytest.mark.parametrize("stage", ["pretrain", "finetune", "single"])
def test_stages_resolve(config, stage):
    cfg = resolve_stage(config, stage)
    assert cfg['training']['data']['train_img'].endswith('images')
    assert 'stages' not in cfg
    assert stage_order(config)                   # experiment.run is valid


def test_generator_writes_valid_patches(config, tmp_path):
    from physics.factory import build_optics_variants
    cfg = resolve_stage(config, 'finetune')        # overlaps on: exercises the most code
    cfg['generator'].update(patch_size=128, n_optics_variants=2)
    variants = build_optics_variants(cfg, n_variants=2)
    out = tmp_path / "ds"
    generate_dataset(variants, cfg, str(out), n_patches=6, workers=1)
    assert (out / "dataset_meta.json").exists()
    for f in os.listdir(out / "masks"):
        m = np.array(Image.open(out / "masks" / f))
        im = np.array(Image.open(out / "images" / f))
        assert m.shape == (128, 128) and im.shape == (128, 128, 3)
        assert set(np.unique(m)) <= {0, 1, 2, 3, 4}
    split_dataset(str(out), val_ratio=0.5, seed=1)
    assert len(os.listdir(out / "val" / "images")) == 3
