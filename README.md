# <img width="48" height="48" src="FLION.png" /> Flake Layer Identification (FLION)

<!-- TODO(authors): fill in the links -->
[![Paper](https://img.shields.io/badge/paper-DOI-blue)](https://doi.org/<doi>)
[![Data](https://img.shields.io/badge/data-Zenodo-1682D4)](https://doi.org/<zenodo-doi>)
[![W&B runs](https://img.shields.io/badge/Weights_%26_Biases-training_runs-FFBE00?logo=weightsandbiases&logoColor=white)](https://forge.coreweave.com/wandb/gabydeamas-institut-catal-de-nanoci-ncia-i-nanotecnologia/FLION)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-green)](LICENSE)

**Count the layers of 2D-material flakes in optical microscope images with a neural network trained only on physically simulated images.**

Exfoliated 2D materials (graphene, hBN, MoS₂, …) are usually located by eye under an optical microscope: on a silicon wafer with a thin SiO₂ layer, a flake one atom thick is visible because it changes the colour of the light reflected by the wafer by a few percent. Telling 1, 2 and 3 layers apart this way is slow and error-prone. Confirming the count with Raman spectroscopy or AFM is slower still.

This repository automates it. A segmentation network (DeepLabV3+) labels every pixel of a microscope image as **substrate, 1 layer, 2 layers, 3 layers or bulk (4+ layers)**. The network never needs hand-labelled training images. Instead, the repository:

1. **simulates** the colour of a flake of N layers with thin-film optics, using the refractive indices of the materials, the camera's spectral response and the lamp's spectrum;
2. **renders** thousands of synthetic microscope patches with random flakes, overlaps, tape residue, dust, blur, uneven illumination and camera noise, together with perfect pixel labels;
3. **trains** the network on those patches;
4. **evaluates** it on a small set of real images whose layer numbers were confirmed by Raman spectroscopy.

<!-- TODO(authors): add a figure, e.g. docs/overview.png: real crop -> synthetic patch -> predicted mask -->

---

## Contents

- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data and trained models](#data-and-trained-models)
- [Quick start (one machine)](#quick-start-one-machine)
- [Reproducing the results of the paper](#reproducing-the-results-of-the-paper)
- [Training runs on Weights & Biases](#training-runs-on-weights--biases)
- [The configuration file](#the-configuration-file)
- [Generating synthetic data](#generating-synthetic-data)
- [Training](#training)
- [Inference on real images](#inference-on-real-images)
- [Evaluation: confusion matrices and animations](#evaluation-confusion-matrices-and-animations)
- [Calibrating the colours against real images](#calibrating-the-colours-against-real-images)
- [Training on a remote GPU machine: the queue](#training-on-a-remote-gpu-machine-the-queue)
- [Using another material or microscope](#using-another-material-or-microscope)
- [Tips for experiments](#tips-for-experiments)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Contributing](#contributing) · [Citing](#citing) · [License](#license)

---

## How it works

### 1. Why can you see a single atomic layer?

The wafer is a stack: **air / flake / SiO₂ / Si**. Light reflects at every interface, and the reflected waves interfere. For the right oxide thickness (~90 nm or ~285 nm for graphene), adding a flake shifts that interference enough to change the reflected colour. The **optical contrast** of a flake of N layers in each camera channel *c* is

```
C_c(N) = (I_c(substrate) − I_c(flake, N)) / I_c(substrate)
```

For graphene on ~285 nm SiO₂ this is about 6–7 % per layer in the green channel and much less in red and blue. The network learns to read these small colour differences, which is why **getting the simulated colours right matters more than anything else in this project.**

### 2. From physics to pixels

```mermaid
flowchart LR
    A["Refractive indices n,k<br/>(physics/refractive_index)"] --> B["Transfer-matrix reflectance<br/>R(λ, N)  (physics/)"]
    L["Lamp spectrum<br/>(blackbody, T)"] --> C
    S["Camera R,G,B sensitivities<br/>(camera/spectral_sensitivity)"] --> C
    B --> C["Integrate over λ → raw RGB<br/>calibration matrix, flare, exposure<br/>(camera/colour.py)"]
    C --> D["Colour of N layers<br/>layer_to_RGB(N)"]
    D --> E["Synthetic patches + masks<br/>(synthetic_gen/)"]
    E --> F["Train DeepLabV3+<br/>(models/train_v6_deeplab.py)"]
    F --> G["Inference on real images<br/>(scripts/inference.py)"]
    R["Raman-labelled real images"] --> H
    G --> H["Confusion matrix, IoU<br/>(scripts/evaluate_experiment.py)"]
```

- **`physics/`** computes the reflectance spectrum R(λ) of the stack for N layers using the transfer-matrix method. Graphene uses the monolayer n,k for few layers, blended towards graphite for thick flakes.
- **`camera/colour.py`** integrates *lamp spectrum × reflectance × camera sensitivity* over wavelength for each channel. It then applies a 3×3 calibration matrix, a stray-light ("flare") factor and an exposure that puts the bare substrate at a fixed grey level. The result is a function `layer_to_RGB(N)` that gives the 8-bit colour of N layers.
- **`synthetic_gen/`** draws random polygonal flakes with those colours. Overlapping flakes add their layers: a 1L flake on a 2L flake gives a 3L region with the 3L colour and the 3L label. The renderer then adds the effects a real microscope image has, in physical order:
  1. **scene**: flakes, tape residue, dust;
  2. **illumination**: vignetting and uneven lighting;
  3. **optics**: defocus blur;
  4. **sensor**: shot noise and read noise, correlated between channels like a real colour camera.

### 3. Substrate normalization: the bridge between synthetic and real

Real images differ in brightness and white balance from day to day. Before an image reaches the network, both at training time and at inference time, its **substrate colour is measured and scaled to a fixed target colour** (`camera/normalize.py`). Flake/substrate *ratios* are preserved, so the network only has to learn contrasts, not absolute colours. The target is stored with every trained model (`<model>.pth.meta.json`), so inference always uses the same one the model was trained with.

### 4. Classes and mask format

| Class id | Meaning | Colour in mask images |
|---|---|---|
| 0 | substrate | black `(0,0,0)` |
| 1 | 1 layer | red `(255,0,0)` |
| 2 | 2 layers | green `(0,255,0)` |
| 3 | 3 layers | blue `(0,0,255)` |
| 4 | bulk (4 or more layers) | yellow `(255,255,0)` |

Synthetic masks are saved as palette PNGs whose pixel values are the class ids. Predicted masks and ground-truth masks use the colours above. The tools accept both formats.

---

## Repository layout

```
Flake-layer-identification/
├── config/
│   ├── default.yaml            ← the one configuration file: physics, generator, training, evaluation
│   └── materials/              ← one YAML per material (n,k files, monolayer thickness)
├── physics/                    ← thin-film optics: materials, layer stacks, reflectance
│   └── refractive_index/       ← n,k data (CSV) for SiO2, Si, graphene, hBN, MoS2, WS2, WTe2 + References.txt
├── camera/                     ← spectra → RGB (colour.py), substrate normalization (normalize.py),
│                                  camera spectral sensitivities (spectral_sensitivity/)
├── shapes/                     ← random flake polygons
├── synthetic_gen/              ← patch renderer (generator.py) and image effects (augmentations.py)
├── models/
│   └── train_v6_deeplab.py     ← training script
├── scripts/
│   ├── run_local.py            ← whole experiment on one machine: generate → train → evaluate
│   ├── generate_dataset.py     ← make a synthetic dataset
│   ├── inference.py            ← segment real images with a trained model
│   ├── evaluate_experiment.py  ← inference + confusion matrices + animations for a finished run
│   ├── check_layer_contrast.py ← print the simulated colours / contrasts of 1-6 layers
│   ├── stages.py               ← multi-stage experiments (pretrain → finetune) from one config
│   ├── run_queue.py, remote_queue.py, job_spec.py   ← optional: queue of experiments on a remote GPU
│   └── run_pipeline.py, remote_utils.py             ← optional: generate here, train on a remote GPU
├── tools/                      ← analysis and calibration (confusion_matrix.py, confusion_ci.py,
│                                  confusion_animation.py, real_vs_lut.py, measure_contrast.py, ...)
├── tests/                      ← fast CPU checks (python -m pytest -q)
└── queue/                      ← job files for the remote queue (example_job.yaml.off)
```

Generated data, checkpoints and results go to `runs/` (ignored by git).

---

## Installation

Python 3.10. A CUDA GPU is needed for training; data generation, inference and the tools run on CPU (inference is slow there). Tested on Linux and Windows.

```bash
git clone <this repo>
cd Flake-layer-identification

# exact versions used for the paper
conda env create -f environment.yml
conda activate flion_env

# or with pip (Python 3.10)
pip install -r requirements.txt
```

On Windows the PyPI `torch` wheel is CPU-only: install the CUDA build as shown at the top of `environment.yml`. Check the installation with `python -m pytest -q` (about 10 s, CPU only; needs `pytest`).

The first training run downloads the ImageNet weights of the EfficientNet-B4 encoder (internet access needed once).

**Weights & Biases.** The training script logs to [W&B](https://wandb.ai). `scripts/run_local.py` runs W&B offline by default, so no account is needed; use `--wandb online` after `wandb login` to sync. When calling the training script directly, set `WANDB_MODE=offline` (or `disabled`) to run without an account.

**All commands below are run from the repository root.**

---

## Data and trained models

<!-- TODO(authors): fill in the DOIs / links below before publication. -->

| What | Where | Used for |
|---|---|---|
| Real optical images with Raman-confirmed layer maps (test set) | *(Zenodo DOI)* → unpack to `data/real/images/` and `data/real/ground_truth/` | evaluation, `experiment.real_val` |
| Trained model of the paper (`*.pth` + `.pth.meta.json`) | *(GitHub release / Zenodo DOI)* | inference without training |

The synthetic training data is not distributed: `scripts/run_local.py` generates it from `config/default.yaml`. Generation is deliberately not seeded, so every run draws a new set of synthetic images; runs on different datasets give the same performance within the run-to-run spread.

Ground-truth masks are RGB PNGs in the colours of the class table below, named `NNNN_mask.png` or `NNNN.png` for the image `NNNN.png`.

---

## Quick start (one machine)

**1. Check the simulated colours.**

```bash
python scripts/check_layer_contrast.py
```

This prints the RGB colour and contrast of 1–6 layers for the physics in `config/default.yaml`. For graphene you should see a few percent of contrast per layer, largest in green (1L ≈ 7 % in G).

**2. Smoke test of the whole pipeline** (a few minutes on a GPU):

```bash
python scripts/run_local.py --name smoke --n-patches 400 --epochs 3 --stages single
```

`scripts/run_local.py` resolves the config of every stage, generates and splits the synthetic data, trains, and, if real images are available, evaluates on them. Everything goes into `runs/<name>/`:

```
runs/smoke/
  config/smoke_single.yaml                      exact config of the stage (what was run)
  synthetic_data_smoke_single/                  images/, masks/, masks_overlap/, val/, dataset_meta.json
  smoke_single_deeplabv3_best.pth (+ .meta.json, _best_loss.pth)
  training_log_smoke_single.csv, val_predictions_smoke_single/
  results/                                      evaluation on real images (see below)
  run_local.log
```

Open a few synthetic images next to their masks to see what the network learns from.

**3. Full two-stage run with evaluation on the real test set:**

```bash
python scripts/run_local.py --name my_run --images data/real/images --gt data/real/ground_truth
```

`--dry-run` prints the plan and writes the resolved configs without running anything. Other options: `--stages`, `--workers`, `--batch-size` (see `--help`).

**4. Segment your own images** with a trained checkpoint:

```bash
python scripts/inference.py --model runs/my_run/my_run_finetune_deeplabv3_best.pth \
    --input-dir path/to/real_images --output-dir predictions/
```

This writes one coloured mask per image (`NNNN_mask.png`). Keep the `.pth.meta.json` next to the checkpoint: it holds the substrate colour the images are normalized to.

---

## Reproducing the results of the paper

<!-- TODO(authors): state which experiment / stage / checkpoint gives the numbers of the paper
     (e.g. "single stage, 32 000 patches, batch 16, 90 epochs, checkpoint best_loss") and the
     exact command, e.g. a dedicated config/paper.yaml. -->

1. Install the environment in `environment.yml` and download the real test set (see [Data and trained models](#data-and-trained-models)).
2. Run the experiment of the paper:
   ```bash
   python scripts/run_local.py config/default.yaml --name paper --images data/real/images --gt data/real/ground_truth
   ```
3. Compare `runs/paper/results/summary.csv` (mIoU over 1–3 layers with a 95 % bootstrap interval over images) with the paper.

**Randomness.** Neither the generator nor the training is seeded: each run trains on a newly generated synthetic dataset. This is intentional, since the result should not depend on one particular set of synthetic images. Expect your numbers to agree with the paper within the run-to-run spread, not digit for digit; see "Know your noise floor" below. The training curves of our own runs are on W&B (see [Training runs on Weights & Biases](#training-runs-on-weights--biases)).

---

## Training runs on Weights & Biases

<!-- TODO(authors): replace <entity> / <project> / <report> with the real links once the project is public. -->

[![W&B runs](https://img.shields.io/badge/Weights_%26_Biases-training_runs-FFBE00?logo=weightsandbiases&logoColor=white)](https://wandb.ai/<entity>/<project>)

The training runs of the paper (loss and IoU curves, per-epoch confusion matrices, real-image validation, configs and model checkpoints as W&B artifacts) are public at:

- **Project:** https://wandb.ai/<entity>/<project>
- **Report with the runs discussed in the paper:** https://wandb.ai/<entity>/<project>/reports/<report>
- **Individual runs** (the run path is `<entity>/<project>/<run_id>`):

| Run | Stage | Data | In the paper |
|---|---|---|---|
| [<name>](https://wandb.ai/<entity>/<project>/runs/<run_id>) | single | 32 000 patches | Fig. … |

You can also rebuild the confusion-matrix animation of any of these runs from W&B (needs a W&B login):

```bash
python tools/confusion_animation.py --run https://wandb.ai/<entity>/<project>/runs/<run_id>
```

Your own runs go to the project named in `experiment.wandb_project` of your account (or stay offline, see [Installation](#installation)).

---

## The configuration file

`config/default.yaml` holds everything. Its blocks:

| Block | What it controls |
|---|---|
| `wl`, `substrate`, `flake`, `camera`, `illuminant` | **Physics**: wavelength grid, oxide thickness, material, camera response, lamp temperature, calibration. These define the colours of every layer. |
| `generator` | **Synthetic images**: patch size, number and size of flakes, layer mix, image effects (residue, blur, noise, illumination), normalization. |
| `training` | **Network training**: batch size, losses, colour augmentation (shared by all stages). |
| `experiment` | **Run identity**: name, output folder (`local_root`), remote folder, W&B project, real validation images. |
| `stages` | **What differs per training stage**: e.g. `pretrain` (no overlaps), `finetune` (with overlaps, from the pretrain), `single` (one stage, random overlaps). |
| `evaluation` | **What happens after training**: inference on real images, confusion matrices, animations, where results go. |
| `remote`, `split` | Remote machine (host, user, training command; only for the remote queue) and train/validation split. |

Settings outside `stages:` are shared. Each stage lists only what it changes, typically the number of patches, the overlap fraction and the learning-rate schedule. `scripts/stages.py` merges the two into one complete config per stage. Physics cannot be overridden per stage, because all stages must share the same colours and the same normalization target.

### Generator settings worth knowing

| Key | Meaning |
|---|---|
| `n_patches`, `patch_size` | dataset size and patch side (384 px) |
| `layer_distribution` | relative frequency of 1L / 2L / 3L / bulk flakes |
| `bulk_layer_range`, `bulk_thin_range`, `bulk_thin_fraction` | which physical thicknesses the bulk class covers, and how often thin bulk (4–7L, the colours next to 3L) appears |
| `size_range`, `size_sampling`, `aspect_ratio_range`, `edge_jitter` | flake size and shape |
| `overlap_fraction`, `overlap_pairs_per_patch`, `overlap_isolate_rest` | how many patches contain stacked flakes, and how many stacks |
| `tape_residue`, `dust` | sample-surface artefacts (labels unchanged) |
| `realistic_vignette`, `local_brightness` | uneven illumination |
| `tilt_blur_min/max` | defocus blur (σ in px) |
| `photons_per_pixel`, `sensor_noise_std`, `noise_channel_corr` | camera noise |
| `substrate_normalize` | normalize every patch exactly like inference does |
| `n_optics_variants` | number of colour tables with slightly different oxide thickness / lamp temperature |
| `workers` | parallel generation processes |

Effects not listed in `default.yaml` (folds, cracks, edge darkening, …) are switched off by default because they were not visible in our real images. They remain available in `synthetic_gen/augmentations.py`.

---

## Generating synthetic data

```bash
# one stage of the staged config
python scripts/generate_dataset.py --stage pretrain --out runs/data/pretrain --split --no-upload

# a resolved stage config (as written by run_local.py)
python scripts/generate_dataset.py runs/my_run/config/my_run_finetune.yaml --out runs/data/finetune \
    --split --no-upload --workers 6
```

Generation takes about 0.2 s per patch per CPU core. Every patch is normalized to the target substrate colour, and patches where normalization would fail (substrate hidden by a large flake, too many clipped pixels) are regenerated. The dataset folder contains:

```
images/NNNNN.png          RGB patch
masks/NNNNN.png           class ids 0–4 (palette PNG)
masks_overlap/NNNNN.png   255 where two or more flakes are stacked (for overlap-only metrics)
val/...                   the same for the validation split
dataset_meta.json         normalization target, optics, generator settings, statistics
config_used.yaml          the exact config
```

---

## Training

`models/train_v6_deeplab.py` trains a DeepLabV3+ with an EfficientNet-B4 encoder (via `segmentation_models_pytorch`).

- **Losses:** Dice + cross-entropy + focal, plus penalties for isolated substrate pixels inside flakes and for small islands. Class weights come from the pixel counts, with a cap on the bulk class.
- **Augmentation:** flips, 90° rotations and a *substrate-aware* colour augmentation. That augmentation scales contrast around the substrate colour, adds per-channel gains and a smooth illumination field, all in linear sRGB. It mimics the calibration and normalization errors expected on real images without breaking the physics.
- **Checkpoint selection:** the best mean IoU over classes 1–3 (the few-layer classes), plus a separate best-validation-loss checkpoint (`_best_loss.pth`).
- **Logs:** per-epoch CSV, confusion matrix per epoch (`val_predictions_*/confusion_epochNNN.npy`), W&B.
- **Direct use:** `python models/train_v6_deeplab.py --config <resolved stage config>`, run from the folder that contains the dataset (relative paths in the config are relative to the working directory).
- **Starting from a checkpoint:** set `training.model.pretrained: true` and `pretrained_path`. This is done automatically for the `finetune` stage.

### Two-stage vs one-stage training

| Stage | Data | Starts from |
|---|---|---|
| `pretrain` | isolated flakes only | ImageNet weights |
| `finetune` | half the patches with stacked flakes | best `pretrain` checkpoint |
| `single` | all flakes may overlap by chance | ImageNet weights |

Choose with `experiment.run: [pretrain, finetune]` or `[single]`, or `--stages` on the command line.

---

## Inference on real images

```bash
python scripts/inference.py --model <ckpt.pth> --input-dir <images> --output-dir <out> \
    [--gt-dir <ground_truth>]      # also print IoU and a confusion matrix
    [--no-tta]                     # disable test-time augmentation (faster)
    [--min-area 30]                # drop isolated predicted flakes smaller than 30 px
    [--refine-sub]                 # second pass with a substrate estimate from the first prediction
    [--scale 0.5]                  # predict at a different scale (diagnostic for flake size)
```

Large images are processed in overlapping 384 px windows whose probabilities are averaged. The substrate normalization target is read from `<ckpt>.pth.meta.json`, so it always matches the model's training data.

---

## Evaluation: confusion matrices and animations

**One command evaluates a finished experiment folder:**

```bash
python scripts/evaluate_experiment.py --exp-dir <folder with checkpoints and logs> \
    --images <real images> --gt <ground-truth masks>
```

For every trained stage and for both checkpoints (best IoU and best loss), it produces:

```
results/
  summary.csv                    mIoU 1–3, IoU and recall per class, for every stage × checkpoint
  <stage>/
    best/masks/                  predicted masks of the real images
    best/confusion/              confusion matrix (PNG/SVG), metrics.csv, per_image.csv
    best/confusion_boundary2/    same, ignoring 2 px around ground-truth edges
    best_loss/...
    animation_val.gif            validation confusion matrix epoch by epoch
    training_log.csv, config.yaml
```

The two evaluation tools can also be used on their own:

- `tools/confusion_matrix.py --pred <masks> --gt <gt> --out <dir> [--ignore-boundary 2]` builds a confusion matrix from any two folders of masks.
- `tools/confusion_animation.py --npy-dir <val_predictions_folder>` (or `--run <W&B run>`) animates the confusion matrix over the epochs.

**Reading the confusion matrix.** Rows are the true class and columns the predicted class, and each row sums to 1. A strong `1L → 2L` cell usually means the simulated 1L/2L contrasts don't match the real ones; see the next section. Comparing `confusion` with `confusion_boundary2` separates errors at flake edges (often annotation or blur) from errors inside flakes.

---

## Calibrating the colours against real images

The network can only be as good as the simulated colours. With a few real images whose layer numbers are known (from Raman), the simulation can be fitted to them:

1. **Measure real contrasts:** `tools/measure_contrast.py --img <real images> --mask <ground truth> --out contrast.csv`.
2. **Fit the optics:** fit the *effective* oxide thickness (`substrate.d_sio2_nm`), the stray-light factor (`camera.flare_k`) and, optionally, a regularized 3×3 colour matrix (`camera.calibration_matrix`) so that the simulated per-layer contrasts match the measured ones. <!-- TODO(authors): tools/optics_calibration.py, used for the values in default.yaml, is not in this repository yet. -->
3. **Check:** `tools/real_vs_lut.py --images <real> --gt <gt>` reports, for every labelled real region, which simulated layer number it looks like (e.g. "GT 1L looks like synthetic 1.3L"). If real regions fall between simulated layers, fix the calibration before tuning the training.
4. **Fine-tune a single layer:** `flake.layer_contrast_correction` scales the contrast of individual layers (e.g. `1: 1.10`) when the fit is close but not exact.

**Making ground truth.** Ground-truth masks come from Raman maps of the same flakes, aligned with the optical images. <!-- TODO(authors): the Raman labelling tools are not part of this repository; describe the procedure or link it. -->

---

## Training on a remote GPU machine: the queue

If training runs on a separate GPU workstation reachable by SSH, the queue runs a list of experiments unattended, for example over a weekend.

**How it works.** The PC only sends small *job files*. The GPU machine generates each dataset itself, trains, evaluates, deletes the generated images and starts the next job. Results are copied back to the PC the next time you run any queue command. Once the jobs are sent, the PC can be switched off.

**Requirements.**
- An SSH server on the GPU machine (Windows OpenSSH works).
- Key-based login from the PC.
- The same Python packages installed on the GPU machine.

Set these in `config/default.yaml`:
- `remote.host`, `remote.user`, `remote.train_command`;
- `experiment.remote_root` and `experiment.local_root`;
- `evaluation.local_results`;
- `experiment.real_val` (images on the PC; copied to the remote).

The remote side assumes a Windows machine (PowerShell, `schtasks`); on a single machine use `scripts/run_local.py` instead.

**A job file** (`queue/01_my_run.yaml`) contains only what differs from `default.yaml`:

```yaml
name: 1006_2stage_bs16          # required, unique: becomes folder, checkpoint and W&B names
run: pretrain+finetune          # or: single
batch_size: 16
pretrain: {patches: 16000, lr: 1.2e-4, epochs: 60}
finetune: {patches: 8000, lr: 3.0e-5, epochs: 30}
```

Every key is checked against `default.yaml` and the code. A typo is an error with a suggestion, not a silently ignored setting.

**Commands** (`python -m scripts.run_queue <command>`):

| Command | What it does |
|---|---|
| `dry-run` | show the merged plan of every job file; nothing is sent |
| `push` | send all `queue/*.yaml` in file-name order and start the runner |
| `watch` | live log of the running job (Ctrl+C stops watching, not training) |
| `status` | running / pending / done / failed jobs; restarts the runner after a reboot |
| `stop` / `resume` | stop after the current job / continue |
| `kill` | stop the current job now |
| `cancel NAME` | remove a pending job |
| `evaluate NAME` | re-run the evaluation of a finished experiment |
| `pull` | download new results to the PC |
| `autopull on` | hourly automatic download (Windows scheduled task) |
| `check` | Python packages, GPU, CPUs and free disk on the GPU machine |

**Starting the runner on Windows.** Keeping a process alive after SSH logs out can be restricted on Windows. The queue tries a detached process first, then a scheduled task. `setup-runner` registers a task with your stored password (needs the "Log on as a batch job" right). If neither works, a Remote Desktop session left *disconnected* (not signed out) also keeps the runner alive.

---

## Using another material or microscope

**Another material.**
1. Put its refractive index data in `physics/refractive_index/<Material>/`: CSV files with a wavelength column and n or k, plus a `References.txt`.
2. Write `config/materials/<material>.yaml` (examples for every format are in `config/materials/`). It holds the monolayer thickness `d_mono_nm` and one of:
   - `interpolated_bulk` (`graphene.yaml`, `hbn.yaml`): monolayer n,k blended to bulk n,k with N;
   - `layer_dependent` (`mos2.yaml`): one n,k file per layer number;
   - `nk_csv`, or `anisotropic: true` with `nk_csv_alpha` / `nk_csv_beta` (`wte2.yaml`): layer-independent n,k.
3. Point `flake.material_config` to it.
4. Recalibrate against a few real images (previous section).

**Another substrate.** Set `substrate.d_sio2_nm`. Thin-film contrast depends strongly on it, so recalibrate.

**Another camera.**
1. Replace the R/G/B sensitivity CSVs in `camera/spectral_sensitivity/`.
2. Set `illuminant.temperature_K` to your lamp's colour temperature.
3. Set `camera.output_encoding`: `linear` or `srgb`, depending on how your camera stores images.
4. Recalibrate.

**Another magnification.** Flake sizes in pixels change with magnification. Adjust `generator.size_range`, and the blur and noise ranges, to match your images.

---

## Tips for experiments

- **Judge on real images.** Synthetic validation scores are a sanity check, not the goal. A change that improves synthetic IoU but not real IoU taught the network something specific to the simulation.
- **Know your noise floor.** Run the same configuration twice: the difference between the two runs is the smallest effect you can trust.
- **Change one thing at a time** from a fixed baseline. Screen with short runs, then confirm the winner with a full one.
- **What usually matters most**, roughly in order:
  1. colour calibration and contrast augmentation;
  2. amount of data;
  3. the mix of layers, especially thin bulk next to 3L;
  4. overlap settings;
  5. losses;
  6. learning rate and batch size.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `UnicodeEncodeError: 'charmap' codec` on Windows | output redirected to a file or pipe in cp1252. Set `PYTHONUTF8=1` (`run_local.py` and the queue do this for you). |
| `wandb` asks for a login | set `WANDB_MODE=offline` (default in `run_local.py`). |
| Bulk flakes render as saturated magenta | the calibration matrix is ill-conditioned (fitted on the substrate only). Re-fit it on per-layer contrasts (see "Calibrating the colours"). |
| Many patches "regenerated" during generation | flakes too large or too many to estimate the substrate. Lower `size_range` / `max_flakes_per_patch`, or raise `max_sub_deviation`. |
| Real 1L predicted as 2L everywhere | simulated 1L contrast too low or real images normalized differently. Run `tools/real_vs_lut.py`. |
| Out of GPU memory | lower `batch_size`, or use `accum_steps`; `tools/find_max_batch.py` finds the largest batch that fits. |
| Confusion-matrix font warning | Helvetica is not installed; the figures fall back to Arial / DejaVu Sans. |

---

## Known limitations

- **Graphene on SiO₂/Si is the tested setup.** n,k data for hBN, MoS₂, WS₂ and WTe₂ and material YAMLs for hBN, MoS₂ and WTe₂ are included and load, but they have not been calibrated against real images or used to train a network.
- **The illumination is modelled at normal incidence.** The objective's numerical aperture is absorbed into an *effective* oxide thickness found by calibration, so the fitted `d_sio2_nm` can differ from the nominal wafer value.
- **The bulk class is a catch-all** for 4 or more layers; the network is not trained to count beyond 3.
- **The camera model is our microscope's** (Nikon DS-Fi2 sensitivities, lamp temperature, calibration matrix). Other setups need their own calibration.
- **Ground truth comes from Raman maps,** whose resolution (~1 µm) limits the accuracy of boundaries. Use `confusion_boundary2` to see errors inside flakes.

---

## Code authors
  
This section lists the people who wrote and maintain the code in this repository.
 
| Name | Affiliation | ORCID | Contribution to this repository |
|---|---|---|---|
| Flavius Catalin Giurgea | Catalan Institute of Nanoscience and Nanotechnology (ICN2) | [0009-0008-8119-8333](https://orcid.org/0000-0000-0000-0000) | Both authors have contributed equally |
| Gabriel de Araújo Masanti | Catalan Institute of Nanoscience and Nanotechnology (ICN2)| [0009-0007-2733-718X](https://orcid.org/0009-0007-2733-718X) | Both authors have contributed equally | 

## Contributing

Issues and pull requests are welcome, especially:

- calibrated configurations for other materials, substrates or cameras;
- small real test sets with Raman-confirmed labels;
- more tests (`tests/` covers physics, generator and configs, not training).

Please keep changes to the physics or generator behind config keys whose defaults keep the current behaviour, so existing experiments remain reproducible.

## Citing

If you use this work, please cite: <!-- TODO(authors): paper / preprint / DOI, and add a CITATION.cff -->

## License

GNU General Public License v3.0, see [LICENSE](LICENSE). The refractive-index and camera data in `physics/refractive_index/` and `camera/spectral_sensitivity/` come from the publications listed in their `References.txt` files.

## Acknowledgements

Refractive index data: see the `References.txt` file in each folder of `physics/refractive_index/`.
