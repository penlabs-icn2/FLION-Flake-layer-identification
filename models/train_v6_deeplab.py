# models/train_v6_deeplab.py
"""Train a DeepLabV3+ (EfficientNet-B4 encoder) for 5-class layer segmentation
(0 substrate, 1-3 layers, 4 bulk) on synthetic patches.

Usage (normally called by scripts/run_local.py or the remote queue, with a
resolved stage config written by scripts/stages.py):
    python models/train_v6_deeplab.py --config <resolved stage config>.yaml

Relative data/output paths in the config are relative to the working directory.

Training
  * losses: Dice + cross-entropy (class weights 1/sqrt(pixel count), bulk weight
    capped by hyperparams.bulk_weight_cap) + focal + a penalty for substrate
    predicted inside flakes / isolated islands (substrate_island_penalty);
    optional extra cross-entropy on stacked-flake pixels (overlap_loss_weight);
  * augmentation: flips, 90 degree rotations and substrate_aware_colour_aug
    (contrast gain around the substrate, per-channel gain, smooth illumination
    field, all in linear sRGB);
  * AdamW, linear warm-up then cosine decay; with training.model.pretrained the
    encoder gets lr/5 and the starting model is evaluated at epoch 0;
  * an EMA copy of the weights (decay 0.999) is what is validated and saved;
  * runs are not seeded: every run sees a different random order and augmentation.

Validation and checkpoints (every epoch)
  * confusion matrix on the synthetic validation set -> IoU / recall / precision;
    also restricted to stacked-flake pixels when masks_overlap/ exists;
  * training.extra_val: other validation sets (e.g. the no-overlap set during the
    fine-tune, real Raman-labelled tiles); select: false sets are logged only;
  * <save_path>: best mIoU over hyperparams.select_classes
    (select_on: primary = main val set, mean = mean over val + selecting extra sets);
    <stem>_best_loss.pth: lowest validation loss;
    <stem>_best_<name>.pth: best on an extra set with save_best: true (real images);
  * every checkpoint gets <ckpt>.meta.json (dataset_meta.json of the training
    data, incl. the substrate-normalization target, + run information);
  * optional early stopping (hyperparams.early_stop*).

Outputs: CSV log (training.output.log_file), per-epoch confusion matrices and
final predictions in training.output.val_pred_dir, Weights & Biases run
(set WANDB_MODE=offline or disabled to run without a W&B account).
"""

import os, csv
import numpy as np
from PIL import Image
import torch
from torch import nn, optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm
from torch.amp import GradScaler, autocast
import argparse
import yaml
import wandb
import json
import time


# -------------------------------
# Dataset and colour augmentation
# -------------------------------
def substrate_aware_colour_aug(img, mask, contrast_sigma=0.05, wb_sigma=0.04,
                               field_strength=0.03, max_dev=2.5):
    """Colour augmentation that keeps the physics of substrate normalization.
    img: 3xHxW in [0,1] (sRGB), mask: HxW long. Draws are truncated normals.
      1) contrast gain around the substrate (calibration mismatch), mostly a
         common magnitude + a smaller per-channel part -> keep it SMALL;
      2) per-channel multiplicative gain of the whole image (residual error of
         the substrate normalization; flake/substrate ratios are preserved);
      3) smooth low-frequency illumination field.
    2) and 3) keep the substrate from being one exact colour, so the net cannot
    learn "substrate = target colour, everything far from it = bulk"."""
    def tn(*shape):
        return torch.randn(*shape).clamp(-max_dev, max_dev)

    lin = torch.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    sub_px = lin[:, mask == 0]
    if sub_px.shape[1] < 100:                      # (almost) no substrate in the patch
        sub_px = lin.reshape(3, -1)
    sub = sub_px.median(dim=1).values[:, None, None]

    if contrast_sigma > 0:
        g = 1.0 + tn(1, 1, 1) * contrast_sigma + tn(3, 1, 1) * contrast_sigma / 3
        lin = sub + (lin - sub) * g
    if wb_sigma > 0:
        lin = lin * (1.0 + tn(3, 1, 1) * wb_sigma)
    if field_strength > 0:
        H, W = lin.shape[1:]
        field = F.interpolate(tn(1, 1, 4, 4) * field_strength, size=(H, W),
                              mode='bicubic', align_corners=False)[0]
        lin = lin * (1.0 + field)
    lin = lin.clamp(min=0)
    out = torch.where(lin <= 0.0031308, 12.92 * lin,
                      1.055 * lin.clamp(min=1e-8) ** (1 / 2.4) - 0.055)
    return out.clamp(0, 1)


class FlakeDataset(Dataset):
    """Returns (image, mask, overlap_mask). overlap_mask (bool) comes from the
    sibling folder masks_overlap/ written by the generator; all False if absent
    (old datasets, real images)."""
    def __init__(self, img_dir, mask_dir, num_classes=5, augment=False, colour_aug=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith('.png')])
        self.num_classes = num_classes
        self.augment = augment
        self.colour_aug = colour_aug or {}      # kwargs for substrate_aware_colour_aug
        ov_dir = os.path.join(os.path.dirname(os.path.normpath(mask_dir)), 'masks_overlap')
        self.ov_dir = ov_dir if os.path.isdir(ov_dir) else None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.files[idx])
        img = np.array(Image.open(img_path).convert('RGB')).astype(np.float32) / 255.0
        mask_path = os.path.join(self.mask_dir, self.files[idx])
        mask = np.array(Image.open(mask_path)).astype(np.int64)

        ov_path = os.path.join(self.ov_dir, self.files[idx]) if self.ov_dir else None
        if ov_path and os.path.exists(ov_path):
            ov = np.array(Image.open(ov_path)) > 0
        else:
            ov = np.zeros(mask.shape, dtype=bool)

        img = torch.from_numpy(img).permute(2, 0, 1)   # C×H×W
        mask = torch.from_numpy(mask)
        ov = torch.from_numpy(ov)

        if self.augment:
            if torch.rand(1) < 0.5:
                img = torch.flip(img, [2])
                mask = torch.flip(mask, [1])
                ov = torch.flip(ov, [1])
            k = torch.randint(0, 4, (1,)).item()
            if k > 0:
                img = torch.rot90(img, k, [1, 2])
                mask = torch.rot90(mask, k, [0, 1])
                ov = torch.rot90(ov, k, [0, 1])
            img = substrate_aware_colour_aug(img, mask, **self.colour_aug)

        return img, mask, ov


def compute_class_weights(mask_dir, num_classes, bulk_class=4, bulk_weight_cap=1.0):
    """1/sqrt(pixel count), read straight from the mask files (no augmentation).
    Bulk weight capped at bulk_weight_cap × min(weight of classes 1..bulk_class-1),
    so ambiguous pixels are not pushed towards the rarest class (bulk)."""
    counts = np.zeros(num_classes, dtype=np.int64)
    for f in tqdm(sorted(os.listdir(mask_dir)), desc="Counting pixels"):
        if f.lower().endswith('.png'):
            m = np.array(Image.open(os.path.join(mask_dir, f)))
            counts += np.bincount(m.ravel(), minlength=num_classes)[:num_classes]
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    if bulk_weight_cap is not None and 0 < bulk_class < num_classes and bulk_class > 1:
        w[bulk_class] = min(w[bulk_class], bulk_weight_cap * w[1:bulk_class].min())
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float), counts


def metrics_from_confusion(cm):
    """cm[gt, pred] -> per-class IoU, recall, precision (numpy arrays)."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    gt = cm.sum(1)
    pr = cm.sum(0)
    iou = np.where(gt + pr - tp > 0, tp / np.maximum(gt + pr - tp, 1), 0.0)
    rec = np.where(gt > 0, tp / np.maximum(gt, 1), 0.0)
    prec = np.where(pr > 0, tp / np.maximum(pr, 1), 0.0)
    return iou, rec, prec


IGNORE_LABEL = 255     # tools/make_real_val.py: pixels that are not scored


def save_best_score(cm, classes):
    """mIoU over `classes` with the formula of tools/confusion_matrix.py (the confusion
    matrices of evaluate_experiment.py): pooled confusion matrix, classes with no GT and
    no predicted pixel left out of the mean. NaN if none of them occurs."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1) - tp
    vals = [tp[c] / den[c] for c in classes if den[c] > 0]
    return float(np.mean(vals)) if vals else float('nan')


def classes_label(classes):
    c = sorted(int(x) for x in classes)
    return f"{c[0]}-{c[-1]}" if c == list(range(c[0], c[-1] + 1)) else '+'.join(map(str, c))


def find_dataset_meta(img_dir):
    """dataset_meta.json lives in the dataset root (parent of images/ or of val/images/)."""
    d = os.path.abspath(img_dir)
    for _ in range(3):
        d = os.path.dirname(d)
        p = os.path.join(d, 'dataset_meta.json')
        if os.path.exists(p):
            return p
    return None


def save_checkpoint(model_state, path, meta, extra):
    torch.save(model_state, path)
    m = dict(meta or {})
    m['checkpoint'] = {**extra, 'path': os.path.basename(path)}
    with open(path + '.meta.json', 'w') as f:
        json.dump(m, f, indent=2)


def substrate_island_penalty(logits, masks,
                             interior_kernel=5,
                             island_kernel=7,
                             boundary_weight=1.0,
                             island_weight=2.0,
                             eps=1e-6):
    probs  = torch.softmax(logits, dim=1)
    p_sub  = probs[:, 0:1].clamp(min=eps, max=1 - eps)
    non_sub = (masks > 0).float().unsqueeze(1)

    # --- soft interior weight ---
    box = torch.ones((1, 1, interior_kernel, interior_kernel),
                     device=masks.device) / (interior_kernel ** 2)
    interior_w = non_sub * F.conv2d(non_sub, box, padding=interior_kernel // 2)

    # --- island score (prediction-driven) ---
    p_sub_wide = F.avg_pool2d(p_sub, island_kernel, stride=1, padding=island_kernel // 2)
    island_score = p_sub * (1.0 - p_sub_wide)

    # --- log-shaped base penalty for confident mistakes ---
    log_pen = -torch.log(1.0 - p_sub)

    weighted = non_sub * (
        boundary_weight * interior_w * log_pen +
        island_weight   * island_score
    )
    denom = (non_sub * (boundary_weight + island_weight)).sum() + eps
    return weighted.sum() / denom


def _resolve_pretrained_path(p):
    """
    Robustly resolve a pretrained checkpoint path across local and remote runs.

    Order of attempts:
      1. `p` as-is (after %VAR% expansion) — works when running locally with
         an absolute path in the YAML.
      2. `os.path.basename(p)` inside the script's own directory — works when
         the checkpoint was uploaded next to the training script on the remote.
      3. `os.path.basename(p)` inside the current working directory — same idea,
         but for the case where the script is invoked from another dir.

    Returns the resolved path (str), or None if nothing is found.
    """
    if p is None:
        return None

    p_expanded = os.path.expandvars(p)
    if os.path.exists(p_expanded):
        return p_expanded

    basename = os.path.basename(p_expanded.replace('\\', '/'))
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cwd = os.getcwd()

    for candidate in (
        os.path.join(script_dir, basename),
        os.path.join(cwd, basename),
    ):
        if os.path.exists(candidate):
            print(f"[pretrained] '{p_expanded}' not found; using '{candidate}'.")
            return candidate

    return None


@torch.no_grad()
def evaluate(net, loader, loss_fn, num_classes, device, auroc_metric=None, auroc_px=20000,
             keep_preds=False, keep_masks=False, amp=False):
    """One pass over a validation loader. Returns loss, confusion matrix, per-class
    IoU / recall / precision, optional AUROC, and (optionally) uint8 predictions."""
    net.eval()
    total_loss, n_batches = 0.0, 0
    confusion = torch.zeros(num_classes * num_classes, dtype=torch.int64, device=device)
    confusion_ov = torch.zeros(num_classes * num_classes, dtype=torch.int64, device=device)
    preds_list, masks_list = [], []
    if auroc_metric is not None:
        auroc_metric.reset()

    for imgs, masks, ovs in loader:
        imgs, masks, ovs = imgs.to(device), masks.to(device), ovs.to(device)
        # IGNORE_LABEL (real tiles only: GT boundary band, tile overlap, padding) is
        # left out of the confusion matrix; the loss sees it as substrate (logged only).
        # Synthetic masks never contain it: their metrics are unchanged.
        valid = masks != IGNORE_LABEL
        masks = torch.where(valid, masks, torch.zeros_like(masks))
        with autocast(device_type='cuda', enabled=bool(amp and device.type == 'cuda')):
            logits = net(imgs)
            loss, _ = loss_fn(logits, masks)
        logits = logits.float()
        preds = logits.argmax(dim=1)      # no overlap term: val_loss stays comparable across stages
        total_loss += loss.item()
        n_batches += 1
        valid_flat = valid.reshape(-1)
        idx = (masks.reshape(-1) * num_classes + preds.reshape(-1))[valid_flat]
        confusion += torch.bincount(idx, minlength=num_classes * num_classes)
        ov_flat = (ovs & valid).reshape(-1)[valid_flat]
        if ov_flat.any():
            confusion_ov += torch.bincount(idx[ov_flat], minlength=num_classes * num_classes)
        if auroc_metric is not None:
            probs = torch.softmax(logits.float(), dim=1).permute(0, 2, 3, 1).reshape(-1, num_classes)
            tgt = masks.reshape(-1)
            sel = torch.randperm(tgt.numel(), device=device)[:min(auroc_px, tgt.numel())]
            auroc_metric.update(probs[sel], tgt[sel])
        if keep_preds:      # uint8 on CPU: ~0.15 MB per 384x384 patch
            preds_list.append(preds.to(torch.uint8).cpu().numpy())
        if keep_masks:
            masks_list.append(masks.to(torch.uint8).cpu().numpy())

    cm = confusion.view(num_classes, num_classes).cpu().numpy()
    iou, rec, prec = metrics_from_confusion(cm)
    out = {'loss': total_loss / max(n_batches, 1), 'cm': cm, 'iou': iou, 'rec': rec, 'prec': prec,
           'auc': auroc_metric.compute().cpu().numpy() if auroc_metric is not None else None}
    cm_ov = confusion_ov.view(num_classes, num_classes).cpu().numpy()
    if cm_ov.sum() > 0:
        # Only pixels where >= 2 flakes are stacked (GT classes there are 2L, 3L or bulk)
        out['cm_ov'] = cm_ov
        out['iou_ov'], out['rec_ov'], out['prec_ov'] = metrics_from_confusion(cm_ov)
    if keep_preds:
        out['preds'] = np.concatenate([p.reshape(-1) for p in preds_list])
    if keep_masks:
        out['masks'] = np.concatenate([m.reshape(-1) for m in masks_list])
    return out


def metric_dict(res, num_classes, select_classes, prefix=""):
    """Flat metric dict for CSV / W&B. prefix '' keeps the historical key names."""
    iou, rec, prec = res['iou'], res['rec'], res['prec']
    d = {f'{prefix}val_loss': res['loss'],
         f'{prefix}val_mIoU': float(np.mean(iou[1:])),
         f'{prefix}val_mIoU_sel': float(np.mean(iou[select_classes]))}
    d.update({f'{prefix}IoU_{c}': float(iou[c]) for c in range(1, num_classes)})
    d[f'{prefix}avg_recall'] = float(np.mean(rec[1:]))
    d.update({f'{prefix}Recall_{c}': float(rec[c]) for c in range(1, num_classes)})
    d[f'{prefix}avg_precision'] = float(np.mean(prec[1:]))
    d.update({f'{prefix}Precision_{c}': float(prec[c]) for c in range(1, num_classes)})
    if res['auc'] is not None:
        d[f'{prefix}AUC_macro'] = float(np.mean(res['auc']))
        d.update({f'{prefix}AUC_{c}': float(res['auc'][c]) for c in range(num_classes)})
    return d


def overlap_metric_dict(res, num_classes, prefix="overlap/"):
    """Metrics on overlap pixels only. mIoU over the classes present there (2L, 3L, bulk)."""
    if 'cm_ov' not in res:
        return {}
    cm = res['cm_ov']
    present = [c for c in range(1, num_classes) if cm[c].sum() > 0]
    d = {f'{prefix}pixel_acc': float(np.trace(cm) / max(cm.sum(), 1)),
         f'{prefix}mIoU': float(np.mean([res['iou_ov'][c] for c in present])) if present else 0.0,
         f'{prefix}n_pixels': int(cm.sum())}
    for c in present:
        d[f'{prefix}IoU_{c}'] = float(res['iou_ov'][c])
        d[f'{prefix}Recall_{c}'] = float(res['rec_ov'][c])
    return d


def confusion_dict(cm, prefix="confusion/"):
    rows = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    n = cm.shape[0]
    return {f"{prefix}gt{i}_pred{j}": float(rows[i, j]) for i in range(n) for j in range(n)}


def local_path(p):
    """Resolved configs use Windows separators (they are written for a Windows
    GPU machine). On POSIX systems turn them into '/' so the same config works."""
    if p is None or os.sep == '\\':
        return p
    return str(p).replace('\\', '/')


def read_parent_meta(pretrained_path):
    p = pretrained_path + '.meta.json'
    if os.path.exists(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception as e:
            print(f"[warn] could not read {p}: {e}")
    return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/default.yaml')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        full_cfg = yaml.safe_load(f)

    cfg = full_cfg['training']   # extract only the training part

    TRAIN_IMG = local_path(cfg['data']['train_img'])
    TRAIN_MASK = local_path(cfg['data']['train_mask'])
    VAL_IMG   = local_path(cfg['data']['val_img'])
    VAL_MASK  = local_path(cfg['data']['val_mask'])

    NUM_CLASSES = cfg['model']['num_classes']
    SAVE_PATH   = local_path(cfg['model']['save_path'])

    # --------------------------------------------------------------
    # Pretrained control, all driven from the YAML:
    #   training.model.pretrained      : bool  (default False)
    #   training.model.pretrained_path : str   (required if pretrained: true)
    # When True: differential LR (encoder = decoder / 5), differentiated warmup
    # and an epoch-0 evaluation of the starting model.
    # --------------------------------------------------------------
    USE_PRETRAINED  = cfg['model'].get('pretrained', False)
    PRETRAINED_PATH = local_path(cfg['model'].get('pretrained_path', None))

    if USE_PRETRAINED and not PRETRAINED_PATH:
        raise ValueError(
            "training.model.pretrained is True but "
            "training.model.pretrained_path is missing in the YAML."
        )

    HP = cfg['hyperparams']
    BATCH_SIZE = HP['batch_size']
    LR         = HP['lr']
    WARMUP_EPOCHS = HP['warmup_epochs']
    START_LR   = HP['start_lr']
    EPOCHS     = HP['epochs']
    W_INTERIOR = HP.get('w_interior', 0.05)
    INTERIOR_KERNEL = HP.get('interior_kernel', 3)
    ISLAND_KERNEL = HP.get('island_kernel', 7)
    BOUNDARY_WEIGHT = HP.get('boundary_weight', 1.0)
    ISLAND_WEIGHT = HP.get('island_weight', 2.0)
    COLOUR_AUG = dict(contrast_sigma=HP.get('contrast_sigma', 0.05),
                      wb_sigma=HP.get('wb_sigma', 0.04),
                      field_strength=HP.get('field_strength', 0.03))
    SELECT_CLASSES = HP.get('select_classes', [1, 2, 3])
    SELECT_ON = HP.get('select_on', 'primary')          # 'primary' | 'mean'
    BULK_WEIGHT_CAP = HP.get('bulk_weight_cap', 1.0)
    LOG_AUROC = HP.get('log_auroc', True)
    AUROC_PX = HP.get('auroc_pixels_per_batch', 20000)
    NUM_WORKERS = HP.get('num_workers', 0)
    ACCUM_STEPS = max(1, int(HP.get('accum_steps', 1)))
    AMP_EVAL = bool(HP.get('amp_eval', True))
    EVAL_BEFORE = USE_PRETRAINED and HP.get('eval_before_training', True)
    EXTRA_VAL = [{**ev, 'img': local_path(ev['img']), 'mask': local_path(ev['mask'])}
                 for ev in (cfg.get('extra_val') or [])]

    W_OVERLAP = float(HP.get('overlap_loss_weight', 0.0) or 0.0)
    if SELECT_ON not in ('primary', 'mean'):
        raise ValueError("hyperparams.select_on must be 'primary' or 'mean'")
    # ---- Early stopping (for quick screening runs; off by default) ----
    # Plateau = the selection score (same one that picks the best checkpoint) has not
    # improved by more than early_stop_min_delta for early_stop_patience epochs.
    # Then the LR is annealed linearly to ~0 over early_stop_anneal epochs (so every
    # run ends converged and runs stay comparable) and training stops.
    EARLY_STOP = bool(HP.get('early_stop', False))
    ES_PATIENCE = int(HP.get('early_stop_patience', 6))
    ES_MIN_DELTA = float(HP.get('early_stop_min_delta', 0.003))
    ES_MIN_EPOCHS = int(HP.get('early_stop_min_epochs', 12))
    ES_ANNEAL = int(HP.get('early_stop_anneal', 3))
    if EARLY_STOP:
        print(f"Early stopping ON: patience {ES_PATIENCE} epochs, min improvement {ES_MIN_DELTA}, "
              f"not before epoch {ES_MIN_EPOCHS}, then {ES_ANNEAL} annealing epochs (max {HP['epochs']})")

    VAL_PRED_DIR = local_path(cfg['output']['val_pred_dir'])
    LOG_FILE     = local_path(cfg['output']['log_file'])
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEVICE.type == 'cuda':
        torch.backends.cudnn.benchmark = True      # fixed 384 px input: pick the fastest conv kernels
    LOADER_KW = dict(num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == 'cuda'),
                     persistent_workers=NUM_WORKERS > 0)
    print(f"Using device: {DEVICE}")
    print(f"USE_PRETRAINED = {USE_PRETRAINED}")

    # -------------------- W&B initialisation --------------------
    # Staged experiments (scripts/stages.py) fill training.wandb; a plain config
    # without it logs to the default project with a random run name.
    WB = cfg.get('wandb') or {}
    run = wandb.init(project=WB.get('project', cfg.get('wandb_project', 'flake-layer-identification')),
                     group=WB.get('group'), job_type=WB.get('job_type'), name=WB.get('name'),
                     tags=WB.get('tags'), notes=WB.get('notes'), config=full_cfg)
    EPOCH_OFFSET = int(WB.get('epoch_offset', 0) or 0)
    wandb.define_metric("epoch")
    wandb.define_metric("global_epoch")
    wandb.define_metric("*", step_metric="epoch")
    RUN_INFO = {'run_id': run.id, 'run_name': run.name,
                'run_path': str(getattr(run, 'path', '')),
                'run_url': getattr(run, 'url', None), 'group': WB.get('group'),
                'job_type': WB.get('job_type')}
    # -----------------------------------------------------------

    os.makedirs(VAL_PRED_DIR, exist_ok=True)

    print(f"Colour augmentation: {COLOUR_AUG}")
    train_ds = FlakeDataset(TRAIN_IMG, TRAIN_MASK, NUM_CLASSES, augment=True, colour_aug=COLOUR_AUG)
    val_ds   = FlakeDataset(VAL_IMG, VAL_MASK, NUM_CLASSES, augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, **LOADER_KW)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **LOADER_KW)
    print(f"Batch {BATCH_SIZE} x accum {ACCUM_STEPS} = effective {BATCH_SIZE * ACCUM_STEPS} | "
          f"workers {NUM_WORKERS} | AMP validation {AMP_EVAL}")
    extra_loaders = []
    # extra sets with save_best: true (the real-image tiles) keep their own checkpoint
    # <save_path stem>_best_<name>.pth = epoch with the best mIoU on that set
    # score: mIoU over save_best_classes (default 1-3), same formula as the confusion matrices
    SAVE_BEST_SETS = {ev['name']: [int(c) for c in ev.get('save_best_classes') or [1, 2, 3]]
                      for ev in EXTRA_VAL if ev.get('save_best')}
    best_extra = {n: -1.0 for n in SAVE_BEST_SETS}
    RV = (full_cfg.get('experiment') or {}).get('real_val') or {}
    if RV and RV.get('enabled', True):
        if RV.get('name', 'real') not in SAVE_BEST_SETS:
            raise RuntimeError(
                f"experiment.real_val is enabled but training.extra_val has no save_best entry "
                f"'{RV.get('name', 'real')}' (extra_val = {[e.get('name') for e in EXTRA_VAL]}): "
                f"best_{RV.get('name', 'real')} would NOT be saved. Was this config made by scripts/stages.py?")
    else:
        print("[real_val] OFF (experiment.real_val disabled): no _best_real checkpoint in this run")
    for ev in EXTRA_VAL:
        if not os.path.isdir(ev['img']):
            raise FileNotFoundError(f"extra_val '{ev['name']}': {ev['img']} not found")
        ds = FlakeDataset(ev['img'], ev['mask'], NUM_CLASSES, augment=False)
        if ev['name'] in SAVE_BEST_SETS:
            cls = SAVE_BEST_SETS[ev['name']]
            px = np.zeros(256, np.int64)
            for f in ds.files:
                px += np.bincount(np.array(Image.open(os.path.join(ev['mask'], f))).ravel(), minlength=256)
            if len(ds) == 0 or px[cls].sum() == 0:
                raise RuntimeError(f"extra_val '{ev['name']}' (save_best): {len(ds)} tiles in {ev['img']} with "
                                   f"no pixel of classes {cls}: best_{ev['name']} cannot be selected")
            print(f"[real_val] best_{ev['name']} ON: {len(ds)} tiles, scored pixels per class "
                  f"{px[:NUM_CLASSES].tolist()} (label {IGNORE_LABEL} ignored: {int(px[IGNORE_LABEL])} px) | "
                  f"selection = mIoU {classes_label(cls)} -> {os.path.splitext(SAVE_PATH)[0]}_best_{ev['name']}.pth")
        extra_loaders.append((ev['name'], DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                                                     **LOADER_KW),
                              bool(ev.get('select', True))))
        print(f"Extra validation set '{ev['name']}': {len(ds)} patches ({ev['img']})"
              + ("" if ev.get('select', True) else
                 f"  [not used for the main selection; picks best_{ev['name']}]" if ev['name'] in SAVE_BEST_SETS
                 else "  [logged only, not used for selection]"))
    print(f"Overlap masks: train {'yes' if train_ds.ov_dir else 'no'}, val {'yes' if val_ds.ov_dir else 'no'}"
          f" | overlap_loss_weight = {W_OVERLAP}")
    if W_OVERLAP > 0 and not train_ds.ov_dir:
        print("[warn] overlap_loss_weight > 0 but the training set has no masks_overlap/ folder: no effect")

    # ----- Dataset metadata (normalization target etc.) -----
    meta_path = find_dataset_meta(TRAIN_IMG)
    DATASET_META = {}
    if meta_path:
        with open(meta_path) as f:
            DATASET_META = json.load(f)
        print(f"Dataset metadata: {meta_path} | target_sub = "
              f"{DATASET_META.get('normalization', {}).get('target_sub')}")
    else:
        print("[warn] no dataset_meta.json found next to the training data "
              "(dataset generated with the old generator?)")
    DATASET_META['training_config'] = args.config
    DATASET_META['experiment'] = full_cfg.get('experiment')
    DATASET_META['wandb'] = RUN_INFO

    # ----- Compute class weights -----
    print("Computing class weights...")
    weights, class_counts = compute_class_weights(TRAIN_MASK, NUM_CLASSES, bulk_weight_cap=BULK_WEIGHT_CAP)
    weights = weights.to(DEVICE)
    print("Pixel counts:", class_counts.tolist())
    print("Class weights:", weights)
    run.summary['class_weights'] = weights.tolist()
    run.summary['train_pixel_counts'] = class_counts.tolist()

    # ----- Model: DeepLabV3+ -----
    model = smp.DeepLabV3Plus(
        encoder_name="efficientnet-b4",
        encoder_weights="imagenet",
        classes=NUM_CLASSES,
    )

    # ----- Optional: load a pretrained checkpoint (fine-tuning) -----
    PARENT = {}
    if USE_PRETRAINED:
        resolved = _resolve_pretrained_path(PRETRAINED_PATH)
        if resolved is None:
            raise FileNotFoundError(
                f"training.model.pretrained is True but the checkpoint "
                f"'{PRETRAINED_PATH}' could not be found.\n"
                f"  Tried as-is: {os.path.expandvars(PRETRAINED_PATH)}\n"
                f"  Tried basename in: script_dir={os.path.dirname(os.path.abspath(__file__))}, "
                f"cwd={os.getcwd()}"
            )
        PRETRAINED_PATH = resolved

        print(f"pretrained = True → loading weights from: {PRETRAINED_PATH}")
        state = torch.load(PRETRAINED_PATH, map_location=DEVICE)
        # If it's an AveragedModel (EMA) checkpoint, unwrap the .module prefix
        if any(k.startswith('module.') for k in state.keys()):
            state = {k.replace('module.', '', 1): v for k, v in state.items() if k != 'n_averaged'}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"  [warn] missing keys ({len(missing)}): {missing[:5]}"
                  + (" ..." if len(missing) > 5 else ""))
        if unexpected:
            print(f"  [warn] unexpected keys ({len(unexpected)}): {unexpected[:5]}"
                  + (" ..." if len(unexpected) > 5 else ""))
        if not missing and not unexpected:
            print("  pretrained weights loaded OK (all keys matched)")
        else:
            print("  pretrained weights loaded (partial)")

        # ---- lineage: which run / checkpoint this one starts from ----
        pmeta = read_parent_meta(PRETRAINED_PATH)
        pw = pmeta.get('wandb') or {}
        PARENT = {'checkpoint': os.path.basename(PRETRAINED_PATH),
                  'checkpoint_epoch': (pmeta.get('checkpoint') or {}).get('epoch'),
                  'checkpoint_criterion': (pmeta.get('checkpoint') or {}).get('criterion'),
                  'run_id': pw.get('run_id'), 'run_name': pw.get('run_name'),
                  'run_path': pw.get('run_path'), 'run_url': pw.get('run_url'),
                  'stage': (WB.get('parent') or {}).get('stage')}
        # Normalization targets must match, otherwise the fine-tune sees different colours
        t_parent = (pmeta.get('normalization') or {}).get('target_sub')
        t_now = (DATASET_META.get('normalization') or {}).get('target_sub')
        if t_parent is not None and t_now is not None and \
                np.abs(np.array(t_parent) - np.array(t_now)).max() > 1:
            raise ValueError(f"Normalization target of the pretrained model {t_parent} differs "
                             f"from this dataset's {t_now}: different physics config?")
        DATASET_META['parent'] = PARENT
        wandb.config.update({'parent': PARENT}, allow_val_change=True)
        art = (WB.get('parent') or {}).get('artifact')
        if art:
            try:
                run.use_artifact(f"{art}:latest", type='model')     # lineage edge in W&B
                print(f"  W&B lineage: uses artifact {art}:latest")
            except Exception as e:
                print(f"  [warn] could not link W&B artifact {art}: {e}")
    else:
        print("pretrained = False → training from ImageNet init.")

    model.to(DEVICE)

    # Create an EMA version of the model
    # use_buffers=True: the EMA also averages the BatchNorm statistics; without it
    # the EMA model would be evaluated with the initial (ImageNet) running stats.
    ema_model = torch.optim.swa_utils.AveragedModel(
        model,
        use_buffers=True,
        avg_fn=lambda averaged_model_parameter, model_parameter, num_averaged: \
            0.999 * averaged_model_parameter + 0.001 * model_parameter
    )

    # AUROC (optional, needs torchmetrics): binned (200 thresholds) on a random pixel subsample
    if LOG_AUROC:
        from torchmetrics import AUROC
    auroc_metric = (AUROC(task="multiclass", num_classes=NUM_CLASSES, average=None,
                          thresholds=200).to(DEVICE) if LOG_AUROC else None)

    # ----- Losses -----
    dice_loss = smp.losses.DiceLoss(mode='multiclass', classes=NUM_CLASSES, from_logits=True)
    ce_loss   = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    focal_loss = smp.losses.FocalLoss(mode='multiclass', alpha=None, gamma=3.0)

    w_dice  = HP.get('w_dice', 0.5)
    w_ce    = HP.get('w_ce', 0.35)
    w_focal = HP.get('w_focal', 0.15)

    def compute_loss(logits, masks, ovs=None):
        pen = substrate_island_penalty(
            logits, masks,
            interior_kernel=INTERIOR_KERNEL,
            island_kernel=ISLAND_KERNEL,
            boundary_weight=BOUNDARY_WEIGHT,
            island_weight=ISLAND_WEIGHT,
        )
        loss = (w_dice * dice_loss(logits, masks) +
                w_ce * ce_loss(logits, masks) +
                w_focal * focal_loss(logits, masks) +
                W_INTERIOR * pen)
        if W_OVERLAP > 0 and ovs is not None and ovs.any():
            # extra CE on stacked pixels only (same class weights / smoothing as ce_loss)
            ce_px = F.cross_entropy(logits.float(), masks, weight=weights, label_smoothing=0.05,
                                    reduction='none')
            loss = loss + W_OVERLAP * w_ce * ce_px[ovs].mean()
        return loss, pen

    # ==================================================================
    # Optimizer + LR strategy — depends on USE_PRETRAINED
    # ==================================================================
    if USE_PRETRAINED:
        encoder_params = list(model.encoder.parameters())
        encoder_param_ids = {id(p) for p in encoder_params}
        decoder_params = [p for p in model.parameters() if id(p) not in encoder_param_ids]
        optimizer = optim.AdamW([
            {'params': encoder_params, 'lr': START_LR / 5.0},   # encoder: lower LR
            {'params': decoder_params, 'lr': START_LR},          # decoder: full LR
        ])
        print(f"Optimizer: differential LR (encoder={START_LR/5.0:.2e}, decoder={START_LR:.2e})")
    else:
        optimizer = optim.AdamW(model.parameters(), lr=START_LR)
        print(f"Optimizer: single LR ({START_LR:.2e} for all parameters)")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS - WARMUP_EPOCHS, eta_min=1e-7
    )
    scaler = GradScaler(device=DEVICE)

    # ----- CSV logging -----
    primary_keys = ['val_loss', 'val_mIoU', 'val_mIoU_sel'] + \
                   [f'IoU_{c}' for c in range(1, NUM_CLASSES)] + \
                   (['AUC_macro'] + [f'AUC_{c}' for c in range(NUM_CLASSES)] if LOG_AUROC else []) + \
                   ['avg_recall'] + [f'Recall_{c}' for c in range(1, NUM_CLASSES)] + \
                   ['avg_precision'] + [f'Precision_{c}' for c in range(1, NUM_CLASSES)]
    extra_keys = []
    for name, _, _ in extra_loaders:
        extra_keys += [f'{name}/val_loss', f'{name}/val_mIoU', f'{name}/val_mIoU_sel'] + \
                      [f'{name}/IoU_{c}' for c in range(1, NUM_CLASSES)] + \
                      [f'{name}/Precision_{NUM_CLASSES - 1}'] + \
                      ([f'{name}/mIoU_{classes_label(SAVE_BEST_SETS[name])}'] if name in SAVE_BEST_SETS else [])
    ov_keys = ['overlap/mIoU', 'overlap/pixel_acc'] + [f'overlap/IoU_{c}' for c in range(1, NUM_CLASSES)] \
        if val_ds.ov_dir else []
    fieldnames = ['epoch', 'global_epoch', 'train_loss', 'train_pen_mean'] + primary_keys + \
                 ov_keys + extra_keys + ['selection_score']
    with open(LOG_FILE, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    # ----- Training loop -----
    best_score = -1.0
    best_val_loss = float('inf')
    best_epoch = None
    best_loss_path = os.path.splitext(SAVE_PATH)[0] + "_best_loss.pth"
    select_names = [n for n, _, sel in extra_loaders if sel]
    select_desc = (f"mIoU {SELECT_CLASSES} on val" if SELECT_ON == 'primary' or not select_names
                   else f"mean mIoU {SELECT_CLASSES} over val + {select_names}")
    first_epoch = 0 if EVAL_BEFORE else 1
    es_ref, es_ref_epoch = -1.0, first_epoch      # last SIGNIFICANT improvement of the selection score
    anneal_left, anneal_lrs, stop_reason = None, None, None
    if EVAL_BEFORE:
        print("Epoch 0 = evaluation of the pretrained model before any update "
              "(it is also a checkpoint candidate).")

    for epoch in range(first_epoch, EPOCHS + 1):
        train_loss, train_pen_mean = None, None
        if epoch >= 1:
            # ---- Learning rate warmup — depends on USE_PRETRAINED ----
            if epoch <= WARMUP_EPOCHS:
                warmup_factor = (epoch - 1) / WARMUP_EPOCHS   # 0 → 1
                if USE_PRETRAINED:
                    optimizer.param_groups[0]['lr'] = (START_LR / 5.0) + ((LR / 5.0) - (START_LR / 5.0)) * warmup_factor
                    optimizer.param_groups[1]['lr'] = START_LR + (LR - START_LR) * warmup_factor
                else:
                    lr_warmup = START_LR + (LR - START_LR) * warmup_factor
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr_warmup

            # ===== Training =====
            model.train()
            train_loss, train_pen_sum = 0.0, 0.0
            t_epoch = time.time()
            if DEVICE.type == 'cuda':
                torch.cuda.reset_peak_memory_stats()
            n_steps = len(train_loader)
            optimizer.zero_grad(set_to_none=True)
            for step, (imgs, masks, ovs) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")):
                imgs = imgs.to(DEVICE, non_blocking=True)
                masks, ovs = masks.to(DEVICE, non_blocking=True), ovs.to(DEVICE, non_blocking=True)
                with autocast(device_type='cuda', enabled=DEVICE.type == 'cuda'):
                    logits = model(imgs)
                    loss, interior_penalty = compute_loss(logits, masks, ovs)
                scaler.scale(loss / ACCUM_STEPS).backward()
                if (step + 1) % ACCUM_STEPS == 0 or step + 1 == n_steps:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    ema_model.update_parameters(model)
                train_loss += loss.item()
                train_pen_sum += interior_penalty.item()
            train_time = time.time() - t_epoch
            train_loss /= len(train_loader)
            train_pen_mean = train_pen_sum / len(train_loader)

        # ---------- Validation (EMA model) ----------
        res = evaluate(ema_model, val_loader, compute_loss, NUM_CLASSES, DEVICE,
                       auroc_metric=auroc_metric, auroc_px=AUROC_PX,
                       keep_preds=True, keep_masks=(epoch == first_epoch), amp=AMP_EVAL)
        if 'masks' in res:     # GT never changes (val loader not shuffled): save once per run
            np.save(os.path.join(VAL_PRED_DIR, "val_masks.npy"), res.pop('masks'))
        np.save(os.path.join(VAL_PRED_DIR, f"confusion_epoch{epoch:03d}.npy"), res['cm'])
        metrics = metric_dict(res, NUM_CLASSES, SELECT_CLASSES)
        conf = confusion_dict(res['cm'])
        if 'cm_ov' in res:
            metrics.update(overlap_metric_dict(res, NUM_CLASSES))
            conf.update(confusion_dict(res['cm_ov'], prefix="overlap/confusion/"))
            np.save(os.path.join(VAL_PRED_DIR, f"confusion_overlap_epoch{epoch:03d}.npy"), res['cm_ov'])
        scores = [metrics['val_mIoU_sel']]

        for name, loader, use_for_select in extra_loaders:
            r = evaluate(ema_model, loader, compute_loss, NUM_CLASSES, DEVICE, amp=AMP_EVAL)
            np.save(os.path.join(VAL_PRED_DIR, f"confusion_{name}_epoch{epoch:03d}.npy"), r['cm'])
            metrics.update(metric_dict(r, NUM_CLASSES, SELECT_CLASSES, prefix=f"{name}/"))
            conf.update(confusion_dict(r['cm'], prefix=f"{name}/confusion/"))
            if use_for_select:
                scores.append(metrics[f'{name}/val_mIoU_sel'])
            if name in SAVE_BEST_SETS:
                key = f'{name}/mIoU_{classes_label(SAVE_BEST_SETS[name])}'
                metrics[key] = save_best_score(r['cm'], SAVE_BEST_SETS[name])
                if metrics[key] > best_extra[name]:          # NaN never wins
                    best_extra[name] = metrics[key]
                    p_extra = os.path.splitext(SAVE_PATH)[0] + f"_best_{name}.pth"
                    save_checkpoint(ema_model.state_dict(), p_extra, DATASET_META,
                                    {'criterion': key, 'epoch': epoch, 'value': best_extra[name]})
                    with open(os.path.join(VAL_PRED_DIR, f"best_{name}_epoch.json"), 'w') as f:
                        json.dump({'epoch': epoch, 'criterion': key, 'value': best_extra[name]}, f)
                    print(f"   -> Best on '{name}' saved ({key} {best_extra[name]:.4f}). Epoch: {epoch}")

        score = scores[0] if SELECT_ON == 'primary' else float(np.mean(scores))
        val_loss = metrics['val_loss']

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(ema_model.state_dict(), best_loss_path, DATASET_META,
                            {'criterion': 'val_loss', 'epoch': epoch, 'value': val_loss})
            print(f"   -> Best loss model saved. Epoch: {epoch}, Val Loss: {val_loss:.4f}")

        # ---- Logging to CSV & W&B ----
        log_data = {'epoch': epoch, 'global_epoch': epoch + EPOCH_OFFSET,
                    'train_loss': train_loss, 'train_pen_mean': train_pen_mean,
                    **metrics, 'selection_score': score}
        if train_loss is not None:
            log_data['time/epoch_s'] = time.time() - t_epoch
            log_data['time/train_img_per_s'] = len(train_loader) * BATCH_SIZE / max(train_time, 1e-6)
            if DEVICE.type == 'cuda':
                log_data['gpu/max_mem_gb'] = torch.cuda.max_memory_allocated() / 1024 ** 3
        with open(LOG_FILE, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore').writerow(log_data)

        wb_log = {k: v for k, v in log_data.items() if v is not None}
        wandb.log({**wb_log, **conf, "lr": optimizer.param_groups[0]['lr']})

        class_iou_str = "  ".join([f"{c}: {metrics[f'IoU_{c}']:.3f}" for c in range(1, NUM_CLASSES)])
        tl = f"{train_loss:.4f}" if train_loss is not None else "  -   "
        print(f"Epoch {epoch:2d} | Train Loss: {tl} | Val Loss: {val_loss:.4f} | "
              f"mIoU 1-4: {metrics['val_mIoU']:.4f} | mIoU {SELECT_CLASSES}: {metrics['val_mIoU_sel']:.4f}")
        print(f"   Per‑class IoU: {class_iou_str} | bulk precision {res['prec'][NUM_CLASSES-1]:.3f}")
        if 'overlap/mIoU' in metrics:
            ov_str = "  ".join(f"{c}: {metrics[f'overlap/IoU_{c}']:.3f}" for c in range(1, NUM_CLASSES)
                               if f'overlap/IoU_{c}' in metrics)
            print(f"   [overlap pixels] mIoU {metrics['overlap/mIoU']:.4f} | IoU {ov_str}")
        for name, _, _ in extra_loaders:
            sb = (f" | best_{name} score mIoU {classes_label(SAVE_BEST_SETS[name])}: "
                  f"{metrics[f'{name}/mIoU_{classes_label(SAVE_BEST_SETS[name])}']:.4f}"
                  if name in SAVE_BEST_SETS else '')
            print(f"   [{name}] mIoU {SELECT_CLASSES}: {metrics[f'{name}/val_mIoU_sel']:.4f} | "
                  f"mIoU 1-4: {metrics[f'{name}/val_mIoU']:.4f}{sb}")
        if select_names and SELECT_ON == 'mean':
            print(f"   selection score (mean): {score:.4f}")

        if anneal_left is not None:                       # early stop: final linear LR decay
            anneal_left -= 1
            for g, lr0 in zip(optimizer.param_groups, anneal_lrs):
                g['lr'] = max(lr0 * anneal_left / (ES_ANNEAL + 1), 1e-7)
        elif epoch > WARMUP_EPOCHS:
            scheduler.step()   # call every epoch after warmup, no metric needed

        if score > best_score:
            best_score, best_epoch = score, epoch
            crit = f'val_mIoU_classes_{SELECT_CLASSES}' + ('' if SELECT_ON == 'primary' or not select_names
                                                          else '_mean_over_val_sets')
            save_checkpoint(ema_model.state_dict(), SAVE_PATH, DATASET_META,
                            {'criterion': crit, 'epoch': epoch, 'value': score,
                             'metrics': {k: metrics[k] for k in metrics if 'mIoU' in k}})
            print(f"   -> Best model saved ({select_desc}). Epoch: {epoch}")
            np.save(os.path.join(VAL_PRED_DIR, "val_preds_best.npy"), res['preds'])
            np.save(os.path.join(VAL_PRED_DIR, "confusion_best.npy"), res['cm'])
            with open(os.path.join(VAL_PRED_DIR, "best_epoch.json"), 'w') as f:
                json.dump({'epoch': epoch, 'criterion': crit, 'value': score,
                           'metrics': {k: metrics[k] for k in metrics if 'mIoU' in k}}, f, indent=2)
            run.summary['best_epoch'] = epoch
            run.summary['best_selection_score'] = score
            for k in metrics:
                if 'mIoU' in k:
                    run.summary[f'best/{k}'] = metrics[k]
        last_preds = res['preds']

        # ---- Early stopping ----
        if EARLY_STOP and epoch >= 1:
            if score > es_ref + ES_MIN_DELTA:
                es_ref, es_ref_epoch = score, epoch
            if anneal_left is None and epoch >= ES_MIN_EPOCHS and epoch - es_ref_epoch >= ES_PATIENCE \
                    and epoch < EPOCHS:
                print(f"   >> plateau: no gain > {ES_MIN_DELTA} since epoch {es_ref_epoch} "
                      f"(best {best_score:.4f} @ {best_epoch}); annealing LR for {ES_ANNEAL} epochs, then stop")
                anneal_left = ES_ANNEAL
                anneal_lrs = [g['lr'] for g in optimizer.param_groups]
                for g, lr0 in zip(optimizer.param_groups, anneal_lrs):
                    g['lr'] = max(lr0 * ES_ANNEAL / (ES_ANNEAL + 1), 1e-7)
                if ES_ANNEAL <= 0:
                    stop_reason = f"plateau at epoch {epoch}"
            elif anneal_left is not None and anneal_left <= 0:
                stop_reason = f"plateau since epoch {es_ref_epoch}, stopped after annealing at epoch {epoch}"
            if stop_reason:
                print(f"EARLY STOP at epoch {epoch}/{EPOCHS}: {stop_reason}")
                break
    stopped_epoch = epoch
    with open(os.path.join(VAL_PRED_DIR, "training_summary.json"), 'w') as f:
        json.dump({'epochs_planned': EPOCHS, 'epochs_run': stopped_epoch, 'early_stop': EARLY_STOP,
                   'stop_reason': stop_reason, 'best_epoch': best_epoch, 'best_selection_score': best_score},
                  f, indent=2)
    run.summary['epochs_run'] = stopped_epoch
    run.summary['early_stopped'] = bool(stop_reason)

    # ----- After training -----
    print("\nSaving validation predictions for confusion matrix analysis...")
    np.save(os.path.join(VAL_PRED_DIR, "val_preds_last.npy"), last_preds)
    print(f"Saved to {VAL_PRED_DIR}/: val_preds_best.npy (epoch {best_epoch}), val_preds_last.npy, "
          f"val_masks.npy, confusion_*.npy, confusion_best.npy")
    if EVAL_BEFORE and best_epoch == 0:
        print("!! No fine-tuning epoch beat the starting model on the selection score: "
              "the saved _best checkpoint IS the pretrained model.")

    # ----- Model artifacts (named per run so versions do not pile up across experiments) -----
    art_name = WB.get('artifact') or 'best_model_miou'
    art = wandb.Artifact(art_name, type='model',
                         metadata={'epoch': best_epoch, 'selection_score': best_score,
                                   'criterion': select_desc, 'parent': PARENT or None,
                                   'target_sub': (DATASET_META.get('normalization') or {}).get('target_sub')})
    art.add_file(SAVE_PATH)
    if os.path.exists(SAVE_PATH + '.meta.json'):
        art.add_file(SAVE_PATH + '.meta.json')
    run.log_artifact(art, aliases=['latest', 'best'])

    art_loss = wandb.Artifact((WB.get('artifact') + '-loss') if WB.get('artifact') else 'best_model_loss',
                              type='model')
    art_loss.add_file(best_loss_path)
    if os.path.exists(best_loss_path + '.meta.json'):
        art_loss.add_file(best_loss_path + '.meta.json')
    run.log_artifact(art_loss)

    for name in SAVE_BEST_SETS:
        p_extra = os.path.splitext(SAVE_PATH)[0] + f"_best_{name}.pth"
        if os.path.exists(p_extra):
            print(f"best_{name}: {p_extra} (score {best_extra[name]:.4f})")
        else:
            print(f"\n!!!!! ERROR: best_{name} checkpoint was NEVER saved ({p_extra}) !!!!!\n")
    print(f"\nTraining complete. Best {select_desc}: {best_score:.4f} (epoch {best_epoch})")
    try:
        wandb.alert(title=f"{run.name} finished",
                    text=f"Best {select_desc}: {best_score:.4f} at epoch {best_epoch}. {RUN_INFO.get('run_url') or ''}",
                    level=wandb.AlertLevel.INFO)
    except Exception as e:
        print(f"[warn] wandb.alert failed: {e}")
    wandb.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if getattr(wandb, 'run', None) is not None:
            try:
                wandb.alert(title=f"{wandb.run.name} CRASHED", text=repr(exc)[:900],
                            level=wandb.AlertLevel.ERROR)
                wandb.finish(exit_code=1)
            except Exception:
                pass
        raise
