#!/usr/bin/env python3
"""Find the largest batch size that fits on the GPU for the REAL training step
(DeepLabV3+ EfficientNet-B4, AMP, the same losses, AdamW state, EMA copy).

Run it ON THE TRAINING MACHINE (nothing else using the GPU):
  python tools/find_max_batch.py                      # tries 4, 6, 8, 10, 12, 16 at 384 px
  python tools/find_max_batch.py --sizes 6 8 --patch 384 --steps 5

For each batch size it runs a few full training steps (forward, loss, backward,
optimizer step, EMA update) plus one validation forward, and reports peak GPU
memory and images/second. Recommendation = largest size whose peak stays under
--headroom (default 90%) of the card's memory: Windows and the display driver
need some margin, and cudnn.benchmark may pick a hungrier kernel later.
"""
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from torch.amp import GradScaler, autocast


def try_batch(bs, patch, steps, num_classes=5):
    dev = torch.device('cuda')
    model = smp.DeepLabV3Plus(encoder_name="efficientnet-b4", encoder_weights=None,
                              classes=num_classes).to(dev)
    ema = torch.optim.swa_utils.AveragedModel(model, use_buffers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = GradScaler(device=dev)
    dice = smp.losses.DiceLoss(mode='multiclass', classes=num_classes, from_logits=True)
    focal = smp.losses.FocalLoss(mode='multiclass', gamma=3.0)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    x = torch.rand(bs, 3, patch, patch, device=dev)
    y = torch.randint(0, num_classes, (bs, patch, patch), device=dev)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = None
    model.train()
    for i in range(steps + 1):
        if i == 1:                       # first step includes cudnn autotuning: not timed
            torch.cuda.synchronize()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        with autocast(device_type='cuda'):
            logits = model(x)
            p = torch.softmax(logits, 1)[:, 0:1]                       # ~ substrate penalty cost
            pen = F.avg_pool2d(p, 7, stride=1, padding=3).mean()
            loss = 0.5 * dice(logits, y) + 0.35 * ce(logits, y) + 0.15 * focal(logits, y) + 0.2 * pen
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        ema.update_parameters(model)
    torch.cuda.synchronize()
    ips = bs * steps / (time.time() - t0)
    ema.eval()
    with torch.no_grad(), autocast(device_type='cuda'):
        ema(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    del model, ema, opt, x, y, logits, loss
    torch.cuda.empty_cache()
    return peak, ips


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sizes', type=int, nargs='+', default=[4, 6, 8, 10, 12, 16])
    ap.add_argument('--patch', type=int, default=384)
    ap.add_argument('--steps', type=int, default=5)
    ap.add_argument('--headroom', type=float, default=0.90)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA device.")
    torch.backends.cudnn.benchmark = True
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f"GPU: {torch.cuda.get_device_name(0)}  {total:.1f} GB | patch {args.patch} px\n")
    print(f"{'batch':>6} {'peak GB':>8} {'% card':>7} {'img/s':>7}")
    best = None
    for bs in args.sizes:
        try:
            peak, ips = try_batch(bs, args.patch, args.steps)
        except torch.cuda.OutOfMemoryError:
            print(f"{bs:>6}      OOM")
            torch.cuda.empty_cache()
            break
        ok = peak <= args.headroom * total
        print(f"{bs:>6} {peak:8.2f} {100 * peak / total:6.0f}% {ips:7.1f}" + ("" if ok else "   (over headroom)"))
        if ok:
            best = (bs, ips)
    if best:
        print(f"\n-> batch_size: {best[0]}  (~{best[1]:.0f} img/s). If you want a larger EFFECTIVE batch, "
              f"keep this and use accum_steps.")


if __name__ == '__main__':
    main()
