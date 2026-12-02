# scripts/check_layer_contrast.py
"""Print the simulated colour and per-channel contrast of 1-6 layers.

Usage (from the repo root):
  python scripts/check_layer_contrast.py                       # config/default.yaml
  python scripts/check_layer_contrast.py path/to/config.yaml

Contrast C = (I_substrate - I_flake) / I_substrate, per channel.
The first table is what the generator draws (8-bit values after calibration
matrix, flare, exposure, output encoding and flake.layer_contrast_correction).
The second table is the raw camera signal (illuminant x reflectance x channel
sensitivity, integrated over wavelength), before any of those steps.
"""
import os
import sys
import argparse
import numpy as np
from scipy.integrate import trapezoid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from physics.factory import create_pipeline, create_converter, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', nargs='?', default="config/default.yaml")
    ap.add_argument('--max-layers', type=int, default=6)
    args = ap.parse_args()

    config = load_config(args.config)
    layer_to_RGB, flake_optics, _, wl = create_pipeline(config)
    converter = create_converter(config)
    layers = range(1, args.max_layers + 1)

    enc = config['camera'].get('output_encoding', 'srgb')
    rgb0 = np.array(layer_to_RGB(0), dtype=float)
    print(f"=== 8-bit colour as rendered (output_encoding: {enc}) ===")
    print(f"Substrate RGB: {tuple(int(v) for v in rgb0)}")
    for L in layers:
        rgbL = np.array(layer_to_RGB(L), dtype=float)
        c = (rgb0 - rgbL) / np.clip(rgb0, 1, None) * 100
        print(f"L={L}: RGB={tuple(int(v) for v in rgbL)}  "
              f"Contrast R:{c[0]:.1f}% G:{c[1]:.1f}% B:{c[2]:.1f}%")

    print("\n=== Raw camera-signal contrast (before matrix, flare and exposure) ===")
    cam, ill = converter.cam, converter.ill

    def raw(R):
        return np.array([trapezoid(ill * R * cam[ch], wl) for ch in ('R', 'G', 'B')])

    raw0 = raw(flake_optics.reflectance(wl, N_layers=0))
    for L in layers:
        rawL = raw(flake_optics.reflectance(wl, N_layers=L))
        c_raw = (raw0 - rawL) / np.clip(raw0, 1e-6, None) * 100
        print(f"L={L}: Raw contrast R:{c_raw[0]:.1f}% G:{c_raw[1]:.1f}% B:{c_raw[2]:.1f}%")


if __name__ == "__main__":
    main()
