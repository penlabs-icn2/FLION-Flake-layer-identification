# camera/colour.py
"""Reflectance -> RGB using real camera spectral sensitivities.

Pipeline (per layer N):
    raw   = integral( illuminant * R_N(lambda) * sensitivity_c(lambda) )
    lin   = M @ raw                      (optional 3x3 calibration matrix)
    lin  += F,  F = (1/k - 1) * lin_sub  (optional stray light / flare, k <= 1)
    lin  *= exposure                     (one scalar: brightest substrate channel
                                          -> white_balance_target[0])
    out   = encode(lin)                  ('srgb' OETF or 'linear'), 8-bit

Notes
  * output_encoding must match how the REAL camera stores images.
  * flare_k: the contrast of every channel is multiplied by exactly k.
  * the exposure target is decoded with the exact inverse sRGB curve, so the
    substrate lands exactly on the requested grey value.
  * the substrate colour is set by the matrix (exposure is a single scalar),
    so a calibration matrix must include the per-channel gains.
"""
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d


def _srgb_decode(v):
    v = np.asarray(v, float)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb_encode(lin):
    lin = np.asarray(lin, float)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


class ColourConverter:
    def __init__(self, wl, ill_rel, sens_files, white_target=(200, 200, 200),
                 calibration_matrix=None, output_encoding="srgb", flare_k=1.0):
        self.wl = wl
        self.target_grey = float(white_target[0])
        if output_encoding not in ("srgb", "linear"):
            raise ValueError("output_encoding must be 'srgb' or 'linear'")
        self.output_encoding = output_encoding
        self.target_linear = (self.target_grey / 255.0 if output_encoding == "linear"
                              else float(_srgb_decode(self.target_grey / 255.0)))
        if not (0.0 < flare_k <= 1.0):
            raise ValueError("flare_k must be in (0, 1]")
        self.flare_k = float(flare_k)

        self.ill = ill_rel / np.max(ill_rel)
        self.cam = {}
        for ch, fpath in sens_files.items():
            data = np.loadtxt(fpath, delimiter=",", skiprows=1)
            interp = interp1d(data[:, 0], data[:, 1], kind='linear',
                              bounds_error=False, fill_value=0.0)
            self.cam[ch] = interp(wl)

        self.calibration_matrix = (None if calibration_matrix is None
                                   else np.asarray(calibration_matrix, float))
        self._flake_optics = None
        self._cached_lin = {}
        self._flare = np.zeros(3)
        self._exposure = None

    # ------------------------------------------------------------------
    def _reflectance_to_raw(self, R):
        return np.array([trapezoid(self.ill * R * self.cam[c], self.wl) for c in ('R', 'G', 'B')])

    def _raw_to_lin(self, raw):
        return raw if self.calibration_matrix is None else self.calibration_matrix @ raw

    def bind_flake(self, flake_optics):
        self._flake_optics = flake_optics
        self._cached_lin = {}
        lin_sub = self._raw_to_lin(self._reflectance_to_raw(flake_optics.reflectance(self.wl, N_layers=0)))
        self._flare = (1.0 / self.flare_k - 1.0) * lin_sub
        lin_sub = lin_sub + self._flare
        self._cached_lin[0] = lin_sub
        self._exposure = self.target_linear / np.max(lin_sub)

    def layer_to_linear(self, L):
        """Exposure-scaled linear value in [0, 1] (before encoding)."""
        if self._exposure is None:
            raise RuntimeError("bind_flake() must be called first")
        if L not in self._cached_lin:
            R_spec = self._flake_optics.reflectance(self.wl, N_layers=L)
            self._cached_lin[L] = self._raw_to_lin(self._reflectance_to_raw(R_spec)) + self._flare
        return np.clip(self._cached_lin[L] * self._exposure, 0.0, None)

    def layer_to_RGB(self, L):
        scaled = self.layer_to_linear(L)
        out = scaled if self.output_encoding == "linear" else _srgb_encode(scaled)
        return tuple(np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8))


def make_colour_converter(wl, illuminant, sens_files, white_target=(200, 200, 200),
                          calibration_matrix=None, output_encoding="srgb", flare_k=1.0):
    return ColourConverter(wl, illuminant, sens_files, white_target, calibration_matrix,
                           output_encoding, flare_k)